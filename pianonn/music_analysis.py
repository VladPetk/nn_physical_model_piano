"""Music analysed into the oscillator bank's language (docs/pianoteq.md 16): every sounding note's partials fitted jointly.

The single-note projection (pianonn.analysis.tonal, section 12) extended to a piece: for each note in the window (from
its MIDI onset to the end of its sound, pedal included, plus a release ``tail``) and each of its partials up to
``fmax`` (frequencies from a piano's measured tuning and inharmonicity), a component = an oscillator at the partial's
frequency times a complex envelope changing no faster than ``bw`` Hz, zero before the note-on (the envelope is
low-passed after the onset, mirrored there; zero-padded at the end, no wrap-around) faded in over ``rise_ms`` (2 ms) at the
note-on (a step would click across the spectrum) and out over the span's last 30 ms. Each component's own exponential decay is removed
before the low-pass and restored after (estimated from its envelope after the first pass). The components are fitted
jointly by backfitting (each refitted to what all others leave, ``passes`` times): the least-squares sum.

What is left (``leftover``) is what the language cannot hold: noise, attacks, resonance outside the notes' partials
(sympathetic strings, body), and errors. Components of different notes at nearly the same frequency (an octave's
partials) cannot be told apart; ``coincident`` reports how many there are.
"""

import math

import numpy as np
import torch

SR = 24000


def key_partials(mined, fmax=11500.0):
    """{key: array of partial frequencies} for keys 21-108 from a mined tuning file (per_key: cents, B). Keys without
    a measurement: cents interpolated over the measured keys, B from the nearest measured key along the Rigaud curve."""
    from pianonn.calibration import rigaud_B

    pk = {int(k): v for k, v in mined["per_key"].items()}
    kc = sorted(k for k, v in pk.items() if v.get("cents") is not None)
    kb = sorted(k for k, v in pk.items() if v.get("B"))
    out = {}
    for key in range(21, 109):
        cents = float(np.interp(key, kc, [pk[k]["cents"] for k in kc]))
        near = min(kb, key=lambda k: abs(k - key))
        B = pk[key]["B"] if key in pk and pk[key].get("B") else pk[near]["B"] * rigaud_B(key) / rigaud_B(near)
        f1 = 440.0 * 2 ** ((key - 69) / 12) * 2 ** (cents / 1200)
        fr, n = [], 1
        while True:
            f = f1 * n * math.sqrt((1 + B * n * n) / (1 + B))
            if f > fmax:
                break
            fr.append(f)
            n += 1
        out[key] = np.array(fr)
    return out


def _lowpass_span(e, bw, sr, pad):
    """Zero-phase low-pass of e[..., L] (a component's span): mirrored at the start (the note-on, or the window start:
    continuity, no wrap-around) and zero-padded by ``pad`` samples at the end (no wrap-around there either)."""
    L = e.shape[-1]
    ext = torch.cat([e.flip(-1), e, torch.zeros(*e.shape[:-1], pad, dtype=e.dtype, device=e.device)], -1)
    n = ext.shape[-1]
    f = torch.fft.fftfreq(n, 1 / sr, device=e.device).abs()
    half, edge = bw / 2, bw / 8
    m = ((half + edge - f) / (2 * edge)).clamp(0, 1)
    m = (0.5 - 0.5 * torch.cos(math.pi * m)).to(e.real.dtype)
    return torch.fft.ifft(torch.fft.fft(ext, dim=-1) * m, dim=-1)[..., L:2 * L]


@torch.no_grad()
def project(x, t0, notes, ends, partials, bw=4.0, passes=3, tail=1.0, sr=SR, device="cuda", chunk=24, rise_ms=2.0):
    """x [C, T] audio starting at t0 s of the piece; notes [N, 4] (pitch, onset, offset, velocity), ends [N] (when each
    stops sounding) -> (tonal [C, T], info). Notes are refitted one after another (Gauss-Seidel); a note's partials
    together (they lie >= 27 Hz apart, so they barely interact). Each partial's decay is removed while its envelope is within
    40 dB of its peak (both estimated from its envelope in the first pass). info: components, coincident share (a partial of another note within 3 Hz,
    overlapping in time)."""
    xt = torch.tensor(np.asarray(x), dtype=torch.float32, device=device)
    C, T = xt.shape
    t1 = t0 + T / sr
    items = []
    for j, ((p, a, b, v), e) in enumerate(zip(notes, ends)):
        if a >= t1 or e + tail <= t0:
            continue
        s = max(int(round((a - t0) * sr)), 0)
        z = min(int(round((e + tail - t0) * sr)), T)
        if z - s < int(0.02 * sr):
            continue
        items.append({"note": j, "f": torch.tensor(partials[int(p)], dtype=torch.float32, device=device), "s": s, "z": z,
                      "onset": a >= t0, "alpha": torch.zeros(len(partials[int(p)]), device=device),
                      "tcap": torch.zeros(len(partials[int(p)]), device=device)})
    # coincidence
    co, tot = 0, 0
    for i, it in enumerate(items):
        for k, jt in enumerate(items):
            if k == i or jt["s"] >= it["z"] or jt["z"] <= it["s"]:
                continue
            d = (it["f"][:, None] - jt["f"][None]).abs().min(1).values < 3.0
            it.setdefault("co", torch.zeros(len(it["f"]), dtype=torch.bool, device=device))
            it["co"] |= d
        co += int(it.get("co", torch.zeros(1, dtype=torch.bool)).sum())
        tot += len(it["f"])
    vals = [torch.zeros(len(it["f"]), C, it["z"] - it["s"], device=device) for it in items]
    r = xt.clone()
    for ps in range(passes):
        for i, it in enumerate(items):
            s, z = it["s"], it["z"]
            L = z - s
            tl = torch.arange(L, device=device, dtype=torch.float32) / sr
            taper = torch.ones(L, device=device)
            if it["onset"] and rise_ms > 0:  # a partial rises over the hammer's contact, not in one sample (a step clicks)
                k = min(int(rise_ms * 1e-3 * sr), L)
                taper[:k] = 0.5 - 0.5 * torch.cos(math.pi * torch.arange(k, device=device) / k)
            if z < T:  # the span ends before the window does: fade out over 30 ms (no click)
                k = min(int(0.03 * sr), L)
                taper[L - k:] = 0.5 + 0.5 * torch.cos(math.pi * torch.arange(k, device=device) / k)
            seg = r[:, s:z] + vals[i].sum(0)
            new = torch.zeros_like(vals[i])
            for a0 in range(0, len(it["f"]), chunk):
                sl = slice(a0, a0 + chunk)
                f, al = it["f"][sl], it["alpha"][sl]
                # undo the decay only while the partial's own envelope is above its floor (tcap: the last time it is within
                # 40 dB of its peak), else the smoothing smears an amplified near-silent tail back to earlier times
                g = torch.exp(al[:, None] * torch.minimum(tl[None], it["tcap"][sl][:, None]))
                ph = torch.exp(-2j * math.pi * f[:, None] * (tl[None] + s / sr))
                env = _lowpass_span(seg[None] * (ph * g)[:, None], bw, sr, int(0.5 * sr))  # [p, C, L]
                new[sl] = (2 * env * (ph.conj() / g)[:, None]).real * taper
                if ps == 0:
                    lo, hi = int(0.05 * sr), min(L, int(3.0 * sr))
                    if hi - lo > int(0.2 * sr):
                        A = env.abs().mean(1)[:, lo:hi].double()  # [p, l]
                        tq = tl[lo:hi].double()
                        ok = A > A.amax(1, keepdim=True) * 0.01
                        w = ok.double()
                        lA = torch.log(A + 1e-30)
                        n_ = w.sum(1).clamp(min=1)
                        mt = (w * tq).sum(1) / n_
                        ml = (w * lA).sum(1) / n_
                        slope = (w * (tq - mt[:, None]) * (lA - ml[:, None])).sum(1) / (w * (tq - mt[:, None]) ** 2).sum(1).clamp(min=1e-12)
                        good = w.sum(1) > 100
                        it["alpha"][sl] = torch.where(good, (-slope).clamp(0, 30), torch.zeros_like(slope)).float()
                        last = torch.where(ok, tq[None].expand_as(A), torch.zeros_like(A)).amax(1)
                        it["tcap"][sl] = torch.where(good, last, torch.zeros_like(last)).float()
            r[:, s:z] = seg - new.sum(0)
            vals[i] = new
    tonal = xt - r
    return tonal.cpu().numpy(), {"components": tot, "coincident": co / max(tot, 1), "notes": len(items)}

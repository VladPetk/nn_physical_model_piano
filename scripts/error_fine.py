"""The physics' error at two resolutions, and how much of it a predictor that sees only the past can predict
(docs/physics_revamp.md 15.10).

    python scripts/error_fine.py render data/maestro24k --model phys=<ckpt>:physics --out <dir> --hours 16
    python scripts/error_fine.py check data/maestro24k --model phys=<ckpt>:physics --out <dir>
    python scripts/error_fine.py fit --out <dir> [--band-predictor <error_correct.py fit --causal predictor>]

``render``: ``error_predict.py``'s draw of 10 s clips (same seed and hours: the same clips), rendered by the physics
(no residual, no per-strike variation), and two measures of the recording and the render:
- the partials (long window): a 4096-point Blackman-Harris STFT at the analysis' 20 ms frames; for every note struck
  in the clip or up to ``KNOTS[-1][1]`` s before it, the power of each of its first ``NP`` partials (the model's
  partial frequencies, ``error_predict``'s regions) averaged over the frames in each of ``KNOTS`` (s after the
  strike) where the note still sounds (not struck again, key held or under the pedal) and the partial is its own (no
  other sounding key has a partial region on any of its bins). Also the clip's floor there (2nd percentile per bin
  over the clip's frames, smoothed, summed over the partial's region).
- the attack (short window): a 256-point Hann STFT, hop 120 (5 ms), power per band of ``ABANDS``.
And the MIDI around the clip as piano rolls (``error_predict.context``) at 20 ms (``EXT`` frames before the clip) and
at 5 ms (``EXTA`` frames before). Chunks ``data_<i>.npz``.

``check``: known changes pushed through the renderer: the first ``--clips`` clips rendered by the physics as it is
and with partial 3 at +3 dB, partial 6 decaying 6 dB/s faster, partial 10 of the keys below C4 at -4 dB; the
partial measure of changed − unchanged must give those (median per knot, and the other partials ~0).

``fit``: per-note targets: e = recording − render (dB, the render's level matched per piece as ``error_predict``)
per strike, knot and partial, where both are over the floor + 10 dB. Predictors (past only), fitted on the training
pieces (a tenth held for early stopping) and judged on the validation and test pieces:
- "at the strike": a causal net on the 20 ms rolls read at the strike's frame, with the key, the velocity and the
  knot: what a synth can set when the key goes down;
- "up to the knot": the same net read at the knot's centre (it also sees what happened after the strike);
- the band predictor (``--band-predictor``, 20 ms frames, 1/3-octave bands at the partials) read at the knot's
  centre in the partial's band, its training mean replaced by the targets' (the coarse correction as a baseline);
- the strike predictor's curves reduced to a level and a decay per partial (a line in the knot's time): what the
  synth's amplitudes and decay rates can carry.
Attack targets: e per 5 ms frame and band where both are over the piece's floor (2nd percentile) + 10 dB; a causal
net on the 5 ms rolls. Reported: the held-out share of the error's variance explained (around the training mean per
target), per knot, partial group and register; for the attack, overall and in the first 100 ms after a strike, and
the mean error against the time since the latest strike, measured and predicted.
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from error_predict import (BANDS, CLIP, HOP, NF, NS, PARTIAL_TOL_BINS, PARTIAL_TOL_REL, SR,  # noqa: E402
                           _blackman_harris, context, key_partial_masks)

NP = 48  # partials measured per note
KNOTS = ((0.085, 0.15), (0.15, 0.35), (0.35, 0.7), (0.7, 1.4), (1.4, 2.8), (2.8, 5.6))  # s after the strike
KT = np.array([np.sqrt(a * b) for a, b in KNOTS])  # their centres
EXT = 400  # 20 ms frames of MIDI before the clip's first frame (8 s)
NA, HOPA = 256, 120  # the attack's window and hop (10.7 ms, 5 ms)
ABANDS = ((200.0, 400.0), (400.0, 800.0), (800.0, 1600.0), (1600.0, 3200.0), (3200.0, 6400.0), (6400.0, 11000.0))
TAIL = 1.0  # s a note is taken to ring on after its key and the pedal are up (dampers, room)
PROM = 10.0  # dB a partial must stand over the bins beside it (recording and render) for its reading to count
EXTA = 520  # 5 ms frames of MIDI before the clip's first attack frame (2.6 s)


# ------------------------------------------------------------------ measures

def long_power(x):
    """``[F, NS // 2 + 1]`` power (channels summed) of a 4096-point Blackman-Harris STFT centred on the 20 ms frames of
    ``error_predict.band_db``, and those centres (s from the clip's start)."""
    w = _blackman_harris(NS)
    idx = np.arange(0, len(x) - NF + 1, HOP)
    xp = np.pad(x, ((NS, NS), (0, 0)))
    out = []
    for s in range(0, len(idx), 128):
        a = idx[s: s + 128] + NF // 2 - NS // 2
        fr = np.stack([xp[NS + i: NS + i + NS] for i in a])
        out.append((np.abs(np.fft.rfft(fr * w[None, :, None], axis=1)) ** 2).sum(-1).astype(np.float32))
    return np.concatenate(out), (idx + NF / 2) / SR


def attack_db(x):
    """``[F, ABANDS]`` dB of a 256-point Hann STFT (hop 120, channels summed), and the frames' centres (s)."""
    w = np.hanning(NA)
    idx = np.arange(0, len(x) - NA + 1, HOPA)
    f = np.fft.rfftfreq(NA, 1 / SR)
    M = np.stack([((f >= lo) & (f < hi)).astype(np.float32) for lo, hi in ABANDS], 1)
    fr = np.lib.stride_tricks.sliding_window_view(x, NA, axis=0)[idx]  # [F, ch, NA]
    P = (np.abs(np.fft.rfft(fr * w, axis=-1)) ** 2).sum(1)
    return (10 * np.log10(P @ M + 1e-12)).astype(np.float32), (idx + NA / 2) / SR


def partial_regions(freqs, n=NP):
    """First and last bin ``[88, NP]`` of each partial's region on the ``NS`` grid (``error_predict``'s tolerance);
    -1 where the partial is beyond 0.45 SR."""
    df = SR / NS
    f = freqs[:, :n]
    tol = np.maximum(PARTIAL_TOL_BINS * df, PARTIAL_TOL_REL * f)
    lo, hi = np.ceil((f - tol) / df).astype(int), np.floor((f + tol) / df).astype(int)
    bad = (f <= 0) | (f >= 0.45 * SR)
    lo[bad], hi[bad] = -1, -1
    return lo, hi


def partial_gaps(freqs):
    """The bins between each partial's region and its neighbours' of the same key: ``(left, right)`` each a pair of
    ``[88, NP]`` first / last bins (empty when first > last); partial 1's left gap is as wide as its right one."""
    lo, hi = partial_regions(freqs, NP + 1)
    rl, rh = hi[:, :NP] + 1, np.where(lo[:, 1:] >= 0, lo[:, 1:] - 1, -2)
    ll = np.concatenate([lo[:, :1] - np.maximum(rh[:, :1] - rl[:, :1] + 1, 0), hi[:, :NP - 1] + 1], 1)
    lh = lo[:, :NP] - 1
    bad = lo[:, :NP] < 0
    for a, b in ((ll, lh), (rl, rh)):
        a[bad], b[bad] = 0, -1
        a[:] = np.maximum(a, 0)
    return (ll, lh), (rl, rh)


def presence(notes, sus_t, sus_v, times, tail=TAIL, cap=30.0):
    """``[F, 88]`` bool: the keys whose sound may still be in the room at piece times ``times``: from the strike until
    ``tail`` s after the key is up and the sustain pedal lifted since (at most ``cap`` s): the partials' owners are
    judged on this, as dampers and the room let a note ring on after ``context``'s sounding roll ends."""
    out = np.zeros((len(times), 88), bool)
    up = sus_t[np.r_[False, (sus_v[1:] < 64) & (sus_v[:-1] >= 64)]] if len(sus_t) > 1 else np.zeros(0)
    for pitch, on, off, _ in notes[(notes[:, 1] < times[-1]) & (notes[:, 1] > times[0] - cap)]:
        k = int(pitch) - 21
        if not 0 <= k < 88:
            continue
        nxt_up = up[up > off]
        ped = np.interp(off, sus_t, sus_v) >= 64 if len(sus_t) else False
        end = (off if not ped else (nxt_up[0] if len(nxt_up) else on + cap)) + tail
        out[(times >= on) & (times < min(end, on + cap)), k] = True
    return out


def strikes(notes, t0):
    """``[n, 4]`` (key 0-87, time from the clip's start, velocity, time of that key's next strike) of the notes struck
    in [t0 - last knot, t0 + CLIP)."""
    ok = (notes[:, 0] >= 21) & (notes[:, 0] <= 108)
    nt = notes[ok]
    nt = nt[np.argsort(nt[:, 1], kind="stable")]
    out = []
    for p, on, _, v in nt:
        if not t0 - KNOTS[-1][1] <= on < t0 + CLIP:
            continue
        same = nt[(nt[:, 0] == p) & (nt[:, 1] > on + 1e-3), 1]
        out.append((p - 21, on - t0, v, (same[0] if len(same) else 1e9) - t0))
    return np.array(out, dtype=np.float64).reshape(-1, 4)


def partial_curves(Pr, Pm, ftimes, ons, snd, km, lo, hi, gaps=None, present=None):
    """Per strike ``ons [n, 4]`` (``strikes``), knot and partial: the recording's and the render's power (dB, mean over
    the frames counted), the clip floor there (dB) and the frames counted ``[n, K, NP]`` (NaN where none). ``Pr, Pm
    [F, bins]``: ``long_power``; ``snd [F, 88]``: the keys sounding at those frames; ``km [88, bins]``: every key's
    partial regions (all its partials); ``present [F, 88]`` (``presence``; default ``snd``): the keys whose partial
    regions take a bin from the others. With ``gaps`` (``partial_gaps``), also how far each partial stands over the
    bins between it and its neighbours (dB per bin, recording and render; NaN without gap bins): the reading is the
    partial's own only where it stands well over them (else other sound in the region, as other notes' tails or
    undamped strings, dilutes it)."""
    n, K = len(ons), len(KNOTS)
    prr, prm = np.full((n, K, NP), np.nan, np.float32), np.full((n, K, NP), np.nan, np.float32)
    rec, ren = np.full((n, K, NP), np.nan, np.float32), np.full((n, K, NP), np.nan, np.float32)
    nfr = np.zeros((n, K, NP), np.uint8)
    fl_bin = np.percentile(Pr, 2, axis=0)
    fl_bin = np.convolve(fl_bin, np.ones(17) / 17, mode="same")
    cz = lambda a: np.concatenate([np.zeros(a.shape[:-1] + (1,)), np.cumsum(a, -1)], -1)
    cr, cm, cf = cz(Pr.astype(np.float64)), cz(Pm.astype(np.float64)), cz(fl_bin)
    kmf = km.astype(np.float32)
    present = (snd > 0) if present is None else present | (snd > 0)
    cnt = present.astype(np.float32) @ kmf  # [F, bins] present keys with a partial region there
    fl = np.full((n, NP), np.nan, np.float32)
    for i, (k, ton, _, nxt) in enumerate(ons):
        k = int(k)
        l, h = lo[k], hi[k]
        okp = l >= 0
        fl[i, okp] = 10 * np.log10(cf[h[okp] + 1] - cf[l[okp]] + 1e-12)
        dt = ftimes - ton
        live = (dt >= KNOTS[0][0]) & (dt < KNOTS[-1][1]) & (ftimes + NS / 2 / SR <= nxt) & (snd[:, k] > 0)
        fs = np.nonzero(live)[0]
        if not len(fs) or not okp.any():
            continue
        other = (cnt[fs] - kmf[k][None]) > 0.5  # own key is sounding at these frames
        co = cz(other.astype(np.float32))
        li, hj = np.where(okp, l, 0), np.where(okp, h, 0)
        own = ((co[:, hj + 1] - co[:, li]) == 0) & okp[None]  # [f, NP]
        pr = cr[fs][:, hj + 1] - cr[fs][:, li]
        pm = cm[fs][:, hj + 1] - cm[fs][:, li]
        kn = np.searchsorted([a for a, _ in KNOTS], dt[fs], side="right") - 1  # knot of each frame
        if gaps is not None:
            gr = gm = 0.0
            gn = np.zeros(NP)
            for a, b in gaps:
                a, b = a[k], b[k]
                w = np.maximum(b - a + 1, 0)
                aa, bb = np.where(w > 0, a, 0), np.where(w > 0, b, -1)
                gr = gr + (cr[fs][:, bb + 1] - cr[fs][:, aa]) * (w > 0)
                gm = gm + (cm[fs][:, bb + 1] - cm[fs][:, aa]) * (w > 0)
                gn = gn + w
            width = np.where(okp, h - l + 1, 1)
        for j in range(K):
            m = own & (kn == j)[:, None]
            c = m.sum(0)
            ok = c > 0
            if ok.any():
                rec[i, j, ok] = 10 * np.log10((pr * m).sum(0)[ok] / c[ok] + 1e-12)
                ren[i, j, ok] = 10 * np.log10((pm * m).sum(0)[ok] / c[ok] + 1e-12)
                nfr[i, j] = np.minimum(c, 255)
                if gaps is not None:
                    g_ok = ok & (gn > 1)
                    for out, pw, gw in ((prr, pr, gr), (prm, pm, gm)):
                        out[i, j, g_ok] = 10 * np.log10(((pw * m).sum(0) / width)[g_ok] /
                                                        ((gw * m).sum(0)[g_ok] / gn[g_ok] + 1e-20) + 1e-20)
    return rec, ren, np.broadcast_to(fl[:, None], rec.shape).copy(), nfr, prr, prm


def measure_clip(xr, xm, z, t0, km, lo, hi, gaps):
    """Both measures and the rolls for one clip (recording ``xr``, render ``xm`` ``[T, ch]``, piece MIDI ``z``)."""
    Pr, ftimes = long_power(xr)
    Pm, _ = long_power(xm)
    F = len(ftimes)
    hop = HOP / SR
    te = t0 + ftimes[0] + (np.arange(EXT + F) - EXT) * hop
    h20, on20, snd20 = context(z["notes"], z["sustain_t"], z["sustain_v"], z["soft_t"], z["soft_v"], te, hop)
    ons = strikes(z["notes"], t0)
    pres = presence(z["notes"], z["sustain_t"], z["sustain_v"], t0 + ftimes)
    rec, ren, fl, nfr, prr, prm = partial_curves(Pr, Pm, ftimes, ons, snd20[EXT:], km, lo, hi, gaps, pres)
    ar, at = attack_db(xr)
    am, _ = attack_db(xm)
    ta = t0 + at[0] + (np.arange(EXTA + len(at)) - EXTA) * HOPA / SR
    h5, on5, snd5 = context(z["notes"], z["sustain_t"], z["sustain_v"], z["soft_t"], z["soft_v"], ta, HOPA / SR)
    return {"ons": ons, "o_rec": rec, "o_ren": ren, "o_fl": fl, "o_nfr": nfr, "o_prr": prr, "o_prm": prm,
            "on20": on20, "snd20": snd20, "ped20": h20[:, -2:].astype(np.float16),
            "rec_a": ar.astype(np.float16), "ren_a": am.astype(np.float16),
            "on5": on5, "snd5": snd5, "ped5": h5[:, -2:].astype(np.float16)}


def slots(args, pieces):
    from pianonn import measures as M

    rng = np.random.default_rng(args.seed)
    sl = [(p, t) for p in pieces for t in np.arange(M.WARMUP + 1.0, p["duration"] - CLIP - 1.0, CLIP)]
    pick = rng.permutation(len(sl))[: int(args.hours * 3600 / CLIP)]
    return sorted((sl[i] for i in pick), key=lambda s: (s[0]["id"], s[1]))


def setup(args):
    import torch

    from pianonn import measures as M
    from pianonn.config import year_to_condition
    from pianonn.render import load_variant

    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    lab, model, _ = load_variant(args.model, device=dev)
    model.strike_on = False  # identical inputs give an identical render
    freqs = M.partial_table(model, year_to_condition(2018), dev)
    lo, hi = partial_regions(freqs)
    with open(os.path.join(args.data, "index.json")) as f:
        pieces = [p for p in json.load(f) if p["year"] == 2018]
    return dev, lab, model, key_partial_masks(freqs), lo, hi, partial_gaps(freqs), freqs, pieces


def render(args):
    from pianonn import measures as M

    os.makedirs(args.out, exist_ok=True)
    dev, lab, model, km, lo, hi, gaps, freqs, pieces = setup(args)
    np.save(os.path.join(args.out, "freqs.npy"), freqs)
    sl = slots(args, pieces)
    if args.sets:  # the same draw, only the clips of these splits (to measure a changed model on the held-out clips)
        sl = [s for s in sl if s[0]["split"] in args.sets]
    print(f"{len(sl)} clips of {CLIP:g} s from {len({s[0]['id'] for s in sl})} pieces", flush=True)
    midi = {}
    for c0 in range(0, len(sl), args.chunk):
        path = os.path.join(args.out, f"data_{c0 // args.chunk:03d}.npz")
        if os.path.exists(path):
            continue
        part = sl[c0: c0 + args.chunk]
        ev = [{"piece": p["id"], "onset": float(t)} for p, t in part]
        clips = M.render_clips(args.data, ev, [(lab, model, False)], model.cfg, dev, pre=0.0, post=CLIP, batch=4)
        acc = {}
        for i, (p, t0) in enumerate(part):
            if p["id"] not in midi:
                with np.load(os.path.join(args.data, p["midi"])) as z:
                    midi[p["id"]] = {k: z[k] for k in z.files}
            xr, xm = clips["recording"][i], clips[lab][i]
            d = measure_clip(xr, xm, midi[p["id"]], t0, km, lo, hi, gaps)
            d["o_clip"] = np.full(len(d["ons"]), c0 + i, np.int32)
            d |= {"piece": p["id"], "split": p["split"], "t0": t0,
                  "e_rec": float(np.sum(xr ** 2)), "e_ren": float(np.sum(xm ** 2)), "clip": c0 + i}
            for k, v in d.items():
                acc.setdefault(k, []).append(v)
        per_onset = ("ons", "o_rec", "o_ren", "o_fl", "o_nfr", "o_prr", "o_prm", "o_clip")
        out = {k: (np.concatenate(v) if k in per_onset else np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v))
               for k, v in acc.items()}
        for k in ("o_rec", "o_ren", "o_fl", "o_prr", "o_prm"):
            out[k] = out[k].astype(np.float16)
        np.savez_compressed(path, **out)
        print(f"chunk {c0 // args.chunk}: {c0 + len(part)} / {len(sl)} clips, {len(out['ons'])} strikes", flush=True)


def check(args):
    """Known changes through the renderer: the partial measure of changed − unchanged."""
    import torch

    from pianonn import measures as M

    dev, lab, model, km, lo, hi, gaps, _, pieces = setup(args)
    sl = slots(args, pieces)
    rng = np.random.default_rng(1)
    sl = [sl[i] for i in sorted(rng.choice(len(sl), args.clips, replace=False))]
    ev = [{"piece": p["id"], "onset": float(t)} for p, t in sl]
    base = M.render_clips(args.data, ev, [(lab, model, False)], model.cfg, dev, pre=0.0, post=CLIP, batch=4)[lab]
    modes0 = model.physics.modes
    decay = 6.0 * np.log(10) / 20  # 6 dB/s more, as an amplitude rate (1/s)

    def modes(ki, *a, **k):
        out = modes0(ki, *a, **k)
        if not k.get("phantoms", True):  # the sympathetic bank's strings: unchanged
            return out
        out = dict(out)
        P = out["freq"].shape[2]
        g = torch.ones(P, device=dev)
        g[2] = 10 ** (3 / 20)
        g = g.expand(*ki.shape, P).clone()
        g[..., 9] = torch.where(ki < 39, 10 ** (-4 / 20), 1.0)  # partial 10 of keys below C4 (MIDI 60 = key 39)
        g = g[..., None]  # [B, N, P, 1]
        out["amp"] = out["amp"] * g
        if "bus_amp" in out:
            out["bus_amp"] = out["bus_amp"] * torch.broadcast_to(g, out["freq"].shape)[..., None, None]
        da = torch.zeros(P, device=dev)
        da[5] = decay
        out["alpha"] = out["alpha"] + da[:, None]
        return out

    model.physics.modes = modes
    try:
        changed = M.render_clips(args.data, ev, [(lab, model, False)], model.cfg, dev, pre=0.0, post=CLIP, batch=4)[lab]
    finally:
        model.physics.modes = modes0
    names = ("partial 3 (+3 dB)", "partial 6 (-6 dB/s)", "partial 10, keys < C4 (-4 dB)", "partial 10, keys >= C4 (0)",
             "the other partials (0)")
    rules = {"sounding keys own their regions (context's roll)": False,
             f"present keys own them (until {TAIL:g} s after key and pedal are up)": True}
    proms = (None, 3.0, 6.0, PROM)
    rows = {(r, q): {n: [] for n in names} for r in rules for q in proms}
    for (p, t0), xb, xc in zip(sl, base, changed):
        with np.load(os.path.join(args.data, p["midi"])) as z:
            z = {k: z[k] for k in z.files}
        Pc, ft = long_power(xc)
        Pb, _ = long_power(xb)
        hop = HOP / SR
        te = t0 + ft[0] + (np.arange(EXT + len(ft)) - EXT) * hop
        _, _, snd = context(z["notes"], z["sustain_t"], z["sustain_v"], z["soft_t"], z["soft_v"], te, hop)
        ons = strikes(z["notes"], t0)
        low = ons[:, 0] < 39
        for r, strict in rules.items():
            pres = presence(z["notes"], z["sustain_t"], z["sustain_v"], t0 + ft) if strict else None
            c, b, fl, _, prc, prb = partial_curves(Pc, Pb, ft, ons, snd[EXT:], km, lo, hi, gaps, pres)
            for q in proms:
                ok = (c > fl + 10) & (b > fl + 10)
                if q is not None:
                    ok &= (prc >= q) & (prb >= q)
                d = np.where(ok, c - b, np.nan)
                rr = rows[(r, q)]
                rr[names[0]].append(d[:, :, 2])
                rr[names[1]].append(d[:, :, 5])
                rr[names[2]].append(d[low][:, :, 9])
                rr[names[3]].append(d[~low][:, :, 9])
                rr[names[4]].append(d[:, :, [0, 1, 3, 4, 6, 7, 8, 10, 11, 15, 20, 30]].transpose(0, 2, 1)
                                    .reshape(-1, len(KNOTS)))
    L = ["# Known changes through the renderer: the partial measure (changed − unchanged, dB)", "",
         f"`{args.model}`, {len(sl)} clips: rendered as is and with partial 3 at +3 dB, partial 6 decaying 6 dB/s "
         "faster, partial 10 of the keys below C4 at -4 dB. Readings with both levels over the clip floor + 10 dB; "
         "median [quartiles] (n) per knot (s after the strike). On isolated notes (`scratch`, C1-C3, pedal up or down) "
         "the measure reads +3.00, -4.00 and, for partial 6, about -0.55 / -1.2 / -2.5 / -5.2 dB at the first four "
         "knots (the long window's smear puts them a little under -6 dB/s times the knot's mean frame time).", ""]
    base_n = None
    for r in rules:
        for q in proms:
            rr = rows[(r, q)]
            n_other = int(np.isfinite(np.concatenate(rr[names[4]])).sum())
            base_n = base_n or n_other
            L += [f"## {r}; " + ("any prominence" if q is None else f"the partial {q:g} dB over the bins beside it in "
                                 "both") + f" ({100 * n_other / base_n:.0f} % of the readings)", "",
                  "| | " + " | ".join(f"{a:g}-{b:g} s" for a, b in KNOTS) + " |", "|---|" + "---|" * len(KNOTS)]
            for name in names:
                d = np.concatenate(rr[name])
                cells = []
                for j in range(len(KNOTS)):
                    x = d[:, j][np.isfinite(d[:, j])]
                    cells.append(f"{np.median(x):+.2f} [{np.percentile(x, 25):+.2f}, {np.percentile(x, 75):+.2f}] "
                                 f"({len(x)})" if len(x) else "-")
                L.append(f"| {name} | " + " | ".join(cells) + " |")
            L.append("")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------ fitting

def load(out):
    parts = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(out, "data_*.npz")))]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    g = np.zeros(len(D["piece"]))
    for i, pid in enumerate(D["piece"]):  # the render's level per piece: energy ratio over the piece's other clips
        o = (D["piece"] == pid) & (np.arange(len(g)) != i)
        g[i] = 10 * np.log10(D["e_rec"][o].sum() / D["e_ren"][o].sum()) if o.any() else np.nan
    D["gain"] = np.where(np.isfinite(g), g, np.nanmedian(g))  # a piece with one clip: the median piece's level
    row = {c: i for i, c in enumerate(D["clip"])}
    D["o_row"] = np.array([row[c] for c in D["o_clip"]])
    return D


def _causal_trunk(ch, w, layers):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Trunk(nn.Module):
        """Dilated causal convolutions (kernel 3, dilations 1 .. 2^(layers-1)) plus a short causal branch."""

        def __init__(self):
            super().__init__()
            self.convs = nn.ModuleList([nn.Conv1d(ch if i == 0 else w, w, 3, dilation=2 ** i) for i in range(layers)])
            self.short = nn.ModuleList([nn.Conv1d(ch if i == 0 else w, w, 5, dilation=2 ** i) for i in range(4)])

        def forward(self, x):
            h, s = x, x
            for i, c in enumerate(self.convs):
                h = F.gelu(c(F.pad(h, (2 * 2 ** i, 0))))
            for i, c in enumerate(self.short):
                s = F.gelu(c(F.pad(s, (4 * 2 ** i, 0))))
            return h + s

    return Trunk()


def _features(on, snd, ped):
    """``[B, 178, T]`` float from uint8 rolls ``[B, T, 88]`` and pedals ``[B, T, 2]`` (``roll_features``' layout)."""
    import torch

    x = torch.cat([on.float() / 127, snd.float() / 127, ped.float()], -1)  # the pedals are already / 127
    return x.transpose(1, 2)


def _split_rows(D):
    train = D["split"] == "train"
    rng = np.random.default_rng(0)
    tp = np.unique(D["piece"][train])
    es = train & np.isin(D["piece"], rng.choice(tp, max(1, len(tp) // 10), replace=False))
    return np.nonzero(train & ~es)[0], np.nonzero(es)[0], np.nonzero(~train)[0]


def _train(net, params, batches_fn, loss_fn, idx, es_ix, max_epochs, patience, dev, label):
    import torch

    opt = torch.optim.Adam(params, 1e-3)
    best, state, bad = np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        for b in batches_fn(idx[np.random.default_rng(ep).permutation(len(idx))], 16):
            loss = loss_fn(b)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            num = den = 0.0
            for b in batches_fn(es_ix, 32):
                r = loss_fn(b, total=True)
                if r is not None:
                    num, den = num + r[0], den + r[1]
        v = num / max(den, 1)
        print(f"{label} epoch {ep + 1}: early-stopping mse {v:.3f}", flush=True)
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()


def fit(args):
    import torch
    from torch import nn

    D = load(args.out)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    idx, es_ix, held = _split_rows(D)
    L = [f"# The physics' error at two resolutions: what a predictor that sees only the past explains", "",
         f"Data `{args.out}`: {len(D['clip'])} clips of {CLIP:g} s, {len(D['ons'])} strikes; fitted on {len(idx)} "
         f"training clips (early stopping on {len(es_ix)}), judged on {len(held)} validation + test clips. Share: "
         "1 − mse / variance around the training mean of each target.", ""]

    # ---- per-note partial curves
    K = len(KNOTS)
    g = D["gain"][D["o_row"]][:, None, None]
    rec, ren, fl = (D[k].astype(np.float32) for k in ("o_rec", "o_ren", "o_fl"))
    prr, prm = D["o_prr"].astype(np.float32), D["o_prm"].astype(np.float32)
    valid = np.isfinite(rec) & (rec > fl + 10) & (ren + g > fl + 10)
    if args.prom is not None:
        valid &= (prr >= args.prom) & (prm >= args.prom)
    y = np.where(valid, rec - ren - g, np.nan).astype(np.float32)
    ons = D["ons"]
    ftimes0 = NF / 2 / SR
    T20 = D["on20"].shape[1]
    j_on = np.clip(EXT + np.round((ons[:, 1] - ftimes0) / (HOP / SR)), 0, T20 - 1).astype(int)
    j_kn = np.clip(EXT + np.round((ons[:, 1:2] + KT[None] - ftimes0) / (HOP / SR)), 0, T20 - 1).astype(int)
    rows_of = {}
    for i, r in enumerate(D["o_row"]):
        rows_of.setdefault(r, []).append(i)
    rows_of = {r: np.array(v) for r, v in rows_of.items()}
    tr_on = np.concatenate([rows_of.get(r, np.zeros(0, int)) for r in idx])
    mu = np.nanmean(y[tr_on], 0)  # [K, NP]
    mu = np.where(np.isfinite(mu), mu, 0.0)
    print(f"partial targets: {np.isfinite(y).sum()} valid of {y.size} ({len(ons)} strikes)", flush=True)

    class Head(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.key = nn.Embedding(88, 32)
            self.knot = nn.Embedding(K, 8)
            self.mlp = nn.Sequential(nn.Linear(w + 32 + 8 + 1, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                     nn.Linear(256, NP))

        def forward(self, h, key, vel):  # h [n, K, w]
            n = h.shape[0]
            kn = self.knot.weight[None].expand(n, K, -1)
            ke = self.key(key)[:, None].expand(-1, K, -1)
            return self.mlp(torch.cat([h, ke, kn, (vel / 127)[:, None, None].expand(-1, K, 1)], -1))

    Yt = torch.tensor(np.nan_to_num(y - mu[None], nan=0.0))
    Mt = torch.tensor(np.isfinite(y), dtype=torch.float32)
    mu_t = torch.tensor(mu, dtype=torch.float32, device=dev)

    def clip_batches(rows, bs):
        for s in range(0, len(rows), bs):
            yield rows[s: s + bs]

    def make(mode):
        trunk = _causal_trunk(178, args.width, 7).to(dev)
        head = Head(args.width).to(dev)
        net = nn.ModuleDict({"trunk": trunk, "head": head})

        def run(rows):
            x = _features(torch.tensor(D["on20"][rows]), torch.tensor(D["snd20"][rows]),
                          torch.tensor(D["ped20"][rows].astype(np.float32))).to(dev)
            h = trunk(x)  # [b, w, T]
            oi = np.concatenate([rows_of.get(rr, np.zeros(0, int)) for rr in rows])
            if not len(oi):
                return None, oi
            bi = torch.tensor(np.concatenate([np.full(len(rows_of.get(rr, [])), j) for j, rr in enumerate(rows)]),
                              device=dev).long()
            fr = torch.tensor(np.repeat(j_on[oi][:, None], K, 1) if mode == "strike" else j_kn[oi], device=dev)
            hk = h.transpose(1, 2)[bi[:, None], fr]  # [n, K, w]
            return head(hk, torch.tensor(ons[oi, 0], device=dev).long(),
                        torch.tensor(ons[oi, 2], dtype=torch.float32, device=dev)), oi

        def loss_fn(rows, total=False):
            p, oi = run(rows)
            if p is None:
                return None
            m, t = Mt[oi].to(dev), Yt[oi].to(dev)
            se = ((p - t) ** 2 * m).sum()
            if total:
                return float(se), float(m.sum())
            return se / m.sum().clamp(min=1)

        _train(net, net.parameters(), clip_batches, loss_fn, idx, es_ix, args.max_epochs, args.patience, dev, mode)

        def predict(rows):
            out = np.full(y.shape, np.nan, np.float32)
            with torch.no_grad():
                for b in clip_batches(rows, 32):
                    p, oi = run(b)
                    if p is not None:
                        out[oi] = (p + mu_t).cpu().numpy()
            return out

        return predict, net

    ho = np.concatenate([rows_of.get(r, np.zeros(0, int)) for r in held])
    yh = y[ho]

    def share(pred, sel=None):
        ok = np.isfinite(yh) & np.isfinite(pred)
        if sel is not None:
            ok &= sel
        num = np.where(ok, (yh - pred) ** 2, 0).sum()
        den = np.where(ok, (yh - mu[None]) ** 2, 0).sum()
        return (1 - num / den if den > 0 else np.nan), int(ok.sum())

    preds = {}
    for mode in ("strike", "knot"):
        predict, net = make(mode)
        preds[mode] = predict(held)[ho]
        torch.save({"state": net.state_dict(), "mu": mu, "mode": mode, "width": args.width, "prom": args.prom},
                   os.path.join(args.out, f"partials_{mode}.pt"))
        print(f"{mode}: held-out share {share(preds[mode])[0]:.3f}", flush=True)
    # a level and a decay per partial: the strike predictor's varying part (its curve less the training mean) projected
    # on [1, t] over the knots; how well a line carries the mean curve itself is reported below
    A = np.stack([np.ones(K), KT], 1)
    proj = A @ np.linalg.pinv(A)  # [K, K]
    preds["strike, level + decay"] = mu[None] + np.einsum("jk,nkp->njp", proj, preds["strike"] - mu[None])
    if args.band_predictor:
        preds["band predictor (20 ms, 1/3 oct.)"] = band_baseline(args, D, held, ho, j_kn, y, tr_on, idx, rows_of,
                                                                  dev)
    rec_names = list(preds)
    keys = ons[ho, 0]
    groups = {"partial 1": np.s_[0:1], "2-4": np.s_[1:4], "5-10": np.s_[4:10], "11-20": np.s_[10:20],
              "21-48": np.s_[20:48]}
    regs = {"A0-B1": (0, 15), "C2-B3": (15, 39), "C4-B5": (39, 63), "C6-C8": (63, 88)}
    L += ["## Per note: the partials' levels after the strike (long window)", "",
          f"Targets: {int(np.isfinite(yh).sum())} held-out (strike, knot, partial) readings. Share explained:", "",
          "| predictor | all | " + " | ".join(f"{a:g}-{b:g} s" for a, b in KNOTS) + " | " + " | ".join(groups)
          + " | " + " | ".join(regs) + " |", "|---|---|" + "---|" * (K + len(groups) + len(regs))]
    for name in rec_names:
        p = preds[name]
        cells = [f"{share(p)[0]:.3f}"]
        for j in range(K):
            sel = np.zeros(yh.shape, bool)
            sel[:, j] = True
            cells.append(f"{share(p, sel)[0]:.3f}")
        for gs in groups.values():
            sel = np.zeros(yh.shape, bool)
            sel[:, :, gs] = True
            cells.append(f"{share(p, sel)[0]:.3f}")
        for a, b in regs.values():
            sel = np.zeros(yh.shape, bool)
            sel[(keys >= a) & (keys < b)] = True
            cells.append(f"{share(p, sel)[0]:.3f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    sd = np.sqrt(np.nanmean((yh - mu[None]) ** 2))
    psd = np.sqrt(np.nanmean(np.where(np.isfinite(yh), (preds["strike"] - mu[None]) ** 2, np.nan)))
    dev_line = np.sqrt(np.mean((mu - proj @ mu) ** 2, 0))  # [NP]: the mean curve less its best line, rms over knots
    L += ["", f"The training mean's curve less its best level + decay line: {np.median(dev_line):.2f} dB rms (median "
          f"over partials; largest {dev_line.max():.2f}, partial {int(np.argmax(dev_line)) + 1})."]
    L += ["", f"The error's spread around the mean: {sd:.2f} dB rms; the strike predictor's varying part: {psd:.2f} dB "
          "rms. Training mean per knot (dB, partials 1 / 2-4 / 5-10 / 11-20 / 21-48): "
          + "; ".join(f"{a:g} s: " + " / ".join(f"{np.mean(mu[j, gs]):+.1f}" for gs in groups.values())
                      for j, (a, _) in enumerate(KNOTS)), ""]
    print("\n".join(L[-len(rec_names) - 4:]), flush=True)

    # ---- the attack (short window)
    L += attack_fit(args, D, idx, es_ix, held, dev)
    with open(os.path.join(args.out, "fit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", os.path.join(args.out, "fit.md"))


def band_baseline(args, D, held, ho, j_kn, y, tr_on, idx, rows_of, dev):
    """The band predictor's error at each held-out (strike, knot, partial): its partials' band containing the
    partial, at the knot's centre frame; recentred so its training mean per target is the targets'."""
    import torch

    from error_correct import Net

    st = torch.load(args.band_predictor, map_location="cpu", weights_only=False)
    net = Net(st["ch"], len(st["mean"]), st["width"], st.get("causal", False), st.get("lookahead", 0)).to(dev).eval()
    net.load_state_dict(st["state"])
    mean = torch.tensor(st["mean"], dtype=torch.float32, device=dev)
    freqs = np.load(os.path.join(args.out, "freqs.npy"))[:, :NP]
    edges = np.array([lo for lo, _ in BANDS] + [BANDS[-1][1]])
    band_of = np.clip(np.searchsorted(edges, freqs, side="right") - 1, 0, len(BANDS) - 1)  # [88, NP]
    ons = D["ons"]
    out = np.full(y.shape, np.nan, np.float32)

    def run(rows):
        with torch.no_grad():
            for s in range(0, len(rows), 32):
                rr = rows[s: s + 32]
                x = _features(torch.tensor(D["on20"][rr]), torch.tensor(D["snd20"][rr]),
                              torch.tensor(D["ped20"][rr].astype(np.float32))).to(dev)
                p = (net(x) + mean[None, :, None])[:, : len(BANDS)].cpu().numpy()  # partials' bands [b, 21, T]
                for j, r in enumerate(rr):
                    oi = rows_of.get(r, np.zeros(0, int))
                    if len(oi):
                        k = ons[oi, 0].astype(int)
                        out[oi] = p[j][band_of[k][:, None, :], j_kn[oi][:, :, None]]
    run(np.asarray(held))
    run(np.asarray(idx))
    shift = np.nanmean(y[tr_on] - out[tr_on], 0)
    return (out + np.where(np.isfinite(shift), shift, 0.0)[None])[ho]


def attack_fit(args, D, idx, es_ix, held, dev):
    import torch
    from torch import nn

    ra, ma = D["rec_a"].astype(np.float32), D["ren_a"].astype(np.float32)
    g = D["gain"][:, None, None]
    fl = {pid: np.percentile(ra[D["piece"] == pid].reshape(-1, len(ABANDS)), 2, axis=0) for pid in np.unique(D["piece"])}
    fl = np.stack([fl[p] for p in D["piece"]])[:, None, :]
    valid = (ra > fl + 10) & (ma + g > fl + 10)
    y = np.where(valid, ra - ma - g, np.nan).astype(np.float32)  # [C, F2, bands]
    mu = np.nanmean(y[idx].reshape(-1, len(ABANDS)), 0)
    Yt = torch.tensor(np.nan_to_num(y - mu, nan=0.0))
    Mt = torch.tensor(np.isfinite(y), dtype=torch.float32)
    F2 = y.shape[1]
    trunk = _causal_trunk(178, args.width, 9).to(dev)
    out = nn.Conv1d(args.width, len(ABANDS), 1).to(dev)
    net = nn.ModuleDict({"trunk": trunk, "out": out})

    def run(rows):
        x = _features(torch.tensor(D["on5"][rows]), torch.tensor(D["snd5"][rows]),
                      torch.tensor(D["ped5"][rows].astype(np.float32))).to(dev)
        return out(trunk(x))[:, :, EXTA:EXTA + F2].transpose(1, 2)  # [b, F2, bands]

    def batches(rows, bs):
        for s in range(0, len(rows), bs):
            yield rows[s: s + bs]

    def loss_fn(rows, total=False):
        p = run(rows)
        m, t = Mt[rows].to(dev), Yt[rows].to(dev)
        se = ((p - t) ** 2 * m).sum()
        return (float(se), float(m.sum())) if total else se / m.sum().clamp(min=1)

    _train(net, net.parameters(), batches, loss_fn, idx, es_ix, args.max_epochs, args.patience, dev, "attack")
    torch.save({"state": net.state_dict(), "mu": mu, "width": args.width}, os.path.join(args.out, "attack.pt"))
    with torch.no_grad():
        P = np.concatenate([run(b).cpu().numpy() for b in batches(held, 16)]) + mu
    yh = y[held]
    # time since the latest strike (any key) and its velocity, per frame
    vel = D["on5"][held].max(-1)  # [H, EXTA + F2]: the loudest strike per frame, over the frames before too
    T = vel.shape[1]
    last = np.maximum.accumulate(np.where(vel > 0, np.arange(T)[None], -10 ** 6), axis=1)
    lv = np.take_along_axis(vel, np.clip(last, 0, None), 1)[:, EXTA:EXTA + F2]
    age = ((np.arange(T)[None] - last) * HOPA / SR * 1000)[:, EXTA:EXTA + F2]  # ms

    def share(sel):
        ok = np.isfinite(yh) & sel[..., None]
        num = np.where(ok, (yh - P) ** 2, 0).sum(0).sum(0)
        den = np.where(ok, (yh - mu) ** 2, 0).sum(0).sum(0)
        return (1 - num.sum() / den.sum() if den.sum() > 0 else np.nan), np.where(den > 0, 1 - num / np.maximum(
            den, 1e-9), np.nan)

    allf = np.ones(age.shape, bool)
    s_all, b_all = share(allf)
    s_on, b_on = share(age < 100)
    s_off, _ = share(age >= 100)
    L = ["## The attack: 5 ms frames (short window)", "",
         f"Targets: {int(np.isfinite(yh).sum())} held-out (frame, band) readings, floor + 10 dB. Share explained: all "
         f"frames {s_all:.3f}; frames within 100 ms of a strike {s_on:.3f}; later frames {s_off:.3f}.", "",
         "| band | " + " | ".join(f"{lo:g}-{hi:g} Hz" for lo, hi in ABANDS) + " |", "|---|" + "---|" * len(ABANDS),
         "| share, all | " + " | ".join(f"{x:.3f}" for x in b_all) + " |",
         "| share, < 100 ms | " + " | ".join(f"{x:.3f}" for x in b_on) + " |", "",
         "Mean error against the time since the latest strike (dB, held-out; measured / predicted), by that strike's "
         "velocity:", ""]
    bins = [(0, 5), (5, 10), (10, 20), (20, 35), (35, 60), (60, 100), (100, 300), (300, 10 ** 9)]
    for vlo, vhi, vname in ((1, 60, "velocity < 60"), (60, 128, "velocity >= 60")):
        L += [f"{vname}:", "", "| ms after | " + " | ".join(f"{lo:g}-{hi:g} Hz" for lo, hi in ABANDS) + " |",
              "|---|" + "---|" * len(ABANDS)]
        for a, b in bins:
            sel = (age >= a) & (age < b) & (lv >= vlo) & (lv < vhi)
            cells = []
            for j in range(len(ABANDS)):
                ok = sel & np.isfinite(yh[..., j])
                cells.append(f"{np.mean(yh[..., j][ok]):+.1f} / {np.mean(P[..., j][ok]):+.1f}" if ok.sum() > 50 else "-")
            L.append(f"| {a}-{b if b < 10 ** 8 else '...'} | " + " | ".join(cells) + " |")
        L.append("")
    print("\n".join(L), flush=True)
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("render", "check", "fit"))
    ap.add_argument("data", nargs="?")
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=16.0)
    ap.add_argument("--clips", type=int, default=48, help="check: clips rendered twice")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--sets", nargs="+", help="render: only the draw's clips of these splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--band-predictor", help="fit: an error_correct.py --split predictor as the coarse baseline")
    ap.add_argument("--prom", type=float, help="fit: count a partial's reading only where it stands this many dB "
                    "over the bins beside it (recording and render); default: every owned reading")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=4)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"render": render, "check": check, "fit": fit}[args.stage](args)


if __name__ == "__main__":
    main()

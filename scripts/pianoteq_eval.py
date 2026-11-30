"""Isolated notes, Pianoteq against a model, partial by partial (2026-11-11).

    python scripts/pianoteq_eval.py data/pianoteq/steinway_d_dry --mined runs/pianoteq/measure/mined.json \\
        --model fit=runs/pianoteq/fit1/best.pt:physics --out runs/pianoteq/fit1/eval

Strikes of the ``main`` set at the held-out velocities (50, 90 by default), every ``--key-step``-th key, all three
takes; the model renders each with ``--draws`` per-strike draws (its variation on) under the Pianoteq condition (15:
no hall, no floor). Both sides are read the same way at the key's measured partial frequencies (B and tuning from
``--mined``): each partial's level track (window ``WIN``, hop ``HOP``), and from it, per partial,

- ``level``: the level at 0.05-0.15 s re the note's total there (the spectrum's shape; dB);
- ``early`` / ``late``: the decay rate over 0.2-1.0 s and 1.5-5.0 s (dB/s, a line fitted to the track);
- ``beat``: the track's fluctuation around a smooth (quadratic) fit over 0.3-4 s, RMS dB (the beats' depth);
- ``beat_hz``: the fluctuation's dominant rate (Hz) where its depth is above 0.5 dB;

and per note ``attack`` (1/3-octave band levels at 0-40 ms re 60-200 ms, dB), ``noise`` (the energy between the
partials at 0.05-0.4 s re the partials' energy there, per octave, dB) and ``loud`` (the level at 0.05-0.4 s, dB, both
channels). Reports per register and partial group the median model - Pianoteq difference (model draws against the
takes, pooled), and the spread of each side; ``eval.npz`` holds every reading. ``--listen`` writes notes A/B WAVs.
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from pianonn.render import load_variant, render_notes  # noqa: E402

SR = 24000
WIN, HOP = 4096, 600  # 171 ms, 25 ms
N_PART = 16
FLOOR_DB = 80.0
GROUPS = {"1": (1, 1), "2-3": (2, 3), "4-6": (4, 6), "7-10": (7, 10), "11-16": (11, 16)}
REGISTERS = {"A0-B1": (21, 35), "C2-B2": (36, 47), "C3-B3": (48, 59), "C4-B4": (60, 71), "C5-B5": (72, 83),
             "C6-C8": (84, 108)}
THIRD = 100.0 * 2 ** (np.arange(-3, 20) / 3)  # 50 Hz .. 8 kHz
OCT = (125, 250, 500, 1000, 2000, 4000, 8000)
PRE = 0.1
DUR = 6.0  # s of the strike read (the key is held 6 s)


def partial_freqs(mined, key):
    v = mined["per_key"][str(key)]
    B = v["B"] if v.get("B") else None
    if B is None:  # beyond the measured keys: the nearest measured key's B, scaled as the Rigaud curve
        from pianonn.calibration import rigaud_B
        near = min((int(k) for k, w in mined["per_key"].items() if w.get("B")), key=lambda k: abs(k - key))
        B = mined["per_key"][str(near)]["B"] * rigaud_B(key) / rigaud_B(near)
    f1 = 440.0 * 2 ** ((key - 69) / 12 + v["cents"] / 1200)
    f0 = f1 / math.sqrt(1 + B)
    n = np.arange(1, N_PART + 1)
    return f0 * n * np.sqrt(1 + B * n * n)


def stft_power(x):
    """``[F, T]`` power summed over channels, hann window ``WIN``, hop ``HOP``; frame times at window centres."""
    x = np.atleast_2d(x)
    w = np.hanning(WIN)
    n = 1 + (x.shape[1] - WIN) // HOP
    idx = np.arange(WIN)[None] + HOP * np.arange(n)[:, None]
    P = sum(np.abs(np.fft.rfft(c[idx] * w, axis=1)) ** 2 for c in x).T
    return P, (np.arange(n) * HOP + WIN / 2) / SR


def tracks(x, freqs):
    P, t = stft_power(x)
    f = np.fft.rfftfreq(WIN, 1 / SR)
    df = f[1]
    out = np.full((len(freqs), len(t)), np.nan)
    for i, fr in enumerate(freqs):
        if fr > 0.45 * SR:
            continue
        lo, hi = int((fr - 2.5 * df) / df), int((fr + 2.5 * df) / df) + 1
        out[i] = 10 * np.log10(P[max(lo, 0):hi].sum(0) + 1e-20)
    # neither side has a noise floor: readings more than FLOOR_DB under the note's strongest partial are dropped
    out[out < np.nanmax(out) - FLOOR_DB] = np.nan
    return out, t, P


def line_rate(t, y, a, b):
    m = (t >= a) & (t <= b) & np.isfinite(y)
    if m.sum() < 4:
        return np.nan
    return np.polyfit(t[m], y[m], 1)[0]


def beat_measures(t, y, a=0.3, b=4.0):
    m = (t >= a) & (t <= b) & np.isfinite(y)
    if m.sum() < 20:
        return np.nan, np.nan
    tt, yy = t[m], y[m]
    r = yy - np.polyval(np.polyfit(tt, yy, 2), tt)
    depth = float(np.sqrt(np.mean(r ** 2)))
    spec = np.abs(np.fft.rfft(r * np.hanning(len(r)), 8 * len(r)))
    fr = np.fft.rfftfreq(8 * len(r), HOP / SR)
    k = 1 + int(np.argmax(spec[1:]))
    return depth, (float(fr[k]) if depth > 0.5 else np.nan)


def band_levels(x, a, b, centers):
    seg = np.atleast_2d(x)[:, int(a * SR):int(b * SR)]
    n = 1 << int(math.ceil(math.log2(max(seg.shape[1], 256))))
    P = sum(np.abs(np.fft.rfft(c * np.hanning(len(c)), n)) ** 2 for c in seg)
    f = np.fft.rfftfreq(n, 1 / SR)
    out = []
    for c in centers:
        m = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        out.append(10 * np.log10(P[m].sum() + 1e-20) if m.any() else np.nan)
    return np.array(out)


def noise_between(P, t, freqs, a=0.05, b=0.4):
    f = np.fft.rfftfreq(WIN, 1 / SR)
    df = f[1]
    m_t = (t >= a) & (t <= b)
    near = np.zeros(len(f), bool)
    f0 = freqs[0]
    # the tracked partials, then (beyond them) the last one's spacing continued: a mask, not a measurement
    allp = np.array(list(freqs) + list(np.arange(N_PART + 1, 400) * (freqs[-1] / N_PART)))
    for fr in allp[allp < 0.48 * SR]:
        near[max(int((fr - 3 * df) / df), 0):int((fr + 3 * df) / df) + 1] = True
    E = P[:, m_t].sum(1)
    out = []
    for c in OCT:
        band = (f >= c / math.sqrt(2)) & (f < c * math.sqrt(2)) & (f > 0.7 * f0)
        tot, btw = E[band].sum(), E[band & ~near].sum()
        out.append(10 * np.log10(btw / tot) if tot > 0 and btw > 0 else np.nan)
    return np.array(out)


def measure(x, freqs, t_on):
    """Readings of one strike (``x`` [ch, T] with the note-on at ``t_on`` s)."""
    x = np.atleast_2d(x)[:, int((t_on) * SR) - WIN // 2:]  # frame 0 centred on the note-on
    tr, t, P = tracks(x, freqs)
    t = t - WIN / 2 / SR
    ref = (t >= 0.05) & (t <= 0.15)
    lev = np.nanmean(tr[:, ref], 1)
    tot = 10 * np.log10(np.nansum(10 ** (lev / 10)))
    early = np.array([line_rate(t, y, 0.2, 1.0) for y in tr])
    late = np.array([line_rate(t, y, 1.5, 5.0) for y in tr])
    beats = np.array([beat_measures(t, y) for y in tr])
    xs = x[:, WIN // 2:]
    att = band_levels(xs, 0.0, 0.04, THIRD) - band_levels(xs, 0.06, 0.2, THIRD) + 10 * np.log10(0.14 / 0.04)
    loud = 10 * np.log10(np.mean(xs[:, int(0.05 * SR):int(0.4 * SR)] ** 2) + 1e-20)
    return {"level": lev - tot, "early": early, "late": late, "beat": beats[:, 0], "beat_hz": beats[:, 1],
            "attack": att, "noise": noise_between(P, t, freqs), "loud": np.array([loud])}


def strike_audio(root, r, cache):
    if r["file"] not in cache:
        cache[r["file"]] = sf.read(os.path.join(root, r["file"]), dtype="float64", always_2d=True)[0].T
    return cache[r["file"]][:, r["start"]:r["start"] + r["length"]]


def model_strike(model, r, cond, seed, residual=False):
    on = r["note_on"] / SR
    notes = np.array([[r["key"], on, on + r["hold"], r["vel"]]])
    pedals = {}
    for name in ("sustain", "sostenuto", "soft"):
        pedals[name + "_t"] = np.array([0.0])
        pedals[name + "_v"] = np.array([127.0 * r.get(name, 0.0)])
    x = render_notes(model, notes, pedals, condition=cond, tail=r["tail"], seed=seed, residual=residual, floor=False)
    return x.astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--mined", required=True)
    ap.add_argument("--model", action="append", required=True, help="label=checkpoint:physics|residual[:options]")
    ap.add_argument("--prepare", action="append", default=[], help="label: apply pianonn.pianoteq.prepare first "
                                                                   "(a MAESTRO checkpoint with Pianoteq's frequencies)")
    ap.add_argument("--cond", type=int, default=15)
    ap.add_argument("--vels", type=int, nargs="*", default=[50, 90])
    ap.add_argument("--key-step", type=int, default=3)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--listen", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    mined = json.load(open(a.mined))
    rows = [r for r in json.load(open(os.path.join(a.root, "index.json")))
            if r["set"] == "main" and r["vel"] in a.vels and (r["key"] - 21) % a.key_step == 0]
    cache = {}
    readings = {"pianoteq": []}
    meta = []
    for r in rows:
        f = partial_freqs(mined, r["key"])
        readings["pianoteq"].append(measure(strike_audio(a.root, r, cache), f, r["note_on"] / SR))
        meta.append((r["key"], r["vel"], r["take"]))
    labels = []
    for spec in a.model:
        label, model, use_res = load_variant(spec, device=dev, log=lambda *_: None)
        labels.append(label)
        if label in a.prepare:
            from pianonn.config import year_to_condition
            from pianonn.pianoteq import prepare
            prepare(model, mined, a.cond, year_to_condition(2018), log=print)
        model.eval()
        model.strike_on = True
        readings[label] = []
        for r in rows:
            f = partial_freqs(mined, r["key"])
            for d in range(a.draws):
                readings[label].append(measure(model_strike(model, r, a.cond, seed=1000 * r["take"] + d, residual=use_res), f,
                                               r["note_on"] / SR))
        if a.listen:
            listen(a, model, label, rows, cache, use_res)
        del model
        torch.cuda.empty_cache()

    meta = np.array(meta)
    np.savez(os.path.join(a.out, "eval.npz"), meta=meta, labels=np.array(labels),
             **{f"{lab}_{k}": np.array([d[k] for d in readings[lab]]) for lab in readings for k in readings[lab][0]})
    report(a, readings, labels, meta)


def report(a, readings, labels, meta):
    keys = meta[:, 0]
    lines = [f"# Isolated notes: Pianoteq vs {', '.join(labels)}", "",
             f"Main-set strikes at velocities {a.vels}, every {a.key_step}th key, {len(meta)} strikes (3 takes); "
             f"{a.draws} model draws per strike. Differences are medians of model - Pianoteq over the pooled "
             f"strikes of each register; spreads (in brackets) are the median over keys of the SD across takes or draws.", ""]

    def arr(lab, k):
        v = np.array([d[k] for d in readings[lab]])
        return v.reshape(len(meta), -1, *v.shape[1:]) if lab != "pianoteq" else v[:, None]

    def stat(k, sel_p=None):
        out = {}
        for lab in ["pianoteq"] + labels:
            v = arr(lab, k)  # [strikes, draws, ...]
            out[lab] = v if sel_p is None else v[..., sel_p[0] - 1:sel_p[1]]
        return out

    for k, title, unit in (("level", "spectrum shape: partial level at 0.05-0.15 s re the note", "dB"),
                           ("early", "early decay 0.2-1.0 s", "dB/s"), ("late", "late decay 1.5-5 s", "dB/s"),
                           ("beat", "beat depth (RMS fluctuation 0.3-4 s)", "dB")):
        lines += [f"## {title} ({unit})", "", "| register | " + " | ".join(
            f"{g}" for g in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
        for lab in labels:
            for reg, (lo, hi) in REGISTERS.items():
                sel = (keys >= lo) & (keys <= hi)
                cells = []
                for g, (p0, p1) in GROUPS.items():
                    s = stat(k, (p0, p1))
                    pt = np.nanmedian(s["pianoteq"][sel], axis=1)  # [strikes, partials in group]
                    md = np.nanmedian(s[lab][sel], axis=1)
                    d = np.nanmedian(md - pt)
                    cells.append(f"{d:+.1f} ({np.nanmedian(pt):.1f})" if np.isfinite(d) else "-")
                lines.append(f"| {lab} {reg} | " + " | ".join(cells) + " |")
        lines += ["", "Cells: model - Pianoteq (Pianoteq's own median).", ""]
    lines += ["## attack, noise and loudness", "", "| register | attack 250 Hz-1 kHz | attack 2-8 kHz | noise 500-2k | "
              "noise 4-8k | loudness | loudness sd Pianoteq / model |", "|---|---|---|---|---|---|---|"]
    third_lo = (THIRD >= 250) & (THIRD <= 1000)
    third_hi = (THIRD >= 2000) & (THIRD <= 8000)
    for lab in labels:
        for reg, (lo, hi) in REGISTERS.items():
            sel = (keys >= lo) & (keys <= hi)
            A = stat("attack")
            N = stat("noise")
            L = stat("loud")
            d_al = np.nanmedian(np.nanmedian(A[lab][sel][..., third_lo], 1) - np.nanmedian(A["pianoteq"][sel][..., third_lo], 1))
            d_ah = np.nanmedian(np.nanmedian(A[lab][sel][..., third_hi], 1) - np.nanmedian(A["pianoteq"][sel][..., third_hi], 1))
            d_nl = np.nanmedian(np.nanmedian(N[lab][sel][..., 2:5], 1) - np.nanmedian(N["pianoteq"][sel][..., 2:5], 1))
            d_nh = np.nanmedian(np.nanmedian(N[lab][sel][..., 5:7], 1) - np.nanmedian(N["pianoteq"][sel][..., 5:7], 1))
            d_l = np.nanmedian(np.nanmedian(L[lab][sel][..., 0], 1) - np.nanmedian(L["pianoteq"][sel][..., 0], 1))
            # strike-to-strike spread of the loudness: Pianoteq across its 3 takes, the model across its draws
            sd_p = np.nanmedian(np.nanstd(L["pianoteq"][sel][:, 0, 0].reshape(-1, 3), 1))
            sd_m = np.nanmedian(np.nanstd(L[lab][sel][..., 0], 1))
            lines.append(f"| {lab} {reg} | {d_al:+.1f} | {d_ah:+.1f} | {d_nl:+.1f} | {d_nh:+.1f} | {d_l:+.1f} | "
                         f"{sd_p:.2f} / {sd_m:.2f} |")
    lines += ["", "attack: band levels at 0-40 ms re 60-200 ms; noise: energy between the partials re all, 0.05-0.4 s.", ""]
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def listen(a, model, label, rows, cache, residual=False):
    """A/B per strike: Pianoteq's take 0, then the model's draw 0, for C1-C7 at the held-out velocities."""
    out = os.path.join(a.out, "listen")
    os.makedirs(out, exist_ok=True)
    seq = []
    gap = np.zeros((2, int(0.5 * SR)))
    for r in rows:
        if r["take"] != 0 or r["key"] % 12 != 0:
            continue
        x = strike_audio(a.root, r, cache)[:, :int(4.0 * SR)]
        y = model_strike(model, r, a.cond, seed=0, residual=residual)[:, :x.shape[1]]
        seq += [x, gap, y, gap, gap]
    if seq:
        sf.write(os.path.join(out, f"ab_{label}.wav"), np.concatenate(seq, 1).T.astype(np.float32), SR)


if __name__ == "__main__":
    main()

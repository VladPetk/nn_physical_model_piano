"""The unison's components, partial by partial, on Pianoteq's long notes against a model (2026-11-11).

    python scripts/pianoteq_unison.py data/pianoteq/steinway_d_dry --mined runs/pianoteq/measure/mined.json \\
        --model fit1=runs/pianoteq/fit1/best.pt:physics --out runs/pianoteq/unison

The ``long`` set (MIDI 21-72, held 25 s) resolves what 4-s windows cannot: over 1-21 s a partial's spectrum has
~0.05 Hz resolution, so the unison's components (the coupled strings' modes) show as separate peaks. Per strike and
partial 1-8: the peaks within +-3 Hz of the measured partial frequency and at most ``DYN`` dB under the strongest;
from them the spacing of the two strongest (Hz: the main beat rate), their level difference (dB: the beat depth's
cause; 0 dB is a full beat) and the number of peaks. The model renders the same strikes (one draw, its variation on,
condition 15).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from pianoteq_eval import SR, model_strike, partial_freqs, strike_audio  # noqa: E402
from pianonn.render import load_variant  # noqa: E402

T0, T1 = 1.0, 21.0
HALF = 3.0   # Hz either side of the partial
DYN = 25.0   # dB under the strongest peak
N_P = 8


def peaks(x, t_on, freqs):
    seg = np.atleast_2d(x)[:, int((t_on + T0) * SR):int((t_on + T1) * SR)]
    n = 4 * seg.shape[1]
    P = sum(np.abs(np.fft.rfft(c * np.hanning(len(c)), n)) ** 2 for c in seg)
    f = np.fft.rfftfreq(n, 1 / SR)
    out = []
    for fr in freqs[:N_P]:
        m = (f > fr - HALF) & (f < fr + HALF)
        if not m.any() or fr > 0.45 * SR:
            out.append((np.nan, np.nan, 0))
            continue
        p, ff = 10 * np.log10(P[m] + 1e-30), f[m]
        loc = np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
        loc = loc[p[loc] > p.max() - DYN]
        if len(loc) < 2:
            out.append((np.nan, np.nan, len(loc)))
            continue
        top = loc[np.argsort(p[loc])[::-1][:2]]
        out.append((abs(ff[top[0]] - ff[top[1]]), p[top[0]] - p[top[1]], len(loc)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--mined", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cond", type=int, default=15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    mined = json.load(open(a.mined))
    rows = [r for r in json.load(open(os.path.join(a.root, "index.json"))) if r["set"] == "long"]
    label, model, _ = load_variant(a.model, device=dev, log=lambda *_: None)
    model.eval()
    model.strike_on = True
    cache, res = {}, []
    for r in rows:
        fr = partial_freqs(mined, r["key"])
        on = r["note_on"] / SR
        p = peaks(strike_audio(a.root, r, cache), on, fr)
        m = peaks(model_strike(model, r, a.cond, seed=r["key"]), on, fr)
        res.append((r["key"], r["vel"], p, m))
    keys = np.array([k for k, _, _, _ in res])
    P = np.stack([p for _, _, p, _ in res])
    Mo = np.stack([m for _, _, _, m in res])
    np.savez(os.path.join(a.out, "unison.npz"), keys=keys, vels=np.array([v for _, v, _, _ in res]), pianoteq=P, model=Mo)
    lines = [f"# Unison components, Pianoteq vs {label} (long set, 1-21 s)", "",
             "Medians per register and partial group: spacing of the two strongest peaks within +-3 Hz (Hz), their "
             "level difference (dB), the share of partials with two or more peaks within 25 dB.", "",
             "| keys | partials | spacing Hz P / M | level diff dB P / M | two+ peaks P / M |", "|---|---|---|---|---|"]
    for lo, hi in ((21, 35), (36, 47), (48, 59), (60, 72)):
        for p0, p1 in ((1, 2), (3, 5), (6, 8)):
            s = (keys >= lo) & (keys <= hi)
            a_, b_ = P[s][:, p0 - 1:p1], Mo[s][:, p0 - 1:p1]
            lines.append(f"| {lo}-{hi} | {p0}-{p1} | {np.nanmedian(a_[..., 0]):.2f} / {np.nanmedian(b_[..., 0]):.2f} | "
                         f"{np.nanmedian(a_[..., 1]):.1f} / {np.nanmedian(b_[..., 1]):.1f} | "
                         f"{np.mean(a_[..., 2] >= 2):.2f} / {np.mean(b_[..., 2] >= 2):.2f} |")
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

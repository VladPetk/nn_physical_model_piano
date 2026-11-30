"""Score renders on the evaluation instrument (pianonn/bench.py, docs/pianoteq.md 15).

``--refs``: known changes applied to Pianoteq's first render, for scale: level -1 dB, -3 dB above 2 kHz, the note
onsets -3 dB (the onset frames' gain), hiss 60 dB below the loudest 50 ms. A model is scored by passing its renders:
``--renders DIR`` holding excerptNN.wav (24 kHz stereo, the excerpt's 8 s, aligned with take1). Printed: per facet and
range the median over excerpts of the mean |dB difference| to Pianoteq's first render, next to Pianoteq's second
render and the known changes.

    python scripts/bench_score.py --refs
    python scripts/bench_score.py --renders runs/x/bench
"""
import argparse
import os
import pickle
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.bench import FACETS, GROUPS, HOP, SR, score  # noqa: E402


def shelf(x, f0, db):
    X = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(x.shape[-1], 1 / SR)
    X[:, f >= f0] *= 10 ** (db / 20)
    return np.fft.irfft(X, x.shape[-1], axis=-1).astype(np.float32)


def onset_gain(x, lab, db):
    g = np.where(lab == 0, 10 ** (db / 20), 1.0)
    g = np.convolve(g, np.ones(3) / 3, mode="same")  # 7.5 ms ramps
    g = np.repeat(g, HOP)[: x.shape[-1]]
    return (x[:, : len(g)] * g).astype(np.float32)


def hiss(x, db):
    pk = max(np.sqrt((x[:, i:i + 1200] ** 2).mean()) for i in range(0, x.shape[1] - 1200, 600))
    return (x + np.random.default_rng(0).standard_normal(x.shape) * pk * 10 ** (db / 20)).astype(np.float32)


def report(rows):
    """rows: [(name, [per-excerpt dicts])] -> one table: per facet and range the median over excerpts (dB)."""
    keys = [(f, g) for f in FACETS for g, _, _ in GROUPS] + [("onset fine", "all")]
    names = [n for n, _ in rows]
    print("median |dB difference| to Pianoteq's first render, over excerpts (n)")
    print(f"{'facet':22s} {'range':7s} " + " ".join(f"{n[:14]:>14s}" for n in names))
    for k in keys:
        vals = []
        for _, per in rows:
            v = [s[k] for s in per if k in s]
            vals.append(f"{np.median(v):7.2f} ({len(v):2d})" if v else f"{'-':>14s}")
        print(f"{k[0]:22s} {k[1]:7s} " + " ".join(f"{x:>14s}" for x in vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="data/pianoteq/bench/bench.pkl")
    ap.add_argument("--refs", action="store_true")
    ap.add_argument("--renders", default=None)
    ap.add_argument("--smooth", type=int, default=1, help="frames of 2.5 ms to power-average first (40: the coarse view)")
    args = ap.parse_args()
    ex = pickle.load(open(args.bench, "rb"))
    rows = [("Pianoteq again", [score(e["take2"], e, args.smooth) for e in ex])]
    if args.refs:
        rows += [("level -1 dB", [score(e["take1"] * 10 ** (-1 / 20), e, args.smooth) for e in ex]),
                 ("-3 dB >2 kHz", [score(shelf(e["take1"], 2000, -3), e, args.smooth) for e in ex]),
                 ("onsets -3 dB", [score(onset_gain(e["take1"], e["lab"], -3), e, args.smooth) for e in ex]),
                 ("hiss -60 dB", [score(hiss(e["take1"], -60), e, args.smooth) for e in ex])]
    if args.renders:
        ys = [sf.read(os.path.join(args.renders, f"excerpt{i:02d}.wav"), dtype="float32")[0].T for i in range(len(ex))]
        rows.append((os.path.basename(args.renders.rstrip("/")), [score(y[:, : e["take1"].shape[1]], e, args.smooth) for y, e in zip(ys, ex)]))
    report(rows)


if __name__ == "__main__":
    main()

"""How much of real music the oscillator bank's language holds (docs/pianoteq.md 16): the evaluation instrument's 12
excerpts (pianonn/bench.py) projected onto every sounding note's partials (pianonn/music_analysis.project), for
Pianoteq's render and for MAESTRO's recording of the same passage (the same MIDI: the music set is MAESTRO 2018's MIDI).

Each excerpt is analysed with its 4 s of context before it (notes sounding into it are fitted from the window start).
Partial frequencies: Pianoteq's measured tuning (runs/pianoteq/measure/mined.json) or MAESTRO 2018's
(runs/measurements/mined_2018.json). Reported over the excerpt's 8 s: the leftover's energy re the signal, per facet
(the instrument's frame labels) and range, in dB, and the share of partials coinciding with another note's. Writes
tonal / leftover WAVs (float) per excerpt to --out.

    python scripts/music_coverage.py --out runs/music_analysis
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.analysis import band_power, erb_bands  # noqa: E402
from pianonn.bench import FACETS, GROUPS, HOP, effective_ends  # noqa: E402
from pianonn.music_analysis import key_partials, project  # noqa: E402

SR = 24000
SOURCES = {"pianoteq": ("data/pianoteq/steinway_d_dry_music", "runs/pianoteq/measure/mined.json"),
           "maestro": ("data/maestro24k", "runs/measurements/mined_2018.json")}


def facet_leftover(x, left, lab):
    """dB of leftover energy re signal energy, per (facet, range) and overall."""
    P = band_power(torch.tensor(x, dtype=torch.float32, device="cuda")).cpu().numpy()
    Q = band_power(torch.tensor(left, dtype=torch.float32, device="cuda")).cpu().numpy()
    F = min(P.shape[-1], len(lab))
    c = erb_bands()
    out = {("all", "all"): 10 * np.log10(Q.sum() / P.sum())}
    for fi, fn in enumerate(FACETS):
        m = lab[:F] == fi
        if m.sum() < 8:
            continue
        for gn, lo, hi in GROUPS:
            b = (c >= lo) & (c < hi)
            ps, qs = P[:, b][:, :, :F][..., m].sum(), Q[:, b][:, :, :F][..., m].sum()
            if ps > 0:
                out[(fn, gn)] = 10 * np.log10(qs / ps + 1e-30)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="data/pianoteq/bench/bench.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bw", type=float, default=4.0)
    ap.add_argument("--fmax", type=float, default=6000.0, help="partials up to this frequency (above 6 kHz the dense-music fit adds energy: docs 16)")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.6)
    ex = pickle.load(open(args.bench, "rb"))
    res = {}
    for src, (root, mined_path) in SOURCES.items():
        P = key_partials(json.load(open(mined_path)), fmax=args.fmax)
        idx = {r["id"]: r for r in json.load(open(os.path.join(root, "index.json")))}
        os.makedirs(os.path.join(args.out, src), exist_ok=True)
        res[src] = []
        for i, e in enumerate(ex):
            r = idx[e["id"]]
            z = np.load(os.path.join(root, r["midi"]))
            notes = z["notes"]
            ends = effective_ends(notes, z["sustain_t"], z["sustain_v"])
            t0 = e["ts"] - e["preroll"]
            n = int((e["preroll"] + 8.0) * SR)
            x = sf.read(os.path.join(root, r["audio"]), start=int(t0 * SR), frames=n, dtype="float32", always_2d=True)[0].T
            ton, info = project(x, t0, notes, ends, P, bw=args.bw)
            k = int(e["preroll"] * SR)
            xs, ls = x[:, k:], (x - ton)[:, k:]
            fl = facet_leftover(xs, ls, e["lab"])
            res[src].append({"info": info, "left": fl})
            sf.write(os.path.join(args.out, src, f"excerpt{i:02d}_signal.wav"), xs.T, SR, subtype="FLOAT")
            sf.write(os.path.join(args.out, src, f"excerpt{i:02d}_leftover.wav"), ls.T, SR, subtype="FLOAT")
            print(f"{src} {i:2d} {e['id'][16:44]}: {info['notes']} notes, {info['components']} partials "
                  f"({100 * info['coincident']:.0f} % coincident), leftover {fl[('all', 'all')]:+.1f} dB", flush=True)
    keys = [(f, g) for f in FACETS for g, _, _ in GROUPS]
    print("\nleftover re signal (dB), median over excerpts (n): pianoteq | maestro")
    for kk in [("all", "all")] + keys:
        cells = []
        for src in SOURCES:
            v = [d["left"][kk] for d in res[src] if kk in d["left"]]
            cells.append(f"{np.median(v):6.1f} ({len(v):2d})" if v else "     -     ")
        print(f"  {kk[0]:22s} {kk[1]:7s} " + " | ".join(cells))
    pickle.dump(res, open(os.path.join(args.out, "coverage.pkl"), "wb"))


if __name__ == "__main__":
    main()

"""Cache the analysis of every main-set Pianoteq take for the vocoder test (docs/pianoteq.md 13).

Per take (from 50 ms before the note-on, --seconds long): the take, its tonal projection V1 (pianonn.analysis.tonal,
bw 4 Hz, float32, 4 Jacobi passes, the partial list of scripts/ceiling_trials), and the band levels of what V1 leaves (pianonn.analysis.band_levels,
2.5 ms frames). First a check: the GPU projection against the numpy one of scripts/ceiling_trials on one take.

    python scripts/vocoder_cache.py --out data/pianoteq/vocoder_cache
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.analysis import PRE, SR, band_levels, partials, tonal  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/pianoteq/steinway_d_dry")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    mined = json.load(open("runs/pianoteq/measure/mined.json"))
    rows = [r for r in json.load(open(os.path.join(args.root, "index.json"))) if r["set"] == "main"]
    rows.sort(key=lambda r: (r["key"], r["vel"], r["take"]))
    n = int(round((args.seconds + PRE) * SR / 60)) * 60

    def cut(r):
        x = sf.read(os.path.join(args.root, r["file"]), dtype="float64", always_2d=True, start=r["start"], frames=r["length"])[0].T
        a = r["note_on"] - int(PRE * SR)
        y = x[:, a:a + n]
        return np.pad(y, ((0, 0), (0, n - y.shape[1])))

    # the check against the validated numpy projection
    sys.path.insert(0, "scripts")
    import ceiling_trials as ct
    r0 = next(r for r in rows if r["key"] == 60 and r["vel"] == 70 and r["take"] == 0)
    x0 = cut(r0)
    fr = partials(mined, 60)
    ref = ct.tonal(x0, fr, 4.0)
    t0 = time.time()
    got = tonal(torch.from_numpy(x0).float().to(dev), fr, 4.0, jacobi=4).double().cpu().numpy()
    dt = time.time() - t0
    err = 10 * np.log10(((got - ref) ** 2).sum() / ((x0 - ref) ** 2).sum())
    print(f"check C4 v70: GPU projection (float32, 4 Jacobi passes) vs numpy {err:.1f} dB re the residual, {dt:.2f} s", flush=True)
    assert err < -40, err

    N = len(rows)
    nb = len(__import__("pianonn.analysis", fromlist=["erb_bands"]).erb_bands())
    take = np.lib.format.open_memmap(os.path.join(args.out, "take.npy"), "w+", np.float32, (N, 2, n))
    v1 = np.lib.format.open_memmap(os.path.join(args.out, "v1.npy"), "w+", np.float32, (N, 2, n))
    lev = np.lib.format.open_memmap(os.path.join(args.out, "res_levels.npy"), "w+", np.float16, (N, 2, nb, n // 60))
    meta = []
    t0 = time.time()
    fr_cache = {}
    for i, r in enumerate(rows):
        x = cut(r)
        fr = fr_cache.setdefault(r["key"], partials(mined, r["key"]))
        xt = torch.from_numpy(x).float().to(dev)
        y = tonal(xt, fr, 4.0, jacobi=4)
        take[i] = x
        v1[i] = y.cpu().numpy()
        lev[i] = band_levels(xt - y).clamp(min=-200).cpu().numpy()
        meta.append({"i": i, "key": r["key"], "vel": r["vel"], "take": r["take"], "partials": len(fr)})
        if i % 100 == 0:
            el = time.time() - t0
            print(f"{i}/{N} ({el / (i + 1):.2f} s per take, {el / (i + 1) * (N - i - 1) / 60:.0f} min left)", flush=True)
    take.flush()
    v1.flush()
    lev.flush()
    json.dump({"n": n, "hop": 60, "pre": PRE, "sr": SR, "bw": 4.0, "rows": meta}, open(os.path.join(args.out, "meta.json"), "w"))
    print("done")


if __name__ == "__main__":
    main()

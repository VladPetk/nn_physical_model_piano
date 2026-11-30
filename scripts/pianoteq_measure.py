"""Inharmonicity and tuning of every key from the Pianoteq note set (data/pianoteq/..., scripts/pianoteq_notes.py).

    python scripts/pianoteq_measure.py data/pianoteq/steinway_d_dry --out runs/pianoteq/measure/mined.json

The clean notes' partials are tracked as on MAESTRO's isolated notes (``pianonn.calibration.track_partials``, the
stiff-string fit f_n = n f0 sqrt(1 + B n^2), the same code as ``scripts/mine_notes.py``), here over 0.05-4 s of the
``main`` set's strikes at velocities 50-90, every take. Writes the mined format that ``fit_init.apply_mined_priors``
reads (``notes``, one per strike) plus ``per_key`` medians (B, cents re equal temperament at A4 = 440 Hz, the spread
over strikes) and a short report.
"""

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

VELS = (50, 60, 70, 80, 90)
SECONDS = 4.0


def _measure(job):
    from pianonn.calibration import rigaud_B, track_partials

    root, path, rows = job
    x, sr = sf.read(os.path.join(root, path), dtype="float64", always_2d=True)
    out = []
    for r in rows:
        seg = x[r["start"]:r["start"] + r["length"]]
        pitch = r["key"]
        f_nom = 440.0 * 2 ** ((pitch - 69) / 12)
        Br = rigaud_B(pitch)
        tr = track_partials(seg, sr, r["note_on"], f_nom, (Br / 4, Br * 4), seconds=SECONDS)
        if tr is None:
            continue
        f1 = tr["f"][0] if tr["n"][0] == 1 else tr["f0"] * math.sqrt(1 + tr["B"])
        cents = 1200 * math.log2(f1 / f_nom)
        out.append({"pitch": pitch, "velocity": r["vel"], "take": r["take"], "B": tr["B"],
                    "B_reliable": bool(len(tr["n"]) >= 8 and tr["fit_rms_cents"] < 3.0), "cents": cents,
                    "suspect": bool(abs(cents) > 50), "n_partials": len(tr["n"]), "fit_rms_cents": tr["fit_rms_cents"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    rows = [r for r in json.load(open(os.path.join(a.root, "index.json"))) if r["set"] == "main" and r["vel"] in VELS]
    by_file = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append(r)
    with Pool(a.workers) as pool:
        notes = [n for res in pool.map(_measure, [(a.root, f, rs) for f, rs in by_file.items()]) for n in res]
    per_key = {}
    for p in range(21, 109):
        ns = [n for n in notes if n["pitch"] == p and not n["suspect"]]
        rel = [n for n in ns if n["B_reliable"]]
        if not ns:
            continue
        per_key[str(p)] = {"n": len(ns), "cents": float(np.median([n["cents"] for n in ns])),
                           "cents_sd": float(np.std([n["cents"] for n in ns])),
                           "B": float(np.median([n["B"] for n in rel])) if rel else None, "n_B": len(rel),
                           "B_sd_rel": float(np.std(np.log([n["B"] for n in rel]))) if len(rel) > 1 else None}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"source": a.root, "notes": notes, "per_key": per_key}, f)
    print(f"{len(notes)} strikes measured, {sum(n['B_reliable'] for n in notes)} with a reliable B; "
          f"keys {len(per_key)}, keys with B {sum(v['B'] is not None for v in per_key.values())}")
    print("key: cents (sd across strikes) | B (relative sd)")
    for p in range(21, 109, 6):
        v = per_key.get(str(p))
        if v:
            b = f"{v['B']:.2e} ({v['B_sd_rel']:.3f})" if v["B"] else "-"
            print(f"  {p}: {v['cents']:+6.2f} ({v['cents_sd']:.2f}) | {b}")


if __name__ == "__main__":
    main()

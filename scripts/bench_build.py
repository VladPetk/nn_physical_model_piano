"""Build the evaluation instrument's excerpts (pianonn/bench.py, docs/pianoteq.md 15).

Candidates: 8 s windows (4 s apart, at least 4 s into the piece) of the music set's test pieces. Features per window:
sustain-pedal share, mean onset pitch, onsets per second, mean velocity, repeated notes (same key again within 150 ms),
peak polyphony. Picked: --n windows by farthest-point sampling on the standardised features (spread over the space), at
most 3 per piece. Stored per excerpt: Pianoteq's two renders (data/pianoteq/steinway_d_dry_music and ..._take2), the
frame labels, and the MIDI from 4 s before the window (notes and pedal, times relative to the window start) so a model
can render with context.

    python scripts/bench_build.py
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.bench import HOP, SR, label_frames  # noqa: E402

A = "data/pianoteq/steinway_d_dry_music"
B = "data/pianoteq/steinway_d_dry_music_take2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--preroll", type=float, default=4.0)
    ap.add_argument("--out", default="data/pianoteq/bench")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = [r for r in json.load(open(os.path.join(B, "index.json")))]
    cands = []
    for r in rows:
        z = np.load(os.path.join(A, r["midi"]))
        notes, pt, pv = z["notes"], z["sustain_t"], z["sustain_v"]
        for ts in np.arange(args.preroll, r["duration"] - args.seconds - 1, 4.0):
            te = ts + args.seconds
            on = notes[(notes[:, 1] >= ts) & (notes[:, 1] < te)]
            if len(on) < 4:
                continue
            t = np.linspace(ts, te, 200)
            k = np.searchsorted(pt, t, side="right") - 1
            ped = float(np.mean(np.where(k >= 0, pv[np.clip(k, 0, None)] >= 64, False))) if len(pt) else 0.0
            rep = 0
            for p in np.unique(on[:, 0]):
                tt = np.sort(on[on[:, 0] == p, 1])
                rep += int(np.sum(np.diff(tt) < 0.15))
            poly = max(int(np.sum((notes[:, 1] <= tq) & (notes[:, 2] > tq))) for tq in t[::10])
            cands.append({"id": r["id"], "audio": r["audio"], "midi": r["midi"], "ts": float(ts),
                          "f": [ped, float(np.average(on[:, 0], weights=on[:, 3])), len(on) / args.seconds,
                                float(on[:, 3].mean()), rep, poly]})
    F = np.array([c["f"] for c in cands])
    Z = (F - F.mean(0)) / (F.std(0) + 1e-9)
    chosen = [int(np.argmin((Z ** 2).sum(1)))]
    per = {cands[chosen[0]]["id"]: 1}
    while len(chosen) < args.n:
        d = np.min(((Z[:, None] - Z[chosen][None]) ** 2).sum(-1), 1)
        for j in np.argsort(-d):
            if per.get(cands[j]["id"], 0) < 3 and j not in chosen:
                chosen.append(int(j))
                per[cands[j]["id"]] = per.get(cands[j]["id"], 0) + 1
                break
    out = []
    n = int(args.seconds * SR)
    for c in (cands[j] for j in chosen):
        a0 = int(c["ts"] * SR)
        x1 = sf.read(os.path.join(A, c["audio"]), start=a0, frames=n, dtype="float32")[0].T
        x2 = sf.read(os.path.join(B, c["audio"]), start=a0, frames=n, dtype="float32")[0].T
        z = np.load(os.path.join(A, c["midi"]))
        notes = z["notes"]
        lab = label_frames(notes, z["sustain_t"], z["sustain_v"], c["ts"], n // HOP)
        t_lo = c["ts"] - args.preroll
        keep = (notes[:, 2] > t_lo - 10) & (notes[:, 1] < c["ts"] + args.seconds)
        mid = {k: z[k] for k in z.files}
        ctx = {"notes": notes[keep] - np.array([0, c["ts"], c["ts"], 0]),
               **{f"{p}_{s}": (mid[f"{p}_{s}"] - (c["ts"] if s == "t" else 0)) for p in ("sustain", "sostenuto", "soft") for s in ("t", "v")}}
        out.append({**c, "take1": x1, "take2": x2, "lab": lab, "midi_ctx": ctx, "preroll": args.preroll,
                    "features": dict(zip(["pedal share", "mean pitch", "onsets/s", "mean vel", "repeats", "max poly"], c["f"]))})
    pickle.dump(out, open(os.path.join(args.out, "bench.pkl"), "wb"))
    print(f"{len(out)} excerpts:")
    for e in out:
        f = e["features"]
        labs = np.bincount(e["lab"][e["lab"] >= 0], minlength=5)
        print(f"  {e['id'][16:52]} @ {e['ts']:.0f} s: pedal {f['pedal share']:.2f}, pitch {f['mean pitch']:.0f}, "
              f"{f['onsets/s']:.1f} on/s, vel {f['mean vel']:.0f}, repeats {f['repeats']}, poly {f['max poly']}; "
              f"frames onset/sus-ped/sus/rel/sil {'/'.join(str(v) for v in labs)}")


if __name__ == "__main__":
    main()

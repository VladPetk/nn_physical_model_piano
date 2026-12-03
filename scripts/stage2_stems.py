"""Per-key stems of 2018 pieces through Pianoteq with the sympathetic resonance off, for rung 6's known answer (a
planted hall that differs per key needs each key's sound apart).

    python scripts/stage2_stems.py --pieces ID [ID ...] --workers 8

For each piece and each key it plays: that key's notes with every controller (sustain, sostenuto, soft), rendered as
scripts/pianoteq_music.py renders a piece (the note set's preset and state, dry, -6 dB, 48 kHz stored at 24 kHz),
with parameter 45 (Sympathetic Resonance) at 0 and parameter 99 (Pedal Noise) at 0; and one more stem with the
controllers alone and the pedal noise at the preset's value (the pedal noise counted once). With the resonance at 0
the keys do not interact (docs/grown_synth.md 15.10: within 2 dB of nothing on the held-key reading), so the stems
summed stand for a render of the piece. Out: runs/two_stage/stems/<piece>/key<k>.npy and pedal.npy, float32 [T, 2].
"""
import argparse
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(__file__))
SRC = "data/pianoteq/steinway_d_dry_music"
STATE = "data/pianoteq/steinway_d_dry/state.bin"
OUT = "runs/two_stage/stems"


def job(args):
    import pianoteq_notes as P
    import pianoteq_music as M
    pid, key, seconds = args
    out = os.path.join(OUT, pid, "pedal.npy" if key is None else f"key{key}.npy")
    if os.path.exists(out):
        return pid, key, 0.0, "skipped"
    t0 = time.time()
    with np.load(os.path.join(SRC, "midi", pid + ".npz")) as z:
        z = {k: z[k] for k in z.files}
    n = z["notes"]
    z["notes"] = n[n[:, 0] == key] if key is not None else n[:0]
    params = {45: 0.0, 99: 0.0} if key is not None else {45: 0.0}
    with tempfile.TemporaryDirectory() as d:
        mid = os.path.join(d, "piece.mid")
        M.write_midi(z, mid)
        eng, pt = P.make_plugin(STATE)
        for i, v in params.items():
            pt.set_parameter(i, v)
        P.flush(eng, pt)
        pt.load_midi(mid, clear_previous=True, beats=False, all_events=True)
        eng.render(seconds)
        x = eng.get_audio()[:2].astype(np.float64)
    y = (resample_poly(x, 1, P.SR_RENDER // P.SR_OUT, axis=1) * P.GAIN).T.astype(np.float32)
    np.save(out + ".part.npy", y)
    os.replace(out + ".part.npy", out)
    return pid, key, time.time() - t0, f"ok, peak {20 * np.log10(np.abs(y).max() + 1e-30):.1f} dBFS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pieces", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = []
    for pid in a.pieces:
        os.makedirs(os.path.join(OUT, pid), exist_ok=True)
        z = np.load(os.path.join(SRC, "midi", pid + ".npz"))
        seconds = float(z["notes"][:, 2].max()) + 3.0
        jobs += [(pid, int(k), seconds) for k in np.unique(z["notes"][:, 0])] + [(pid, None, seconds)]
    log = open(os.path.join(OUT, "render.log"), "a")
    t0 = time.time()
    with Pool(a.workers) as pool:
        for pid, key, dt, status in pool.imap_unordered(job, jobs):
            s = f"{pid} key {key}: {status} ({dt:.0f} s)"
            print(s, flush=True)
            log.write(s + "\n")
            log.flush()
    log.write(f"{len(jobs)} stems in {time.time() - t0:.0f} s\n")


if __name__ == "__main__":
    main()

"""The physics' long-term spectral balance against the recordings, put into the microphones' band EQ
(docs/physics_revamp.md 15.4).

    python scripts/eq_from_error.py --error runs/physics_revamp/error --ckpt runs/physics_revamp/stereo/train/last.pt \\
        --out runs/physics_revamp/eq/eq.pt

On ``scripts/error_predict.py``'s cached frames of the training pieces (the render's level matched per piece, both over
the floor + 10 dB as ``error_locate.py --mask both``): the mean error recording − render per band, less its mean over
200 Hz - 1 kHz (the balance only; the level is the piece gain's). The change to ``room.mic_eq_db`` (9 octave bands,
raised-cosine crossovers summing to one, so a band's gain in dB is about the masks' weighted sum of the bands' dB) is the
least-squares fit to that curve, with a small ridge; added alike to every condition, bus and microphone, in the model's
weights and its averaged weights. Prints the target curve, the fit and the change.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from error_predict import BANDS, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--error", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ridge", type=float, default=0.1)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import torch

    from pianonn.room import Q_BANDS, octave_masks

    D = load(args.error)
    C, Fr, B = D["rec"].shape
    ren = D["ren"] + D["gain"][:, None, None]
    fl = {pid: np.percentile(D["rec"][D["piece"] == pid].reshape(-1, B), 2, axis=0) for pid in np.unique(D["piece"])}
    fl = np.stack([fl[p] for p in D["piece"]])[:, None, :]
    valid = (D["rec"] > fl + 10) & (ren > fl + 10)
    e = np.where(valid, D["rec"] - ren, np.nan)
    tr = D["split"] == "train"
    mean = np.nanmean(e[tr].reshape(-1, B), 0)
    held = np.nanmean(e[~tr].reshape(-1, B), 0)
    mid = [b for b, (lo, hi) in enumerate(BANDS) if lo >= 200 and hi <= 1010]
    target, held = mean - mean[mid].mean(), held - held[mid].mean()

    n, sr = 8192, 24000
    W = octave_masks(n, sr, Q_BANDS).numpy()  # [9, n/2+1]
    f = np.fft.rfftfreq(n, 1 / sr)
    A = np.stack([W[:, (f >= lo) & (f < hi)].mean(1) for lo, hi in BANDS])  # [bands, 9]
    delta = np.linalg.solve(A.T @ A + args.ridge * np.eye(len(Q_BANDS)), A.T @ target)
    fit = A @ delta
    print("band (Hz) | target (training) | held-out | fit")
    for (lo, _), t, h, x in zip(BANDS, target, held, fit):
        print(f"{lo:7.0f} | {t:+.2f} | {h:+.2f} | {x:+.2f}")
    print("EQ change (dB) per band " + ", ".join(f"{q:g}: {d:+.2f}" for q, d in zip(Q_BANDS, delta)))

    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    d = torch.tensor(delta, dtype=torch.float32)
    for w in (st["model"], st["ema"]["weights"] if "ema" in st else None):
        if w is not None:
            w["room.mic_eq_db"] = w["room.mic_eq_db"] + d
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(st, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()

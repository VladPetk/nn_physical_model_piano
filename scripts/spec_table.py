"""The scaffold's table for the repeatable part (spec_model.Repeat), per key, from Pianoteq's single notes (CPU):
runs/spec_notes/scaffold<tag>/table/key<k>.npz, beside the bank it belongs to (scripts/grown_step3.py bank --dur 5.95).

    python scripts/spec_table.py --bank runs/spec_notes/bank6s/bank_n54 --out runs/spec_notes/scaffold --keys 21 29 ...

Per set (main: 12 velocities x 3 takes held 6 s; soft: 3 x 2 held 4 s): every take's time against the others (lag, s: the lag of the
best match of the first half second, within 3 ms at velocity 10, 1 ms to 30, 0.6 ms above, relative to the mean of takes 0 and 1) and
the modes' complex amplitudes at the note-on, carried to the common time (the bank's posterior mean on the clean take, gf.strike_amps).
"""
import argparse
import os
import shutil
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import grown_step2 as s2
import spec_bank as B
from pianonn import grown, grown_fit as gf

SR = grown.SR
UP = 16


def lag(a, b, mx):
    """By how much a is later than b (s), |.| <= mx, and the match there."""
    n = 1 << 15
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n * UP) * UP
    L = int(mx * SR * UP)
    w = np.concatenate([c[-L:], c[:L + 1]])
    i = int(np.argmax(w))
    return (i - L) / (SR * UP), w[i] / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))


def lags(y, vels):
    """y [nv, nt, n] from the note-on -> (lag [nv, nt], the worst match per velocity)."""
    out, co = np.zeros(y.shape[:2]), np.ones(len(vels))
    for i, v in enumerate(vels):
        mx = 0.003 if v <= 10 else 0.001 if v <= 30 else 0.0006
        for t in range(1, y.shape[1]):
            out[i, t], m = lag(y[i, t], y[i, 0], mx)
            co[i] = min(co[i], m)
        out[i] -= out[i, :2].mean()
    return out, co


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", type=int, nargs="*", default=list(range(21, 109)))
    ap.add_argument("--noise", type=float, default=-90.0)
    ap.add_argument("--joint", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "bank"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "table"), exist_ok=True)
    fh = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    log(f"== table ({time.strftime('%Y-%m-%d %H:%M')}): bank {a.bank}, {len(a.keys)} keys, amplitudes solved on the clean takes with {a.noise:g} dBFS as the noise ==")
    for k in a.keys:
        src = os.path.join(a.bank, f"key{k}.npz")
        dst = os.path.join(a.out, "bank", f"key{k}.npz")
        shutil.copyfile(src, dst)
        m = gf.load_model(dst)
        out = {}
        row = []
        for set_, dur in (("main", 5.95), ("soft", 3.95)):
            tr, he, _ = s2.load_key(k, -200.0, dur, sets=(set_,))
            cl = sorted(tr + he, key=lambda c: (c.vel, c.take))
            if not cl:                                         # an instrument without this set
                continue
            vels = np.array(sorted({c.vel for c in cl}))
            nt = len(cl) // len(vels)
            on = cl[0].on
            y = np.stack([c.y[on:on + SR // 2] for c in cl]).reshape(len(vels), nt, -1)
            lg, co = lags(y, vels)
            if a.joint:                                        # partials closer than 12 Hz solved together (scripts/spec_bank.py)
                A = B.solve(m.f, m.rate, m.cluster, [np.fft.fft(c.y) for c in cl], len(cl[0].y), on, noise=10 ** (a.noise / 10)).reshape(len(vels), nt, m.K)
            else:
                A = gf.strike_amps(m, cl, R=10 ** (a.noise / 10)).reshape(len(vels), nt, m.K)
            A = A * np.exp((-m.rate + 2j * np.pi * m.f)[None, None] * lg[:, :, None])
            p = "" if set_ == "main" else "soft_"
            out.update({p + "vels": vels, p + "A": A.astype(np.complex64), p + "lag": lg, p + "match": co})
            row.append(f"{set_}: lag sd (ms) " + " ".join(f"v{v}:{1e3 * np.std(lg[i]):.2f}" for i, v in enumerate(vels)) + f"; the worst match {co.min():.2f}")
        np.savez(os.path.join(a.out, "table", f"key{k}.npz"), **out)
        log(f"   key {k}: {m.K} modes, {len(m.C0)} partials; " + "; ".join(row))


if __name__ == "__main__":
    main()

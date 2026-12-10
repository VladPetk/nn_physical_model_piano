"""What the soft pedal changes on single notes, read from the takes with it down (2026-12-10).

    python scripts/spec_soft.py --scaffold runs/spec_notes/scaffold74e [--keys 45,60] [--takes 0,1]

Soft takes: velocities 30, 70, 112, two each, held 4 s; plain takes of the same velocities: the fitted ones (0, 1). Kept per key and
velocity, as logs against the plain takes: every partial's power over 0-0.6 s (from the table's amplitudes), the change of its
0.6-3 s part against that, and the start's energy per octave band (the start taken out of the soft takes as Repeat does it); and the soft
takes themselves (the modes' amplitudes and the starts), members of a soft strike (Repeat._soft_members).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_notes as N  # noqa: E402
from spec_notes import sm, SR  # noqa: E402


def power(A, lam, t0, t1):
    """Mean over the takes of the power of A [takes, modes] over t0-t1 s."""
    S = lam[:, None] + lam.conj()[None, :]
    W = (np.exp(S * t1) - np.exp(S * t0)) / S / (t1 - t0)
    return max(float(np.mean(np.einsum("ti,tj,ij->t", A, A.conj(), W).real)), 1e-30)


def numbers(k, takes):
    kd = sm.key_data(k).use_repeat(N.FIT_T, N.HELD_V)
    rep, z = kd.rep, np.load(os.path.join(sm.SCAFFOLD, "table", f"key{k}.npz"))
    lam = -kd.rate + 2j * np.pi * kd.f
    vs = z["soft_vels"]
    out = dict(vels=vs.astype(float), clusters=np.array(kd.clusters), power=np.zeros((len(vs), len(kd.clusters))), late=np.zeros((len(vs), len(kd.clusters))), band=np.zeros((len(vs), sm.NB)),
               mem=np.zeros((len(vs), len(takes), len(kd.cl)), complex), st=np.zeros((len(vs), len(takes), rep.L), np.float32))
    sb, se = rep._bands()
    for i, v in enumerate(vs):
        j = list(rep.vels).index(v)
        h, d = int(rep.hit_[j]), int(rep.set_[j])
        A = z["soft_A"][i][takes].astype(complex) * np.exp(lam * d / SR)
        for ci, c in enumerate(kd.clusters):
            m = kd.cl == c
            e0, e1 = (power(rep.mem[j][:, m], lam[m], *w) for w in ((0.0, 0.6), (0.6, 3.0)))
            s0, s1 = (power(A[:, m], lam[m], *w) for w in ((0.0, 0.6), (0.6, 3.0)))
            out["power"][i, ci] = np.log(s0 / e0)
            out["late"][i, ci] = np.log(s1 / s0) - np.log(e1 / e0)
        n = rep.L
        t = np.arange(n) - sm.LEAD + h                                                   # samples after the note-on
        st = []
        for q, a in zip(takes, A):
            y = sm.shifted(N.load("soft", k, int(v), q, 4.0, N.PRE + 4 * SR)[None], np.array([z["soft_lag"][i, q] * SR]))[0]
            y0 = (a[:, None] * np.exp(np.outer(lam / SR, np.maximum(t - d, 0)))).sum(0).real * sm.rise_(t - d)
            st.append(y[N.PRE + t[0]:N.PRE + t[0] + n] - y0)
        nf = int(sm.START_FADE * SR)
        fade = np.ones(n)
        fade[-nf:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(nf) / nf)
        out["mem"][i], out["st"][i] = A, np.array(st) * fade
        e = (sm.split_bands(np.array(st) * fade) ** 2).sum(-1).mean(0)
        out["band"][i] = np.log((e + 1e-12) / (se[j] + 1e-12))
    return kd, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaffold", default="runs/spec_notes/scaffold74e")
    ap.add_argument("--keys", default=",".join(map(str, N.KEYS12)))
    ap.add_argument("--takes", default="0,1")
    a = ap.parse_args()
    sm.set_scaffold(a.scaffold)
    d = os.path.join(a.scaffold, "soft")
    os.makedirs(d, exist_ok=True)
    f = 10 / np.log(10)
    for k in [int(x) for x in a.keys.split(",")]:
        kd, o = numbers(k, [int(t) for t in a.takes.split(",")])
        np.savez(os.path.join(d, f"key{k}.npz"), **o)
        w = np.exp(np.log(kd.rep.p).mean(0))
        w /= w.sum()
        print(f"key {k}: soft over plain, dB, energy-weighted over the partials at v30/70/112: 0-0.6 s " + "/".join(f"{x * f:+.1f}" for x in o["power"] @ w) + "; the late part's change " + "/".join(f"{x * f:+.1f}" for x in o["late"] @ w) +
              "; the start's bands (125 .. 8k), the mean over the velocities " + " ".join(f"{x * f:+.1f}" for x in o["band"].mean(0)), flush=True)

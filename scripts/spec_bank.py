"""A repair of a grown bank (scripts/grown_step3.py bank) from Pianoteq's takes (CPU): <out>/key<k>.npz, in the bank's format.

    python scripts/spec_bank.py --bank runs/spec_notes/bank6s/bank_n74 --out runs/spec_notes/bank6s/bank_n74r --keys 21 29

Why (runs/spec_notes/r4_table_n74/log.txt): on 6 s the bank's search leaves some partials with one or two modes that hold next to
nothing of them late in the note (key 29 at 878 Hz: 50 dB left of 51), and it looks only near the partials, so that the lines
between them (key 21: 577, 632, 688, 744 Hz, the phantom partials of docs/grown_synth.md 9) have no modes.
  1. Every partial whose band is held worse than REDO dB over 0.1-5.9 s, or worse than WORST dB in one of the parts of its life
     (PARTS; key 71's fundamental: two modes hold it to -16 dB in all and nothing of it after 3 s, runs/spec_notes/f88/log.txt), is
     searched again: the damped modes of the strikes' shared
     subspace (gf.esprit_modes' method) at every order up to 8, from windows ending at 1.5, 3 and 5.9 s; kept is what leaves least of
     take 1 over the whole 0.06-5.9 s, 0.3 dB a mode against growth. Subspace from take 0, choice by take 1; velocities 50, 90 and
     take 2 not used.
  2. The spectrum of what is then left at 0.8-4.4 s: peaks LINE dB over -74 dBFS noise, 2.5 Hz or more from every mode, get modes the
     same way and become partials of their own.
Amplitudes are solved jointly over partials closer than 12 Hz (solve(), used by scripts/spec_table.py too).
"""
import argparse
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.signal import find_peaks

import grown_step2 as s2
from pianonn import grown, grown_fit as gf

SR = grown.SR
REDO, LINE, JOIN = -15.0, 14.0, 12.0
DUR = 5.95
PARTS = ((0.06, 0.6), (0.6, 2.0), (2.0, 5.8))              # the parts of a note's life that count alike (worst(), s after the note-on)
WORST = -10.0                                               # a partial is searched anew when a part of it is held worse than this, dB
FLOOR = 10 ** -7.4                                          # the noise the bank is wanted at, a variance


def left(d, y, fs, half):
    """Per part of PARTS what is left, d, of strikes' basebands y from 0.06 s on, dB: |d|^2 over |y|^2 plus the noise in the band,
    averaged over the strikes, so that a quiet late part counts as a loud early one does (as it does in the loss)."""
    nz = 1.8 * FLOOR * half / SR
    out = []
    for a, b in PARTS:
        q = slice(int((a - 0.06) * fs), int((b - 0.06) * fs))
        out.append(np.mean([np.mean(np.abs(u[q]) ** 2) / (np.mean(np.abs(v[q]) ** 2) + nz) for u, v in zip(d, y)]))
    return 10 * np.log10(np.array(out) + 1e-12)


def groups(f, cl):
    """Partials in chains closer than JOIN Hz: [[cluster ids], ...] in order of frequency."""
    ids = sorted(set(cl.tolist()), key=lambda c: f[cl == c].mean())
    out = [[ids[0]]]
    for c in ids[1:]:
        if f[cl == c].min() - max(f[cl == q].max() for q in out[-1]) < JOIN:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def solve(f, rate, cl, X, n, on, noise=1e-9, taper=0.4):
    """Every strike's complex mode amplitudes at the note-on from the clips' spectra X (their fft): per group of close partials a least
    squares in the band's baseband, as gf.strike_amps but joint over the group, ridged at the noise (a variance) against a prior of
    the band's own power. [len(X), K]."""
    A = np.zeros((len(X), len(f)), complex)
    gr = groups(f, cl)
    lo = np.array([min(f[cl == c].min() for c in g) for g in gr])
    hi = np.array([max(f[cl == c].max() for c in g) for g in gr])
    for i, g in enumerate(gr):
        k = np.nonzero(np.isin(cl, g))[0]
        fc = 0.5 * (lo[i] + hi[i])
        gap = min(lo[i] - hi[i - 1] if i else 100.0, lo[i + 1] - hi[i] if i + 1 < len(gr) else 100.0)
        half = 0.5 * (hi[i] - lo[i]) + max(min(25.0, 0.45 * gap), 4.0)
        sig_t = 1.0 / (2 * np.pi * half * taper)
        t_a = on / SR + max(0.03, 3.0 * sig_t)
        zs = [gf._baseband(x, n, fc, half, t_a, n / SR - 0.05, taper) for x in X]
        fs, f0c = zs[0][1], zs[0][2]
        N_ = min(len(z[0]) for z in zs)
        t = int(t_a * fs) / fs + np.arange(N_) / fs - on / SR
        off = f[k] - f0c
        V = np.exp(-0.5 * (off / (half * taper)) ** 2)[None] * np.exp(np.outer(t, -rate[k] + 2j * np.pi * off))
        G = V.conj().T @ V
        rot = np.exp(2j * np.pi * f0c * on / SR)
        s2_ = 8.0 * noise * half / SR
        for j, z in enumerate(zs):
            z = z[0][:N_]
            p = np.mean(np.abs(z[:max(4, N_ // 8)]) ** 2) * 100.0 + 1e-20              # a wide prior: 20 dB over the band's early power
            A[j, k] = np.linalg.solve(G + np.eye(len(k)) * s2_ / p, V.conj().T @ z) * rot
    return A


def render(f, rate, A, n):
    """[len(A), n] the modes' sum from the note-on."""
    lam = (-rate + 2j * np.pi * f) / SR
    out = np.zeros((len(A), n))
    M = 4096
    phi = np.exp(np.outer(lam, np.arange(M)))
    for b in range(0, n, M):
        out[:, b:b + M] = ((A * np.exp(lam * b)[None]) @ phi).real[:, :n - b]
    return out


def search(Xa, Xb, n, on, fc, half, kmax=8):
    """The damped modes near fc that leave least of the strikes Xb, the parts of the note's life counting alike (left()): (f, rate, dB
    left, the parts' dB). The subspace also from the strikes times exp(+b t), b half and all of the band's own mean decay: the modes stay
    modes (their rates less by b) and the late ones stop being hidden under the early ones' noise."""
    best = (None, None, 0.0, None, 99.0)
    za = [gf._baseband(X, n, fc, half, on / SR + 0.06, n / SR - 0.05) for X in Xa]
    zb = [gf._baseband(X, n, fc, half, on / SR + 0.06, n / SR - 0.05)[0] for X in Xb]
    fs, f_c = za[0][1], za[0][2]
    za = [z[0] for z in za]
    Nf = min(len(z) for z in za + zb)
    t = np.arange(Nf) / fs
    zb = [z[:Nf] for z in zb]
    env = np.mean([np.log(np.abs(z[:Nf]) ** 2 + 1.8 * FLOOR * half / SR) / 2 for z in za], 0)
    slope = max(0.0, -np.polyfit(t, env, 1)[0])
    for t1 in (1.5, 3.0, 99.0):
        N_ = min(Nf, int(t1 * fs))
        L = N_ // 3
        if L < 12:
            continue
        for up in (0.0, 0.5 * slope, slope):
            C = 0.0
            for z in za:
                z = z[:N_] * np.exp(up * t[:N_])
                H = np.lib.stride_tricks.sliding_window_view(z, L)
                C = C + H @ H.conj().T / (np.sum(np.abs(z) ** 2) + 1e-30)                  # every velocity counts alike
            U = np.linalg.eigh(C)[1][:, ::-1]
            for M in range(1, kmax + 1):
                lam = np.linalg.eigvals(np.linalg.lstsq(U[:-1, :M], U[1:, :M], rcond=None)[0])
                off, rate = np.angle(lam) * fs / (2 * np.pi), -np.log(np.abs(lam) + 1e-300) * fs + up
                ok = (np.abs(off) < 0.6 * half) & (rate > -0.3) & (rate < 80.0)
                if not ok.any():
                    continue
                off, rate = off[ok], np.clip(rate[ok], 0.05, None)
                V = np.exp(np.outer(np.arange(Nf), (-rate + 2j * np.pi * off) / fs))
                P = V @ np.linalg.pinv(V, rcond=1e-6)
                q = left([z - P @ z for z in zb], zb, fs, half)
                db = 10 * np.log10(np.mean(10 ** (q / 10)))
                if db + 0.3 * len(off) < best[4]:
                    best = (f_c + off, rate, db, q, db + 0.3 * len(off))
    return best[:4]


def held(f, rate, cl, X, Y, n, on):
    """Per partial: what is left of its band over 0.1-5.9 s, dB re the takes; the same per part of PARTS (left()); the rest itself."""
    A = solve(f, rate, cl, X, n, on)
    R = Y.copy()
    R[:, on:] -= render(f, rate, A, n - on)
    XR = np.fft.fft(R, axis=1)
    out, parts = {}, {}
    ids = sorted(set(cl.tolist()), key=lambda c: f[cl == c].mean())
    fc = np.array([f[cl == c].mean() for c in ids])
    for i, c in enumerate(ids):
        gap = np.min(np.abs(np.delete(fc, i) - fc[i])) if len(fc) > 1 else 100.0
        h = max(min(25.0, 0.45 * gap), 2.0)
        zd = [gf._baseband(x, n, fc[i], h, on / SR + 0.06, n / SR - 0.05) for x in XR]
        parts[c] = left([z[0] for z in zd], [gf._baseband(x, n, fc[i], h, on / SR + 0.06, n / SR - 0.05)[0] for x in X], zd[0][1], h)
        e = [sum(np.sum(np.abs(gf._baseband(x, n, fc[i], h, on / SR + 0.1, n / SR - 0.05)[0]) ** 2) / (np.sum(np.abs(gf._baseband(y, n, fc[i], h, on / SR + 0.1, n / SR - 0.05)[0]) ** 2) + 1e-30)
                 for x, y in zip(XR, X)) / len(X)]
        out[c] = 10 * np.log10(e[0] + 1e-12)
    return out, parts, R


def repair(k, bank, log):
    t0 = time.perf_counter()
    m = gf.load_model(os.path.join(bank, f"key{k}.npz"))
    damp = float(np.load(os.path.join(bank, f"key{k}.npz"))["damp"])
    train, _, _ = s2.load_key(k, -200.0, DUR)
    clips = sorted([c for c in train if c.take in (0, 1)], key=lambda c: (c.take, c.vel))
    on, n = clips[0].on, len(clips[0].y)
    Y = np.stack([c.y for c in clips])
    X = np.fft.fft(Y, axis=1)
    a, b = [i for i, c in enumerate(clips) if c.take == 0], [i for i, c in enumerate(clips) if c.take == 1]
    f, rate, cl = m.f.copy(), m.rate.copy(), m.cluster.copy()
    q0, p0, R = held(f, rate, cl, X, Y, n, on)
    ids = sorted(q0, key=lambda c: f[cl == c].mean())
    fc = np.array([f[cl == c].mean() for c in ids])
    score = lambda p: 10 * np.log10(np.mean(10 ** (p / 10)))
    bad = [(i, c) for i, c in enumerate(ids) if q0[c] >= REDO or p0[c].max() >= WORST]
    new = {}
    for i, c in bad:
        gap = np.min(np.abs(np.delete(fc, i) - fc[i])) if len(fc) > 1 else 100.0
        fn, rn, db, _ = search(X[a], X[b], n, on, fc[i], max(min(25.0, 0.45 * gap), 3.0))
        if fn is not None and db < score(p0[c]) - 0.5:
            new[c] = (fn, rn)
    was = {c: (f[cl == c], rate[cl == c]) for c in new}

    def put(d):
        nonlocal f, rate, cl
        for c, (u, v) in d.items():
            f, rate, cl = np.concatenate([f[cl != c], u]), np.concatenate([rate[cl != c], v]), np.concatenate([cl[cl != c], np.full(len(u), c)])
    put(new)
    q1, p1, R = held(f, rate, cl, X, Y, n, on)
    back = [c for c in new if score(p1[c]) > score(p0[c]) - 0.3]                          # solved with their neighbours they hold no better: as before
    if back:
        put({c: was[c] for c in back})
        q1, p1, R = held(f, rate, cl, X, Y, n, on)
    redo = len(new) - len(back)
    # the lines left
    added = []
    for _ in range(3):
        sa, sb = on + int(0.8 * SR), on + int(4.4 * SR)
        w = np.hanning(sb - sa)
        nf = 1 << 18
        P = (np.abs(np.fft.rfft(R[:, sa:sb] * w, nf, axis=1)) ** 2).mean(0)
        L = 10 * np.log10(P / (10 ** -7.4 * np.sum(w ** 2)) + 1e-12)
        fr = np.arange(nf // 2 + 1) * SR / nf
        pk = find_peaks(L, height=LINE, distance=int(2.0 / (SR / nf)))[0]
        pk = [p for p in pk[np.argsort(-L[pk])] if np.min(np.abs(f - fr[p])) >= 2.5 and 25.0 < fr[p] < 11000.0][:30]
        XR, new = np.fft.fft(R, axis=1), 0
        for p in pk:
            if np.min(np.abs(f - fr[p])) < 2.5:
                continue
            h = max(3.0, min(12.0, 0.8 * np.min(np.abs(f - fr[p]))))
            fn, rn, db, _ = search(XR[a], XR[b], n, on, fr[p], h, 4)
            if fn is None or db > -3.0:
                continue
            c = int(cl.max()) + 1
            f, rate, cl = np.concatenate([f, fn]), np.concatenate([rate, rn]), np.concatenate([cl, np.full(len(fn), c)])
            added.append(f"{fr[p]:.0f}")
            new += 1
        if not new:
            break
        q2, _, R = held(f, rate, cl, X, Y, n, on)
    q2, p2, _ = held(f, rate, cl, X, Y, n, on)
    keep = np.argsort(cl, kind="stable")
    f, rate, cl = f[keep], rate[keep], cl[keep]
    A = solve(f, rate, cl, X, n, on)
    g = gf.KeyModel(f, rate, cl, {v: np.mean(np.abs(A[[i for i, c in enumerate(clips) if c.vel == v]]) ** 2, 0) / 2 for v in sorted({c.vel for c in clips})},
                    m.lead_ms, m.len_ms, m.periods, m.max_cpl_ms)
    g.C0, g.gv = {}, {v: {} for v in g.Q}
    for c in sorted(set(cl.tolist())):
        j = cl == c
        Ac = A[:, j]
        pw = np.mean(np.sum(np.abs(Ac) ** 2, 1)) + 1e-30
        C = Ac.T @ Ac.conj() / len(Ac) / pw
        g.C0[c] = (C + C.conj().T) / 2 + 1e-6 * np.eye(int(j.sum()))
        for v in g.gv:
            g.gv[v][c] = float(np.mean(np.sum(np.abs(Ac[[i for i, x in enumerate(clips) if x.vel == v]]) ** 2, 1)) + 1e-30)
    v0, v2 = (np.array(list(q.values())) for q in (q0, q2))
    w0, w2 = (np.array([p.max() for p in q.values()]) for q in (p0, p2))
    log(f"   key {k}: {m.K} -> {len(f)} modes, {len(q0)} -> {len(q2)} partials; {redo} of {len(bad)} badly held partials searched anew; held worse than {REDO:g} dB in all: {int((v0 >= REDO).sum())} -> {int((v2 >= REDO).sum())}, "
        f"than {WORST:g} dB in a part of their life: {int((w0 >= WORST).sum())} -> {int((w2 >= WORST).sum())}; left, median {np.median(v0):.1f} -> {np.median(v2):.1f} dB, the worst part {np.median(w0):.1f} -> {np.median(w2):.1f}; "
        f"{len(added)} lines added ({' '.join(added[:14])}{' ...' if len(added) > 14 else ''}); {time.perf_counter() - t0:.0f} s")
    return g, damp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", type=int, nargs="*", default=list(range(21, 109)))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    def log(s):
        print(s, flush=True)
        with open(os.path.join(a.out, "log.txt"), "a") as fh:
            fh.write(s + "\n")
    for k in a.keys:
        g, damp = repair(k, a.bank, log)
        gf.save_model(os.path.join(a.out, f"key{k}.npz"), g, damp=np.array(damp))


if __name__ == "__main__":
    main()

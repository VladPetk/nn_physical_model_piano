"""The damper, read from the takes: what each partial's modes are multiplied by after the key-up (2026-12-10).

    python scripts/spec_damp.py --scaffold runs/spec_notes/scaffold74e [--keys 45,60] [--cpu]

After the key-up the sound is not the modes' sum times one exponential (the bank's `damp`): it stays nearly level for 20-30 ms, falls
at 80-200 dB/s, then goes into a slow tail 30-50 dB down (runs/spec_notes/m1_repeat/log.txt, "after the key-up"). The law kept here,
per partial: a gain in dB at the times KNOTS after the key-up, interpolated in dB, the same at every velocity and hold.

How it is read: for every take, the sound from 60 ms before the key-up is written as the sum over the partials of (the partial's own
free modes) x (a complex gain, linear between the knots), by least squares; the gain's size against its size before the key-up is the
take's law; the takes' laws are averaged in power. Two laws: from the main set (held 6 s, takes 0 and 1 of ten velocities), where most
partials are near their floor at the key-up, and from the release set's velocity 40 (held 0.1, 0.3, 1 s; one take each). Averaged in one
they made short notes 5-10 dB wrong at 200-450 ms (runs/spec_notes/f88/log.txt). Velocity 90's releases are held out. The start (what is
not the modes) is damped by the partials' mean law (kept as `mean`), but for the knock: between the partials a share of it per octave goes
on as if the key were held (knock_share, kept as `share`). What neither explains is the release's own sound, the same at every velocity
(to 50 dB on keys 84-108): kept as a waveform per hold (0.1 and 0.3 s from velocity 40; 1 s and more from the twenty takes held 6 s).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_notes as N  # noqa: E402
from spec_notes import sm, SR  # noqa: E402

sm.READ_DAMPER = False
KNOTS = np.array([0.0, 0.015, 0.03, 0.045, 0.06, 0.08, 0.1, 0.13, 0.17, 0.22, 0.3, 0.45, 0.7, 1.1, 1.9])
FADE = int(0.2 * SR)
B0 = 0.06                          # s before the key-up the fit begins
HOLDS = (0.1, 0.3, 1.0)
FORM = "rate0"                     # how a partial goes on under the law: free: its free modes; rate0: without their own decay; frozen: one sinusoid
LOW = 1e-5                         # a partial enters a take's fit when its free amplitude at the key-up is over -100 dBFS
F64, C128 = torch.float64, torch.complex128


def basis(u):
    """[knots + 1, n] the gain's hats on the times u (s): a constant before the key-up and at 0, then linear between the knots."""
    H = np.zeros((len(KNOTS), len(u)))
    for i in range(len(KNOTS)):
        e = np.zeros(len(KNOTS))
        e[i] = 1
        H[i] = np.interp(u, KNOTS, e)
    return H


def read_take(y, f, rate, cl, A, hold, dev, ridge=1e-3, ref=None, toward=False):
    """The partials' gains at the knots from one take y (from the note-on on). A [K] its modes' amplitudes at the note-on.
    ref {partial: [knots] dB}: the curve the gain is written against (straight in dB between the knots): the hats alone, straight in
    amplitude, run 5 dB over a decay of 20 dB between two knots. toward: the ridge draws the gains to ref itself (the strike as the table has it), not to 0.
    Returns (partials' numbers, gains [np, knots] complex, power of each partial at the key-up)."""
    n0, n1 = int(round((hold - B0) * SR)), min(int(round((hold + KNOTS[-1]) * SR)), len(y))
    t = torch.arange(n0, n1, device=dev, dtype=F64) / SR
    u = t.cpu().numpy() - hold
    lam = torch.as_tensor(-rate + 2j * np.pi * f, dtype=C128, device=dev)
    a = torch.as_tensor(A, dtype=C128, device=dev)
    cs = np.unique(cl)
    tt = t[:int(B0 * SR)]
    P, keep = [], []
    for c in cs:
        m = torch.as_tensor(np.nonzero(cl == c)[0], device=dev)
        z = (a[m, None] * torch.exp(lam[m, None] * t[None])).sum(0)
        if FORM != "free":
            b, q = a[m] * torch.exp(lam[m] * hold), len(tt)
            om = lam[m].imag if FORM == "rate0" else (lam[m].imag * b.abs() ** 2).sum()[None] / (b.abs() ** 2).sum()
            if FORM == "frozen":
                b = b.sum()[None]
            z = torch.cat([z[:q], (b[:, None] * torch.exp(1j * om[:, None] * (t[q:] - hold)[None])).sum(0)])
        s = float((z[:len(tt)].abs() ** 2).mean())
        if s > LOW ** 2:
            keep.append(c)
            P.append((z, s))
    if not keep:
        return np.array([]), np.zeros((0, len(KNOTS))), np.array([]), y[n0:n1]
    H = torch.as_tensor(basis(u), device=dev)
    yy = torch.as_tensor(y[n0:n1], device=dev, dtype=F64)
    nk, npk = len(KNOTS), len(keep)
    lo = [max(0, int((KNOTS[i - 1] if i else -B0) * SR + B0 * SR)) for i in range(nk)]
    hi = [int((KNOTS[min(i + 1, nk - 1)] + B0) * SR) + 1 for i in range(nk)]
    # columns: Re (g z) = g_r Re z - g_i Im z; scaled by the partial's size at the key-up
    Z = torch.stack([z / s ** 0.5 for z, s in P])                                # [np, n]
    back = np.ones((npk, nk))
    if ref is not None:
        R = np.stack([np.interp(u, KNOTS, ref[c]) for c in keep])
        Z = Z * torch.as_tensor(10 ** (R / 20), device=dev)
        back = np.stack([10 ** (np.asarray(ref[c]) / 20) for c in keep])
    Zr = torch.cat([Z.real, -Z.imag])                                              # [2 np, n]
    d = 2 * npk
    G = torch.zeros((nk * d, nk * d), dtype=F64, device=dev)
    r = torch.zeros(nk * d, dtype=F64, device=dev)
    for i in range(nk):
        a0, a1 = lo[i], min(hi[i], Zr.shape[1])
        Ci = Zr[:, a0:a1] * H[i, a0:a1]
        r[i * d:(i + 1) * d] = Ci @ yy[a0:a1]
        G[i * d:(i + 1) * d, i * d:(i + 1) * d] = Ci @ Ci.T
        if i + 1 < nk:
            b0 = lo[i + 1]
            X = (Zr[:, b0:a1] * H[i, b0:a1]) @ (Zr[:, b0:a1] * H[i + 1, b0:a1]).T
            G[i * d:(i + 1) * d, (i + 1) * d:(i + 2) * d] = X
            G[(i + 1) * d:(i + 2) * d, i * d:(i + 1) * d] = X.T
    if toward:
        own = torch.tensor([s ** 0.5 for _, s in P] + [0.0] * npk, dtype=F64, device=dev).repeat(nk)
        r = r + ridge * torch.diagonal(G) * own
    G = G + torch.diag(ridge * torch.diagonal(G) + 1e-6)
    g = torch.linalg.solve(G, r).reshape(nk, 2, npk)
    g = torch.complex(g[:, 0], g[:, 1]).T
    fit = torch.zeros_like(yy)
    for i in range(nk):
        fit += ((g[:, i, None] * Z).real.sum(0)) * H[i]
    sizes = np.array([s for _, s in P])
    return np.array(keep), (g.cpu().numpy() * back / np.sqrt(sizes)[:, None]), sizes, (yy - fit).cpu().numpy()


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


GROUPS = ("short", "6 s")          # the two laws: the release set's holds of 0.1-1 s, the main set's 6 s


def knock_share(k, f):
    """[NB] the share of the knock that goes on after the key-up: between the partials f, 0.1-0.7 s after it, velocity 40's releases of
    0.1 and 0.3 s regressed per octave on the held takes at the same times since the strike, with the pitch's prior (sm.knock_prior, sd PRIOR_SD);
    the regression's error (from the coherence) times ERR: the release's own sound is in the way, and it is not noise."""
    f1 = 440.0 * 2 ** ((k - 69) / 12)
    p = sm.knock_prior(f1)
    if k > sm.LAST_DAMPER:
        return np.ones(len(p))
    num, den = p / PRIOR_SD ** 2, np.full(len(p), PRIOR_SD ** -2.0)
    X = np.mean([np.asarray(y) for y in N.main_takes(k, 40)[:2]], 0)
    for hold in HOLDS[:2]:
        r = np.asarray(N.load("release", k, 40, 0, hold, 5 * SR))
        s = slice(N.PRE + int((hold + 0.1) * SR), N.PRE + int((hold + 0.7) * SR))
        w = np.hanning(s.stop - s.start)
        n = 2 * len(w)
        R, H, m = np.fft.rfft(r[s] * w, n), np.fft.rfft(X[s] * w, n), sm.knock_mask(f, f1, n)
        for b, q in enumerate(sm.band_masks(n)):
            q = q * m
            e, c = np.sum(q * np.abs(H) ** 2), np.sum(q * (H.conj() * R).real)
            left = max(np.sum(q * np.abs(R) ** 2) - c ** 2 / (e + 1e-30), 0.0)
            dof = np.sum(q) / 3 + 1e-9                                                                # zero-padded twice, the window's width 1.5
            if dof > 4:
                se2 = ERR ** 2 * left / (2 * dof) / (e + 1e-30) + 1e-4
                num[b] += c / (e + 1e-30) / se2
                den[b] += 1 / se2
    return np.clip(num / den, 0.0, 1.0)


PRIOR_SD, ERR = 0.3, 4.0


def key_law(k, dev, rounds=3):
    """The laws read `rounds` times, each against the one before (the first against the partials' mean of a reading without one)."""
    ref, mean = None, np.zeros(len(KNOTS))
    kd = sm.key_data(k)
    share = knock_share(k, np.array([kd.f[kd.cl == c].mean() for c in kd.clusters]))
    for r in range(rounds):
        kd, (law, w), own, off = _key_law(k, dev, ref, mean, share)
        if w.sum() > 0 and k <= sm.LAST_DAMPER:
            mean = (law[0] * w[0][:, None]).sum(0) / max(w[0].sum(), 1e-9)
        if r == 0 and w.sum() > 0:
            law = np.stack([np.repeat(((l * v[:, None]).sum(0) / max(v.sum(), 1e-9))[None], len(l), 0) for l, v in zip(law, w)])
        ref = [{c: np.maximum(l[i], -90.0) for i, c in enumerate(kd.clusters)} for l in law]
    return kd, (law, w), mean, share, own, off


def _key_law(k, dev, ref, mean, share):
    """(laws [short, 6 s; ncl, knots] dB, their order the key's clusters; the weights behind them; the takes' own laws)."""
    kd = sm.key_data(k).use_repeat(N.FIT_T, N.HELD_V)
    z = np.load(os.path.join(sm.SCAFFOLD, "table", f"key{k}.npz"))
    vs, rep, lam = list(z["vels"]), kd.rep, -kd.rate + 2j * np.pi * kd.f
    nc, nk = len(kd.clusters), len(KNOTS)
    S = {g: np.zeros((2, nc, nk)) for g in GROUPS}                          # sums over takes: power after, power before; per group
    own = []
    f = np.array([kd.f[kd.cl == c].mean() for c in kd.clusters])
    mask = sm.knock_mask(f, 440.0 * 2 ** ((k - 69) / 12), 2 * rep.st.shape[1])

    def add(g, tag, y, A, hold):
        c, G, s, left = read_take(y, kd.f, kd.rate, kd.cl, A, hold, dev, ref=None if ref is None else ref[int(hold > 3)])
        for ci, gi, si in zip(c, G, s):
            i = kd.clusters.index(ci)
            p = np.abs(gi) ** 2 * si                                       # the partial's power at the knots, as if its free modes stood still
            if g:
                S[g][0, i] += p
                S[g][1, i] += p[0]
            own.append((tag, i, db(p / p[0]), si))
        r = left[int(round(B0 * SR)):][:int(KNOTS[-1] * SR)].copy()         # what the partials leave from the key-up on
        r[-FADE:] *= np.linspace(1, 0, FADE)
        return r
    off = [None, None, 0.0]
    for v in N.FIT_V:
        for t in N.FIT_T:
            i = vs.index(v)
            y = N.load("main", k, v, t, 6.0, N.T)[N.PRE:]                    # at the file's time (the key-up's), the amplitudes moved by the lag
            off[2] = off[2] + add("6 s", f"6 s v{v}", y, z["A"][i, t].astype(complex) * np.exp(-lam * z["lag"][i, t]), 6.0) / (len(N.FIT_V) * len(N.FIT_T))
    for v in (40, 90):
        st = rep.start(v)
        h, d = rep.times(v)
        A = rep.mean(v) * np.exp(-lam / SR * d)
        B = sm.split_bands(st)
        Bk = np.fft.irfft(np.fft.rfft(B, 2 * B.shape[1]) * mask, 2 * B.shape[1])[:, :B.shape[1]]
        for hold in HOLDS:
            y = N.load("release", k, v, 0, hold, N.PRE + int((hold + 2) * SR))[N.PRE - sm.LEAD:]
            m = min(len(st), len(y) - h)
            g = 10 ** (np.interp((np.arange(m) + h - sm.LEAD) / SR - hold, KNOTS, mean) / 20)                       # the start, as Damper.release_start has it
            y[h:h + m] -= (B[:, :m] * g + Bk[:, :m] * share[:, None] * (1 - g)).sum(0)
            r = add("short" if v == 40 else None, f"{hold:g} s v{v}", y[sm.LEAD:], A, hold)
            if v == 40 and hold < 1:
                off[HOLDS.index(hold)] = r
    return kd, pool(f, S), own, np.stack(off)


N0 = 10 ** (-85 / 10)               # a partial's power at the key-up (summed over a group's takes) that weighs as much as its neighbours' law
WIDTH = 0.35                        # octaves: how far a neighbour's law reaches


def pool(f, S):
    """Per group the partials' laws, each drawn to its neighbours' where little power is behind it: ([2, ncl, knots] dB, weights [2, ncl])."""
    d = np.log2(f[:, None] / f[None]) / WIDTH
    K = np.exp(-0.5 * d ** 2) + 1e-4 / (1 + d ** 2)
    laws, ws = [], []
    for g in GROUPS:
        a, b = S[g]
        law, w = db(a / np.maximum(b, 1e-30)), b / (b + N0)
        nb = np.stack([(K * w[:, n]) @ law[:, n] / np.maximum((K * w[:, n]).sum(1), 1e-30) for n in range(law.shape[1])], 1)
        law = w * law + (1 - w) * nb
        law = law - law[:, :1]
        laws.append(np.minimum.accumulate(np.minimum(law, 0.0), 1))
        ws.append(w[:, 0])
    return np.stack(laws), np.stack(ws)


def cmd_make(a, dev):
    out = os.path.join(a.scaffold, "damper")
    os.makedirs(out, exist_ok=True)
    for k in [int(x) for x in a.keys.split(",")]:
        t0 = time.time()
        kd, (law, w), mean, share, own, off = key_law(k, dev)
        rep = kd.rep
        f = np.array([kd.f[kd.cl == c].mean() for c in kd.clusters])
        ext = lambda a: np.concatenate([a, a[..., -1:] + 4.0 * np.minimum((a[..., -1:] - a[..., -2:-1]) / (KNOTS[-1] - KNOTS[-2]), -10.0)], -1)       # 4 s on at the last slope
        np.savez(os.path.join(out, f"key{k}.npz"), knots=np.append(KNOTS, KNOTS[-1] + 4.0), law=ext(law), mean=ext(mean), share=share, off=off.astype(np.float32), off_holds=np.array(HOLDS), weight=w, clusters=np.array(kd.clusters), f=f)
        # what it leaves: velocity 90's releases, the partials' own laws against it, power-weighted over the partials
        row = []
        for tg in ("6 s", "0.1 s v40", "0.3 s v40", "1 s v40", "0.1 s v90", "0.3 s v90", "1 s v90"):
            q = [(i, g, s) for tag, i, g, s in own if tag.startswith(tg)]
            if q:
                P = sum(s * 10 ** (g / 10) for i, g, s in q)
                M = sum(s * 10 ** (law[int(tg == "6 s"), i] / 10) for i, g, s in q)
                row.append(f"{tg}: " + " ".join(f"{x:+.0f}" for x in db(P / M)))
        print(f"key {k} ({time.time() - t0:.0f} s), damp in the bank {kd.damp:.1f}; knots ms {(KNOTS * 1000).astype(int).tolist()}; the knock's share " + " ".join(f"{x:.2f}" for x in share) + "; law, weighted mean, short / 6 s: " + " / ".join(" ".join(f"{x:.0f}" for x in (l * v[:, None]).sum(0) / max(v.sum(), 1e-9)) for l, v in zip(law, w)))
        print("    the takes' power over the law's (dB, summed over the partials): " + "; ".join(row), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaffold", default="runs/spec_notes/scaffold74e")
    ap.add_argument("--keys", default=",".join(map(str, N.KEYS12)))
    ap.add_argument("--form", default=FORM)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cpu") if a.cpu else N.dev_()
    FORM = a.form
    sm.set_scaffold(a.scaffold)
    cmd_make(a, dev)

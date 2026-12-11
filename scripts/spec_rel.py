"""The release read on three velocities at every recorded hold (2026-12-11; runs/spec_notes/rel_pass): the second form of spec_model.Damper, keys 36-91.

    python scripts/spec_rel.py make [--keys 48,60]       # runs/spec_notes/scaffold74f/damper/key<k>.npz, from scaffold74e
    python scripts/spec_rel.py plant                     # the known answer: curves planted on the model's own strikes, read back

Read on: velocities 40, 65, 90 held 0.035, 0.06, 0.1, 0.3, 1, 2.5 s, one take each (data/pianoteq/steinway_d_dry's release set, and steinway_d_dry_release2);
the 6 s notes' law stays the one scripts/spec_damp.py read. Per hold and partial: a gain (dB) and a turn of phase at the knots, the three takes pooled by
power (so mostly velocity 90), weak partials drawn to their neighbours (spec_damp.pool), the turn shrunk by the same weight. What the partials and the start
leave is split per octave band in a part that is the same at every velocity and one that grows as the start's energy in the band: least squares over the three
velocities, each part shrunk by its own error (from the one degree of freedom left, per doubling stretch)."""
import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_damp as SD  # noqa: E402
import spec_notes as N  # noqa: E402
from spec_notes import sm, SR  # noqa: E402

sm.READ_DAMPER = True              # spec_damp turns it off while it makes the files
OLD, NEW, TAKES2 = "runs/spec_notes/scaffold74e", "runs/spec_notes/scaffold74f", "data/pianoteq/steinway_d_dry_release2"
VELS, HOLDS, KEYS = (40, 65, 90), (0.035, 0.06, 0.1, 0.3, 1.0, 2.5), tuple(range(36, 92))
RIDGE = 1e-2
NK, LN = len(SD.KNOTS), np.log(10) / 20
NL = int(SD.KNOTS[-1] * SR)
_IX = {}


def load2(set_, key, vel, take, hold):
    """One take of the new folder, left channel, from LEAD samples before the note-on: float64."""
    if not _IX:
        for d in json.load(open(os.path.join(TAKES2, "index.json"))):
            _IX[(d["set"], d["key"], d["vel"], d["take"], d["hold"])] = d
    d = _IX[(set_, key, vel, take, hold)]
    return sf.read(os.path.join(TAKES2, d["file"]), start=d["start"] + d["note_on"] - sm.LEAD, frames=d["length"] - d["note_on"] + sm.LEAD, dtype="float64", always_2d=True)[0][:, 0]


def fitted(key, vel, hold):
    """The take the pass reads at (vel, hold), from LEAD before the note-on."""
    if hold in (0.1, 0.3, 1.0):
        return load2("rel_fit_65", key, vel, 0, hold) if vel == 65 else N.load("release", key, vel, 0, hold, N.PRE + int((hold + 2) * SR))[N.PRE - sm.LEAD:]
    return load2("rel_fit_new", key, vel, 0, hold)


def kd_(k):
    kd = sm.key_data(k)
    return kd if kd.rep is not None else kd.use_repeat(N.FIT_T, N.HELD_V)


def ext(a):
    return np.concatenate([a, a[..., -1:] + 4.0 * np.minimum((a[..., -1:] - a[..., -2:-1]) / (SD.KNOTS[-1] - SD.KNOTS[-2]), -10.0)], -1)


def gains(kd, v, hold, y, law, mean, dev):
    """([ncl, knots] the partials' complex gains x their size at the key-up, the key-up's phase 0; what is left from the key-up on) of the take y."""
    rep, lam = kd.rep, -kd.rate + 2j * np.pi * kd.f
    h, d = rep.times(v)
    A, B, y = rep.mean(v) * np.exp(-lam / SR * d), sm.split_bands(rep.start(v)), y.copy()
    m = min(B.shape[1], len(y) - h)
    g = 10 ** (np.interp((np.arange(m) + h - sm.LEAD) / SR - hold, SD.KNOTS, mean) / 20)
    y[h:h + m] -= (B[:, :m] * g + kd.damper.knock(B)[:, :m] * kd.damper.share[:, None] * (1 - g)).sum(0)
    SD.B0 = float(np.clip(hold - d / SR - 0.002, 0.012, 0.06))
    c, gg, s, left = SD.read_take(y[sm.LEAD:], kd.f, kd.rate, kd.cl, A, hold, dev, ridge=RIDGE, ref={c: np.maximum(law[i], -90.0) for i, c in enumerate(kd.clusters)}, toward=True)
    Z = np.zeros((len(kd.clusters), NK), complex)
    for ci, gi, si in zip(c, gg, s):
        Z[kd.clusters.index(ci)] = gi * np.conj(gi[0]) / max(abs(gi[0]), 1e-30) * si ** 0.5
    o = np.zeros(NL)
    left = left[int(round(SD.B0 * SR)):][:NL]
    o[:len(left)] = left
    o[-SD.FADE:] *= np.linspace(1, 0, SD.FADE)
    return Z, o


def pooled(f, Z):
    """(law [ncl, knots] dB, turn [ncl, knots] rad, the partials' mean law) of the takes' Z."""
    P, C = sum(np.abs(z) ** 2 for z in Z), sum(z * np.conj(z[:, :1]) for z in Z)
    S = np.stack([P, np.repeat(P[:, :1], NK, 1)])
    l, w = SD.pool(f, dict(zip(SD.GROUPS, (S, S))))
    return l[0], np.unwrap(np.angle(C + 1e-30), axis=1) * w[0][:, None], (l[0] * w[0][:, None]).sum(0) / max(w[0].sum(), 1e-9)


def split(kd, L):
    """The takes' leftovers L {v: [n]} -> (the part the same at every velocity [n], the part that grows with the strike [NB, n] at velocity 90's size, their shrinking [2, NB, stretches])."""
    e = lambda v: (lambda i, w, s: np.exp((1 - w) * np.log(s[i]) + w * np.log(s[i + 1])))(*kd.rep._at(v)[1:], kd.rep._bands()[1])
    a = np.stack([np.sqrt(e(v) / e(90)) for v in VELS])                              # [3, NB]
    X = np.stack([sm.split_bands(L[v]) for v in VELS])                               # [3, NB, n]
    ed = [0] + [int(x * SR) for x in (0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28)] + [X.shape[-1]]
    R, Q, sh = np.zeros(X.shape[1:]), np.zeros(X.shape[1:]), np.ones((2, X.shape[1], len(ed) - 1))
    ker = np.hanning(int(0.01 * SR) + 2)[1:-1]
    for b in range(X.shape[1]):
        M, w = np.stack([np.ones(3), a[:, b]], 1), 1 / (a[:, b] ** 2 + 0.05)
        I = np.linalg.inv(M.T @ (w[:, None] * M))
        x = I @ (M.T * w) @ X[:, b]                                                  # [2, n]
        res = (w[:, None] * (X[:, b] - M @ x) ** 2).sum(0)                           # one degree of freedom
        s = np.ones_like(x)
        for j in range(len(ed) - 1):
            q = slice(ed[j], ed[j + 1])
            for i in (0, 1):
                sh[i, b, j] = s[i, q] = max(0.0, 1 - res[q].mean() * I[i, i] / (np.mean(x[i, q] ** 2) + 1e-30))
        s = np.stack([np.convolve(np.pad(z, len(ker) // 2 + 1, mode="edge"), ker / ker.sum(), "same")[len(ker) // 2 + 1:][:len(z)] for z in s])
        R[b], Q[b] = x * s
    return R.sum(0), Q, sh, e(90)


def key(k, dev, take=fitted, rounds=2):
    kd = kd_(k)
    z = dict(np.load(os.path.join(OLD, "damper", f"key{k}.npz")))
    f = np.array([kd.f[kd.cl == c].mean() for c in kd.clusters])
    law, turn, means, wave, grown, shr = [], [], [], [], [], []
    for hold in HOLDS:
        l, mn = z["law"][0 if hold <= 1 else 1][:, :NK], z["mean"][:NK]
        for r in range(rounds):
            G = {v: gains(kd, v, hold, take(k, v, hold), l, mn, dev) for v in VELS}
            l, t, mn = pooled(f, [G[v][0] for v in VELS])
        o, q, s, ref = split(kd, {v: G[v][1] for v in VELS})
        for a, b in zip((law, turn, means, wave, grown, shr), (ext(l), np.concatenate([t, t[:, -1:]], 1), ext(mn), o, q, s)):
            a.append(b)
    law.append(z["law"][1]), turn.append(0 * law[0]), means.append(z["mean"]), wave.append(z["off"][2]), grown.append(0 * grown[0])       # the 6 s notes' as they were
    return dict(z, law=np.stack(law), turn=np.stack(turn), means=np.stack(means), off=np.stack(wave).astype(np.float32), grown=np.stack(grown).astype(np.float32), ref_e=ref, law_holds=np.array(HOLDS + (6.0,)), off_holds=np.array(HOLDS + (6.0,)), shrink=np.stack(shr))


def cmd_make(a, dev):
    os.makedirs(os.path.join(NEW, "damper"), exist_ok=True)
    for k in [int(x) for x in a.keys.split(",")] if a.keys else KEYS:
        t0 = time.time()
        np.savez(os.path.join(NEW, "damper", f"key{k}.npz"), **key(k, dev))
        print(f"key {k} {time.time() - t0:.1f} s", flush=True)


def cmd_plant(a, dev):
    """Takes made of one member each with curves known (the model's, bent per partial by up to 3 dB and turned by up to 1.5 rad where the fall is over 25 dB), and a leftover known; read back with three ridges."""
    global RIDGE
    sys.path.insert(0, "scratch")
    for k in (48, 66, 84):
        kd, rng = kd_(k), np.random.default_rng(k)
        D = kd.damper
        f = np.array([kd.f[kd.cl == c].mean() for c in kd.clusters])
        out = {}
        bend = np.interp(SD.KNOTS, [0, 0.1, 0.5, 2], [0, 1, 1, 1])[None] * rng.uniform(-3, 3, (len(f), 1))
        T_ = {}
        for hold in HOLDS:
            l = D.law[0 if hold <= 1 else 1][:, :NK] / LN + bend
            t = rng.uniform(-1.5, 1.5, (len(f), 1)) * np.clip((-l - 25) / 15, 0, 1)
            T_[hold] = (l, t)

        def take(k_, v, hold):
            P, s = sm.repeat(sm.Params([k], torch.device("cpu")), sm.Strikes([k], [v], [0], [int(round(hold * SR))]))
            q = int(rng.choice(len(P.weight[0]), p=np.asarray(P.weight[0]) / np.sum(P.weight[0])))
            n, on, end = int((hold + 2) * SR), int(s.on[0]), int(s.end[0])
            tau = torch.arange(n, device=dev, dtype=torch.float64) - on
            be, ov = tau.clamp(0, end), (tau - end).clamp(min=0)
            lam = torch.as_tensor((-kd.rate + 2j * np.pi * kd.f) / SR, device=dev)
            rise = torch.where(tau < sm.RISE_N, 0.5 * (1 - torch.cos(np.pi * tau.clamp(min=0) / sm.RISE_N)), torch.ones_like(tau)) * (tau >= 0)
            x, u = torch.zeros(n, dtype=torch.float64, device=dev), ov.cpu().numpy() / SR
            l, t = T_[hold]
            for ci, c in enumerate(kd.clusters):
                j = torch.as_tensor(np.nonzero(kd.cl == c)[0], device=dev)
                g = torch.polar(torch.as_tensor(10 ** (np.interp(u, SD.KNOTS, l[ci]) / 20), device=dev), torch.as_tensor(np.interp(u, SD.KNOTS, t[ci]), device=dev))
                x += (g * (torch.as_tensor(P.mu[0][q], device=dev)[j, None] * torch.exp(lam[j, None] * be + 1j * lam[j, None].imag * ov)).sum(0)).real
            y = np.zeros(n + sm.LEAD)
            y[sm.LEAD:] = (x * rise).cpu().numpy()
            st = D.release_start(np.asarray(P.start_m[0][q], float), np.arange(P.start_m[0].shape[-1]) - sm.LEAD + P.start_shift[0] - end).sum(0)
            a0 = on + P.start_shift[0]
            m = min(len(st), len(y) - a0)
            y[a0:a0 + m] += st[:m]
            w = D.off(int(hold * SR))
            a0 = sm.LEAD + int(round(hold * SR))
            m = min(len(w), len(y) - a0)
            y[a0:a0 + m] += w[:m]
            return y
        for ridge in (1e-3, 1e-2, 1e-1):
            RIDGE, rng = ridge, np.random.default_rng(k + 1)
            z = key(k, dev, take)
            row = []
            for i, hold in enumerate(HOLDS):
                p = kd.rep.power(90) * 1.0
                big = p > 1e-3 * p.max()
                e = np.clip(z["law"][i][:, :NK] - T_[hold][0], -15, 15)[big]
                t = np.degrees(z["turn"][i][:, :NK] - T_[hold][1])[big]
                row.append(f"{hold:g} s: {np.sqrt(np.mean(e[:, 2:8] ** 2)):.1f} {np.sqrt(np.mean(e[:, 8:12] ** 2)):.1f} {np.sqrt(np.mean(e[:, 12:] ** 2)):.1f} dB, {np.median(np.abs(t[:, 2:12])):.0f} deg")
            print(f"key {k} ridge {ridge:g}: the curves' error, rms dB at 30-130 / 170-450 / 700 ms on, the turn's median | " + " | ".join(row), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--keys", default="")
    a = ap.parse_args()
    sm.set_scaffold(OLD)
    {"make": cmd_make, "plant": cmd_plant}[a.cmd](a, N.dev_())

"""The repeatable part (spec_model.Repeat, repeat(P, S)): its known-answer checks before any take is fitted (runs/spec_notes/m1_repeat/).

    python scripts/spec_n1.py cells      # the fast version against the reference, cell by cell: notes and a passage
    python scripts/spec_n1.py grad       # the gradient against finite differences
    python scripts/spec_n1.py draws      # the expected level against the mean of draws
    python scripts/spec_n1.py truth      # on draws, each number stepped alone: the loss's minimum
    python scripts/spec_n1.py split      # what the loss sees of the split between what repeats and what scatters
"""
import math
import sys
import time

import numpy as np
import torch

import spec_notes as N
from spec_notes import C, SR, fa, sl, sm

import spec_f1 as F
import spec_h1 as H1

OUT = N.RUNS + "m1_repeat/"
now = lambda: time.strftime("%Y-%m-%d %H:%M")
DB = math.log(10) / 10
SPREAD = "takes"
sync = torch.cuda.synchronize


def use(keys, on=True, all_=False):
    for k in keys:
        kd = sm.key_data(int(k))
        if on and (kd.rep is None):
            kd.use_repeat(None if all_ else N.FIT_T, () if all_ else N.HELD_V, SPREAD)
        elif not on:
            kd.use_gaussian()


def cmd_cells():
    dev = F.dev_()
    log = C.logger(OUT + "log.txt")
    log(f"== the fast version against the reference with the repeatable part on ({now()}): 16 notes of 4 s (keys of the 12, velocities 10-127, held and with a key-up, some with the soft pedal), then the saved 20 s passage's strikes (no path); "
        f"noise level {H1.FLOOR:g} dBFS, no noise drawn ==")
    log("   expectation (written before the run): as without it (spec_loss/h1_notes, h2_passage): every pooled region-octave bin within 1 %, but the ERB <125 Hz bins up to 2 % by the reference's own wrap; time estimate 5 min, the passage most of it")
    looks = [sl.Look(n) for n in F.LOOKS]

    def run(name, E, cases):
        sc = C.Scorer(E)
        keep = {li: H1.kept(E, li) for li in range(3)}
        fl = sc.flat(E.floor(10 ** (H1.FLOOR / 10)))
        T_, U_ = H1.Tally(looks), H1.Tally(looks)
        tr = tf = 0.0
        for nm, P, S, k1 in cases:
            Q, S2 = sm.repeat(P, S)
            sync(); t0 = time.perf_counter()
            with torch.no_grad():
                Er = sc.flat(sm.expected(E, Q, S2, None))
            sync(); t1 = time.perf_counter()
            c = fa.Clip(E, Q, S2)
            sync(); t2 = time.perf_counter()
            Ef = c.F.flat_looks(fa.expected_flat(c, Q))
            sync(); tf += time.perf_counter() - t2; tr += t1 - t0
            T_.add(nm, sc, keep, S2.on / SR, Ef, Er, fl)
            Q.lvl[k1][H1.partial_index(k1, 1)] += 0.5 * DB
            U_.add(nm, sc, keep, S2.on / SR, c.F.flat_looks(fa.expected_flat(c, Q)), Ef, fl)
        log(f"   -- {name}: reference {tr:.1f} s, fast {tf:.2f} s")
        T_.report(log)
        c1, c2 = (sum(v.cost.values()) for v in (T_, U_))
        log(f"   the approximation's cost {c1:.1f} in the loss's units; partial 1 of {'every note' if name == 'notes' else 'the most played key'} 0.5 dB up: {c2:.1f}; ratio {c1 / c2:.4f} (mark: under 0.10)")
    rng = np.random.default_rng(4)
    cs = []
    for i, k in enumerate([21, 29, 37, 45, 53, 60, 68, 76, 84, 92, 100, 108, 21, 53, 76, 100]):
        use([k])
        v = N.VELS[(5 * i) % 12]
        cs.append((f"k{k}v{v}", sm.Params([k], dev), sm.Strikes([k], [v], [2400 + int(rng.integers(0, 16384))], None if i % 3 == 0 else [int((0.08, 0.4, 1.2)[i % 4 % 3] * SR)], [(0, 0, 1.0, 0.5)[i % 4]]), k))
    run("notes", sl.Engine(looks, 4 * SR, dev), cs)
    S0 = F.passage_strikes()
    if sm.SCAFFOLD is not None:                                    # the passage's keys moved to the nearest of the 12 (the scaffold has no others yet)
        S0.key = np.array([min(N.KEYS12, key=lambda q: abs(q - k)) for k in S0.key])
    ks = sorted(set(S0.key.tolist()))
    use(ks)
    run("passage", sl.Engine(looks, F.T_PASS, dev), [("passage", sm.Params(ks, dev), S0, int(np.bincount(S0.key).argmax()))])


def note_case(S, k, v, P=None, hold=None, soft=0.0):
    use([k])
    P = P or sm.Params([k], S.dev)
    Q, S2 = sm.repeat(P, sm.Strikes([k], [v], [N.PRE], [int(hold * SR) if hold else N.HOLD], [soft]))
    return Q, S2, fa.Clip(S.E, Q, S2)


def cmd_grad():
    dev = N.dev_()
    log = C.logger(OUT + "log.txt")
    log(f"== the gradient with the repeatable part on ({now()}): key 45 v60 and key 84 v100 against take 0 at -54 dBFS, the model wrong on purpose (levels +-2 dB, decays 10 %, the start -2.6 dB, 1 ms late); central differences at two steps carried to 0 ==")
    log("   expectation (written before the run): within 1 % wherever the gradient is not tiny; time estimate 20 s")
    S = N.Setup(dev)
    fl = S.floor(-54.0)
    for k, v, hold in ((45, 60, None), (84, 100, None), (60, 90, 0.3)):
        Q, S2, c = note_case(S, k, v, hold=hold)
        A = S.levels((N.load("release", k, v, 0, hold, N.T) if hold else N.main_takes(k, v)[0])[None] + N.noise(N.T, -54.0, 1))[0]
        s = torch.as_tensor((-1.0) ** np.arange(len(Q.lvl[k])), device=dev)
        Q.lvl[k], Q.dec[k], Q.att[k] = 2 * DB * s, -math.log(1.1) * s, torch.full((sm.NB,), -0.3, dtype=torch.float64, device=dev)
        d = np.array([24])
        sync(); t0 = time.perf_counter(); _, g = fa.loss_grad(c, Q, A, fl, S.wk, d); sync(); t1 = time.perf_counter() - t0
        out = []
        for what, i, h in (("lvl", 0, 0.05), ("lvl", 2, 0.05), ("dec", 0, 0.02), ("dec", 1, 0.02), ("att", 1, 0.05), ("att", 3, 0.05), ("att", 5, 0.05), ("dmp", 0, 0.02), ("dmp", 2, 0.02), ("on", 0, 1)):
            D = []
            for m in (1, 2):
                f = []
                for sg in (1, -1):
                    P, dd = Q.copy(), d.copy()
                    if what == "on":
                        dd[0] += sg * m
                    else:
                        getattr(P, what)[k][i] += sg * m * h
                    f.append(float(fa.loss_grad(c, P, A, fl, S.wk, dd, grad=False)[0]))
                D.append((f[0] - f[1]) / (2 * m * h))
            fd = (4 * D[0] - D[1]) / 3
            an = float(g[what][0, i] if what == "att" else g[what][i])
            out.append(f"{what}{i} {an:+.2f} ({100 * (an / fd - 1):+.2f} %)")
        log(f"   key {k} v{v}{f' held {hold:g} s' if hold else ''} ({t1:.2f} s a gradient): " + ", ".join(out))


def bins(S, rg):
    return torch.as_tensor((S.li * N.NR + rg) * N.NO + S.oct, device=S.dev)


def cmd_draws():
    dev = N.dev_()
    nd = 200
    log = C.logger(OUT + "log.txt")
    log(f"== the expected level against the mean of draws, the repeatable part on ({now()}): {nd} draws (spec_model.render_gpu, the same strike's mean, scatter and start) of keys 29 v30, 53 v70, 76 v112, 92 v10 held 6 s and 60 v90, 45 v40, 68 v70 (soft pedal), 84 v100 (half soft) held 0.1-1 s, noise at -90 dBFS in both; per look, "
        "region, octave the mean over the cells of draw / expected, its se over the draws ==")
    log("   expectation (written before the run): no bin beyond 3 se but by chance (about 120 bins a note, 0.3 each note), every bin within 1 %; time estimate 6 min")
    S = N.Setup(dev)
    fl = S.floor(-90.0)
    b = bins(S, S.regions())
    nb = 3 * N.NR * N.NO
    keep = torch.as_tensor(S.keep, device=dev)
    cnt = torch.bincount(b[keep], minlength=nb).cpu().numpy()
    z_all, off = [], []
    for k, v, hold, soft in ((29, 30, 6.0, 0.0), (53, 70, 6.0, 0.0), (76, 112, 6.0, 0.0), (92, 10, 6.0, 0.0), (60, 90, 0.1, 0.0), (45, 40, 0.5, 0.0), (68, 70, 1.0, 1.0), (84, 100, 0.2, 0.5)):
        t0 = time.perf_counter()
        Q, S2, c = note_case(S, k, v, hold=hold, soft=soft)
        E = fa.expected_flat(c, Q) + fl
        R = np.zeros((nd, nb))
        for r in range(nd):
            y = sm.render_gpu(Q, S2, N.T, np.random.default_rng([k, v, r, 5]), 1e-9, dev)
            q = torch.where(keep, S.levels(y[None])[0] / E, 0 * E)
            R[r] = torch.bincount(b, q.double(), minlength=nb).cpu().numpy()
        m = cnt >= 10
        x = R[:, m] / cnt[m]
        mean, se = x.mean(0), x.std(0, ddof=1) / math.sqrt(nd)
        z = (mean - 1) / se
        z_all += list(z)
        ix = np.nonzero(m)[0]
        w = np.argsort(-np.abs(z))[:4]
        nm = lambda j: f"{N.LOOKS[j // (N.NR * 8)]} {N.REGIONS[j // 8 % N.NR]} {sl.OCT_NAMES[j % 8]}"
        log(f"   key {k} v{v} held {hold:g} s{f', soft pedal {soft:g}' if soft else ''} ({time.perf_counter() - t0:.0f} s): {m.sum()} bins, z mean {z.mean():+.2f} sd {z.std():.2f}, over 3: {int((np.abs(z) > 3).sum())}; |ratio - 1| median {np.median(np.abs(mean - 1)):.4f}, largest {np.abs(mean - 1).max():.3f}; "
            "largest z: " + "; ".join(f"{nm(ix[j])} {mean[j]:.3f} (z {z[j]:+.1f})" for j in w))


def draw_set(S, keys, vels, nd, floor, seed):
    """[(key, vel, clip, Q, A [nd, ntot])] draws of the model itself."""
    out = []
    for k in keys:
        for v in vels:
            Q, S2, c = note_case(S, k, v)
            ys = np.stack([sm.render_gpu(Q, S2, N.T, np.random.default_rng([k, v, r, seed]), 10 ** (floor / 10), S.dev) for r in range(nd)])
            out.append((k, v, c, Q, S.levels(ys)))
    return out


def loss_of(S, c, Q, A, fl, d=None):
    with torch.no_grad():
        E = torch.where(S.wk > 0, fa.expected_flat(c, Q, d) + fl, torch.ones_like(fl))
        t = 0.0
        for a in A:
            r = torch.where(S.wk > 0, a / E, torch.ones_like(E)).double()
            t += float((S.wk.double() * (r - torch.log(r) - 1)).sum())
    return t


def cmd_truth():
    dev = N.dev_()
    log = C.logger(OUT + "log.txt")
    floor = -74.0 if "f74" in sys.argv else -54.0
    log(f"== on the new model's own draws, each number stepped alone ({now()}): 12 keys x v30/70/112 x 3 draws, noise at {floor:g} dBFS; the loss summed over the notes, re the truth ==")
    log("   expectation (written before the run): the lowest at the truth (0) for every number; time estimate 4 min")
    S = N.Setup(dev)
    fl = S.floor(floor)
    D = draw_set(S, N.KEYS12, (30, 70, 112), 3, floor, 71)
    jobs = [("partial 1 level, dB", "lvl", 1, DB, (-3, -1.5, -0.5, 0, 0.5, 1.5, 3)), ("partial 2 level, dB", "lvl", 2, DB, (-3, -1.5, -0.5, 0, 0.5, 1.5, 3)), ("partial 4 level, dB", "lvl", 4, DB, (-3, -1.5, -0.5, 0, 0.5, 1.5, 3)),
            ("partial 1 decay, %", "dec", 1, 0.01, (-20, -10, -5, 0, 5, 10, 20)), ("partial 4 decay, %", "dec", 4, 0.01, (-20, -10, -5, 0, 5, 10, 20)),
            ("partial 1 damper, %", "dmp", 1, 0.01, (-20, -10, -5, 0, 5, 10, 20)), ("partial 4 damper, %", "dmp", 4, 0.01, (-20, -10, -5, 0, 5, 10, 20)), ("the start, dB", "att", None, DB / 2, (-6, -3, -1, 0, 1, 3, 6)),
            ("the whole strike, samples", "on", None, 1, (-24, -12, -4, 0, 4, 12, 24))]
    for nm, what, p, u, steps in jobs:
        tot = np.zeros(len(steps))
        best = []
        for k, v, c, Q, A in D:
            if p is not None and len(Q.lvl[k]) < p:
                continue
            row = []
            for x in steps:
                P, d = Q.copy(), np.zeros(1, np.int64)
                if what == "on":
                    d[0] = x
                elif what == "att":
                    P.att[k] += x * u
                else:
                    i = sorted(range(len(Q.lvl[k])), key=lambda i_: sm.key_data(k).pnum[sm.key_data(k).clusters[i_]])[p - 1]
                    getattr(P, what)[k][i] += x * u
                row.append(loss_of(S, c, P, A, fl, d))
            tot += row
            best.append(steps[int(np.argmin(row))])
        z = steps.index(0)
        log(f"   {nm:26s} (n {len(best)} notes): " + " ".join(f"{s:+g}:{t - tot[z]:+.0f}" for s, t in zip(steps, tot)) + f"; lowest at {steps[int(np.argmin(tot))]:+g}; per note mean {np.mean(best):+.2f}, sd {np.std(best):.2f}")


def set_split(kd, f):
    """The scatter's share of every partial's power times f (the mean takes the rest): returns an undo."""
    r = kd.rep
    keep = (r.mix, r.mu.copy())
    mix = {}
    for ci, c in enumerate(kd.clusters):
        m, L0 = r.mix[c]
        s0 = min(r.share[ci], 0.999)
        s = min(s0 * f, 0.98)
        mix[c] = (m, L0 * math.sqrt(s / s0))
        r.mu[:, m] *= math.sqrt((1 - s) / (1 - s0))
    r.mix = kd.mix = mix

    def undo():
        r.mix, r.mu = keep
        kd.mix = r.mix
    return undo


def cmd_split():
    dev = N.dev_()
    log = C.logger(OUT + "log.txt")
    log(f"== what the loss sees of the split ({now()}): draws with the table's own split (a scatter of median 17 % of a partial's power), scored by models whose scatter holds 0.01, 1/2, 1, 2, 4 times that share of the power and the mean the rest "
        "(each partial's total unchanged); 12 keys x v30/70/112 x 3 draws ==")
    log("   expectation (written before the run): in a cell of one partial nothing; some in the first 40 ms (the mean adds to the start as a waveform, the scatter as a level) and in filters holding several partials (the bass; ERB, coarse); "
        "the lowest at 1, but shallow against a 0.5 dB error of partial 1; time estimate 3 min")
    S = N.Setup(dev)
    rg = torch.as_tensor(S.regions(), device=dev)
    fs = (0.01, 0.5, 1.0, 2.0, 4.0)
    for floor in (-54.0, -74.0):
        fl = S.floor(floor)
        tot = {}
        pl = {}
        for k in N.KEYS12:
            use([k])
            kd = sm.key_data(k)
            for v in (30, 70, 112):
                Q, S2, c = note_case(S, k, v)
                A = S.levels(np.stack([sm.render_gpu(Q, S2, N.T, np.random.default_rng([k, v, r, 72]), 10 ** (floor / 10), dev) for r in range(3)]))
                g = [n for n, ks in (("21-45", (21, 29, 37, 45)), ("53-76", (53, 60, 68, 76)), ("84-108", (84, 92, 100, 108))) if k in ks][0]
                P = Q.copy()
                P.lvl[k][H1.partial_index(k, 1)] += 0.5 * DB
                pl[g] = pl.get(g, 0.0) + loss_of(S, c, P, A, fl) - loss_of(S, c, Q, A, fl)
                for f in fs:
                    undo = set_split(kd, f)
                    q, s2 = sm.repeat(sm.Params([k], dev), sm.Strikes([k], [v], [N.PRE], [N.HOLD]))
                    cc = fa.Clip(S.E, q, s2)
                    undo()
                    E = torch.where(S.wk > 0, fa.expected_flat(cc, q) + fl, torch.ones_like(fl))
                    for a in A:
                        r = torch.where(S.wk > 0, a / E, torch.ones_like(E)).double()
                        x = torch.bincount(rg, S.wk.double() * (r - torch.log(r) - 1), minlength=N.NR).cpu().numpy()
                        tot[g, f] = tot.get((g, f), 0) + x
        log(f"   noise at {floor:g} dBFS; the loss re the true split, by the scatter's share (times the truth)")
        for g in pl:
            log(f"      keys {g}: " + "; ".join(f"x{f:g} {(tot[g, f] - tot[g, 1.0]).sum():+.1f} (before {(tot[g, f] - tot[g, 1.0])[0]:+.1f}, 0-40 ms {(tot[g, f] - tot[g, 1.0])[1]:+.1f}, 40-600 {(tot[g, f] - tot[g, 1.0])[2]:+.1f}, later "
                                             f"{(tot[g, f] - tot[g, 1.0])[3:].sum():+.1f})" for f in fs if f != 1) + f"; the yardstick, partial 1 up 0.5 dB: {pl[g]:+.1f}")


if __name__ == "__main__":
    sm.set_scaffold("runs/spec_notes/scaffold74e" if "old" not in sys.argv else None)
    SPREAD = "pooled" if "pooled" in sys.argv else "takes"
    C.logger(OUT + "log.txt")(f"-- scaffold {sm.SCAFFOLD}, spread {SPREAD}")
    for c in [x for x in sys.argv[1:] if x not in ("old", "pooled", "f74")]:
        {"cells": cmd_cells, "grad": cmd_grad, "draws": cmd_draws, "truth": cmd_truth, "split": cmd_split}[c]()

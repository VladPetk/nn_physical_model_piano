"""Step 2 of the speed task (2026-12-09, the reviewer's brief): a time per strike in place of the blur.

Each strike gets its own time offset (samples); the strike moves as one piece (onset, key-up, 90 dB cut), the clip's
ends stay fixed; the expected level is computed at the moved time with no smear. The offsets carry a prior: Gaussian,
sd 5 ms, cut at 4 sd, added to the loss as offset^2 / (2 sd^2).

The search (a decision): Fisher scoring on all offsets at once. One pass gives every strike's own level E_i and its
time derivative D_i = dE_i/dt per cell (Engine.band_d: the filter's output and its derivative, 2 Re(conj z dz/dt));
the loss's slope in strike i's offset is -sum_c G_c D_i,c (G = d loss / d E per cell), and its Fisher information
sum_c w (D_i,c / E_c)^2 (the IS loss is the negative log-likelihood of an exponential cell; its expected curvature in
E is w / E^2). The step for every strike is -(slope + prior slope) / (Fisher + prior), at most 5 ms, the offsets kept
within 4 sd and rounded to whole samples; a step that raises the loss is halved. Why: one pass prices all 155 offsets
at about the cost of one evaluation, where a one-dimensional search costs one evaluation per strike per trial; and the
same Fisher information at the truth is the loss's own prediction of how tightly each time is pinned.

    python scripts/spec_g2.py predict            # the pinning prediction at the true moves (before 2a)
    python scripts/spec_g2.py a --floor -54      # 2a on the saved passage (through the path), 3 draws
    python scripts/spec_g2.py b                  # 2b: item 1's ratio check on the passage with the fitted offsets
    python scripts/spec_g2.py c                  # 2c: the late start on check c's scattered bass draws
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_f1 as F  # noqa: E402
import spec_f2 as F2  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402

OUT = "runs/spec_loss/g2_offsets"
SIG = F.SD * SR                      # the prior's sd, samples
CUT = int(round(4 * SIG))
MAXSTEP = int(round(0.005 * SR))


def per_strike(E, P, S, path, deriv=True):
    """{li: E_i [ns, ncell]}, {li: D_i [ns, ncell]} (D per sample; None without deriv) on the cells (cell_meta order; no
    smear, every filter)."""
    ns = len(S)
    E.ps = {"E": {}, "D": {} if deriv else None}
    for li, l in enumerate(E.looks):
        assert all(g["hop"] == g["hop_nat"] and g["smooth"] == 0 for g in l.groups)
        E.ps["E"][li] = [torch.zeros(len(g["ix"]), ns, E.n // g["hop_nat"], device=E.dev) for g in l.groups]
        if deriv:
            E.ps["D"][li] = [torch.zeros(len(g["ix"]), ns, E.n // g["hop_nat"], device=E.dev) for g in l.groups]
    try:
        with torch.no_grad():
            sm.expected(E, P, S, None, path=path, full=True)
        out = []
        for key in (("E", "D") if deriv else ("E",)):
            d = {}
            for li in E.ps[key]:
                d[li] = torch.cat([b.permute(1, 0, 2).reshape(ns, -1) for b in E.ps[key][li]], 1)
                E.ps[key][li] = None
            out.append(d)
    finally:
        E.ps = None
    if not deriv:
        return out[0], None
    Ei, Di = out
    return Ei, {li: v / SR for li, v in Di.items()}


class Fit:
    """The offsets' fit for one clip: audio A (flat), the floor fl (flat), the kept cells keep (bool, flat)."""

    def __init__(self, E, sc, P, S0, A, fl, keep, path):
        self.E, self.sc, self.P, self.S0, self.A, self.fl, self.keep, self.path = E, sc, P, S0, A, fl, keep, path
        self.wk = {li: sc.w[li] * keep[li].float() for li in A}
        self.nevals = 0

    def at(self, delta):
        S = sm.Strikes(self.S0.key, self.S0.vel, self.S0.on + delta, self.S0.end, self.S0.soft)
        Ei, Di = per_strike(self.E, self.P, S, self.path)
        self.nevals += 1
        Et = {li: Ei[li].sum(0) + self.fl[li] for li in Ei}
        Es = {li: torch.where(self.keep[li], Et[li], torch.ones_like(Et[li])) for li in Et}       # cells left out (E may be 0 there)
        z0 = lambda x, li: torch.where(self.keep[li], x, torch.zeros_like(x))
        loss = sum(float(z0(self.wk[li] * sl.is_div(self.A[li], Es[li]), li).sum()) for li in Et) + float(np.sum(delta.astype(float) ** 2) / (2 * SIG ** 2))
        g = np.zeros(len(delta)); H = np.zeros(len(delta))
        for li in Et:
            Gc = z0(self.wk[li] * (1.0 / Es[li] - self.A[li] / Es[li] ** 2), li)
            g += (-(Di[li] @ Gc)).double().cpu().numpy()                 # d loss / d offset (samples): E_i(t - d) -> -D_i
            H += ((Di[li] / Es[li]) ** 2 @ z0(self.wk[li], li)).double().cpu().numpy()
        return loss, g + delta / SIG ** 2, H + 1.0 / SIG ** 2

    def run(self, delta0, iters=15, log=None):
        delta = delta0.astype(np.int64).copy()
        loss, g, H = self.at(delta)
        damp = 1.0
        hist = [loss]
        for it in range(iters):
            step = np.clip(-g / H * damp, -MAXSTEP, MAXSTEP)
            new = np.clip(np.round(delta + step), -CUT, CUT).astype(np.int64)
            if np.all(new == delta):
                break
            l2, g2, H2 = self.at(new)
            if l2 > loss:
                damp *= 0.5
                if damp < 1 / 64:
                    break
                continue
            delta, loss, g, H = new, l2, g2, H2
            hist.append(loss)
            if np.max(np.abs(step)) < 0.5:
                break
        return delta, loss, H, hist


def passage_setup(dev, fl_db):
    z = np.load("runs/spec_loss/f1_testset/set.npz")
    S0 = sm.Strikes(z["pass_key"], z["pass_vel"], z["pass_on"], z["pass_end"], z["pass_soft"])
    looks = [sl.Look(n) for n in F.LOOKS]
    E = sl.Engine(looks, F.T_PASS, dev)
    sc = C.Scorer(E)
    fl = sc.flat(E.floor(10 ** (fl_db / 10)))
    keep = {li: torch.as_tensor(sc.meta[li][3] & F.inner(E, li, F.T_PASS), device=dev) for li in range(len(looks))}
    P = sm.Params(sorted(set(S0.key.tolist())), dev)
    h = torch.as_tensor(F.path(), device=dev)
    return z, S0, looks, E, sc, fl, keep, P, h


def describe(S0, ix):
    on = np.sort(S0.on)
    out = []
    for i in ix:
        nb = np.sum(np.abs(S0.on - S0.on[i]) < 0.010 * SR) - 1
        nb50 = np.sum(np.abs(S0.on - S0.on[i]) < 0.050 * SR) - 1
        out.append(f"k{S0.key[i]} v{int(S0.vel[i])} at {S0.on[i] / SR:.2f} s ({nb} onsets within 10 ms, {nb50} within 50 ms)")
    return out


def neighbours(S0, w):
    return np.array([np.sum(np.abs(S0.on - S0.on[i]) < w * SR) - 1 for i in range(len(S0))])


def cmd_predict(a, log, dev):
    log(f"== step 2, the pinning prediction ({time.strftime('%Y-%m-%d %H:%M')}): at the true moves of each draw of the saved passage, through the "
        f"path, every other number at the truth: each strike's time sd = 1 / sqrt(Fisher + prior) from the loss itself (set B, the cells kept "
        f"by item 1's end rule), written before 2a ==")
    log("   note: set B's three looks read the same audio, so their Fisher information adds as if independent; the true spread may be up to "
        "about sqrt(3) wider than predicted")
    rows = []
    for fl_db in F.FLOORS:
        z, S0, looks, E, sc, fl, keep, P, h = passage_setup(dev, fl_db)
        fi = list(F.FLOORS).index(fl_db)
        for r in range(3):
            A = sc.flat(E.audio(z["pass_y"][r, fi].astype(np.float64)))
            ft = Fit(E, sc, P, S0, A, fl, keep, h)
            t_ = time.perf_counter()
            _, _, H = ft.at(z["pass_delta"][r].astype(np.int64))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t_
            sd = 1 / np.sqrt(H) / SR * 1e3
            sd0 = 1 / np.sqrt(np.maximum(H - 1 / SIG ** 2, 1e-30)) / SR * 1e3
            rows.append((fl_db, r, sd))
            log(f"   floor {fl_db:g}, draw {r} (one pass {dt:.1f} s): predicted sd (ms), with the prior: median {np.median(sd):.3f}, under 1 ms "
                f"{int(np.sum(sd < 1))} of {len(sd)}, 1-5 ms {int(np.sum((sd >= 1) & (sd <= 5)))}, over 5 ms {int(np.sum(sd > 5))}; without the "
                f"prior: median {np.median(sd0):.3f}, max {sd0.max():.2f}")
            if r == 0:
                worst = np.argsort(-sd)[:6]
                log("      the least pinned (draw 0): " + "; ".join(f"{s} sd {sd[i]:.2f} ms" for s, i in zip(describe(S0, worst), worst)))
    np.savez(os.path.join(OUT, f"predict.npz"), **{f"sd_{int(-f)}_{r}": sd for f, r, sd in rows})


def cmd_a(a, log, dev):
    fl_db = a.floor
    z, S0, looks, E, sc, fl, keep, P, h = passage_setup(dev, fl_db)
    fi = list(F.FLOORS).index(fl_db)
    pred = np.load(os.path.join(OUT, "predict.npz"))
    log(f"== step 2, test 2a, floor {fl_db:g} ({time.strftime('%Y-%m-%d %H:%M')}): the saved passage as drawn (through rung D's path), every "
        f"other number at the truth, all {len(S0)} offsets from 0, Fisher scoring (at most 15 steps); 3 draws ==")
    log("   expectation (written before the run): the recovered moves match the true ones with mean error within 3 se of 0; the strikes "
        "predicted within 1 ms have a median error near the prediction (under twice it); the poorly pinned are quiet strikes masked by louder "
        "ones nearby (chords, fast passages) and the soft low notes; a few strikes moved far (beyond about 10 ms) may stop in a wrong basin "
        "where only the finest filters see the onset")
    res = {}
    for r in range(3):
        A = sc.flat(E.audio(z["pass_y"][r, fi].astype(np.float64)))
        ft = Fit(E, sc, P, S0, A, fl, keep, h)
        torch.cuda.synchronize(); t_ = time.perf_counter()
        d, loss, H, hist = ft.run(np.zeros(len(S0), np.int64))
        torch.cuda.synchronize(); tt = time.perf_counter() - t_
        true = z["pass_delta"][r].astype(np.int64)
        lt, _, _ = ft.at(true)
        err = (d - true) / SR * 1e3
        res[r] = (d, err)
        log(f"   draw {r}: {ft.nevals - 1} evaluations, {tt:.0f} s ({tt / (ft.nevals - 1):.1f} s each); loss from {hist[0]:.1f} to {loss:.1f} "
            f"(at the true moves {lt:.1f}); error: mean {err.mean():+.3f} ms, median |err| {np.median(np.abs(err)):.3f} ms, within 1 ms "
            f"{int(np.sum(np.abs(err) <= 1))}, within 2 ms {int(np.sum(np.abs(err) <= 2))} of {len(err)}")
    err = np.concatenate([res[r][1] for r in range(3)])
    sd = np.concatenate([pred[f"sd_{int(-fl_db)}_{r}"] for r in range(3)])
    n = len(err)
    se = err.std(ddof=1) / math.sqrt(n)
    log(f"   all 3 draws ({n} strike times): mean error {err.mean():+.3f} ms (se {se:.3f}, z {err.mean() / se:+.1f}); median |err| "
        f"{np.median(np.abs(err)):.3f} ms; within 1 ms {100 * np.mean(np.abs(err) <= 1):.0f} %, within 2 ms {100 * np.mean(np.abs(err) <= 2):.0f} %; "
        f"error / predicted sd: rms {np.sqrt(np.mean((err / sd) ** 2)):.2f}")
    S3 = lambda x: np.concatenate([x] * 3)
    vel, key = S3(S0.vel), S3(S0.key)
    nb10, nb50 = S3(neighbours(S0, 0.010)), S3(neighbours(S0, 0.050))
    groups = [("velocity < 50", vel < 50), ("velocity 50-79", (vel >= 50) & (vel < 80)), ("velocity >= 80", vel >= 80),
              ("another onset within 10 ms", nb10 > 0), ("none within 10 ms, one within 50 ms", (nb10 == 0) & (nb50 > 0)),
              ("none within 50 ms", nb50 == 0), ("keys < 48", key < 48), ("keys 48-71", (key >= 48) & (key < 72)), ("keys >= 72", key >= 72)]
    for nm, m in groups:
        if m.sum() > 1:
            e = err[m]
            log(f"      {nm:38s} n {int(m.sum()):3d}: mean {e.mean():+.3f} (se {e.std(ddof=1) / math.sqrt(len(e)):.3f}), median |err| "
                f"{np.median(np.abs(e)):.3f}, within 1 ms {100 * np.mean(np.abs(e) <= 1):.0f} %, within 2 ms {100 * np.mean(np.abs(e) <= 2):.0f} %, "
                f"predicted sd median {np.median(sd[m]):.3f}")
    m1 = sd < 1
    log(f"   mark 1: mean error within 3 se of 0: {'yes' if abs(err.mean()) <= 3 * se else 'NO'}; mark 2: predicted under 1 ms ({int(m1.sum())} "
        f"strike times): median |err| {np.median(np.abs(err[m1])):.3f} ms against twice the median prediction {2 * np.median(sd[m1]):.3f} ms: "
        f"{'yes' if np.median(np.abs(err[m1])) <= 2 * np.median(sd[m1]) else 'NO'}; predicted over 5 ms: {int(np.sum(sd > 5))} strike times "
        f"(their median |err| {np.median(np.abs(err[sd > 5])) if np.any(sd > 5) else float('nan'):.2f} ms)")
    big = np.argsort(-np.abs(err))[:6]
    log("   the largest errors: " + "; ".join(f"draw {i // len(S0)} {describe(S0, [i % len(S0)])[0]}: err {err[i]:+.2f} ms, true move "
                                              f"{z['pass_delta'][i // len(S0)][i % len(S0)] / SR * 1e3:+.1f} ms, predicted sd {sd[i]:.2f}" for i in big))
    np.savez(os.path.join(OUT, f"fit_{int(-fl_db)}.npz"), **{f"delta_{r}": res[r][0] for r in range(3)})


def cmd_b(a, log, dev):
    looks_note = "every valid cell kept by item 1's end rule"
    log(f"== step 2, test 2b ({time.strftime('%Y-%m-%d %H:%M')}): item 1's ratio check on the passage with the fitted offsets, no smear "
        f"(through the path; {looks_note}); per region and octave the mean of recording / expected level, se from 3 draws x 10 blocks of 2 s ==")
    log("   expectation (written before the run): every judged bin within 3 se of 1 at both floors (the model at the truth, the strikes at their "
        "fitted times, so close to the true ones that the ratio cannot tell); 'before the first strike' reported, not judged; later than 600 ms "
        "(under 10 units) not testable")
    for fl_db in F.FLOORS:
        z, S0, looks, E, sc, fl, keep, P, h = passage_setup(dev, fl_db)
        fi = list(F.FLOORS).index(fl_db)
        fit = np.load(os.path.join(OUT, f"fit_{int(-fl_db)}.npz"))
        acc = {}
        flv = {li: v.cpu().numpy() for li, v in fl.items()}
        neg = 0
        for r in range(3):
            S = sm.Strikes(S0.key, S0.vel, S0.on + fit[f"delta_{r}"], S0.end, S0.soft)
            with torch.no_grad():
                Enf = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S, None, path=h, full=True)).items()}
            neg += sum(int((v < 0).sum()) for v in Enf.values())
            A = {li: x.cpu().numpy() for li, x in sc.flat(E.audio(z["pass_y"][r, fi].astype(np.float64))).items()}
            for li in A:
                vld = keep[li].cpu().numpy()
                rg = F.regions(sc, li, S.on / SR, Enf[li], flv[li])
                blk = np.clip((sc.meta[li][1] // 2.0).astype(int), 0, 9)
                ratio = A[li] / (Enf[li] + flv[li])
                for g in range(len(F.REGIONS)):
                    for o in range(8):
                        for b in range(10):
                            m = vld & (rg == g) & (sc.oct[li] == o) & (blk == b)
                            if m.sum():
                                acc.setdefault((li, g, o), []).append((ratio[m].sum(), m.sum()))
        rows = []
        for (li, g, o), u in acc.items():
            if len(u) < 3:
                continue
            s_, n_ = np.array(u, float).T
            mean = s_.sum() / n_.sum()
            per = s_ / n_
            w = n_ / n_.sum()
            se = math.sqrt(np.sum(w ** 2 * (per - mean) ** 2) * len(u) / max(len(u) - 1, 1))
            rows.append((abs((mean - 1) / se) if se > 0 else 0.0, looks[li].name, F.REGIONS[g], sl.OCT_NAMES[o], mean, se, len(u), int(n_.sum())))
        rows.sort(key=lambda x: -x[0])
        fmt = lambda w: f"{w[1]} {w[2]} {w[3]} ratio {w[4]:.3f} se {w[5]:.3f} z {w[0]:.1f} ({w[6]} units, {w[7]} cells)"
        unj = [w for w in rows if w[2] == "before the first strike"]
        unt = [w for w in rows if w[2] == ">600 ms" and w[6] < 10]
        jud = [w for w in rows if w not in unj and w not in unt]
        log(f"   floor {fl_db:g}: negative cells {neg}; {len(jud)} judged bins, |z| over 3 in {sum(w[0] > 3 for w in jud)}; the largest: "
            + "; ".join(fmt(w) for w in jud[:6]))
        log(f"   floor {fl_db:g}, not judged ('before the first strike', {len(unj)} bins), the largest: " + "; ".join(fmt(w) for w in unj[:3])
            + f"; not testable (>600 ms, under 10 units): {len(unt)} bins")


def cmd_c(a, log, dev):
    looks = [sl.Look(n) for n in F.LOOKS]
    notes = [(k, v) for k, v in F.NOTES if k <= 48]
    E = sl.Engine(looks, F2.T_LONG, dev)
    sc = C.Scorer(E)
    fl = sc.flat(E.floor(10 ** (F2.FLOOR / 10)))
    keep = {li: torch.as_tensor(sc.meta[li][3] & F.inner(E, li, F2.T_LONG), device=dev) for li in range(len(looks))}
    log(f"== step 2, test 2c ({time.strftime('%Y-%m-%d %H:%M')}): check c's scattered bass draws (keys 21-48 x v30/70/112 x 3, the same seeds, "
        f"8 s, {F2.FLOOR:g} dBFS, no path), no smear; each clip's offset fitted with the start at its true place, then with the start 10 ms late "
        f"and refitted; paired: the fitted loss (IS + prior) late minus true, per draw ==")
    log("   expectation (written before the run): the late start seen, t within each velocity at least 3 and at least 70 % of draws worse; the "
        "offset moves later by a few ms with the late start (the modes' onset holds it), not by the full 10 ms")
    D, sh, mv, fit0 = np.zeros((len(notes), 3)), np.zeros((len(notes), 3)), np.zeros((len(notes), 3)), np.zeros((len(notes), 3))
    t_ = time.perf_counter()
    nev = 0
    for ni, (k, v) in enumerate(notes):
        P = sm.Params([k], dev)
        S0 = sm.Strikes([k], [v], [F.PRE])
        Q = P.copy(); Q.start_delay = {k: int(0.010 * SR)}
        for r in range(3):
            rng = np.random.default_rng([k, v, r, 2029])
            S, d = F.moved(S0, rng)
            y = C.add_floor(sm.render_gpu(P, S, F2.T_LONG, rng, 0.0, dev), F2.FLOOR, [k, v, r, 54, 2029])
            A = sc.flat(E.audio(y))
            f0 = Fit(E, sc, P, S0, A, fl, keep, None)
            d0, l0, _, _ = f0.run(np.zeros(1, np.int64))
            f1 = Fit(E, sc, Q, S0, A, fl, keep, None)
            d1, l1, _, _ = f1.run(d0)
            nev += f0.nevals + f1.nevals
            D[ni, r] = l1 - l0
            sh[ni, r] = (d1[0] - d0[0]) / SR * 1e3
            mv[ni, r] = d[0] / SR * 1e3
            fit0[ni, r] = (d0[0] - d[0]) / SR * 1e3
    log(f"   ({time.perf_counter() - t_:.0f} s, {nev} evaluations) the offset with the true start against the true move: mean error "
        f"{fit0.mean():+.3f} ms, median |err| {np.median(np.abs(fit0)):.3f} ms, max |err| {np.abs(fit0).max():.2f} ms")
    for vv in (30, 70, 112):
        ix = [i for i, (_, x) in enumerate(notes) if x == vv]
        m_, se, tt, w = F2.paired(D[ix])
        log(f"   v{vv}: the late start: mean change {m_:+.2f} (se {se:.2f}), t {tt:+.1f}, {100 * w:.0f} % of draws worse -> "
            f"{'seen' if tt >= 3 and w >= 0.7 else 'NOT seen'}; the refitted offset moved {sh[ix].mean():+.2f} ms (range {sh[ix].min():+.2f}..{sh[ix].max():+.2f})")
    m_, se, tt, w = F2.paired(D)
    log(f"   all 12 notes: t {tt:+.1f}, {100 * w:.0f} % worse; the refitted offset moved {sh.mean():+.2f} ms on average")
    np.savez(os.path.join(OUT, "c.npz"), D=D, shift=sh, move=mv, fit0=fit0)



def cmd_ad(a, log, dev):
    """The one attempt at the cause of 2a's failure (draw 0, -54): at the fitted offsets, the step the fit would take next for each
    strike, and for the six largest errors the loss change from moving that strike alone to its true move (others held)."""
    fl_db = -54.0
    z, S0, looks, E, sc, fl, keep, P, h = passage_setup(dev, fl_db)
    fit = np.load(os.path.join(OUT, "fit_54.npz"))["delta_0"].astype(np.int64)
    true = z["pass_delta"][0].astype(np.int64)
    log("   2a cause, expectation (written before the run): at the fitted offsets the steps are tiny (well under 1 ms) for the strikes far from "
        "their true move, while moving one of them alone to its true move lowers the loss a lot: the Fisher step's curvature comes from the "
        "sharpest filters and holds only within a fraction of a ms of the onset, so from 10 ms away the search crawls; the global halving of "
        "the step after a rise slows it further")
    A = sc.flat(E.audio(z["pass_y"][0, 0].astype(np.float64)))
    ft = Fit(E, sc, P, S0, A, fl, keep, h)
    S = sm.Strikes(S0.key, S0.vel, S0.on + fit, S0.end, S0.soft)
    Ei, Di = per_strike(E, P, S, h)
    loss, g, H = ft.at(fit)
    step = -g / H / SR * 1e3
    err = (fit - true) / SR * 1e3
    far = np.abs(err) > 2
    log(f"   at the fit (loss {loss:.1f}): the next step |-g/H| (ms): median {np.median(np.abs(step)):.4f}; for the {int(far.sum())} strikes more than "
        f"2 ms from their true move: median {np.median(np.abs(step[far])):.4f}, max {np.abs(step[far]).max():.3f}; share of those whose step "
        f"points towards the true move {100 * np.mean(np.sign(step[far]) == -np.sign(err[far])):.0f} %")
    worst = np.argsort(-np.abs(err))[:6]
    d2 = fit.copy(); d2[worst] = true[worst]
    S2 = sm.Strikes(S0.key, S0.vel, S0.on + d2, S0.end, S0.soft)
    Ej, _ = per_strike(E, P, S2, h)
    Etot = {li: Ei[li].sum(0) + fl[li] for li in Ei}
    rows = []
    for i in worst:
        dl = 0.0
        for li in Etot:
            Enew = Etot[li] - Ei[li][i] + Ej[li][i]
            a_ = torch.where(keep[li], sc.w[li] * sl.is_div(A[li], torch.where(keep[li], Enew, torch.ones_like(Enew))), torch.zeros_like(Enew))
            b_ = torch.where(keep[li], sc.w[li] * sl.is_div(A[li], torch.where(keep[li], Etot[li], torch.ones_like(Enew))), torch.zeros_like(Enew))
            dl += float((a_ - b_).sum())
        dl += (true[i] ** 2 - fit[i] ** 2) / (2 * SIG ** 2)
        rows.append(f"{describe(S0, [i])[0]}: fitted {fit[i] / SR * 1e3:+.2f} ms, true {true[i] / SR * 1e3:+.2f} ms, next step {step[i]:+.4f} ms, "
                    f"loss change if moved alone to the truth {dl:+.1f}")
    log("   the six largest errors: " + "; ".join(rows))



GRID1 = np.arange(-20.0, 20.001, 2.5)            # ms, absolute (the prior's range)
GRID2 = np.arange(-7.5, 7.501, 2.5)              # ms, around sweep 1's choice (the second sweep; a decision: chords' partners now placed)
GRID3 = np.arange(-2.5, 2.501, 0.5)              # ms, around the coarse choice (the fine grid)


def grid_stage(ft, delta, cands, log=None, label=""):
    """Per strike with the others held: for each candidate set (cands: list of int arrays [ns], one offset per strike), the
    whole set moved there in one evaluation (each strike's own level is kept apart), then each strike's loss with only its
    own level swapped in; every strike takes its best (Jacobi). Returns the new offsets."""
    E, P, S0 = ft.E, ft.P, ft.S0
    Ecur, _ = per_strike(E, P, sm.Strikes(S0.key, S0.vel, S0.on + delta, S0.end, S0.soft), ft.path, deriv=False)
    ft.nevals += 1
    Etot = {li: Ecur[li].sum(0) + ft.fl[li] for li in Ecur}
    ns = len(delta)

    def strike_loss(Ec, d):
        out = torch.zeros(ns, device=E.dev, dtype=torch.float64)
        for li in Etot:
            for c0 in range(0, ns, 16):
                Enew = Etot[li][None] - Ecur[li][c0:c0 + 16] + Ec[li][c0:c0 + 16]
                Enew = torch.where(ft.keep[li][None], Enew, torch.ones_like(Enew))
                v = torch.where(ft.keep[li][None], ft.wk[li][None] * sl.is_div(ft.A[li][None], Enew), torch.zeros_like(Enew))
                out[c0:c0 + 16] += v.sum(1).double()
        return out.cpu().numpy() + d.astype(float) ** 2 / (2 * SIG ** 2)

    best = strike_loss(Ecur, delta)
    bestd = delta.copy()
    for c in cands:
        c = np.clip(c, -CUT, CUT).astype(np.int64)
        Ec, _ = per_strike(E, P, sm.Strikes(S0.key, S0.vel, S0.on + c, S0.end, S0.soft), ft.path, deriv=False)
        ft.nevals += 1
        lc = strike_loss(Ec, c)
        better = lc < best
        best = np.where(better, lc, best)
        bestd = np.where(better, c, bestd)
        del Ec
    return bestd


def cmd_a2(a, log, dev):
    fl_db = a.floor
    r = a.draw
    z, S0, looks, E, sc, fl, keep, P, h = passage_setup(dev, fl_db)
    fi = list(F.FLOORS).index(fl_db)
    pred = np.load(os.path.join(OUT, "predict.npz"))[f"sd_{int(-fl_db)}_{r}"]
    true = z["pass_delta"][r].astype(np.int64)
    log(f"== step 2, test 2a with the grid search, floor {fl_db:g}, draw {r} ({time.strftime('%Y-%m-%d %H:%M')}): the saved passage through the "
        f"path, every other number at the truth, offsets from 0; per strike with the others held: sweep 1 on {GRID1[0]:+.0f}..{GRID1[-1]:+.0f} ms by "
        f"2.5 ms, sweep 2 on +-7.5 ms by 2.5 ms around sweep 1's choice, the fine grid +-2.5 ms by 0.5 ms, then at most 3 Fisher steps; set B in every "
        f"stage (the reviewer's point 3 not taken: the full set keeps the grid's choice the one the final loss makes) ==")
    log("   expectation (written before the run): after the grid stages about 90 % of strikes within 1 ms of the truth (the fine grid's 0.5 ms "
        "steps), the others quiet strikes beside louder ones (keys 61-62 at velocities near 30, the least pinned in the prediction); after the "
        "Fisher steps the mean error within 3 se of 0 and the strikes predicted within 1 ms with a median error under twice the prediction "
        "(0.11 ms); the loss at or below its value at the true moves; about 36 evaluations, 9-10 min")
    A = sc.flat(E.audio(z["pass_y"][r, fi].astype(np.float64)))
    ft = Fit(E, sc, P, S0, A, fl, keep, h)
    lt, _, _ = ft.at(true)
    ft.nevals = 0
    torch.cuda.synchronize(); t0 = time.perf_counter()
    within = lambda d: f"{100 * np.mean(np.abs(d - true) <= 0.001 * SR):.0f} % within 1 ms, {100 * np.mean(np.abs(d - true) <= 0.002 * SR):.0f} % within 2 ms, median |err| {np.median(np.abs(d - true)) / SR * 1e3:.3f} ms"
    d = np.zeros(len(S0), np.int64)
    d = grid_stage(ft, d, [np.full(len(S0), int(round(g * 1e-3 * SR))) for g in GRID1])
    log(f"   after sweep 1 ({ft.nevals} evaluations, {time.perf_counter() - t0:.0f} s): {within(d)}")
    d = grid_stage(ft, d, [d + int(round(g * 1e-3 * SR)) for g in GRID2 if g != 0])
    log(f"   after sweep 2 ({ft.nevals} evaluations, {time.perf_counter() - t0:.0f} s): {within(d)}")
    d = grid_stage(ft, d, [d + int(round(g * 1e-3 * SR)) for g in GRID3 if g != 0])
    err = (d - true) / SR * 1e3
    off = np.abs(err) > 1
    log(f"   after the fine grid ({ft.nevals} evaluations, {time.perf_counter() - t0:.0f} s): {within(d)}; the {int(off.sum())} more than 1 ms off: "
        f"velocity < 50 {int(np.sum(off & (S0.vel < 50)))}, another onset within 10 ms {int(np.sum(off & (neighbours(S0, 0.010) > 0)))}, keys < 48 "
        f"{int(np.sum(off & (S0.key < 48)))}, predicted sd over 1 ms {int(np.sum(off & (pred > 1)))}; e.g. " + "; ".join(
            f"{s_} err {err[i]:+.2f} ms (pred {pred[i]:.2f})" for s_, i in zip(describe(S0, np.nonzero(off)[0][:5]), np.nonzero(off)[0][:5])))
    n0 = ft.nevals
    d, loss, H, hist = ft.run(d, iters=3)
    torch.cuda.synchronize(); tt = time.perf_counter() - t0
    err = (d - true) / SR * 1e3
    se = err.std(ddof=1) / math.sqrt(len(err))
    m1 = pred < 1
    log(f"   after the Fisher steps ({ft.nevals - n0} evaluations with the derivative): {within(d)}; loss {loss:.1f} (at the true moves {lt:.1f}); "
        f"the whole search {ft.nevals} evaluations, {tt:.0f} s")
    log(f"   marks: mean error {err.mean():+.3f} ms (se {se:.3f}, z {err.mean() / se:+.1f}) -> {'met' if abs(err.mean()) <= 3 * se else 'NOT met'}; predicted "
        f"under 1 ms ({int(m1.sum())}): median |err| {np.median(np.abs(err[m1])):.3f} ms against twice the median prediction {2 * np.median(pred[m1]):.3f} ms "
        f"-> {'met' if np.median(np.abs(err[m1])) <= 2 * np.median(pred[m1]) else 'NOT met'}; predicted over 5 ms: {int(np.sum(pred > 5))}; "
        f"error / predicted sd rms {np.sqrt(np.mean((err / pred) ** 2)):.2f}")
    vel, key = S0.vel, S0.key
    nb10, nb50 = neighbours(S0, 0.010), neighbours(S0, 0.050)
    for nm, m in [("velocity < 50", vel < 50), ("velocity >= 50", vel >= 50), ("another onset within 10 ms", nb10 > 0),
                  ("none within 10 ms, one within 50 ms", (nb10 == 0) & (nb50 > 0)), ("none within 50 ms", nb50 == 0),
                  ("keys < 60", key < 60), ("keys 60-71", (key >= 60) & (key < 72)), ("keys >= 72", key >= 72)]:
        if m.sum() > 1:
            e = err[m]
            log(f"      {nm:38s} n {int(m.sum()):3d}: mean {e.mean():+.3f} (se {e.std(ddof=1) / math.sqrt(len(e)):.3f}), median |err| {np.median(np.abs(e)):.3f}, "
                f"within 1 ms {100 * np.mean(np.abs(e) <= 1):.0f} %, within 2 ms {100 * np.mean(np.abs(e) <= 2):.0f} %, predicted sd median {np.median(pred[m]):.3f}")
    big = np.argsort(-np.abs(err))[:5]
    log("   the largest errors: " + "; ".join(f"{s_}: err {err[i]:+.2f} ms, true {true[i] / SR * 1e3:+.1f} ms, pred {pred[i]:.2f}" for s_, i in zip(describe(S0, big), big)))
    np.save(os.path.join(OUT, f"fit2_{int(-fl_db)}_{r}.npy"), d)



def cmd_a2d(a, log, dev):
    """The one attempt at the cause of draw 0's miss of mark 2: for every strike more than 1 ms off after the grid search, its own loss
    at the fitted time against at its true time, the others held at the fit."""
    fl_db = -54.0
    z, S0, looks, E, sc, fl, keep, P, h = passage_setup(dev, fl_db)
    d = np.load(os.path.join(OUT, "fit2_54_0.npy")).astype(np.int64)
    true = z["pass_delta"][0].astype(np.int64)
    pred = np.load(os.path.join(OUT, "predict.npz"))["sd_54_0"]
    log("   2a grid, cause of the miss, expectation (written before the run): for most strikes more than 1 ms off, the loss at the fitted time is "
        "at or below the loss at the true time (the loss itself prefers them there: soft strikes under louder ones have more than one minimum, "
        "and the local Fisher prediction does not see the other minima); if the true time is lower for most, the search missed")
    A = sc.flat(E.audio(z["pass_y"][0, 0].astype(np.float64)))
    ft = Fit(E, sc, P, S0, A, fl, keep, h)
    off = np.nonzero(np.abs(d - true) > 0.001 * SR)[0]
    Ecur, _ = per_strike(E, P, sm.Strikes(S0.key, S0.vel, S0.on + d, S0.end, S0.soft), h, deriv=False)
    d2 = d.copy(); d2[off] = true[off]
    Etr, _ = per_strike(E, P, sm.Strikes(S0.key, S0.vel, S0.on + d2, S0.end, S0.soft), h, deriv=False)
    Etot = {li: Ecur[li].sum(0) + fl[li] for li in Ecur}
    dl = []
    for i in off:
        x = 0.0
        for li in Etot:
            En = Etot[li] - Ecur[li][i] + Etr[li][i]
            f_ = lambda Q: torch.where(keep[li], sc.w[li] * sl.is_div(A[li], torch.where(keep[li], Q, torch.ones_like(Q))), torch.zeros_like(Q)).sum()
            x += float(f_(En) - f_(Etot[li]))
        x += (true[i] ** 2 - d[i] ** 2) / (2 * SIG ** 2)
        dl.append(x)
    dl = np.array(dl)
    log(f"   the {len(off)} strikes more than 1 ms off: the loss at the true time minus at the fitted time (others held): {int(np.sum(dl >= 0))} at or "
        f"above (the loss prefers the fitted time), {int(np.sum(dl < 0))} below (the search missed); median {np.median(dl):+.2f}, range "
        f"{dl.min():+.2f}..{dl.max():+.2f}; of these, velocity < 50: {int(np.sum(S0.vel[off] < 50))}, another onset within 10 ms: "
        f"{int(np.sum(neighbours(S0, 0.010)[off] > 0))}")
    log("      each (strike, error ms, predicted sd ms, loss change): " + "; ".join(
        f"k{S0.key[i]} v{int(S0.vel[i])} {(d[i] - true[i]) / SR * 1e3:+.2f} {pred[i]:.2f} {x:+.2f}" for i, x in zip(off, dl)))



def cmd_b2(a, log, dev):
    fl_db, r = -54.0, 0
    z, S0, looks, E, sc, fl, keep, P, h = passage_setup(dev, fl_db)
    fi = list(F.FLOORS).index(fl_db)
    flv = {li: v.cpu().numpy() for li, v in fl.items()}
    fit = np.load(os.path.join(OUT, "fit2_54_0.npy")).astype(np.int64)
    true = z["pass_delta"][r].astype(np.int64)
    soft_masked = (S0.vel < 50) & (neighbours(S0, 0.010) > 0)
    log(f"== step 2, test 2b ({time.strftime('%Y-%m-%d %H:%M')}): item 1's ratio check on draw 0 of the passage at {fl_db:g} dBFS, no smear, through "
        f"the path, with the fitted offsets (the grid search) and with the true moves; units: 10 blocks of 2 s; the cells kept by item 1's end "
        f"rule; 0-40 ms also for the cells whose latest strike is soft (velocity < 50) with another onset within 10 ms ({int(soft_masked.sum())} strikes) ==")
    log("   expectation (written before the run): with the true moves every judged bin within 3 se of 1; with the fitted offsets the same, apart "
        "from 0-40 ms where the soft masked strikes sit, which reads a few % off in their octaves (250 Hz-2 kHz) and within the se elsewhere; "
        "'before the first strike' reported, not judged; later than 600 ms under 10 units not testable")
    A = {li: x.cpu().numpy() for li, x in sc.flat(E.audio(z["pass_y"][r, fi].astype(np.float64))).items()}
    for lab, d in (("the true moves", true), ("the fitted offsets", fit)):
        S = sm.Strikes(S0.key, S0.vel, S0.on + d, S0.end, S0.soft)
        with torch.no_grad():
            Enf = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S, None, path=h, full=True)).items()}
        neg = sum(int((v < 0).sum()) for v in Enf.values())
        acc, sub = {}, {}
        order = np.argsort(S.on)
        for li in A:
            vld = keep[li].cpu().numpy()
            rg = F.regions(sc, li, S.on / SR, Enf[li], flv[li])
            t = sc.meta[li][1]
            j = np.searchsorted(S.on[order] / SR, t, side="right") - 1
            latest_soft = np.where(j >= 0, soft_masked[order][np.clip(j, 0, None)], False)
            blk = np.clip((t // 2.0).astype(int), 0, 9)
            ratio = A[li] / (Enf[li] + flv[li])
            for g in range(len(F.REGIONS)):
                for o in range(8):
                    for b in range(10):
                        m = vld & (rg == g) & (sc.oct[li] == o) & (blk == b)
                        if m.sum():
                            acc.setdefault((li, g, o), []).append((ratio[m].sum(), m.sum()))
                        if g == 0:
                            m2 = m & latest_soft
                            if m2.sum():
                                sub.setdefault((li, o), []).append((ratio[m2].sum(), m2.sum()))

        def stat(u):
            s_, n_ = np.array(u, float).T
            mean = s_.sum() / n_.sum()
            per = s_ / n_
            w = n_ / n_.sum()
            se = math.sqrt(np.sum(w ** 2 * (per - mean) ** 2) * len(u) / max(len(u) - 1, 1))
            return mean, se, len(u), int(n_.sum())
        rows = []
        for (li, g, o), u in acc.items():
            if len(u) < 3:
                continue
            mean, se, nu, nc = stat(u)
            rows.append((abs((mean - 1) / se) if se > 0 else 0.0, looks[li].name, F.REGIONS[g], sl.OCT_NAMES[o], mean, se, nu, nc))
        rows.sort(key=lambda x: -x[0])
        fmt = lambda w: f"{w[1]} {w[2]} {w[3]} ratio {w[4]:.3f} se {w[5]:.3f} z {w[0]:.1f} ({w[6]} units, {w[7]} cells)"
        unj = [w for w in rows if w[2] == "before the first strike"]
        unt = [w for w in rows if w[2] == ">600 ms" and w[6] < 10]
        jud = [w for w in rows if w not in unj and w not in unt]
        log(f"   {lab}: negative cells {neg}; {len(jud)} judged bins, |z| over 3 in {sum(w[0] > 3 for w in jud)}; the largest: " + "; ".join(fmt(w) for w in jud[:5]))
        log(f"      not judged ('before the first strike') {len(unj)} bins, not testable {len(unt)} bins; 0-40 ms after a soft masked strike, by look and "
            f"octave (ratio, se, units): " + "; ".join(
                f"{looks[li].name} {sl.OCT_NAMES[o]} {stat(u)[0]:.3f} ({stat(u)[1]:.3f}, {len(u)})" for (li, o), u in sorted(sub.items()) if len(u) >= 3))



def search(ft, d0):
    """The grid search of 2a for any number of strikes: sweep 1 over the prior's range, the fine grid, 3 Fisher steps."""
    n = len(d0)
    d = grid_stage(ft, d0, [np.full(n, int(round(g * 1e-3 * SR))) for g in GRID1])
    d = grid_stage(ft, d, [d + int(round(g * 1e-3 * SR)) for g in GRID3 if g != 0])
    d, loss, H, _ = ft.run(d, iters=3)
    return d, loss


def cmd_cg(a, log, dev):
    looks = [sl.Look(n) for n in F.LOOKS]
    notes = [(k, v) for k, v in F.NOTES if k <= 48]
    E = sl.Engine(looks, F2.T_LONG, dev)
    sc = C.Scorer(E)
    fl = sc.flat(E.floor(10 ** (F2.FLOOR / 10)))
    keep = {li: torch.as_tensor(sc.meta[li][3] & F.inner(E, li, F2.T_LONG), device=dev) for li in range(len(looks))}
    log(f"== step 2, test 2c ({time.strftime('%Y-%m-%d %H:%M')}): check c's scattered bass draws (keys 21-48 x v30/70/112 x 3, the same seeds, "
        f"8 s, {F2.FLOOR:g} dBFS, no path), no smear; each clip's offset found by the grid search (-20..+20 ms by 2.5, +-2.5 by 0.5, 3 Fisher steps) "
        f"with the start at its true place, then with the start 10 ms late (searched afresh); paired: the fitted loss (IS + prior), late minus true ==")
    log("   expectation (written before the run): the late start seen, t within each velocity at least 3 and at least 70 % of draws worse; the "
        "offset found with the true start within about 0.1 ms of the true move; with the late start it moves later by a few ms (the start pulls "
        "it, the modes' onset holds it), not by the full 10 ms")
    D, d0s, d1s, mv = (np.zeros((len(notes), 3)) for _ in range(4))
    t_ = time.perf_counter()
    nev = 0
    for ni, (k, v) in enumerate(notes):
        P = sm.Params([k], dev)
        S0 = sm.Strikes([k], [v], [F.PRE])
        Q = P.copy(); Q.start_delay = {k: int(0.010 * SR)}
        for r in range(3):
            rng = np.random.default_rng([k, v, r, 2029])
            S, d = F.moved(S0, rng)
            A = sc.flat(E.audio(C.add_floor(sm.render_gpu(P, S, F2.T_LONG, rng, 0.0, dev), F2.FLOOR, [k, v, r, 54, 2029])))
            f0 = Fit(E, sc, P, S0, A, fl, keep, None)
            d0, l0 = search(f0, np.zeros(1, np.int64))
            f1 = Fit(E, sc, Q, S0, A, fl, keep, None)
            d1, l1 = search(f1, np.zeros(1, np.int64))
            nev += f0.nevals + f1.nevals
            D[ni, r], mv[ni, r] = l1 - l0, d[0] / SR * 1e3
            d0s[ni, r], d1s[ni, r] = d0[0] / SR * 1e3, d1[0] / SR * 1e3
    e0 = d0s - mv
    log(f"   ({time.perf_counter() - t_:.0f} s, {nev} evaluations) with the true start: offset - true move: mean {e0.mean():+.3f} ms, median |err| "
        f"{np.median(np.abs(e0)):.3f} ms, max |err| {np.abs(e0).max():.2f} ms")
    for vv in (30, 70, 112):
        ix = [i for i, (_, x) in enumerate(notes) if x == vv]
        m_, se, tt, w = F2.paired(D[ix])
        sh = d1s[ix] - d0s[ix]
        log(f"   v{vv}: the late start: mean change {m_:+.2f} (se {se:.2f}), t {tt:+.1f}, {100 * w:.0f} % of draws worse -> "
            f"{'seen' if tt >= 3 and w >= 0.7 else 'NOT seen'}; the offset, late minus true start: mean {sh.mean():+.2f} ms (range {sh.min():+.2f}..{sh.max():+.2f})")
    m_, se, tt, w = F2.paired(D)
    log(f"   all 12 notes: t {tt:+.1f}, {100 * w:.0f} % worse; the offset moved {np.mean(d1s - d0s):+.2f} ms on average; per clip (true move, offset with "
        f"the true start, with the late start, ms): " + "; ".join(f"k{k}v{v}: " + ", ".join(f"{mv[i, r]:+.1f}/{d0s[i, r]:+.1f}/{d1s[i, r]:+.1f}" for r in range(3))
                                                         for i, (k, v) in enumerate(notes)))
    np.savez(os.path.join(OUT, "cg.npz"), D=D, d0=d0s, d1=d1s, move=mv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--floor", type=float, default=-54.0)
    ap.add_argument("--draw", type=int, default=0)
    a = ap.parse_args()
    dev = F.dev_()
    os.makedirs(OUT, exist_ok=True)
    log = C.logger(os.path.join(OUT, "log.txt"))
    {"predict": cmd_predict, "a": cmd_a, "a2": cmd_a2, "a2d": cmd_a2d, "ad": cmd_ad, "b": cmd_b, "b2": cmd_b2, "c": cmd_c, "cg": cmd_cg}[a.cmd](a, log, dev)


if __name__ == "__main__":
    main()

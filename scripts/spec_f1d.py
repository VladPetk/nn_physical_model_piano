"""Item 1, the passage's excess bisected (the reviewer's step of 2026-12-09).

Check A (no audio): the expected level without smear, every strike moved by N(0, 5 ms), averaged over many sets of
moves, against the smeared expected level, cell by cell: the passage (no path, only the filters near each partial on both
sides, 50 sets of moves) and one bass note (key 30 v70, every filter, 200 sets).
Check B (the draws' moved strike): the passage rendered with every strike moved by +5 ms, and with +5 / -5 ms on
alternate strikes (3 draws each, -90 dBFS, rung D's response), against the model without smear moved the same way.

    python scripts/spec_f1d.py A
    python scripts/spec_f1d.py B
"""
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.signal import oaconvolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_f1 as F  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402

OUT = "runs/spec_loss/f1d_bisect"
BINS = [("quarter", 0, 3), ("erb", 1, 0), ("coarse", 2, 0)]
TCOURSE = np.array([-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.3, 0.6])


def nearest(t, on):
    """Signed time from each cell to its nearest strike (negative: before it)."""
    j = np.clip(np.searchsorted(on, t), 1, len(on) - 1)
    a, b = t - on[j - 1], t - on[j]
    return np.where(np.abs(a) < np.abs(b), a, b)


def cmd_A(log, dev):
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    log("   check A expectation (written before the run): the average over moves agrees with the smeared level to within the averaging "
        "error everywhere (ratios 1.00 within about 1 %), unless the smear is skipped where it should not be: then the average is "
        "wider than the unsmeared level near strikes, and the ratio departs from 1 within about a window of each strike")
    for label, S0, T, N, full in (("the passage", F.passage_strikes(), F.T_PASS, int(os.environ.get("F1D_N", 50)), os.environ.get("F1D_FULL") == "1"),
                                  ("key 30 v70", sm.Strikes([30], [70], [F.PRE]), F.T_NOTE, 200, True))[:int(os.environ.get("F1D_ONLY", 2))]:
        E = sl.Engine(looks, T, dev)
        sc = C.Scorer(E)
        P = sm.Params(sorted(set(S0.key.tolist())), dev)
        t_ = time.perf_counter()
        with torch.no_grad():
            Es = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S0, None, smear=F.SD, full=full)).items()}
            avg = None
            rng = np.random.default_rng(4040)
            for i in range(N):
                S, _ = F.moved(S0, rng)
                x = sc.flat(sm.expected(E, P, S, None, smear=0.0, full=full))
                avg = {li: v.clone() for li, v in x.items()} if avg is None else {li: avg[li] + x[li] for li in x}
            avg = {li: (v / N).cpu().numpy() for li, v in avg.items()}
        fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(1e-9)).items()}
        on = np.sort(S0.on / SR)
        log(f"   A, {label} ({N} sets of moves, {'every filter' if full else 'near filters only'}, {time.perf_counter() - t_:.0f} s): "
            f"the mean over moves / the smeared level (floor -90 added to both), per failing bin, by time to the nearest strike (s):")
        for name, li, o in BINS:
            v = sc.meta[li][3] & F.inner(E, li, T) & (sc.oct[li] == o)
            r = (avg[li] + fl[li]) / (Es[li] + fl[li])
            dt = nearest(sc.meta[li][1], on) if len(on) > 1 else sc.meta[li][1] - on[0]
            row = []
            for a_, b_ in zip(TCOURSE[:-1], TCOURSE[1:]):
                m = v & (dt >= a_) & (dt < b_)
                if m.sum():
                    row.append(f"[{a_:+.2f},{b_:+.2f}) {r[m].mean():.3f} (n {int(m.sum())})")
            m = v & (dt >= 0.04) & (dt < 0.6)
            log(f"      {name:7s} {sl.OCT_NAMES[o]:7s} 40-600 ms after the nearest strike: {r[m].mean():.4f}; " + "; ".join(row))


def cmd_B(log, dev):
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    E = sl.Engine(looks, F.T_PASS, dev)
    sc = C.Scorer(E)
    S0 = F.passage_strikes()
    P = sm.Params(sorted(set(S0.key.tolist())), dev)
    h = F.path()
    fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(1e-9)).items()}
    log("   check B expectation (written before the run): both read 1 within the draws' noise (about 1.00 +- 0.05), as variant (d) did: a "
        "strike moved by a known amount is the same strike in the draw and in the model")
    d5 = int(round(0.005 * SR))
    for label, d in (("all +5 ms", np.full(len(S0), d5)), ("alternate +5 / -5 ms", np.where(np.arange(len(S0)) % 2 == 0, d5, -d5))):
        S = sm.Strikes(S0.key, S0.vel, S0.on + d, S0.end - d, S0.soft)
        with torch.no_grad():
            Em = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S, None, smear=0.0, path=torch.as_tensor(h, device=dev))).items()}
        per = {b: [] for b in BINS}
        for r in range(3):
            rng = np.random.default_rng([r, 5050])
            y = C.add_floor(oaconvolve(sm.render_gpu(P, S, F.T_PASS, rng, 0.0, dev), h)[:F.T_PASS], -90.0, [r, 5051])
            A = {li: x.cpu().numpy() for li, x in sc.flat(E.audio(y)).items()}
            for b in BINS:
                _, li, o = b
                rg = F.regions(sc, li, S.on / SR, Em[li], fl[li])
                m = sc.meta[li][3] & F.inner(E, li, F.T_PASS) & (rg == 1) & (sc.oct[li] == o)
                per[b].append(float((A[li][m] / (Em[li][m] + fl[li][m])).mean()))
        log(f"   B, {label}: 40-600 ms, per draw: " + "; ".join(f"{b[0]} {sl.OCT_NAMES[b[2]]} " + "/".join(f"{x:.3f}" for x in per[b]) for b in BINS))


def cmd_A2(log, dev):
    """Check A after the fix (the fine smear): every region x octave of the three looks, the averaging error from the sets of
    moves (the per-set mean of the bin's ratio; se over sets), pass: |mean - 1| <= 3 se in every bin."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    log("   check A after the fix, expectation (written before the run): with the smear worked out per strike on a grid finer than "
        "z's own (exact Gaussian in time, never skipped), the mean over moves agrees with the smeared level in every bin to within 3 "
        "averaging errors, the cells before strikes included; the one known departure is after key-ups: the draws keep the key-up "
        "fixed while the smear moves the whole strike, which raises the smeared level there by at most exp(2 sd^2 ((r + damp)^2 - r^2)) "
        "<= 1.016 (damp <= 18.4 /s in the bank), so the passage's model may read up to 1.6 % over the mean in cells dominated by damped notes")
    for label, S0, T, N in (("key 30 v70", sm.Strikes([30], [70], [F.PRE]), F.T_NOTE, 200),
                            ("the passage", F.passage_strikes(), F.T_PASS, 20)):
        E = sl.Engine(looks, T, dev)
        sc = C.Scorer(E)
        P = sm.Params(sorted(set(S0.key.tolist())), dev)
        fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(1e-9)).items()}
        t_ = time.perf_counter()
        with torch.no_grad():
            Es = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S0, None, smear=F.SD, full=True)).items()}
            on = np.sort(S0.on / SR)
            bid, nb = {}, len(F.REGIONS) * 8
            for li in range(len(looks)):
                v = sc.meta[li][3] & F.inner(E, li, T)
                rg = F.regions(sc, li, on, Es[li], fl[li])
                bid[li] = np.where(v, rg * 8 + sc.oct[li], -1)
            per = {li: np.zeros((N, nb)) for li in range(len(looks))}
            cnt = {li: np.bincount(bid[li][bid[li] >= 0], minlength=nb) for li in range(len(looks))}
            avg = None
            rng = np.random.default_rng(4040)
            for i in range(N):
                S, _ = F.moved(S0, rng)
                x = {li: y.cpu().numpy() for li, y in sc.flat(sm.expected(E, P, S, None, smear=0.0, full=True)).items()}
                avg = {li: x[li].copy() for li in x} if avg is None else {li: avg[li] + x[li] for li in x}
                for li in x:
                    r = (x[li] + fl[li]) / (Es[li] + fl[li])
                    m = bid[li] >= 0
                    per[li][i] = np.bincount(bid[li][m], weights=r[m], minlength=nb) / np.maximum(cnt[li], 1)
            avg = {li: v / N for li, v in avg.items()}
        log(f"   A after the fix, {label} ({N} sets of moves, every filter, {time.perf_counter() - t_:.0f} s): per bin the mean over sets of "
            f"the bin's mean ratio (moved, unsmeared + floor -90) / (smeared + floor -90), se over sets, z = (mean - 1) / se")
        rows = []
        for li in range(len(looks)):
            mu, se = per[li].mean(0), per[li].std(0, ddof=1) / math.sqrt(N)
            for b in np.nonzero(cnt[li])[0]:
                z = (mu[b] - 1) / se[b] if se[b] > 0 else (0.0 if mu[b] == 1 else np.inf)
                rows.append((abs(z), F.LOOKS[li], F.REGIONS[b // 8], sl.OCT_NAMES[b % 8], mu[b], se[b], z, int(cnt[li][b])))
        rows.sort(key=lambda r: -r[0])
        nfail = sum(r[0] > 3 for r in rows)
        log(f"      {len(rows)} bins, {nfail} with |z| > 3; the worst five: " + "; ".join(
            f"{r[1]} {r[2]} {r[3]}: {r[4]:.4f} se {r[5]:.4f} z {r[6]:+.1f} (cells {r[7]})" for r in rows[:5]))
        if nfail > 5:
            log("      every bin with |z| > 3: " + "; ".join(f"{r[1]} {r[2]} {r[3]}: {r[4]:.4f} z {r[6]:+.1f}" for r in rows if r[0] > 3))
        log("      the largest departures in ratio: " + "; ".join(
            f"{r[1]} {r[2]} {r[3]}: {r[4]:.4f} (z {r[6]:+.1f})" for r in sorted(rows, key=lambda r: -abs(r[4] - 1))[:5]))
        for name, li, o in BINS:
            v = sc.meta[li][3] & F.inner(E, li, T) & (sc.oct[li] == o)
            r = (avg[li] + fl[li]) / (Es[li] + fl[li])
            dt = nearest(sc.meta[li][1], on) if len(on) > 1 else sc.meta[li][1] - on[0]
            row = []
            for a_, b_ in zip(TCOURSE[:-1], TCOURSE[1:]):
                m = v & (dt >= a_) & (dt < b_)
                if m.sum():
                    row.append(f"[{a_:+.2f},{b_:+.2f}) {r[m].mean():.3f} (n {int(m.sum())})")
            m = v & (dt >= 0.04) & (dt < 0.6)
            log(f"      time course, {name:7s} {sl.OCT_NAMES[o]:7s} (40-600 ms after the nearest strike {r[m].mean():.4f}): " + "; ".join(row))


def cmd_A3(log, dev):
    """Check A after the second fix (the smear as a sum in time with a non-negative kernel; one definition of a moved strike:
    the whole strike as one piece): every region x octave of the three looks; a bin passes if its ratio is within 1 % of 1
    or within 3 averaging errors (the reviewer's mark of 2026-12-09); negative cells counted."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    log("   check A after the second fix, expectation (written before the run): with the strike moved as one piece in both the "
        "model's moves and its smear, and the smear a non-negative sum in time, every bin of both cases is within 1 % of 1 or 3 "
        "averaging errors, the floor-only and before-the-first-strike bins included, and no cell is negative; the one doubt left is "
        "the clip's ends, which stay fixed in the moves while the smear moves the gate with the strike: cells near them are left out, "
        "but the narrowest filters' reach (up to about 0.5 s under 125 Hz) is longer than what is left out, so the >600 ms bins under "
        "125 Hz on key 30 may still read under 1")
    for label, S0, T, N in (("key 30 v70", sm.Strikes([30], [70], [F.PRE]), F.T_NOTE, 200),
                            ("the passage", F.passage_strikes(), F.T_PASS, 20)):
        E = sl.Engine(looks, T, dev)
        sc = C.Scorer(E)
        P = sm.Params(sorted(set(S0.key.tolist())), dev)
        fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(1e-9)).items()}
        t_ = time.perf_counter()
        neg_mov = 0
        with torch.no_grad():
            Es = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S0, None, smear=F.SD, full=True)).items()}
            neg_s = sum(int((v < 0).sum()) for v in Es.values())
            on = np.sort(S0.on / SR)
            bid, nb = {}, len(F.REGIONS) * 8
            for li in range(len(looks)):
                v = sc.meta[li][3] & F.inner(E, li, T)
                rg = F.regions(sc, li, on, Es[li], fl[li])
                bid[li] = np.where(v, rg * 8 + sc.oct[li], -1)
            per = {li: np.zeros((N, nb)) for li in range(len(looks))}
            cnt = {li: np.bincount(bid[li][bid[li] >= 0], minlength=nb) for li in range(len(looks))}
            avg = None
            rng = np.random.default_rng(4040)
            for i in range(N):
                S, _ = F.moved(S0, rng)
                x = {li: y.cpu().numpy() for li, y in sc.flat(sm.expected(E, P, S, None, smear=0.0, full=True)).items()}
                neg_mov += sum(int((v < 0).sum()) for v in x.values())
                avg = {li: x[li].copy() for li in x} if avg is None else {li: avg[li] + x[li] for li in x}
                for li in x:
                    r = (x[li] + fl[li]) / (Es[li] + fl[li])
                    m = bid[li] >= 0
                    per[li][i] = np.bincount(bid[li][m], weights=r[m], minlength=nb) / np.maximum(cnt[li], 1)
            avg = {li: v / N for li, v in avg.items()}
        log(f"   A after the fix, {label} ({N} sets of moves, every filter, {time.perf_counter() - t_:.0f} s): per bin the mean over sets of "
            f"the bin's mean ratio (moved, unsmeared + floor -90) / (smeared + floor -90), se over sets, z = (mean - 1) / se; negative cells: "
            f"smeared {neg_s}, moved {neg_mov} (over {N} sets)")
        rows = []
        for li in range(len(looks)):
            mu, se = per[li].mean(0), per[li].std(0, ddof=1) / math.sqrt(N)
            for b in np.nonzero(cnt[li])[0]:
                z = (mu[b] - 1) / se[b] if se[b] > 0 else (0.0 if mu[b] == 1 else np.inf)
                rows.append((abs(z), F.LOOKS[li], F.REGIONS[b // 8], sl.OCT_NAMES[b % 8], mu[b], se[b], z, int(cnt[li][b])))
        fail = [r for r in rows if r[0] > 3 and abs(r[4] - 1) > 0.01]
        fail.sort(key=lambda r: -abs(r[4] - 1))
        log(f"      {len(rows)} bins; {sum(r[0] > 3 for r in rows)} with |z| > 3, {len(fail)} of them also more than 1 % from 1 (fail)")
        if fail:
            log("      every failing bin (ratio, se, z, cells): " + "; ".join(
                f"{r[1]} {r[2]} {r[3]}: {r[4]:.4f} se {r[5]:.4f} z {r[6]:+.1f} ({r[7]})" for r in fail))
        log("      the largest departures in ratio: " + "; ".join(
            f"{r[1]} {r[2]} {r[3]}: {r[4]:.4f} (z {r[6]:+.1f})" for r in sorted(rows, key=lambda r: -abs(r[4] - 1))[:5]))
        for name, li, o in BINS:
            v = sc.meta[li][3] & F.inner(E, li, T) & (sc.oct[li] == o)
            r = (avg[li] + fl[li]) / (Es[li] + fl[li])
            dt = nearest(sc.meta[li][1], on) if len(on) > 1 else sc.meta[li][1] - on[0]
            row = []
            for a_, b_ in zip(TCOURSE[:-1], TCOURSE[1:]):
                m = v & (dt >= a_) & (dt < b_)
                if m.sum():
                    row.append(f"[{a_:+.2f},{b_:+.2f}) {r[m].mean():.3f} (n {int(m.sum())})")
            m = v & (dt >= 0.04) & (dt < 0.6)
            log(f"      time course, {name:7s} {sl.OCT_NAMES[o]:7s} (40-600 ms after the nearest strike {r[m].mean():.4f}): " + "; ".join(row))


def cmd_T(log, dev):
    """The time of one expected-level evaluation of the passage (every filter, rung D's path, smear 5 ms), the smear on the
    cells' grid (before the fix) and per strike on the fine grid (after), forward only and forward + backward on lvl/dec."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    E = sl.Engine(looks, F.T_PASS, dev)
    S0 = F.passage_strikes()
    h = torch.as_tensor(F.path(), device=dev)
    for mode in ("grid", "fine"):
        for grad in (False, True):
            P = sm.Params(sorted(set(S0.key.tolist())), dev)
            ts = []
            for rep in range(3):
                if grad:
                    for k in P.lvl:
                        P.lvl[k].requires_grad_(True); P.dec[k].requires_grad_(True)
                torch.cuda.synchronize(); t_ = time.perf_counter()
                with torch.set_grad_enabled(grad):
                    out = sm.expected(E, P, S0, 1e-9, smear=F.SD, path=h, full=True, smear_mode=mode)
                    if grad:
                        tot = sum(torch.log(v).sum() for vv in out.values() for v in vv)
                        tot.backward()
                torch.cuda.synchronize(); ts.append(time.perf_counter() - t_)
                del out
            log(f"   one evaluation of the passage (20 s, {len(S0)} strikes, every filter, the path), smear {mode}, "
                f"{'forward + backward' if grad else 'forward'}: {min(ts[1:]):.2f} s (first call {ts[0]:.2f} s); peak memory "
                f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def cmd_A2d(log, dev):
    """The one attempt at the cause of check A's failures after the fix: the smeared level with the fine smear's FFT in
    float32 (as run) against float64, per bin of the failing kinds, with the count of negative smeared levels."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    log("   cause, expectation (written before the run): the failures sit where the smeared level is under about 1e-7 of its filter "
        "row's peak (float32 round-off of the FFT on |z|^2): there float32 and float64 differ by as much as the failure (and float32 "
        "goes negative); in the 0-40 and 40-600 ms bins they agree to under 0.1 %")
    for label, S0, T in (("key 30 v70", sm.Strikes([30], [70], [F.PRE]), F.T_NOTE), ("the passage", F.passage_strikes(), F.T_PASS)):
        E = sl.Engine(looks, T, dev)
        sc = C.Scorer(E)
        P = sm.Params(sorted(set(S0.key.tolist())), dev)
        fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(1e-9)).items()}
        Es = {}
        with torch.no_grad():
            for dt_ in (torch.float32, torch.float64):
                E.fine_dtype = dt_
                Es[dt_] = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S0, None, smear=F.SD, full=True)).items()}
        on = np.sort(S0.on / SR)
        log(f"   cause, {label}: per region (all octaves and looks pooled, inner cells) the mean of (smeared f32 + floor) / (smeared f64 + floor), "
            f"its largest departure per bin, and the cells with a negative smeared level (f32 / f64)")
        for ri, rn in enumerate(F.REGIONS):
            vals, worst, neg32, neg64, n_ = [], [], 0, 0, 0
            for li in range(len(looks)):
                v = sc.meta[li][3] & F.inner(E, li, T)
                rg = F.regions(sc, li, on, Es[torch.float64][li], fl[li])
                for o in range(8):
                    m = v & (rg == ri) & (sc.oct[li] == o)
                    if not m.any():
                        continue
                    r = (Es[torch.float32][li][m] + fl[li][m]) / (Es[torch.float64][li][m] + fl[li][m])
                    vals.append(r); worst.append((abs(r.mean() - 1), f"{F.LOOKS[li]} {sl.OCT_NAMES[o]} {r.mean():.4f}"))
                    neg32 += int((Es[torch.float32][li][m] < 0).sum()); neg64 += int((Es[torch.float64][li][m] < 0).sum()); n_ += int(m.sum())
            if vals:
                worst.sort(key=lambda x: -x[0])
                log(f"      {rn:24s} cells {n_:7d}: mean {np.concatenate(vals).mean():.5f}; worst bins {', '.join(w[1] for w in worst[:3])}; "
                    f"negative {neg32} / {neg64}")


def cmd_A3d(log, dev):
    """The one attempt at the cause after the second fix: the passage's first strike alone (nothing sounds before it), one
    ERB filter near 1.5 kHz: per cell around its onset the smeared level, the exact mean over moves (a sum over the move's
    distribution on a 6-sample grid of moves) and the spread of means of 20 random moves; and key 30's failing cells."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    log("   cause after the second fix, expectation (written before the run): for one strike alone, the exact mean over moves equals the "
        "smeared level within 1 % at every cell; the mean of 20 random moves falls below it before the onset (most sets of 20 miss "
        "the rare early moves that carry the mean there), which is what check A read; key 30's two cells: a fixed difference of the "
        "same size in every set (cause not guessed)")
    S0 = F.passage_strikes()
    i = int(np.argmin(S0.on))
    on2 = np.sort(S0.on)[1]
    S1 = sm.Strikes(S0.key[[i]], S0.vel[[i]], S0.on[[i]], S0.end[[i]], S0.soft[[i]])
    E = sl.Engine(looks, F.T_PASS, dev)
    sc = C.Scorer(E)
    P = sm.Params([int(S1.key[0])], dev)
    li = 1
    fl = sc.flat(E.floor(1e-9))[li].cpu().numpy()
    fc, t = sc.meta[li][0], sc.meta[li][1]
    f0 = fc[np.argmin(np.abs(fc - 1500.0))]
    tt = (t - S1.on[0] / SR)
    m = (fc == f0) & (tt > -0.08) & (tt < 0.04) & (t > 0.03)
    with torch.no_grad():
        Es = sc.flat(sm.expected(E, P, S1, None, smear=F.SD, full=True))[li].cpu().numpy()[m]
        ds = np.arange(-600, 601, 6)
        X = []
        for d in ds:
            S = sm.Strikes(S1.key, S1.vel, S1.on + d, S1.end, S1.soft)
            X.append(sc.flat(sm.expected(E, P, S, None, smear=0.0, full=True))[li].cpu().numpy()[m])
        X = np.array(X)
    w = np.exp(-0.5 * (ds / (F.SD * SR)) ** 2); w /= w.sum()
    ex = (w[:, None] * X).sum(0)
    rng = np.random.default_rng(77)
    means = np.array([X[np.clip(np.round((np.round(rng.standard_normal(20) * F.SD * SR)) / 6).astype(int) + 100, 0, len(ds) - 1)].mean(0)
                      for _ in range(400)])
    flm = fl[m]
    log(f"   cause: the passage's first strike alone (key {int(S1.key[0])} v{int(S1.vel[0])} at {S1.on[0] / SR:.3f} s; the next onset "
        f"{(on2 - S1.on[0]) / SR * 1e3:.0f} ms later), the ERB filter at {f0:.0f} Hz, per cell (time to the onset, ms): (level + floor) / floor "
        f"for the smeared level | the exact mean over moves | the mean of 20 random moves, median [10 %, 90 %] of 400 such means; "
        f"and exact / smeared")
    for j in range(m.sum()):
        q = np.percentile(means[:, j] + flm[j], [10, 50, 90]) / flm[j]
        log(f"      {tt[m][j] * 1e3:+6.1f}: {(Es[j] + flm[j]) / flm[j]:10.3g} | {(ex[j] + flm[j]) / flm[j]:10.3g} | {q[1]:10.3g} "
            f"[{q[0]:.3g}, {q[2]:.3g}]; exact / smeared {(ex[j] + flm[j]) / (Es[j] + flm[j]):.4f}")
    # key 30's two failing cells
    E = sl.Engine(looks, F.T_NOTE, dev)
    sc = C.Scorer(E)
    S1 = sm.Strikes([30], [70], [F.PRE])
    P = sm.Params([30], dev)
    with torch.no_grad():
        Es = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S1, None, smear=F.SD, full=True)).items()}
        X0 = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S1, None, smear=0.0, full=True)).items()}
    fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(1e-9)).items()}
    for li, nm in ((1, "erb"), (0, "quarter")):
        v = sc.meta[li][3] & F.inner(E, li, F.T_NOTE) & (sc.oct[li] == 7)
        rg = F.regions(sc, li, S1.on / SR, Es[li], fl[li])
        mm = v & (rg == 2)
        tq = sc.meta[li][1][mm]
        log(f"   cause, key 30 {nm} >8k >600 ms ({int(mm.sum())} cells, {tq.min():.2f}-{tq.max():.2f} s, filters {sc.meta[li][0][mm].min():.0f}-"
            f"{sc.meta[li][0][mm].max():.0f} Hz): unmoved / floor {np.mean(X0[li][mm] / fl[li][mm]):.4g}, smeared / floor "
            f"{np.mean(Es[li][mm] / fl[li][mm]):.4g}; per cell smeared / unmoved: median {np.median(Es[li][mm] / np.maximum(X0[li][mm], 1e-30)):.3g}, "
            f"max {np.max(Es[li][mm] / np.maximum(X0[li][mm], 1e-30)):.3g}; the latest cell is {(F.T_NOTE / SR - tq.max()) * 1e3:.0f} ms before the clip's end")


def cmd_A4(log, dev):
    """Check A judged by the exact mean over moves (the reviewer's step of 2026-12-09): since levels add over strikes and
    each strike moves on its own, the mean over independent moves is the weighted sum over ONE common move of the whole
    set moved by it; the moves on a 6-sample grid out to 4 sd, Gaussian weights cut there and rescaled. Key 30 v70 and
    the passage's first 8 s, no path, every filter. Pass: every bin within 1 % of 1, no negative cell."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    G = 6
    ds = np.arange(-int(round(4 * F.SD * SR)), int(round(4 * F.SD * SR)) + 1, G)
    w = np.exp(-0.5 * (ds / (F.SD * SR)) ** 2)
    w /= w.sum()
    log(f"   check A by the exact mean, expectation (written before the run): with the scatter cut at 4 sd in the kernel and in the "
        f"mean, and the clip's cut kept fixed, every bin of both cases is within 1 % of 1, the cells before the first strike "
        f"included, and no cell is negative; the one doubt is the cells within about 1 ms of 4 sd before an onset, where the "
        f"kernel's grid (up to 32 samples) and the mean's ({G} samples) weigh the cut-off edge differently")
    S0 = F.passage_strikes()
    k8 = S0.on < 8 * SR
    cases = (("key 30 v70", sm.Strikes([30], [70], [F.PRE]), F.T_NOTE),
             ("the passage's first 8 s", sm.Strikes(S0.key[k8], S0.vel[k8], S0.on[k8], S0.end[k8], S0.soft[k8]), 8 * SR))
    for label, S1, T in cases:
        E = sl.Engine(looks, T, dev)
        sc = C.Scorer(E)
        P = sm.Params(sorted(set(S1.key.tolist())), dev)
        fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(1e-9)).items()}
        t_ = time.perf_counter()
        nneg = 0
        with torch.no_grad():
            Es = {li: x.cpu().numpy().astype(np.float64) for li, x in sc.flat(sm.expected(E, P, S1, None, smear=F.SD, full=True)).items()}
            nneg_s = sum(int((v < 0).sum()) for v in Es.values())
            ex = {li: np.zeros_like(v) for li, v in Es.items()}
            for wi, d in zip(w, ds):
                S = sm.Strikes(S1.key, S1.vel, S1.on + d, S1.end, S1.soft)
                for li, x in sc.flat(sm.expected(E, P, S, None, smear=0.0, full=True)).items():
                    x = x.cpu().numpy()
                    nneg += int((x < 0).sum())
                    ex[li] += wi * x
        on = np.sort(S1.on / SR)
        log(f"   A exact, {label} ({len(S1)} strikes, {len(ds)} common moves, {time.perf_counter() - t_:.0f} s): (exact mean + floor -90) / "
            f"(smeared + floor -90); negative cells: smeared {nneg_s}, moved {nneg} (all {len(ds)} moves)")
        rows, cells = [], []
        for li in range(len(looks)):
            v = sc.meta[li][3] & F.inner(E, li, T)
            rg = F.regions(sc, li, on, Es[li], fl[li])
            r = (ex[li] + fl[li]) / (Es[li] + fl[li])
            for b in range(len(F.REGIONS) * 8):
                m = v & (rg == b // 8) & (sc.oct[li] == b % 8)
                if m.any():
                    rows.append((abs(r[m].mean() - 1), F.LOOKS[li], F.REGIONS[b // 8], sl.OCT_NAMES[b % 8], r[m].mean(), int(m.sum())))
            dt = nearest(sc.meta[li][1], on) if len(on) > 1 else sc.meta[li][1] - on[0]
            for j in np.nonzero(v)[0]:
                pass
            jj = np.nonzero(v)[0]
            top = jj[np.argsort(-np.abs(r[jj] - 1))[:5]]
            cells += [(abs(r[j] - 1), F.LOOKS[li], sc.meta[li][0][j], sc.meta[li][1][j], dt[j], r[j], Es[li][j] / fl[li][j], ex[li][j] / fl[li][j]) for j in top]
        rows.sort(key=lambda x: -x[0])
        cells.sort(key=lambda x: -x[0])
        nfail = sum(x[0] > 0.01 for x in rows)
        log(f"      {len(rows)} bins, {nfail} more than 1 % from 1; the worst five: " + "; ".join(f"{x[1]} {x[2]} {x[3]}: {x[4]:.4f} ({x[5]} cells)" for x in rows[:5]))
        log(f"      the worst single cells (look, filter Hz, time s, to the nearest strike ms, ratio, smeared / floor, exact / floor): " + "; ".join(
            f"{x[1]} {x[2]:.0f} Hz {x[3]:.3f} s {x[4] * 1e3:+.1f} ms: {x[5]:.4f} ({x[6]:.3g}, {x[7]:.3g})" for x in cells[:5]))


def cmd_A5(log, dev):
    """Check A judged by the exact mean over moves (the reviewer's step of 2026-12-09): since levels add over strikes and
    each strike moves on its own, the mean over independent moves is the weighted sum over ONE common move of the whole
    set moved by it; the moves on a 6-sample grid out to 4 sd, Gaussian weights cut there and rescaled. Key 30 v70 and
    the passage's first 8 s, no path, every filter. Pass: every bin within 1 % of 1, no negative cell."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    G = 6
    ds = np.arange(-int(round(4 * F.SD * SR)), int(round(4 * F.SD * SR)) + 1, G)
    w = np.exp(-0.5 * (ds / (F.SD * SR)) ** 2)
    w[0] *= 0.5; w[-1] *= 0.5                          # a move rounded to 4 sd is half a step wide (as in the draws)
    w /= w.sum()
    log("   check A by the exact mean after the three fixes (half weight on the kernel's ends and the mean's; cells within a window + "
        "4 sd of the clip's ends left out; every frame's margin the longest filter reach), expectation (written before the run): every bin "
        "of both cases within 1 % of 1, no negative cell; the worst cells within about 1 % as well, the kernel's grid (up to 32 samples) "
        "against the mean's (6) being the only difference left")
    for lab_, T_ in (("the 3.1 s notes", F.T_NOTE), ("the 20 s passage", F.T_PASS)):
        E_ = sl.Engine(looks, T_, dev)
        sc_ = C.Scorer(E_)
        parts = []
        for li, l in enumerate(looks):
            v = sc_.meta[li][3]
            new, old = F.inner(E_, li, T_), inner_old(E_, li, T_)
            low = v & (sc_.oct[li] == 0)
            parts.append(f"{l.name} {100 * (1 - (new & v).sum() / v.sum()):.1f} % (before {100 * (1 - (old & v).sum() / v.sum()):.1f} %), "
                         f"under 125 Hz {100 * (1 - (new & low).sum() / max(low.sum(), 1)):.1f} %")
        log(f"   cells left out near the clip's ends, {lab_}: " + "; ".join(parts))
    S0 = F.passage_strikes()
    k8 = S0.on < 8 * SR
    cases = (("key 30 v70", sm.Strikes([30], [70], [F.PRE]), F.T_NOTE),
             ("the passage's first 8 s", sm.Strikes(S0.key[k8], S0.vel[k8], S0.on[k8], S0.end[k8], S0.soft[k8]), 8 * SR))
    for label, S1, T in cases:
        E = sl.Engine(looks, T, dev)
        sc = C.Scorer(E)
        P = sm.Params(sorted(set(S1.key.tolist())), dev)
        fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(1e-9)).items()}
        t_ = time.perf_counter()
        nneg = 0
        with torch.no_grad():
            Es = {li: x.cpu().numpy().astype(np.float64) for li, x in sc.flat(sm.expected(E, P, S1, None, smear=F.SD, full=True)).items()}
            nneg_s = sum(int((v < 0).sum()) for v in Es.values())
            ex = {li: np.zeros_like(v) for li, v in Es.items()}
            for wi, d in zip(w, ds):
                S = sm.Strikes(S1.key, S1.vel, S1.on + d, S1.end, S1.soft)
                for li, x in sc.flat(sm.expected(E, P, S, None, smear=0.0, full=True)).items():
                    x = x.cpu().numpy()
                    nneg += int((x < 0).sum())
                    ex[li] += wi * x
        on = np.sort(S1.on / SR)
        log(f"   A exact, {label} ({len(S1)} strikes, {len(ds)} common moves, {time.perf_counter() - t_:.0f} s): (exact mean + floor -90) / "
            f"(smeared + floor -90); negative cells: smeared {nneg_s}, moved {nneg} (all {len(ds)} moves)")
        rows, cells = [], []
        for li in range(len(looks)):
            v = sc.meta[li][3] & F.inner(E, li, T)
            rg = F.regions(sc, li, on, Es[li], fl[li])
            r = (ex[li] + fl[li]) / (Es[li] + fl[li])
            for b in range(len(F.REGIONS) * 8):
                m = v & (rg == b // 8) & (sc.oct[li] == b % 8)
                if m.any():
                    rows.append((abs(r[m].mean() - 1), F.LOOKS[li], F.REGIONS[b // 8], sl.OCT_NAMES[b % 8], r[m].mean(), int(m.sum())))
            dt = nearest(sc.meta[li][1], on) if len(on) > 1 else sc.meta[li][1] - on[0]
            for j in np.nonzero(v)[0]:
                pass
            jj = np.nonzero(v)[0]
            top = jj[np.argsort(-np.abs(r[jj] - 1))[:5]]
            cells += [(abs(r[j] - 1), F.LOOKS[li], sc.meta[li][0][j], sc.meta[li][1][j], dt[j], r[j], Es[li][j] / fl[li][j], ex[li][j] / fl[li][j]) for j in top]
        rows.sort(key=lambda x: -x[0])
        cells.sort(key=lambda x: -x[0])
        nfail = sum(x[0] > 0.01 for x in rows)
        log(f"      {len(rows)} bins, {nfail} more than 1 % from 1; the worst five: " + "; ".join(f"{x[1]} {x[2]} {x[3]}: {x[4]:.4f} ({x[5]} cells)" for x in rows[:5]))
        log(f"      the worst single cells (look, filter Hz, time s, to the nearest strike ms, ratio, smeared / floor, exact / floor): " + "; ".join(
            f"{x[1]} {x[2]:.0f} Hz {x[3]:.3f} s {x[4] * 1e3:+.1f} ms: {x[5]:.4f} ({x[6]:.3g}, {x[7]:.3g})" for x in cells[:5]))


def cmd_A4d(log, dev):
    """The one attempt at the cause of A4's failures: (a) the passage's first strike alone, the cells before it: the exact mean
    over moves on a 6-sample grid and on the kernel's own 32-sample grid, against the smeared level; (b) key 30, the cells
    near the clip's end: the exact mean with the clip's cut fixed (as the world) and with the cut lifted from the moves too
    (gated 4 sd + 1 sample wider, then the window's share, as the smeared level)."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    log("   cause of A4, expectation (written before the run): (a) on the kernel's own grid the exact mean agrees with the smeared level "
        "before the onset (the failure is the grid's weight on the 4 sd edge: a 32-sample step gives the edge more weight than 6 samples); "
        "(b) with the cut lifted from the moves too, the exact mean agrees with the smeared level near the clip's end (the failure is "
        "the spread of a fixed cut of strong partials into narrow filters beside them, which the window's share does not hold)")

    def exact(E, sc, P, S1, G, lift=False):
        ds = np.arange(-480, 481, G)
        w = np.exp(-0.5 * (ds / (F.SD * SR)) ** 2); w /= w.sum()
        keep = sm._gate
        if lift:
            sm._gate = lambda e, smear: (-481, e.T + 481)
        try:
            ex = None
            for wi, d in zip(w, ds):
                S = sm.Strikes(S1.key, S1.vel, S1.on + d, S1.end, S1.soft)
                x = sm.expected(E, P, S, None, smear=0.0, full=True)
                if lift:
                    x = {li: [a * E.edge_share(li, gi) for gi, a in enumerate(v)] for li, v in x.items()}
                x = {li: v.cpu().numpy().astype(np.float64) for li, v in sc.flat(x).items()}
                ex = {li: wi * v for li, v in x.items()} if ex is None else {li: ex[li] + wi * x[li] for li in x}
        finally:
            sm._gate = keep
        return ex

    S0 = F.passage_strikes()
    i = int(np.argmin(S0.on))
    for label, S1, T, kind in (("the passage's first strike alone", sm.Strikes(S0.key[[i]], S0.vel[[i]], S0.on[[i]], S0.end[[i]], S0.soft[[i]]), 8 * SR, "a"),
                               ("key 30 v70", sm.Strikes([30], [70], [F.PRE]), F.T_NOTE, "b")):
        E = sl.Engine(looks, T, dev)
        sc = C.Scorer(E)
        P = sm.Params(sorted(set(S1.key.tolist())), dev)
        fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(1e-9)).items()}
        with torch.no_grad():
            Es = {li: x.cpu().numpy().astype(np.float64) for li, x in sc.flat(sm.expected(E, P, S1, None, smear=F.SD, full=True)).items()}
            alts = {"exact, 6-sample moves": exact(E, sc, P, S1, 6)}
            if kind == "a":
                alts["exact, 32-sample moves"] = exact(E, sc, P, S1, 32)
            else:
                alts["exact, 6-sample moves, cut lifted"] = exact(E, sc, P, S1, 6, lift=True)
        on = S1.on / SR
        bins = ([("erb", 1, 2), ("erb", 1, 3), ("erb", 1, 1)] if kind == "a" else [("quarter", 0, 0), ("quarter", 0, 1)])
        reg = 3 if kind == "a" else 2
        for name, li, o in bins:
            v = sc.meta[li][3] & F.inner(E, li, T) & (sc.oct[li] == o) & (F.regions(sc, li, on, Es[li], fl[li]) == reg)
            log(f"   cause, {label}, {name} {sl.OCT_NAMES[o]} {F.REGIONS[reg]} ({int(v.sum())} cells): (alt + floor) / (smeared + floor): " + "; ".join(
                f"{k} {np.mean((a[li][v] + fl[li][v]) / (Es[li][v] + fl[li][v])):.4f}" for k, a in alts.items()))


def cmd_A5d(log, dev):
    """The 41 Hz cell of A4 (quarter-tone, 5.461 s, 1.26): the strike that owns it, alone: the exact mean over moves against the
    smeared level at that cell with the frame's margin as built (the narrowest filter within 3 sf of the lowest partial's
    cluster mean) and with every frame's margin the reach of the look's lowest filter (the longest)."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    log("   41 Hz cell, expectation (written before the run): the strike that owns it reads about 1.26 alone with the margin as built and "
        "1.000 with the longest margin (a circular wrap in the frame: the 41 Hz filter's reach is longer than the margin its key gets)")
    S0 = F.passage_strikes()
    k8 = S0.on < 8 * SR
    S8 = sm.Strikes(S0.key[k8], S0.vel[k8], S0.on[k8], S0.end[k8], S0.soft[k8])
    T = 8 * SR
    E = sl.Engine(looks, T, dev)
    sc = C.Scorer(E)
    li = 0
    fc, t = sc.meta[li][0], sc.meta[li][1]
    j = int(np.argmin(np.abs(fc - 41.2) + 100 * np.abs(t - 5.461)))
    fl = sc.flat(E.floor(1e-9))[li].cpu().numpy()[j]
    with torch.no_grad():
        own = []
        for i in range(len(S8)):
            S1 = sm.Strikes(S8.key[[i]], S8.vel[[i]], S8.on[[i]], S8.end[[i]], S8.soft[[i]])
            P = sm.Params([int(S1.key[0])], dev)
            own.append(float(sc.flat(sm.expected(E, P, S1, None, smear=F.SD, full=True))[li][j]))
        own = np.array(own)
        i = int(np.argmax(own))
        S1 = sm.Strikes(S8.key[[i]], S8.vel[[i]], S8.on[[i]], S8.end[[i]], S8.soft[[i]])
        P = sm.Params([int(S1.key[0])], dev)
        kd = sm.key_data(int(S1.key[0]))
        ds = np.arange(-480, 481, 6)
        w = np.exp(-0.5 * (ds / (F.SD * SR)) ** 2); w /= w.sum()
        keep = sm.margin
        res = []
        for lab, mfun in (("as built", keep), ("longest", lambda e, f: int(max(l.reach for l in e.looks) * SR) + 64)):
            sm.margin = mfun
            try:
                es = float(sc.flat(sm.expected(E, P, S1, None, smear=F.SD, full=True))[li][j])
                ex = 0.0
                for wi, d in zip(w, ds):
                    S = sm.Strikes(S1.key, S1.vel, S1.on + d, S1.end, S1.soft)
                    ex += wi * float(sc.flat(sm.expected(E, P, S, None, smear=0.0, full=True))[li][j])
            finally:
                sm.margin = keep
            res.append((lab, es, ex))
    log(f"   41 Hz cell (quarter-tone {fc[j]:.1f} Hz, {t[j]:.3f} s): owned by strike {i} (key {int(S1.key[0])}, v{int(S1.vel[0])}, at "
        f"{S1.on[0] / SR:.3f} s, lowest partial {kd.f.min():.1f} Hz; {own[i] / own.sum() * 100:.0f} % of the cell's smeared level); margin as built "
        f"{keep(E, float(np.min([np.mean(kd.f[kd.mix[c][0]]) for c in kd.clusters if kd.mix[c][1].shape[1] > 0]))) / SR * 1e3:.0f} ms, longest "
        f"{(int(max(l.reach for l in E.looks) * SR) + 64) / SR * 1e3:.0f} ms; this strike alone: " + "; ".join(
            f"{lab}: smeared {es / fl:.4g}, exact {ex / fl:.4g} times the floor, (exact + floor) / (smeared + floor) {(ex + fl) / (es + fl):.4f}" for lab, es, ex in res))


def inner_old(E, li, T):
    """inner() before the reviewer's second decision: half a window plus 3 sd."""
    l = E.looks[li]
    out = []
    for g in l.groups:
        t = np.arange(E.n // g["hop"]) * g["hop"] / SR
        for w in l.win[g["ix"]]:
            out.append((t - w / 2 >= 3 * F.SD) & (t + w / 2 <= T / SR - 3 * F.SD))
    return np.concatenate(out)


def main():
    dev = F.dev_()
    os.makedirs(OUT, exist_ok=True)
    log = C.logger(os.path.join(OUT, "log.txt"))
    log(f"== item 1, bisection, check {sys.argv[1]} ({time.strftime('%Y-%m-%d %H:%M')}) ==")
    {"A": cmd_A, "B": cmd_B, "A2": cmd_A2, "T": cmd_T, "A2d": cmd_A2d, "A3": cmd_A3, "A3d": cmd_A3d, "A4": cmd_A4, "A4d": cmd_A4d, "A5d": cmd_A5d, "A5": cmd_A5}[sys.argv[1]](log, dev)


if __name__ == "__main__":
    main()

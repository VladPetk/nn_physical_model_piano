"""Item 2 of the fix-up (2026-12-09, the reviewer's task): the 1.5 ms lag.

Check a: single-note draws of the model itself, WITHOUT timing scatter and without smear (30 notes x 3 draws, keys
21-108 step 9 x velocities 30/70/112, floor -54 dBFS), the model's strike time stepped from -4 to +4 ms by 0.5 ms; the
IS loss over the cells kept by item 1's end rule (a window + 4 sd from either clip end). Clips: 3.1 s, the note-on at
0.1 s; for the keys whose lowest partial is under 125 Hz, long enough that under a third of every look's cells under
125 Hz are left out at the ends.

    python scripts/spec_f2.py a
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_f1 as F  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402

OUT_A = "runs/spec_loss/f2a_lag_draws"
FLOOR = -54.0
SHIFTS = np.arange(-4.0, 4.001, 0.5)
T_LONG = 8 * SR


def clip_len(k):
    return T_LONG if sm.key_data(k).f.min() < 125.0 else F.T_NOTE


def cmd_a(log, dev):
    looks = [sl.Look(n) for n in F.LOOKS]
    log(f"== item 2, check a ({time.strftime('%Y-%m-%d %H:%M')}): {len(F.NOTES)} notes x 3 fresh draws of the model, no scatter, no smear, "
        f"floor {FLOOR:g} dBFS; the model's strike time stepped {SHIFTS[0]:+.1f}..{SHIFTS[-1]:+.1f} ms by 0.5 ms; IS over the kept cells ==")
    log("   expectation (written before the run): the model is the draws' own, at their time, so the pooled best shift is 0 in every look "
        "and the per-note best shift has median 0 (most notes at 0, a few at +-0.5 ms from the draws' noise); the cost curve rises on both "
        "sides, steeper on the early side (a model strike before the draw's onset puts level where the draw has only the floor) than on the late side")
    for T in sorted(set(clip_len(k) for k, _ in F.NOTES)):
        E = sl.Engine(looks, T, dev)
        sc = C.Scorer(E)
        parts = []
        for li, l in enumerate(looks):
            low = sc.meta[li][3] & (sc.oct[li] == 0)
            parts.append(f"{l.name} {100 * (1 - (F.inner(E, li, T) & low).sum() / low.sum()):.1f} %")
        log(f"   clips of {T / SR:.1f} s (keys {[k for k, _ in F.NOTES if clip_len(k) == T][::3]}): cells under 125 Hz left out at the ends: " + ", ".join(parts))
    D = np.zeros((len(F.NOTES), len(SHIFTS), 3, len(looks)))
    ys = {}
    t_ = time.perf_counter()
    engines = {}
    for ni, (k, v) in enumerate(F.NOTES):
        T = clip_len(k)
        if T not in engines:
            E = sl.Engine(looks, T, dev)
            sc = C.Scorer(E)
            engines[T] = (E, sc, {li: torch.as_tensor(m, device=dev) for li, m in
                                  ((li, sc.meta[li][3] & F.inner(E, li, T)) for li in range(len(looks)))},
                          sc.flat(E.floor(10 ** (FLOOR / 10))))
        E, sc, keep, fl = engines[T]
        P = sm.Params([k], dev)
        S0 = sm.Strikes([k], [v], [F.PRE])
        As = []
        for r in range(3):
            rng = np.random.default_rng([k, v, r, 2028])
            y = C.add_floor(sm.render_gpu(P, S0, T, rng, 0.0, dev), FLOOR, [k, v, r, 54, 2028]).astype(np.float32)
            ys[f"k{k}v{v}r{r}"] = y
            As.append(sc.flat(E.audio(y.astype(np.float64))))
        for j, sh in enumerate(SHIFTS):
            with torch.no_grad():
                Em = sc.flat(sm.expected(E, P, sm.Strikes([k], [v], [F.PRE + int(round(sh * 1e-3 * SR))]), None, smear=0.0))
            Em = {li: Em[li] + fl[li] for li in fl}
            for r, A in enumerate(As):
                for li in range(len(looks)):
                    d = sl.is_div(A[li], Em[li], sc.w[li])
                    D[ni, j, r, li] = float(torch.where(keep[li], d, torch.zeros_like(d)).sum())
    np.save(os.path.join(OUT_A, "D.npy"), D)
    np.savez_compressed(os.path.join(OUT_A, "draws.npz"), **ys)
    log(f"   {time.perf_counter() - t_:.0f} s; the cost re the unshifted model, summed over the 90 draws (weighted IS), by shift (ms), and the best "
        f"shift per note (from the sum over its 3 draws):")
    j0 = int(np.argmin(np.abs(SHIFTS)))
    for li, l in enumerate(looks):
        d = D[..., li] - D[:, j0:j0 + 1, :, li]
        pooled = d.sum((0, 2))
        best = SHIFTS[np.argmin(d.sum(2), 1)]
        log(f"      {l.name:7s} pooled best {SHIFTS[np.argmin(pooled)]:+.1f} ms; per note median {np.median(best):+.1f} ms "
            f"(at 0: {int(np.sum(best == 0))} of {len(best)}; range {best.min():+.1f}..{best.max():+.1f}); cost: "
            + " ".join(f"{sh:+.1f}:{pooled[j]:+.1f}" for j, sh in enumerate(SHIFTS)))
    d = D.sum(-1) - D[:, j0:j0 + 1].sum(-1)
    best = SHIFTS[np.argmin(d.sum(2), 1)]
    log(f"      all three pooled best {SHIFTS[np.argmin(d.sum((0, 2)))]:+.1f} ms; per note median {np.median(best):+.1f} ms; per note: "
        + " ".join(f"k{k}v{v}:{b:+.1f}" for (k, v), b in zip(F.NOTES, best)))


OUT_B = "runs/spec_loss/f2b_lag_takes"
DELAYS = np.arange(-5.0, 5.001, 0.5)


def cmd_b(log, dev):
    import spec_s1 as S1
    looks = [sl.Look(n) for n in F.LOOKS]
    keys = [k for k in S1.KEYS_S1 if k <= S1.BASS_MAX]
    notes = [(k, v) for k in keys for v in S1.VELS_S1]
    T = S1.T1
    log(f"== item 2, check b ({time.strftime('%Y-%m-%d %H:%M')}): Pianoteq's takes, the bass keys of stage 1 ({keys}, velocities {S1.VELS_S1}, "
        f"3 takes each, left channel, {T / SR:.1f} s from 0.1 s before the note-on, as stage 1), floor {FLOOR:g} dBFS, no smear, every valid cell "
        f"(no end rule: without smear the model's cut at the clip's end is the take's); start_delay (the start alone moved; the modes stay) fitted "
        f"per key over its 18 takes on a grid {DELAYS[0]:+.0f}..{DELAYS[-1]:+.0f} ms by 0.5 ms, the IS of set B summed; then the start moved 10 ms "
        f"later on top of the fitted delay, read paired over notes ==")
    log("   expectation (written before the run): the fitted delays positive, about +1 to +2 ms on most bass keys (stage 1's whole-strike shift on "
        "the takes: median +1.5 ms), none at the grid's edge; the late start seen with the delays in place: t over notes at least 3 and at "
        "least 70 % of takes worse")
    E = sl.Engine(looks, T, dev)
    sc = C.Scorer(E)
    fl = sc.flat(E.floor(10 ** (FLOOR / 10)))
    t_ = time.perf_counter()
    D = np.zeros((len(notes), len(DELAYS) + 1, 3, len(looks)))       # the last column: fitted delay + 10 ms (filled after the fit)
    cache = {}
    for ni, (k, v) in enumerate(notes):
        P = sm.Params([k], dev)
        S = sm.Strikes([k], [v], [S1.PRE])
        As = [sc.flat(E.audio(C.add_floor(y, FLOOR, [k, v, i, 1]))) for i, y in enumerate(C.load_takes(k, v, T, S1.PRE))]
        with torch.no_grad():
            Em = sc.flat(sm.expected(E, P, S, None, parts=("modes",)))
            for j, dl in enumerate(DELAYS):
                Q = P.copy(); Q.start_delay = {k: int(round(dl * 1e-3 * SR))}
                St = sc.flat(sm.expected(E, Q, S, None, parts=("start",)))
                Et = {li: Em[li] + St[li] + fl[li] for li in fl}
                for i, A in enumerate(As):
                    D[ni, j, i] = [sc.score(A, Et)[li] for li in range(len(looks))]
        cache[(k, v)] = (P, S, As, Em)
    fit = {}
    for k in keys:
        ix = [i for i, (kk, _) in enumerate(notes) if kk == k]
        c = D[ix, :len(DELAYS)].sum((0, 2, 3))
        fit[k] = float(DELAYS[int(np.argmin(c))])
    log(f"   the fit ({time.perf_counter() - t_:.0f} s): start_delay per key (ms): " + ", ".join(f"key {k} {fit[k]:+.1f}" for k in keys)
        + "; the cost curve pooled over the bass keys re 0 ms: " + " ".join(
            f"{dl:+.1f}:{(D[:, j].sum((1, 2)) - D[:, int(np.argmin(np.abs(DELAYS)))].sum((1, 2))).sum():+.0f}" for j, dl in enumerate(DELAYS)))
    with torch.no_grad():
        for ni, (k, v) in enumerate(notes):
            P, S, As, Em = cache[(k, v)]
            Q = P.copy(); Q.start_delay = {k: int(round((fit[k] + 10.0) * 1e-3 * SR))}
            St = sc.flat(sm.expected(E, Q, S, None, parts=("start",)))
            Et = {li: Em[li] + St[li] + fl[li] for li in fl}
            for i, A in enumerate(As):
                D[ni, -1, i] = [sc.score(A, Et)[li] for li in range(len(looks))]
    np.save(os.path.join(OUT_B, "D.npy"), D)
    jf = np.array([int(np.argmin(np.abs(DELAYS - fit[k]))) for k, _ in notes])
    j0 = int(np.argmin(np.abs(DELAYS)))
    for lab, ref in (("with the fitted delays", jf), ("with no delay (as stage 1)", np.full(len(notes), j0))):
        for name, ix in [(l.name, [li]) for li, l in enumerate(looks)] + [("set B", list(range(len(looks))))]:
            if lab.startswith("with no"):
                # the change on top of 0 ms: the column at +10 ms is on the grid only up to +5; read it from a fresh evaluation
                continue
            base = D[np.arange(len(notes)), ref][..., ix].sum(-1)                     # [notes, takes]
            chg = D[:, -1][..., ix].sum(-1)
            d = chg - base
            per = d.mean(1)
            tt = per.mean() / (per.std(ddof=1) / np.sqrt(len(per)))
            log(f"   the start +10 ms {lab}, {name:7s}: per-note mean change {per.mean():+.2f} (se {per.std(ddof=1) / np.sqrt(len(per)):.2f}), "
                f"t {tt:+.1f}; takes worse {int((d > 0).sum())} of {d.size} ({100 * (d > 0).mean():.0f} %) -> {'seen' if tt >= 3 and (d > 0).mean() >= 0.7 else 'not seen'}")


OUT_C = "runs/spec_loss/f2c_late_start_draws"
OUT_D = "runs/spec_loss/f2d_strike_shift_takes"
OUT_E = "runs/spec_loss/f2e_start_gain_takes"


def paired(d):
    """d [notes, units]: per-note mean, t over notes, share of units worse."""
    per = d.mean(1)
    se = per.std(ddof=1) / np.sqrt(len(per))
    return per.mean(), se, per.mean() / se if se > 0 else 0.0, float((d > 0).mean())


def cmd_c(log, dev):
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    notes = [(k, v) for k, v in F.NOTES if k <= 48]
    log(f"== item 2, check c ({time.strftime('%Y-%m-%d %H:%M')}): the bass start 10 ms late (the start alone moved; the modes stay) on the "
        f"model's own draws, keys {sorted(set(k for k, _ in notes))} x velocities 30/70/112, 8 s clips, floor {FLOOR:g} dBFS: (1) check a's draws "
        f"(no scatter; the model without smear), (2) fresh draws with every strike moved by N(0, 5 ms) cut at 4 sd (the model smeared 5 ms); "
        f"3 draws per note; IS over the cells kept by item 1's end rule; paired over notes ==")
    log("   expectation (written before the run): seen in both, by every look (t over notes at least 3, at least 70 % of draws worse), at every "
        "velocity: on the model's own draws a start 10 ms late is a real change of the attack's level in 0-40 ms; the scatter set somewhat weaker "
        "(the smear spreads the start over 5 ms)")
    E = sl.Engine(looks, T_LONG, dev)
    sc = C.Scorer(E)
    keep = {li: torch.as_tensor(sc.meta[li][3] & F.inner(E, li, T_LONG), device=dev) for li in range(len(looks))}
    fl = sc.flat(E.floor(10 ** (FLOOR / 10)))
    flnp = {li: v.cpu().numpy() for li, v in fl.items()}
    za = np.load(os.path.join(OUT_A, "draws.npz"))
    for lab, smear in (("no scatter", 0.0), ("5 ms scatter", F.SD)):
        D = np.zeros((len(notes), 3, len(looks)))
        R = {}
        t_ = time.perf_counter()
        for ni, (k, v) in enumerate(notes):
            P = sm.Params([k], dev)
            S0 = sm.Strikes([k], [v], [F.PRE])
            Q = P.copy(); Q.start_delay = {k: int(0.010 * SR)}
            with torch.no_grad():
                E0 = sc.flat(sm.expected(E, P, S0, None, smear=smear))
                E1 = sc.flat(sm.expected(E, Q, S0, None, smear=smear))
            E0n = {li: E0[li].cpu().numpy() for li in E0}
            for r in range(3):
                if smear == 0:
                    y = za[f"k{k}v{v}r{r}"].astype(np.float64)
                else:
                    rng = np.random.default_rng([k, v, r, 2029])
                    S, _ = F.moved(S0, rng)
                    y = C.add_floor(sm.render_gpu(P, S, T_LONG, rng, 0.0, dev), FLOOR, [k, v, r, 54, 2029])
                A = sc.flat(E.audio(y))
                for li in range(len(looks)):
                    d0 = sl.is_div(A[li], E0[li] + fl[li], sc.w[li])
                    d1 = sl.is_div(A[li], E1[li] + fl[li], sc.w[li])
                    dd = torch.where(keep[li], d1 - d0, torch.zeros_like(d0)).cpu().numpy()
                    D[ni, r, li] = dd.sum()
                    rg = F.regions(sc, li, [F.PRE / SR], E0n[li], flnp[li])
                    for g in range(len(F.REGIONS)):
                        for o in range(8):
                            m = (rg == g) & (sc.oct[li] == o)
                            if m.any():
                                R[(li, g, o)] = R.get((li, g, o), 0.0) + float(dd[m].sum())
        log(f"   ({lab}, {time.perf_counter() - t_:.0f} s) the start 10 ms late, paired over {len(notes)} notes x 3 draws:")
        for name, ix in [(l.name, [li]) for li, l in enumerate(looks)] + [("set B", list(range(len(looks))))]:
            d = D[..., ix].sum(-1)
            m_, se, tt, w = paired(d)
            byv = "; ".join(f"v{vv}: t {paired(d[[i for i, (_, x) in enumerate(notes) if x == vv]])[2]:+.1f}, "
                            f"{100 * (d[[i for i, (_, x) in enumerate(notes) if x == vv]] > 0).mean():.0f} % worse" for vv in (30, 70, 112))
            log(f"      {name:7s} mean change {m_:+.2f} (se {se:.2f}), t {tt:+.1f}, {100 * w:.0f} % of draws worse -> "
                f"{'seen' if tt >= 3 and w >= 0.7 else 'NOT seen'}; by velocity: {byv}")
        for li, l in enumerate(looks):
            items = sorted(((v_, g, o) for (l_, g, o), v_ in R.items() if l_ == li), key=lambda x: -abs(x[0]))[:6]
            log(f"      where the change's cost sits, {l.name} (summed over the draws; region, octave): " + "; ".join(
                f"{F.REGIONS[g]} {sl.OCT_NAMES[o]} {v_:+.1f}" for v_, g, o in items))


def _bass_takes(dev, looks):
    import spec_s1 as S1
    keys = [k for k in S1.KEYS_S1 if k <= S1.BASS_MAX]
    notes = [(k, v) for k in keys for v in S1.VELS_S1]
    E = sl.Engine(looks, S1.T1, dev)
    sc = C.Scorer(E)
    fl = sc.flat(E.floor(10 ** (FLOOR / 10)))
    return S1, keys, notes, E, sc, fl


def cmd_d(log, dev):
    looks = [sl.Look(n) for n in F.LOOKS]
    S1, keys, notes, E, sc, fl = _bass_takes(dev, looks)
    sh = np.arange(-5.0, 5.001, 0.5)
    log(f"== item 2, check d ({time.strftime('%Y-%m-%d %H:%M')}): the whole strike (modes and start) moved {sh[0]:+.0f}..{sh[-1]:+.0f} ms by 0.5 ms "
        f"against Pianoteq's takes, the bass keys {keys} x velocities {S1.VELS_S1} x 3 takes, as check b (3.1 s, {FLOOR:g} dBFS, no smear, "
        f"every valid cell, set B); a measurement, no parameter added ==")
    log("   expectation (written before the run): the best shift is positive on most keys, about +1 to +2 ms (stage 1's per-note median +1.5 "
        "ms on keys 21-108 step 9), the same at every velocity")
    D = np.zeros((len(notes), len(sh), 3, len(looks)))
    t_ = time.perf_counter()
    for ni, (k, v) in enumerate(notes):
        P = sm.Params([k], dev)
        As = [sc.flat(E.audio(C.add_floor(y, FLOOR, [k, v, i, 1]))) for i, y in enumerate(C.load_takes(k, v, S1.T1, S1.PRE))]
        for j, s_ in enumerate(sh):
            with torch.no_grad():
                Em = sc.flat(sm.expected(E, P, sm.Strikes([k], [v], [S1.PRE + int(round(s_ * 1e-3 * SR))]), None))
            Em = {li: Em[li] + fl[li] for li in fl}
            for i, A in enumerate(As):
                D[ni, j, i] = [sc.score(A, Em)[li] for li in range(len(looks))]
    np.save(os.path.join(OUT_D, "D.npy"), D)
    j0 = int(np.argmin(np.abs(sh)))
    d = D.sum(-1) - D[:, j0:j0 + 1].sum(-1)                       # [notes, shifts, takes], set B
    log(f"   ({time.perf_counter() - t_:.0f} s) cost re 0 ms pooled over the {len(notes)} notes: " + " ".join(f"{x:+.1f}:{d[:, j].sum():+.0f}" for j, x in enumerate(sh)))
    log("   best shift per key (its 18 takes): " + ", ".join(
        f"key {k} {sh[int(np.argmin(d[[i for i, (kk, _) in enumerate(notes) if kk == k]].sum((0, 2))))]:+.1f}" for k in keys))
    log("   best shift per velocity (8 keys x 3 takes): " + ", ".join(
        f"v{v} {sh[int(np.argmin(d[[i for i, (_, vv) in enumerate(notes) if vv == v]].sum((0, 2))))]:+.1f}" for v in S1.VELS_S1))
    for li, l in enumerate(looks):
        dl = D[..., li] - D[:, j0:j0 + 1, :, li]
        log(f"   {l.name}: pooled best {sh[int(np.argmin(dl.sum((0, 2))))]:+.1f} ms; per key " + ", ".join(
            f"{k} {sh[int(np.argmin(dl[[i for i, (kk, _) in enumerate(notes) if kk == k]].sum((0, 2))))]:+.1f}" for k in keys))


def cmd_e(log, dev):
    looks = [sl.Look(n) for n in F.LOOKS]
    S1, keys, notes, E, sc, fl = _bass_takes(dev, looks)
    gains = np.arange(-12.0, 6.001, 1.0)
    log(f"== item 2, check e ({time.strftime('%Y-%m-%d %H:%M')}): one gain on the whole start (every octave band), {gains[0]:+.0f}..{gains[-1]:+.0f} dB "
        f"by 1 dB, against Pianoteq's takes, the bass keys {keys} x velocities {S1.VELS_S1} x 3 takes, as check b; the best gain per velocity "
        f"(the eight keys pooled); the bank is not changed ==")
    log("   expectation (written before the run): the best gain well under 0 dB (about -6 dB or lower) at velocities up to 70 and near 0 dB at "
        "90-112, which would explain check b's split: the bank's start louder than the takes' at low velocities")
    D = np.zeros((len(notes), len(gains), 3, len(looks)))
    t_ = time.perf_counter()
    for ni, (k, v) in enumerate(notes):
        P = sm.Params([k], dev)
        S = sm.Strikes([k], [v], [S1.PRE])
        As = [sc.flat(E.audio(C.add_floor(y, FLOOR, [k, v, i, 1]))) for i, y in enumerate(C.load_takes(k, v, S1.T1, S1.PRE))]
        with torch.no_grad():
            Em = sc.flat(sm.expected(E, P, S, None, parts=("modes",)))
            St = sc.flat(sm.expected(E, P, S, None, parts=("start",)))      # the start's level scales as the gain squared
        for j, gdb in enumerate(gains):
            g2 = 10 ** (gdb / 10)
            Et = {li: Em[li] + g2 * St[li] + fl[li] for li in fl}
            for i, A in enumerate(As):
                D[ni, j, i] = [sc.score(A, Et)[li] for li in range(len(looks))]
    np.save(os.path.join(OUT_E, "D.npy"), D)
    j0 = int(np.argmin(np.abs(gains)))
    d = D.sum(-1) - D[:, j0:j0 + 1].sum(-1)
    log(f"   ({time.perf_counter() - t_:.0f} s) best gain per velocity (8 keys x 3 takes, set B) and its cost curve re 0 dB:")
    for v in S1.VELS_S1:
        ix = [i for i, (_, vv) in enumerate(notes) if vv == v]
        c = d[ix].sum((0, 2))
        bk = [gains[int(np.argmin(d[[i for i in ix if notes[i][0] == k]].sum((0, 2))))] for k in keys]
        log(f"      v{v}: best {gains[int(np.argmin(c))]:+.0f} dB (per key: {', '.join(f'{b:+.0f}' for b in bk)}); " + " ".join(
            f"{x:+.0f}:{c[j]:+.0f}" for j, x in enumerate(gains) if j % 3 == 0 or x == gains[int(np.argmin(c))]))


def cmd_c2(log, dev):
    """Check c's scattered set again (the same seeds, so the same draws), the per-draw change saved, split by each draw's own move."""
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    notes = [(k, v) for k, v in F.NOTES if k <= 48]
    log(f"== item 2, check c split ({time.strftime('%Y-%m-%d %H:%M')}): check c's 36 scattered draws (the same seeds), the start 10 ms late, the "
        f"per-draw change (set B) split by the draw's own move: earlier than -5 ms, and the rest (check c had not saved per-draw scores) ==")
    log("   expectation (written before the run): the draws moved earlier than -5 ms score worse with the late start, nearly all of them and by "
        "much; the rest mostly score better, by a little each")
    E = sl.Engine(looks, T_LONG, dev)
    sc = C.Scorer(E)
    keep = {li: torch.as_tensor(sc.meta[li][3] & F.inner(E, li, T_LONG), device=dev) for li in range(len(looks))}
    fl = sc.flat(E.floor(10 ** (FLOOR / 10)))
    D, mv = np.zeros((len(notes), 3, len(looks))), np.zeros((len(notes), 3))
    for ni, (k, v) in enumerate(notes):
        P = sm.Params([k], dev)
        S0 = sm.Strikes([k], [v], [F.PRE])
        Q = P.copy(); Q.start_delay = {k: int(0.010 * SR)}
        with torch.no_grad():
            E0 = sc.flat(sm.expected(E, P, S0, None, smear=F.SD))
            E1 = sc.flat(sm.expected(E, Q, S0, None, smear=F.SD))
        for r in range(3):
            rng = np.random.default_rng([k, v, r, 2029])
            S, d = F.moved(S0, rng)
            mv[ni, r] = d[0] / SR * 1e3
            A = sc.flat(E.audio(C.add_floor(sm.render_gpu(P, S, T_LONG, rng, 0.0, dev), FLOOR, [k, v, r, 54, 2029])))
            for li in range(len(looks)):
                dd = sl.is_div(A[li], E1[li] + fl[li], sc.w[li]) - sl.is_div(A[li], E0[li] + fl[li], sc.w[li])
                D[ni, r, li] = float(torch.where(keep[li], dd, torch.zeros_like(dd)).sum())
    np.savez(os.path.join(OUT_C, "split.npz"), D=D, move_ms=mv)
    d = D.sum(-1)
    for lab, m in (("moved earlier than -5 ms", mv < -5), ("the rest (-5 ms or later)", mv >= -5)):
        log(f"   {lab}: {int(m.sum())} draws, mean change {d[m].mean():+.1f} (median {np.median(d[m]):+.1f}), {int((d[m] > 0).sum())} worse "
            f"({100 * (d[m] > 0).mean():.0f} %)")
    log(f"   all 36: mean change {d.mean():+.1f}, {100 * (d > 0).mean():.0f} % worse (check c: +109.2, 44 %); the moves: " + ", ".join(f"{x:+.1f}" for x in mv.ravel()))



def main():
    dev = F.dev_()
    out = {"a": OUT_A, "b": OUT_B, "c": OUT_C, "c2": OUT_C, "d": OUT_D, "e": OUT_E}[sys.argv[1]]
    os.makedirs(out, exist_ok=True)
    log = C.logger(os.path.join(out, "log.txt"))
    {"a": cmd_a, "b": cmd_b, "c": cmd_c, "c2": cmd_c2, "d": cmd_d, "e": cmd_e}[sys.argv[1]](log, dev)


if __name__ == "__main__":
    main()

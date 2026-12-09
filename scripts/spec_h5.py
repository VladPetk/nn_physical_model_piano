"""Checks C to G of the fast loss (pianonn/spec_fast.py, spec_cuda.py, spec_times.py) against the reference.

    python scripts/spec_h5.py d --floor -54     # the saved moves recovered (spec_g2's test 2a): runs/spec_loss/h5_times/
    python scripts/spec_h5.py c                 # the ratio check on the saved set, true moves: runs/spec_loss/h6_ratio/
    python scripts/spec_h5.py e                 # the bass start 10 ms late (spec_g2's test 2c): runs/spec_loss/h7_late/
    python scripts/spec_h5.py f                 # planted numbers on key 48's draws (spec_s1's recover): runs/spec_loss/h8_recover/
    python scripts/spec_h5.py g [--ref]         # the speed table: runs/spec_loss/h9_speed/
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
import spec_g2 as G2  # noqa: E402
import spec_h1 as H1  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402
from pianonn import spec_cuda, spec_fast as fa, spec_times as ST  # noqa: E402

RUNS = "runs/spec_loss/"
DB = math.log(10) / 10
sync = torch.cuda.synchronize
cat = lambda v: torch.cat([v[li] for li in sorted(v)])
now = lambda: time.strftime("%Y-%m-%d %H:%M")


def cmd_d(a):
    dev = F.dev_()
    log = C.logger(RUNS + "h5_times/log.txt")
    fl_db, r = a.floor, a.draw
    z, S0, looks, E, sc, fl, keep, P, h = G2.passage_setup(dev, fl_db)
    ref = {-54.0: ("78 % within 1 ms, 94 % at velocity 50 and over, 646 s", 78, 94), -90.0: ("83 %, 96 %, 706 s", 83, 96)}[fl_db]
    log(f"== check D, test 2a with the fast loss, floor {fl_db:g}, draw {r} ({now()}): the saved passage through the path, offsets from 0, the reference's grids (-20..+20 ms by 2.5, +-7.5 by 2.5, "
        f"+-2.5 by 0.5) and up to 3 Fisher steps; every candidate's level computed at its exact sample; the reference: {ref[0]} ==")
    log("   expectation (written before the run): the reference's own answer for nearly every strike, so the same shares within a point or two; about 5 s for the search; time estimate 1 min")
    A = cat(sc.flat(E.audio(z["pass_y"][r, list(F.FLOORS).index(fl_db)].astype(np.float64))))
    wk, flf = cat({li: sc.w[li] * keep[li].float() for li in keep}), cat(fl)
    true = z["pass_delta"][r].astype(np.int64)
    c = fa.Clip(E, P, S0, h)
    sync(); t0 = time.perf_counter()
    s = ST.Search(c, P, A, flf, wk)
    sh = lambda d: f"{100 * np.mean(np.abs(d - true) <= 0.001 * SR):.0f} % within 1 ms, {100 * np.mean(np.abs(d - true) <= 0.002 * SR):.0f} % within 2 ms, median |err| {np.median(np.abs(d - true)) / SR * 1e3:.3f} ms"
    d, loss, H = s.run(report=lambda k, d: log(f"   after grid {k} ({time.perf_counter() - t0:.1f} s): {sh(d)}"))
    sync(); tt = time.perf_counter() - t0
    err = (d - true) / SR * 1e3
    v50 = S0.vel >= 50
    lt = s.loss(s.total(true), true)
    log(f"   after the Fisher steps: {sh(d)}; at velocity 50 and over {100 * np.mean(np.abs(err[v50]) <= 1):.0f} % within 1 ms (n {int(v50.sum())}), under 50 {100 * np.mean(np.abs(err[~v50]) <= 1):.0f} % "
        f"(n {int((~v50).sum())}); mean error {err.mean():+.3f} ms")
    log(f"   the final loss {loss:.1f}, at the true moves {lt:.1f}; the whole search {tt:.1f} s")
    off = np.nonzero(np.abs(err) > 1)[0]
    # the misses: each one's loss at its true time, the others held at the fit
    with torch.no_grad():
        ext, dl = spec_cuda.get(), np.zeros(len(d))
        Et = s.total(d)
        q = d.copy(); q[off] = true[off]
        for ix, lo, cc, at in s.parts:
            cur, new = (spec_cuda.strike_levels(cc, P, cc.on0 + v[ix])[0] for v in (d, q))
            o = torch.zeros(len(ix), dtype=torch.float64, device=dev)
            ext.swap_loss(o, cur, new, Et[at], torch.where(wk > 0, A, torch.ones_like(A))[at], wk[at], cc.stride)
            dl[ix] = o.cpu().numpy()
    dl = dl + (q.astype(float) ** 2 - d.astype(float) ** 2) / (2 * ST.SIG ** 2)
    log(f"   the {len(off)} strikes more than 1 ms off: the loss itself prefers the fitted time for {int(np.sum(dl[off] >= 0))}, the true time for {int(np.sum(dl[off] < 0))} (by {-dl[off].min():.1f} at most); "
        f"velocity under 50: {int((~v50)[off].sum())}, another onset within 10 ms: {int((G2.neighbours(S0, 0.010)[off] > 0).sum())}")
    fn = os.path.join(G2.OUT, f"fit2_{int(-fl_db)}_{r}.npy")
    if os.path.exists(fn):
        o = np.load(fn).astype(np.int64)
        e = np.abs(d - o)
        log(f"   against the reference's fitted times: the same sample for {int((e == 0).sum())} of {len(d)}, within 2 samples {int((e <= 2).sum())}, more than 1 ms apart {int((e > 24).sum())}; the fast loss at the reference's times "
            f"{s.loss(s.total(o), o):.1f}; the reference's times within 1 ms of the truth {100 * np.mean(np.abs(o - true) <= 24):.1f} %, the fast ones {100 * np.mean(np.abs(d - true) <= 24):.1f} %")
    ok = 100 * np.mean(np.abs(err) <= 1) >= ref[1] - 3 and 100 * np.mean(np.abs(err[v50]) <= 1) >= ref[2] - 3
    log(f"   mark (no worse than the reference by more than 3 points): {'PASS' if ok else 'FAIL'}")
    os.makedirs(RUNS + "h5_times", exist_ok=True)
    np.save(RUNS + f"h5_times/fit_{int(-fl_db)}_{r}.npy", d)


def cmd_c(a):
    dev = F.dev_()
    log = C.logger(RUNS + "h6_ratio/log.txt")
    z = np.load(os.path.join(F.OUT, "set.npz"))
    looks = [sl.Look(n) for n in F.LOOKS]
    log(f"== check C, the ratio check on the saved set with the true moves ({now()}): recording / expected level per region and octave, the 30 notes x 3 draws (units: the 90 clips) and the passage x 3 draws through the path "
        "(units: 3 x 10 blocks of 2 s); no blur; the fast level and the reference's on the same cells; cells within a window + 20 ms of the ends left out; judged as spec_f1.py: not 'before the first strike', nor the passage later "
        "than 600 ms under 10 units ==")
    log("   expectation (written before the run): the same z for the fast loss and the reference to within 0.1-0.2, whatever the draws give; with about 300 judged bins one or two over 3 se by chance and by few units; time estimate 3 min")
    acc = {}
    neg = [0, 0]

    def collect(what, E, sc, keep, S, P, path, ys, units, on_s):
        with torch.no_grad():
            cl = fa.Clip(E, P, S, path)
            lv = [cl.F.flat_looks(fa.expected_flat(cl, P)), sc.flat(sm.expected(E, P, S, None, path=path))]
        lv = [{li: v.cpu().numpy().astype(np.float64) for li, v in x.items()} for x in lv]
        for w in range(2):
            neg[w] += sum(int((v < 0).sum()) for v in lv[w].values())
        for fi, fl_db in enumerate(F.FLOORS):
            fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(10 ** (fl_db / 10))).items()}
            A = {li: x.cpu().numpy() for li, x in sc.flat(E.audio(ys[fi].astype(np.float64))).items()}
            for li in A:
                m0 = sc.meta[li][3] & keep[li]
                rg = F.regions(sc, li, on_s, lv[1][li], fl[li])                                  # the reference's regions for both
                un = units(sc.meta[li][1])
                key = (rg * 8 + sc.oct[li]) * 1000 + un
                u, inv = np.unique(key[m0], return_inverse=True)
                n = np.bincount(inv)
                q = [np.bincount(inv, A[li][m0] / (lv[w][li][m0] + fl[li][m0])) for w in range(2)]
                for j, k in enumerate(u):
                    acc.setdefault((fl_db, what, li, int(k // 8000), int(k // 1000 % 8)), []).append((q[0][j], q[1][j], n[j]))
    E = sl.Engine(looks, F.T_NOTE, dev)
    sc = C.Scorer(E)
    keep = {li: H1.kept(E, li) for li in range(3)}
    t0 = time.perf_counter()
    for i in range(len(z["notes_y"])):
        k, v = (int(x) for x in z["notes"][i // 3])
        S = sm.Strikes([k], [v], [int(z["notes_on"][i // 3]) + int(z["notes_delta"][i])], [int(z["notes_end"][i // 3])], [float(z["notes_soft"][i // 3])])
        collect("notes", E, sc, keep, S, sm.Params([k], dev), None, z["notes_y"][i], lambda t: np.zeros(len(t), int), S.on / SR)
    E = sl.Engine(looks, F.T_PASS, dev)
    sc = C.Scorer(E)
    keep = {li: H1.kept(E, li) for li in range(3)}
    P = sm.Params(sorted(set(z["pass_key"].tolist())), dev)
    h = torch.as_tensor(F.path(), device=dev)
    for r in range(3):
        S = sm.Strikes(z["pass_key"], z["pass_vel"], z["pass_on"] + z["pass_delta"][r], z["pass_end"], z["pass_soft"])
        collect("passage", E, sc, keep, S, P, h, z["pass_y"][r], lambda t: np.clip((t // 2.0).astype(int), 0, 9), S.on / SR)
    log(f"   ({time.perf_counter() - t0:.0f} s) negative cells: fast {neg[0]}, reference {neg[1]}")
    tot = {}
    for fl_db in F.FLOORS:
        rows = []
        for (f_, what, li, g, o), u in acc.items():
            if f_ != fl_db or len(u) < 3 or g == 3 or (what == "passage" and g == 2 and len(u) < 10):
                continue
            u = np.array(u, float)
            n = u[:, 2]
            res = []
            for w in range(2):
                mean = u[:, w].sum() / n.sum()
                se = math.sqrt(np.sum((n / n.sum()) ** 2 * (u[:, w] / n - mean) ** 2) * len(u) / (len(u) - 1))
                res.append((mean, se, (mean - 1) / se if se > 0 else 0.0))
            rows.append((what, looks[li].name, F.REGIONS[g], sl.OCT_NAMES[o], len(u), int(n.sum()), *res))
        dz = np.array([abs(r[6][2] - r[7][2]) for r in rows])
        dm = np.array([abs(r[6][0] / r[7][0] - 1) for r in rows])
        bad = [[r for r in rows if abs(r[6 + w][2]) > 3] for w in range(2)]
        tot[fl_db] = [len(b) for b in bad]
        log(f"   floor {fl_db:g}: {len(rows)} judged bins; |z| over 3: fast {len(bad[0])}, reference {len(bad[1])}; fast against reference: the ratio differs by {100 * dm.max():.2f} % at most (median {100 * np.median(dm):.3f} %), z by "
            f"{dz.max():.2f} at most")
        for j in np.argsort(-dm)[:3]:
            r = rows[j]
            log(f"      largest difference: {r[0]} {r[1]} {r[2]} {r[3]}: fast {r[6][0]:.4f}, reference {r[7][0]:.4f} (se {r[7][1]:.3f}); {r[4]} units, {r[5]} cells")
        rows.sort(key=lambda r: -abs(r[6][2]))
        for r in rows[:6]:
            log(f"      {r[0]} {r[1]} {r[2]} {r[3]}: fast {r[6][0]:.3f} (se {r[6][1]:.3f}, z {r[6][2]:+.1f}), reference {r[7][0]:.3f} (z {r[7][2]:+.1f}); {r[4]} units, {r[5]} cells")
        new = [r for r in bad[0] if abs(r[7][2]) <= 3]
        log(f"      over 3 in the fast loss but not in the reference: {len(new)}")
    log(f"   mark (every judged bin within 3 se, as the reference gets): fast {sum(v[0] for v in tot.values())} over 3, the reference {sum(v[1] for v in tot.values())}")


def cmd_e(a):
    dev = F.dev_()
    log = C.logger(RUNS + "h7_late/log.txt")
    looks = [sl.Look(n) for n in F.LOOKS]
    notes = [(k, v) for k, v in F.NOTES if k <= 48]
    E = sl.Engine(looks, F2.T_LONG, dev)
    sc = C.Scorer(E)
    fl = cat(sc.flat(E.floor(10 ** (F2.FLOOR / 10))))
    wk = cat({li: sc.w[li] * torch.as_tensor(H1.kept(E, li) & sc.meta[li][3], device=dev) for li in range(3)})
    log(f"== check E, test 2c with the fast loss ({now()}): the scattered bass draws (keys 21-48 x v30/70/112 x 3, the same seeds, 8 s, {F2.FLOOR:g} dBFS, no path); each clip's time searched (-20..+20 ms by 2.5, +-2.5 by 0.5, 3 Fisher "
        "steps) with the start at its true place, then with the start 10 ms late; paired: the fitted loss, late minus true; the reference: worse in 36 of 36, t 7.7 / 16.5 / 4.6 at v30 / 70 / 112, 2,894 s ==")
    log("   expectation (written before the run): worse in 36 of 36, the mean changes within a few per cent of the reference's +33, +125, +813; time estimate 3 min, most of it drawing the audio")
    D, d0s, d1s, mv = (np.zeros((len(notes), 3)) for _ in range(4))
    ts = 0.0
    for ni, (k, v) in enumerate(notes):
        P = sm.Params([k], dev)
        S0 = sm.Strikes([k], [v], [F.PRE])
        Q = P.copy(); Q.start_delay = {k: int(0.010 * SR)}
        cl = [fa.Clip(E, p, S0) for p in (P, Q)]
        for r in range(3):
            rng = np.random.default_rng([k, v, r, 2029])
            S, d = F.moved(S0, rng)
            A = cat(sc.flat(E.audio(C.add_floor(sm.render_gpu(P, S, F2.T_LONG, rng, 0.0, dev), F2.FLOOR, [k, v, r, 54, 2029]))))
            sync(); t = time.perf_counter()
            (a0, l0, _), (a1, l1, _) = (ST.Search(c, p, A, fl, wk).run(sweeps=(1, 3)) for c, p in zip(cl, (P, Q)))
            sync(); ts += time.perf_counter() - t
            D[ni, r], mv[ni, r], d0s[ni, r], d1s[ni, r] = l1 - l0, d[0] / SR * 1e3, a0[0] / SR * 1e3, a1[0] / SR * 1e3
    e0 = d0s - mv
    log(f"   the 72 searches {ts:.0f} s; with the true start: offset - true move: median |err| {np.median(np.abs(e0)):.3f} ms, max {np.abs(e0).max():.2f} ms")
    for vv in (30, 70, 112):
        ix = [i for i, (_, x) in enumerate(notes) if x == vv]
        m_, se, tt, w = F2.paired(D[ix])
        log(f"   v{vv}: the late start: mean change {m_:+.2f} (se {se:.2f}), t {tt:+.1f}, {100 * w:.0f} % of draws worse -> {'seen' if tt >= 3 and w >= 0.7 else 'NOT seen'}")
    R = np.load(os.path.join(G2.OUT, "cg.npz"))
    log(f"   worse in {int((D > 0).sum())} of {D.size} clips; against the reference's changes clip by clip: ratio median {np.median(D / R['D']):.3f}, range {np.min(D / R['D']):.3f}..{np.max(D / R['D']):.3f}; the fitted times within 1 sample of the "
        f"reference's: true start {int((np.abs(d0s - R['d0']) < 0.06).sum())} of 36, late start {int((np.abs(d1s - R['d1']) < 0.06).sum())} of 36")
    log(f"   mark (seen in every clip): {'PASS' if (D > 0).all() else 'FAIL'}")


def cmd_f(a):
    import spec_s1 as S1
    dev = F.dev_()
    log = C.logger(RUNS + "h8_recover/log.txt")
    key, floor = 48, -54.0
    looks = [sl.Look(n) for n in F.LOOKS]
    E = sl.Engine(looks, S1.T1, dev)
    sc = C.Scorer(E)
    kd = sm.key_data(key)
    ncl = len(kd.clusters)
    fl = cat(sc.flat(E.floor(10 ** (floor / 10))))
    wk = cat({li: sc.w[li] * torch.as_tensor(H1.kept(E, li) & sc.meta[li][3], device=dev) for li in range(3)})
    vels = sorted({d["vel"] for d in C.take_index() if d["set"] == "main" and d["key"] == key})
    R = np.load(RUNS + "s1_recover_draws_lbfgs/key48.npz")
    en = R["energy"]
    log(f"== check F, planted numbers recovered with the fast loss ({now()}): key 48, its {len(vels)} velocities x 3 draws by the reference's code (the same seeds as s1_recover_draws_lbfgs), floor {floor:g}; planted: levels alternately "
        "+3/-3 dB, decays alternately 10 % slower/faster, the start's bands -6 dB; L-BFGS (strong Wolfe), rounds of 10 until it stalls; cells within a window + 20 ms of the ends left out (the reference's run kept them); the reference ended at "
        "levels 0.40 dB (13 main partials), decays 4.0 %, start bands within 1.0 dB after 138 evaluations, 22.2 min ==")
    log("   expectation (written before the run): the same end as the reference's within about 0.1 dB and 1 %, the loss at the end below the loss at the truth; time estimate 2 min")
    t0 = time.perf_counter()
    data = []
    P = sm.Params([key], dev)
    for v in vels:
        ys = [sm.render_gpu(sm.Params([key], dev), sm.Strikes([key], [v], [S1.PRE]), S1.T1, np.random.default_rng([key, v, i, 808]), 0.0, dev) for i in range(3)]
        data.append((fa.Clip(E, P, sm.Strikes([key], [v], [S1.PRE])), [cat(sc.flat(E.audio(C.add_floor(y, floor, [key, v, i, 1])))) for i, y in enumerate(ys)]))
    log(f"   the audio drawn and the clips prepared: {time.perf_counter() - t0:.0f} s")
    sign = np.where(np.arange(ncl) % 2 == 0, 1.0, -1.0)
    X = [torch.as_tensor(sign * 0.3 * math.log(10), device=dev), torch.as_tensor(-sign * math.log(1.1), device=dev), torch.full((sm.NB,), math.log(0.5), dtype=torch.float64, device=dev)]
    for x in X:
        x.requires_grad_(True)
    big = en / en.sum() >= 0.01

    def evaluate(x, grad=True):
        Q = sm.Params([key], dev)
        Q.lvl[key], Q.dec[key], Q.att[key] = (v.detach() for v in x)
        tot, g = 0.0, [torch.zeros_like(v) for v in x]
        with torch.no_grad():
            for c, As in data:
                Em = torch.where(wk > 0, fa.expected_flat(c, Q) + fl, torch.ones_like(fl))
                G = torch.zeros_like(Em)
                for A in As:
                    r = torch.where(wk > 0, A / Em, torch.ones_like(Em))
                    tot += float((wk.double() * (r.double() - torch.log(r.double()) - 1)).sum())
                    G += wk * (1 - r) / Em
                if grad:
                    b = spec_cuda.backward(c, Q, c.on0, G)
                    for q, v in zip(g, (b["lvl"], b["dec"], b["att"][0])):
                        q += v
        return tot, g

    def summary(tag, x):
        lv, dc, at = x[0].detach().cpu().numpy() / DB, (np.exp(x[1].detach().cpu().numpy()) - 1) * 100, x[2].detach().cpu().numpy() * 20 / math.log(10)
        w = en / en.sum()
        log(f"   {tag}: levels |error| median {np.median(np.abs(lv)):.2f} dB (energy-weighted mean {np.sum(w * np.abs(lv)):.2f}; the {int(big.sum())} partials with 1 %+ of the energy: median {np.median(np.abs(lv[big])):.2f}); decays |error| median "
            f"{np.median(np.abs(dc)):.1f} % (1 %+: {np.median(np.abs(dc[big])):.1f}); start bands " + " ".join(f"{v:+.1f}" for v in at) + " dB")
        return lv, dc, at
    l_true = evaluate([torch.zeros_like(x) for x in X], False)[0]
    summary("planted", X)
    opt = torch.optim.LBFGS(X, lr=1.0, max_iter=10, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-12)
    hist = []

    def closure():
        tot, g = evaluate(X)
        for x, v in zip(X, g):
            x.grad = v
        hist.append(tot)
        return torch.tensor(tot, dtype=torch.float64)
    sync(); t0 = time.perf_counter()
    for rnd in range(60):
        opt.step(closure)
        if rnd in (0, 1, 3, 7, 11) or rnd % 10 == 9:
            sync(); summary(f"after round {rnd + 1}, {len(hist)} evaluations, {time.perf_counter() - t0:.0f} s, loss {hist[-1]:.1f}", X)
        if len(hist) > 12 and hist[-12] - hist[-1] < 1e-7 * abs(hist[-1]):
            log(f"   stalled after round {rnd + 1}: the loss moved by under 1e-7 of itself over the last 12 evaluations (the reference's rule)")
            break
    sync(); tt = time.perf_counter() - t0
    lv, dc, at = summary("final", X)
    log(f"   {len(hist)} evaluations in {tt:.0f} s ({tt / len(hist):.2f} s each; the reference 138 in 1,332 s, 9.7 s each: {9.65 / (tt / len(hist)):.0f} times); the loss {hist[-1]:.1f}, at the truth {l_true:.1f}")
    log(f"   signed, the 13 main partials' mean level error {np.mean(lv[big]):+.2f} dB (se {np.std(lv[big], ddof=1) / math.sqrt(big.sum()):.2f}), decay {np.mean(dc[big]):+.1f} % (se {np.std(dc[big], ddof=1) / math.sqrt(big.sum()):.1f}); against the reference's own end: "
        f"levels median |difference| {np.median(np.abs(lv - R['lvl'])[big]):.2f} dB, decays {np.median(np.abs(dc - R['dec'])[big]):.1f} %, start bands " + " ".join(f"{x:+.2f}" for x in at - R["att"]) + " dB")
    ok = np.median(np.abs(lv[big])) <= 0.405 and np.median(np.abs(dc[big])) <= 4.05 and np.abs(at).max() <= 1.05
    log(f"   mark (0.40 dB, 4.0 %, within 1 dB): {'PASS' if ok else 'FAIL'}")
    np.savez(RUNS + "h8_recover/key48.npz", lvl=lv, dec=dc, att=at, energy=en, loss=hist)


def cmd_g(a):
    import spec_h3 as H3
    dev = F.dev_()
    log = C.logger(RUNS + "h9_speed/log.txt")
    log(f"== check G, the speed ({now()}): through the path, set B, floor -54, alone on the GPU; medians of 7 after 2 warm-up calls (the search: one run after one) ==")
    log("   expectation (written before the run): the passage 0.1 / 0.35 / 5 s (prediction, gradient, search), the busy minute 1.3 / 4.5 / 60-80 s; time estimate 5 min" + ("; the reference's prediction of the busy minute about 5 min more" if a.ref else ""))
    h = torch.as_tensor(F.path(), device=dev)
    w = H1.FRESH[1]
    for name in ("the saved passage", "the busy minute"):
        if name == "the saved passage":
            E, P, S0, _, _ = H3.passage(dev)
            z = np.load(os.path.join(F.OUT, "set.npz"))
            dur, d, y = 20.0, z["pass_delta"][0].astype(np.int64), z["pass_y"][0, 0].astype(np.float64)
            ref = (14.2, 107.2, 646.0)
        else:
            dur = 60.0
            S0 = sm.Strikes.from_midi(dict(np.load(os.path.join("data/pianoteq/steinway_d_dry_music/midi", w[0] + ".npz"))), w[1], w[1] + dur)
            P = sm.Params(sorted(set(S0.key.tolist())), dev)
            E = sl.Engine([sl.Look(n) for n in F.LOOKS], int(dur * SR), dev)
            S, d = F.moved(S0, np.random.default_rng(1))
            from scipy.signal import oaconvolve
            t = time.perf_counter()
            y = C.add_floor(oaconvolve(sm.render_gpu(P, S, E.T, np.random.default_rng(2), 0.0, dev), F.path())[:E.T], -54.0, 3)
            log(f"   (the busy minute's audio drawn by the reference's code in {time.perf_counter() - t:.0f} s)")
            ref = None
        sc = C.Scorer(E)
        fl = cat(sc.flat(E.floor(10 ** (-54 / 10))))
        wk = cat({li: sc.w[li] * torch.as_tensor(H1.kept(E, li) & sc.meta[li][3], device=dev) for li in sc.w})
        A = cat(sc.flat(E.audio(y)))
        t = time.perf_counter(); c = fa.Clip(E, P, S0, h); sync(); tb = time.perf_counter() - t
        out = []
        for f in (lambda: fa.expected_flat(c, P, d), lambda: fa.loss_grad(c, P, A, fl, wk, d)):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(9):
                sync(); t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t)
            out.append((float(np.median(ts[2:])), torch.cuda.max_memory_allocated() / 1e9))
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        for _ in range(2 if dur < 30 else 1):
            sync(); t = time.perf_counter(); s = ST.Search(c, P, A, fl, wk); dd, loss, _ = s.run(); sync(); ts = time.perf_counter() - t
        out.append((ts, torch.cuda.max_memory_allocated() / 1e9))
        err = np.abs(dd - d) / SR * 1e3
        v50 = S0.vel >= 50
        for nm, (t, m), r in zip(("one prediction", "one gradient", "the strike-time search"), out, ref or (None,) * 3):
            log(f"   {name} ({dur:.0f} s, {len(S0)} strikes): {nm} {t:.3f} s, {t * 60 / dur:.2f} s per minute of music, peak {m:.1f} GB" + (f"; the reference {r:g} s: {r / t:.0f} times" if r else ""))
        log(f"      the clip prepared once in {tb:.1f} s; the search in {len(s.parts)} batches found {100 * np.mean(err <= 1):.0f} % within 1 ms ({100 * np.mean(err[v50] <= 1):.0f} % at velocity 50 and over), loss {loss:.1f}, at the truth {s.loss(s.total(d), d):.1f}")
        if ref is None and a.ref:
            S = sm.Strikes(S0.key, S0.vel, S0.on + d, S0.end, S0.soft)
            del s, c, A
            torch.cuda.empty_cache()
            with torch.no_grad():
                sync(); t = time.perf_counter(); sm.expected(E, P, S, None, path=h); sync(); t = time.perf_counter() - t
            log(f"   {name}: the reference's prediction {t:.0f} s: {t / out[0][0]:.0f} times")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--floor", type=float, default=-54.0)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--ref", action="store_true")
    a = ap.parse_args()
    {"d": cmd_d, "c": cmd_c, "e": cmd_e, "f": cmd_f, "g": cmd_g}[a.cmd](a)

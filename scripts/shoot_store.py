"""A store under a weak pull, and what it holds from the MIDI across pieces (check 2 of 2026-12-09, the owner's "run
them both").

store: rung G's fit (no pattern means: rung H's means were fitted on these pieces), rows out, log kappa -5.1; rung H's
       four pieces and the held-out piece's first 150 s, solved as night 1 solved (scripts/night1.py's Night and
       PieceRec, imported, not changed: windows of 25 s every 20 s from zero, the references in chunks under this
       kappa) and stored in night 1's format, so `scripts/night1_tables.py tables --run <out> --store store` reads it
       (its folds are the pieces while there are ten or fewer: each piece left out in turn). Beside night 1's numbers
       each strike gets, per partial: the posterior's part of the power statistic (tr M C / m) and the model's own
       level (pow_off at its velocity bin), from which the data's share of an amplitude's variance is read.
level: the level reading, each piece left out in turn (CPU).

    python scripts/shoot_store.py store --out runs/shoot/store_k51
    python scripts/night1_tables.py tables --run runs/shoot/store_k51 --store store          # reading (a)
    python scripts/shoot_store.py level --out runs/shoot/store_k51                           # reading (b)
"""
import argparse, glob, math, os, sys, time
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

SR = 24000
KRANGES = ((21, 48), (48, 60), (60, 72), (72, 84), (84, 109))
FBANDS = ((0, 500), (500, 2000), (2000, 12000))
H_VEL = 16.0          # velocity units: the kernel's width of the level's table (decision: the middle of night1_tables' grid)
MIN_TRAIN, MIN_TEST = 10, 5   # strikes of a (key, partial) in the other pieces / in the left-out piece (decision)


# ================================================================ the store (GPU)

def extras(n, W, av, ss):
    """Per strike in ss, per partial: (tr(M C) / m, the model's pow_off), M the prior's precision without pow_off as in
    night1.em_ratios, C the posterior's covariance from the piece's reference block."""
    C128 = torch.complex128
    th, dev, src = n.th, n.dev, W["src"]
    P, D = W["P"], W["D"]
    pc = th._pctx[id(D)]
    out = {}
    with torch.no_grad():
        lg = th.prior_logg(D)
        po_all = th.pow_off[pc.kc, pc.vb]
        soft = lg - po_all
        for s in ss:
            blk = src.blocks.get(int(W["idx"][s]))
            if blk is None:
                out[s] = None
                continue
            K = int(D.K[s])
            Si = torch.linalg.inv(blk.to(dev))
            Cc = (Si[:K, :K] + Si[K:, K:]) + 1j * (Si[K:, :K] - Si[:K, K:])
            ix = torch.arange(int(D.off[s]), int(D.off[s + 1]), device=dev)
            Q0 = torch.as_tensor(D.pinv2(int(s)), device=dev)
            scl = torch.exp(-0.5 * soft[ix]).to(C128)
            M = 0.5 * (scl[:, None] * Q0 * scl[None, :])
            Pm = torch.real(M * Cc.T)
            kcs = pc.kc[ix]
            po = po_all[ix]
            out[s] = {int(c): (float(Pm[kcs == c][:, kcs == c].sum() / (kcs == c).sum()), float(po[kcs == c].mean())) for c in torch.unique(kcs)}
    return out


def cmd_store(a):
    import night1 as N1
    from night1 import L, sg, R, F64, NM
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(a.out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "log.txt"))
    n = N1.Night(a.out, dev, log)
    th = n.th
    with torch.no_grad():
        th.log_kappa = torch.full_like(n.kappa_fit, a.kappa)
    log(f"== a store under a weak pull ({time.strftime('%Y-%m-%d %H:%M')}): rung G's fit ({N1.FIT}; no pattern means), rows out, log kappa "
        f"{a.kappa} (the fit's mean {float(n.kappa_fit.mean()):+.2f}); rung H's four pieces{' and the held-out piece (150 s)' if a.held else ''}; "
        f"windows of 25 s every 20 s from zero to 1e-4 or {N1.MAXIT} iterations; watch: iterations (the cap), what is left (dB) ==")
    srcs = []
    for src, ps in zip(L.sources_maestro(L.MAESTRO_TRAIN), n.S["pieces"]):
        assert src.pid == ps["pid"]
        src.pp = {k: ps[k].to(dev) for k in L.PER_PIECE}
        srcs.append(src)
    if a.held:
        src = R.held_source()
        H = torch.load("runs/two_stage/rungG/heldout/ckpt.pt", weights_only=False)
        ps = H["pieces"][0]
        assert ps["pid"] == src.pid
        src.pp = {k: ps[k].to(dev) for k in L.PER_PIECE}
        srcs.append(src)
    if a.max_pieces:
        srcs = srcs[:a.max_pieces]
    d = os.path.join(a.out, "store")
    t_all = time.perf_counter()
    for src in srcs:
        name = src.pid.replace("MIDI-Unprocessed_", "")
        if os.path.exists(os.path.join(d, name + ".npy")):
            log(f"   {src.pid[-24:]}: stored already")
            continue
        src.cache_a, src.fs = {}, None
        t_ref = n.references(src)
        log(f"   {src.pid[-24:]}: {src.T / SR:.0f} s, {len(src.notes)} notes; references in {t_ref:.0f} s")
        rec = N1.PieceRec(src)
        rec.d["xs"] = []
        cap = 0
        wins = n.windows(src)
        if a.max_win:
            wins = wins[:a.max_win]
        for w0, w1, last in wins:
            t_ = time.perf_counter()
            W, av, info = n.solve(src, w0, w1)
            if W is None:
                continue
            M = n.model_coefs(W, av)
            lvl = n.left_db(W, M)
            D = W["D"]
            ss = [s for s in range(D.S) if not W["cont"][s] and (last or D.on[s] < N1.HOP)]
            xs = extras(n, W, av, ss)
            kept = rec.add_window(n, W, av, M, w0, w1, last, info, lvl, time.perf_counter() - t_, 0)
            rec.d["xs"] += [xs[s] for s in ss]
            assert kept == len(ss)
            cap += info["iters"] >= N1.MAXIT
            log(f"      {src.pid[-24:]} [{w0 / SR:6.1f}, {w1 / SR:6.1f}) s: {int(D.S)} strikes, {kept} kept; {info['iters']} it to "
                f"{float(info['resid'][-1]):.0e}{' (THE CAP)' if info['iters'] >= N1.MAXIT else ''}; left {lvl:+.2f} dB; {time.perf_counter() - t_:.1f} s")
            n.release(W)
            del W, av, M
        rec.save(d, {"pitch": float(src.pp["pitch"]), "log_noise": src.pp["log_noise"].cpu().numpy(), "tag": "k51", "ring_held": True})
        n.drop_refs(src)
        log(f"   {src.pid[-24:]}: {len(rec.d['note'])} strikes stored, {cap} windows at the cap ({(time.perf_counter() - t_all) / 60:.1f} min so far)")
    log(f"   done in {(time.perf_counter() - t_all) / 60:.1f} min")


# ================================================================ the level reading (CPU)

def load(d, log):
    rows = []          # (piece, key, partial, vel, r, c_part, pow_off, freq Hz)
    names = []
    for pi, f in enumerate(sorted(x for x in glob.glob(os.path.join(d, "*.npy")) if not x.endswith("_resid.npy"))):
        r = np.load(f, allow_pickle=True).item()
        names.append(r["pid"][-24:])
        on_ = np.asarray(r["on"])
        keep = np.ones(len(on_), bool)
        bad = [(w[0], w[1]) for w in r["win"] if not (np.isfinite(w[5]) and w[4] <= 1e-3 and w[5] <= 0.0)]     # night1_tables.load_store's rule
        for w0, w1 in bad:
            keep &= ~((on_ >= w0) & (on_ < w1))
        freq = {}
        for k in r["lam"]:
            fr = np.abs(np.imag(r["lam"][k])) * SR / (2 * np.pi)
            freq[k] = {int(c): float(fr[r["kc"][k] == c].mean()) for c in np.unique(r["kc"][k])}
        nmiss = 0
        for i in np.nonzero(keep)[0]:
            em, xs, k = r["em"][i], r["xs"][i], int(r["key"][i])
            if em is None or xs is None:
                nmiss += 1
                continue
            for c, v in em.items():
                rows.append((pi, k, c, r["vel"][i], v, xs[c][0], xs[c][1], freq[k][c]))
        log(f"   {names[-1]}: {int(keep.sum())} strikes ({len(bad)} windows not converged, {int((~keep).sum())} strikes left out; {nmiss} without a block)")
    return np.array(rows, float), names


def kmean(v_tr, y_tr, v_te, h):
    K = np.exp(-0.5 * ((v_te[:, None] - v_tr[None, :]) / h) ** 2)
    return (K @ y_tr) / np.maximum(K.sum(1), 1e-300)


def cmd_level(a):
    from night1_tables import logger
    log = logger(os.path.join(a.out, "level_log.txt"))
    X, names = load(os.path.join(a.out, "store"), log)
    pi, key, c, vel, r, cpart, po, fq = X.T
    npc = len(names)
    log(f"== the level reading ({time.strftime('%Y-%m-%d %H:%M')}): {a.out}/store, {npc} pieces, {len(X)} (strike, partial) values ==")
    # the prior's share of the statistic and the data's share of an amplitude's variance
    full = cpart * np.exp(-po)                       # tr(P_full^-1 C) / m: the posterior's variance over the prior's
    ds = 1 - full
    ps = cpart / np.maximum(r, 1e-300)
    qs = lambda x: f"median {np.median(x):.2f}, quartiles {np.quantile(x, 0.25):.2f}-{np.quantile(x, 0.75):.2f}, 10 / 90 % {np.quantile(x, 0.1):.2f} / {np.quantile(x, 0.9):.2f}"
    log(f"   the data's share of an amplitude's variance (1 - posterior variance / prior variance, per strike and partial): {qs(ds)}; "
        f"outside [0, 1]: {100 * np.mean((ds < 0) | (ds > 1)):.1f} %")
    for lo, hi in FBANDS:
        m = (fq >= lo) & (fq < hi)
        log(f"      partials at {lo}-{hi} Hz (n {int(m.sum())}): {qs(ds[m])}")
    log(f"   the prior's share of the power statistic (tr M C / tr M E), per strike and partial: {qs(ps)}; pooled {cpart.sum() / r.sum():.2f}")
    # the folds
    uid = key.astype(np.int64) * 1000 + c.astype(np.int64)
    preds = ("the scaffold's level", "rung G's level", "rung G's level with one offset for all (key, partial)s from the other pieces",
             "learned, by velocity", "learned, one number", "floor: its own other half")
    LV, L1, MG, MGO = 3, 4, 1, 2
    rec = []                                         # (fold, key, freq, n_test, e per predictor, |per-strike| medians per predictor)
    dist = {}                                        # uid -> {fold: (dB re rung G, dB re the scaffold)}
    rng = np.random.default_rng(1)
    for f in range(npc):
        te_all, tr_all = pi == f, pi != f
        g_off = r[tr_all].sum() / np.exp(po[tr_all]).sum()          # one number: the other pieces' power over rung G's level
        for u in np.unique(uid[te_all]):
            tr, te = tr_all & (uid == u), te_all & (uid == u)
            if tr.sum() < MIN_TRAIN:
                continue
            dist.setdefault(int(u), {})[f] = (10 * np.log10(r[tr].sum() / np.exp(po[tr]).sum()), 10 * np.log10(r[tr].mean()))
            if te.sum() < MIN_TEST:
                continue
            half = rng.permutation(int(te.sum())) % 2 == 0
            vt, rt = vel[te], r[te]
            own = np.empty(len(rt))
            own[half] = kmean(vt[~half], rt[~half], vt[half], H_VEL)
            own[~half] = kmean(vt[half], rt[half], vt[~half], H_VEL)
            P = [np.ones(len(rt)), np.exp(po[te]), g_off * np.exp(po[te]), kmean(vel[tr], r[tr], vt, H_VEL), np.full(len(rt), r[tr].mean()), own]
            e = [10 * np.log10(rt.sum() / p.sum()) for p in P]
            es = [np.median(np.abs(10 * np.log10(np.maximum(rt, 1e-300) / p))) for p in P]
            rec.append((f, key[te][0], fq[te].mean(), te.sum(), *e, *es))
    R = np.array(rec, float)
    ne = len(preds)

    def line(m, label):
        if not m.any():
            return
        E, ES = np.abs(R[m, 4:4 + ne]), R[m, 4 + ne:4 + 2 * ne]
        log(f"      {label:<26} {int(m.sum()):>5} (key, partial, fold)s, {int(R[m, 3].sum()):>6} values: " +
            "; ".join(f"{np.median(E[:, j]):.2f} ({np.quantile(E[:, j], 0.9):.1f}) [{np.median(ES[:, j]):.1f}]" for j in range(ne)))

    log(f"   the left-out piece's level per (key, partial) against each prediction: |10 log10(sum of the strikes' power / sum of the predicted)| "
        f"in dB, median (90 %) over (key, partial)s with {MIN_TRAIN}+ strikes in the other pieces and {MIN_TEST}+ in the left-out one; "
        f"[the median over them of a strike's median |dB| error]; columns: " + "; ".join(preds))
    one = np.ones(len(R), bool)
    line(one, "all folds")
    for f in range(npc):
        line(R[:, 0] == f, f"left out {names[f]}")
    for lo, hi in KRANGES:
        line((R[:, 1] >= lo) & (R[:, 1] < hi), f"keys {lo}-{hi - 1}")
    for lo, hi in FBANDS:
        line((R[:, 2] >= lo) & (R[:, 2] < hi), f"partials at {lo}-{hi} Hz")
    for nmin in (20, 50):
        line(R[:, 3] >= nmin, f"{nmin}+ left-out strikes")
    # which wins, per (key, partial, fold)
    E = np.abs(R[:, 4:4 + ne])
    win = lambda m: (f"the learned by velocity is closer than rung G's level on {100 * np.mean(E[m, LV] < E[m, MG]):.0f} %, than rung G's with the "
                     f"one offset on {100 * np.mean(E[m, LV] < E[m, MGO]):.0f} %, than the scaffold's on {100 * np.mean(E[m, LV] < E[m, 0]):.0f} % (n {int(m.sum())})")
    log(f"   per (key, partial, fold): " + win(one))
    hi_ = [i for i, nm in enumerate(names) if nm.endswith("wav--4")]
    if hi_:
        log(f"      on the held-out piece alone ({names[hi_[0]]}: rung G's levels never saw it): " + win(R[:, 0] == hi_[0]))
    # how far the learned levels stand from the model's
    full_ = [u for u, dd in dist.items() if len(dd) == npc]
    for j, nm in ((0, "rung G's level"), (1, "the scaffold's level")):
        dd = np.array([[dist[u][f][j] for f in range(npc)] for u in full_])
        md = dd.mean(1)
        same = np.all(dd > 0, 1) | np.all(dd < 0, 1)
        log(f"   the learned level (one number, from the four other pieces) against {nm}, {len(full_)} (key, partial)s with {MIN_TRAIN}+ strikes in "
            f"every fold: median {np.median(md):+.2f} dB, 10 / 90 % {np.quantile(md, 0.1):+.2f} / {np.quantile(md, 0.9):+.2f}, median |.| "
            f"{np.median(np.abs(md)):.2f}; the same sign in every fold: {100 * same.mean():.0f} %; the folds' spread (sd over folds, median) "
            f"{np.median(dd.std(1)):.2f} dB")
    np.save(os.path.join(a.out, "level.npy"), {"rec": R, "preds": preds, "names": names}, allow_pickle=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default="runs/shoot/store_k51")
    ap.add_argument("--kappa", type=float, default=-5.1)
    ap.add_argument("--held", type=int, default=1)
    ap.add_argument("--held_last", type=int, default=1)
    ap.add_argument("--max_pieces", type=int, default=0)
    ap.add_argument("--max_win", type=int, default=0)
    a = ap.parse_args()
    {"store": cmd_store, "level": cmd_level}[a.cmd](a)


if __name__ == "__main__":
    main()

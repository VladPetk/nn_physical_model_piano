"""Stretch-ahead training on rung H's model (scripts/shoot.py has the state's reading).

A step: one cut c of one piece. The state a = the solve of the window [c - past, c + stretch) with only the frames
before c counted (the strikes after c take their prior's mean); the loss is the weighted waveform error of the model
at those amplitudes over the frames of [c, c + stretch):  l = 1/2 r^T Lam_s r,  r = Y - A(a) - attack.
Its gradient in the model's numbers is exact, the state's dependence on them included (the adjoint of the solve):
    dl = dl|a - <lam, d(b - H a)>,   H lam = A^T Lam_s r
The variance (Lam) is held; the path, the per-piece numbers, kappa, the noise, the strike powers and the times are
not trained (decisions). The states are read again at every step.

    python scripts/shoot_train.py gradcheck
    python scripts/shoot_train.py train --out runs/shoot/train1 --minutes 240
"""
import argparse, gc, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, "scripts")
import shoot as S
from shoot import SH, L, sg, sc, st2, R, SR, F64, ss, NM, q
from pianonn.bench import effective_ends

NAMES = ["tune", "inharm", "shift", "decay", "log_damp", "damp_c0", "damp_logw", "damp_delay", "damp_level", "log_phi",
         "log_psi", "soft_loggamma", "att_logg", "att_w", "sig_m"]
SIG_WIDTH = 1.0          # the means' prior width, in the prior's deviations (decision)


def wt(C, l):
    return torch.stack([l[0] * C[0] + l[1] * C[1], l[1] * C[0] + l[2] * C[1]])


REL_TOP = 2000.0        # Hz: the bands counted by the relative loss end here (the reading: nothing ahead over 2 kHz)


def rel_weights(P, m_s, dev):
    """[3, F, N]: per octave band under REL_TOP, 1 / the recording's energy in the band over the stretch's frames
    (both channels), so the loss is 1/2 sum over bands of error / recording: bounded, the same scale at every cut."""
    bb = torch.as_tensor(st2.band_of_bins(), device=dev)
    fbin = (torch.arange(NM, device=dev) + 0.5) * SR / (2 * NM)
    Y2 = ((P.Y0.to(F64) * m_s[None, :, None]) ** 2).sum((0, 1))                 # [N]
    w = torch.zeros(NM, dtype=F64, device=dev)
    for b in range(int(bb.max()) + 1):
        sel = (bb == b) & (fbin < REL_TOP)
        if sel.any() and float(Y2[sel].sum()) > 0:
            w[sel] = 1.0 / float(Y2[sel].sum())
    l = (m_s[:, None] * w[None, :]).to(P.lw.dtype)
    return torch.stack([l, torch.zeros_like(l), l])


def masks(P, c_rel, Tw, dev):
    m_s = torch.zeros(P.F, dtype=F64, device=dev)
    m_s[c_rel // NM: Tw // NM - 1] = 1.0
    return P.fmask.clone(), m_s


def stretch_loss(loop, W, a, c_rel, Tw):
    """(l, n coefficients, error energy, recording energy) over the stretch's frames at the amplitudes a."""
    th, P = loop.th, W["P"]
    with torch.no_grad():
        P.apply(th, W["var"])
        _, m_s = masks(P, c_rel, Tw, loop.dev)
        lw_s = P.lw.detach() * m_s.to(P.lw.dtype)[None, :, None]
        P._add_extra = True
        try:
            r = P.Y0 - P.A(a)
        finally:
            P._add_extra = False
        l = 0.5 * float(torch.sum(r * wt(r, lw_s)).to(F64))
        mm = m_s.to(r.dtype)[None, :, None]
        return l, 2 * float(m_s.sum()) * NM, float(((r * mm) ** 2).sum().to(F64)), float(((P.Y0 * mm) ** 2).sum().to(F64))


def stretch_grads(loop, W, a, c_rel, Tw, names, tol=1e-4, maxiter=800, rel=False):
    """The stretch's loss and its exact gradient in theta's leaves `names` (the state solved under theta)."""
    th, P, var, dev = loop.th, W["P"], W["var"], loop.dev
    dot = lambda u, v: float(torch.real(torch.vdot(u, v)))
    with torch.no_grad():
        P.apply(th, var)
        m_p, m_s = masks(P, c_rel, Tw, dev)
        lw = P.lw.detach().clone()
        lw_s = rel_weights(P, m_s, dev) if rel else lw * m_s.to(lw.dtype)[None, :, None]
        lw_p = lw * m_p.to(lw.dtype)[None, :, None]
        P._add_extra = True
        try:
            r0 = P.Y0 - P.A(a)
        finally:
            P._add_extra = False
        C = wt(r0, lw_s)
        b_adj = P.At(C)
        P.lw = lw_p
        lam, info = sg.solve_graph(P, P.precond(b_adj), b_adj, tol=tol, maxiter=maxiter, alarm=10 ** 9)
        Al = P.A(lam)
        kap = dot(b_adj, lam) / float(torch.sum(C * Al).to(F64))          # At = kap x the adjoint of A
        mm = m_s.to(r0.dtype)[None, :, None]
        e_err, e_rec = float(((r0 * mm) ** 2).sum().to(F64)), float(((P.Y0 * mm) ** 2).sum().to(F64))
    tt = th.copy().requires_grad_(True)
    tt._pctx = th._pctx
    leaves = tt.leaves()
    P.apply(tt, var)
    P._add_extra = True
    try:
        r = P.Y0 - P.A(a)
    finally:
        P._add_extra = False
    l = 0.5 * torch.sum(r * wt(r, lw_s)).to(F64)
    S1 = l - torch.sum(Al * wt(r, lw_p)).to(F64)
    g1 = torch.autograd.grad(S1, [leaves[n] for n in names], allow_unused=True, retain_graph=True)
    del r, S1
    mu = ss.mean_amp(P, tt)
    S2 = -torch.sum(P.A(lam) * wt(r0, lw_p)).to(F64) - torch.real(torch.vdot(lam.to(mu.dtype), P.prior_apply(mu.to(lam.dtype)).to(mu.dtype))) / kap
    g2 = torch.autograd.grad(S2, [leaves[n] for n in names], allow_unused=True)
    g = {}
    for n, u, v in zip(names, g1, g2):
        if u is None and v is None:
            g[n] = None
        else:
            g[n] = (0 if u is None else u.detach()) + (0 if v is None else v.detach())
    with torch.no_grad():
        P.apply(th, var)
    return float(l), g, {"k_adj": info["iters"], "res_adj": info["resid"][-1], "kap": kap, "err": e_err, "rec": e_rec,
                         "n": 2 * float(m_s.sum()) * NM}


def cut_state(loop, src, w0, c, w1, cold=False, tol=None, maxiter=800):
    th, dev = loop.th, loop.dev
    Tw = w1 - w0
    try:
        W = sg.build_window(src, w0, w1, Tw, 0, (c - w0) // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
    except ValueError:                                   # no strike sounding in the window
        return None, None, None
    D = W["P"].D
    if D.S == 0 or not any((not W["cont"][s]) and D.on[s] < c - w0 for s in range(D.S)):
        sg.drop_window(W, th)
        return None, None, None
    S.setup_window(W, th, dev, cut=c - w0)
    keep = src.cache_a
    if cold:
        src.cache_a = {}
    a, info = loop.solve(W, tol=tol, maxiter=maxiter)
    src.cache_a = keep
    return W, a, info


def cmd_gradcheck(a):
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(a.out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "gradcheck.txt"))
    models, sources, th, rp, loop = S.setup(a, dev, log)
    src = sources[3]
    loop.use(src)
    c = q(190.0)
    w0, w1 = c - q(a.past), c + q(a.stretch) + 2 * NM
    Tw = w1 - w0

    def value():
        W, av, info = cut_state(loop, src, w0, c, w1, cold=True, tol=1e-6, maxiter=3000)
        l = stretch_loss(loop, W, av, c - w0, Tw)[0]
        sg.drop_window(W, th)
        return l, info["iters"]
    W, av, info = cut_state(loop, src, w0, c, w1, cold=True, tol=1e-6, maxiter=3000)
    t_ = time.perf_counter()
    l0, g, inf = stretch_grads(loop, W, av, c - w0, Tw, NAMES, tol=1e-6, maxiter=3000)
    log(f"== gradient check at piece 3, cut {c / SR:.2f} s: {W['P'].D.S} strikes; state {info['iters']} it; l {l0:.4f} over {inf['n']:.0f} coefficients; "
        f"adjoint {inf['k_adj']} it; At = {inf['kap']:.4f} x adjoint; the gradient {time.perf_counter() - t_:.1f} s; error {10 * np.log10(inf['err'] / inf['rec']):+.2f} dB ==")
    sg.drop_window(W, th)
    gen = torch.Generator(device=dev).manual_seed(5)
    for n, eps in (("decay", 2e-3), ("shift", 0.05), ("sig_m", 0.02), ("tune", 0.05), ("log_damp", 0.01), ("att_w", 0.02), ("att_logg", 0.02)):
        if g.get(n) is None:
            log(f"   {n}: no gradient")
            continue
        p0 = getattr(th, n).clone()
        d = torch.randn(p0.shape, generator=gen, device=dev, dtype=p0.dtype) * (g[n] != 0)
        pred = float((g[n] * d).sum())
        vals = []
        for sgn in (1, -1):
            setattr(th, n, p0 + sgn * eps * d)
            vals.append(value()[0])
        setattr(th, n, p0)
        fd = (vals[0] - vals[1]) / (2 * eps)
        log(f"   {n}: the gradient along a random direction {pred:+.5e}, by differences (eps {eps:g}) {fd:+.5e}; ratio {pred / fd if fd else float('nan'):.3f}; "
            f"l at +/- {vals[0]:.4f} {vals[1]:.4f} (second difference {vals[0] + vals[1] - 2 * l0:+.4f}); nonzero entries {int((g[n] != 0).sum())}")


def cmd_gradsnr(a):
    """Does the gradient point anywhere: the summed gradient of two independent sets of cuts, their cosine per name."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(a.out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "gradsnr.txt"))
    models, sources, th, rp, loop = S.setup(a, dev, log)
    rng = np.random.default_rng(a.seed)
    past, stretch = q(a.past), q(a.stretch)
    wsum = np.array([s_.T for s_ in sources], float)
    acc = [{}, {}]
    ls = []
    k = 0
    plant = {}
    if a.plant_shift:
        d = a.plant_shift * torch.sign(torch.randn(th.shift.shape, generator=torch.Generator().manual_seed(3), dtype=F64)).to(dev)
        th.shift = th.shift + d
        plant["shift"] = d
        log(f"   planted: every (key, partial)'s frequency moved by +/- {a.plant_shift} c (random signs)")
    if a.plant_sig:
        plant["sig_m"] = -th.sig_m.clone()
        th.sig_m = torch.zeros_like(th.sig_m)
        log("   planted: the means set to zero")
    log(f"== the gradient's agreement: {a.ncuts} cuts in two sets, past {a.past} s, stretch {a.stretch} s, " + ("the all-at-once likelihood of the whole window (the reference)" if a.mode == "full" else f"stretch-ahead, loss {'relative per band under 2 kHz' if a.rel else 'the model variance'}") + " ==")
    while k < a.ncuts:
        pi = int(rng.choice(len(sources), p=wsum / wsum.sum()))
        src = sources[pi]
        loop.use(src)
        c = int(rng.integers(q(2.0) // NM, (src.T - stretch - 3 * NM) // NM)) * NM
        w0, w1 = max(c - past, 0), c + stretch + 2 * NM
        gc.collect(); torch.cuda.empty_cache()
        if a.mode == "full":
            # the reference: the same window, the past and the stretch both counted, every strike solved from all of
            # it; the gradient of the window's likelihood at the solved amplitudes (the envelope theorem), as loss
            Tw_ = w1 - w0
            W = sg.build_window(src, w0, w1, Tw_, 0, Tw_ // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
            if W["P"].D.S == 0:
                sg.drop_window(W, th)
                continue
            sg.window_setup(W, th, dev)
            keep, src.cache_a = src.cache_a, {}
            av, info = loop.solve(W, maxiter=800)
            src.cache_a = keep
            Lw, gl = loop.grads(W, av, NAMES)
            l, g = -Lw / sg.ncoef(W["P"]), {n: (None if v is None else -v) for n, v in gl.items()}
        else:
            W, av, info = cut_state(loop, src, w0, c, w1, cold=True)
            if W is None:
                continue
            l, g, inf = stretch_grads(loop, W, av, c - w0, w1 - w0, NAMES, rel=bool(a.rel))
        sg.drop_window(W, th)
        ls.append(l)
        for n, v in g.items():
            if v is not None and bool(torch.isfinite(v).all()):
                acc[k % 2][n] = acc[k % 2].get(n, 0) + v
        k += 1
    log(f"   the loss per cut: median {np.median(ls):.3f}, 10-90 % {np.percentile(ls, 10):.3f} to {np.percentile(ls, 90):.3f}, max {np.max(ls):.3f}")
    for n in NAMES:
        if n not in acc[0] or n not in acc[1]:
            continue
        u, v = acc[0][n].flatten(), acc[1][n].flatten()
        both = (u != 0) & (v != 0)
        cos = float((u * v).sum() / (u.norm() * v.norm() + 1e-300))
        sgn = float((torch.sign(u[both]) == torch.sign(v[both])).double().mean()) if both.any() else float("nan")
        if n in plant:
            gsum, d = (u + v), plant[n].flatten()
            m_ = (gsum != 0) & (d != 0)
            log(f"   {n}: the summed gradient against the planted change: cosine {float((gsum[m_] * d[m_]).sum() / (gsum[m_].norm() * d[m_].norm() + 1e-300)):+.3f}, "
                f"the gradient's sign the planted change's (descent goes back) in {100 * float((torch.sign(gsum[m_]) == torch.sign(d[m_])).double().mean()):.0f} % of the {int(m_.sum())} entries with a gradient (of {d.numel()} planted)")
        log(f"   {n:>14}: cosine of the two sets' summed gradients {cos:+.3f}; entries with a gradient in both {int(both.sum())}, the same sign in {100 * sgn:.0f} %; "
            f"norms {float(u.norm()):.3e} {float(v.norm()):.3e}")


# ---------------------------------------------------------------- the held-out piece and the evaluation

def held_src(a, dev, log):
    ns = argparse.Namespace(out=a.out)
    models, src, th_h, rp_h, loop_h = SH.held_loop(ns, dev, log, S.FIT, 0.0)
    Hs = torch.load("runs/two_stage/rungH/held.pt", weights_only=False)
    src.pp = {n: v.to(dev) for n, v in Hs["pp"].items()}
    src.notes = Hs["notes"].copy()
    src.midi = Hs["midi"].copy()
    src.ends = effective_ends(src.notes, np.asarray(src.z.get("sustain_t", np.zeros(0)), float), np.asarray(src.z.get("sustain_v", np.zeros(0)), float))
    loop_h.use(src)
    sg.refresh_reference(src, th_h, models, rp_h, dev)
    del loop_h, th_h, rp_h
    gc.collect(); torch.cuda.empty_cache()
    return src


def eval_cuts(loop, cuts, past, label, log):
    """Fixed cuts, cold solves: the error over the recording (dB, pooled) at 0-1 s ahead, carried alone and with the
    model's strikes and attacks; under 2 kHz and all."""
    th, dev = loop.th, loop.dev
    acc = np.zeros((2, 3))                               # [band (under 2 kHz, all), (rec, carry, full)]
    acc2 = np.zeros((2, 3))                              # the same at 100-200 ms
    its = []
    for src, c in cuts:
        loop.use(src)
        w0, w1 = max(c - q(past), 0), c + q(1.0) + 2 * NM
        try:
            W, av, info, fut = S.cut_solve(loop, src, w0, c, w1, cold=True, maxiter=1500)
        except ValueError:                               # no strike sounding in the window: the cut is left out
            continue
        P = W["P"]
        Tw = w1 - w0
        with torch.no_grad():
            sg.apply(P, th, W["var"])
            zero = torch.zeros_like(av)
            carry = S.render(P, torch.where(fut, zero, av), Tw)
            full = S.render(P, av, Tw, extra=True)
        y = torch.as_tensor(src.y[:, w0:w1], dtype=F64, device=dev)
        i0 = c - w0
        f = torch.fft.rfftfreq(Tw, 1.0 / SR).to(dev)
        for j, sgl in enumerate((y, y - carry, y - full)):
            X = torch.fft.rfft(sgl)
            for b, hi in enumerate((2000.0, 1e9)):
                x = torch.fft.irfft(X * (f < hi), Tw) ** 2
                acc[b, j] += float(x[:, i0:i0 + SR].sum())
                acc2[b, j] += float(x[:, i0 + SR // 10:i0 + SR // 5].sum())
        its.append(info["iters"])
        sg.drop_window(W, th)
        del W, P, av, carry, full
        gc.collect(); torch.cuda.empty_cache()
    d = lambda A, b, j: 10 * np.log10(A[b, j] / A[b, 0])
    log(f"   eval {label} (n {len(its)} cuts, solves median {np.median(its):.0f} it): 0-1 s ahead, error over the recording: carried {d(acc, 1, 1):+.2f} dB, "
        f"with strikes and attacks {d(acc, 1, 2):+.2f} dB (under 2 kHz {d(acc, 0, 1):+.2f} / {d(acc, 0, 2):+.2f}); at 100-200 ms {d(acc2, 1, 1):+.2f} / {d(acc2, 1, 2):+.2f} "
        f"(under 2 kHz {d(acc2, 0, 1):+.2f} / {d(acc2, 0, 2):+.2f})")
    return d(acc, 1, 2), d(acc, 0, 2)


def cmd_train(a):
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(a.out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "log.txt"))
    models, sources, th, rp, loop = S.setup(a, dev, log)
    names = [n for n in NAMES if n in a.names.split(",")] if a.names else list(NAMES)
    lr = dict(loop.lr)
    lr.update({"tune": a.lr_f, "shift": a.lr_f, "att_w": 0.02, "sig_m": a.lr_sig, "log_psi": lr.get("log_psi", 0.005)})
    lr = {n: v * a.lr_scale for n, v in lr.items()}
    opt = SH.AdamG(lr)
    opt.loop = loop
    step0, hist, best = 0, [], None
    ck = os.path.join(a.out, "ckpt.pt")
    if a.resume and os.path.exists(ck):
        Sx = torch.load(ck, weights_only=False)
        loop.load_state(Sx["state"])
        L.load_refs(sources, os.path.join(os.path.dirname(S.FIT), "refs.pt"))
        opt.m, opt.v, opt.t = Sx["opt"]
        step0, hist, best = Sx["step"], Sx["hist"], Sx["best"]
        log(f"   resumed at step {step0}")
    src_h = held_src(a, dev, log)
    rng = np.random.default_rng(a.seed + step0)
    past, stretch = q(a.past), q(a.stretch)
    ev_train = [(s, q(f * s.T / SR)) for s in sources for f in (0.2, 0.35, 0.5, 0.65, 0.8)]
    ev_sel = [(src_h, q(t)) for t in np.linspace(12, 58, 10)]
    ev_held = [(src_h, q(t)) for t in np.linspace(66, 145, 16)]
    log(f"== stretch-ahead training from {S.FIT}: {len(sources)} pieces, {sum(s.T for s in sources) / SR / 60:.1f} min; past {a.past:.1f} s, stretch "
        f"{a.stretch:.1f} s; trained: {names}; rates x{a.lr_scale:g} (frequencies {a.lr_f}, means {a.lr_sig}); budget {a.minutes:.0f} min; watch: the "
        f"stretch's error (dB re the recording) at fixed cuts on the training pieces and on the held-out piece; stop: the budget, or the held-out "
        f"selection cuts 0.3 dB over their best at three evaluations in a row (the best kept as best.pt) ==")

    def evaluate(tag):
        nonlocal best
        eval_cuts(loop, ev_train, a.past, f"{tag} training", log)
        sel = eval_cuts(loop, ev_sel, a.past, f"{tag} held-out 12-58 s (selection)", log)[0]
        eval_cuts(loop, ev_held, a.past, f"{tag} held-out 66-145 s", log)
        if best is None or sel < best[0]:
            best = (sel, loop.step_n)
            loop.save("best.pt")
        return sel
    loop.step_n = step0
    worse = 0
    if step0 == 0:
        evaluate("step 0")
    t_start = time.perf_counter()
    t_ck = t_start
    wsum = np.array([s.T for s in sources], float)
    n_total = float(wsum.sum())
    run = []
    bacc, bn = {}, 0
    log(f"   the priors' weight {a.prior:g}")
    log(f"   one update per {a.batch} cuts (their gradients summed); the loss: {'per octave band under 2 kHz, error over the recording (bounded)' if a.rel else 'the model variance weights'}")
    while (time.perf_counter() - t_start) / 60 < a.minutes:
        t_ = time.perf_counter()
        pi = int(rng.choice(len(sources), p=wsum / wsum.sum()))
        src = sources[pi]
        loop.use(src)
        c = int(rng.integers(q(2.0) // NM, (src.T - stretch - 3 * NM) // NM)) * NM
        w0, w1 = max(c - past, 0), c + stretch + 2 * NM
        Tw = w1 - w0
        gc.collect(); torch.cuda.empty_cache()
        W, av, info = cut_state(loop, src, w0, c, w1)
        if W is None:
            continue
        try:
            l, g, inf = stretch_grads(loop, W, av, c - w0, Tw, names, rel=bool(a.rel))
        except torch.OutOfMemoryError:
            log(f"   step skipped (memory): piece {pi} cut {c / SR:.1f} s, {W['P'].D.S} strikes")
            sg.drop_window(W, th)
            del W, av
            continue
        share = (inf["n"] / 2) / n_total
        tt, lp = loop.prior_parts(share, 0.0)
        tl = tt.leaves()
        pn = [n for n in names if n in tl]
        gp = dict(zip(pn, torch.autograd.grad(lp, [tl[n] for n in pn], allow_unused=True)))
        up = {}
        for n in names:
            if g.get(n) is None:
                continue
            v = -g[n]
            if gp.get(n) is not None:
                v = v + a.prior * gp[n].detach()
            if n == "sig_m":
                v = v - a.prior * share * th.sig_m / SIG_WIDTH ** 2
            up[n] = v
        bad = [n for n, v in up.items() if not bool(torch.isfinite(v).all())]
        if bad or not math.isfinite(l):
            log(f"   step skipped (not finite: {bad}): piece {pi} cut {c / SR:.1f} s")
        else:
            for n, v in up.items():
                bacc[n] = bacc.get(n, 0) + v
            bn += 1
            if bn >= a.batch:
                with torch.no_grad():
                    opt.step({n: getattr(th, n) for n in type(th).KINDS}, bacc)
                    th.damp_logw.clamp_(min=math.log(0.5))
                bacc, bn = {}, 0
            loop.cache(W, av)
        D = W["P"].D
        sg.drop_window(W, th)
        del W, av, g
        loop.step_n += 1
        rec = {"step": loop.step_n, "piece": pi, "c": c / SR, "strikes": int(D.S), "k": info["iters"], "res": info["resid"][-1], "k_adj": inf["k_adj"],
               "res_adj": inf["res_adj"], "l": l / inf["n"], "db": 10 * np.log10(inf["err"] / max(inf["rec"], 1e-30)), "sec": time.perf_counter() - t_}
        hist.append(rec)
        run.append(rec)
        log(f"   {rec['step']:5d} p{pi} {rec['c']:6.1f} s {rec['strikes']:3d} strikes; state {rec['k']:3d} it {rec['res']:.0e}; adjoint {rec['k_adj']:3d} it "
            f"{rec['res_adj']:.0e}; l/n {rec['l']:8.4f}; error {rec['db']:+6.2f} dB; {rec['sec']:.1f} s")
        if loop.step_n % a.ref_every == 0:
            j = (loop.step_n // a.ref_every) % len(sources)
            t2 = time.perf_counter()
            loop.use(sources[j])
            sg.refresh_reference(sources[j], th, models, rp, dev, want_E=True, want_blocks=True)
            log(f"      piece {j}'s references refreshed: {time.perf_counter() - t2:.0f} s")
        if loop.step_n % a.eval_every == 0:
            r = run[-a.eval_every:]
            log(f"   steps {r[0]['step']}-{r[-1]['step']}: the stretches' error, mean {np.mean([x['db'] for x in r]):+.2f} dB; l/n mean {np.mean([x['l'] for x in r]):.4f}; "
                f"state {np.median([x['k'] for x in r]):.0f} it, adjoint {np.median([x['k_adj'] for x in r]):.0f} it; {np.mean([x['sec'] for x in r]):.1f} s a step; "
                f"moved from the start: " + SH.L.report_1c(th).replace("from the truth", "from the scaffold")[:400])
            log("      " + loop.sig_line())
            sel = evaluate(f"step {loop.step_n}")
            worse = worse + 1 if sel > best[0] + 0.3 else 0
            if worse >= 3:
                log(f"   stop: the held-out selection cuts {sel:+.2f} dB against the best {best[0]:+.2f} (step {best[1]}) at three evaluations in a row")
                break
        if time.perf_counter() - t_ck > 600 or loop.step_n % a.eval_every == 0:
            torch.save({"state": loop.state(), "opt": (opt.m, opt.v, opt.t), "step": loop.step_n, "hist": hist, "best": best}, ck)
            t_ck = time.perf_counter()
    torch.save({"state": loop.state(), "opt": (opt.m, opt.v, opt.t), "step": loop.step_n, "hist": hist, "best": best}, ck)
    loop.save("fit.pt")
    L.save_refs(sources, os.path.join(a.out, "refs.pt"))
    log(f"   ended at step {loop.step_n} after {(time.perf_counter() - t_start) / 60:.0f} min; the best held-out selection {best[0]:+.2f} dB at step {best[1]} "
        f"(best.pt); fit.pt is the last step's")


RING = ["tune", "inharm", "shift", "decay", "log_damp", "damp_c0", "damp_logw", "damp_delay", "damp_level", "log_phi", "log_psi"]
STRIKE = ["soft_loggamma", "att_logg", "att_w", "sig_m"]


def cmd_split(a):
    """Which numbers carry a trained fit's gain: the fixed evaluation cuts under the start, the trained ring numbers
    with the start's strikes, the start's ring with the trained strikes, and the trained fit."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(a.out, "split_log.txt"))
    models, sources, th, rp, loop = S.setup(a, dev, log)
    src_h = held_src(a, dev, log)
    T1 = torch.load(a.fit, weights_only=False)["theta"]
    T0 = {n: getattr(th, n).clone() for n in RING + STRIKE}
    ev_train = [(s_, q(f * s_.T / SR)) for s_ in sources for f in (0.2, 0.35, 0.5, 0.65, 0.8)]
    ev_sel = [(src_h, q(t)) for t in np.linspace(12, 58, 10)]
    ev_held = [(src_h, q(t)) for t in np.linspace(66, 145, 16)]
    log(f"== the split of {a.fit}: ring = {RING}; strikes = {STRIKE}; past {a.past} s ==")
    for label, ring, strike in (("the start", 0, 0), ("(a) trained ring, the start's strikes", 1, 0), ("(b) the start's ring, trained strikes", 0, 1), ("trained", 1, 1)):
        for n in RING:
            setattr(th, n, (T1[n].to(dev) if ring else T0[n]).clone())
        for n in STRIKE:
            setattr(th, n, (T1[n].to(dev) if strike else T0[n]).clone())
        eval_cuts(loop, ev_train, a.past, f"{label}: training", log)
        eval_cuts(loop, ev_sel, a.past, f"{label}: held-out 12-58 s", log)
        eval_cuts(loop, ev_held, a.past, f"{label}: held-out 66-145 s", log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default="scratch/shoot/gradcheck")
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--past", type=float, default=8.0)
    ap.add_argument("--stretch", type=float, default=1.5)
    ap.add_argument("--minutes", type=float, default=240.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--names", default="")
    ap.add_argument("--lr_f", type=float, default=0.02)
    ap.add_argument("--lr_sig", type=float, default=0.02)
    ap.add_argument("--lr_scale", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--ref_every", type=int, default=150)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rel", type=int, default=1)
    ap.add_argument("--ncuts", type=int, default=80)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--plant_shift", type=float, default=0.0)
    ap.add_argument("--plant_sig", type=int, default=0)
    ap.add_argument("--mode", default="ahead")
    ap.add_argument("--fit", default="")
    ap.add_argument("--prior", type=float, default=1.0, help="the priors' weight (they are in the likelihood's units: 0 with the bounded loss)")
    a = ap.parse_args()
    {"gradcheck": cmd_gradcheck, "train": cmd_train, "gradsnr": cmd_gradsnr, "split": cmd_split}[a.cmd](a)


if __name__ == "__main__":
    main()

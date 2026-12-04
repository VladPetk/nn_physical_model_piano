"""Rung A's checks before any training (the second night's brief), on known answers; output in runs/two_stage/loop/.

  precond  the first night's 4 s case (stage2_rung1.cmd_b: piece P142 from 73 s, the planted path, band weights):
           iterations to a relative residual of 1e-4 with the strikes' blocks as the preconditioner and without
           (identity), float32 and float64; then the same on a training window of rung 6's piece 1
  lead     the lead's exactness: log p(y_lead) on the small lead piece against the full window with only the lead's
           frames counted (the same frames; must agree to the solve's precision), float64
  grad     the gradient of the shared numbers from segments tiling a 1-minute case against the whole minute's
           (criterion, the brief's: cosine over 0.99 per kind; the path's reported)
  time     one step timed on a 30 s segment (target under 2 s; over 5 s: find where the time goes)
"""
import os, sys, time, math, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc, stage2_rows as rw, stage2_seg as sg
import stage2_rung6 as r6
import stage2_rung1 as r1
import stage2_loop as L

OUT = "runs/two_stage/loop"
SR, NM, F64 = st2.SR, st2.NM, torch.float64


def fitted_theta(models, damp, dev, piece=0):
    """The first night's rung 6 numbers (runs/two_stage/rung6/fit.pt), the path a unit impulse: a realistic state."""
    allk = r6.AllKeys(models)
    h0 = np.zeros((2, 8, r6.HL)); h0[:, :, 0] = 1.0
    th = sc.CtxTheta(allk, h0, dev, damp0=damp)
    rp = rw.RowParams(dev)
    fit = torch.load("runs/two_stage/rung6/fit.pt", weights_only=False)
    for n, v in fit["theta"].items():
        setattr(th, n, v.to(dev))
    for n, v in fit["rows"].items():
        rp._set(n, v.to(dev))
    th.log_noise = fit["pieces"][piece]["log_noise"].to(dev)
    th.gain = fit["pieces"][piece]["gain"].to(dev)
    return th, rp


def ref_cached(src, th, models, rp, dev):
    """The first night's numbers' reference of rung 6's piece 1, kept in scratch (the checks share it)."""
    path = "scratch/stage2b/ref_piece0.pt"
    if os.path.exists(path):
        R = torch.load(path, weights_only=False)
        src.E, src.blocks = R["E"], R["blocks"]
        return
    sg.refresh_reference(src, th, models, rp, dev, want_E=True, want_blocks=True)
    torch.save({"E": src.E, "blocks": src.blocks}, path)


def cmd_precond(a):
    log = L.logger(os.path.join(OUT, "check_log.txt"))
    log("== rung A check: the strikes' blocks as the solve's preconditioner, iterations to 1e-4 ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = r1.load_bank()
    notes, ends, y, T = r1.load_piece(r1.P142, 73.0, 4.0)
    D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
    for dt in (torch.float64, torch.float32):
        P = st2.Piece(D, y, r1.planted(), np.ones((1, 1)), dev, dt)
        P.set_weights(r1.band_weights(P))
        P.build_blocks()
        a1, i1 = P.solve(tol=1e-4, maxiter=3000)
        Pi = st2.Piece(D, y, r1.planted(), np.ones((1, 1)), dev, dt)
        Pi.set_weights(r1.band_weights(Pi))
        Pi.precond = lambda r: r.clone()
        b0 = Pi.rhs()
        a0, i0 = Pi.solve(x0=torch.zeros_like(b0), tol=1e-4, maxiter=3000, b=b0)       # from zero (precond(b) = b would start far off)
        dev_ = float(torch.linalg.norm(a1 - a0) / torch.linalg.norm(a1))
        log(f"   the 4 s case ({D.S} strikes, {D.N} columns), {str(dt)[6:]}: with the blocks {i1['iters']} iterations to "
            f"{i1['resid'][-1]:.1e}; without (identity) {i0['iters']} to {i0['resid'][-1]:.1e} (cap 3000); the two solutions "
            f"differ by {dev_:.1e}")
    # a training window under the predicted variance (rung 6 piece 1, the first night's fitted numbers)
    th, rp = fitted_theta(models, damp, dev)
    src = L.sources_1a()[0]
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    ref_cached(src, th, models, rp, dev)
    w0 = 60 * SR // NM * NM
    w1 = w0 + L.LEAD + 30 * SR // NM * NM
    W = sg.build_window(src, w0, w1, w1 - w0, 0, (w1 - w0) // NM - 1, th, models, rp, dev)
    sg.window_setup(W, th, dev)
    P = W["P"]
    with torch.no_grad():
        sg.apply(P, th, W["var"])
        b = P.rhs()
        a1, i1 = P.solve(tol=1e-4, maxiter=1000, b=b)
        fresh = sg.probe_merged(P, W["var"], want_E=False, want_blocks=True)[0]
        P.blocks = {s: v.to(dev) for s, v in fresh.items()}
        P.precond_setup()
        a2, i2 = P.solve(tol=1e-4, maxiter=1000, b=b)
        pc = P.precond
        P.precond = lambda r: r.clone()
        a0, i0 = P.solve(x0=torch.zeros_like(b), tol=1e-4, maxiter=1000, b=b)
        P.precond = pc
    log(f"   a training window (rung 6 piece 1, {(w1 - w0) / SR:.0f} s, {P.D.S} strikes, the first night's numbers, the predicted "
        f"variance), float32: with the whole piece's blocks {i1['iters']} iterations to {i1['resid'][-1]:.1e}; with the "
        f"window's own blocks {i2['iters']}; without {i0['iters']} to {i0['resid'][-1]:.1e} (cap 1000)")


def cmd_lead_time(a):
    cmd_lead(a)
    cmd_time(a)


def cmd_prof_build(a):
    """Where a window's build goes (CPU)."""
    import cProfile, pstats
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = r1.load_bank()
    th, rp = fitted_theta(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    src = L.sources_1a()[0]
    w0 = int(140.0 * SR) // NM * NM
    w1 = w0 + L.LEAD + int(a.seg * SR) // NM * NM
    sg.build_window(src, w0, w1, w1 - w0, 0, (w1 - w0) // NM - 1, th, models, rp, dev)
    pr = cProfile.Profile(); pr.enable()
    W = sg.build_window(src, w0, w1, w1 - w0, 0, (w1 - w0) // NM - 1, th, models, rp, dev)
    torch.cuda.synchronize(); pr.disable()
    pstats.Stats(pr).sort_stats("cumtime").print_stats(25)


def cmd_lead(a):
    log = L.logger(os.path.join(OUT, "check_log.txt"))
    log("== rung A check: the lead's exactness (log p(y_lead) two ways, float64) ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = r1.load_bank()
    th, rp = fitted_theta(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    src = L.sources_1a()[0]
    ref_cached(src, th, models, rp, dev)
    for w0s in (60.0, 140.0):
        w0 = int(w0s * SR) // NM * NM
        t0 = w0 + L.LEAD
        w1 = t0 + 10 * SR // NM * NM
        lead = (t0 - w0) // NM
        out = {}
        for name, (T_, se, hi) in {"full window, lead frames": (w1 - w0, w1 - w0, lead),
                                   "lead piece": (t0 - w0 + 2 * NM, t0 - w0 + 2 * NM, lead)}.items():
            W = sg.build_window(src, w0, w0 + T_, se, 0, hi, th, models, rp, dev, torch.float64)
            sg.window_setup(W, th, dev)
            P = W["P"]
            with torch.no_grad():
                sg.apply(P, th, W["var"])
                a, info = P.solve(tol=1e-11, maxiter=3000)
            tt = th.copy().requires_grad_(True)
            tt._pctx = th._pctx
            parts = sg.wparts(P, a, tt, W["var"])
            tot = sum(parts.values())
            names = ["tune", "decay", "h", "log_kappa", "log_noise", "att_logg", "log_damp"]
            g = torch.autograd.grad(tot, [tt.leaves()[n] for n in names], allow_unused=True)
            out[name] = ({k: float(v) for k, v in parts.items()}, dict(zip(names, g)), P.D.S, info)
            sg.drop_window(W, th)
        (pa, ga, sa, ia), (pb, gb, sb, ib) = out.values()
        tot_a, tot_b = sum(pa.values()), sum(pb.values())
        log(f"   window from {w0 / SR:.1f} s, lead {lead} hops: strikes {sa} (full) / {sb} (lead piece); solves {ia['iters']} / "
            f"{ib['iters']} iterations to {ia['resid'][-1]:.0e} / {ib['resid'][-1]:.0e}")
        log("      parts (nats), full window's lead frames | lead piece: " + "; ".join(f"{k} {pa[k]:.6e} | {pb[k]:.6e}" for k in pa))
        log(f"      total {tot_a:.9e} | {tot_b:.9e}: relative difference {abs(tot_a - tot_b) / abs(tot_a):.1e}")
        log("      gradients, relative difference: " + ", ".join(
            f"{n} {float(torch.linalg.norm(ga[n] - gb[n]) / torch.linalg.norm(ga[n])):.1e}" for n in ga if ga[n] is not None))


def cmd_grad(a):
    log = L.logger(os.path.join(OUT, "check_log.txt"))
    log("== rung A check: segments tiling a minute against the whole minute (the data terms' gradients) ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = r1.load_bank()
    th, rp = fitted_theta(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    full_src = L.sources_1a()[a.piece]
    off = int(a.start * SR) // NM * NM
    Tm = int(60 * SR) // NM * NM
    # the minute as a piece of its own: the audio from off, the notes shifted (the earlier notes kept, as context)
    notes = full_src.notes.copy(); notes[:, 1:3] -= off / SR
    keep = notes[:, 1] < Tm / SR
    src = sg.Source("minute", full_src.y[:, off:off + Tm], notes[keep], sg.shift_z(full_src.z, off / SR))
    # the minute's earlier notes (before off) have no strikes in the windows; the same in both decompositions
    sg.refresh_reference(src, th, models, rp, dev, want_E=True, want_blocks=True)
    names = ["tune", "inharm", "shift", "decay", "att_logg", "log_damp", "damp_c0", "damp_logw", "damp_delay", "damp_level",
             "log_phi", "soft_loggamma", "ev_w", "ev_logvar", "log_kappa", "log_noise", "gain", "pitch", "h",
             "open_law", "contact_law", "halo_law", "adm_log_fm", "adm_log_eta", "adm_c", "adm_s"]
    lp = L.Loop([src], th, rp, models, dev, log, OUT)
    def wgrad(W, tol):
        sg.window_setup(W, th, dev)
        a_, info = lp.solve(W, tol=tol, maxiter=2000)
        v, g = lp.grads(W, a_, names)
        return v, g, info
    t = time.perf_counter()
    Ff = src.T // NM + 1
    Wh = sg.build_window(src, 0, src.T, src.T, 0, Ff - 2, th, models, rp, dev)
    v_whole, g_whole, iw = wgrad(Wh, a.tol)
    sg.drop_window(Wh, th)
    log(f"   the minute from {a.start:.0f} s of {src.pid if src.pid != 'minute' else full_src.pid[-24:]}: whole {iw['iters']} iterations "
        f"({time.perf_counter() - t:.0f} s)")
    g_seg = {n: None for n in names}
    v_seg = 0.0
    bounds = [0, 20 * SR // NM * NM, 40 * SR // NM * NM, src.T]
    for i in range(3):
        t0 = bounds[i]
        w1 = bounds[i + 1] + (2 * NM if i < 2 else 0)
        w0 = max(t0 - L.LEAD, 0)
        full, lead = lp.build_pair(src, w0, t0, w1)
        vf, gf, inf = wgrad(full, a.tol)
        v_seg += vf
        for n in names:
            if gf[n] is not None:
                g_seg[n] = gf[n] if g_seg[n] is None else g_seg[n] + gf[n]
        msg = f"      segment {i}: [{t0 / SR:.2f}, {w1 / SR:.2f}) s, lead from {w0 / SR:.2f} s; window {inf['iters']} iterations"
        sg.drop_window(full, th)
        if lead is not None:
            vl, gl, inl = wgrad(lead, a.tol)
            v_seg -= vl
            for n in names:
                if gl[n] is not None:
                    g_seg[n] = -gl[n] if g_seg[n] is None else g_seg[n] - gl[n]
            msg += f"; lead {inl['iters']}"
            sg.drop_window(lead, th)
        log(msg)
    log(f"   the objective: whole {v_whole:.6e} nats, the segments' sum {v_seg:.6e} (difference {v_seg - v_whole:+.3e}, "
        f"{(v_seg - v_whole) / abs(v_whole):+.1e} relative)")
    rows = []
    for n in names:
        a_, b_ = g_whole[n], g_seg[n]
        if a_ is None or b_ is None:
            rows.append(f"{n}: none")
            continue
        a_, b_ = a_.flatten().to(F64), b_.flatten().to(F64)
        na = float(torch.linalg.norm(a_))
        if na == 0:
            rows.append(f"{n}: zero")
            continue
        cos = float(a_ @ b_ / (na * torch.linalg.norm(b_)))
        rel = float(torch.linalg.norm(a_ - b_) / na)
        rows.append(f"{n}: cos {cos:.4f}, rel {rel:.1e}" + ("" if cos > 0.99 else " MISS"))
    log("   per kind (criterion cos > 0.99): " + "; ".join(rows))
    gh_w, gh_s = g_whole["h"], g_seg["h"]
    log("   the path's gradient by part: direct " +
        f"cos {float((gh_w[..., :st2.DIRECT] * gh_s[..., :st2.DIRECT]).sum() / (torch.linalg.norm(gh_w[..., :st2.DIRECT]) * torch.linalg.norm(gh_s[..., :st2.DIRECT]))):.4f}, tail " +
        f"cos {float((gh_w[..., st2.DIRECT:] * gh_s[..., st2.DIRECT:]).sum() / (torch.linalg.norm(gh_w[..., st2.DIRECT:]) * torch.linalg.norm(gh_s[..., st2.DIRECT:]))):.4f}")


def cmd_ramp(a):
    """The onset rise in CtxStrikes (RISE_N): the adjoint, and columns() against synth, on a window, float64."""
    log = L.logger(os.path.join(OUT, "check_log.txt"))
    log("== rung A/B check: the onset rise in stage 2's strike columns (float64) ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = r1.load_bank()
    th, rp = fitted_theta(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    src = L.sources_1a()[0]
    for n in (0, 24):
        sc.CtxStrikes.RISE_N = n
        w0 = 60 * SR // NM * NM
        w1 = w0 + 8 * SR // NM * NM
        W = sg.build_window(src, w0, w1, w1 - w0, 0, (w1 - w0) // NM - 1, th, models, rp, dev, torch.float64)
        P = W["P"]
        with torch.no_grad():
            sg.apply(P, th, W["var"])
            st = P.st
            g = torch.Generator(device=dev).manual_seed(1)
            av = torch.complex(torch.randn(P.D.N, generator=g, device=dev, dtype=F64), torch.randn(P.D.N, generator=g, device=dev, dtype=F64))
            G = torch.randn(st2.NREG, P.T, generator=g, device=dev, dtype=F64)
            lhs = float(torch.sum(st.synth(av) * G))
            rhs = float(torch.real(torch.vdot(av, st.analyse(G))))
            errs = []
            for s_ in range(0, P.D.S, max(1, P.D.S // 6)):
                cols = st.columns(s_)
                e = torch.zeros(P.D.N, dtype=av.dtype, device=dev)
                sl = slice(int(P.D.off[s_]), int(P.D.off[s_ + 1]))
                e[sl] = av[sl]
                x = st.synth(e)[int(st.reg[s_])]
                on = int(P.D.on[s_])
                ref = torch.real((cols * av[sl][:, None]).sum(0))
                n_ = min(ref.shape[0], P.T - on)
                errs.append(float(torch.linalg.norm(x[on:on + n_] - ref[:n_]) / torch.linalg.norm(ref[:n_])))
            first = float(torch.abs(st.synth(av)[:, :]).max())
        log(f"   RISE_N {n}: adjoint <synth a, g> against <a, analyse g>: relative {abs(lhs - rhs) / abs(lhs):.1e}; columns() against "
            f"synth, {len(errs)} strikes: max relative {max(errs):.1e}")
        if n:
            s_ = 0
            cols = st.columns(s_)
            w = cols[:, :30].abs() / cols[:, 30:31].abs().clamp(min=1e-300)
            log(f"      strike 0's columns over its first 30 samples, |col| relative to sample 30 (mode 0): " +
                " ".join(f"{float(v):.2f}" for v in w[0, :30:3]))
        sg.drop_window(W, th)
    sc.CtxStrikes.RISE_N = 0


def cmd_time(a):
    """One step timed on a 30 s segment of rung 6's piece 1 (the first night's numbers; its reference probed first)."""
    log = L.logger(os.path.join(OUT, "check_log.txt"))
    log(f"== rung A check: one step timed (segment {a.seg:.0f} s, lead 3 s, rung 6 piece 1) ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = r1.load_bank()
    th, rp = fitted_theta(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    srcs = L.sources_1a()
    src = srcs[0]
    lp = L.Loop(srcs, th, rp, models, dev, log, OUT)
    lp.profile = True
    src.pp["log_noise"], src.pp["gain"] = th.log_noise, th.gain
    ref_cached(src, th, models, rp, dev)
    for i, w0s in enumerate((60.0, 100.0, 140.0, 60.0, 100.0, 140.0)):
        w0 = int(w0s * SR) // NM * NM
        t0 = w0 + L.LEAD
        w1 = t0 + int(a.seg * SR) // NM * NM
        torch.cuda.synchronize(); tb = time.perf_counter()
        pair = lp.build_pair(src, w0, t0, w1)
        tb = time.perf_counter() - tb
        rec = lp.step(pair=((src, w0, t0, w1), pair))
        log(f"   step {i + 1} at {w0s:.0f} s: {rec['strikes']} strikes; build {tb:.2f} s (on the side in training); solve {rec['k']} "
            f"iterations to {rec['res']:.0e}, lead {rec['k_lead']}; solves, gradients and updates {rec['sec']:.2f} s "
            f"(of which the two solves and gradients {rec['t_grad']:.2f}); {rec['bits']:+.3f} bits/sample; path step {rec['path_step']:.1e}")
        log("      phases (s): " + ", ".join(f"{k} {v:.2f}" for k, v in rec["phases"].items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--piece", type=int, default=0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--seg", type=float, default=30.0)
    a = ap.parse_args()
    {"precond": cmd_precond, "lead": cmd_lead, "grad": cmd_grad, "ramp": cmd_ramp, "time": cmd_time, "lead_time": cmd_lead_time, "prof_build": cmd_prof_build}[a.cmd](a)

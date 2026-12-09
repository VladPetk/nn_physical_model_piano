"""Stretch-ahead ("event by event") on rung H's model and pieces (the owner's go, 2026-12-08).

The state at a cut c is one complex amplitude per mode for every strike sounding before c, read by Stage 2's solve with
only the frames lying wholly before c counted (pianonn/stage2_seg.build_window's frame mask). The strikes after c are
in the design too: with no data their solved amplitudes are the prior's mean (rung H's mean per key-partial and
velocity bin), so the model's operator applied to the solved amplitudes over [c, c + 1 s) is the prediction with the
model's strikes from the MIDI added; with those amplitudes zeroed it is the state carried forward alone.

    python scripts/shoot.py read  --out runs/shoot/read1            # the opening reading
    python scripts/shoot.py table --out runs/shoot/read1
"""
import argparse, gc, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, "scripts")
import stage2_h as SH
from stage2_h import L, sg, sc, st2, R, SR, F64, ss

NM = st2.NM
C128 = torch.complex128
EDGES_MS = (-200, 0, 50, 100, 200, 400, 700, 1000)          # time from the cut; the first bin is inside the counted past
BANDS = ((0, 500), (500, 2000), (2000, 12000), (0, 12000))
SIGS = ("y", "carry", "carry+strikes", "carry+strikes+attack", "carry+attack", "all-at-once", "m_carry", "m_full_pred")
FIT = "runs/two_stage/rungH/fit.pt"


def q(t):
    return int(round(t * SR)) // NM * NM


def setup(a, dev, log, fit=FIT, refs=None):
    ns = argparse.Namespace(seg_lo=20.0, seg_hi=30.0, seed=0, eta=0.3, em_every=40, ref_every=60, tol=a.tol, kcap=200,
                            init_from="runs/two_stage/rungG/fit.pt", out=a.out)
    models, sources, th, rp, loop, S0 = SH.make_loop(ns, dev, log, a.out, fit=fit, train=False)
    L.load_refs(sources, refs or os.path.join(os.path.dirname(fit), "refs.pt"), log)
    loop.sweep_on, loop.store_on = False, False
    if a.kappa is not None:
        th.log_kappa = torch.full_like(th.log_kappa, a.kappa)
    return models, sources, th, rp, loop


def setup_window(W, th, dev, cut=None):
    """sg.window_setup; with a cut, the blocks of the strikes after it are their prior's alone (they have no data)."""
    if cut is None:
        return sg.window_setup(W, th, dev)
    P, var, src = W["P"], W["var"], W["src"]
    var.E = sg.window_E(src, W["w0"], P.F).to(dev)
    D = P.D
    cont = W["cont"]
    blocks = {}
    for s in range(D.S):
        if cont[s]:
            continue
        if D.on[s] >= cut:
            Q = P.prior.real_block(s).to(dev).to(F64)
            blocks[s] = (Q + Q.T) / 2
        else:
            blocks[s] = src.blocks[int(W["idx"][s])].to(dev)
    cl = [s for s in range(D.S) if cont[s]]
    if cl:
        with torch.no_grad():
            sg.apply(P, th, var)
            own = sg.probe_fast(P, var, want_E=False, want_blocks=True, strikes=cl)[0]
        blocks.update({s: v.to(dev) for s, v in own.items()})
    P.blocks = blocks
    with torch.no_grad():
        sg.apply(P, th, var)
        P.precond_setup()
        sg.event_setup_batched(P)
        sg.batch_setup(P)
        sg.batch_precond_setup(P)
    P.prior_apply = lambda a_, P=P: sg.prior_apply_batched(P, a_)
    P.precond = lambda r, P=P: sg.precond_batched(P, r)


def render(P, a, Tw, extra=False):
    P._add_extra = extra
    try:
        M = P.A(a).to(F64)
    finally:
        P._add_extra = False
    return P.mdct.inv(M)[:, :Tw]


def cut_solve(loop, src, w0, c, w1, cold=True, maxiter=1500):
    """The window [w0, w1) with every strike in it, the frames wholly before c counted. Returns (W, a, info, fut):
    a as solved with the strikes after c at their prior's mean exactly; fut the mask over a of those strikes' modes."""
    th, dev = loop.th, loop.dev
    Tw = w1 - w0
    W = sg.build_window(src, w0, w1, Tw, 0, (c - w0) // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
    setup_window(W, th, dev, cut=c - w0)
    if cold:
        keep, src.cache_a = src.cache_a, {}
    a, info = loop.solve(W, maxiter=maxiter)
    if cold:
        src.cache_a = keep
    P, D = W["P"], W["P"].D
    fut = torch.zeros(a.shape[0], dtype=torch.bool, device=dev)
    for s in range(D.S):
        if not W["cont"][s] and D.on[s] >= c - w0:
            fut[int(D.off[s]):int(D.off[s + 1])] = True
    with torch.no_grad():
        mu = ss.mean_amp(P, th).to(a.dtype)
        a = torch.where(fut, mu, a)
    return W, a, info, fut


def energies(sigs, c_rel, dev):
    """[len(sigs), bands, bins]: each signal's energy (both channels) by band and by time from the cut."""
    Tw = sigs[0].shape[-1]
    f = torch.fft.rfftfreq(Tw, 1.0 / SR).to(dev)
    S = torch.fft.rfft(torch.stack(sigs))                                  # [n, 2, F]
    out = torch.zeros(len(sigs), len(BANDS), len(EDGES_MS) - 1, dtype=F64, device=dev)
    for b, (lo, hi) in enumerate(BANDS):
        x = torch.fft.irfft(S * ((f >= lo) & (f < hi)), Tw) ** 2
        x = x.sum(1)                                                       # [n, Tw]
        for i in range(len(EDGES_MS) - 1):
            i0 = c_rel + int(EDGES_MS[i] * 1e-3 * SR)
            i1 = c_rel + int(EDGES_MS[i + 1] * 1e-3 * SR)
            out[:, b, i] = x[:, max(i0, 0):min(i1, Tw)].sum(-1)
    return out.cpu().numpy()


def segments(sources, hop, seg):
    out = []
    for pi, src in enumerate(sources):
        for s0 in range(0, src.T - q(seg), q(hop)):
            out.append((pi, s0))
    return out


def cmd_read(a):
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(a.out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "log.txt"))
    models, sources, th, rp, loop = setup(a, dev, log)
    segs = segments(sources, a.hop, a.seg)
    if a.max_seg:
        segs = [segs[i] for i in np.linspace(0, len(segs) - 1, a.max_seg).astype(int)]
    cuts_at = [float(x) for x in a.cuts.split(",")]
    ahead = q(1.0) + 2 * NM
    log(f"== the opening reading: rung H's fit ({FIT}), log kappa {'the fit' + chr(39) + 's' if a.kappa is None else a.kappa}; {len(segs)} segments of "
        f"{a.seg:.0f} s every {a.hop:.0f} s on {len(sources)} pieces, cuts at {cuts_at} s into each; cold solves to {a.tol:g} ==")
    path = os.path.join(a.out, "cuts.npy")
    recs = list(np.load(path, allow_pickle=True)) if os.path.exists(path) else []
    done = {(r["piece"], r["s0"]) for r in recs}
    t_all = time.perf_counter()
    for si, (pi, s0) in enumerate(segs):
        if (pi, s0) in done:
            continue
        src = sources[pi]
        loop.use(src)
        w1 = min(s0 + q(a.seg), src.T // NM * NM)
        Tw = w1 - s0
        t_ = time.perf_counter()
        W = sg.build_window(src, s0, w1, Tw, 0, Tw // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
        if W["P"].D.S == 0:
            sg.drop_window(W, th)
            continue
        sg.window_setup(W, th, dev)
        keep, src.cache_a = src.cache_a, {}
        af, inf = loop.solve(W, maxiter=a.maxiter)
        src.cache_a = keep
        with torch.no_grad():
            sg.apply(W["P"], th, W["var"])
            m_full = render(W["P"], af, Tw, extra=True)
        sg.drop_window(W, th)
        del W, af
        gc.collect(); torch.cuda.empty_cache()
        t_full = time.perf_counter() - t_
        y_all = torch.as_tensor(src.y[:, s0:w1], dtype=F64, device=dev)
        lvl = 10 * np.log10(float(((y_all - m_full) ** 2).sum() / (y_all ** 2).sum()))
        log(f"   seg {si + 1}/{len(segs)} piece {pi} {s0 / SR:.1f} s: all-at-once {inf['iters']} it to {inf['resid'][-1]:.1e}, leaves {lvl:+.1f} dB, {t_full:.1f} s")
        notes = np.asarray(src.notes, float)
        for ct in cuts_at:
            c = s0 + q(ct)
            w1c = c + ahead
            if w1c > w1:
                continue
            t_ = time.perf_counter()
            W, av, info, fut = cut_solve(loop, src, s0, c, w1c, cold=True, maxiter=a.maxiter)
            t_solve = time.perf_counter() - t_
            P = W["P"]
            Twc = w1c - s0
            with torch.no_grad():
                sg.apply(P, th, W["var"])
                zero = torch.zeros_like(av)
                carry = render(P, torch.where(fut, zero, av), Twc)
                strikes = render(P, torch.where(fut, av, zero), Twc)
                att = render(P, zero, Twc, extra=True)
            y = y_all[:, :Twc]
            mf = m_full[:, :Twc]
            E = energies([y, y - carry, y - carry - strikes, y - carry - strikes - att, y - carry - att, y - mf, carry, carry + strikes + att],
                         c - s0, dev)
            on = notes[:, 1] * SR - c
            off = notes[:, 2] * SR - c
            n_on = [int(((on >= 0) & (on < e * 1e-3 * SR)).sum()) for e in EDGES_MS[1:]]
            n_off = [int(((off >= 0) & (off < e * 1e-3 * SR)).sum()) for e in EDGES_MS[1:]]
            recs.append({"piece": pi, "s0": s0, "c": c, "E": E, "n_on": n_on, "n_off": n_off,
                         "n_before": int(((on >= -0.1 * SR) & (on < 0)).sum()), "iters": info["iters"], "resid": info["resid"][-1],
                         "sec": t_solve, "strikes": int(P.D.S), "sounding": int((~fut).sum()), "full_iters": inf["iters"]})
            d = lambda i, j=3, b=3: 10 * np.log10(E[i, b, j] / max(E[0, b, j], 1e-30))
            log(f"      cut {c / SR:7.2f} s: {P.D.S} strikes, solve {info['iters']} it to {info['resid'][-1]:.1e} in {t_solve:.1f} s; onsets in the next "
                f"1 s {n_on[-1]}; before the cut {d(1, 0):+.1f} dB (all-at-once {d(5, 0):+.1f}); 100-200 ms ahead: carried {d(1):+.1f}, with the "
                f"strikes {d(2):+.1f}, with the attack too {d(3):+.1f}, all-at-once {d(5):+.1f} dB")
            sg.drop_window(W, th)
            del W, P, av, carry, strikes, att
            gc.collect(); torch.cuda.empty_cache()
        np.save(path, np.array(recs, dtype=object), allow_pickle=True)
    log(f"   done: {len(recs)} cuts, {(time.perf_counter() - t_all) / 60:.1f} min")
    table(recs, log)


def table(recs, log):
    E = np.stack([r["E"] for r in recs])                      # [n, sig, band, bin]
    n_on = np.array([r["n_on"] for r in recs])                # [n, bin] cumulative from the cut (bin 0 = the past: 0)
    it = np.array([r["iters"] for r in recs]); sec = np.array([r["sec"] for r in recs])
    log(f"== table: {len(recs)} cuts; the cut solves: iterations median {np.median(it):.0f} (90 % {np.percentile(it, 90):.0f}, max {it.max()}), "
        f"{np.median(sec):.1f} s median, at the cap {int((it >= 1500).sum())} ==")
    bins = [f"{EDGES_MS[i]}..{EDGES_MS[i + 1]}" for i in range(len(EDGES_MS) - 1)]
    db = lambda num, den: 10 * np.log10(num.sum(0) / np.maximum(den.sum(0), 1e-30))
    for b, (lo, hi) in enumerate(BANDS):
        log(f"   band {lo}-{hi} Hz: the error's energy over the recording's (dB, pooled over the cuts), by time from the cut (ms)")
        log("      " + " " * 34 + " ".join(f"{x:>10}" for x in bins))
        for cls in ("all", "quiet", "strike"):
            rows = []
            for j in range(len(bins)):
                if cls == "all" or j == 0:
                    m = np.ones(len(recs), bool)
                elif cls == "quiet":
                    m = n_on[:, j - 1] == 0
                else:
                    m = n_on[:, j - 1] > 0
                rows.append(m)
            log(f"      {cls}: n " + " ".join(f"{int(m.sum()):>4}" for m in rows))
            for i in (1, 2, 3, 4, 5):
                if cls == "quiet" and i in (2, 3):
                    continue
                v = [db(E[m, i, b, j], E[m, 0, b, j]) if m.any() else float("nan") for j, m in enumerate(rows)]
                log(f"      {cls:>7} {SIGS[i]:>24}: " + " ".join(f"{x:>+10.1f}" for x in v))
            v = [db(E[m, 7, b, j], E[m, 0, b, j]) if m.any() else float("nan") for j, m in enumerate(rows)]
            log(f"      {cls:>7} {'level of the prediction':>24}: " + " ".join(f"{x:>+10.1f}" for x in v))
            v = [db(E[m, 6, b, j], E[m, 0, b, j]) if m.any() else float("nan") for j, m in enumerate(rows)]
            log(f"      {cls:>7} {'level of the carried':>24}: " + " ".join(f"{x:>+10.1f}" for x in v))


def cmd_table(a):
    log = L.logger(os.path.join(a.out, "table.txt"))
    table(list(np.load(os.path.join(a.out, "cuts.npy"), allow_pickle=True)), log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default="runs/shoot/read1")
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--maxiter", type=int, default=1500)
    ap.add_argument("--hop", type=float, default=16.0)
    ap.add_argument("--seg", type=float, default=26.0)
    ap.add_argument("--cuts", default="10,14,18,22")
    ap.add_argument("--max_seg", type=int, default=0)
    a = ap.parse_args()
    {"read": cmd_read, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()

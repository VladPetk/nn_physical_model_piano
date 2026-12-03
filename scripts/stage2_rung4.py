"""Rung 4 of the night brief: the prior widths' EM (the plan's 2, "the rule for what adapts") and the diagonal
curvature it needs.

The posterior variance of an adapted number theta_i is 1 / c_i with c_i = -d^2 L / d theta_i^2 the objective's
curvature with the amplitudes solved again (the marginal likelihood's, without the Occam blocks' second derivative:
decision, its second derivative needs every strike's block differentiated twice):

    c_i = d^2 J / d theta_i^2 |_a - g_i^T H^-1 g_i + 1 / sigma_kind^2,   g_i = d^2 J / (d a d theta_i)

computed with automatic second derivatives (J at the solved amplitudes) and one solve per number. The EM step:
sigma_kind^2 = mean over the kind's numbers of (theta_i^2 + 1 / c_i).

Check (the brief's, criterion mine 1e-3 relative in float64): c_i against the diagonal of a dense Hessian of L over
several numbers of each kind, by central differences of the envelope gradient with the amplitudes solved again at each
side, on rung 1's small case. Readings: the time per number; the per-strike block shortcut g_i^T H^-1 g_i ~
sum_s g_is^T H_ss^-1 g_is against the exact one.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import grown_ctx as gc, stage2 as st2
import stage2_rung1 as r1
import stage2_rung2 as r2

OUT = "runs/two_stage/rung4"
ADAPT = ("tune", "inharm", "shift", "decay")


def logger():
    os.makedirs(OUT, exist_ok=True)
    fh = open(os.path.join(OUT, "log.txt"), "a")
    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


def second_derivs(P, a, th, var, sel):
    """Per (kind, index): d^2 J / d theta_i^2 at fixed a, and g_i = d^2 J / (d a d theta_i) (complex encoding)."""
    t = th.copy().requires_grad_(True)
    ar = a.real.detach().clone().requires_grad_(True)
    ai = a.imag.detach().clone().requires_grad_(True)
    ac = torch.complex(ar, ai)
    P.apply(t, var)
    R = P.Y - P.A(ac)
    J = 0.5 * torch.sum(R * P.weight(R)) + 0.5 * torch.real(torch.vdot(ac, P.prior.apply(ac)))
    lv = t.leaves()
    g1 = dict(zip(ADAPT, torch.autograd.grad(J, [lv[k] for k in ADAPT], create_graph=True)))
    out = []
    for kind, ix in sel:
        d = torch.autograd.grad(g1[kind][ix], [lv[kind], ar, ai], retain_graph=True, allow_unused=True)
        d2 = float(d[0][ix])
        gm = torch.complex(d[1].detach(), d[2].detach())
        out.append((d2, gm))
    with torch.no_grad():
        P.apply(th, var)
    return out


def curvature(P, a, th, var, sel, tol=1e-12):
    """c_i (without the prior's 1 / sigma^2), exact (one solve each) and by the per-strike blocks."""
    sd = second_derivs(P, a, th, var, sel)
    D = P.D
    res = []
    for (kind, ix), (d2, gm) in zip(sel, sd):
        with torch.no_grad():
            x, info = P.solve(b=gm, tol=tol, maxiter=5000, x0=torch.zeros_like(gm))
            exact = float(torch.real(torch.vdot(gm, x)))
            blk = 0.0
            for s in range(D.S):
                v = gm[D.off[s]:D.off[s + 1]]
                if float(torch.linalg.norm(v)) == 0.0:
                    continue
                vr = torch.cat([v.real, v.imag]).to(torch.float64)
                blk += float(vr @ torch.linalg.solve(P.blocks[s], vr))
        res.append({"kind": kind, "ix": ix, "d2J": d2, "gHg": exact, "gHg_blocks": blk, "iters": info["iters"]})
    return res


def main():
    log = logger()
    log("== rung 4: the diagonal curvature for the prior widths' EM (small case, float64) ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.3)
    models, damp = r1.load_bank()
    notes, ends, y, T = r1.load_piece(r1.P142, 73.0, 4.0)
    D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
    h = r1.planted()
    P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64)
    th, var, pp, a0 = r2.setup(P, h, dev, log)
    sel_all = r2.pick(P, th)
    sel = [(k, (i,)) for k in ADAPT for i in sel_all[k]]
    # the analytic diagonal
    torch.cuda.synchronize(); t0 = time.perf_counter()
    cur = curvature(P, a0, th, var, sel)
    torch.cuda.synchronize(); tc = (time.perf_counter() - t0) / len(sel)
    # the dense Hessian over the selected numbers, by central differences of the envelope gradient
    n = len(sel)
    Hm = np.zeros((n, n))
    # the steps where rung 2's differences were in their linear range (stage2_rung2_eps.py: inharmonicity at key 45
    # needs 1e-6, its highest partial being the 52nd)
    STEP = {"tune": 1e-4, "inharm": 1e-6, "shift": 1e-4, "decay": 1e-5}
    for j, (kind, ix) in enumerate(sel):
        eps = STEP[kind]
        gs = []
        for sgn in (1, -1):
            t2 = th.copy()
            getattr(t2, kind)[ix] += sgn * eps
            with torch.no_grad():
                P.apply(t2, var)
                a, _ = P.solve(x0=a0, tol=1e-13, maxiter=5000)
            g, _, _ = r2.grads(P, a, t2, var, pp, occam=False)
            gs.append(np.array([float(g[k][i]) for k, i in sel]))
        Hm[:, j] = (gs[0] - gs[1]) / (2 * eps)
    with torch.no_grad():
        P.apply(th, var)
    worst = {}
    for j, c in enumerate(cur):
        sig2 = r2.WIDTHS[c["kind"]] ** 2
        an = -(c["d2J"] - c["gHg"]) - 1.0 / sig2
        fd = Hm[j, j]
        rel = abs(an - fd) / max(abs(fd), 1e-300)
        worst[c["kind"]] = max(worst.get(c["kind"], 0.0), rel)
        log(f"   {c['kind']:7s} {str(c['ix']):6s} d2L analytic {an:+.6e}  dense {fd:+.6e}  rel {rel:.1e} | d2J {c['d2J']:.4e}, "
            f"g H^-1 g {c['gHg']:.4e} (blocks {c['gHg_blocks']:.4e}, {c['gHg_blocks'] / c['gHg'] - 1:+.1%}); posterior sd "
            f"{1 / np.sqrt(max(-an, 1e-300)):.3e}; solve {c['iters']} it")
    for k, w in worst.items():
        log(f"   {k}: largest relative error {w:.1e} -> {'pass' if w < 1e-3 else 'MISS'} (criterion 1e-3)")
    off = Hm - np.diag(np.diag(Hm))
    dd = np.sqrt(np.abs(np.outer(np.diag(Hm), np.diag(Hm))))
    log(f"   the dense Hessian's largest off-diagonal correlation among these {n}: {np.max(np.abs(off) / dd):.2f}")
    log(f"   time: {tc:.2f} s per number (second derivatives and one solve); the block shortcut skips the solve")
    # the full diagonal on the small case, timed, and one EM step of the widths
    sel_full = [(k, (i,)) for k in ADAPT for i in range(min(15, len(getattr(th, k))))]
    torch.cuda.synchronize(); t0 = time.perf_counter()
    curf = curvature(P, a0, th, var, sel_full, tol=1e-8)
    torch.cuda.synchronize(); tf = time.perf_counter() - t0
    nall = sum(len(getattr(th, k)) for k in ADAPT)
    log(f"   the diagonal on {len(sel_full)} numbers (15 of each kind) in {tf:.0f} s ({tf / len(sel_full):.2f} s each); the small "
        f"case has {nall}, so its whole diagonal would take about {tf / len(sel_full) * nall / 60:.0f} min")
    for k in ADAPT:
        cs = [c for c in curf if c["kind"] == k]
        prec = np.array([c["d2J"] - c["gHg"] + 1.0 / r2.WIDTHS[k] ** 2 for c in cs])
        th_k = getattr(th, k).cpu().numpy()[[c["ix"][0] for c in cs]]
        okp = prec > 0                      # where the objective is not concave the Laplace variance does not exist
        new = np.sqrt(np.mean(th_k[okp] ** 2 + 1.0 / prec[okp])) if okp.any() else float("nan")
        ratio = np.array([c["gHg_blocks"] / c["gHg"] for c in cs if c["gHg"] > 0])
        log(f"   {k}: n {len(cs)}; data curvature (d2J - gHg) median {np.median(prec - 1 / r2.WIDTHS[k] ** 2):.3e}, "
            f"{np.sum(prec - 1 / r2.WIDTHS[k] ** 2 <= 0)} not positive, {np.sum(~okp)} not positive with the prior (left out); "
            f"the EM step from width {r2.WIDTHS[k]} gives {new:.3g} "
            f"(departures all zero here); block shortcut / exact gHg median {np.median(ratio):.3f}")


if __name__ == "__main__":
    main()

"""The path solver on a known answer it can reach exactly (2026-12-03, after the two fixes): the true register signals
of rung 6's first piece through ONE planted response per register (the energy-weighted mean of its keys' planted
responses), so that the least-squares answer is that response and every number is comparable. Logs the objective
(the data term and the prior) at the start, at the answer and along the conjugate gradients, and the registers'
signals' correlation (the coupling that makes per-register paths slow to separate). Same build as stage2_path_check."""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch
import stage2_rung6 as r6
import stage2_path_check as pcx
from pianonn import stage2 as st2

pcx.log = r6.logger("shared_log.txt", pcx.OUT)
log = pcx.log
HL = r6.HL
ITERS, SNAPS = 300, (5, 20, 50, 100, 200, 300)


def objective(P, X, h, Y, pp):
    """The path problem's objective at fixed x: the data term 1/2 (Y - A h)' Lam (Y - A h) and the prior's -log p."""
    with torch.no_grad():
        y = st2.Path(h, P.T, P.path.nf).fwd(X)
        C = P.gain.to(torch.float64)[:, None, None] * P.mdct.fwd(P.pad(y))
        R = Y.to(torch.float64) - C
        data = 0.5 * float(torch.sum(R * P.weight(R)))
        prior = -float(pp.logp(h))
    return data, prior


def cg(P, X, Y, h_init, pp, iters, snaps, tag, ref, live, J_ans):
    with torch.no_grad():
        g = P.mdct.inv(P.weight(Y.to(torch.float64)) * P.gain.to(torch.float64)[:, None, None])[:, :P.T]
        b = r6.path_corr(g, X, HL, P.path.nf)
        Minv = r6.path_precond([P], [X], pp, h_init.shape)
        h = h_init.clone()
        r = b - r6.path_normal([P], [X], h, pp)
        nb = float(torch.linalg.norm(b))
        z = Minv(r)
        pk = z.clone()
        rz = float(torch.sum(r * z))
        d0, p0 = objective(P, X, h, Y, pp)
        log(f"   {tag}: |r|/|b| at the start {float(torch.linalg.norm(r)) / nb:.3e}; objective over the answer's: data {d0 - J_ans[0]:+.4e}, "
            f"prior {p0 - J_ans[1]:+.4e}")
        t0 = time.perf_counter()
        for it in range(1, iters + 1):
            Hp = r6.path_normal([P], [X], pk, pp)
            den = float(torch.sum(pk * Hp))
            if not np.isfinite(den) or den <= 0 or rz == 0:
                log(f"      iteration {it}: stopped (p'Hp {den:.3e}, r'z {rz:.3e})")
                break
            al = rz / den
            h += al * pk
            r -= al * Hp
            z = Minv(r)
            rz2 = float(torch.sum(r * z))
            pk = z + (rz2 / rz) * pk
            rz = rz2
            if it <= 5 or it in snaps:
                dj, pj = objective(P, X, h, Y, pp)
                rt = b - r6.path_normal([P], [X], h, pp)
                log(f"      iteration {it}: |r|/|b| recursive {float(torch.linalg.norm(r)) / nb:.3e}, true {float(torch.linalg.norm(rt)) / nb:.3e}; "
                    f"objective over the answer's: data {dj - J_ans[0]:+.4e}, prior {pj - J_ans[1]:+.4e} ({(time.perf_counter() - t0) / it:.2f} s per iteration)")
            if it in snaps:
                pcx.describe(pcx.gauge(h).cpu().numpy(), ref, live, f"after {it} iterations, gauged")
    return h


def main():
    B = pcx.build()
    P, pp, X_true, ref, live, h_imp = (B[k] for k in ("P", "pp", "X_true", "ref", "live", "h_imp"))
    dev = X_true.device
    # the registers' coupling
    Xn = X_true / torch.clamp(torch.linalg.norm(X_true, dim=1, keepdim=True), min=1e-300)
    G = (Xn @ Xn.T).cpu().numpy()
    off = G[~np.eye(8, dtype=bool)]
    log("   the register signals' correlation at lag 0 (|.|): max %.3f, median %.3f; the matrix's rows: " % (np.abs(off).max(), np.median(np.abs(off)))
        + " | ".join(" ".join(f"{v:+.2f}" for v in G[r]) for r in range(8)))
    # one response per register: the mix, exactly representable
    ref_t = torch.as_tensor(ref, dtype=torch.float64, device=dev)
    with torch.no_grad():
        y = st2.Path(ref_t, P.T, P.path.nf).fwd(X_true)
        Y_sh = P.gain.to(torch.float64)[:, None, None] * P.mdct.fwd(P.pad(y))
    J_ans = objective(P, X_true, ref_t, Y_sh, pp)
    J_imp = objective(P, X_true, h_imp, Y_sh, pp)
    log(f"   the shared-response mix: objective at the answer: data {J_ans[0]:.6e}, prior {J_ans[1]:.6e}; at the unit impulse: data {J_imp[0]:.6e} "
        f"(+{J_imp[0] - J_ans[0]:.4e}), prior {J_imp[1]:.6e}")
    h = cg(P, X_true, Y_sh, h_imp, pp, ITERS, SNAPS, "conjugate gradients, the shared-response mix, from the unit impulse", ref, live, J_ans)
    np.save(os.path.join(pcx.OUT, "h_shared.npy"), pcx.gauge(h).cpu().numpy().astype(np.float32))
    log("   done")


if __name__ == "__main__":
    main()

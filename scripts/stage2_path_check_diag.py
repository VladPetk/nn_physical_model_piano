"""Diagnostics after the path check (2026-12-03): (1) the tail prior against the planted tail, frame by frame and per
band (c^2 / prior variance, which should be about 1 everywhere if the prior's form and level fit the planted tail);
(2) the data operator's curvature along test directions of the path against the preconditioner's scalar (the
condition of the preconditioned problem as the conjugate gradients see it). Same build as stage2_path_check."""
import os, sys, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch
import stage2_rung6 as r6
import stage2_path_check as pcx

pcx.log = r6.logger("diag_log.txt", pcx.OUT)
log = pcx.log
SR, HL, DIRECT, OCT, NM = r6.SR, r6.HL, r6.DIRECT, r6.OCT, 1024


def prior_mismatch(pp, h, tag):
    with torch.no_grad():
        C = pp.coefs(h)                                                  # [2, 8, F, N]
        lv = pp.logvar_t + pp.log_s0[pp.bb][None, :]                      # [F, N]
        q = (C ** 2 / torch.exp(lv)).mean(dim=(0, 1))                     # [F, N] over channels and registers
        F = q.shape[0]
        log(f"   {tag}: c^2 over the prior variance (1 = the prior fits), mean per frame and octave band; F = {F} frames, "
            f"frame f's time {pp.F and (1) and ''}{'tf = (f + 1) x 1024 / SR'}")
        for f in sorted(set([0, 1, 2, 5, 10, 20, 35, 50, F - 4, F - 3, F - 2, F - 1])):
            row = " ".join(f"{float(q[f][pp.bb == b].mean()):10.3e}" for b in range(len(OCT)))
            log(f"      frame {f:3d} (t {(f + 1) * NM / SR:5.2f} s): {row}")
        # the share of the prior's gradient energy by frame
        g = (C / torch.exp(lv)).pow(2).sum(dim=(0, 1, 3))
        share = g / g.sum()
        top = torch.argsort(share, descending=True)[:3]
        log(f"      the prior gradient's energy by frame: top three frames {[int(i) for i in top]} hold "
            + ", ".join(f"{float(share[i]):.3f}" for i in top) + " of it")


def main():
    B = pcx.build()
    P, pp, X_true, ref, live, d, lw = (B[k] for k in ("P", "pp", "X_true", "ref", "live", "d", "lw"))
    dev = X_true.device
    gain = float(P.gain[0])
    ref_t = torch.as_tensor(ref, dtype=torch.float64, device=dev) / gain
    prior_mismatch(pp, ref_t, "the planted answer (over the gain)")
    h1 = torch.as_tensor(np.load(os.path.join(pcx.OUT, "h_true_x.npy")), dtype=torch.float64, device=dev)
    prior_mismatch(pp, h1, "the solver's path after 100 iterations with the true x")

    # the curvature of the data term along test directions (register 3, left channel), against the preconditioner
    r, c = 3, 0
    log(f"   the data term's curvature v'Hv along unit test directions (register {r}, channel {c}) against the preconditioner's "
        f"scalar d = {float(d[c, r]):.3e}; for the tail the prior's precision at the direction's time and band too")
    t = torch.arange(DIRECT, dtype=torch.float64, device=dev) / SR
    win = torch.sin(math.pi * (torch.arange(DIRECT, dtype=torch.float64, device=dev) + 0.5) / DIRECT)
    tests = [("delta at sample 0", 0, None), ("delta at sample 300 (12.5 ms)", 300, None)]
    for f0 in (100.0, 500.0, 2000.0, 8000.0):
        tests.append((f"windowed sinusoid {f0:.0f} Hz over the direct part", None, f0))
    curv = {}
    with torch.no_grad():
        for name, tau, f0 in tests:
            v = torch.zeros(2, 8, HL, dtype=torch.float64, device=dev)
            if tau is not None:
                v[c, r, tau] = 1.0
            else:
                v[c, r, :DIRECT] = win * torch.sin(2 * math.pi * f0 * t)
            v /= torch.linalg.norm(v)
            Hv = r6.path_normal([P], [X_true], v, None)
            k = float(torch.sum(v * Hv))
            curv[name] = k
            log(f"      {name}: v'Hv {k:.3e}; over d {k / float(d[c, r]):.3e}")
        ks = np.array(list(curv.values()))
        log(f"      spread of the preconditioned curvature over these directions: {ks.max() / ks.min():.1e}")
        # the tail: a windowed 1 kHz sinusoid 50 ms and 1.5 s into the tail, 1024 samples long
        prec = torch.exp(-(pp.logvar_t + pp.log_s0[pp.bb][None, :]))
        bb = pp.bb
        for t0 in (0.05, 1.5):
            v = torch.zeros(2, 8, HL, dtype=torch.float64, device=dev)
            s0 = DIRECT + int(t0 * SR)
            tt = torch.arange(NM, dtype=torch.float64, device=dev) / SR
            w1 = torch.sin(math.pi * (torch.arange(NM, dtype=torch.float64, device=dev) + 0.5) / NM)
            v[c, r, s0:s0 + NM] = w1 * torch.sin(2 * math.pi * 1000.0 * tt)
            v /= torch.linalg.norm(v)
            Hd = r6.path_normal([P], [X_true], v, None)
            Hp = r6.path_normal([P], [X_true], v, pp)
            kd, kp = float(torch.sum(v * Hd)), float(torch.sum(v * Hp))
            fr = min(int(t0 * SR / NM), prec.shape[0] - 1)
            pr = float(prec[fr][bb == 3].mean())
            log(f"      tail, 1 kHz at {t0:.2f} s into it: data curvature {kd:.3e} (over d {kd / float(d[c, r]):.3e}); with the prior "
                f"{kp:.3e}; the prior's precision at that frame and band {pr:.3e}")
    log("   done")


if __name__ == "__main__":
    main()

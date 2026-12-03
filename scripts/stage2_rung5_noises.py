"""Rung 5 of the night brief: the noise columns (pianonn/stage2_ctx.py Events) and the strike prior's scale (the soft
pedal's interpolation and the EM's power offsets), on rung 1's small case with the damper row (float64):
  (1) synth and analyse adjoint with the events appended to the amplitudes;
  (2) the solve with events against a dense solve of the same small problem restricted to the events (the strikes'
      amplitudes fixed): the events' amplitudes;
  (3) the envelope gradients of the waveforms' samples, the events' log variances, the soft pedal's log gamma and the
      power offsets against central differences (criterion 1e-4), and of the Occam blocks with the events' part.
"""
import os, sys, time, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc
import stage2_rung1 as r1
import stage2_rung2 as r2
import stage2_rung5_dampers as r5

log = r5.logger()


def main():
    log("== rung 5, the noise columns and the strike prior's scale (small case, float64) ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.3)
    models, damp = r1.load_bank()
    h = r1.planted()
    notes, y, T, ctl = r5.load_window(r1.P142, 73.0, 4.0)
    D = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    st = sc.CtxStrikes(D, notes, ctl, dev, torch.float64, damp=damp, delay=np.full(st2.NREG, 0.0103))
    kind, reg, tt = sc.noise_events(notes, ctl, T)
    ev = sc.Events(kind, reg, tt, T, dev, torch.float64)
    P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64, st=st)
    P.ev = ev
    soft = sc.step_value(ctl.soft_t, ctl.soft_v, notes[:, 1])
    log(f"   {D.S} strikes, {ev.E} events ({int((kind == 1).sum())} damper, {int((kind == 0).sum())} pedal); CC67 at the "
        f"onsets {np.round(np.percentile(soft, [0, 50, 100]), 0)}")
    mk = lambda **kw: sc.CtxTheta(P.st, h, dev, damp0=damp, **kw)
    th0 = mk()
    th0.attach(D, ctl)
    # (1) adjoint
    with torch.no_grad():
        P.apply(th0, None)
        rng = np.random.default_rng(2)
        n = D.N + ev.E
        av = torch.as_tensor(rng.normal(size=n) + 1j * rng.normal(size=n), device=dev)
        av[D.N:] = av[D.N:].real.to(av.dtype)
        C = torch.randn(2, P.F, st2.NM, dtype=torch.float64, device=dev)
        lhs = float(torch.sum(C * P.A(av)))
        rhs = float(torch.real(torch.vdot(P.At(C), av)))
    e1 = abs(lhs - rhs) / abs(lhs)
    log(f"   (1) the full operator's adjoint with events: relative mismatch {e1:.1e} -> {'pass' if e1 < 1e-10 else 'MISS'}")
    # setup as rung 2, with the events
    def mk2(**kw):
        t = mk(**kw)
        t.attach(D, ctl)
        t.soft_loggamma += 0.1                         # off zero so that its gradient is not at a symmetric point
        t.pow_off += torch.as_tensor(np.random.default_rng(3).normal(0, 0.1, t.pow_off.shape), device=dev)
        return t
    with torch.no_grad():
        P.apply(th0, None)
    th, var, pp, a0 = r2.setup(P, h, dev, log, make_theta=mk2)
    with torch.no_grad():
        P.event_setup()
        a0, info = P.solve(x0=a0, tol=1e-13, maxiter=4000)
    log(f"   solved with events: {info['iters']} iterations to {info['resid'][-1]:.1e}; event gains: median |a| "
        f"{float(a0[D.N:].real.abs().median()):.2e}, imaginary parts max {float(a0[D.N:].imag.abs().max()):.1e}")
    # (2) the events' amplitudes against a dense solve with the strikes fixed
    with torch.no_grad():
        R = P.Y - P.A(torch.cat([a0[:D.N], torch.zeros(ev.E, dtype=a0.dtype, device=dev)]))
        cols = P._event_coefs(0, ev.E)
        Hd = torch.zeros(ev.E, ev.E, dtype=torch.float64, device=dev)
        bd = torch.zeros(ev.E, dtype=torch.float64, device=dev)
        full = []
        for (fr, Ce) in cols:
            Z = torch.zeros(2, P.F, st2.NM, dtype=torch.float64, device=dev)
            Z[:, fr, :] += Ce
            full.append(Z)
        for i in range(ev.E):
            Wi = P.weight(full[i])
            bd[i] = torch.sum(Wi * R)
            for j in range(ev.E):
                Hd[i, j] = torch.sum(Wi * full[j])
        Hd += torch.diag(ev.prior2())
        xd = torch.linalg.solve(Hd, bd)
    e2 = float(torch.linalg.norm(a0[D.N:].real - xd) / torch.linalg.norm(xd))
    log(f"   (2) the events' gains against a dense solve with the strikes fixed: relative {e2:.1e} -> {'pass' if e2 < 1e-6 else 'MISS'}")
    # (3) gradients
    g, go, _ = r2.grads(P, a0, th, var, pp, occam=True)
    sel = {"ev_w": [(1, int(reg[kind == 1][0]), 10), (1, int(reg[kind == 1][0]), 500)] + ([(0, 3, 100)] if (kind == 0).any() else []),
           "ev_logvar": [(1, int(reg[kind == 1][0]))] + ([(0, 0)] if (kind == 0).any() else []),
           "soft_loggamma": [(r,) for r in sorted(set(st2.reg_of(int(k)) for k in notes[:, 0]))[:2]],
           "pow_off": [(i, j) for i, j in zip(*np.nonzero(np.abs(g["pow_off"].cpu().numpy()) > 0)[:2])][:3]}
    eps = {"ev_w": 1e-5, "ev_logvar": 1e-5, "soft_loggamma": 1e-5, "pow_off": 1e-5}
    worst = {}
    for kind_, ixs in sel.items():
        for ix in ixs:
            vals, ov = [], []
            for sgn in (1, -1):
                t2 = th.copy()
                getattr(t2, kind_)[ix] += sgn * eps[kind_]
                vals.append(r2.L_value(P, t2, var, pp, a0)[0])
                ov.append(r2.occam_value(P, t2, var))
            fd = (vals[0] - vals[1]) / (2 * eps[kind_])
            fdo = (ov[0] - ov[1]) / (2 * eps[kind_])
            an, ano = float(g[kind_][ix]), float(go[kind_][ix])
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-300)
            relo = abs(fdo - ano) / max(abs(fdo), abs(ano), 1e-300)
            worst[kind_] = max(worst.get(kind_, 0.0), rel, relo)
            log(f"   {kind_:13s} {str(ix):14s} envelope {an:+.6e}  differences {fd:+.6e}  rel {rel:.1e} | Occam {ano:+.4e} vs {fdo:+.4e} rel {relo:.1e}")
    for k, w in worst.items():
        log(f"   {k}: largest relative error {w:.1e} -> {'pass' if w < 1e-4 else 'MISS'} (criterion 1e-4)")


if __name__ == "__main__":
    main()

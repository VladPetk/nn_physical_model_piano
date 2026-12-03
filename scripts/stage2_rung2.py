"""Rung 2 of the night brief: the envelope-theorem gradients at the solved amplitudes (pianonn/stage2.py).

  check  on rung 1's small case (4 s of a 2018 piece, 30 strikes, float64): each kind's gradient at the solved
         amplitudes against central finite differences with the amplitudes solved again at each side (criterion,
         the brief's: relative error under 1e-4); the Occam blocks' gradient against their own differences
  read   U5 (the gradient with the Occam blocks' term against without it, per kind) and U14 (the gradient after k
         warm iterations against the full solve's, per kind), on the small case and on the 142 s piece (float32)

Inputs (given, not results): the planted path of rung 1; the noise at -40 dB of each band's mean coefficient energy
per channel; kappa = -20 dB in every register and band; the Student-t weights from one E-step at the start (nu fitted
by its M-step); the numbers' prior widths (decision, to be learned by rung 4's EM): tuning 5 cents, inharmonicity
0.5e-4, shifts 2 cents, decay 0.3 (log), gains 0.1 (log); the path's tail prior read off the planted path.
"""
import os, sys, time, argparse, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import grown_ctx as gc, stage2 as st2
import stage2_rung1 as r1

OUT = "runs/two_stage/rung2"
T60 = {125: 2.65, 250: 2.30, 500: 1.91, 1000: 1.82, 2000: 1.73, 4000: 1.40, 8000: 1.2}
WIDTHS = {"tune": 5.0, "inharm": 0.5, "shift": 2.0, "decay": 0.3, "gain": 0.1}
EPS = {"tune": 1e-3, "inharm": 1e-3, "shift": 1e-3, "decay": 1e-5, "h": 1e-6, "gain": 1e-6, "log_noise": 1e-5,
       "log_kappa": 1e-5}


def logger(name="log.txt"):
    os.makedirs(OUT, exist_ok=True)
    fh = open(os.path.join(OUT, name), "a")
    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


def setup(P, h, dev, log=None, make_theta=None, var=None):
    """theta0, the variance (E from the prior predictive, u from one E-step), the path prior; solves a0."""
    bb = st2.band_of_bins()
    e = (P.Y.to(torch.float64) ** 2).mean(dim=1).cpu().numpy()                    # [2, N]
    ln = np.array([[np.log(1e-4 * e[c, bb == b].mean()) for b in range(len(st2.OCT))] for c in range(2)])
    mk = make_theta or (lambda **kw: st2.Theta(P.st, h, dev, **kw))
    th = mk(log_noise=ln, log_kappa=np.full((st2.NREG, len(st2.OCT)), np.log(1e-2)))
    var = st2.Variance(P) if var is None else var
    with torch.no_grad():
        P.apply(th, var)
        P.probe_pass(var, want_E=True)
        P.apply(th, var)
        a0, i0 = P.solve(tol=1e-12 if P.dtype == torch.float64 else 1e-5, maxiter=3000)
        P.probe_pass(var, want_S=True)
        mu, nu = var.estep(th, P.Y - P.A(a0))
        P.apply(th, var)
        P.probe_pass(var)
        a0, i1 = P.solve(x0=a0, tol=1e-13 if P.dtype == torch.float64 else 1e-5, maxiter=3000)
    if log:
        log(f"   setup: first solve {i0['iters']} iterations; Student-t E-step: mean u {mu:.3f}, nu {nu:.2f}; "
            f"second solve {i1['iters']} iterations to {i1['resid'][-1]:.1e}")
    pp = st2.PathPrior(dev, T60, st2.PathPrior.fit_s0(h, T60, dev)) if np.asarray(h).shape[-1] > st2.DIRECT + st2.NM else None
    return th, var, pp, a0


def grads(P, a, th, var, pp, occam):
    """The envelope gradient of the objective (without the Occam blocks) and, if asked, the Occam blocks' own."""
    t = th.copy().requires_grad_(True)
    parts = P.L_parts(a, t, var, WIDTHS, pp, occam=False)
    tot = sum(parts.values())
    KS = type(th).KINDS
    g = torch.autograd.grad(tot, [t.leaves()[n] for n in KS], allow_unused=True)
    out = {n: (gi.detach().clone() if gi is not None else torch.zeros_like(t.leaves()[n])) for n, gi in zip(KS, g)}
    occ = None
    if occam:
        occ = occam_grad(P, th, var)
    with torch.no_grad():
        P.apply(th, var)
    return out, occ, float(tot)


def occam_grad(P, th, var):
    """The Occam blocks' gradient, strike by strike (the shared part of the graph kept, each strike's freed)."""
    t2 = th.copy().requires_grad_(True)
    P.apply(t2, var)
    KS = type(th).KINDS
    leaves = [t2.leaves()[n] for n in KS]
    acc = {n: torch.zeros_like(l) for n, l in zip(KS, leaves)}
    parts = [[s] for s in range(P.D.S)] + ([None] if getattr(P, "ev", None) is not None and P.ev.E else [])
    for ss in parts:
        o = P.occam(strikes=ss) if ss is not None else P.occam_events()
        g2 = torch.autograd.grad(o, leaves, allow_unused=True, retain_graph=True)
        for n, gi in zip(KS, g2):
            if gi is not None:
                acc[n] += gi.detach()
    with torch.no_grad():
        P.apply(th, var)
    return acc


def L_value(P, th, var, pp, a0, tol=1e-13):
    with torch.no_grad():
        P.apply(th, var)
        a, info = P.solve(x0=a0, tol=tol, maxiter=5000)
        parts = P.L_parts(a, th, var, WIDTHS, pp, occam=False)
        return float(sum(parts.values())), info["iters"]


def occam_value(P, th, var):
    with torch.no_grad():
        P.apply(th, var)
        return float(P.occam())


def pick(P, th):
    """Several parameters of each kind: the three most struck keys, their partials 1-3, the most struck key's
    register for the path."""
    D = P.D
    keys, cnt = np.unique(D.key, return_counts=True)
    top = keys[np.argsort(-cnt)][:3]
    sel = {"tune": [th.kidx[int(k)] for k in top], "inharm": [th.kidx[int(k)] for k in top]}
    k0 = int(top[0])
    kcs = [i for i, (k, c) in enumerate(th.kc) if k == k0]
    f0 = {i: float(th.f0[k0][th.mode_kc[k0] == i].mean()) for i in kcs}
    low = sorted(kcs, key=lambda i: f0[i])[:3]
    sel["shift"] = low
    sel["decay"] = low
    r = st2.reg_of(k0)
    r2 = st2.reg_of(int(top[1])) if st2.reg_of(int(top[1])) != r else st2.reg_of(int(top[2]))
    sel["h"] = [(0, r, 0), (1, r, 240), (0, r, 700), (1, r, 2000), (0, r, 24000), (1, r2, 60000)]
    sel["gain"] = [0, 1]
    sel["log_noise"] = [(0, 2), (1, 4), (0, 6)]
    sel["log_kappa"] = [(r, 2), (r, 4), (r2, 3)]
    return sel


def cmd_check(args):
    log = logger()
    log("== rung 2 check: envelope gradients against central differences, rung 1's small case, float64 ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = r1.load_bank()
    notes, ends, y, T = r1.load_piece(r1.P142, 73.0, 4.0)
    D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
    h = r1.planted()
    P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64)
    th, var, pp, a0 = setup(P, h, dev, log)
    t0 = time.perf_counter()
    g, go, Ltot = grads(P, a0, th, var, pp, occam=True)
    torch.cuda.synchronize()
    log(f"   objective at the solution {Ltot:.6e} nats; gradients (with the Occam blocks') in {time.perf_counter() - t0:.1f} s")
    sel = pick(P, th)
    rows = []
    worst = {}
    for kind, idxs in sel.items():
        for ix in idxs:
            ix_t = ix if isinstance(ix, tuple) else (ix,)
            eps = EPS[kind]
            if kind == "h" and ix_t[2] >= st2.DIRECT:
                eps = 1e-7
            vals = []
            for sgn in (1, -1):
                t2 = th.copy()
                getattr(t2, kind)[ix_t] += sgn * eps
                vals.append(L_value(P, t2, var, pp, a0))
            fd = (vals[0][0] - vals[1][0]) / (2 * eps)
            an = float(g[kind][ix_t])
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-300)
            # the Occam blocks' term
            ov = []
            for sgn in (1, -1):
                t2 = th.copy()
                getattr(t2, kind)[ix_t] += sgn * eps
                ov.append(occam_value(P, t2, var))
            fdo = (ov[0] - ov[1]) / (2 * eps)
            ano = float(go[kind][ix_t])
            relo = abs(fdo - ano) / max(abs(fdo), abs(ano), 1e-300)
            rows.append((kind, ix_t, an, fd, rel, ano, fdo, relo, vals[0][1]))
            worst[kind] = max(worst.get(kind, 0.0), rel, relo)
            log(f"   {kind:9s} {str(ix_t):16s} envelope {an:+.6e}  differences {fd:+.6e}  rel {rel:.1e} | Occam blocks "
                f"{ano:+.4e} vs {fdo:+.4e} rel {relo:.1e}  (re-solve {vals[0][1]} it)")
    for kind, w in worst.items():
        log(f"   {kind}: largest relative error {w:.1e} -> {'pass' if w < 1e-4 else 'MISS'} (criterion 1e-4)")
    torch.save({"rows": rows}, os.path.join(OUT, "check.pt"))


def kind_norms(g):
    return {n: float(torch.linalg.norm(g[n])) for n in g}


def cmd_read(args):
    log = logger()
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = r1.load_bank()
    h = r1.planted()
    cases = [] if args.big_only else [("small case, float64", r1.P142, 73.0, 4.0, torch.float64)]
    if not args.small_only:
        cases.append(("the 142 s piece, float32", r1.P142, 0.0, None, torch.float32))
    for name, pid, t0_, dur, dt in cases:
        log(f"== rung 2 readings on {name}: U5 (the Occam blocks' term) and U14 (the gradient after k warm iterations) ==")
        notes, ends, y, T = r1.load_piece(pid, t0_, dur)
        D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
        P = st2.Piece(D, y, h, np.ones((1, 1)), dev, dt)
        if not args.no_occam:
            P.probe_dtype = torch.float64    # the blocks in float64: a float32 Gram can leave a block indefinite
        tt = time.perf_counter()
        th, var, pp, a0 = setup(P, h, dev, log)
        log(f"   setup {time.perf_counter() - tt:.0f} s")
        torch.cuda.synchronize(); tt = time.perf_counter()
        g, _, _ = grads(P, a0, th, var, pp, occam=False)
        torch.cuda.synchronize(); tg = time.perf_counter() - tt
        tt = time.perf_counter()
        if args.no_occam:
            go = None
            to = float("nan")
        else:
            _, go, _ = grads(P, a0, th, var, pp, occam=True)
            torch.cuda.synchronize(); to = time.perf_counter() - tt - tg
        mins = T / st2.SR / 60
        log(f"   the envelope gradient takes {tg:.2f} s ({tg / mins:.2f} s per minute); the Occam blocks' gradient {to:.1f} s "
            f"({to / mins:.1f} s per minute)")
        if go is not None:
            log("   U5, per kind: |g_occam| / |g| and the relative change and cosine of g + g_occam against g")
        for n in (st2.Theta.KINDS if go is not None else ()):
            a, b = g[n].reshape(-1), go[n].reshape(-1)
            na = float(torch.linalg.norm(a))
            if na == 0:
                continue
            c = float(torch.dot(a, a + b) / (na * torch.linalg.norm(a + b) + 1e-300))
            log(f"      {n:9s} |g| {na:.3e}  |g_occam| / |g| {float(torch.linalg.norm(b)) / na:.2e}  cosine {c:.5f}")
        # U14
        for cents, dfac, tag in ((1.0, 0.05, "tuning 1 cent per key, decay 5 % per cluster"),
                                 (0.1, 0.005, "tuning 0.1 cent, decay 0.5 %")):
            rng = np.random.default_rng(11)
            t1 = th.copy()
            t1.tune += torch.as_tensor(rng.choice([-cents, cents], size=len(t1.tune)), device=dev)
            t1.decay += torch.as_tensor(rng.choice([-dfac, dfac], size=len(t1.decay)), device=dev)
            with torch.no_grad():
                P.apply(t1, var)
                af, inf = P.solve(x0=a0, tol=1e-12 if dt == torch.float64 else 1e-6, maxiter=2000)
            gf, _, _ = grads(P, af, t1, var, pp, occam=False)
            log(f"   U14 after {tag}: the full solve took {inf['iters']} iterations to {inf['resid'][-1]:.1e}")
            for k in (0, 5, 10, 20, 50, 100):
                with torch.no_grad():
                    P.apply(t1, var)
                    ak, ik = P.solve(x0=a0, tol=0.0, maxiter=k) if k > 0 else (a0, {"resid": [float("nan")]})
                gk, _, _ = grads(P, ak, t1, var, pp, occam=False)
                cells = []
                for n in ("tune", "inharm", "shift", "decay", "h", "gain", "log_noise", "log_kappa"):
                    nf = float(torch.linalg.norm(gf[n]))
                    if nf > 0:
                        cells.append(f"{n} {float(torch.linalg.norm(gk[n] - gf[n])) / nf:.1e}")
                log(f"      k = {k:3d} (residual {ik['resid'][-1]:.1e}): |g_k - g_full| / |g_full|: " + ", ".join(cells))
        del P
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--small_only", action="store_true")
    ap.add_argument("--big_only", action="store_true")
    ap.add_argument("--no_occam", action="store_true")
    args = ap.parse_args()
    {"check": cmd_check, "read": cmd_read}[args.cmd](args)

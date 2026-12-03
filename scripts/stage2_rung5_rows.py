"""Rung 5 of the night brief, the random rows in the predicted variance and the bridge admittance
(pianonn/stage2_rows.py). Checks, float64:

  kernel    the spreading kernel against a sinusoid's MDCT energy: the phase expectation exactly (a cos and a sin
            per frame) and a random-phase average over frames
  maps      known maps: one open key with one partial under a constant pedal; one strike's halo on one open partial
  coupling  coupled_modes against the 2 x 2 closed form over detunings 0-3 Hz: eigenvalues and the struck string's
            sound; its gradient against differences
  grads     the rows' laws and the admittance's parameters: the envelope gradient of the objective against central
            differences with the amplitudes solved again (rung 2's machinery), rung 1's small case
  time      the maps per minute of music on the 142 s piece
"""
import os, sys, time, math, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import grown_ctx as gc, stage2 as st2, stage2_rows as rw
from pianonn import grown_fit as gf

OUT = "runs/two_stage/rung5"
SR = st2.SR
NM = st2.NM


def logger():
    os.makedirs(OUT, exist_ok=True)
    fh = open(os.path.join(OUT, "rows_log.txt"), "a")
    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


def cmd_kernel(log, dev):
    log("== rows: the spreading kernel against a sinusoid's MDCT energy ==")
    M = st2.MDCT(dev)
    sp = rw.Spreader(dev)
    log(f"   the kernel (+-{rw.KW} bins, {sp.ngrid} offsets) holds {sp.cap.min():.6f}-{sp.cap.max():.8f} of a frame's energy")
    rng = np.random.default_rng(1)
    F = 200
    n = np.arange(F * NM)
    worst_exact, worst_main, worst_mc, totals = 0.0, 0.0, 0.0, []
    byf = []
    nf = 30
    for f in np.concatenate([[30.0, 60.0, 100.0, 200.0], rng.uniform(300.0, 11000.0, nf - 4)]):
        om = 2 * np.pi * f / SR
        x = torch.as_tensor(np.stack([np.sqrt(2) * np.cos(om * n), np.sqrt(2) * np.sin(om * n)]), device=dev)
        C = M.fwd(x)                                                  # [2, F, N]
        e = ((C[0] ** 2 + C[1] ** 2) / 2)[5:-5]                       # the phase expectation per frame (interior frames)
        k = sp.matrix([f])[0] * NM                                    # expected energy per bin for unit power
        main = k > 1e-3 * k.max()
        rel = torch.abs(e - k[None, :])[:, main] / k[None, main]
        ex = float(torch.abs(e - k[None]).sum(1).max() / k.sum())
        byf.append((f, ex, float(rel.max())))
        if f >= 300:
            worst_exact = max(worst_exact, ex)
            worst_main = max(worst_main, float(rel.max()))
        totals.append(float(e.sum(1).mean() / NM))
        # random phases (64 per frequency), each over 20 frames, averaged over the phases
        ph = torch.as_tensor(rng.uniform(0, 2 * np.pi, 64), device=dev)
        nn_ = torch.as_tensor(np.arange(30 * NM), device=dev)
        xr = np.sqrt(2) * torch.cos(om * nn_[None, :] + ph[:, None])
        er = (M.fwd(xr) ** 2)[:, 5:25].mean(0)                        # [20 frames, N], over the phases
        if f >= 300:
            worst_mc = max(worst_mc, float((torch.abs(er - k[None]).sum(1) / k.sum()).median()))
    log(f"   exact phase expectation, {nf} frequencies x {F - 10} frames: the frame's energy over N P "
        f"{min(totals):.6f}-{max(totals):.6f}; from 300 Hz up, largest sum |e - kernel| / sum kernel {worst_exact:.2e}, largest "
        f"relative error on the bins over 1e-3 of the peak {worst_main:.2e}")
    log("   by frequency (Hz: sum error, bin error): " + "; ".join(f"{f:.0f}: {a:.1e}, {b:.1e}" for f, a, b in sorted(byf)[:8]))
    log(f"   64 random phases x 20 frames, from 300 Hz up: median over frames of sum |e - kernel| / sum kernel, the largest over "
        f"frequencies {worst_mc:.2e} (sampling: a coefficient's energy over 64 phases has a relative sd of about sqrt(2 / 64) = 0.18)")


def toy_models(f=440.0, rate=1.5):
    m = gf.KeyModel(np.array([f]), np.array([rate]), np.array([0]), {64: np.array([1e-4])},
                    C0={0: np.array([[2e-4 + 0j]])}, gv={64: {0: 1.0}, 127: {0: 1.0}, 1: {0: 1.0}})
    return m


def cmd_maps(log, dev):
    log("== rows: known maps ==")
    F = 300
    T = F * NM
    # one open key (no strikes), one partial, the pedal down from the start
    models = {60: toy_models()}
    z = {"sustain_t": np.array([0.0]), "sustain_v": np.array([127.0])}
    pr = rw.PieceRows(np.zeros((0, 4)), z, models, F, dev)
    M = pr.to_map(pr.En_open)
    op = 1.0 / (1.0 + np.exp(-(127 - 64) / 4.0))                    # the openness at CC64 127 (c0 64, w 4)
    k = pr.Kmat[0]
    closed = F * NM * op * float(k.sum())
    got = float(M.sum())
    log(f"   open key 60, one partial at 440 Hz, pedal down throughout, {F} frames: map total {got:.10e}, closed form "
        f"F N openness sum(kernel) {closed:.10e}; relative {abs(got - closed) / closed:.1e}; the other registers hold "
        f"{float(M.sum() - M[st2.reg_of(60)].sum()):.1e}")
    # one strike on key 48 at frame 20, key 60 open (pedal down): the halo on key 60's partial
    models = {48: toy_models(130.8, 2.0), 60: toy_models(440.0, 1.5)}
    t_on = (20 + 1) * NM / SR
    notes = np.array([[48, t_on, t_on + 0.2, 64.0]])
    pr = rw.PieceRows(notes, z, models, F, dev)
    adm = rw.Admittance(dev, seed=3)
    H = pr.halo_energy(adm)                                           # [n_kp, F]
    i60 = int(pr.kp_of[60][0])
    Y = adm.Y(np.array([48]), np.array([60]), torch.tensor([440.0], dtype=torch.float64, device=dev))
    Y2 = float(torch.abs(Y[0]) ** 2)
    ps = float(models[48].q_for(64).sum())
    dt = NM / SR
    fr = np.arange(F)
    closed = ps * Y2 * NM * np.where(fr >= 20, np.exp(-2 * 1.5 * (fr - 20) * dt) * op ** (fr - 20), 0.0)
    # the carry multiplies by the openness each frame from the strike's frame on; the strike's own frame injects at op
    closed = closed * op
    got = H[i60].cpu().numpy()
    rel = np.max(np.abs(got - closed)) / np.max(closed)
    log(f"   halo: one strike on key 48 at frame 20, key 60 open: |Y|^2 {Y2:.3e}; energy per frame against the closed form "
        f"P_s |Y|^2 N exp(-2 rate t) openness^(n+1): largest error / peak {rel:.1e} over {F} frames; key 48's own partial "
        f"(sounding) gets {float(H[int(pr.kp_of[48][0])].abs().max()):.1e}")


def cmd_coupling(log, dev):
    log("== rows: the coupled modes against the 2 x 2 closed form ==")
    adm = rw.Admittance(dev, seed=5)
    keys = np.array([45, 57])
    worst_l, worst_x = 0.0, 0.0
    t = torch.linspace(0, 3.0, 3001, dtype=torch.float64, device=dev)
    for det in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0):
        f = torch.tensor([220.0, 220.0 + det], dtype=torch.float64, device=dev)
        s = torch.complex(-torch.tensor([1.0, 1.5], dtype=torch.float64, device=dev), 2 * math.pi * f)
        C = rw.coupling_matrix(adm, keys, f, torch.tensor([1.0, 1.0], dtype=torch.float64, device=dev))
        C = C * (2.0 / torch.abs(C[0, 1]))                            # |c12| = 2 rad/s (the size of a 0.3 Hz detuning)
        lam, Pn, beta = rw.coupled_modes(s, C)
        M = torch.diag(s) + C
        m11, m12, m21, m22 = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        r = torch.sqrt(((m11 - m22) / 2) ** 2 + m12 * m21)
        lc = torch.stack([(m11 + m22) / 2 + r, (m11 + m22) / 2 - r])
        a = torch.sort(lam.imag)[1]; b = torch.sort(lc.imag)[1]
        el = float(torch.max(torch.abs(lam[a] - lc[b])) / torch.max(torch.abs(lc)))
        x_gen = (beta[None, :] * torch.exp(lam[None, :] * t[:, None])).sum(1)
        lp, lm = lc[0], lc[1]
        x_cl = ((lp - m22) * torch.exp(lp * t) - (lm - m22) * torch.exp(lm * t)) / (lp - lm)
        ex = float(torch.max(torch.abs(x_gen - x_cl)) / torch.max(torch.abs(x_cl)))
        worst_l, worst_x = max(worst_l, el), max(worst_x, ex)
        log(f"   detuning {det:4.2f} Hz: normal modes {lam[a][0].imag / 2 / math.pi:.4f} / {lam[a][1].imag / 2 / math.pi:.4f} Hz, "
            f"decays {-lam[a][0].real:.3f} / {-lam[a][1].real:.3f} 1/s; eigenvalues against closed form {el:.1e}; struck string's "
            f"sound over 3 s {ex:.1e}")
    log(f"   largest: eigenvalues {worst_l:.1e}, struck string's sound {worst_x:.1e} (|c12| = 2 rad/s is larger than the "
        f"strings' own rates allow: a growing mode is that, not a fault of the solve)")
    # a passive size: each string's own bridge loss 2 g^2 Re Y_ii half its measured rate (g from that); the cross terms
    # with the same g; the diagonal left out (the measured rates hold it)
    for det in (0.0, 0.25, 1.0, 3.0):
        f = torch.tensor([220.0, 220.0 + det], dtype=torch.float64, device=dev)
        alpha = torch.tensor([1.0, 1.5], dtype=torch.float64, device=dev)
        s = torch.complex(-alpha, 2 * math.pi * f)
        Yd = torch.stack([adm.Y(np.array([k]), np.array([k]), f[i:i + 1])[0] for i, k in enumerate(keys)])
        g = torch.sqrt(0.5 * alpha / (2 * Yd.real))
        C = rw.coupling_matrix(adm, keys, f, g)
        lam, Pn, beta = rw.coupled_modes(s, C)
        log(f"   passive size, detuning {det:4.2f} Hz: |c12| {float(torch.abs(C[0, 1])):.3f} rad/s, decays "
            f"{-float(lam[0].real):.3f} / {-float(lam[1].real):.3f} 1/s (both positive: {bool((lam.real < 0).all())})")
    # its gradient: d/d log_fm[m] of the struck string's energy over 3 s, against differences
    f = torch.tensor([220.0, 220.4], dtype=torch.float64, device=dev)
    s = torch.complex(-torch.tensor([1.0, 1.5], dtype=torch.float64, device=dev), 2 * math.pi * f)
    alpha = torch.tensor([1.0, 1.5], dtype=torch.float64, device=dev)
    with torch.no_grad():
        Yd = torch.stack([adm.Y(np.array([k]), np.array([k]), f[i:i + 1])[0] for i, k in enumerate(keys)])
        gp = torch.sqrt(0.5 * alpha / (2 * Yd.real))                  # the passive size, as above
    def energy(adm_):
        C = rw.coupling_matrix(adm_, keys, f, gp)
        lam, Pn, beta = rw.coupled_modes(s, C)
        x = (beta[None, :] * torch.exp(lam[None, :] * t[:, None])).sum(1)
        return torch.sum(torch.abs(x) ** 2)
    m = int(np.argmin(np.abs(np.exp(adm.log_fm.cpu().numpy()) - 220.0)))
    adm.log_fm.requires_grad_(True)
    g = float(torch.autograd.grad(energy(adm), adm.log_fm)[0][m])
    adm.log_fm.requires_grad_(False)
    for eps in (1e-4, 1e-5, 1e-6):
        v = []
        for sg in (1, -1):
            with torch.no_grad():
                adm.log_fm[m] += sg * eps
                v.append(float(energy(adm)))
                adm.log_fm[m] -= sg * eps
        fd = (v[0] - v[1]) / (2 * eps)
        log(f"   gradient of the struck string's energy in board mode {m}'s log frequency ({np.exp(float(adm.log_fm[m])):.0f} Hz): "
            f"autograd {g:+.8e}, differences (step {eps:.0e}) {fd:+.8e}, rel {abs(fd - g) / abs(fd):.1e}")


def setup_rows(P, rows, rp, h, dev, log=None):
    """As scripts/stage2_rung2.py setup, with the rows' variance."""
    import stage2_rung2 as r2
    bb = st2.band_of_bins()
    e = (P.Y.to(torch.float64) ** 2).mean(dim=1).cpu().numpy()
    ln = np.array([[np.log(1e-4 * e[c, bb == b].mean()) for b in range(len(st2.OCT))] for c in range(2)])
    th = st2.Theta(P.st, h, dev, log_noise=ln, log_kappa=np.full((st2.NREG, len(st2.OCT)), np.log(1e-2)))
    var = rw.RowVariance(P, rows, rp)
    # the laws, given (not results): each row at the noise's median level where it has energy
    with torch.no_grad():
        Vn = st2.Variance.V(var, th)[0]
        for row, leaf in (("open", "open_law"), ("contact", "contact_law"), ("halo", "halo_law")):
            var.use = {row}
            en = var.row_energy(th)[0]
            nz = en > 0
            if nz.any():
                sc = float(torch.median(Vn[nz]) / torch.median(en[nz]))
                getattr(rp, leaf).add_(np.log(sc))
            if log:
                log(f"   {row}: law set to the noise's median where it has energy (x {sc:.2e}); {int(nz.sum())} coefficients")
        var.use = {"open", "contact", "halo"}
    with torch.no_grad():
        P.apply(th, var)
        P.probe_pass(var, want_E=True)
        P.apply(th, var)
        a0, i0 = P.solve(tol=1e-12, maxiter=4000)
        P.probe_pass(var, want_S=True)
        mu, nu = var.estep(th, P.Y - P.A(a0))
        P.apply(th, var)
        P.probe_pass(var)
        a0, i1 = P.solve(x0=a0, tol=1e-13, maxiter=4000)
    if log:
        log(f"   setup: first solve {i0['iters']} iterations; Student-t E-step: mean u {mu:.3f}, nu {nu:.2f}; second solve "
            f"{i1['iters']} iterations to {i1['resid'][-1]:.1e}")
    pp = st2.PathPrior(dev, r2.T60, st2.PathPrior.fit_s0(h, r2.T60, dev))
    return th, var, pp, a0


def cmd_grads(log, dev):
    import stage2_rung1 as r1
    import stage2_rung2 as r2
    log("== rows: gradients of the laws and the admittance against central differences (small case, float64) ==")
    models, damp = r1.load_bank()
    notes, ends, y, T = r1.load_piece(r1.P142, 73.0, 4.0)
    import json
    idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
    zf = np.load("data/maestro24k/" + idx[r1.P142]["midi"])
    z = {k: np.asarray(zf[k], float) for k in zf.files if k != "notes"}
    for k in ("sustain_t", "sostenuto_t", "soft_t"):
        z[k] = z[k] - 73.0
    D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
    h = r1.planted()
    P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64)
    rows = rw.PieceRows(notes[D.note_idx], z, models, P.F, dev)
    log(f"   {len(rows.kp_key)} partials of 88 keys; open-strings energy in {int((rows.En_open > 0).sum())} (partial, frame) "
        f"cells; re-strikes {len(rows.restrikes)}; pedal down in {int(rows.ped.sum())} of {P.F} frames")
    rp = rw.RowParams(dev, open_law=0.0, contact_law=0.0, halo_law=0.0, seed=0)
    th, var, pp, a0 = setup_rows(P, rows, rp, h, dev, log)
    # the envelope gradient in the rows' parameters
    rp.requires_grad_(True)
    parts = P.L_parts(a0, th, var, r2.WIDTHS, pp, occam=False)
    tot = sum(parts.values())
    names = list(rp.leaves())
    g = dict(zip(names, torch.autograd.grad(tot, [rp.get(n) for n in names], allow_unused=True)))
    rp.requires_grad_(False)
    with torch.no_grad():
        P.apply(th, var)
    r = sorted(set(int(x) for x in rows.kp_reg[np.isin(rows.kp_key, notes[:, 0].astype(int))]))
    fm = np.exp(rp.adm.log_fm.cpu().numpy())
    near = [int(np.argmin(np.abs(fm - f0))) for f0 in (110.0, 220.0, 440.0)]
    sel = {"open_law": [(r[0], 1, 2), (r[-1], 1, 4), (r[len(r) // 2], 1, 3)], "contact_law": [(2,), (4,)],
           "halo_law": [(2,), (4,)], "adm_log_fm": [(m,) for m in near], "adm_log_eta": [(m,) for m in near],
           "adm_c": [(near[0], 1, 0), (near[1], 1, 1), (near[2], 0, 2)], "adm_s": [(0,), (1,), (2,)]}
    eps0 = {"open_law": 1e-5, "contact_law": 1e-5, "halo_law": 1e-5, "adm_log_fm": 1e-6, "adm_log_eta": 1e-5, "adm_c": 1e-5,
            "adm_s": 1e-5}
    worst = {}
    for kind, ixs in sel.items():
        for ix in ixs:
            an = float(g[kind][ix]) if g[kind] is not None else 0.0
            line = []
            for eps in (eps0[kind], eps0[kind] / 10):
                v = []
                for sg in (1, -1):
                    with torch.no_grad():
                        rp.get(kind)[ix] += sg * eps
                    v.append(r2.L_value(P, th, var, pp, a0)[0])
                    with torch.no_grad():
                        rp.get(kind)[ix] -= sg * eps
                fd = (v[0] - v[1]) / (2 * eps)
                rel = abs(fd - an) / max(abs(fd), abs(an), 1e-300)
                line.append((eps, fd, rel))
            best = min(x[2] for x in line)
            worst[kind] = max(worst.get(kind, 0.0), best)
            log(f"   {kind:11s} {str(ix):12s} envelope {an:+.6e} | " + " | ".join(f"step {e:.0e}: {fd:+.6e} rel {rl:.1e}" for e, fd, rl in line))
    for kind, w in worst.items():
        log(f"   {kind}: largest relative error (the better of two steps) {w:.1e} -> {'pass' if w < 1e-4 else 'MISS'} (criterion 1e-4)")


def cmd_time(log, dev):
    import stage2_rung1 as r1
    import json
    log("== rows: time per minute of music, the 142 s piece (float32 maps) ==")
    models, damp = r1.load_bank()
    idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
    x = idx[r1.P142]
    zf = np.load("data/maestro24k/" + x["midi"])
    z = {k: np.asarray(zf[k], float) for k in zf.files}
    notes = z["notes"]
    T = int(x["duration"] * SR)
    F = -(-T // NM)
    mins = x["duration"] / 60
    t0 = time.perf_counter()
    rows = rw.PieceRows(notes, z, models, F, dev)
    t1 = time.perf_counter()
    log(f"   PieceRows (openness, sounding, re-strikes, the partials' kernels; CPU and GPU): {t1 - t0:.1f} s = {(t1 - t0) / mins:.2f} s per minute; "
        f"{len(rows.restrikes)} re-strikes of {len(notes)} strikes")
    def tm(fn, n=3):
        torch.cuda.synchronize(); a = time.perf_counter()
        for _ in range(n):
            out = fn()
        torch.cuda.synchronize(); return (time.perf_counter() - a) / n, out
    adm = rw.Admittance(dev)
    for name, fn in (("open map (both pedal states)", lambda: (rows.to_map(rows.En_open.float()))),
                     ("contact map", lambda: rows.to_map(rows.En_contact.float())),
                     ("halo energy (admittance, recursion)", lambda: rows.halo_energy(adm)),
                     ("halo map", lambda: rows.to_map(rows.halo_energy(adm).float()))):
        dt, _ = tm(fn)
        log(f"   {name}: {dt * 1e3:.0f} ms = {dt / mins * 1e3:.0f} ms per minute")
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    adm.log_fm.requires_grad_(True)
    t0 = time.perf_counter()
    Hh = rows.halo_energy(adm)
    s = rows.to_map(Hh).sum()
    s.backward()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    log(f"   halo energy and map with its backward in the admittance: {dt:.2f} s = {dt / mins:.2f} s per minute; peak "
        f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="+")
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.25)
    log = logger()
    for c in args.cmd:
        {"kernel": cmd_kernel, "maps": cmd_maps, "coupling": cmd_coupling, "grads": cmd_grads, "time": cmd_time}[c](log, dev)

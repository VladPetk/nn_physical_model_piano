"""The path checks of 2026-12-03 (docs/two_stage_plan_results.md, step 1a): why rung 6's path did not move from the
unit impulse. On rung 6's first piece, with the fit's weights, gain and tail prior (`stage2_rung6.path_step`'s own
operators: path_normal, path_precond, path_corr).

  1. the solver: the path's conjugate gradients with the TRUE register signals (the stems summed per register) on the
     planted mix less the pedal stem. The right answer is the planted responses (per register, the energy-weighted
     mean over its keys; the key's own 9 % of the tail is not recoverable). Criteria (mine, set before the run): after
     100 iterations the direct part's relative error under 0.3 and the tail's energy per band within 3 dB of the
     planted; and the record of what 5 iterations (the run's budget per step) do.
  2. absorption: at the fit, the path problem's gradient r = b - H h with x from the fit's amplitudes, relative to b,
     against the same with the true x at the unit impulse; then the same conjugate gradients with the fit's x for 100
     iterations (would more iterations have moved the path?).
"""
import os, sys, time, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch
from scipy.signal import oaconvolve
import stage2_rung6 as r6
import stage2_rung1 as r1
from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc, stage2_rows as rw

OUT = "runs/two_stage/path_check"
os.makedirs(OUT, exist_ok=True)
log = r6.logger("log.txt", OUT)
SR, HL, DIRECT, OCT = r6.SR, r6.HL, r6.DIRECT, r6.OCT
dev = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(0.6)
dt = torch.float32
ITERS, SNAPS = 100, (5, 20, 50, 100)


def band_energy(h, n=1 << 15):
    """energy per octave band of h (last axis), summed over the leading axes"""
    H = (np.abs(np.fft.rfft(h, n)) ** 2).reshape(-1, n // 2 + 1).sum(0)
    f = np.fft.rfftfreq(n, 1 / SR)
    out = []
    for c in OCT:
        lo = 0.0 if c == OCT[0] else c / np.sqrt(2)
        hi = SR / 2 + 1 if c == OCT[-1] else c * np.sqrt(2)
        out.append(H[(f >= lo) & (f < hi)].sum())
    return np.array(out)


def gauge(h):
    e = (h[:, :, :DIRECT] ** 2).sum((0, 2))
    return h * torch.sqrt(2.0 / torch.clamp(e, min=1e-300))[None, :, None]


def describe(h, ref, live, tag):
    """h, ref [2, 8, HL] numpy (both gauged to direct energy 2 per register): per register the reflections' energy
    (samples 1..720 re sample 0, left), the tail re the direct part, the direct part's relative error against ref, and
    the tail's energy per octave band over ref's (dB)."""
    log(f"      {tag}: per register: reflections (1..720 re sample 0, L) fitted / planted | tail re direct fitted / planted | "
        f"direct part's relative error | tail per octave band, fitted over planted (dB)")
    for r in range(8):
        if not live[r]:
            log(f"         register {r}: no key of it played; left at the start")
            continue
        hf, hr = h[:, r], ref[:, r]
        refl = lambda v: 10 * np.log10((v[0, 1:DIRECT] ** 2).sum() / v[0, 0] ** 2 + 1e-300)
        tail = lambda v: 10 * np.log10((v[:, DIRECT:] ** 2).sum() / (v[:, :DIRECT] ** 2).sum() + 1e-300)
        rel = np.linalg.norm(hf[:, :DIRECT] - hr[:, :DIRECT]) / np.linalg.norm(hr[:, :DIRECT])
        bt = 10 * np.log10((band_energy(hf[:, DIRECT:]) + 1e-300) / (band_energy(hr[:, DIRECT:]) + 1e-300))
        log(f"         register {r}: {refl(hf):6.1f} / {refl(hr):5.1f} dB | {tail(hf):7.1f} / {tail(hr):5.1f} dB | {rel:.3f} | "
            + " ".join(f"{v:+6.1f}" for v in bt))


def grad_parts(P, X, h, Y, pp):
    """b and r = b - H h of the path's problem, as path_step starts it."""
    with torch.no_grad():
        g = P.mdct.inv(P.weight(Y.to(torch.float64)) * P.gain.to(torch.float64)[:, None, None])[:, :P.T]
        b = r6.path_corr(g, X, h.shape[-1], P.path.nf)
        r = b - r6.path_normal([P], [X], h, pp)
    return b, r


def report_grad(b, r, live, tag):
    nb, nr = float(torch.linalg.norm(b)), float(torch.linalg.norm(r))
    log(f"   {tag}: |b| {nb:.3e}, |r| {nr:.3e}, |r|/|b| {nr / nb:.3e}")
    for part, sl in (("direct", slice(0, DIRECT)), ("tail", slice(DIRECT, None))):
        bp, rp_ = b[..., sl], r[..., sl]
        per = " ".join(f"{float(torch.linalg.norm(rp_[:, i])) / max(float(torch.linalg.norm(bp[:, i])), 1e-300):.2e}" if live[i] else "  -   "
                       for i in range(8))
        log(f"      {part}: |r|/|b| {float(torch.linalg.norm(rp_)) / max(float(torch.linalg.norm(bp)), 1e-300):.3e}; per register {per}")


def cg(P, X, Y, h_init, pp, iters, snaps, tag, ref, live):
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
        log(f"   {tag}: |r|/|b| at the start {float(torch.linalg.norm(r)) / nb:.3e}")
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
                log(f"      iteration {it}: |r|/|b| {float(torch.linalg.norm(r)) / nb:.3e} ({(time.perf_counter() - t0) / it:.2f} s per iteration)")
            if it in snaps:
                describe(gauge(h).cpu().numpy(), ref, live, f"after {it} iterations, gauged")
    return h


def build():
    """The piece with the fit's numbers, weights and gain; the true register signals, the mix less the pedal stem, the
    planted answer per register (gauged), the fit's register signals and path, the tail prior."""
    log("== path check (2026-12-03): rung 6's path step on its first piece, the fit's weights, gain and tail prior ==")
    if len(sys.argv) > 1:
        log("   " + " ".join(sys.argv[1:]))
    pid = r6.PIECES[0]
    fit = torch.load(os.path.join(r6.OUT, "fit.pt"), weights_only=False)
    pc = fit["pieces"][0]
    assert pc["pid"] == pid
    models, damp = r1.load_bank()
    allk = r6.AllKeys(models)
    h0 = np.zeros((2, 8, HL)); h0[:, :, 0] = 1.0
    th = sc.CtxTheta(allk, h0, dev, damp0=damp)
    for n in type(th).KINDS:
        setattr(th, n, fit["theta"][n].to(dev).clone())
    rp = rw.RowParams(dev)
    for n, t in fit["rows"].items():
        rp._set(n, t.to(dev).clone())
    y = np.load(os.path.join(r6.OUT, f"{pid}_y.npy")).astype(np.float64)
    z = dict(np.load(os.path.join(r6.OUT, f"{pid}_midi.npz")))
    notes = z["notes"]
    T = y.shape[1]
    ctl = sc.Ctl(z)
    D = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    assert np.array_equal(np.asarray(D.on), np.asarray(pc["on"])), "the design's onsets differ from the fit's"
    st = sc.CtxStrikes(D, notes, ctl, dev, dt, damp=damp)
    kind, reg, tt = sc.noise_events(notes, ctl, T)
    P = st2.Piece(D, y, h0, np.ones((1, 1)), dev, dt, st=st)
    P.ev = sc.Events(kind, reg, tt, T, dev, dt)
    P.att = sc.AttackWaves(D, dev, dt)
    P.att_theta = th
    th.attach(D, ctl)
    rows = rw.PieceRows(notes, z, models, P.F, dev)
    var = rw.RowVariance(P, rows, rp)
    var.use_attack = True
    th.log_noise, th.gain = pc["log_noise"].to(dev), pc["gain"].to(dev)
    log(f"   built {pid[-20:]}: {T / SR:.0f} s, {D.S} strikes, {D.N} columns; GPU {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    t0 = time.perf_counter()
    with torch.no_grad():
        P.apply(th, var)
        P.probe_pass(var, want_E=True, want_blocks=False)        # kappa's prior-predictive map, as the run's start
        P.apply(th, var)
    lw = P.lw.to(torch.float64)
    log(f"   the weights at the fit ({time.perf_counter() - t0:.0f} s): ll spans {float(lw[0].min()):.3e} to {float(lw[0].max()):.3e} "
        f"(ratio {float(lw[0].max() / lw[0].min()):.1e}); gain {P.gain.cpu().numpy().round(3)}; the fitted path's energy outside "
        f"sample 0: {10 * np.log10(float((th.h[:, :, 1:] ** 2).sum() / (th.h[:, :, 0] ** 2).sum()) + 1e-300):.1f} dB")
    pp = st2.PathPrior(dev, r6.T60, r6.session_log_s0(dev))

    # the true register signals and the mix less the pedal stem; the planted answer per register
    resp = np.load(os.path.join(r6.OUT, "responses.npy"))                              # [88, 2, HL]
    x_true = np.zeros((8, T))
    ek = {}
    for k in np.unique(notes[:, 0]).astype(int):
        s = np.load(os.path.join(r6.STEMS, pid, f"key{k}.npy")).astype(np.float64).mean(1)
        assert len(s) >= T
        x_true[r6.reg_of(k)] += s[:T]
        ek[k] = float(np.sum(s[:T] ** 2))
    ped = np.load(os.path.join(r6.STEMS, pid, "pedal.npy")).astype(np.float64).mean(1)
    hm = resp.mean(0)
    y_nop = y.copy()
    for c in range(2):
        y_nop[c] -= oaconvolve(ped, hm[c])[:T]
    live = np.array([(x_true[r] ** 2).sum() > 0 for r in range(8)])
    ref = np.zeros((2, 8, HL))
    for r in range(8):
        ks = [k for k in ek if r6.reg_of(k) == r]
        if not ks:
            continue
        w = np.array([ek[k] for k in ks]); w /= w.sum()
        ref[:, r] = np.tensordot(w, resp[[k - 21 for k in ks]], axes=(0, 0))
    ref = gauge(torch.as_tensor(ref)).numpy()
    log(f"   registers with keys played: {live.astype(int).tolist()}; the planted answer per register is the energy-weighted mean of "
        f"its keys' responses; the pedal stem (through the mean response) taken out of the mix; the register signals' energies "
        + " ".join(f"{10 * np.log10((x_true[r] ** 2).sum() + 1e-300):.1f}" for r in range(8)) + " dB")
    describe(ref, ref, live, "the planted answer against itself (its own numbers)")
    X_true = torch.as_tensor(x_true, dtype=torch.float64, device=dev)
    Y_nop = P.mdct.fwd(P.pad(torch.as_tensor(y_nop, dtype=dt, device=dev)))
    h_imp = torch.as_tensor(h0, dtype=torch.float64, device=dev)

    # the preconditioner's scalars
    d = torch.zeros(2, 8, dtype=torch.float64, device=dev)
    with torch.no_grad():
        Xm = P.mdct.fwd(P.pad(X_true)) ** 2
        for c in (0, 1):
            d[c] = float(P.gain[c]) ** 2 * torch.einsum("fn,rfn->r", lw[2 * c], Xm)
        del Xm
    log("   the preconditioner's scalar per channel and register (path_precond's d), true x: "
        + " ".join(f"{float(v):.2e}" for v in d[0]) + " | " + " ".join(f"{float(v):.2e}" for v in d[1]))

    a = pc["a"].to(dev)
    with torch.no_grad():
        x_fit = (P.st.synth(a[:P.D.N]) + P.ev.synth(a[P.D.N:])).to(torch.float64)
    log(f"   the fit's register signals' energies " + " ".join(f"{10 * np.log10(float((x_fit[r] ** 2).sum()) + 1e-300):.1f}" for r in range(8))
        + " dB (the true ones above)")
    h_fit = th.h.detach().to(torch.float64).clone()
    return dict(P=P, th=th, pp=pp, X_true=X_true, Y_nop=Y_nop, x_fit=x_fit, h_fit=h_fit, h_imp=h_imp, ref=ref, live=live, d=d, lw=lw)


def main():
    B = build()
    P, pp, X_true, Y_nop, x_fit, h_fit, h_imp, ref, live = (B[k] for k in ("P", "pp", "X_true", "Y_nop", "x_fit", "h_fit", "h_imp", "ref", "live"))
    # ---- 2. the gradients at the fit and at the truth
    b, r = grad_parts(P, x_fit, h_fit, P.Y, pp)
    report_grad(b, r, live, "gradient at the fit (x from the fit's amplitudes, h the fit's, the data less the attacks)")
    b, r = grad_parts(P, X_true, h_imp, Y_nop, pp)
    report_grad(b, r, live, "gradient at the unit impulse with the true x (the mix less the pedal stem)")
    b, r = grad_parts(P, X_true, gauge(torch.as_tensor(ref, dtype=torch.float64, device=dev)) / float(P.gain[0]), Y_nop, pp)
    report_grad(b, r, live, "gradient at the planted answer (over the gain) with the true x: the residual the answer leaves")

    # ---- 1. the solver with the true x
    h1 = cg(P, X_true, Y_nop, h_imp, pp, ITERS, SNAPS, "1. conjugate gradients with the true x from the unit impulse", ref, live)
    np.save(os.path.join(OUT, "h_true_x.npy"), gauge(h1).cpu().numpy().astype(np.float32))

    # ---- 2b. the same with the fit's x
    h2 = cg(P, x_fit, P.Y, h_fit, pp, ITERS, SNAPS, "2b. conjugate gradients with the fit's x from the fit's path", ref, live)
    np.save(os.path.join(OUT, "h_fit_x.npy"), gauge(h2).cpu().numpy().astype(np.float32))
    log("   done")


if __name__ == "__main__":
    main()

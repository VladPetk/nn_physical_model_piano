"""Rung 5 of the night brief, the damper row and the generic pedal decay (pianonn/stage2_ctx.py CtxStrikes, CtxTheta).

  exact   the columns against independent definitions: (1) no pedal, the bank's damper rate, no delay: against
          grown_fit.modal_render; (2) synth and analyse adjoint, with pedal, half pedal and a latch; (3) a half pedal
          held constant: the closed form; (4) the pedal factor phi under a pedal held 0.3-0.9 s: against a row-wise
          numpy build (exactness) and the continuous definition (the rows' 43 ms granularity, reported); (5) the
          sostenuto latch: likewise
  grad    the new parameters' envelope gradients against central differences on rung 1's small case (float64)
  release the form against Pianoteq's release takes (docs/pianoteq.md 2): per register one key, its six release takes
          (holds 0.1 / 0.3 / 1 s at velocities 40 and 90), the strike's amplitudes solved under the bank prior and the
          damper rate and delay fitted per key by the objective (a grid); read: the model's level after the release
          against the take's, per 30 ms over 0-300 ms
"""
import os, sys, time, json, math, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch
import soundfile as sf

from pianonn import grown_ctx as gc, grown_fit as gf, stage2 as st2, stage2_ctx as sc
import stage2_rung1 as r1
import stage2_rung2 as r2

OUT = "runs/two_stage/rung5"
SR = st2.SR


def logger(name="log.txt"):
    os.makedirs(OUT, exist_ok=True)
    fh = open(os.path.join(OUT, name), "a")
    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


class Z(dict):
    pass


def ctl_of(sus=(), sos=(), soft=()):
    z = Z()
    for name, ev in (("sustain", sus), ("sostenuto", sos), ("soft", soft)):
        z[name + "_t"] = np.array([e[0] for e in ev], float)
        z[name + "_v"] = np.array([e[1] for e in ev], float)
    return sc.Ctl(z)


def one_strike(models, damp, key, on, off, T, ctl, dev, **lay):
    notes = np.array([[key, on, off, 64.0]])
    D = gc.Design(T, notes, notes[:, 2].copy(), {key: models[key]}, {}, 1e-6, attack=False)
    st = sc.CtxStrikes(D, notes, ctl, dev, torch.float64, damp={key: damp[key]}, **lay)
    return D, st


def cmd_exact(args):
    log = logger()
    log("== rung 5, the damper row and the pedal factor: exactness of the columns ==")
    dev = torch.device("cuda")
    models, damp = r1.load_bank()
    key, on, off, T = 60, 0.1, 0.6, int(4.0 * SR)
    m = models[key]
    rng = np.random.default_rng(1)
    A = (rng.normal(size=m.K) + 1j * rng.normal(size=m.K)) * np.sqrt(m.q_for(64))
    # (1) against modal_render
    D, st = one_strike(models, damp, key, on, off, T, ctl_of(), dev)
    a = torch.as_tensor(D.from_bank([A]), device=dev)
    y = st.synth(a)[st2.reg_of(key)].cpu().numpy()
    ref = gf.modal_render(m, A, T, int(D.on[0]), end=off - on, damp=damp[key])
    e1 = np.max(np.abs(y - ref)) / np.sum(np.abs(A))
    log(f"   (1) no pedal: max |synth - modal_render| / sum |A| = {e1:.1e} (the cut tails' bound 1e-4) -> {'pass' if e1 < 1e-4 else 'MISS'}")
    # (2) adjoint with pedal, half pedal and a latch
    notes = np.array([[60, 0.1, 0.5, 70], [64, 0.3, 1.2, 50], [60, 0.9, 1.0, 90], [67, 0.2, 0.6, 40]], float)
    ctl = ctl_of(sus=[(0.0, 0), (0.4, 100), (0.8, 40), (1.3, 0)], sos=[(0.0, 0), (0.35, 127), (1.1, 0)])
    D2 = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    st2_ = sc.CtxStrikes(D2, notes, ctl, dev, torch.float64, damp=damp, c0=np.full(8, 50.0), w=np.full(8, 6.0),
                         delay=np.full(8, 0.01), phi={k: np.full(D2.kd[k]["K"], 0.7) for k in D2.kd})
    av = torch.as_tensor(rng.normal(size=D2.N) + 1j * rng.normal(size=D2.N), device=dev)
    g = torch.randn(st2.NREG, T, dtype=torch.float64, device=dev)
    lhs = float(torch.sum(g * st2_.synth(av)))
    rhs = float(torch.real(torch.vdot(st2_.analyse(g), av)))
    e2 = abs(lhs - rhs) / abs(lhs)
    log(f"   (2) adjoint with pedal, half pedal, latch, delay and phi: relative mismatch {e2:.1e} -> {'pass' if e2 < 1e-10 else 'MISS'}")
    # columns() against synth for one strike of that case
    s = 1
    aa = torch.zeros(D2.N, dtype=torch.complex128, device=dev)
    aa[D2.off[s]:D2.off[s + 1]] = av[D2.off[s]:D2.off[s + 1]]
    ys = st2_.synth(aa)[st2.reg_of(int(D2.key[s]))]
    cols = st2_.columns(s)
    yc = torch.zeros(T, dtype=torch.float64, device=dev)
    seg = torch.real(av[D2.off[s]:D2.off[s + 1]] @ cols)
    o = int(D2.on[s]); n = min(seg.shape[0], T - o)
    yc[o:o + n] = seg[:n]
    e2b = float(torch.max(torch.abs(ys - yc)) / torch.max(torch.abs(ys)))
    log(f"   (2b) columns() against synth for strike 1: {e2b:.1e} -> {'pass' if e2b < 1e-10 else 'MISS'}")
    # (3) half pedal held: closed form
    D3, st3 = one_strike(models, damp, key, on, off, T, ctl_of(sus=[(0.0, 40)]), dev, c0=np.full(8, 40.0), w=np.full(8, 4.0))
    C3 = st3.columns(0).cpu().numpy()
    lam = D3.kd[key]["lam"]
    tau = np.arange(C3.shape[1])
    er = (off - on) * SR
    dfac = 1 - 1 / (1 + np.exp(0.0))
    ref3 = np.exp(lam[:, None] * tau[None, :] - damp[key] / SR * dfac * np.maximum(tau - er, 0)[None, :])
    Lc = st3.L[D3.off[0]:D3.off[1]]
    msk = (tau[None, :] // st2.BLK) * st2.BLK < Lc[:, None]
    e3 = np.max(np.abs(C3 - np.where(msk, ref3, 0))) / np.max(np.abs(ref3))
    log(f"   (3) half pedal (CC64 40, c0 40: d = 0.5) held: columns against exp(lam tau - d delta (tau - er)): {e3:.1e} -> {'pass' if e3 < 1e-10 else 'MISS'}")
    # (4) the pedal factor
    ctl4 = ctl_of(sus=[(0.0, 0), (0.3, 100), (0.9, 0)])
    phi = np.full(m.K, 0.5)
    D4, st4 = one_strike(models, damp, key, on, 2.5, T, ctl4, dev, phi={key: phi})
    C4 = st4.columns(0).cpu().numpy()
    tau = np.arange(C4.shape[1])
    rate = D4.kd[key]["rate"] / SR
    w_ = D4.kd[key]["lam"].imag
    rows = tau // st2.BLK
    mid = (int(D4.on[0]) + (np.arange(rows.max() + 1) + 0.5) * st2.BLK) / SR
    pedrow = sc.step_value(ctl4.sus_t, ctl4.sus_v, mid) >= 64
    nped_rows = np.concatenate([[0], np.cumsum(pedrow)])[:-1] * st2.BLK
    nped = nped_rows[rows] + np.where(pedrow[rows], tau - rows * st2.BLK, 0)
    d0 = 1 - 1 / (1 + np.exp(-(0.0 - 64.0) / 4.0))
    er4 = (2.5 - on) * SR
    Dd = damp[key] / SR * d0 * np.maximum(tau - er4, 0)
    ref4 = np.exp(1j * w_[:, None] * tau[None, :] - rate[:, None] * (tau[None, :] + (phi - 1)[:, None] * nped[None, :]) - Dd[None, :])
    Lc = st4.L[D4.off[0]:D4.off[1]]
    msk = (rows[None, :] * st2.BLK) < Lc[:, None]
    e4 = np.max(np.abs(C4 - np.where(msk, ref4, 0))) / np.max(np.abs(ref4))
    tt = (int(D4.on[0]) + tau) / SR
    nped_c = np.cumsum(sc.step_value(ctl4.sus_t, ctl4.sus_v, tt) >= 64) - (sc.step_value(ctl4.sus_t, ctl4.sus_v, tt) >= 64)
    ref4c = np.exp(1j * w_[:, None] * tau[None, :] - rate[:, None] * (tau[None, :] + (phi - 1)[:, None] * nped_c[None, :]) - Dd[None, :])
    e4c = np.max(np.abs(np.abs(np.where(msk, ref4c, 0)) - np.abs(C4)), 1) / np.max(np.abs(ref4c), 1)
    log(f"   (4) the pedal factor (phi 0.5, pedal 0.3-0.9 s): against the row-wise build {e4:.1e} -> {'pass' if e4 < 1e-10 else 'MISS'}; "
        f"against the continuous pedal (the rows' granularity, reported): envelope error up to {e4c.max():.1e} of the mode's peak")
    # (5) sostenuto latch: key held when CC66 goes down at 0.2 s, released at 0.4 s, CC66 up at 1.0 s
    D5, st5 = one_strike(models, damp, key, 0.1, 0.4, T, ctl_of(sos=[(0.2, 127), (1.0, 0)]), dev)
    C5 = st5.columns(0).cpu().numpy()
    tau = np.arange(C5.shape[1])
    rows = tau // st2.BLK
    nr = rows.max() + 1
    mid = (int(D5.on[0]) + (np.arange(nr) + 0.5) * st2.BLK) / SR
    latched = (mid >= 0.2) & (mid < 1.0)
    er = 0.3 * SR
    tb = np.arange(nr) * st2.BLK
    sb = np.clip(er - tb, 0, st2.BLK)
    d0 = 1 - 1 / (1 + np.exp(-(0.0 - 64.0) / 4.0))
    dl = np.where((sb < st2.BLK) & ~latched, damp[key] / SR * d0, 0.0)
    Dcum = np.concatenate([[0], np.cumsum(dl * (st2.BLK - sb))])[:-1]
    Dt = Dcum[rows] + dl[rows] * np.maximum(tau - tb[rows] - sb[rows], 0)
    dl_row = dl
    lam = D5.kd[key]["lam"]
    ref5 = np.exp(lam[:, None] * tau[None, :] - Dt[None, :])
    Lc = st5.L[D5.off[0]:D5.off[1]]
    msk = (rows[None, :] * st2.BLK) < Lc[:, None]
    e5 = np.max(np.abs(C5 - np.where(msk, ref5, 0))) / np.max(np.abs(ref5))
    first_damped = int(np.nonzero(dl_row > 0)[0][0]) if (dl_row > 0).any() else -1
    log(f"   (5) sostenuto latch (held at CC66 down 0.2 s, released 0.4 s, CC66 up 1.0 s): against the row-wise build {e5:.1e} "
        f"-> {'pass' if e5 < 1e-10 else 'MISS'}; damping starts at {(int(D5.on[0]) + first_damped * st2.BLK) / SR:.3f} s (the latch ends at 1.000 s; rows of 43 ms)")


def load_window(pid, t0, dur):
    notes, ends, y, T = r1.load_piece(pid, t0, dur)
    idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
    z = np.load("data/maestro24k/" + idx[pid]["midi"])
    zz = Z()
    for nm in ("sustain", "sostenuto", "soft"):
        t, v = np.asarray(z[nm + "_t"], float) - t0, np.asarray(z[nm + "_v"], float)
        keep = t < dur
        # the value in force at the window's start
        before = np.nonzero(t <= 0)[0]
        v0 = v[before[-1]] if len(before) else 0.0
        t, v = t[keep & (t > 0)], v[keep & (t > 0)]
        zz[nm + "_t"] = np.concatenate([[0.0], t])
        zz[nm + "_v"] = np.concatenate([[v0], v])
    return notes, y, T, sc.Ctl(zz)


def ctx_piece(pid, t0, dur, models, damp, dev, dtype, h, delay=0.0):
    notes, y, T, ctl = load_window(pid, t0, dur)
    D = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    st = sc.CtxStrikes(D, notes, ctl, dev, dtype, damp=damp, delay=np.full(st2.NREG, delay))
    P = st2.Piece(D, y, h, np.ones((1, 1)), dev, dtype, st=st)
    return P, notes, ctl


def cmd_grad(args):
    log = logger()
    log("== rung 5, the damper row and the pedal factor: gradients against central differences (small case, float64) ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.3)
    models, damp = r1.load_bank()
    h = r1.planted()
    # the landing delay at 10.3 ms (247.2 samples): with no delay every release falls on a sample, where the objective
    # has a kink in the delay (the envelope starts at a sample); a check needs a point where the derivative exists
    P, notes, ctl = ctx_piece(r1.P142, 73.0, 4.0, models, damp, dev, torch.float64, h, delay=0.0103)
    c64 = sc.step_value(ctl.sus_t, ctl.sus_v, notes[:, 2])
    log(f"   {P.D.S} strikes; CC64 at their releases: {np.round(np.percentile(c64, [0, 50, 100]), 0)}")
    mk = lambda **kw: sc.CtxTheta(P.st, h, dev, damp0=damp, **kw)
    th, var, pp, a0 = r2.setup(P, h, dev, log, make_theta=mk)
    with torch.no_grad():
        P.st.synth(a0, keep_level=True)
        th.damp_level += 0.05                             # a level term that is not zero, so that its gradient is seen
        P.apply(th, var)
        a0, _ = P.solve(x0=a0, tol=1e-13, maxiter=3000)
    g, _, _ = r2.grads(P, a0, th, var, pp, occam=False)
    keys_rel = sorted(set(int(k) for k, c in zip(notes[:, 0], c64) if c < 64))
    kk = [th.kidx[k] for k in keys_rel[:3]] or [0]
    regs = sorted(set(st2.reg_of(k) for k in notes[:, 0].astype(int)))
    sel = {"log_damp": [(i,) for i in kk], "damp_c0": [(r,) for r in regs[:2]], "damp_logw": [(r,) for r in regs[:2]],
           "damp_delay": [(r,) for r in regs[:2]], "damp_level": [(r,) for r in regs[:2]],
           "log_phi": [(i,) for i in range(len(th.kc)) if th.kc[i][0] == int(notes[0, 0])][:3]}
    eps = {"log_damp": 1e-5, "damp_c0": 1e-4, "damp_logw": 1e-5, "damp_delay": 1e-6, "damp_level": 1e-4, "log_phi": 1e-5}
    worst = {}
    for kind, ixs in sel.items():
        if args.only and kind not in args.only:
            continue
        for ix in ixs:
          for ek in (args.eps or [eps[kind]]):
            vals = []
            for sgn in (1, -1):
                t2 = th.copy()
                getattr(t2, kind)[ix] += sgn * ek
                vals.append(r2.L_value(P, t2, var, pp, a0)[0])
            fd = (vals[0] - vals[1]) / (2 * ek)
            an = float(g[kind][ix])
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-300)
            worst[kind] = max(worst.get(kind, 0.0), rel)
            log(f"   {kind:10s} {str(ix):6s} step {ek:.0e}: envelope {an:+.6e}  differences {fd:+.6e}  rel {rel:.1e}")
    for k, w in worst.items():
        log(f"   {k}: largest relative error {w:.1e} -> {'pass' if w < 1e-4 else 'MISS'} (criterion 1e-4)")


NOTES = "data/pianoteq/steinway_d_dry"


def release_piece(key):
    """The key's six release takes, one after the other, as one stereo piece (both channels their mean: decision, the
    check is the damper's form on single notes). Returns notes [6, 4], y [2, T], T, the takes' (onset, release, end)."""
    idx = [d for d in json.load(open(os.path.join(NOTES, "index.json"))) if d["set"] == "release" and d["key"] == key]
    ys, notes, spans, t = [], [], [], 0
    for d in idx:
        x, sr = sf.read(os.path.join(NOTES, d["file"]), start=d["start"], frames=d["length"], dtype="float64", always_2d=True)
        assert sr == SR
        m = x.mean(1)
        ys.append(m)
        on = t + d["note_on"]
        notes.append([key, on / SR, (on + int(d["hold"] * SR)) / SR, d["vel"]])
        spans.append((on, on + int(d["hold"] * SR), t + len(m)))
        t += len(m)
    y = np.concatenate(ys)
    return np.array(notes), np.stack([y, y]), len(y), spans


def cmd_release(args):
    log = logger()
    log("== rung 5, the damper row against Pianoteq's release takes (one key per register, 6 takes each) ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.3)
    models, damp = r1.load_bank()
    h = np.zeros((2, st2.NREG, 1)); h[:, :, 0] = 1.0
    for key in args.keys:
        notes, y, T, spans = release_piece(key)
        D = gc.Design(T, notes, notes[:, 2].copy(), {key: models[key]}, {}, 1e-6, attack=False)
        st = sc.CtxStrikes(D, notes, sc.Ctl(None), dev, torch.float64, damp={key: max(damp[key], 0.05)})
        P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64, st=st)
        mk = lambda **kw: sc.CtxTheta(P.st, h, dev, damp0={key: max(damp[key], 0.05)}, **kw)
        th, var, pp, a0 = r2.setup(P, h, dev, None, make_theta=mk)
        pp = None
        r = st2.reg_of(key)
        best = None
        grid_d = np.log(max(damp[key], 0.05)) + np.log([0.25, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0])
        grid_t = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
        for ld in grid_d:
            for dt in grid_t:
                t2 = th.copy()
                t2.log_damp[0] = ld
                t2.damp_delay[r] = dt
                v, _ = r2.L_value(P, t2, var, pp, a0, tol=1e-9)
                if best is None or v > best[0]:
                    best = (v, ld, dt)
        t2 = th.copy(); t2.log_damp[0] = best[1]; t2.damp_delay[r] = best[2]
        with torch.no_grad():
            P.apply(t2, var)
            a, _ = P.solve(x0=a0, tol=1e-9, maxiter=3000)
            ym = P.mdct.inv(P.A(a))[0, :T].cpu().numpy()
        rows = []
        for on, off, end in spans:
            lv = []
            for w0 in np.arange(0, 0.3, 0.03):
                a_, b_ = off + int(w0 * SR), off + int((w0 + 0.03) * SR)
                lv.append(10 * np.log10(np.mean(ym[a_:b_] ** 2) / np.mean(y[0, a_:b_] ** 2)))
            rows.append(lv)
        rows = np.array(rows)
        med = np.median(rows, 0)
        e150 = np.max(np.abs(med[:5]))
        log(f"   key {key}: the bank's damper rate {damp[key]:.1f}/s (the takes' level slope over 0-150 ms); fitted rate "
            f"{np.exp(best[1]):.1f}/s, landing delay {best[2] * 1e3:.0f} ms (grid). Model over take after the release, median "
            f"of 6, per 30 ms from 0: " + " ".join(f"{v:+.1f}" for v in med) + f" dB; |0-150 ms| max {e150:.1f} dB -> "
            f"{'pass' if e150 <= 1.0 else 'MISS'} (criterion, mine: 1 dB)")


def cmd_psi(args):
    """The damper per partial (psi): (6) columns against the closed form; (6b) synth against columns, on a key whose
    fully damped rows take the Chebyshev expansion and on one with a high rate (made per mode directly); (6c) the
    adjoint with pedal, latch and psi; (7) log psi's envelope gradient against central differences."""
    log = logger()
    log("== rung 5, the damper per partial (psi): exactness and gradients ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.3)
    models, damp = r1.load_bank()
    rng = np.random.default_rng(5)
    for key, dk in ((60, damp[60]), (48, 150.0)):
        m = models[key]
        on, off, T = 0.1, 0.6, int(3.0 * SR)
        A = (rng.normal(size=m.K) + 1j * rng.normal(size=m.K)) * np.sqrt(m.q_for(64))
        notes = np.array([[key, on, off, 64.0]])
        D = gc.Design(T, notes, notes[:, 2].copy(), {key: m}, {}, 1e-6, attack=False)
        psi = rng.uniform(0.4, 2.5, m.K)
        ctl = ctl_of(sus=[(0.0, 40)])
        st = sc.CtxStrikes(D, notes, ctl, dev, torch.float64, damp={key: dk}, c0=np.full(8, 40.0), w=np.full(8, 4.0),
                           psi={key: psi})
        z = lambda v: torch.as_tensor(np.asarray(v, float), dtype=torch.float64, device=dev)
        p = st._p
        st.set_params(st.lam, p["damp"], p["c0"], p["w"], p["delay"], p["level"], p["phi_m"], {key: z(psi)})
        C = st.columns(0).cpu().numpy()
        lam = D.kd[key]["lam"]
        tau = np.arange(C.shape[1])
        er = (off - on) * SR
        ref = np.exp(lam[:, None] * tau[None, :] - psi[:, None] * dk / SR * 0.5 * np.maximum(tau - er, 0)[None, :])
        Lc = st.L[D.off[0]:D.off[1]]
        msk = (tau[None, :] // st2.BLK) * st2.BLK < Lc[:, None]
        e6 = np.max(np.abs(C - np.where(msk, ref, 0))) / np.max(np.abs(ref))
        a = torch.as_tensor(D.from_bank([A]), device=dev)
        ys = st.synth(a)[st2.reg_of(key)]
        yc = torch.zeros(T, dtype=torch.float64, device=dev)
        seg = torch.real(a @ st.columns(0))
        o = int(D.on[0]); n = min(seg.shape[0], T - o)
        yc[o:o + n] = seg[:n]
        e6b = float(torch.max(torch.abs(ys - yc)) / torch.max(torch.abs(ys)))
        bt = st.batches[0]
        di = st._damped(bt)
        fi, ci = st._rows_parts(bt, di)
        log(f"   (6) key {key}, damper {dk:.1f}/s at half pedal, psi 0.4-2.5 per mode: columns against exp(lam tau - psi d delta "
            f"(tau - er)) {e6:.1e} -> {'pass' if e6 < 1e-10 else 'MISS'}; (6b) synth against columns {e6b:.1e} -> "
            f"{'pass' if e6b < 1e-10 else 'MISS'} (damped rows: {len(ci)} by the expansion, {len(fi)} per mode)")
    # (6c) adjoint
    notes = np.array([[60, 0.1, 0.5, 70], [64, 0.3, 1.2, 50], [60, 0.9, 1.0, 90], [67, 0.2, 0.6, 40]], float)
    ctl = ctl_of(sus=[(0.0, 0), (0.4, 100), (0.8, 40), (1.3, 0)], sos=[(0.0, 0), (0.35, 127), (1.1, 0)])
    T = int(3.0 * SR)
    D2 = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    st_ = sc.CtxStrikes(D2, notes, ctl, dev, torch.float64, damp=damp, c0=np.full(8, 50.0), w=np.full(8, 6.0),
                        delay=np.full(8, 0.01), phi={k: np.full(D2.kd[k]["K"], 0.7) for k in D2.kd},
                        psi={k: np.full(D2.kd[k]["K"], 0.4) for k in D2.kd})
    z = lambda v: torch.as_tensor(np.asarray(v, float), dtype=torch.float64, device=dev)
    p = st_._p
    st_.set_params(st_.lam, p["damp"], p["c0"], p["w"], p["delay"], p["level"], p["phi_m"],
                   {k: z(rng.uniform(0.4, 2.5, D2.kd[k]["K"])) for k in D2.kd})
    av = torch.as_tensor(rng.normal(size=D2.N) + 1j * rng.normal(size=D2.N), device=dev)
    g = torch.randn(st2.NREG, T, dtype=torch.float64, device=dev)
    lhs = float(torch.sum(g * st_.synth(av)))
    rhs = float(torch.real(torch.vdot(st_.analyse(g), av)))
    e6c = abs(lhs - rhs) / abs(lhs)
    log(f"   (6c) adjoint with pedal, half pedal, latch, delay, phi and psi: relative mismatch {e6c:.1e} -> {'pass' if e6c < 1e-10 else 'MISS'}")
    # (7) the gradient of log psi
    h = r1.planted()
    P, notes, ctl = ctx_piece(r1.P142, 73.0, 4.0, models, damp, dev, torch.float64, h, delay=0.0103)
    def mk(**kw):
        t = sc.CtxTheta(P.st, h, dev, damp0=damp, **kw)
        t.use_psi = True
        t.log_psi += torch.as_tensor(np.random.default_rng(9).normal(0, 0.3, t.log_psi.shape), device=dev)
        return t
    th, var, pp, a0 = r2.setup(P, h, dev, log, make_theta=mk)
    g, _, _ = r2.grads(P, a0, th, var, pp, occam=False)
    gp = g["log_psi"].abs().cpu().numpy()
    sel = [int(i) for i in np.argsort(-gp)[:4]]
    worst = 0.0
    for i in sel:
        for ek in (args.eps or [1e-5]):
            vals = []
            for sgn in (1, -1):
                t2 = th.copy()
                t2.log_psi[i] += sgn * ek
                vals.append(r2.L_value(P, t2, var, pp, a0)[0])
            fd = (vals[0] - vals[1]) / (2 * ek)
            an = float(g["log_psi"][i])
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-300)
            worst = max(worst, rel)
            log(f"   log_psi    {str(th.kc[i]):10s} step {ek:.0e}: envelope {an:+.6e}  differences {fd:+.6e}  rel {rel:.1e}")
    log(f"   log_psi: largest relative error {worst:.1e} -> {'pass' if worst < 1e-4 else 'MISS'} (criterion 1e-4)")


def cmd_release_psi(args):
    """The release check again with the damper per partial: per key, log damp, log psi per cluster (the key's
    partials) and the landing delay fitted by the objective (Adam on the envelope gradient, from the grid's best of
    damp and delay). The layout's cuts are made at half the bank's rate and psi 0.5 (decision: the cut only
    truncates, so a slower layout is exact for any fitted rate above it; checked after the fit; slower would not fit
    in memory beside a training run)."""
    log = logger()
    log("== rung 5, the damper per partial against Pianoteq's release takes (one key per register, 6 takes each) ==")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.18)      # beside a training run (no spill into shared memory)
    models, damp = r1.load_bank()
    h = np.zeros((2, st2.NREG, 1)); h[:, :, 0] = 1.0
    for key in args.keys:
        notes, y, T, spans = release_piece(key)
        d0 = max(damp[key], 0.05)
        D = gc.Design(T, notes, notes[:, 2].copy(), {key: models[key]}, {}, 1e-6, attack=False)
        st = sc.CtxStrikes(D, notes, sc.Ctl(None), dev, torch.float64, damp={key: 0.5 * d0},
                           psi={key: np.full(D.kd[key]["K"], 0.5)})
        P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64, st=st)
        def mk(**kw):
            t = sc.CtxTheta(P.st, h, dev, damp0={key: d0}, **kw)
            t.use_psi = True
            return t
        th, var, pp, a0 = r2.setup(P, h, dev, None, make_theta=mk)
        pp = None
        r = st2.reg_of(key)
        th.log_damp[0] = math.log(d0)
        # the grid over damp and delay first (psi = 1), as the check without psi
        best = None
        for ld in np.log(d0) + np.log([0.7, 1.0, 1.4]):              # a coarse grid (time; Adam refines)
            for dt in [0.0, 0.01, 0.03]:
                t2 = th.copy(); t2.log_damp[0] = ld; t2.damp_delay[r] = dt
                v, _ = r2.L_value(P, t2, var, pp, a0, tol=1e-9)
                if best is None or v > best[0]:
                    best = (v, ld, dt)
        th.log_damp[0], th.damp_delay[r] = best[1], best[2]
        names = ("log_damp", "log_psi", "damp_delay")
        mom = {n: torch.zeros_like(getattr(th, n)) for n in names}
        sec = {n: torch.zeros_like(getattr(th, n)) for n in names}
        lr = {"log_damp": 0.03, "log_psi": 0.05, "damp_delay": 0.001}
        with torch.no_grad():
            P.apply(th, var)
            a, _ = P.solve(x0=a0, tol=1e-9, maxiter=3000)
        L0 = None
        for it in range(args.steps):
            g, _, Lv = r2.grads(P, a, th, var, pp, occam=False)
            L0 = Lv if L0 is None else L0
            for n in names:
                gi = g[n]
                mom[n] = 0.9 * mom[n] + 0.1 * gi
                sec[n] = 0.999 * sec[n] + 0.001 * gi ** 2
                mh, vh = mom[n] / (1 - 0.9 ** (it + 1)), sec[n] / (1 - 0.999 ** (it + 1))
                getattr(th, n).add_(lr[n] * mh / (torch.sqrt(vh) + 1e-12))
            with torch.no_grad():
                P.apply(th, var)
                a, _ = P.solve(x0=a, tol=1e-9, maxiter=3000)
            if it % 20 == 0:
                print(f"      key {key} step {it}: objective {Lv:.6e}", flush=True)
        _, _, L1 = r2.grads(P, a, th, var, pp, occam=False)
        psi = torch.exp(th.log_psi).cpu().numpy()
        kc = [c for (k, c) in th.kc]
        lay_ok = float(np.exp(float(th.log_damp[0]))) * psi.min() >= 0.5 * d0 * 0.5
        with torch.no_grad():
            ym = P.mdct.inv(P.A(a))[0, :T].cpu().numpy()
        rows = []
        for on, off, end in spans:
            lv = []
            for w0 in np.arange(0, 0.3, 0.03):
                a_, b_ = off + int(w0 * SR), off + int((w0 + 0.03) * SR)
                lv.append(10 * np.log10(np.mean(ym[a_:b_] ** 2) / np.mean(y[0, a_:b_] ** 2)))
            rows.append(lv)
        med = np.median(np.array(rows), 0)
        e150 = np.max(np.abs(med[:5]))
        log(f"   key {key}: grid start damp {np.exp(best[1]):.1f}/s, delay {best[2] * 1e3:.0f} ms; after {args.steps} Adam steps "
            f"(objective {L0:.6e} -> {L1:.6e} nats): damp {np.exp(float(th.log_damp[0])):.1f}/s, delay "
            f"{float(th.damp_delay[r]) * 1e3:.1f} ms, psi per partial (first 12) " + " ".join(f"{v:.2f}" for v in psi[:12]) +
            f" (range {psi.min():.2f}-{psi.max():.2f}, n {len(psi)}); layout bound {'held' if lay_ok else 'NOT held'}. "
            f"Model over take after the release, median of 6, per 30 ms: " + " ".join(f"{v:+.1f}" for v in med) +
            f" dB; |0-150 ms| max {e150:.1f} dB -> {'pass' if e150 <= 1.0 else 'MISS'} (criterion, mine: 1 dB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--keys", type=int, nargs="*", default=[26, 37, 48, 59, 70, 81, 90, 95])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--eps", type=float, nargs="*", default=None)
    ap.add_argument("--steps", type=int, default=80)
    args = ap.parse_args()
    {"exact": cmd_exact, "grad": cmd_grad, "release": cmd_release, "psi": cmd_psi, "release_psi": cmd_release_psi}[args.cmd](args)

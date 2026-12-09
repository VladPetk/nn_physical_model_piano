"""Readings after the second night's runs (scripts/stage2_loop.py); each appends to its run's read_log.txt.

  C   step 1a on the new loop: the adapted numbers against the truth (the first night's measures), the path with
      measures that can see it (energy outside sample 0, each planted reflection's gain, the tail's T60 and level per
      band weighted by the register's signal), the fit's bits against the planted answer's on the evaluation windows,
      the rows and the generic pedal factor, the damper rates against the bank's
  D   step 1c (resonance on): the rows as learned run on the lab's held-key case (docs/grown_synth.md 15.10), the
      noise per channel and band (rung E's reference), the residual against the predicted variance by MIDI context
      (the plan's D25), the per-key numbers' movement from the truth; the same lab case and table on rung C's fit (the
      resonance off: the known change)
"""
import os, sys, json, math, argparse, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import stage2 as st2, stage2_ctx as sc, stage2_rows as rw, stage2_seg as sg
import stage2_rung6 as r6
import stage2_rung1 as r1
import stage2_loop as L

SR, NM, F64 = st2.SR, st2.NM, torch.float64
OCT = st2.OCT


def load_state(path, th, rp, sources, dev):
    S = torch.load(path, weights_only=False)
    for n, v in S["theta"].items():
        setattr(th, n, v.to(dev))
    for n, v in S["rows"].items():
        rp._set(n, v.to(dev))
    for s, ps in zip(sources, S["pieces"]):
        s.pp = {n: ps[n].to(dev) for n in L.PER_PIECE}
    if S.get("pow_seen") is not None:
        th._pow_seen = S["pow_seen"]
    return S


def planted_register_means():
    """[2, 8, HL]: each register's mean planted response (stage2_rung6.key_response over its keys), gauged as the fit
    (the direct part's energy 2 over both channels)."""
    resp = np.load(os.path.join(r6.OUT, "responses.npy"))          # [88, 2, HL]
    hm = np.zeros((2, 8, r6.HL))
    for r in range(8):
        ks = [k for k in range(21, 109) if r6.reg_of(k) == r]
        m = np.mean([resp[k - 21] for k in ks], 0)
        hm[:, r] = m * np.sqrt(2.0 / np.sum(m[:, :r6.DIRECT] ** 2))
    return hm


def band_energy(x, lo, hi):
    """x's energy in [lo, hi) Hz (Parseval: the rfft's squared magnitudes over the transform's length, both sides;
    the first version left out the 1/n, which put +21.1 dB on a 3 s tail against a 30 ms direct part)."""
    n = 1 << int(np.ceil(np.log2(len(x) * 2)))
    X = np.fft.rfft(x, n)
    f = np.fft.rfftfreq(n, 1 / SR)
    return float(2.0 * np.sum(np.abs(X[(f >= lo) & (f < hi)]) ** 2) / n)


def schroeder_t60(x, lo, hi):
    """T60 (s) of x in [lo, hi) Hz from the Schroeder integral's -5 to -25 dB."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [max(lo, 20.0), min(hi, SR / 2 - 100)], btype="band", fs=SR, output="sos")
    y = sosfiltfilt(sos, x)
    e = np.cumsum((y ** 2)[::-1])[::-1]
    if e[0] <= 0:
        return float("nan")
    d = 10 * np.log10(e / e[0] + 1e-300)
    i5, i25 = np.argmax(d <= -5), np.argmax(d <= -25)
    if i25 <= i5:
        return float("nan")
    return 60.0 * (i25 - i5) / SR / 20.0


def path_vs_planted(h, hm, models, log, label):
    """The path against a planted answer: energy outside sample 0 per register, each planted reflection's energy,
    the direct part's shape, the tail's T60 and level per band (rung C's reading, shared with D)."""
    log(f"   the path against the planted ({label}):")
    lines = []
    for rr in range(8):
        e_f = [10 * np.log10(np.sum(h[c, rr, 1:] ** 2) / h[c, rr, 0] ** 2) for c in range(2)]
        e_p = [10 * np.log10(np.sum(hm[c, rr, 1:] ** 2) / hm[c, rr, 0] ** 2) for c in range(2)]
        lines.append(f"register {rr}: outside sample 0 (dB over sample 0) fit {e_f[0]:+.1f}/{e_f[1]:+.1f}, planted {e_p[0]:+.1f}/{e_p[1]:+.1f}")
    for l in lines:
        log("      " + l)
    # each planted reflection: the energy within +-1 ms of its delay (the register's mean delay), fit against planted
    d0 = np.array([6.0, 11.0, 18.0, 26.0])
    rows = []
    for rr in range(8):
        errs = []
        for c in range(2):
            for i, d in enumerate(d0):
                c0 = int((d + (2.0 if c else 0.0)) * 1e-3 * SR)
                w = slice(c0 - int(0.0015 * SR), c0 + int(0.0015 * SR) + 1)
                ef, ep = np.sum(h[c, rr, w] ** 2), np.sum(hm[c, rr, w] ** 2)
                errs.append(10 * np.log10(max(ef, 1e-30) / max(ep, 1e-30)))
        rows.append(f"r{rr} " + " ".join(f"{v:+.1f}" for v in errs))
    log("   each reflection's energy (+-1.5 ms about its delay), fit over planted, dB (left 6/11/18/26 ms, right +2 ms):")
    for l in rows:
        log("      " + l)
    # the direct part's shape: correlation with the planted mean over 0-30 ms, band-limited to the register's band
    cors = []
    for rr in range(8):
        ks = [k for k in range(21, 109) if r6.reg_of(k) == rr and k in models]
        lo = 0.8 * min(float(models[k].f.min()) for k in ks)
        hi = min(8000.0, 1.2 * max(float(np.percentile(models[k].f, 90)) for k in ks))
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, [max(lo, 25.0), hi], btype="band", fs=SR, output="sos")
        cc = []
        for c in range(2):
            x = sosfiltfilt(sos, np.concatenate([h[c, rr, :st2.DIRECT], np.zeros(4000)]))
            y = sosfiltfilt(sos, np.concatenate([hm[c, rr, :st2.DIRECT], np.zeros(4000)]))
            cc.append(float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y))))
        cors.append(f"r{rr} [{lo:.0f}-{hi:.0f} Hz] {cc[0]:.2f}/{cc[1]:.2f}")
        imp = np.zeros_like(h[0, 0, :st2.DIRECT + 4000]); imp[0] = 1.0
    log("   the direct part (0-30 ms) against the planted mean, correlation in the register's band (left/right; a unit "
        "impulse against the planted reads the planted's sample-0 share): " + "; ".join(cors))
    # the tail per band: T60 and level (direct-to-reverberant) in the bands where the register has partials
    log("   the tail per octave band (fit | planted): T60 s, and the tail's energy over the direct part's (dB):")
    for rr in range(8):
        ks = [k for k in range(21, 109) if r6.reg_of(k) == rr and k in models]
        fk = np.concatenate([models[k].f for k in ks])
        parts = []
        for b, cfr in enumerate(OCT):
            lo = 0.0 if b == 0 else cfr / np.sqrt(2)
            hi = SR / 2 if b == len(OCT) - 1 else cfr * np.sqrt(2)
            if not np.any((fk >= lo) & (fk < hi)):
                parts.append(f"{cfr}: -")
                continue
            tf = schroeder_t60(h[0, rr, st2.DIRECT:], lo if lo > 0 else 60.0, hi)
            tp = schroeder_t60(hm[0, rr, st2.DIRECT:], lo if lo > 0 else 60.0, hi)
            lf = 10 * np.log10(max(band_energy(h[0, rr, st2.DIRECT:], lo, hi), 1e-30) / max(band_energy(h[0, rr, :st2.DIRECT], lo, hi), 1e-30))
            lp = 10 * np.log10(max(band_energy(hm[0, rr, st2.DIRECT:], lo, hi), 1e-30) / max(band_energy(hm[0, rr, :st2.DIRECT], lo, hi), 1e-30))
            parts.append(f"{cfr}: {tf:.2f}|{tp:.2f} s, {lf:+.1f}|{lp:+.1f} dB")
        log(f"      register {rr} (left): " + "; ".join(parts))


def cmd_C(a):
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    out = a.out
    log = L.logger(os.path.join(out, "read_log.txt"))
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    if a.inner == "neighbour":                 # step 1b: read with the bank it was trained with
        models = r6.neighbour_bank(models)
    sources = L.sources_1a()
    th, changed = L.init_theta_1a(models, damp, dev)
    init = {n: getattr(th, n).detach().clone() for n in ("tune", "inharm", "shift", "decay", "pow_off")}
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    rp = rw.RowParams(dev)
    S = load_state(os.path.join(out, "fit.pt"), th, rp, sources, dev)
    log(f"== rung C read (step 1a on the new loop): {S['step']} steps ==")
    # ---- the adapted numbers (the first night's measures)
    r = r6.report(th, init, changed, None)
    kcch = np.array([changed[th.kidx[k]] for k, c in th.kc])
    tu = th.tune.cpu().numpy(); inh = th.inharm.cpu().numpy(); shf = th.shift.cpu().numpy(); dec = th.decay.cpu().numpy()
    q = lambda x, p: float(np.percentile(np.abs(x), p))
    log(f"   changed keys (n {int(changed.sum())}), |error| median (start -> end), 90 %:")
    log(f"      tuning {r['tune_ch0']:.2f} -> {r['tune_ch']:.2f} cents, 90 % {q(tu[changed], 90):.2f} (criterion 1 cent median: "
        f"{'pass' if r['tune_ch'] <= 1.0 else 'MISS'})")
    log(f"      inharmonicity {np.median(np.abs(init['inharm'].cpu().numpy()[changed])):.3f} -> {np.median(np.abs(inh[changed])):.3f} e-4")
    log(f"      partial shifts {np.median(np.abs(init['shift'].cpu().numpy()[kcch])):.2f} -> {np.median(np.abs(shf[kcch])):.2f} cents")
    log(f"      decay factors {r['decay_ch0'] * 100:.1f} -> {r['decay_ch'] * 100:.1f} %, 90 % {q(dec[kcch], 90) * 100:.1f} % (criterion 10 %: "
        f"{'pass' if r['decay_ch'] <= 0.10 else 'MISS'})")
    log(f"      strike powers {r['pow_ch0']:.2f} -> {r['pow_ch']:.2f} dB (criterion 1 dB: {'pass' if r['pow_ch'] <= 1.0 else 'MISS'})")
    log(f"   unchanged keys (n {int((~changed).sum())}; expected 0 for these four): tuning {np.median(np.abs(tu[~changed])):.2f} cents "
        f"(max {np.abs(tu[~changed]).max():.2f}); inharmonicity {np.median(np.abs(inh[~changed])):.3f} e-4; shifts "
        f"{np.median(np.abs(shf[~kcch])):.2f} cents (max {np.abs(shf[~kcch]).max():.2f}); decay {np.median(np.abs(dec[~kcch])) * 100:.1f} % "
        f"(max {np.abs(dec[~kcch]).max() * 100:.1f} %)")
    # strike powers of the unchanged keys against the colour expected from the planted direct parts (rung 6's bound)
    expl = json.load(open(os.path.join(r6.OUT, "expected_power_db.json")))
    seen = getattr(th, "_pow_seen", None)
    P_ = th.pow_off.cpu().numpy() * 10 / np.log(10)
    if seen is not None:
        cells = [(i, v) for i in range(len(th.kc)) for v in range(P_.shape[1]) if seen[i, v]]
        un = [(i, v) for i, v in cells if not kcch[i]]
        regs = np.array([r6.reg_of(th.kc[i][0]) for i, v in un])
        vals = np.array([P_[i, v] for i, v in un])
        lvl = {rr: float(np.median(vals[regs == rr])) for rr in np.unique(regs)}
        dev_ = np.array([vals[j] - lvl[regs[j]] for j in range(len(un))])
        expv = np.array([abs(expl.get(f"{th.kc[i][0]}:{th.kc[i][1]}", 0.0)) for i, v in un])
        beyond = int(np.sum(np.abs(dev_) > expv + 1.0))
        log(f"   unchanged strike powers about each register's common level ({' '.join(f'{lvl[k]:+.2f}' for k in sorted(lvl))} dB): "
            f"median |.| {np.median(np.abs(dev_)):.2f} dB, 90 % {np.percentile(np.abs(dev_), 90):.2f}; {beyond} of {len(un)} cells "
            f"beyond their expected colour + 1 dB")
    # ---- the per-piece numbers
    log("   per piece: pitch (cents, truth 0) " + " ".join(f"{float(s.pp['pitch']):+.2f}" for s in sources) +
        "; gains (dB, left right) " + " ".join(f"{20 * np.log10(float(s.pp['gain'][0])):+.2f}/{20 * np.log10(float(s.pp['gain'][1])):+.2f}" for s in sources))
    # ---- the path, with measures that can see it
    path_vs_planted(th.h.detach().cpu().numpy(), planted_register_means(), models, log,
                    "each register's mean planted response, gauged as the fit")
    # ---- the rows and the generic pedal factor (truth: no resonance)
    lp_ = th.log_phi.cpu().numpy()
    log(f"   the generic pedal factor (truth 1): median |log phi| {np.median(np.abs(lp_)):.4f}, max {np.abs(lp_).max():.3f} (n {len(lp_)})")
    rs = S.get("rows_start") or {}
    for n in ("open_law", "contact_law", "halo_law"):
        v = rp.leaves()[n].cpu().numpy()
        s0 = rs.get(n)
        log(f"   row {n}: mean {v.mean():+.2f} (start {float(s0.mean()) if s0 is not None else float('nan'):+.2f}: moved "
            f"{v.mean() - (float(s0.mean()) if s0 is not None else np.nan):+.2f} nats), range {v.min():+.2f} to {v.max():+.2f}")
    ld = th.log_damp.cpu().numpy(); ld0 = th.log_damp0.cpu().numpy()
    log(f"   damper rates against the bank's (the release takes' slope): median |log ratio| {np.median(np.abs(ld - ld0)):.3f}; "
        "per register's key: " + ", ".join(f"{k}: {np.exp(ld[th.kidx[k]]):.1f}/{np.exp(ld0[th.kidx[k]]):.1f}" for k in (26, 37, 48, 59, 70, 81, 90, 95)))
    log(f"   CC64 law per register: c0 " + " ".join(f"{v:.1f}" for v in th.damp_c0.cpu().numpy()) + "; w " +
        " ".join(f"{np.exp(v):.2f}" for v in th.damp_logw.cpu().numpy()) + "; delay (ms) " +
        " ".join(f"{v * 1e3:.1f}" for v in th.damp_delay.cpu().numpy()) + "; level " + " ".join(f"{v:+.3f}" for v in th.damp_level.cpu().numpy()))
    # ---- the fit's bits against the planted answer's on the evaluation windows
    loop = L.Loop(sources, th, rp, models, dev, log, out)
    for s, ps in zip(sources, S["pieces"]):
        s.pp = {n: ps[n].to(dev) for n in L.PER_PIECE}
    evals = L.eval_windows(sources)
    for src in sources:
        loop.use(src)
        sg.refresh_reference(src, th, models, rp, dev, want_blocks=False)
        sg.refresh_reference(src, th, models, rp, dev)
    ev_fit = L.evaluate(loop, evals)       # (references refreshed under the fit: its bits are compared with the planted's)
    saved = {n: getattr(th, n).detach().clone() for n in ("tune", "inharm", "shift", "decay", "pow_off", "h")}
    with torch.no_grad():
        for n in ("tune", "inharm", "shift", "decay", "pow_off"):
            getattr(th, n).zero_()
        th.h = torch.as_tensor(planted_register_means(), device=dev)   # (hm before path_vs_planted was split out)
    for src in sources:
        loop.use(src)
        sg.refresh_reference(src, th, models, rp, dev, want_blocks=False)
        sg.refresh_reference(src, th, models, rp, dev)
        src.cache_a = {}
    ev_true = L.evaluate(loop, evals)
    for n, v in saved.items():
        setattr(th, n, v)
    log("   bits per sample on the evaluation windows (25 s at 40 % of each piece, given its 3 s lead), the fit | the planted "
        "answer (the per-key numbers at the truth, the path the planted register means; the other numbers the fit's): " +
        "; ".join(f"{u:+.4f} | {v:+.4f}" for u, v in zip(ev_fit, ev_true)) +
        f" (mean {np.mean(ev_fit):+.4f} | {np.mean(ev_true):+.4f})")
    # ---- the log over time
    hist = S["hist"]
    if hist:
        b = np.array([h_["bits"] for h_ in hist]); k = np.array([h_["k"] for h_ in hist]); sec = np.array([h_["sec"] for h_ in hist])
        n = len(b)
        q4 = [slice(i * n // 4, (i + 1) * n // 4) for i in range(4)]
        log("   the log over time (quarters of the run): bits/sample (segment) " + " ".join(f"{b[s_].mean():+.3f}" for s_ in q4) +
            "; solve iterations (median) " + " ".join(f"{np.median(k[s_]):.0f}" for s_ in q4) +
            f"; step seconds median {np.median(sec):.1f} (10-90 % {np.percentile(sec, 10):.1f}-{np.percentile(sec, 90):.1f}); "
            f"over the cap {int(np.sum(k >= 200))} of {n}")


# ================================================================ the lab's held-key case (docs/grown_synth.md 15.10)

LAB = ((45, 57, "octave above", 33.6, -30.9), (45, 64, "twelfth above", 35.9, -37.3),
       (46, 57, "no simple relation", 5.3, -59.4), (57, 69, "octave above, higher", 27.3, -29.8))


def lab_case(th, rp, models, dev, rows_use=("open", "contact", "halo")):
    """The model's expected levels on the lab's case: key 1 struck at velocity 1 at 0.5 s and held to 4.5 s, key 2
    struck at velocity 80 at 1.5 s and released at 1.8 s, no pedal; read 2.5-4.5 s (0.7-2.7 s after key 2's release)
    and key 2 while down (1.5-1.8 s), as the lab read them. Expected powers through the fitted path (both channels'
    mean): key 2's strike from the bank's prior power per mode and rates, its tail after the release under the fitted
    damper rate and landing delay; key 1's own velocity-1 strike; the rows' expected energies (the halo from key 2's
    strike, the generic open strings on key 1), with key 1 counted as open and silent (decision: the model's rule makes
    a key sounding from its own strike, even at velocity 1 (-130 dBFS in the lab), take no row energy, which would
    give the pair over the sum 0 dB by construction). Key 1's own strike is left out (silent, as in the lab). The fitted
    noise, kappa's share and the attack are left out."""
    NM_ = NM
    Wb = torch.as_tensor(st2.oct_weights(), device=dev)
    Pw = rw.path_power(th.h.to(F64), torch.ones(2, dtype=F64, device=dev))            # [3, R, N]
    F = int(5.5 * SR / NM_)
    out = []
    for k1, k2, what, lab_over, lab_re in LAB:
        notes = np.array([[k1, 0.5, 4.5, 1], [k2, 1.5, 1.8, 80]], float)
        z = {"sustain_t": np.array([0.0]), "sustain_v": np.array([0.0]), "sostenuto_t": np.array([0.0]),
             "sostenuto_v": np.array([0.0]), "soft_t": np.array([0.0]), "soft_v": np.array([0.0])}
        R = rw.PieceRows(notes, z, models, F, dev)
        R.sounding[k1 - 21] = False                                                     # key 1 open and silent
        oi = R.kp_key - 21
        R.En_open = torch.as_tensor(np.where(R.sounding[oi], 0.0, R.open[oi]) * NM_, device=dev)
        tf = R.tf
        def through(En):                                                                # [n_kp, F] -> power per frame
            M = R.to_map(En)                                                            # [R, F, N]
            e = torch.einsum("crn,rfn->cfn", Pw, M)
            return ((e[0] + e[2]) / 2).sum(1).cpu().numpy() / NM_                       # mean of the channels, per sample
        def strike_En(k, v, t_on, damp_from=None):
            m = models[k]
            q = m.q_for(v)
            En = np.zeros((len(R.kp_key), F))
            kd = 0.0
            if damp_from is not None:
                kd = float(torch.exp(th.log_damp[th.kidx[k]]))
                dl = float(th.damp_delay[st2.reg_of(k)])
            for i, c in zip(R.kp_of[k], np.unique(m.cluster)):
                j = m.cluster == c
                dt = np.clip(tf - t_on, 0, None)
                p = np.sum(q[j][None, :] * np.exp(-2 * m.rate[j][None, :] * dt[:, None]), 1) * (tf >= t_on)
                if damp_from is not None:
                    p = p * np.exp(-2 * kd * np.clip(tf - damp_from - dl, 0, None))
                En[i] = p * NM_
            return torch.as_tensor(En, device=dev)
        p_struck = through(strike_En(k2, 80, 1.5))                                      # undamped: read while down
        p_tail2 = through(strike_En(k2, 80, 1.5, damp_from=1.8))
        # key 1's own strike left out (decision): the lab's velocity-1 note is -130 dBFS, 99 dB under the struck one;
        # the bank's prior has no velocity under 10 and extrapolates velocity 1 to 20 dB under velocity 80 (key 45, run)
        p_own1 = np.zeros(F)
        p_halo = np.zeros(F)
        p_open = np.zeros(F)
        if "halo" in rows_use:
            lh = torch.exp(rp.halo_law @ Wb.T)
            Mh = R.to_map(R.halo_energy(rp.adm))
            e = torch.einsum("n,crn,rfn->cfn", lh, Pw, Mh)
            p_halo = ((e[0] + e[2]) / 2).sum(1).cpu().numpy() / NM_
        if "open" in rows_use:
            lu = torch.exp(rp.open_law[:, 0, :] @ Wb.T)
            M = R.to_map(R.En_open * torch.as_tensor(~R.ped, device=dev)[None, :])
            e = torch.einsum("rn,crn,rfn->cfn", lu, Pw, M)
            p_open = ((e[0] + e[2]) / 2).sum(1).cpu().numpy() / NM_
        down = (tf >= 1.5) & (tf < 1.8)
        late = (tf >= 2.5) & (tf < 4.5)
        db = lambda x: 10 * np.log10(max(float(np.mean(x)), 1e-300))
        pair = p_tail2 + p_own1 + p_halo + p_open
        summ = p_tail2 + p_own1 + p_open
        out.append({"k1": k1, "k2": k2, "what": what, "struck": db(p_struck[down]), "tail2": db(p_tail2[late]),
                    "own1": db(p_own1[late]), "halo": db(p_halo[late]), "open": db(p_open[late]),
                    "over_sum": db(pair[late]) - db(summ[late]), "re_struck": db(pair[late]) - db(p_struck[down]),
                    "lab_over": lab_over, "lab_re": lab_re})
    return out


def log_lab(log, res, label):
    log(f"   the lab's held-key case, {label} (levels re the struck note while down, dB; the lab's Pianoteq readings beside):")
    for r in res:
        s0 = r["struck"]
        log(f"      held {r['k1']}, struck {r['k2']} ({r['what']}): pair over the two alone {r['over_sum']:+.1f} dB (lab {r['lab_over']:+.1f}); "
            f"pair re the struck note {r['re_struck']:+.1f} dB (lab {r['lab_re']:+.1f}); parts at 2.5-4.5 s: key 2's damped tail "
            f"{r['tail2'] - s0:+.1f}, key 1's own {r['own1'] - s0:+.1f}, the halo {r['halo'] - s0:+.1f}, the generic open strings {r['open'] - s0:+.1f}")


# ================================================================ the residual by MIDI context (the plan's D25)

def window_q(P, a, th, var):
    """Per frame the data term with 1/2 log det Lam and the constant (nats, both channels), and per coefficient pair
    q = r' Lam r (2 on average when the predicted variance is right); the residual with the attacks, as wparts."""
    with torch.no_grad():
        sg.apply(P, th, var)
        P._add_extra = True
        try:
            R = (P.Y0 - P.A(a)).to(F64)
        finally:
            P._add_extra = False
        ll, lr, rr = P.lw.to(F64)
        q = R[0] * (ll * R[0] + lr * R[1]) + R[1] * (lr * R[0] + rr * R[1])                # [F, N]
        per = (-0.5 * q + 0.5 * P.ldl.to(F64) - math.log(2 * math.pi)).sum(1)
    return per.cpu().numpy(), q.cpu().numpy()


def context_windows(sources, at=(0.15, 0.35, 0.55, 0.75), seg=25.0):
    out = []
    for s in sources:
        for x in at:
            t0 = int(x * s.T) // NM * NM
            w1 = min(t0 + int(seg * SR) // NM * NM, s.T)
            out.append((s, t0, w1))
    return out


def context_table(loop, wins, log, label):
    """Per counted frame of each window: the residual at the solved amplitudes whitened by the predicted 2 x 2
    variance, q = r^T V^-1 r per bin (2 per bin when the model's variance is right), averaged within classes of the
    frame's MIDI context: open strings (dampers up, not sounding from their own strike: 0, 1-5, 6-20, more), CC64 (under
    10, 10-110, over 110), the time since the last note-off (under 0.3 s, 0.3-1, over 1 or none), a re-strike of a
    ringing string within the last 150 ms or not. Ratio = mean q / 2, in three bands (under 500 Hz, 0.5-2 kHz, over)."""
    th, dev = loop.th, loop.dev
    fbin = (np.arange(NM) + 0.5) * SR / (2 * NM)
    bands = [fbin < 500, (fbin >= 500) & (fbin < 2000), fbin >= 2000]
    acc = {}
    def add(key, qf):                                         # qf [3] sums over the bins of the bands, per frame
        a_ = acc.setdefault(key, np.zeros(4))
        a_[:3] += qf
        a_[3] += 1
    for src, w0, w1 in wins:
        loop.use(src)
        T = w1 - w0
        W = sg.build_window(src, w0, w1, T, 0, T // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
        sg.window_setup(W, th, dev)
        a, info = loop.solve(W)
        P, var, rows = W["P"], W["var"], W["rows"]
        q = window_q(P, a, th, var)[1]
        fm = P.fmask.cpu().numpy() > 0
        z = src.z
        tf_abs = w0 / SR + rows.tf
        c64 = rw._step(np.asarray(z.get("sustain_t", []), float), np.asarray(z.get("sustain_v", []), float), tf_abs)
        n_open = np.sum((rows.open >= 0.5) & ~rows.sounding, 0)
        offs = np.sort(np.asarray(src.notes)[:, 2])
        i = np.searchsorted(offs, tf_abs, side="right") - 1
        since = np.where(i >= 0, tf_abs - offs[np.clip(i, 0, None)], np.inf)
        rs = (rows.En_contact.sum(0) > 0).cpu().numpy()
        for f in np.nonzero(fm)[0]:
            qf = np.array([q[f, b].sum() for b in bands])
            no = n_open[f]
            add(("open strings", "0" if no == 0 else "1-5" if no <= 5 else "6-20" if no <= 20 else "more"), qf)
            add(("CC64", "under 10" if c64[f] < 10 else "10-110" if c64[f] <= 110 else "over 110"), qf)
            add(("since the last release", "under 0.3 s" if since[f] < 0.3 else "0.3-1 s" if since[f] < 1.0 else "over 1 s"), qf)
            add(("re-strike", "yes" if rs[f] else "no"), qf)
            add(("all", ""), qf)
        sg.drop_window(W, th)
        del W, P, var, rows
        __import__("gc").collect()
        torch.cuda.empty_cache()
    nb = np.array([b.sum() for b in bands], float)
    log(f"   the residual against the predicted variance by MIDI context, {label}: mean r'V^-1 r / 2 per bin (1 when the "
        f"variance is right), under 500 Hz | 0.5-2 kHz | over 2 kHz; n frames ({len(wins)} windows of 25 s)")
    order = {"open strings": ["0", "1-5", "6-20", "more"], "CC64": ["under 10", "10-110", "over 110"],
             "since the last release": ["under 0.3 s", "0.3-1 s", "over 1 s"], "re-strike": ["no", "yes"], "all": [""]}
    for dim, cls in order.items():
        parts = []
        for c in cls:
            v = acc.get((dim, c))
            if v is None:
                parts.append(f"{c or 'all'}: -")
                continue
            r_ = v[:3] / (v[3] * nb) / 2
            parts.append(f"{c or 'all'}: {r_[0]:.2f} | {r_[1]:.2f} | {r_[2]:.2f} (n {int(v[3])})")
        log(f"      {dim}: " + "; ".join(parts))
    return acc


def cmd_D(a):
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    out = a.out
    log = L.logger(os.path.join(out, "read_log.txt"))
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    fits = [(out, f"rung D's fit ({a.fit})", L.sources_1c(), L.init_theta_1c)]
    if a.with_c:
        fits.append(("runs/two_stage/rungC", "rung C's fit (the resonance off; its per-key numbers were perturbed)", L.sources_1a(),
                     lambda m, d, dv: L.init_theta_1a(m, d, dv)[0]))
    for path, label, sources, init in fits:
        th = init(models, damp, dev)
        th.pitch = torch.zeros((), dtype=F64, device=dev)
        rp = rw.RowParams(dev)
        S = load_state(os.path.join(path, a.fit), th, rp, sources, dev)
        meta = S.get("meta") or {}
        rows_use = tuple(meta.get("rows_use", ("open", "contact", "halo")))
        sg.ROWS_USE = rows_use
        log(f"== rung D read: {label}, {os.path.join(path, a.fit)}: {S['step']} steps; rows {'+'.join(rows_use)}; the generic pedal "
            f"factor {'off' if meta.get('no_phi') else 'free'} ==")
        if path == out:
            log("   " + L.report_1c(th))
            for s, ps in zip(sources, S["pieces"]):
                ln = ps["log_noise"].numpy() * 10 / np.log(10)
                log(f"   noise {s.pid[-24:]} (dB per band {'/'.join(str(c) for c in OCT)}): left " + " ".join(f"{v:.1f}" for v in ln[0]) +
                    "; right " + " ".join(f"{v:.1f}" for v in ln[1]))
            lp_ = th.log_phi.cpu().numpy()
            log(f"   the generic pedal factor: median log phi {np.median(lp_):+.4f}, median |log phi| {np.median(np.abs(lp_)):.4f}, "
                f"90 % {np.percentile(np.abs(lp_), 90):.4f}, max {np.abs(lp_).max():.3f} (n {len(lp_)})")
            rs = S.get("rows_start") or {}
            for n in ("open_law", "contact_law", "halo_law"):
                v = rp.leaves()[n].cpu().numpy()
                s0 = rs.get(n)
                log(f"   row {n}: mean {v.mean():+.2f} (start {float(s0.mean()) if s0 is not None else float('nan'):+.2f}), range "
                    f"{v.min():+.2f} to {v.max():+.2f}" + ("" if n.split('_')[0] in rows_use else " (not in this fit)"))
            ld = th.log_damp.cpu().numpy(); ld0 = th.log_damp0.cpu().numpy()
            log(f"   damper rates against the bank's: median |log ratio| {np.median(np.abs(ld - ld0)):.3f}")
            resp = np.load(os.path.join("runs/two_stage/rungD", "response.npy")).astype(np.float64)
            resp = resp * np.sqrt(2.0 / np.sum(resp[:, :st2.DIRECT] ** 2))
            hmD = np.repeat(resp[:, None, :], 8, axis=1)
            path_vs_planted(th.h.detach().cpu().numpy(), hmD, models, log, "rung D's one planted response, every register, gauged as the fit")
        log_lab(log, lab_case(th, rp, models, dev, rows_use), label)
        if a.table:
            loop = L.Loop(sources, th, rp, models, dev, log, path)
            for s, ps in zip(sources, S["pieces"]):
                s.pp = {n: ps[n].to(dev) for n in L.PER_PIECE}
            rpath = os.path.join(path, "refs.pt")
            if os.path.exists(rpath) and a.fit == "fit.pt":
                L.load_refs(sources, rpath, log)
            else:
                for src in sources:
                    loop.use(src)
                    sg.refresh_reference(src, th, models, rp, dev, want_blocks=False)
                    sg.refresh_reference(src, th, models, rp, dev)
            context_table(loop, context_windows(sources), log, label)
        del th, rp
        torch.cuda.empty_cache()


# ================================================================ rung E: MAESTRO with the per-key numbers frozen

HELD_CROP = 150.0       # s: the held-out piece's first 150 s (as rung 9; time: its 4687 strikes in 271 s)
HELD_FIT = 60.0         # s: its per-piece numbers fitted on [0, 60 s) (the plan's U1)
HELD_AT = (63.0, 92.0, 121.0)   # s: its read windows (25 s each with their 3 s lead), after the fitted slice


def held_source():
    z, y = L.load_maestro(L.MAESTRO_HELD)
    notes = z["notes"].astype(np.float64)
    notes = notes[notes[:, 1] < HELD_CROP - 0.5]
    return sg.Source(L.MAESTRO_HELD, y[:, :int(HELD_CROP * SR)], notes, z)


def region_bits(loop, wins, log, label):
    """Bits per sample of the data term (with 1/2 log det Lam and the constant) at the solved amplitudes, by region
    over each window's segment frames (after its lead): an attack frame has a note-on within its two hops; the others
    are between strikes, split by CC64 >= 64 at the frame's centre (rung 9's reading). wins: (src, w0, t0, w1)."""
    acc = {k: [0.0, 0] for k in ("attacks", "between, pedal up", "between, pedal down")}
    tot = [0.0, 0]
    for src, w0, t0, w1 in wins:
        loop.use(src)
        full, lead = loop.build_pair(src, w0, t0, w1)
        sg.window_setup(full, loop.th, loop.dev)
        a, _ = loop.solve(full)
        P = full["P"]
        per, _ = window_q(P, a, loop.th, full["var"])
        F = len(per)
        f = np.arange((t0 - w0) // NM, F - 2)
        lo, hi = (w0 + f * NM) / SR, (w0 + (f + 2) * NM) / SR
        on = np.sort(np.asarray(src.notes)[:, 1])
        i = np.searchsorted(on, lo)
        att = (i < len(on)) & (on[np.clip(i, 0, len(on) - 1)] < hi)
        c64 = rw._step(np.asarray(src.z.get("sustain_t", []), float), np.asarray(src.z.get("sustain_v", []), float), (w0 + (f + 1) * NM) / SR)
        for k, m in (("attacks", att), ("between, pedal up", ~att & (c64 < 64)), ("between, pedal down", ~att & (c64 >= 64))):
            acc[k][0] += float(per[f[m]].sum()); acc[k][1] += int(m.sum())
        tot[0] += float(per[f].sum()); tot[1] += len(f)
        sg.drop_window(full, loop.th)
        if lead is not None:
            sg.drop_window(lead, loop.th)
        del full, lead, P
        __import__("gc").collect()
        torch.cuda.empty_cache()
    b = lambda v: v[0] / (v[1] * 2 * NM * math.log(2)) if v[1] else float("nan")
    log(f"   {label}: bits per sample (data term with log det and constant, the segments' frames) " +
        "; ".join(f"{k} {b(v):+.4f} ({v[1]} frames)" for k, v in acc.items()) + f"; all {b(tot):+.4f} ({tot[1]} frames)")
    return {k: b(v) for k, v in acc.items()}


def heldout(fitpath, log, dev, models, damp, out, minutes=5.0, table=True):
    """The held-out piece under a session's numbers: its per-piece numbers (noise, gains, pitch) fitted on segments
    within its first 60 s (everything else the session's, the path and the strike powers too), then its bits by
    region on three windows after that slice, and the residual by context there."""
    th = L.init_theta_1c(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    rp = rw.RowParams(dev)
    S = torch.load(fitpath, weights_only=False)
    for n, v in S["theta"].items():
        setattr(th, n, v.to(dev))
    for n, v in S["rows"].items():
        rp._set(n, v.to(dev))
    if S.get("pow_seen") is not None:
        th._pow_seen = S["pow_seen"]
    meta = S.get("meta") or {}
    sg.ROWS_USE = tuple(meta.get("rows_use", ("open", "contact", "halo")))
    src = held_source()
    os.makedirs(out, exist_ok=True)
    loop = L.Loop([src], th, rp, models, dev, L.logger(os.path.join(out, "log.txt")), out, freeze=True)
    loop.shared = []
    loop.fit_path, loop.fit_em = False, False
    loop.window = {src.pid: (0, int(HELD_FIT * SR) // NM * NM)}
    t0 = time.perf_counter()
    # the start's noise: the session's noise relative to its pieces' level (the training pieces' mean, per channel and
    # band) on this piece's level (decision, 2026-12-04: from a loose whole-piece solve's residual it started 10-30 dB
    # over the session's and the per-piece fit, at 0.05 nats a step, would need over a hundred steps to come down)
    mdct = st2.MDCT(dev)
    bb = torch.as_tensor(st2.band_of_bins(), device=dev)
    def level(y_):
        with torch.no_grad():
            e = (mdct.fwd(torch.as_tensor(y_, dtype=F64, device=dev)) ** 2).mean(1)
            return torch.stack([torch.stack([torch.log(e[c][bb == b].mean()) for b in range(len(OCT))]) for c in range(2)]).cpu()
    rel = []
    for ps in S["pieces"]:
        _, y_ = L.load_maestro(ps["pid"])
        rel.append(ps["log_noise"].to(F64) - level(y_).to(F64))
    rel = torch.stack(rel).mean(0)
    src.pp["log_noise"] = (rel + level(src.y).to(F64)).to(dev)
    loop.keep_noise = True
    log(f"   held out: the start's noise from the session's relative to the training pieces' level (dB, left) " +
        " ".join(f"{v * 10 / np.log(10):.1f}" for v in src.pp["log_noise"][0].tolist()))
    torch.cuda.empty_cache()
    loop.start(rows=False)
    L.train(loop, minutes, [], eval_every=10 ** 9, min_steps=10 ** 9)
    torch.cuda.empty_cache()
    ps = src.pp
    log(f"   held out {src.pid[-24:]} (first {HELD_CROP:.0f} s, {len(src.notes)} strikes) under {fitpath}: per-piece numbers fitted on "
        f"[0, {HELD_FIT:.0f}) s, {loop.step_n} steps, {time.perf_counter() - t0:.0f} s with the start; gains (dB) "
        f"{20 * np.log10(float(ps['gain'][0])):+.2f}/{20 * np.log10(float(ps['gain'][1])):+.2f}, pitch {float(ps['pitch']):+.2f} c, noise (dB, left) " +
        " ".join(f"{v * 10 / np.log(10):.1f}" for v in ps["log_noise"][0].tolist()))
    wins = [(src, L.lead_w0(src, int(t * SR) // NM * NM - L.LEAD, int(t * SR) // NM * NM), int(t * SR) // NM * NM,
             int((t + 25.0) * SR) // NM * NM) for t in HELD_AT]
    rb = region_bits(loop, wins, log, "held out, the windows at " + ", ".join(f"{t:.0f}" for t in HELD_AT) + " s")
    if table:
        context_table(loop, [(s_, t0_, w1_) for s_, w0_, t0_, w1_ in wins], log, "held out")
    return loop, src, rb


def path_reads(th, log, label):
    h = th.h.detach().cpu().numpy()
    D = st2.DIRECT
    log(f"   the path, {label}: per register, energy outside sample 0 over sample 0 (dB, left/right); T60 (s, Schroeder -5 to -25 dB, "
        f"left) at 250 Hz / 1 kHz / 4 kHz against the session's 2.30 / 1.82 / 1.40; direct (0-30 ms) over tail (dB, left) per band "
        f"{'/'.join(str(c) for c in OCT[:6])} against the session's on the planted scale (u1_hall/drr.txt: above +10, above +10, +1.6, +5.8, +6.1, +8.1)")
    for r in range(8):
        eo = [10 * np.log10(np.sum(h[c, r, 1:] ** 2) / h[c, r, 0] ** 2) for c in range(2)]
        t60 = [schroeder_t60(h[0, r, D:], c / np.sqrt(2), c * np.sqrt(2)) for c in (250, 1000, 4000)]
        drr = []
        for c in OCT[:6]:
            lo, hi = c / np.sqrt(2), c * np.sqrt(2)
            drr.append(10 * np.log10(max(band_energy(h[0, r, :D], lo, hi), 1e-30) / max(band_energy(h[0, r, D:], lo, hi), 1e-30)))
        log(f"      register {r}: outside {eo[0]:+.1f}/{eo[1]:+.1f}; T60 " + " / ".join(f"{v:.2f}" for v in t60) +
            "; D/R " + " ".join(f"{v:+.1f}" for v in drr))


def pedal_up_share(sources, log):
    """Per key, the share of its strikes with CC64 under 10 at the note-on, over the training pieces' MIDI."""
    n = np.zeros(88); up = np.zeros(88)
    for s_ in sources:
        c = rw._step(np.asarray(s_.z.get("sustain_t", []), float), np.asarray(s_.z.get("sustain_v", []), float), s_.notes[:, 1])
        for k, cc in zip(s_.notes[:, 0].astype(int), c):
            n[k - 21] += 1; up[k - 21] += cc < 10
    sh = np.where(n > 0, up / np.maximum(n, 1), np.nan)
    played = n > 0
    regs = [f"r{r} {np.nanmedian(sh[[k - 21 for k in range(21, 109) if r6.reg_of(k) == r]]) * 100:.0f} %" for r in range(8)]
    log(f"   the strikes with the pedal up (CC64 under 10 at the note-on), per key over the {len(sources)} pieces: {int(up.sum())} of "
        f"{int(n.sum())} ({up.sum() / n.sum() * 100:.1f} %); keys played {int(played.sum())}, of which {int(np.sum(up[played] == 0))} never with "
        f"the pedal up and {int(np.sum((up[played] > 0) & (up[played] < 5)))} with 1-4 such strikes; median share by register " + ", ".join(regs))


def board_modes(rp, log, label):
    r0 = rw.RowParams(rp.adm.dev)
    f0 = np.exp(r0.adm.log_fm.cpu().numpy()); f1 = np.exp(rp.adm.log_fm.cpu().numpy())
    n0 = np.linalg.norm(r0.adm.c.cpu().numpy().reshape(64, -1), axis=1); n1 = np.linalg.norm(rp.adm.c.cpu().numpy().reshape(64, -1), axis=1)
    e1 = np.exp(rp.adm.log_eta.cpu().numpy())
    lo = f1 < 330
    grew, shrank = int(np.sum(lo & (n1 > 1.5 * n0))), int(np.sum(lo & (n1 < n0 / 1.5)))
    top = np.argsort(-(n1 * lo))[:8]
    log(f"   board modes, {label}: {int(lo.sum())} of 64 below 330 Hz (start {int(np.sum(f0 < 330))}); their shapes' norm grew over 1.5x on "
        f"{grew}, shrank under 1/1.5 on {shrank}; frequencies moved, median |log ratio| {np.median(np.abs(np.log(f1 / f0))):.3f}; the 8 largest "
        f"below 330 Hz: " + ", ".join(f"{f1[i]:.0f} Hz (norm {n1[i]:.2f}, start {n0[i]:.2f}, eta {e1[i]:.3f})" for i in top) +
        "; the smooth part s " + " ".join(f"{v:+.2f}" for v in rp.adm.s.cpu().numpy()) + " (the record: 8 modes below 330 Hz on one grand)")


def player_x(th, src, models, dev, seed=91):
    """The register signals [R, T] of the player from the MIDI alone: per strike the table's take at the nearest
    recorded velocity (rung B's tables with the 1 ms rise), scaled per partial by the strike prior's power over the
    bank's (the soft pedal's law and the EM's offsets, as rung 9's player); the session's dampers, pedal law and
    generic pedal decay; the attack residual with its band gains."""
    from pianonn import grown_ctx as gc
    import grown_modal as gm
    notes = np.asarray(src.notes, float)
    T = src.T_data
    ctl = sc.Ctl(src.z)
    D = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    tabs = {k: gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=sc.ATT_TABLES), k) for k in np.unique(D.key)}
    rng = np.random.default_rng(seed)
    A = np.zeros(D.N, complex)
    for s_ in range(D.S):
        k = int(D.key[s_])
        a_, _ = gm.strike_for(models[k], tabs[k], float(D.vel[s_]), take=int(rng.integers(0, 3)))
        A[D.off[s_]:D.off[s_ + 1]] = a_[D.kd[k]["order"]]
    dmp = {k: float(np.exp(float(th.log_damp[th.kidx[k]]))) for k in models}
    st = sc.CtxStrikes(D, notes, ctl, dev, F64, damp=dmp)
    th.attach(D, ctl)
    att = sc.AttackWaves(D, dev, F64)
    with torch.no_grad():
        th.apply_strikes(st)
        sc_ = torch.exp(0.5 * th.prior_logg(D)).to(torch.complex128)
        x = st.synth(torch.as_tensor(A, device=dev) * sc_)
        x = x + att.synth(th.att_logg, th.kidx).to(x.dtype)
    return x


def through_path(h, gain, x, T):
    with torch.no_grad():
        path = st2.Path(h.to(F64), T, 1 << int(math.ceil(math.log2(T + h.shape[-1]))))
        return (path.fwd(x.to(F64)) * gain.to(x.device).to(F64)[:, None]).cpu().numpy()


def rows_x(th, rp, rows_use, src, models, dev, seed=93):
    """The rows' random parts as the player draws them (the plan's 2: random amplitudes on the open keys' modes, the
    struck key's for the contact row): Gaussian MDCT coefficients per register in the strings domain with the rows'
    expected energy per coefficient (the same maps and laws as the training's variance; decision: drawn per
    coefficient, not per mode), inverse-transformed. [R, T]."""
    T = src.T_data
    Tp = -(-T // NM) * NM
    F = Tp // NM
    R = rw.PieceRows(np.asarray(src.notes, float), src.z, models, F, dev)
    Wb = torch.as_tensor(st2.oct_weights(), device=dev)
    M = torch.zeros(st2.NREG, F, NM, dtype=F64, device=dev)
    with torch.no_grad():
        if "open" in rows_use:
            ped = torch.as_tensor(R.ped, device=dev)[None, :]
            lu = torch.exp(rp.open_law[:, 0, :] @ Wb.T); lp = torch.exp(rp.open_law[:, 1, :] @ Wb.T)
            M += lu[:, None, :] * R.to_map(R.En_open * ~ped) + lp[:, None, :] * R.to_map(R.En_open * ped)
        if "contact" in rows_use:
            M += torch.exp(rp.contact_law @ Wb.T)[None, None, :] * R.to_map(R.En_contact)
        if "halo" in rows_use:
            M += torch.exp(rp.halo_law @ Wb.T)[None, None, :] * R.to_map(R.halo_energy(rp.adm))
        g = torch.Generator(device=dev).manual_seed(seed)
        C = torch.sqrt(torch.clamp(M, min=0.0)) * torch.randn(M.shape, generator=g, device=dev, dtype=F64)
        x = st2.MDCT(dev).inv(C)[:, :T]
    return x


def freerun(th, gain, src, models, dev, log, label, seed=91):
    """The player from the MIDI alone (the free-run alarm): per strike the table's take at the nearest recorded
    velocity (rung B's tables, the 1 ms rise), scaled per partial by the session's strike powers and soft pedal; the
    dampers and pedal from the session; the attack residual with its band gains; through the session's path and the
    piece's fitted gains. Its level by 5 s segment against the recording. Returns the player's signal [2, T]."""
    T = src.T_data
    x = player_x(th, src, models, dev, seed)
    yy = through_path(th.h, gain, x, T)
    y = src.y[:, :T].astype(np.float64)
    seg = int(5 * SR)
    lv = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-30)
    d = np.array([lv(yy[:, i:i + seg]) - lv(y[:, i:i + seg]) for i in range(0, T - seg, seg) if lv(y[:, i:i + seg]) > -70])
    cc = float(np.corrcoef(yy[0], yy[1])[0, 1])
    log(f"   free-run alarm, {label}: the player's level by 5 s segment against the recording (n {len(d)}): median {np.median(d):+.1f} dB, "
        f"10-90 % {np.percentile(d, 10):+.1f} to {np.percentile(d, 90):+.1f} dB; its channels' correlation {cc:.2f} (the recording's "
        f"{float(np.corrcoef(y[0], y[1])[0, 1]):.2f})")
    return yy


def cmd_E(a):
    """Rung E's readings (and G's with --rung G): see the brief; the variants' fits are read by --fit."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    out = a.out
    log = L.logger(os.path.join(out, "read_log.txt"))
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    fitpath = os.path.join(out, a.fit)
    sources = L.sources_maestro(L.MAESTRO_TRAIN)
    th = L.init_theta_1c(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    rp = rw.RowParams(dev)
    S = load_state(fitpath, th, rp, sources, dev)
    meta = S.get("meta") or {}
    rows_use = tuple(meta.get("rows_use", ("open", "contact", "halo")))
    sg.ROWS_USE = rows_use
    log(f"== rung {a.rung} read: {fitpath}, {S['step']} steps; rows {'+'.join(rows_use) or 'none'}; the generic pedal factor "
        f"{'off' if meta.get('no_phi') else 'free'} ==")
    parts = set(a.parts.split(","))
    if "static" in parts:
        pedal_up_share(sources, log)
        log("   " + L.report_1c(th).replace("from the truth", "from the scaffold"))
        path_reads(th, log, f"rung {a.rung}")
        D = torch.load("runs/two_stage/rungD/fit.pt", weights_only=False) if os.path.exists("runs/two_stage/rungD/fit.pt") else None
        ln = np.mean([ps["log_noise"].numpy() for ps in S["pieces"]], 0)
        line = "   the noise per band (dB; left | right), the pieces' mean: " + " ".join(f"{v * 10 / np.log(10):.1f}" for v in ln[0]) + " | " + \
               " ".join(f"{v * 10 / np.log(10):.1f}" for v in ln[1])
        def nsr(srcs, pieces):
            """The noise per band over the data's mean coefficient energy in the band (nats), the pieces' mean: the
            noise relative to the signal, so that the two sets' levels do not enter (decision: D23's comparison with
            rung D's noise read relative to each set's own level as well as absolute)."""
            mdct = st2.MDCT(dev)
            bb = torch.as_tensor(st2.band_of_bins(), device=dev)
            out = []
            for s_, ps in zip(srcs, pieces):
                with torch.no_grad():
                    Y = mdct.fwd(torch.as_tensor(s_.y, dtype=F64, device=dev))
                    e = (Y ** 2).mean(1)
                    le = torch.stack([torch.stack([torch.log(e[c][bb == b].mean()) for b in range(len(OCT))]) for c in range(2)]).cpu().numpy()
                out.append(ps["log_noise"].numpy() - le)
                del Y
            return np.mean(out, 0)
        rel = nsr(sources, S["pieces"])
        line_rel = "   the noise over the data's mean coefficient energy per band (dB; left): " + " ".join(f"{v * 10 / np.log(10):.1f}" for v in rel[0])
        if D is not None:
            relD = nsr(L.sources_1c(), D["pieces"])
            line_rel += "; rung D's " + " ".join(f"{v * 10 / np.log(10):.1f}" for v in relD[0]) + "; the difference (nats) " +                         " ".join(f"{v:+.2f}" for v in (rel - relD)[0])
        log(line_rel)
        if D is not None:
            lnD = np.mean([ps["log_noise"].numpy() for ps in D["pieces"]], 0)
            line += "; over rung D's (nats per coefficient, the per-key error's size, D23): " + " ".join(f"{v:+.2f}" for v in (ln - lnD)[0]) + \
                    " | " + " ".join(f"{v:+.2f}" for v in (ln - lnD)[1])
        log(line)
        rs = S.get("rows_start") or {}
        for n in ("open_law", "contact_law", "halo_law"):
            v = rp.leaves()[n].cpu().numpy()
            s0 = rs.get(n)
            dl = (f", rung D's {float(D['rows'][n].mean()):+.2f}" if D is not None else "")
            log(f"   row {n}: mean {v.mean():+.2f} (start {float(s0.mean()) if s0 is not None else float('nan'):+.2f}{dl}), range "
                f"{v.min():+.2f} to {v.max():+.2f}" + ("" if n.split('_')[0] in rows_use else " (not in this fit)"))
        lp_ = th.log_phi.cpu().numpy()
        log(f"   the generic pedal factor: median log phi {np.median(lp_):+.4f}, median |log phi| {np.median(np.abs(lp_)):.4f}, 90 % "
            f"{np.percentile(np.abs(lp_), 90):.4f}")
        ld = th.log_damp.cpu().numpy(); ld0 = th.log_damp0.cpu().numpy()
        log(f"   damper rates against the bank's: median |log ratio| {np.median(np.abs(ld - ld0)):.3f}, median log ratio "
            f"{np.median(ld - ld0):+.3f}; per register's key: " + ", ".join(f"{k}: {np.exp(ld[th.kidx[k]]):.1f}/{np.exp(ld0[th.kidx[k]]):.1f}" for k in (26, 37, 48, 59, 70, 81, 90) if k in th.kidx) +
            "; CC64 law c0 " + " ".join(f"{v:.1f}" for v in th.damp_c0.cpu().numpy()) + ", w " + " ".join(f"{np.exp(v):.2f}" for v in th.damp_logw.cpu().numpy()) +
            ", delay (ms) " + " ".join(f"{v * 1e3:.1f}" for v in th.damp_delay.cpu().numpy()) + ", level " + " ".join(f"{v:+.3f}" for v in th.damp_level.cpu().numpy()))
        board_modes(rp, log, f"rung {a.rung}")
        if a.rung == "G" and os.path.exists("runs/two_stage/rungE/fit.pt"):
            Ef = torch.load("runs/two_stage/rungE/fit.pt", weights_only=False)
            lnE = np.mean([ps["log_noise"].numpy() for ps in Ef["pieces"]], 0)
            log("   the noise over rung E's (nats per coefficient, left | right): " + " ".join(f"{v:+.2f}" for v in (ln - lnE)[0]) +
                " | " + " ".join(f"{v:+.2f}" for v in (ln - lnE)[1]))
            log("   the rows' laws against rung E's (mean): " + ", ".join(f"{n} {float(rp.leaves()[n].mean()):+.2f} (E {float(Ef['rows'][n].mean()):+.2f})"
                                                                for n in ("open_law", "contact_law", "halo_law")))
            # the per-key numbers' movement from the scaffold by register (gross departures only: there is no answer)
            regk = np.array([r6.reg_of(k) for k in th.keys])
            regkc = np.array([r6.reg_of(k) for k, c in th.kc])
            tu = np.abs(th.tune.cpu().numpy()); de = np.abs(th.decay.cpu().numpy()); sh = np.abs(th.shift.cpu().numpy())
            de_s = th.decay.cpu().numpy()
            P_ = th.pow_off.cpu().numpy() * 10 / np.log(10)
            seen = getattr(th, "_pow_seen", None)
            po = np.array([np.abs(P_[i][seen[i]]).mean() if seen is not None and seen[i].any() else np.nan for i in range(len(P_))])
            ag = np.abs(th.att_logg.cpu().numpy()).reshape(len(th.keys), -1).mean(1) if th.att_logg.numel() % len(th.keys) == 0 else None
            for r in range(8):
                mk, mc = regk == r, regkc == r
                if not mk.any():
                    continue
                log(f"      register {r}: tuning {np.median(tu[mk]):.2f} c (max {tu[mk].max():.2f}), decay {np.median(de[mc]) * 100:.1f} % "
                    f"(signed median {np.median(de_s[mc]) * 100:+.1f} %), shifts {np.median(sh[mc]):.2f} c, strike powers {np.nanmedian(po[mc]):.2f} dB" +
                    (f", attack gains {np.median(ag[mk]):.3f} (log)" if ag is not None else ""))
    if "train" in parts:
        loop = L.Loop(sources, th, rp, models, dev, log, out)
        for s_, ps in zip(sources, S["pieces"]):
            s_.pp = {n: ps[n].to(dev) for n in L.PER_PIECE}
        rpath = os.path.join(os.path.dirname(fitpath), "refs.pt")
        if os.path.exists(rpath) and a.fit == "fit.pt":
            L.load_refs(sources, rpath, log)
        else:
            for s_ in sources:
                loop.use(s_)
                sg.refresh_reference(s_, th, models, rp, dev, want_blocks=False)
                sg.refresh_reference(s_, th, models, rp, dev)
        region_bits(loop, L.eval_windows(sources), log, "the training pieces' evaluation windows (25 s at 40 %)")
        del loop
        torch.cuda.empty_cache()
    if "held" in parts:
        hl, hsrc, rb = heldout(fitpath, log, dev, models, damp, os.path.join(os.path.dirname(fitpath), "heldout"), minutes=a.held_minutes,
                               table=bool(a.table))
        if "free" in parts:
            hl.use(hsrc)
            yy = freerun(hl.th, hsrc.pp["gain"], hsrc, models, dev, log, f"rung {a.rung}")
            np.save(os.path.join(os.path.dirname(fitpath), "heldout", "player.npy"), yy.astype(np.float32))


# ================================================================ rung F: the listening set

def cmd_F(a):
    """Three passages of 20 s of the held-out piece (at 26, 65 and 104 s), each in up to four versions under letters
    shuffled per passage: the recording; the scaffold (its numbers, the modal player with rung B's 1 ms rise and table)
    through rung E's path and held-out gains; rung E's player (the scaffold's per-key numbers with E's dampers,
    pedals and rows' random parts) through the same; rung G's player (its numbers and rows) through its own path and
    held-out gains. One common gain per passage (the loudest clip's peak at -1 dBFS), no added floor, float WAV."""
    import soundfile as sf
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    # a.rows_draw 0: the players without the rows' random parts (decision, 2026-12-04: as trained, the contact row's
    # variance is +19 to +48 dB over the recording's own coefficient energy at its top 1 % of coefficients, so its draws
    # drown the piano; runs/two_stage/rungF/contact/contact_vs_y.py)
    outdir = a.outdir or ("samples/night2_stage2" if a.rows_draw else "samples/night2_stage2_norows")
    os.makedirs(outdir, exist_ok=True)
    log = L.logger(os.path.join(a.log_dir or "runs/two_stage/rungF", "log.txt"))
    global HELD_CROP
    if a.piece:                                # another held-out piece (2026-12-04: the first one is one texture throughout)
        L.MAESTRO_HELD, HELD_CROP = a.piece, a.crop
    src = held_source()
    T = src.T_data
    y = src.y[:, :T].astype(np.float64)

    def session(run):
        fp = os.path.join("runs/two_stage", run, "fit.pt")
        hp = a.held_fmt.format(run=run)            # the session's held-out per-piece numbers for this piece
        if not os.path.exists(fp):
            return None
        th = L.init_theta_1c(models, damp, dev)
        th.pitch = torch.zeros((), dtype=F64, device=dev)
        rp = rw.RowParams(dev)
        S = torch.load(fp, weights_only=False)
        for n, v in S["theta"].items():
            setattr(th, n, v.to(dev))
        for n, v in S["rows"].items():
            rp._set(n, v.to(dev))
        H = torch.load(hp, weights_only=False)
        gain = H["pieces"][0]["gain"].to(dev)
        rows_use = tuple((S.get("meta") or {}).get("rows_use", ("open", "contact", "halo")))
        return th, rp, gain, rows_use
    E = session("rungE")
    G = session("rungG")
    versions = {"recording": y}
    th0 = L.init_theta_1c(models, damp, dev)
    th0.pitch = torch.zeros((), dtype=F64, device=dev)
    versions["scaffold"] = through_path(E[0].h, E[2], player_x(th0, src, models, dev), T)
    xe = player_x(E[0], src, models, dev) + (rows_x(E[0], E[1], E[3], src, models, dev) if a.rows_draw else 0.0)
    versions["rung E"] = through_path(E[0].h, E[2], xe, T)
    if G is not None:
        xg = player_x(G[0], src, models, dev) + (rows_x(G[0], G[1], G[3], src, models, dev) if a.rows_draw else 0.0)
        versions["rung G"] = through_path(G[0].h, G[2], xg, T)
    names = list(versions)
    starts = tuple(float(v) for v in a.starts.split(","))
    Lc = int(20 * SR)
    key = []
    lr = np.random.default_rng(2026 if a.rows_draw else 2027)
    rows_txt = "plus its rows' random parts" if a.rows_draw else "without the rows' random parts"
    for i, t in enumerate(starts):
        s0 = int(t * SR)
        clips = {n: versions[n][:, s0:s0 + Lc] for n in names}
        g = 10 ** (-1 / 20) / max(np.abs(c).max() for c in clips.values())
        perm = lr.permutation(len(names))
        for letter, j in zip("ABCD", perm):
            n = names[j]
            fn = f"passage{i + 1}_{letter}.wav"
            sf.write(os.path.join(outdir, fn), (clips[n] * g).T.astype(np.float32), SR, subtype="FLOAT")
            cc = float(np.corrcoef(clips[n][0], clips[n][1])[0, 1])
            key.append(f"{fn}: {n} (channel correlation {cc:.2f})")
            log(f"   passage {i + 1} ({t:.0f}-{t + 20:.0f} s), {fn}: {n}; channel correlation {cc:.2f}; level "
                f"{10 * np.log10(np.mean(clips[n] ** 2) + 1e-30):.1f} dB before the passage's gain {20 * np.log10(g):+.1f} dB")
    open(os.path.join(outdir, "key.txt"), "w").write(
        f"Second night's listening set (2026-12-04): {L.MAESTRO_HELD}, {len(starts)} passages of 20 s at {starts} s; one common gain per passage "
        "(its loudest clip's peak at -1 dBFS); no added floor; 24 kHz float WAV, stereo.\n"
        "recording: MAESTRO's audio.\n"
        "scaffold: the scaffold's numbers (the bank's dampers, no generic pedal decay, no rows), the modal player with rung B's 1 ms rise and table, through rung E's path and held-out gains.\n"
        "rung E: the scaffold's per-key numbers with rung E's dampers, pedal law and generic pedal decay, " + rows_txt + ", through rung E's path and held-out gains.\n"
        "rung G: rung G's adapted numbers, dampers and pedals " + rows_txt + ", through rung G's path and held-out gains.\n\n" +
        "\n".join(key) + "\n")
    log(f"   written: {outdir}/passage[1-{len(starts)}]_[{'ABCD'[:len(names)]}].wav and key.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default="runs/two_stage/rungC")
    ap.add_argument("--fit", default="fit.pt")
    ap.add_argument("--with_c", type=int, default=1)
    ap.add_argument("--table", type=int, default=1)
    ap.add_argument("--rows_draw", type=int, default=1)
    ap.add_argument("--inner", default="own")
    ap.add_argument("--piece", default="")          # F: a held-out piece other than stage2_loop.MAESTRO_HELD
    ap.add_argument("--crop", type=float, default=HELD_CROP)
    ap.add_argument("--starts", default="26,65,104")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--log_dir", default="")
    ap.add_argument("--held_fmt", default="runs/two_stage/{run}/heldout/ckpt.pt")
    ap.add_argument("--rung", default="E")
    ap.add_argument("--parts", default="static,train,held,free")
    ap.add_argument("--held_minutes", type=float, default=5.0)
    a = ap.parse_args()
    {"C": cmd_C, "D": cmd_D, "E": cmd_E, "F": cmd_F}[a.cmd](a)

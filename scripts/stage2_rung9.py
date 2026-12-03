"""Rung 9 of the night brief: the plan's step 2 as a check run. MAESTRO round 1 of 2018, five pieces (four trained,
one held out; drawn with seed 9 among R1's pieces of 150-300 s not used in rung 6: decision), about 30 min of
training from the scaffold (the bank, nothing changed), float32, the loop of scripts/stage2_rung6.py (its decisions
for time: one probe pass at the start, Gaussian weights, the strike powers' EM at steps 0 and 15, the onset search
at step 0).

  train    the session's fit on the four pieces: runs/two_stage/rung9/fit.pt
  heldout  the held-out piece under the session's path and per-key numbers, its per-piece numbers (noise, gains) fitted;
           the objective by region (attacks, between strikes with the pedal up and down), also on a training piece
  player   the player from the MIDI alone on the held-out piece, and the modal player from Pianoteq's tables through
           the same path (grown_synth.md 14.3's strikes: each strike the nearest recorded velocity's take scaled per
           partial, plus its attack residual), the free-run alarm (level by 5 s segment against the recording), and the
           listening set: three 20 s passages x {player, modal player, recording}, lettered at random per passage, one
           common gain, no added floor (samples/night_stage2/, key.txt)
  read     the alarms: the path's T60 against the hall's, the per-key tuning and the other adapted numbers' gross
           departures, the rows, the board modes of the admittance below 330 Hz
"""
import os, sys, json, time, argparse, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import soundfile as sf
import torch

import stage2_rung6 as r6

OUT = "runs/two_stage/rung9"
SAMPLES = "samples/night_stage2"
SR = r6.SR
TRAIN = ["MIDI-Unprocessed_Recital16_MID--AUDIO_16_R1_2018_wav--3",
         "MIDI-Unprocessed_Recital9-11_MID--AUDIO_09_R1_2018_wav--2",
         "MIDI-Unprocessed_Recital13-15_MID--AUDIO_15_R1_2018_wav--2",
         "MIDI-Unprocessed_Recital9-11_MID--AUDIO_09_R1_2018_wav--5"]
HELD = "MIDI-Unprocessed_Recital9-11_MID--AUDIO_09_R1_2018_wav--4"


def logger(name="log.txt"):
    return r6.logger(name, OUT)


HELD_CROP = 150.0          # s: the held-out piece's first 150 s (decision, time: its 4687 strikes in 271 s)


def load_maestro(pid, crop=None):
    idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
    x = idx[pid]
    z = dict(np.load("data/maestro24k/" + x["midi"]))
    y, sr = sf.read("data/maestro24k/" + x["audio"], dtype="float64")
    assert sr == SR
    y = y.T.copy()
    if crop:
        y = y[:, :int(crop * SR)]
        z["notes"] = z["notes"][z["notes"][:, 1] < crop - 0.5]
    return z, y


def build_piece(pid, th, models, damp, dev, dt, rp, log=None, crop=None):
    from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc, stage2_rows as rw
    z, y = load_maestro(pid, crop)
    notes = z["notes"].astype(np.float64)
    T = y.shape[1]
    ctl = sc.Ctl(z)
    D = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    dmp = {k: float(np.exp(float(th.log_damp[th.kidx[k]]))) for k in models}
    st = sc.CtxStrikes(D, notes, ctl, dev, dt, damp=dmp)
    kind, reg, tt = sc.noise_events(notes, ctl, T)
    h0 = th.h.detach().cpu().numpy()
    P = st2.Piece(D, y, h0, np.ones((1, 1)), dev, dt, st=st)
    P.ev = sc.Events(kind, reg, tt, T, dev, dt)
    P.att = sc.AttackWaves(D, dev, dt)
    P.att_theta = th
    th.attach(D, ctl)
    rows = rw.PieceRows(notes, z, models, P.F, dev)
    var = rw.RowVariance(P, rows, rp)
    var.use_attack = True
    bb = st2.band_of_bins()
    e = (P.Y.to(torch.float64) ** 2).mean(dim=1).cpu().numpy()
    ln = torch.as_tensor([[np.log(1e-4 * e[c, bb == b].mean()) for b in range(len(r6.OCT))] for c in range(2)], device=dev)
    for n in ("M_open_up", "M_open_ped", "M_contact"):
        setattr(var, n, getattr(var, n).float().cpu())
    if log:
        log(f"   built {pid[-24:]}: {T / SR:.0f} s, {D.S} strikes; GPU {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated")
    return {"pid": pid, "P": P, "var": var, "rows": rows, "log_noise": ln, "gain": torch.ones(2, dtype=torch.float64, device=dev),
            "a": None, "notes": notes, "notes_true": None, "ctl": ctl, "mins": T / SR / 60, "z": z}


BIG = ("E", "S", "u", "M_open_up", "M_open_ped", "M_contact")


def make_use(pieces, th, dev):
    def use(p):
        for q in pieces:
            want = dev if q is p else torch.device("cpu")
            for n in BIG:
                t = getattr(q["var"], n, None)
                if t is None:
                    continue
                if t.device != want:
                    setattr(q["var"], n, t.to(want))
            if q is not p:
                r6.park(q["P"], want)
        r6.park(p["P"], dev)
        torch.cuda.empty_cache()
        th.log_noise, th.gain = p["log_noise"], p["gain"]
    return use


def refresh(p, th, use):
    P, var = p["P"], p["var"]
    use(p)
    with torch.no_grad():
        P.apply(th, var)
        P.probe_pass(var, want_E=True, want_blocks=False)
        P.apply(th, var)
        P.probe_pass(var, want_S=False)
        P.event_setup()


def start_rows(pieces, th, rp, use):
    """The rows' laws at the noise's median where they have energy (as rung 6)."""
    p = pieces[0]
    use(p)
    with torch.no_grad():
        var = p["var"]
        Vn = __import__("pianonn.stage2", fromlist=["Variance"]).Variance.V(var, th)[0]
        for row, leaf in (("open", "open_law"), ("contact", "contact_law"), ("halo", "halo_law")):
            var.use = {row}
            en = var.row_energy(th)[0]
            nz = en > 0
            if nz.any():
                getattr(rp, leaf).add_(float(np.log(float(torch.median(Vn[nz]) / torch.median(en[nz])))))
        var.use = {"open", "contact", "halo"}


def cmd_train(a):
    from pianonn import stage2 as st2, stage2_ctx as sc, stage2_rows as rw
    import stage2_rung1 as r1
    log = logger("train_log.txt")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    dt = torch.float32
    models, damp = r1.load_bank()
    allk = r6.AllKeys(models)
    h0 = np.zeros((2, 8, r6.HL)); h0[:, :, 0] = 1.0
    th = sc.CtxTheta(allk, h0, dev, damp0=damp)
    rp = rw.RowParams(dev)
    log(f"== rung 9 train: MAESTRO R1, {len(TRAIN)} pieces (held out: {HELD[-24:]}), from the scaffold; float32 ==")
    pieces = [build_piece(pid, th, models, damp, dev, dt, rp, log) for pid in TRAIN]
    th.log_kappa.fill_(math.log(1e-2))
    use = make_use(pieces, th, dev)
    log(f"   {sum(p['mins'] for p in pieces):.1f} min of music, {sum(p['P'].D.S for p in pieces)} strikes, "
        f"{sum(p['P'].D.N for p in pieces)} columns, {sum(p['P'].ev.E for p in pieces)} noise events")
    t0 = time.perf_counter()
    for p in pieces:
        refresh(p, th, use)
        with torch.no_grad():
            p["P"].apply(th, p["var"])
            p["a"], info = p["P"].solve(tol=1e-3, maxiter=400)
            R = (p["P"].Y - p["P"].A(p["a"])).to(torch.float64)                 # the noise from the residual (as rung 6)
            bb = st2.band_of_bins()
            p["log_noise"] = torch.as_tensor([[float(torch.log(torch.mean(R[c][:, bb == b] ** 2))) for b in range(len(r6.OCT))]
                                              for c in range(2)], dtype=torch.float64, device=dev)
            th.log_noise = p["log_noise"]
        if p is pieces[0]:
            start_rows(pieces, th, rp, use)                                      # the rows' laws at that noise's median
            p["rows_start"] = {n: getattr(rp, n).detach().clone().cpu() for n in ("open_law", "contact_law", "halo_law")}
        use(p)
        with torch.no_grad():                                                   # the blocks again under that noise
            p["P"].apply(th, p["var"])
            p["P"].probe_pass(p["var"], want_S=False)
            p["P"].event_setup()
            p["P"].apply(th, p["var"])
            p["a"], info2 = p["P"].solve(x0=p["a"], tol=1e-3, maxiter=400)
        log(f"   {p['pid'][-24:]}: first solve {info['iters']} iterations to {info['resid'][-1]:.1e} ({info['sec_per_iter'] * 1e3:.0f} ms each); "
            f"the noise from its residual, then {info2['iters']} more")
    log(f"   start: {time.perf_counter() - t0:.0f} s")
    pp = st2.PathPrior(dev, r6.T60, r6.session_log_s0(dev))
    opt = r6.Adam(r6.LR)
    leaf_names = [n for n in type(th).KINDS if n in r6.LR and n not in ("log_noise", "gain")] + list(rp.KINDS)
    init = {n: getattr(th, n).detach().clone() for n in ("tune", "inharm", "shift", "decay", "log_damp")}
    budget = a.minutes * 60
    tstart = time.perf_counter()
    step = 0
    hist = []
    def save():
        torch.save({"theta": {n: getattr(th, n).detach().cpu() for n in type(th).KINDS},
                    "rows": {n: t.detach().cpu() for n, t in rp.leaves().items()},
                    "pieces": [{"pid": p["pid"], "a": p["a"].cpu(), "gain": p["gain"].cpu(), "log_noise": p["log_noise"].cpu(),
                                "on": p["P"].D.on.copy(), "notes": p["notes"]} for p in pieces],
                    "init": {n: v.cpu() for n, v in init.items()}, "hist": hist, "rows_start": pieces[0].get("rows_start")},
                   os.path.join(OUT, "fit.pt"))

    while time.perf_counter() - tstart < budget:
      try:
          if step in (0, 15):
              r6.em_strike_powers(th, pieces, log, use=use)
          if step == a.search_at:
              r6.onset_round(pieces, th, log, use=use, exact_budget=a.exact_budget)
          g_acc = {n: None for n in leaf_names}
          tot_bits = 0.0
          ks = []
          for p in pieces:
              P, var = p["P"], p["var"]
              use(p)
              with torch.no_grad():
                  P.apply(th, var)
                  p["a"], info = P.solve(x0=p["a"], tol=a.tol, maxiter=a.kmax)
                  P.st.synth(p["a"][:P.D.N], keep_level=True)
              t = th.copy().requires_grad_(True)
              t._pctx = th._pctx
              rp.requires_grad_(True)
              parts = P.L_parts(p["a"], t, var, r6.WIDTHS, pp if p is pieces[0] else None, occam=False)
              tot = sum(parts.values())
              names = leaf_names + ["log_noise", "gain"]
              src = {**t.leaves(), **rp.leaves()}
              gs = torch.autograd.grad(tot, [src[n] for n in names], allow_unused=True)
              rp.requires_grad_(False)
              for n, gi in zip(names, gs):
                  if n in ("log_noise", "gain"):
                      if gi is not None:
                          p.setdefault("opt", r6.Adam({"log_noise": r6.LR["log_noise"], "gain": r6.LR["gain"]}))
                          p["opt"].step({"log_noise": p["log_noise"], "gain": p["gain"]}, {n: gi.detach()})
                      continue
                  if gi is not None:
                      g_acc[n] = gi.detach() if g_acc[n] is None else g_acc[n] + gi.detach()
              tot_bits += float(tot) / (2 * P.Tp * math.log(2))
              ks.append(info["iters"])
          params = {**{n: getattr(th, n) for n in type(th).KINDS}, **rp.leaves()}
          with torch.no_grad():
              opt.step(params, g_acc)
              th.damp_logw.clamp_(min=math.log(0.5))
          r6.path_step(pieces, th, pp, a.path_iters, use=use)
          step += 1
          med = lambda x: float(torch.median(torch.abs(x)))
          rec = {"step": step, "bits": tot_bits / len(pieces), "k": ks, "sec": time.perf_counter() - tstart,
                 "tune": med(th.tune), "shift": med(th.shift), "decay": med(th.decay), "log_damp": med(th.log_damp - init["log_damp"])}
          hist.append(rec)
          if step % 5 == 1:
              log(f"   step {step} ({rec['sec']:.0f} s): {rec['bits']:+.4f} bits per sample; k {ks}; |departure| median: tune "
                  f"{rec['tune']:.2f} c, shift {rec['shift']:.2f} c, decay {rec['decay']:.3f}, log damp {rec['log_damp']:.3f}")
          if step % 5 == 0:
              save()
      except Exception as e:                       # a crash keeps what was trained (rung 9's first run lost it)
        log(f"   the loop stopped at step {step}: {type(e).__name__}: {str(e)[:200]}")
        save()
        raise
    torch.save({"theta": {n: getattr(th, n).detach().cpu() for n in type(th).KINDS},
                "rows": {n: t.detach().cpu() for n, t in rp.leaves().items()},
                "pieces": [{"pid": p["pid"], "a": p["a"].cpu(), "gain": p["gain"].cpu(), "log_noise": p["log_noise"].cpu(),
                            "on": p["P"].D.on.copy(), "notes": p["notes"]} for p in pieces],
                "init": {n: v.cpu() for n, v in init.items()}, "hist": hist, "rows_start": pieces[0].get("rows_start")},
               os.path.join(OUT, "fit.pt"))
    log(f"   done: {step} steps in {time.perf_counter() - tstart:.0f} s")


def load_fit(dev):
    from pianonn import stage2_ctx as sc, stage2_rows as rw
    import stage2_rung1 as r1
    fit = torch.load(os.path.join(OUT, "fit.pt"), weights_only=False)
    models, damp = r1.load_bank()
    allk = r6.AllKeys(models)
    h0 = np.zeros((2, 8, r6.HL)); h0[:, :, 0] = 1.0
    th = sc.CtxTheta(allk, h0, dev, damp0=damp)
    for n, v in fit["theta"].items():
        setattr(th, n, v.to(dev))
    rp = rw.RowParams(dev)
    for n, v in fit["rows"].items():
        rp._set(n, v.to(dev))
    return fit, th, rp, models, damp


def region_bits(p, th, log, label):
    """The objective at the solved amplitudes by region, per frame: data with 1/2 log det Lam and the constant (nats);
    the amplitudes' prior and the Occam blocks in total. Regions (decision): an attack frame has an onset within its
    window (two hops); the others are between strikes, split by CC64 >= 64 at the frame's centre."""
    from pianonn import stage2 as st2, stage2_ctx as sc
    P, var = p["P"], p["var"]
    with torch.no_grad():
        P.apply(th, var)
        R = (P.Y - P.A(p["a"])).to(torch.float64)
        ll, lr, rr = P.lw.to(torch.float64)
        q = R[0] * (ll * R[0] + lr * R[1]) + R[1] * (lr * R[0] + rr * R[1])
        per = (-0.5 * q + 0.5 * P.ldl.to(torch.float64) - math.log(2 * math.pi)).sum(1).cpu().numpy()     # [F] nats
        amp = float(-0.5 * torch.real(torch.vdot(p["a"], P.prior_apply(p["a"]))))
        # the Occam blocks from the probed blocks (the same estimate as P.occam(), without probing again)
        occ = 0.0
        for s_, Hs in P.blocks.items():
            Q = P.prior.real_block(s_).to(Hs.device)
            occ -= 0.5 * (float(torch.linalg.slogdet((Hs + Hs.T) / 2)[1]) - float(torch.linalg.slogdet(Q)[1]))
    F = len(per)
    hop = st2.NM
    on = np.sort(P.D.on)
    fc = np.arange(F) * hop + hop                                   # frame f covers samples [f hop, f hop + 2 hop)
    att = np.zeros(F, bool)
    for f in range(F):
        lo, hi = fc[f] - hop, fc[f] + hop
        i = np.searchsorted(on, lo)
        att[f] = i < len(on) and on[i] < hi
    c64 = sc.step_value(p["ctl"].sus_t, p["ctl"].sus_v, np.clip(fc, 0, None) / SR)
    reg = {"attacks": att, "between, pedal up": ~att & (c64 < 64), "between, pedal down": ~att & (c64 >= 64)}
    n_per_frame = 2 * hop
    line = []
    for name, m in reg.items():
        if m.any():
            line.append(f"{name} {per[m].sum() / (m.sum() * n_per_frame) / math.log(2):+.4f} ({int(m.sum())} frames)")
    tot = (per.sum() + amp + occ) / (F * n_per_frame) / math.log(2)
    log(f"   {label}: bits per sample by region (data with log det and constant): " + "; ".join(line) +
        f"; the amplitudes' prior {amp / (F * n_per_frame) / math.log(2):+.4f}, the Occam blocks {occ / (F * n_per_frame) / math.log(2):+.4f}; "
        f"all {tot:+.4f}")
    return per, att


def cmd_heldout(a):
    log = logger("read_log.txt")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    fit, th, rp, models, damp = load_fit(dev)
    log(f"== rung 9 held out: {HELD[-24:]} under the session's path and per-key numbers ==")
    p = build_piece(HELD, th, models, damp, dev, torch.float32, rp, log, crop=HELD_CROP)
    use = make_use([p], th, dev)
    refresh(p, th, use)
    from pianonn import stage2 as st2
    with torch.no_grad():
        p["P"].apply(th, p["var"])
        p["a"], info = p["P"].solve(tol=1e-3, maxiter=400)
        R = (p["P"].Y - p["P"].A(p["a"])).to(torch.float64)                     # its noise from the residual (as training)
        bb = st2.band_of_bins()
        p["log_noise"] = torch.as_tensor([[float(torch.log(torch.mean(R[c][:, bb == b] ** 2))) for b in range(len(r6.OCT))]
                                          for c in range(2)], dtype=torch.float64, device=dev)
        th.log_noise = p["log_noise"]
        p["P"].apply(th, p["var"])
        p["P"].probe_pass(p["var"], want_S=False)
        p["P"].event_setup()
        p["P"].apply(th, p["var"])
        p["a"], info = p["P"].solve(x0=p["a"], tol=1e-3, maxiter=400)
    region_bits(p, th, log, "held out, its noise from the first residual, gains 1")
    opt = r6.Adam({"log_noise": r6.LR["log_noise"], "gain": r6.LR["gain"]})
    t0 = time.perf_counter()
    for it in range(a.steps):
        P = p["P"]
        with torch.no_grad():
            P.apply(th, p["var"])
            p["a"], info = P.solve(x0=p["a"], tol=a.tol, maxiter=a.kmax)
        t = th.copy().requires_grad_(True)
        t._pctx = th._pctx
        parts = P.L_parts(p["a"], t, p["var"], r6.WIDTHS, None, occam=False)
        gs = torch.autograd.grad(sum(parts.values()), [t.log_noise, t.gain])
        opt.step({"log_noise": p["log_noise"], "gain": p["gain"]}, {"log_noise": gs[0].detach(), "gain": gs[1].detach()})
        th.log_noise, th.gain = p["log_noise"], p["gain"]
    with torch.no_grad():
        p["P"].apply(th, p["var"])
        p["a"], info = p["P"].solve(x0=p["a"], tol=1e-4, maxiter=200)
    log(f"   per-piece numbers: {a.steps} steps in {time.perf_counter() - t0:.0f} s; gains {p['gain'].cpu().numpy().round(3)}; "
        f"last solve {info['iters']} iterations to {info['resid'][-1]:.1e}")
    region_bits(p, th, log, "held out, its per-piece numbers fitted")
    torch.save({"a": p["a"].cpu(), "gain": p["gain"].cpu(), "log_noise": p["log_noise"].cpu(), "on": p["P"].D.on.copy()},
               os.path.join(OUT, "heldout.pt"))
    # a training piece under the same reading (the session's own numbers)
    del p
    torch.cuda.empty_cache()
    pc = fit["pieces"][0]
    q = build_piece(pc["pid"], th, models, damp, dev, torch.float32, rp, None)
    from pianonn import grown_ctx as gc
    notes = pc["notes"]
    use = make_use([q], th, dev)
    q["log_noise"], q["gain"] = pc["log_noise"].to(dev), pc["gain"].to(dev)                # no onset moved: the same design
    refresh(q, th, use)
    q["a"] = pc["a"].to(dev)
    with torch.no_grad():
        q["P"].apply(th, q["var"])
        q["a"], info = q["P"].solve(x0=q["a"], tol=1e-4, maxiter=200)
    region_bits(q, th, log, f"training piece {pc['pid'][-24:]}")


def player_amps(D, models, th, tabs, rng):
    """Per strike, the table's strike (grown_modal.strike_for: the nearest recorded velocity's take, scaled per partial
    to the interpolated power) in the design's order, and its attack residual."""
    import grown_modal as gm
    a = np.zeros(D.N, complex)
    res = []
    for s in range(D.S):
        k = int(D.key[s])
        A, r = gm.strike_for(models[k], tabs[k], float(D.vel[s]), take=int(rng.integers(0, 3)))
        a[D.off[s]:D.off[s + 1]] = A[D.kd[k]["order"]]
        res.append(r)
    return a, res


def cmd_player(a):
    from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc
    import grown_modal as gm
    log = logger("read_log.txt")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    fit, th, rp, models, damp = load_fit(dev)
    hp = os.path.join(OUT, "heldout.pt")
    # the held-out gains' fit ran out of memory (rung 9): gains at 1 then (decision)
    ho = torch.load(hp, weights_only=False) if os.path.exists(hp) else {"gain": torch.ones(2, dtype=torch.float64)}
    z, y = load_maestro(HELD, HELD_CROP)
    notes = z["notes"].astype(np.float64)
    T = y.shape[1]
    ctl = sc.Ctl(z)
    D = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    tabs = {k: gm.load_table(argparse.Namespace(noise=-54.0, tag="", out="runs/grown/modal"), k) for k in np.unique(D.key)}
    rng = np.random.default_rng(91)
    A, res = player_amps(D, models, th, tabs, rng)
    att = sc.AttackWaves(D, dev, torch.float64)
    from pianonn.stage2_ctx import CtxTheta
    import stage2_rung1 as r1
    th0 = CtxTheta(r6.AllKeys(models), np.zeros((2, 8, 1)), dev, damp0=damp)        # the scaffold's numbers
    out = {}
    for name, t in (("player", th), ("modal", th0)):
        dmp = {k: float(np.exp(float(t.log_damp[t.kidx[k]]))) for k in models}
        st = sc.CtxStrikes(D, notes, ctl, dev, torch.float64, damp=dmp)
        t.attach(D, ctl)
        with torch.no_grad():
            t.apply_strikes(st)
            sc_ = torch.exp(0.5 * t.prior_logg(D)).to(torch.complex128)            # the soft pedal and the strike powers
            if name == "modal":
                sc_ = torch.exp(0.5 * t.prior_logg(D) - 0.5 * t.pow_off[t._pctx[id(D)].kc, t._pctx[id(D)].vb]).to(torch.complex128)
            x = st.synth(torch.as_tensor(A, device=dev) * sc_)                    # [8, T]
            x = x + att.synth(t.att_logg, t.kidx).to(x.dtype)                     # the attack residual, its band gains
            path = st2.Path(th.h.to(torch.float64), T, 1 << int(math.ceil(math.log2(min(T + th.h.shape[-1], 2 ** 22)))))
            yy = path.fwd(x) * ho["gain"].to(dev)[:, None]
        out[name] = yy.cpu().numpy()
    seg = int(5 * SR)
    lv = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-30)
    for name in ("player", "modal"):
        d = np.array([lv(out[name][:, i:i + seg]) - lv(y[:, i:i + seg]) for i in range(0, T - seg, seg) if lv(y[:, i:i + seg]) > -70])
        log(f"   free-run alarm, {name}: level by 5 s segment against the recording (n {len(d)}): median {np.median(d):+.1f} dB, "
            f"10-90 % {np.percentile(d, 10):+.1f} to {np.percentile(d, 90):+.1f} dB")
    # the listening set
    os.makedirs(SAMPLES, exist_ok=True)
    L = int(20 * SR)
    starts = [int(f * (T - L)) for f in (0.2, 0.5, 0.8)]                          # decision: three fixed points
    clips = {}
    for i, s0 in enumerate(starts):
        for name, v in (("player", out["player"]), ("modal", out["modal"]), ("recording", y)):
            clips[(i, name)] = v[:, s0:s0 + L]
    peak = max(np.abs(c).max() for c in clips.values())
    g = 10 ** (-1 / 20) / peak
    key = []
    lr = np.random.default_rng(92)
    for i in range(3):
        names = ["player", "modal", "recording"]
        perm = lr.permutation(3)
        for letter, j in zip("ABC", perm):
            fn = f"passage{i + 1}_{letter}.wav"
            sf.write(os.path.join(SAMPLES, fn), (clips[(i, names[j])] * g).T, SR, subtype="FLOAT")
            key.append(f"{fn}: {names[j]}")
    open(os.path.join(SAMPLES, "key.txt"), "w").write(
        f"Rung 9 listening set: {HELD}, three 20 s passages starting at {[round(s / SR, 1) for s in starts]} s; one common gain "
        f"({20 * np.log10(g):+.1f} dB, the loudest clip's peak at -1 dBFS); no added floor; 24 kHz float WAV.\n"
        "player: the trained session's numbers and path, strikes from Pianoteq's tables scaled by the learned strike powers, the attack residual with the learned band gains;\n"
        "modal: the scaffold's numbers (grown_synth.md 14.3's strikes, the attack residual as the takes' mean) through the same path and gains;\n"
        "recording: MAESTRO's audio.\n\n" + "\n".join(key) + "\n")
    log(f"   listening set: {SAMPLES}/passage[1-3]_[ABC].wav and key.txt (common gain {20 * np.log10(g):+.1f} dB)")


def cmd_read(a):
    log = logger("read_log.txt")
    fit = torch.load(os.path.join(OUT, "fit.pt"), weights_only=False)
    TH, hist = fit["theta"], fit["hist"]
    log(f"== rung 9 read (alarms) ==")
    log(f"   the run: {len(hist)} steps in {hist[-1]['sec']:.0f} s; objective {hist[0]['bits']:+.4f} -> {hist[-1]['bits']:+.4f} bits per sample")
    h = TH["h"].numpy()
    bands = [(0 if c == r6.OCT[0] else c / np.sqrt(2), SR / 2 + 1 if c == r6.OCT[-1] else c * np.sqrt(2)) for c in r6.OCT]
    # the path's T60 per band: the slope of the band's energy envelope (Schroeder integral) from -5 to -25 dB
    lines = []
    for r in range(8):
        t60 = []
        for lo, hi in bands:
            X = np.fft.rfft(h[:, r], axis=-1)
            f = np.fft.rfftfreq(h.shape[-1], 1 / SR)
            xb = np.fft.irfft(X * ((f >= lo) & (f < hi)), h.shape[-1], axis=-1)
            e = np.sum(xb ** 2, 0)[r6.DIRECT:]
            sch = np.cumsum(e[::-1])[::-1]
            sd = 10 * np.log10(sch / sch[0] + 1e-30)
            i5, i25 = np.argmax(sd <= -5), np.argmax(sd <= -25)
            t60.append(60 * (i25 - i5) / SR / 20 if i25 > i5 else float("nan"))
        lines.append(f"      register {r}: " + " ".join(f"{v:.2f}" for v in t60))
    log(f"   the path's T60 (s) per band {r6.OCT} (Schroeder, -5 to -25 dB, after the direct 30 ms); the hall's on 2018: " +
        " ".join(f"{r6.T60[c]:.2f}" for c in r6.OCT))
    for l_ in lines:
        log(l_)
    tu, sh, de = TH["tune"].numpy(), TH["shift"].numpy(), TH["decay"].numpy()
    q = lambda x, p_: float(np.percentile(np.abs(x), p_))
    log(f"   per-key tuning (cents, against the scaffold): median |.| {q(tu, 50):.2f}, 90 % {q(tu, 90):.2f}, max {np.abs(tu).max():.2f}; "
        f"mean {tu.mean():+.2f} (4.0: R1 +0.8 cents overall re Pianoteq)")
    log(f"   shifts |.| median {q(sh, 50):.2f} c (90 % {q(sh, 90):.2f}); decay factors |.| median {q(np.exp(de) - 1, 50) * 100:.1f} % "
        f"(90 % {q(np.exp(de) - 1, 90) * 100:.1f} %); damper log ratio to the bank's median {q(TH['log_damp'].numpy() - fit['init']['log_damp'].numpy(), 50):.3f}; "
        f"|log phi| median {q(TH['log_phi'].numpy(), 50):.3f}")
    po = TH["pow_off"].numpy()
    seen = po != 0
    log(f"   strike powers (EM offsets, dB): median {np.median(po[seen]) * 10 / np.log(10):+.2f}, 10-90 % "
        f"{np.percentile(po[seen], 10) * 10 / np.log(10):+.2f} to {np.percentile(po[seen], 90) * 10 / np.log(10):+.2f} (n {seen.sum()} cells)")
    rs0 = fit.get("rows_start") or {}
    for n in ("open_law", "contact_law", "halo_law"):
        v = fit["rows"][n].numpy()
        v0 = rs0[n].numpy() if n in rs0 else np.full_like(v, np.nan)
        log(f"   row {n}: mean {v.mean():+.2f} (start {v0.mean():+.2f}: moved {(v - v0).mean():+.2f} nats in the mean), range "
            f"{v.min():+.2f} to {v.max():+.2f} (log energy at the knots)")
    R6 = os.path.join(r6.OUT, "fit.pt")
    if os.path.exists(R6):
        F6 = torch.load(R6, weights_only=False)["rows"]
        log("   against step 1a's rows (rung 6): " + "; ".join(f"{n} {F6[n].numpy().mean():+.2f}" for n in ("open_law", "contact_law", "halo_law")))
    adm = {n: v.numpy() for n, v in fit["rows"].items() if n.startswith("adm_")}
    if "adm_log_fm" in adm:
        fm = np.exp(adm["adm_log_fm"])
        log(f"   the admittance's modes below 330 Hz: {int(np.sum(fm < 330))} of {len(fm)} (record: 8 below 330 Hz on one grand); "
            f"their frequencies " + " ".join(f"{v:.0f}" for v in np.sort(fm[fm < 330])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--kmax", type=int, default=40)
    ap.add_argument("--path_iters", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--exact_budget", type=float, default=0.0)
    ap.add_argument("--search_at", type=int, default=-1)
    ap.add_argument("--crop", type=float, default=0.0)
    a = ap.parse_args()
    {"train": cmd_train, "heldout": cmd_heldout, "player": cmd_player, "read": cmd_read}[a.cmd](a)

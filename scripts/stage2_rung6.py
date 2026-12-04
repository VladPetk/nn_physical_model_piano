"""Rung 6 of the night brief (the plan's step 1a): resonance off, the right inner structure, known changes.

  make   the known answer for three pieces of 2018 (runs/two_stage/stems: each key's stem from Pianoteq with the
         resonance and the pedal noise off, and a pedal-noise stem):
         - every key's sound (the stem's two channels averaged: the model's strings are one signal per key) through a
           planted stereo response per key: a direct impulse and four early reflections at 5-30 ms whose delays and
           gains move along the register (+-1.5 ms, +-25 %), the right channel's direct gain +-1 dB along the
           register, and a noise tail at 2018's T60 per octave band (runs/plan_checks/u1_hall/u1_hall.txt) at the
           direct-to-reverberant ratio per band of runs/plan_checks/u1_hall/drr.txt (125/250 Hz +10, 500 Hz +2,
           1-2 kHz +6, 4 kHz +8 dB; 8 kHz +8, not measured: decision), the tail the register's noise and the key's own
           mixed at cos 0.3 / sin 0.3 (alike within a register, not equal); the pedal stem through the mean of the
           registers' responses
         - the MIDI given to the fit: each note moved as a whole by a scatter N(0, 5 ms) clipped at +-12 ms (MAESTRO's
           4-6 ms, interactions.md 3)
         - the scaffold's numbers changed on two thirds of the keys (seeded): tuning U(+-3) cents, inharmonicity
           U(+-0.5e-4), each partial's shift N(0, 1 cent), decay factor U(+-10 %), the strike prior's power per
           partial U(+-1 dB); the rest at the scaffold's (the truth is the scaffold: the bank was fitted to these
           Pianoteq takes)
         - before the run: the movement the planted direct parts explain for the unchanged keys, per number
"""
import os, sys, json, time, argparse, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
from scipy.signal import oaconvolve

OUT = "runs/two_stage/rung6"
STEMS = "runs/two_stage/stems"
SRC = "data/pianoteq/steinway_d_dry_music"
PIECES = ["MIDI-Unprocessed_Recital17-19_MID--AUDIO_19_R1_2018_wav--5",
          "MIDI-Unprocessed_Recital9-11_MID--AUDIO_10_R1_2018_wav--3",
          "MIDI-Unprocessed_Recital1-3_MID--AUDIO_03_R1_2018_wav--4"]
SR = 24000
HL = 3 * SR
OCT = (125, 250, 500, 1000, 2000, 4000, 8000)
T60 = {125: 2.65, 250: 2.30, 500: 1.91, 1000: 1.82, 2000: 1.73, 4000: 1.40, 8000: 1.2}
DRR = {125: 10.0, 250: 10.0, 500: 2.0, 1000: 6.0, 2000: 6.0, 4000: 8.0, 8000: 8.0}
DIRECT = int(0.030 * SR)


def logger(name="log.txt", out=None):
    out = out or OUT
    os.makedirs(out, exist_ok=True)
    fh = open(os.path.join(out, name), "a")
    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


def reg_of(k):
    return min(max((int(k) - 21) // 11, 0), 7)


def band_noise(seed, n=HL):
    """A unit noise shaped per band: each band decaying at its T60 from 5 ms, scaled to 10^(-DRR/10) of the impulse's
    energy in the band (planted_hall's form, per-band ratio)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    f = np.fft.rfftfreq(n, 1 / SR)
    W = np.fft.rfft(rng.standard_normal(n))
    h = np.zeros(n)
    for c in OCT:
        lo = 0.0 if c == OCT[0] else c / np.sqrt(2)
        hi = SR / 2 + 1 if c == OCT[-1] else c * np.sqrt(2)
        band = np.fft.irfft(W * ((f >= lo) & (f < hi)), n) * 10 ** (-3 * t / T60[c])
        band[:int(0.005 * SR)] = 0
        frac = np.mean((f >= lo) & (f < hi))
        h += band * np.sqrt(10 ** (-DRR[c] / 10) * frac / np.sum(band ** 2))
    return h


def session_log_s0(dev=None):
    """The tail prior's level per band from the session's measured T60 and direct-to-reverberant ratio (the plan's
    4.0, 2018: T60 and DRR above), in closed form for the prior's own form (a noise tail from 5 ms, white within the
    band, decaying 60 dB in T60, its energy 10^(-DRR/10) of a unit direct impulse's in the band): the coefficient
    variance at the prior's time origin (the end of the direct 30 ms) is 10^(-DRR/10) 13.8 / (T60 SR) exp(-13.8 x
    0.025 / T60) (decision; the code had log s0 = -20, about 1e-4 of that, which holds the tail at zero)."""
    T6 = np.array([T60[c] for c in OCT])
    dr = np.array([DRR[c] for c in OCT])
    return np.log(10 ** (-dr / 10) * np.log(1e6) / (T6 * SR) * np.exp(-np.log(1e6) * 0.025 / T6))


def key_response(k):
    """[2, HL] the planted response of key k."""
    r = reg_of(k)
    u = (k - (21 + 11 * r + 5)) / 5.5                                   # -1..1 along the register
    rng = np.random.default_rng(100 + r)
    out = np.zeros((2, HL))
    th = 0.3
    for c in range(2):
        h = np.zeros(HL)
        h[0] = 1.0 if c == 0 else 10 ** (u / 20)
        d0 = np.array([6.0, 11.0, 18.0, 26.0])
        sd, sg = rng.choice([-1, 1], 4), rng.choice([-1, 1], 4)
        g0 = np.array([0.5, 0.4, 0.3, 0.25]) * rng.choice([-1, 1], 4)
        for i in range(4):
            d = (d0[i] + 1.5 * u * sd[i] + (2.0 if c else 0.0)) * 1e-3 * SR
            g = g0[i] * (1 + 0.25 * u * sg[i])
            j = int(np.floor(d)); fr = d - j
            h[j] += g * (1 - fr); h[j + 1] += g * fr
        tail = np.cos(th) * band_noise(1000 + 10 * r + c) + np.sin(th) * band_noise(5000 + 10 * k + c)
        out[c] = h + tail
    return out


def cmd_make(a):
    log = logger()
    log("== rung 6 make: the known answer (stems through planted per-key responses, the MIDI scattered, the "
        "scaffold changed) ==")
    rng = np.random.default_rng(6)
    keys_all = np.arange(21, 109)
    changed = np.zeros(88, bool)
    changed[rng.permutation(88)[:59]] = True
    pert = {"changed_keys": keys_all[changed].tolist(),
            "tune": np.where(changed, rng.uniform(-3, 3, 88), 0.0).tolist(),
            "inharm": np.where(changed, rng.uniform(-0.5, 0.5, 88), 0.0).tolist(),
            "seed_cluster": 61}
    json.dump(pert, open(os.path.join(OUT, "perturbation.json"), "w"))
    resp = {k: key_response(k) for k in keys_all}
    np.save(os.path.join(OUT, "responses.npy"), np.stack([resp[k] for k in keys_all]))
    for pid in PIECES:
        z = np.load(os.path.join(SRC, "midi", pid + ".npz"))
        notes = z["notes"].astype(np.float64)
        T = None
        y = None
        for k in np.unique(notes[:, 0]).astype(int):
            s = np.load(os.path.join(STEMS, pid, f"key{k}.npy")).astype(np.float64)
            m = s.mean(1)
            if y is None:
                T = len(m)
                y = np.zeros((2, T))
            for c in range(2):
                y[c] += oaconvolve(m, resp[k][c])[:T]
        p = np.load(os.path.join(STEMS, pid, "pedal.npy")).astype(np.float64).mean(1)
        hm = np.mean([resp[k] for k in keys_all], 0)
        for c in range(2):
            y[c] += oaconvolve(p, hm[c])[:T]
        np.save(os.path.join(OUT, f"{pid}_y.npy"), y.astype(np.float32))
        eps = np.clip(rng.normal(0, 0.005, len(notes)), -0.012, 0.012)
        nf = notes.copy()
        nf[:, 1] += eps
        nf[:, 2] += eps
        np.savez(os.path.join(OUT, f"{pid}_midi.npz"), notes=nf, notes_true=notes, eps=eps,
                 **{k: z[k] for k in z.files if k != "notes"})
        log(f"   {pid}: {T / SR:.0f} s, {len(notes)} strikes, {len(np.unique(notes[:, 0]))} keys; peak "
            f"{20 * np.log10(np.abs(y).max()):.1f} dBFS; scatter sd {eps.std() * 1e3:.1f} ms")
    # the movement the direct parts explain for the unchanged keys: each partial's level, its key's direct part
    # against its register's mean direct part (both channels' power), in dB
    sys.path.insert(0, "scripts")
    import stage2_rung1 as r1
    models, damp = r1.load_bank()
    expl = {}
    for r in range(8):
        ks = [k for k in keys_all if reg_of(k) == r]
        Hm = np.fft.rfft(np.mean([resp[k][:, :DIRECT] for k in ks], 0), 1 << 16)
        fgrid = np.fft.rfftfreq(1 << 16, 1 / SR)
        Pm = np.mean(np.abs(Hm) ** 2, 0)
        for k in ks:
            if k not in models:
                continue
            Hk = np.fft.rfft(resp[k][:, :DIRECT], 1 << 16)
            Pk = np.mean(np.abs(Hk) ** 2, 0)
            m = models[k]
            for c in np.unique(m.cluster):
                f = float(np.mean(m.f[m.cluster == c]))
                expl[f"{k}:{int(c)}"] = float(10 * np.log10(np.interp(f, fgrid, Pk) / np.interp(f, fgrid, Pm)))
    json.dump(expl, open(os.path.join(OUT, "expected_power_db.json"), "w"))
    v = np.array([expl[x] for x in expl if not changed[int(x.split(":")[0]) - 21]])
    log(f"   expected movement of the unchanged keys (before the run): each partial's strike power by its key's direct "
        f"part against its register's mean: median |.| {np.median(np.abs(v)):.2f} dB, 90 % {np.percentile(np.abs(v), 90):.2f} dB, "
        f"max {np.abs(v).max():.2f} dB (n {len(v)} partials of {int((~changed).sum())} keys); tuning, inharmonicity, "
        f"shifts and decay factors: 0 (a time-invariant direct part changes no partial's frequency or decay; its "
        f"delay goes to the onsets): written to expected_power_db.json")





# ================================================================ the fit

import torch


def park(P, where):
    """A piece's per-strike blocks, its preconditioner's inverses and its path's spectrum moved to where (the GPU for
    the piece in use, the CPU for the others: three pieces' blocks do not fit beside each other)."""
    if getattr(P, "blocks", None) and getattr(P, "_pc", None):
        # the blocks (float64) once the preconditioner is built from them: always on the CPU (the EM and the
        # searches move what they use)
        for s_, b in list(P.blocks.items()):
            if b.device.type != "cpu":
                P.blocks[s_] = b.cpu()
    if getattr(P, "_pc", None):
        for k_, (idx, Mi) in list(P._pc.items()):
            if Mi.device != where:
                P._pc[k_] = (idx.to(where), Mi.to(where))
    if getattr(P.path, "Hf", None) is not None and P.path.Hf.device != where:
        P.path.Hf = P.path.Hf.to(where)
    # the strikes' per-key tensors (rows, bases, layout) too
    for bt in getattr(P.st, "batches", []):
        for k_, v in list(bt.items()):
            if torch.is_tensor(v) and v.device != where:
                bt[k_] = v.to(where)
    for n_ in ("Y", "Y0", "Yatt", "ldl"):           # lw stays: the path step uses every piece's weights
        v = getattr(P, n_, None)
        if torch.is_tensor(v) and v.device != where:
            setattr(P, n_, v.to(where))


class AllKeys:
    """A stand-in for a Strikes object over all 88 keys (the modes sorted by rate, as grown_ctx.Design sorts them), so
    that one Theta holds the session's per-key numbers for every piece."""

    def __init__(self, models):
        self.keys = sorted(models)
        self.base = {}
        for k in self.keys:
            m = models[k]
            o = np.argsort(m.rate, kind="stable")
            self.base[k] = (m.f[o].copy(), m.rate[o].copy(), m.cluster[o].copy())
        self.lay = None


def path_normal(P, X, v, pp, lw_list=None):
    """The data term's normal operator in the path for fixed register signals: sum over pieces of
    A_x^T Lam A_x v (A_x v = gain M(sum_r v_r * x_r)) plus the tail prior's precision on v's tail."""
    from pianonn import stage2 as st2
    out = torch.zeros_like(v)
    for Pi, Xi in zip(P, X):
        # in float64 (decision): the weights span about 1e13 on the known answer, and in float32 the tail's terms
        # drowned in the direct part's rounding (rung 6: the path CG's residual grew)
        X64 = Xi.to(torch.float64)
        pa = st2.Path(v.to(torch.float64), Pi.T, Pi.path.nf)
        y = pa.fwd(X64)
        C = Pi.gain.to(torch.float64)[:, None, None] * Pi.mdct.fwd(Pi.pad(y))
        g = Pi.mdct.inv(Pi.weight(C) * Pi.gain.to(torch.float64)[:, None, None])[:, :Pi.T]
        out = out + path_corr(g, X64, v.shape[-1], Pi.path.nf).to(v.dtype)
    if pp is not None:
        vt = v.clone().requires_grad_(True)
        with torch.enable_grad():
            lp = pp.logp(vt)
            gr = torch.autograd.grad(lp, vt, create_graph=True)[0]
        # the prior is Gaussian: its Hessian-vector product is -grad at v (with the constant part dropped)
        out = out - gr.detach() + 0.0
    return out


def path_precond(P, X, pp, shape):
    """The path CG's preconditioner (decision; rung 6 found the unpreconditioned CG stalled, the tail held at zero by
    the tail prior's precision, up to 1e15 at late times): per channel and register the data term's curvature along
    the impulse direction, gain^2 x the register signal's energy under the channel's weights, coefficient by
    coefficient (summed over pieces), on the direct part; on the tail, in the prior's transform, that scalar plus the
    prior's precision per coefficient. The night's scalar, the MEAN weight x the energy, was 1e6 too large: the
    weights are large only in the empty coefficients, where the signal is not (the path check of 2026-12-03)."""
    from pianonn import stage2 as st2
    d = torch.zeros(shape[0], shape[1], dtype=torch.float64, device=X[0].device)
    for Pi, Xi in zip(P, X):
        Xm = Pi.mdct.fwd(Pi.pad(Xi.to(torch.float64))) ** 2                        # [R, F, N]
        d[0] += float(Pi.gain[0]) ** 2 * torch.einsum("fn,rfn->r", Pi.lw[0].to(torch.float64), Xm)
        d[1] += float(Pi.gain[1]) ** 2 * torch.einsum("fn,rfn->r", Pi.lw[2].to(torch.float64), Xm)
        del Xm
    d = torch.clamp(d, min=float(d.max()) * 1e-12 + 1e-300)
    prec = torch.exp(-(pp.logvar_t + pp.log_s0[pp.bb][None, :])) if pp is not None else None   # [F, N]
    L = shape[-1]

    def Minv(r):
        out = torch.empty_like(r)
        out[..., :st2.DIRECT] = r[..., :st2.DIRECT] / d[..., None]
        if pp is None:
            out[..., st2.DIRECT:] = r[..., st2.DIRECT:] / d[..., None]
            return out
        C = pp.coefs(r)                                                           # [2, R, F, N]
        C = C / (d[:, :, None, None] + prec[None, None])
        out[..., st2.DIRECT:] = pp.inv(C, L - st2.DIRECT)
        return out
    return Minv


def path_corr(g, X, L, nf):
    """d/dh of sum_c <g_c, sum_r h_cr * x_r> : [2, R, L], h_cr's sample tau gets sum_t g_c(t) x_r(t - tau)."""
    T = g.shape[-1]
    lc = nf - L
    out = torch.zeros(2, X.shape[0], L, dtype=g.dtype, device=g.device)
    gp = torch.cat([g, torch.zeros(2, nf, dtype=g.dtype, device=g.device)], 1)
    for c0 in range(0, T, lc):
        Xf = torch.fft.rfft(X[:, c0:c0 + lc], nf)                         # [R, F]
        Gf = torch.fft.rfft(gp[:, c0:c0 + nf], nf)                        # [2, F]
        out += torch.fft.irfft(Gf[:, None, :] * torch.conj(Xf)[None, :, :], nf)[:, :, :L]
    return out


LR = {"tune": 0.05, "inharm": 0.02, "shift": 0.05, "decay": 0.005, "log_damp": 0.01, "damp_c0": 0.5, "damp_logw": 0.02,
      "damp_delay": 0.0005, "damp_level": 0.01, "log_phi": 0.005, "soft_loggamma": 0.02, "ev_w": 0.002,
      "ev_logvar": 0.05, "log_kappa": 0.05, "open_law": 0.05, "contact_law": 0.05, "halo_law": 0.05,
      "adm_log_fm": 0.002, "adm_log_eta": 0.01, "adm_c": 0.01, "adm_s": 0.01, "log_noise": 0.05, "gain": 0.002,
      "att_logg": 0.02}
WIDTHS = {"tune": 5.0, "inharm": 0.5, "shift": 2.0, "decay": 0.3, "gain": 0.1, "log_damp": 0.5, "damp_level": 1.0,
          "log_phi": 0.3, "damp_c0": 20.0, "damp_delay": 0.02, "att_logg": 0.5}


class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-12):
        self.lr, self.b1, self.b2, self.eps, self.m, self.v, self.t = lr, b1, b2, eps, {}, {}, 0

    def step(self, params, grads):
        """params, grads: {name: tensor}; ascent (the objective is a log-likelihood)."""
        self.t += 1
        for n, g in grads.items():
            if n not in self.lr or g is None:
                continue
            m = self.m.setdefault(n, torch.zeros_like(g))
            v = self.v.setdefault(n, torch.zeros_like(g))
            m.mul_(self.b1).add_((1 - self.b1) * g)
            v.mul_(self.b2).add_((1 - self.b2) * g * g)
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            params[n].add_(self.lr[n] * mh / (torch.sqrt(vh) + self.eps))


def cmd_train(a):
    from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc, stage2_rows as rw
    import stage2_rung1 as r1
    log = logger("train_log.txt", a.out)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    dt = torch.float32
    models, damp = r1.load_bank()
    if a.inner == "neighbour":
        models = neighbour_bank(models)
        log(f"   rung 7 (1b): each partial's inner pattern from the neighbouring key (neighbour_bank)")
    pert = json.load(open(os.path.join(OUT, "perturbation.json")))
    allk = AllKeys(models)
    h0 = np.zeros((2, 8, HL)); h0[:, :, 0] = 1.0
    th = sc.CtxTheta(allk, h0, dev, damp0=damp)
    rp = rw.RowParams(dev)
    # the changes: per key (tune, inharm) from perturbation.json, per cluster drawn here (seeded)
    rng = np.random.default_rng(pert["seed_cluster"])
    changed = np.isin(np.array(th.keys), pert["changed_keys"])
    for i, k in enumerate(th.keys):
        th.tune[i] = pert["tune"][k - 21]
        th.inharm[i] = pert["inharm"][k - 21]
    ch_kc = np.array([changed[th.kidx[k]] for k, c in th.kc])
    sh = np.where(ch_kc, rng.normal(0, 1.0, len(th.kc)), 0.0)
    de = np.where(ch_kc, rng.uniform(-0.1, 0.1, len(th.kc)), 0.0)
    po = np.where(ch_kc, rng.uniform(-1, 1, len(th.kc)) * np.log(10) / 10, 0.0)
    th.shift += torch.as_tensor(sh, device=dev)
    th.decay += torch.as_tensor(de, device=dev)
    th.pow_off += torch.as_tensor(po, device=dev)[:, None]
    init = {n: getattr(th, n).detach().clone() for n in ("tune", "inharm", "shift", "decay", "pow_off")}
    log(f"== rung 6 train: {len(PIECES)} pieces, {int(changed.sum())} of {len(changed)} keys changed; float32 ==")
    pieces = []
    for pid in PIECES:
        y = np.load(os.path.join(OUT, f"{pid}_y.npy")).astype(np.float64)
        z = dict(np.load(os.path.join(OUT, f"{pid}_midi.npz")))
        if a.crop:                                                    # a smoke test on the pieces' first seconds
            y = y[:, :int(a.crop * SR)]
            keep = z["notes"][:, 1] < a.crop - 0.5
            z["notes"], z["notes_true"], z["eps"] = z["notes"][keep], z["notes_true"][keep], z["eps"][keep]
        notes = z["notes"]
        T = y.shape[1]
        ctl = sc.Ctl(z)
        D = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
        st = sc.CtxStrikes(D, notes, ctl, dev, dt, damp=damp)
        kind, reg, tt = sc.noise_events(notes, ctl, T)
        P = st2.Piece(D, y, h0, np.ones((1, 1)), dev, dt, st=st)
        P.ev = sc.Events(kind, reg, tt, T, dev, dt)
        P.att = sc.AttackWaves(D, dev, dt)                  # the attack residual (the plan's 2)
        P.att_theta = th
        th.attach(D, ctl)
        rows = rw.PieceRows(notes, z, models, P.F, dev)
        var = rw.RowVariance(P, rows, rp)
        var.use_attack = True                               # the scaffold's attack profile in the predicted variance
        bb = st2.band_of_bins()
        e = (P.Y.to(torch.float64) ** 2).mean(dim=1).cpu().numpy()
        ln = torch.as_tensor([[np.log(1e-4 * e[c, bb == b].mean()) for b in range(len(OCT))] for c in range(2)], device=dev)
        for n in ("M_open_up", "M_open_ped", "M_contact"):
            setattr(var, n, getattr(var, n).float().cpu())
        log(f"   built {pid[-20:]}: GPU {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated")
        pieces.append({"pid": pid, "P": P, "var": var, "rows": rows, "log_noise": ln, "gain": torch.ones(2, dtype=torch.float64, device=dev),
                       "a": None, "notes": notes, "notes_true": z["notes_true"], "eps": z["eps"], "ctl": ctl, "mins": T / SR / 60})
    th.log_kappa.fill_(math.log(1e-2))
    mins = sum(p["mins"] for p in pieces)
    log(f"   {mins:.1f} min of music, {sum(p['P'].D.S for p in pieces)} strikes, {sum(p['P'].D.N for p in pieces)} columns, "
        f"{sum(p['P'].ev.E for p in pieces)} noise events")

    BIG = ("E", "S", "u", "M_open_up", "M_open_ped", "M_contact")

    def use(p):
        """The piece's own numbers into theta, its large maps onto the GPU and every other piece's off it."""
        for q in pieces:
            want = dev if q is p else torch.device("cpu")
            for n in BIG:
                t = getattr(q["var"], n, None)
                if t is None:
                    continue
                if t.device != want:
                    setattr(q["var"], n, t.to(want))
            if q is not p:
                park(q["P"], want)
        park(p["P"], dev)
        torch.cuda.empty_cache()
        th.log_noise, th.gain = p["log_noise"], p["gain"]

    def refresh(p, want_E=True, want_S=True):
        """The probe pass (the blocks for the preconditioner and the EM, kappa's prior predictive, the posterior
        predictive for the Student-t E-step) and the events' diagonal."""
        P, var = p["P"], p["var"]
        use(p)
        with torch.no_grad():
            P.apply(th, var)
            if want_E:                                   # kappa's map first, then the blocks under the weights with it
                P.probe_pass(var, want_E=True, want_blocks=False)
                P.apply(th, var)
            P.probe_pass(var, want_S=want_S)
            P.event_setup()

    # the start: the rows' laws at the noise's median where they have energy (given, as stage2_rung5_rows does)
    t0 = time.perf_counter()
    for p in pieces:
        use(p)
        refresh(p, want_E=True, want_S=False)
        with torch.no_grad():
            p["P"].apply(th, p["var"])
            p["a"], info = p["P"].solve(tol=1e-3, maxiter=400)
            # the noise from the first solve's residual: per channel and octave band, its mean square (decision: the
            # plan starts it from the silence before a piece; the known answer has none, and -40 dB of the band's
            # energy left the weights 1000 times too large: -666 bits per sample)
            R = (p["P"].Y - p["P"].A(p["a"])).to(torch.float64)
            bb = st2.band_of_bins()
            p["log_noise"] = torch.as_tensor([[float(torch.log(torch.mean(R[c][:, bb == b] ** 2))) for b in range(len(OCT))]
                                              for c in range(2)], dtype=torch.float64, device=dev)
            th.log_noise = p["log_noise"]
            if p is pieces[0]:
                # the rows' laws at that noise's median where they have energy (as stage2_rung5_rows does)
                var = p["var"]
                Vn = st2.Variance.V(var, th)[0]
                for row, leaf in (("open", "open_law"), ("contact", "contact_law"), ("halo", "halo_law")):
                    var.use = {row}
                    en = var.row_energy(th)[0]
                    nz = en > 0
                    if nz.any():
                        getattr(rp, leaf).add_(float(np.log(float(torch.median(Vn[nz]) / torch.median(en[nz])))))
                var.use = {"open", "contact", "halo"}
                p["rows_start"] = {n: getattr(rp, n).detach().clone().cpu() for n in ("open_law", "contact_law", "halo_law")}
        refresh(p, want_E=False, want_S=False)              # the blocks again, under the weights with that noise
        with torch.no_grad():
            p["P"].apply(th, p["var"])
            p["a"], info2 = p["P"].solve(x0=p["a"], tol=1e-3, maxiter=400)
        log(f"   {p['pid'][-20:]}: first solve {info['iters']} iterations to {info['resid'][-1]:.1e} "
            f"({info['sec_per_iter'] * 1e3:.0f} ms each); the noise from its residual, then {info2['iters']} more")
    log(f"   start: {time.perf_counter() - t0:.0f} s")
    pp = st2.PathPrior(dev, T60, session_log_s0(dev))
    log(f"   the path's tail prior: log s0 per band " + " ".join(f"{v:.1f}" for v in pp.log_s0.cpu().numpy()) +
        " (from the session's T60 and DRR, 4.0)")
    opt = Adam(LR)
    leaf_names = [n for n in type(th).KINDS if n in LR and n not in ("log_noise", "gain")] + list(rp.KINDS)
    budget = a.minutes * 60
    tstart = time.perf_counter()
    step = 0
    hist = []
    while time.perf_counter() - tstart < budget:
        # onset search at the start and at half time; the probe pass and EM every 15 steps
        # decisions for this run (time): the probe pass once at the start (kappa's map, then the blocks under the
        # weights with it); Gaussian weights (u = 1: no Student-t E-step; the known answer has no live outliers); the
        # strike powers' EM at steps 0 and 15 on the start's blocks; the onset search at step 0
        if step in (0, 15):
            em_strike_powers(th, pieces, log, use=use)
        if step == a.search_at:                 # decision: after the path has had search_at steps (rung 6's diagnosis)
            onset_round(pieces, th, log, use=use, exact_budget=a.exact_budget)
        g_acc = {n: None for n in leaf_names}
        tot_bits = 0.0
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
            parts = P.L_parts(p["a"], t, var, WIDTHS, pp if p is pieces[0] else None, occam=False)
            tot = sum(parts.values())
            names = leaf_names + ["log_noise", "gain"]
            src = {**t.leaves(), **rp.leaves()}
            gs = torch.autograd.grad(tot, [src[n] for n in names], allow_unused=True)
            rp.requires_grad_(False)
            for n, gi in zip(names, gs):
                if n in ("log_noise", "gain"):
                    if gi is not None:
                        p.setdefault("opt", Adam({"log_noise": LR["log_noise"], "gain": LR["gain"]}))
                        p["opt"].step({"log_noise": p["log_noise"], "gain": p["gain"]}, {n: gi.detach()})
                    continue
                if gi is not None:
                    g_acc[n] = gi.detach() if g_acc[n] is None else g_acc[n] + gi.detach()
            tot_bits += float(tot) / (2 * P.Tp * math.log(2))
            p["k"] = info["iters"]
        params = {**{n: getattr(th, n) for n in type(th).KINDS}, **rp.leaves()}
        with torch.no_grad():
            opt.step(params, g_acc)
            th.damp_logw.clamp_(min=math.log(0.5))
        # the path: a few CG iterations on its linear problem, the amplitudes fixed
        path_step(pieces, th, pp, a.path_iters, use=use)
        step += 1
        rec = report(th, init, changed, pieces)
        rec.update(step=step, bits=tot_bits / len(pieces), k=[p["k"] for p in pieces], sec=time.perf_counter() - tstart)
        hist.append(rec)
        if step % 5 == 1:
            log(f"   step {step} ({rec['sec']:.0f} s): {rec['bits']:+.4f} bits per sample; k {rec['k']}; changed keys' |error| "
                f"median: tune {rec['tune_ch']:.2f} c (start {rec['tune_ch0']:.2f}), decay {rec['decay_ch']:.3f} "
                f"(start {rec['decay_ch0']:.3f}), power {rec['pow_ch']:.2f} dB (start {rec['pow_ch0']:.2f}); unchanged: tune "
                f"{rec['tune_un']:.2f} c, decay {rec['decay_un']:.3f}")
    torch.save({"theta": {n: getattr(th, n).detach().cpu() for n in type(th).KINDS},
                "rows": {n: t.detach().cpu() for n, t in rp.leaves().items()},
                "pieces": [{"pid": p["pid"], "a": p["a"].cpu(), "gain": p["gain"].cpu(), "log_noise": p["log_noise"].cpu(),
                            "on": p["P"].D.on.copy()} for p in pieces],
                "init": {n: v.cpu() for n, v in init.items()}, "hist": hist, "changed": changed,
                "rows_start": pieces[0].get("rows_start")},
               os.path.join(a.out or OUT, "fit.pt"))
    log(f"   done: {step} steps in {time.perf_counter() - tstart:.0f} s")


def report(th, init, changed, pieces):
    """The adapted numbers against the truth (zero): medians over the changed and unchanged keys."""
    kcch = np.array([changed[th.kidx[k]] for k, c in th.kc])
    med = lambda x: float(np.median(np.abs(x))) if len(x) else float("nan")
    tu = th.tune.detach().cpu().numpy(); tu0 = init["tune"].cpu().numpy()
    de = th.decay.detach().cpu().numpy(); de0 = init["decay"].cpu().numpy()
    seen = getattr(th, "_pow_seen", np.ones(tuple(th.pow_off.shape), bool))
    P_ = th.pow_off.detach().cpu().numpy(); P0_ = init["pow_off"].cpu().numpy()
    po = np.array([P_[i][seen[i]].mean() if seen[i].any() else np.nan for i in range(len(P_))]) * 10 / np.log(10)
    po0 = np.array([P0_[i][seen[i]].mean() if seen[i].any() else np.nan for i in range(len(P_))]) * 10 / np.log(10)
    kcch = kcch & np.isfinite(po) | (kcch & ~np.isfinite(po))
    return {"tune_ch": med(tu[changed]), "tune_ch0": med(tu0[changed]), "tune_un": med(tu[~changed]),
            "decay_ch": med(de[kcch]), "decay_ch0": med(de0[kcch]), "decay_un": med(de[~kcch]),
            "pow_ch": med(po[kcch & np.isfinite(po)]), "pow_ch0": med(po0[kcch & np.isfinite(po)])}


def em_strike_powers(th, pieces, log, n0=3.0, use=None):
    """The strike prior's power per partial and velocity bin by EM: sigma^2 = mean over the bin's strikes of
    tr(P0^-1 E[a a^H]) / m with E[a a^H] = a a^H + the strike's own posterior block (H_ss^-1), P0 the prior without
    the offset (the soft pedal's scale kept); the offset log sigma^2 shrunk toward 0 by n / (n + n0) (decision, n0 = 3)."""
    acc = {}
    for p in pieces:
        if use is not None:
            use(p)
        P = p["P"]
        D = P.D
        lg = th.prior_logg(D)
        soft = (lg - th.pow_off[th._pctx[id(D)].kc, th._pctx[id(D)].vb]).detach()
        pc = th._pctx[id(D)]
        with torch.no_grad():
            for s in range(D.S):
                if s not in P.blocks:
                    continue
                K = int(D.K[s])
                sl = slice(int(D.off[s]), int(D.off[s + 1]))
                Si = torch.linalg.inv(P.blocks[s].to(p["a"].device))
                Cc = (Si[:K, :K] + Si[K:, K:]) + 1j * (Si[K:, :K] - Si[:K, K:])
                x = p["a"][sl].to(torch.complex128)
                E = torch.outer(x, x.conj()) + Cc
                Q0 = torch.as_tensor(D.pinv2(s), device=E.device)
                sc = torch.exp(-0.5 * soft[sl]).to(torch.complex128)
                M = 0.5 * (sc[:, None] * Q0 * sc[None, :])                       # P0^-1
                kcs = pc.kc[sl]
                vb = int(pc.vb[sl][0])
                for kc in torch.unique(kcs).tolist():
                    i = torch.nonzero(kcs == kc)[:, 0]
                    r = float(torch.real(torch.trace(M[i][:, i] @ E[i][:, i]))) / len(i)
                    acc.setdefault((kc, vb), []).append(r)
    moved = []
    if not hasattr(th, "_pow_seen"):
        th._pow_seen = np.zeros(tuple(th.pow_off.shape), bool)
    with torch.no_grad():
        for (kc, vb), rs in acc.items():
            th._pow_seen[kc, vb] = True
            n = len(rs)
            new = n / (n + n0) * math.log(max(np.mean(rs), 1e-30))
            moved.append(new - float(th.pow_off[kc, vb]))
            th.pow_off[kc, vb] = new
    log(f"      EM of the strike powers: {len(acc)} (partial, velocity) cells, median move {np.median(np.abs(moved)) * 10 / np.log(10):.2f} dB")


def restrike_flags(P):
    D = P.D
    out = np.zeros(D.S, bool)
    last = {}
    for s in np.argsort(D.on, kind="stable"):
        k = int(D.key[s])
        if k in last:
            q = last[k]
            if D.on[q] + int(P.st.L[D.off[q]:D.off[q + 1]].max()) > D.on[s]:
                out[s] = True
        last[k] = s
    return out


def onset_round(pieces, th, log, maxlag=None, use=None, exact_budget=300.0):
    """Each strike's onset within +-15 ms. The exact conditional profile (its block probed again; a 2 ms grid, then 8
    samples, then 1) for the re-strikes (rung 3: the cheap profile failed once in 30 there, on a re-strike), the
    closest to the key's previous strike first, while the piece's share of exact_budget seconds lasts (decision, time:
    a whole piece has about a thousand re-strikes at seconds each); the cheap profile for every other strike. Then the
    piece is rebuilt at the new onsets."""
    from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc, stage2_rows as rw
    maxlag = maxlag or int(round(0.015 * SR))
    for p in pieces:
        if use is not None:
            use(p)
        P = p["P"]
        D = P.D
        t0 = time.perf_counter()
        rs = restrike_flags(P)
        P.att_theta = th
        P.onset_rotate = False
        gap = np.full(D.S, np.inf)
        last = {}
        for s_ in np.argsort(D.on, kind="stable"):
            k = int(D.key[s_])
            if k in last:
                gap[s_] = D.on[s_] - D.on[last[k]]
            last[k] = s_
        order = [int(s_) for s_ in np.argsort(gap) if rs[s_]]
        exact = {}
        for s_ in order:
            if time.perf_counter() - t0 > exact_budget / len(pieces):
                break
            exact.update(P.onset_search_exact(p["a"], maxlag, strikes=[s_], coarse=48))
        t1 = time.perf_counter()
        P.onset_rotate = False
        rest = [s_ for s_ in range(D.S) if s_ not in exact]
        cheap = P.onset_search(p["a"], maxlag, strikes=rest)
        t2 = time.perf_counter()
        ex = np.zeros(D.S, bool)
        ex[list(exact)] = True
        d = np.zeros(D.S, np.int64)
        for s_, (dd, _) in {**cheap, **exact}.items():
            d[s_] = dd
        head = (f"      onsets {p['pid'][-20:]}: {D.S} strikes ({int(rs.sum())} re-strikes, {int(ex.sum())} by the exact search at "
                f"{(t1 - t0) / max(1, ex.sum()):.2f} s each, gaps up to {gap[ex].max() / SR if ex.any() else 0:.2f} s; the rest cheap at "
                f"{(t2 - t1) / max(1, len(rest)) * 1e3:.0f} ms each)")
        if p.get("notes_true") is not None:
            true = np.round(p["notes_true"][D.note_idx, 1] * SR).astype(np.int64) - D.on
            eb = np.abs(true) / SR * 1e3
            ea = np.abs(true - d) / SR * 1e3
            cls = {"exact": ex, "cheap re-strikes": rs & ~ex, "cheap, silent key": ~rs}
            log(head + f"; |error| median {np.median(eb):.2f} -> {np.median(ea):.2f} ms; within 0.5 ms: " +
                ", ".join(f"{n} {np.mean(ea[m] <= 0.5) * 100:.0f} % (n {int(m.sum())}, median {np.median(ea[m]) if m.any() else float('nan'):.2f} ms)"
                          for n, m in cls.items()))
        else:
            mv = np.abs(d) / SR * 1e3
            log(head + f"; |move| median {np.median(mv):.2f} ms, 90 % {np.percentile(mv, 90):.2f} ms, at the search's edge "
                f"{np.mean(mv >= 14.9) * 100:.0f} %")
        notes = p["notes"].copy()
        sh = np.zeros(len(notes))
        sh[D.note_idx] = d / SR
        notes[:, 1] += sh
        notes[:, 2] += sh
        rebuild(p, notes, th)


def rebuild(p, notes, th):
    from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc, stage2_rows as rw
    import stage2_rung1 as r1
    P0 = p["P"]
    models = P0.D.models
    damp = {k: float(np.exp(float(th.log_damp[th.kidx[k]]))) for k in P0.st.keys}
    D = gc.Design(P0.T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    st = sc.CtxStrikes(D, notes, p["ctl"], P0.dev, P0.dtype, damp=damp)
    kind, reg, tt = sc.noise_events(notes, p["ctl"], P0.T)
    y = P0.mdct.inv(getattr(P0, "Y0", P0.Y))[:, :P0.T]
    P = st2.Piece(D, y.cpu().numpy(), th.h.cpu().numpy(), np.ones((1, 1)), P0.dev, P0.dtype, st=st)
    P.ev = sc.Events(kind, reg, tt, P0.T, P0.dev, P0.dtype)
    if getattr(P0, "att", None) is not None:
        P.att = sc.AttackWaves(D, P0.dev, P0.dtype)
        P.att_theta = th
    th.attach(D, p["ctl"])
    var = rw.RowVariance(P, p["var"].rows, p["var"].rp)
    var.use_attack = getattr(p["var"], "use_attack", False)
    var.E, var.S, var.u, var.nu = p["var"].E, p["var"].S, p["var"].u, p["var"].nu
    P.blocks = P0.blocks
    p["P"], p["var"], p["notes"] = P, var, notes


def path_step(pieces, th, pp, iters, use=None):
    """CG on the path's linear problem with every piece's register signals fixed, then the gauge (each register's
    direct part back to its set energy, 2: the start's unit impulse in both channels)."""
    from pianonn import stage2 as st2
    if iters <= 0:
        return
    with torch.no_grad():
        X, Ps = [], []
        b = torch.zeros_like(th.h)
        for p in pieces:
            if use is not None:
                use(p)
            P = p["P"]
            th.log_noise, th.gain = p["log_noise"], p["gain"]
            P.apply(th, p["var"])
            x = P.st.synth(p["a"][:P.D.N]) + P.ev.synth(p["a"][P.D.N:])
            X.append(x)
            Ps.append(P)
            g = P.mdct.inv(P.weight(P.Y.to(torch.float64)) * P.gain.to(torch.float64)[:, None, None])[:, :P.T]
            b += path_corr(g, x.to(torch.float64), th.h.shape[-1], P.path.nf).to(torch.float64)
        h = th.h.clone()
        Minv = path_precond(Ps, X, pp, h.shape)
        r = b - path_normal(Ps, X, h, pp)
        z = Minv(r); pk = z.clone(); rz = float(torch.sum(r * z))
        for _ in range(iters):
            Hp = path_normal(Ps, X, pk, pp)
            al = rz / float(torch.sum(pk * Hp))
            h += al * pk
            r -= al * Hp
            z = Minv(r)
            rz2 = float(torch.sum(r * z))
            pk = z + (rz2 / rz) * pk
            rz = rz2
        e = (h[:, :, :st2.DIRECT] ** 2).sum((0, 2))
        h *= torch.sqrt(2.0 / e)[None, :, None]
        th.h = h


def neighbour_bank(models):
    """Rung 7 (the plan's 1b): each partial's inner pattern from a neighbouring key (k + 1; key 108 from 107: decision).
    Per partial (cluster id) present in both keys: the neighbour's modes, their frequencies scaled so that the
    energy-weighted centre is the key's own, their rates so that the energy-weighted log mean is the key's own; the
    neighbour's covariance C0 scaled to the key's own trace (the partial's energy and its velocity law stay the key's;
    decision). Partials the neighbour lacks keep their own. Q follows C0's diagonal."""
    import copy as _c
    out = {}
    for k, m in models.items():
        n = k + 1 if (k + 1) in models else k - 1
        mn = models[n]
        new = _c.deepcopy(m)
        new.own = m                     # the key's own model (the attack tables index its modes; 2026-12-04)
        f, rate, cl, C0 = [], [], [], {}
        Qv = {v: [] for v in m.Q}
        for c in np.unique(m.cluster):
            mk_, mn_ = m.cluster == c, mn.cluster == c
            if c in mn.C0 and mn_.any() and c in m.C0:
                wk, wn = np.diag(m.C0[c]).real, np.diag(mn.C0[c]).real
                # the C0 matrices are in the bank's mode order within the cluster (as grown_ctx.Design.pinv2 reads them)
                fk = np.sum(wk * m.f[mk_]) / np.sum(wk)
                fn = np.sum(wn * mn.f[mn_]) / np.sum(wn)
                rk = np.exp(np.sum(wk * np.log(m.rate[mk_])) / np.sum(wk))
                rn = np.exp(np.sum(wn * np.log(mn.rate[mn_])) / np.sum(wn))
                f.append(mn.f[mn_] * fk / fn)
                rate.append(mn.rate[mn_] * rk / rn)
                cl.append(np.full(int(mn_.sum()), c))
                C0[c] = mn.C0[c] * (np.trace(m.C0[c]).real / np.trace(mn.C0[c]).real)
                for v in m.Q:
                    qn = mn.Q[v][mn_] if v in mn.Q else np.full(int(mn_.sum()), np.mean(m.Q[v][mk_]))
                    Qv[v].append(qn * np.sum(m.Q[v][mk_]) / max(np.sum(qn), 1e-300))
            else:
                f.append(m.f[mk_]); rate.append(m.rate[mk_]); cl.append(m.cluster[mk_])
                C0[c] = m.C0[c]
                for v in m.Q:
                    Qv[v].append(m.Q[v][mk_])
        new.f, new.rate, new.cluster = np.concatenate(f), np.concatenate(rate), np.concatenate(cl)
        new.Q = {v: np.concatenate(q) for v, q in Qv.items()}
        new.C0 = C0
        out[k] = new
    return out


# ================================================================ the readings (the plan's 1a, "what must come back")

def final_design(gc, pid, on_final, models):
    """The fit's last Design rebuilt: fit.pt keeps each strike's onset (samples, the final Design's order), not the
    notes; each key's strikes are paired with its notes in time order (a pair whose onsets differ by more than the
    search's 15 ms is counted)."""
    z = dict(np.load(os.path.join(OUT, f"{pid}_midi.npz")))
    notes = z["notes"].astype(np.float64)
    T = np.load(os.path.join(OUT, f"{pid}_y.npy"), mmap_mode="r").shape[1]
    D0 = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    nf = notes.copy()
    d = (on_final - D0.on) / SR                                   # a Design keeps its notes' order
    bad = int(np.sum(np.abs(d) > 0.0155))
    nf[D0.note_idx, 1] += d
    nf[D0.note_idx, 2] += d
    D = gc.Design(T, nf, nf[:, 2].copy(), models, {}, 1e-6, attack=False)
    ok = np.array_equal(D.on, on_final)
    return D, nf, z, T, ok, bad


def take_power(k, model, vel, cache={}):
    """Per cluster (the bank's cluster ids): the isolated takes' energy at this velocity (runs/grown/modal/table_n54,
    the mean over a velocity's takes of the cluster's sum |A|^2, interpolated in log power against velocity)."""
    if k not in cache:
        cache[k] = np.load(f"runs/grown/modal/table_n54/key{k}.npz")
    tab = cache[k]
    v = tab["vels"]
    A = tab["A"]
    out = {}
    for c in np.unique(model.cluster):
        m = model.cluster == c
        pw = np.log(np.mean(np.sum(np.abs(A[:, :, m]) ** 2, 2), 1) + 1e-300)
        out[int(c)] = float(np.exp(np.interp(vel, v, pw)))
    return out


def octave_power(x, lo_hi):
    X = np.abs(np.fft.rfft(x, 1 << 17)) ** 2
    f = np.fft.rfftfreq(1 << 17, 1 / SR)
    return np.array([X[..., (f >= lo) & (f < hi)].sum(-1) for lo, hi in lo_hi])


def cmd_read(a):
    import torch
    from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc
    import stage2_rung1 as r1
    out = a.out or OUT
    log = logger("read_log.txt", out)
    log(f"== rung {'7 read (the plan' + chr(39) + 's 1b)' if a.inner == 'neighbour' else '6 read: what must come back (the plan' + chr(39) + 's 1a)'} ==")
    fit = torch.load(os.path.join(out, "fit.pt"), weights_only=False)
    TH, init, changed, hist = fit["theta"], fit["init"], np.asarray(fit["changed"]), fit["hist"]
    models, damp = r1.load_bank()
    if a.inner == "neighbour":
        models = neighbour_bank(models)
    allk = AllKeys(models)
    dev = torch.device("cpu")
    h0 = np.zeros((2, 8, 1)); h0[:, :, 0] = 1.0
    th = sc.CtxTheta(allk, h0, dev, damp0=damp)
    keys = th.keys
    kc = th.kc
    kc_key = np.array([k for k, c in kc])
    kc_ch = np.array([changed[th.kidx[k]] for k, c in kc])
    expl = json.load(open(os.path.join(OUT, "expected_power_db.json")))
    log(f"   the run: {len(hist)} steps in {hist[-1]['sec']:.0f} s; objective {hist[0]['bits']:+.4f} -> {hist[-1]['bits']:+.4f} "
        f"bits per sample (mean over the pieces); CG iterations at the last step {hist[-1]['k']}")
    med = lambda x: float(np.median(np.abs(x))) if len(x) else float("nan")
    q = lambda x, p_: float(np.percentile(np.abs(x), p_)) if len(x) else float("nan")
    # ---- the changed numbers (truth 0)
    tu, tu0 = TH["tune"].numpy(), init["tune"].numpy()
    ih, ih0 = TH["inharm"].numpy(), init["inharm"].numpy()
    shf, sh0 = TH["shift"].numpy(), init["shift"].numpy()
    de, de0 = TH["decay"].numpy(), init["decay"].numpy()
    rel = lambda d: np.abs(np.exp(d) - 1)
    log(f"   changed keys (n {changed.sum()}), |error| median (start -> end), 90 %:")
    log(f"      tuning {med(tu0[changed]):.2f} -> {med(tu[changed]):.2f} cents, 90 % {q(tu[changed], 90):.2f} -> criterion 1 cent median: "
        f"{'pass' if med(tu[changed]) <= 1 else 'MISS'}")
    log(f"      inharmonicity {med(ih0[changed]):.3f} -> {med(ih[changed]):.3f} e-4, 90 % {q(ih[changed], 90):.3f}")
    log(f"      partial shifts (n {kc_ch.sum()}) {med(sh0[kc_ch]):.2f} -> {med(shf[kc_ch]):.2f} cents, 90 % {q(shf[kc_ch], 90):.2f}")
    log(f"      decay factors (n {kc_ch.sum()}) {np.median(rel(de0[kc_ch])) * 100:.1f} -> {np.median(rel(de[kc_ch])) * 100:.1f} %, 90 % "
        f"{np.percentile(rel(de[kc_ch]), 90) * 100:.1f} % -> criterion 10 % median: {'pass' if np.median(rel(de[kc_ch])) <= 0.10 else 'MISS'}")
    # ---- the unchanged keys' tuning, inharmonicity, shifts, decays (expected 0)
    un = ~changed
    log(f"   unchanged keys (n {un.sum()}; expected movement 0 for these four): tuning median {med(tu[un]):.2f} cents (max "
        f"{np.abs(tu[un]).max():.2f}); inharmonicity {med(ih[un]):.3f} e-4 (max {np.abs(ih[un]).max():.3f}); shifts (n {(~kc_ch).sum()}) "
        f"{med(shf[~kc_ch]):.2f} cents (max {np.abs(shf[~kc_ch]).max():.2f}); decay {np.median(rel(de[~kc_ch])) * 100:.1f} % (max "
        f"{rel(de[~kc_ch]).max() * 100:.1f} %)")
    # ---- the strike powers: the EM's offsets per (partial, velocity bin) (dB)
    po, po0 = TH["pow_off"].numpy(), init["pow_off"].numpy()
    seen = po != po0
    kdb = 10 / np.log(10)
    cell = [(i, j) for i in range(po.shape[0]) for j in range(po.shape[1]) if seen[i, j]]
    pd = np.array([po[i, j] * kdb for i, j in cell]); pd0 = np.array([po0[i, j] * kdb for i, j in cell])
    cch = np.array([kc_ch[i] for i, j in cell])
    regc = np.array([reg_of(kc_key[i]) for i, j in cell])
    exp_c = np.array([expl.get(f"{kc[i][0]}:{kc[i][1]}", np.nan) for i, j in cell])
    off_r = {r: float(np.median(pd[(~cch) & (regc == r)])) if ((~cch) & (regc == r)).any() else float(np.median(pd[regc == r]))
             for r in range(8)}
    res = pd - np.array([off_r[r] for r in regc])
    log(f"   strike powers (the EM's offsets, {len(cell)} (partial, velocity) cells seen; truth 0 dB): changed cells (n {cch.sum()}) "
        f"|offset| median {med(pd0[cch]):.2f} at the start -> {med(pd[cch]):.2f} dB (criterion 1 dB: {'pass' if med(pd[cch]) <= 1 else 'MISS'}); "
        f"unchanged cells (n {(~cch).sum()}) {med(pd[~cch]):.2f} dB")
    log(f"      the common level per register (median over the unchanged cells, dB; the path's gauge holds the direct part's "
        f"energy at 2 while the planted one is not): " + " ".join(f"{off_r[r]:+.2f}" for r in range(8)))
    ok = np.isfinite(exp_c)
    log(f"      after each register's common level: changed |.| median {med(res[cch]):.2f} dB; unchanged {med(res[~cch]):.2f} dB, 90 % "
        f"{q(res[~cch], 90):.2f}, max {np.abs(res[~cch]).max():.2f}; the bound set before the run (the direct parts' colour, the "
        f"unchanged partials): median 1.96, 90 % 4.60, max 9.71 dB; unchanged cells beyond their own partial's expected |.| + 1 dB: "
        f"{int(np.sum((np.abs(res) > np.abs(exp_c) + 1) & ~cch & ok))} of {int(np.sum(~cch & ok))}; residual after the expected colour "
        f"too: changed {med((res - exp_c)[cch & ok]):.2f}, unchanged {med((res - exp_c)[~cch & ok]):.2f} dB")
    # ---- the context numbers
    ld = TH["log_damp"].numpy()
    rk = [26, 37, 48, 59, 70, 81, 90, 95]
    log("   damper rate per key (1/s), the fit against the bank's (the release takes' level slope over 0-150 ms): " +
        "; ".join(f"{k}: {np.exp(ld[th.kidx[k]]):.1f} vs {damp.get(k, 0.0):.1f}" for k in rk) +
        f"; all keys: median |log ratio| {np.median(np.abs(ld - th.log_damp0.numpy())):.3f}")
    log(f"   per register: CC64 law c0 " + " ".join(f"{v:.1f}" for v in TH["damp_c0"].numpy()) + "; w " +
        " ".join(f"{v:.2f}" for v in np.exp(TH["damp_logw"].numpy())) + "; delay (ms) " +
        " ".join(f"{v * 1e3:.1f}" for v in TH["damp_delay"].numpy()) + "; level " + " ".join(f"{v:+.3f}" for v in TH["damp_level"].numpy()) +
        "; soft gamma " + " ".join(f"{v:.2f}" for v in np.exp(TH["soft_loggamma"].numpy())))
    lp = TH["log_phi"].numpy()
    log(f"   the generic pedal factor (truth 1: the pedal changes nothing with the resonance at 0): |log phi| median {med(lp):.4f}, "
        f"max {np.abs(lp).max():.4f} (n {len(lp)}; phi {np.exp(lp.min()):.3f}-{np.exp(lp.max()):.3f})")
    rows = fit["rows"]
    rs0 = fit.get("rows_start") or {}
    for n in ("open_law", "contact_law", "halo_law"):
        v = rows[n].numpy()
        v0 = rs0[n].numpy() if n in rs0 else None
        log(f"   row {n}: log energy at the knots, mean {v.mean():+.2f} (range {v.min():+.2f} to {v.max():+.2f}); at the start "
            f"{v0.mean() if v0 is not None else float('nan'):+.2f} (set at the noise's median where the row has energy): moved "
            f"{(v - v0).mean() if v0 is not None else float('nan'):+.2f} nats in the mean, {np.abs(v - v0).max() if v0 is not None else float('nan'):.2f} at most")
    # ---- the path against the hidden responses
    resp = np.load(os.path.join(OUT, "responses.npy"))                                # [88, 2, HL]
    h = TH["h"].numpy()
    bands = [(0 if c == OCT[0] else c / np.sqrt(2), SR / 2 + 1 if c == OCT[-1] else c * np.sqrt(2)) for c in OCT]
    lines = []
    for r in range(8):
        ks = [k for k in range(21, 109) if reg_of(k) == r]
        Rm = np.mean([resp[k - 21] for k in ks], 0)
        g = np.sqrt(2.0 / np.sum(Rm[:, :DIRECT] ** 2))                                    # the gauge: direct energy 2
        Pd_f = octave_power(h[:, r, :DIRECT], bands).sum(1)
        Pd_t = octave_power(g * Rm[:, :DIRECT], bands).sum(1)
        Pt_f = octave_power(h[:, r, DIRECT:], bands).sum(1)
        Pt_t = octave_power(g * Rm[:, DIRECT:], bands).sum(1)
        Pk = np.array([octave_power(g * resp[k - 21][:, :DIRECT], bands).sum(1) for k in ks])
        spread = np.median(np.abs(10 * np.log10(Pk / Pd_t[None, :])), 0)
        lines.append(f"      register {r}: direct " + " ".join(f"{v:+.1f}" for v in 10 * np.log10(Pd_f / Pd_t)) + " | tail " +
                     " ".join(f"{v:+.1f}" for v in 10 * np.log10((Pt_f + 1e-30) / Pt_t)) + " | keys' direct about their mean " +
                     " ".join(f"{v:.1f}" for v in spread))
    log("   the path against the register's mean planted response (gauged to the fit's direct energy), dB per octave band "
        f"{OCT}: fitted over planted")
    for l_ in lines:
        log(l_)
    # ---- each strike's partial energies against the takes (the reading of 15.9)
    allr = []
    for pc in fit["pieces"]:
        D, nf, z, T, ok_, bad = final_design(gc, pc["pid"], np.asarray(pc["on"]), models)
        A = pc["a"].numpy()[:D.N]
        accf, acct = {}, {}
        for s_ in range(D.S):
            k = int(D.key[s_])
            d = D.kd[k]
            tp = take_power(k, models[k], float(D.vel[s_]))
            x = A[D.off[s_]:D.off[s_ + 1]]
            for c in np.unique(d["cluster"]):
                e = float(np.sum(np.abs(x[d["cluster"] == c]) ** 2))
                accf[(k, int(c))] = accf.get((k, int(c)), 0.0) + e
                acct[(k, int(c))] = acct.get((k, int(c)), 0.0) + tp[int(c)]
        for key_ in accf:
            allr.append((key_, 10 * np.log10((accf[key_] + 1e-300) / acct[key_])))
        log(f"   {pc['pid'][-20:]}: the final design rebuilt {'exactly' if ok_ else 'NOT exactly'} ({bad} pairings beyond 15 ms)")
    kk = np.array([x[0][0] for x in allr]); vals = np.array([x[1] for x in allr])
    chk = np.isin(kk, np.array(keys)[changed])
    rr = np.array([reg_of(k) for k in kk])
    offp = {r: float(np.median(vals[rr == r])) for r in np.unique(rr)}
    resd = vals - np.array([offp[r] for r in rr])
    ex = np.array([expl.get(f"{x[0][0]}:{x[0][1]}", np.nan) for x in allr])
    okx = np.isfinite(ex)
    log(f"   partial energies of the solved strikes against the takes at the same velocity ((key, partial) per piece, n "
        f"{len(vals)}): raw median {np.median(vals):+.2f} dB; per register common level " +
        " ".join(f"{offp[r]:+.2f}" for r in sorted(offp)) + f"; about it |.| median {med(resd):.2f} dB (changed keys {med(resd[chk]):.2f}, "
        f"unchanged {med(resd[~chk]):.2f}), 90 % {q(resd, 90):.2f}; after the expected direct colour too {med((resd - ex)[okx]):.2f} dB "
        f"-> criterion about 1 dB: {'pass' if med((resd - ex)[okx]) <= 1 else 'MISS'}")
    if a.inner == "neighbour" and os.path.exists(os.path.join(OUT, "fit.pt")):
        F1 = torch.load(os.path.join(OUT, "fit.pt"), weights_only=False)["theta"]
        log(f"   against 1a's numbers (the same known answer, the right inner structure): |1b - 1a| median (90 %): tuning "
            f"{med(TH['tune'].numpy() - F1['tune'].numpy()):.2f} ({q(TH['tune'].numpy() - F1['tune'].numpy(), 90):.2f}) cents; inharmonicity "
            f"{med(TH['inharm'].numpy() - F1['inharm'].numpy()):.3f} e-4; shifts {med(TH['shift'].numpy() - F1['shift'].numpy()):.2f} "
            f"({q(TH['shift'].numpy() - F1['shift'].numpy(), 90):.2f}) cents; decay factors "
            f"{np.median(np.abs(np.exp(TH['decay'].numpy() - F1['decay'].numpy()) - 1)) * 100:.1f} % "
            f"({np.percentile(np.abs(np.exp(TH['decay'].numpy() - F1['decay'].numpy()) - 1), 90) * 100:.1f} %); damper rates "
            f"{med(TH['log_damp'].numpy() - F1['log_damp'].numpy()):.3f} (log); |log phi| 1b {med(TH['log_phi'].numpy()):.4f} vs 1a "
            f"{med(F1['log_phi'].numpy()):.4f}")
        h1, h2 = F1["h"].numpy(), TH["h"].numpy()
        dl = []
        for r in range(8):
            P1d = octave_power(h1[:, r, :DIRECT], bands).sum(1); P2d = octave_power(h2[:, r, :DIRECT], bands).sum(1)
            P1t = octave_power(h1[:, r, DIRECT:], bands).sum(1); P2t = octave_power(h2[:, r, DIRECT:], bands).sum(1)
            dl.append(f"      register {r}: direct " + " ".join(f"{v:+.1f}" for v in 10 * np.log10(P2d / P1d)) + " | tail " +
                      " ".join(f"{v:+.1f}" for v in 10 * np.log10((P2t + 1e-30) / (P1t + 1e-30))))
        log("   the path's departure from 1a's (1b over 1a, dB per octave band):")
        for l_ in dl:
            log(l_)
        R1 = torch.load(os.path.join(OUT, "fit.pt"), weights_only=False)["rows"]
        for n in ("open_law", "contact_law", "halo_law"):
            log(f"   row {n}: 1b mean {fit['rows'][n].numpy().mean():+.2f}, 1a mean {R1[n].numpy().mean():+.2f} (log energy at the knots)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--kmax", type=int, default=40)
    ap.add_argument("--path_iters", type=int, default=5)
    ap.add_argument("--search_at", type=int, default=10)
    ap.add_argument("--inner", default="own")
    ap.add_argument("--crop", type=float, default=0.0)
    ap.add_argument("--exact_budget", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    {"make": cmd_make, "train": cmd_train, "read": cmd_read}[a.cmd](a)

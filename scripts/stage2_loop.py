"""The shared training loop of stage 2 on segments (the plan's D24; the second night's brief, rung A), used by the
known answers (1a: rung C, 1c: rung D) and MAESTRO (rungs E and G).

A step (pianonn/stage2_seg.py): one segment of 20-30 s of one piece (drawn with probability by length) with a lead of
3 s; the segment's objective log p(y_seg | y_lead) = log p(y_window) - log p(y_lead), each a marginal likelihood at
amplitudes solved to a relative residual of 1e-4 (preconditioned by the strikes' blocks, warm from the strikes' last
amplitudes; the cap is an alarm); its gradient by the envelope theorem; the priors weighted by the segment's share of
the training music (the shared numbers') or of its piece (the per-piece numbers'), so that a sweep counts each once.

Decisions (labelled in the log and the results): kappa's map and the strikes' blocks come from a whole-piece probe
refreshed in rotation (a window's own probe costs 15 s per 33 s, scratch/stage2b/time_window.py); the path takes a
stochastic step preconditioned by the data's running curvature per channel, register and frequency (see path_update);
the strike powers' EM every EM_EVERY steps from the windows' strikes; Gaussian weights (u = 1) as on the first night.
"""
import os, sys, gc, json, time, math, argparse, threading, queue
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import stage2 as st2, stage2_ctx as sc, stage2_rows as rw, stage2_seg as sg
import stage2_rung6 as r6
import stage2_rung1 as r1

SR = st2.SR
NM = st2.NM
F64 = torch.float64
LEAD = -(-3 * SR // NM) * NM            # 71 hops (3.03 s): the path's 3 s
PER_KEY = ("tune", "inharm", "shift", "decay", "att_logg")   # and the strike powers (pow_off, by EM): the freeze switch
PER_PIECE = ("log_noise", "gain", "pitch")
WIDTH_PITCH = 2.0                        # cents (decision: round 1's pieces sit within -0.2..+1.9 of each other, 4.0)


def lead_w0(src, w0, t0):
    """A lead with no strike sounding in it carries nothing into the segment, and its empty design breaks the build
    (the held-out slice's first second, rung E's read): the window then starts at the segment (decision)."""
    if t0 > w0 and len(src.notes):
        n = np.asarray(src.notes)
        live = (n[:, 1] < (t0 + 2 * NM) / SR) & (np.asarray(src.ends) > w0 / SR)
        if not live.any():
            return t0
    return w0


def logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


# ================================================================ sources

def sources_1a():
    """The first night's known answer (rung 6): the stems through planted per-key responses, the MIDI scattered."""
    out = []
    for pid in r6.PIECES:
        y = np.load(os.path.join(r6.OUT, f"{pid}_y.npy"))
        z = dict(np.load(os.path.join(r6.OUT, f"{pid}_midi.npz")))
        out.append(sg.Source(pid, y, z["notes"], z, notes_true=z["notes_true"]))
    return out


def init_theta_1a(models, damp, dev):
    """theta at the scaffold, then rung 6's known changes (runs/two_stage/rung6/perturbation.json and its seeded
    per-cluster draws, as stage2_rung6.cmd_train makes them)."""
    allk = r6.AllKeys(models)
    h0 = np.zeros((2, 8, r6.HL)); h0[:, :, 0] = 1.0
    th = sc.CtxTheta(allk, h0, dev, damp0=damp)
    pert = json.load(open(os.path.join(r6.OUT, "perturbation.json")))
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
    th.log_kappa.fill_(math.log(1e-2))
    return th, changed


def sources_1c():
    """Step 1c's known answer (rung D, runs/two_stage/rungD/make.py): Pianoteq's render of the same three pieces with
    the sympathetic resonance on, through one planted response (rung C's key 60's), the MIDI rung C's (scattered)."""
    out = []
    for pid in r6.PIECES:
        y = np.load(os.path.join("runs/two_stage/rungD", f"{pid}_y.npy"))
        z = dict(np.load(os.path.join(r6.OUT, f"{pid}_midi.npz")))
        out.append(sg.Source(pid, y, z["notes"], z, notes_true=z["notes_true"]))
    return out


MAESTRO_TRAIN = ["MIDI-Unprocessed_Recital16_MID--AUDIO_16_R1_2018_wav--3",      # the first night's (rung 9's) pieces
                 "MIDI-Unprocessed_Recital9-11_MID--AUDIO_09_R1_2018_wav--2",
                 "MIDI-Unprocessed_Recital13-15_MID--AUDIO_15_R1_2018_wav--2",
                 "MIDI-Unprocessed_Recital9-11_MID--AUDIO_09_R1_2018_wav--5"]
MAESTRO_HELD = "MIDI-Unprocessed_Recital9-11_MID--AUDIO_09_R1_2018_wav--4"


def load_maestro(pid):
    import soundfile as sf
    idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
    x = idx[pid]
    z = dict(np.load("data/maestro24k/" + x["midi"]))
    y, sr = sf.read("data/maestro24k/" + x["audio"], dtype="float32")
    assert sr == SR
    return z, y.T.copy()


def sources_maestro(pids):
    out = []
    for pid in pids:
        z, y = load_maestro(pid)
        out.append(sg.Source(pid, y, z["notes"].astype(np.float64), z))
    return out


def init_theta_1c(models, damp, dev):
    """theta at the scaffold (the truth: the bank was fitted to these Pianoteq takes), the start of the rest as rung C."""
    allk = r6.AllKeys(models)
    h0 = np.zeros((2, 8, r6.HL)); h0[:, :, 0] = 1.0
    th = sc.CtxTheta(allk, h0, dev, damp0=damp)
    th.log_kappa.fill_(math.log(1e-2))
    return th


# ================================================================ the path's step

class PathStep:
    """A stochastic step on the path. Direction: p = M^-1 g, M the data's curvature per channel c, register r and MDCT
    bin n, d[c, r, n] = g_c^2 sum_f Lam_cc(f, n) X_r(f, n)^2 (X_r the register's synthesized signal in the transform;
    stage2_rung6.path_precond's scalar resolved in frequency), kept as a running mean over segments and scaled to the
    whole training music: on the direct part applied in frequency (a 2048-point transform; circulant approximation:
    u^T M u against the exact curvature 0.79-1.14 on a window), on the tail in the tail prior's transform as
    TAIL_FACTOR d plus the prior's precision (TAIL_FACTOR measured on random tail directions of a window: the atoms'
    gain at their own frequency, about 1.4 N; scratch/stage2b/path_curv.py). Step length: the exact minimiser of the
    segment's quadratic along p (the data's curvature along p by one application of the path's normal operator on the
    window, minus the lead's, scaled to the whole music, plus the prior's), times eta < 1 (decision: an average over
    segments). Then the gauge (each register's direct energy 2)."""

    TAIL_FACTOR = 1.4 * NM

    def __init__(self, dev, pp, eta=0.3, beta=0.9):
        self.dev, self.pp, self.eta, self.beta = dev, pp, eta, beta
        self.d = None
        self.nseen = 0

    def observe(self, P, X, scale):
        """X [R, T] the window's register signals (the counted frames only enter through the weights)."""
        with torch.no_grad():
            Xm = P.mdct.fwd(P.pad(X.to(F64))) ** 2                                   # [R, F, N]
            d = torch.stack([float(P.gain[0]) ** 2 * torch.einsum("fn,rfn->rn", P.lw[0].to(F64), Xm),
                             float(P.gain[1]) ** 2 * torch.einsum("fn,rfn->rn", P.lw[2].to(F64), Xm)]) * scale
            self.d = d if self.d is None else self.beta * self.d + (1 - self.beta) * d
            self.nseen += 1

    def direction(self, g):
        d = self.d / (1 - self.beta ** self.nseen) if self.beta < 1 else self.d
        fl = 1e-3 * d.amax(-1, keepdim=True)                                         # a floor (decision): bins with no signal
        dd = torch.maximum(d, fl)
        out = torch.empty_like(g)
        nf = 2048
        fk = torch.arange(nf // 2 + 1, device=g.device, dtype=F64) / nf * 2 * NM - 0.5   # rfft bin k in MDCT bins
        idx = torch.clamp(torch.round(fk), 0, NM - 1).long()
        Dk = dd[:, :, idx] / 2.0                                                      # the full DFT counts +-k
        Gk = torch.fft.rfft(g[..., :st2.DIRECT], nf)
        out[..., :st2.DIRECT] = torch.fft.irfft(Gk / Dk, nf)[..., :st2.DIRECT] / nf
        C = self.pp.coefs(g)                                                          # [2, R, Ft, N]
        prec = torch.exp(-(self.pp.logvar_t + self.pp.log_s0[self.pp.bb][None, :]))
        C = C / (self.TAIL_FACTOR * dd[:, :, None, :] + prec[None, None])
        out[..., st2.DIRECT:] = self.pp.inv(C, g.shape[-1] - st2.DIRECT)
        return out

    SPLIT = int(1.5 * SR)          # the tail's late block starts 1.5 s into the tail (scratch/stage2b/path_diag.py)
    PER_REGISTER = False           # rung C ran with one early block; --path_blocks register from rung D on

    def apply(self, th, g, terms, scale):
        """g [2, R, L]: the ascent direction's gradient (the data's scaled to the whole music, plus the prior's);
        terms: [(P, X, sign)] the window and its lead with their register signals; scale: the music over the
        segment. The step is the exact minimiser of the segment's quadratic in the span of two blocks of the
        direction, the direct part with the tail's first 1.5 s and the tail after it, times eta (decision, rung C's
        restart: along the joint direction the late tail's prior curvature, its precision up to 1e19, held the step
        at 7e-6 of the direct part's own, path_diag.py; capping the precision at 1e12 restores it, tail_prec_check.py).
        Returns (the relative change of h, the two blocks' lengths over eta)."""
        with torch.no_grad():
            p = self.direction(g)
            cut = st2.DIRECT + self.SPLIT
            Ps = []
            if self.PER_REGISTER == "split":
                # per register two blocks, its direct part and its tail's first 1.5 s; the late tail one block
                for r in range(p.shape[1]):
                    for lo, hi in ((0, st2.DIRECT), (st2.DIRECT, cut)):
                        v = torch.zeros_like(p)
                        v[:, r, lo:hi] = p[:, r, lo:hi]
                        Ps.append(v)
            elif self.PER_REGISTER:
                # one block per register (its direct part and the tail's first 1.5 s), the late tail one block
                # (decision after rung C: along the joint block the register with the least room set the step)
                for r in range(p.shape[1]):
                    v = torch.zeros_like(p)
                    v[:, r, :cut] = p[:, r, :cut]
                    Ps.append(v)
            else:
                pa = p.clone(); pa[..., cut:] = 0
                Ps.append(pa)
            pb = p.clone(); pb[..., :cut] = 0
            Ps.append(pb)
            nb = len(Ps)
            prec = torch.exp(-(self.pp.logvar_t + self.pp.log_s0[self.pp.bb][None, :]))
            Cs = [self.pp.coefs(v) for v in Ps]
            Ns = []
            for v in Ps:
                nv = torch.zeros_like(v)
                for P, X, sign in terms:
                    nv += sign * r6.path_normal([P], [X], v, None)
                Ns.append(nv * scale)
            A = np.zeros((nb, nb))
            for i in range(nb):
                for j in range(nb):
                    A[i, j] = float((Ps[i] * Ns[j]).sum()) + float((Cs[i] * Cs[j] * prec[None, None]).sum())
            A = (A + A.T) / 2
            b = np.array([float((g * v).sum()) for v in Ps])
            # the exact minimiser over the blocks' span with every length kept non-negative (an active set: a block
            # with no curvature, no ascent or a negative joint length is dropped and the rest solved again)
            act = [i for i in range(nb) if A[i, i] > 0 and b[i] > 0]
            al = np.zeros(nb)
            while act:
                As = A[np.ix_(act, act)]
                if np.linalg.eigvalsh(As).min() <= 0:
                    al[:] = 0
                    al[act] = [b[i] / A[i, i] for i in act]          # an indefinite span: each block alone
                    break
                x = np.linalg.solve(As, b[act])
                if (x >= 0).all():
                    al[act] = x
                    break
                act.pop(int(np.argmin(x)))
            if not (al > 0).any():
                return 0.0, (0.0, 0.0)
            h = th.h + self.eta * sum(float(al[i]) * Ps[i] for i in range(nb) if al[i] > 0)
            alpha = (float(np.median(al[:-1])), float(al[-1]))
            e = (h[:, :, :st2.DIRECT] ** 2).sum((0, 2))
            h = h * torch.sqrt(2.0 / e)[None, :, None]
            step = float(torch.linalg.norm(h - th.h) / torch.linalg.norm(th.h))
            th.h = h
            return step, alpha


# ================================================================ the loop

class Loop:
    def __init__(self, sources, th, rp, models, dev, log, out, freeze=False, seg=(20.0, 30.0), seed=0, eta=0.3,
                 em_every=40, ref_every=60, tol=1e-4, kcap=200, dt=torch.float32, widths=None, lr=None,
                 truth=None, changed=None):
        self.sources, self.th, self.rp, self.models, self.dev, self.log, self.out = sources, th, rp, models, dev, log, out
        self.freeze, self.seg, self.tol, self.kcap, self.dt = freeze, seg, tol, kcap, dt
        self.kmax = 500                                  # the solve's hard limit; the cap (kcap) is an alarm
        self.rng = np.random.default_rng(seed)
        self.widths = dict(r6.WIDTHS if widths is None else widths)
        self.lr = dict(r6.LR if lr is None else lr)
        self.lr["pitch"] = 0.05
        self.em_every, self.ref_every = em_every, ref_every
        self.pp = st2.PathPrior(dev, r6.T60, r6.session_log_s0(dev))
        self.path = PathStep(dev, self.pp, eta=eta)
        self.n_total = sum(s.T for s in sources)
        self.step_n = 0
        self.em_acc = {}
        self.truth, self.changed = truth, changed
        for s in sources:
            s.pp = {"log_noise": None, "gain": torch.ones(2, dtype=F64, device=dev), "pitch": torch.zeros((), dtype=F64, device=dev)}
            s.opt = r6.Adam({n: self.lr[n] for n in PER_PIECE})
        names = [n for n in type(th).KINDS if n in self.lr and n not in PER_PIECE and n != "h"]
        if freeze:
            names = [n for n in names if n not in PER_KEY]
        self.shared = names + [n for n in rp.KINDS if n in self.lr]
        self.opt = r6.Adam(self.lr)
        self.hist = []
        self.t_ckpt = time.perf_counter()
        self.profile = False
        self.fit_path, self.fit_em = True, True
        self.window = None            # {pid: (lo, hi) samples}: segments drawn within (the held-out piece's slice)

    # ---- the per-piece numbers into theta
    def use(self, src):
        self.th.log_noise, self.th.gain, self.th.pitch = src.pp["log_noise"], src.pp["gain"], src.pp["pitch"]

    # ---- the start: per piece, kappa's map, the noise from the first solve's residual, the blocks under it
    def start(self, rows=True):
        log = self.log
        for src in self.sources:
            t0 = time.perf_counter()
            if src.pp["log_noise"] is None:
                # the start's noise: 1e-4 of the data's mean coefficient energy per band (as the first night), then
                # the first solve's residual (below)
                with torch.no_grad():
                    mdct = st2.MDCT(self.dev)
                    Y = mdct.fwd(torch.as_tensor(src.y, dtype=F64, device=self.dev))
                    e = (Y ** 2).mean(1)
                    bb = torch.as_tensor(st2.band_of_bins(), device=self.dev)
                    src.pp["log_noise"] = torch.stack([torch.stack([torch.log(1e-4 * e[c][bb == b].mean()) for b in range(len(st2.OCT))])
                                                       for c in range(2)]).to(F64)
                    del Y
            self.use(src)
            sg.refresh_reference(src, self.th, self.models, self.rp, self.dev, want_E=True, want_blocks=True)
            W = sg.build_reference(src, self.th, self.models, self.rp, self.dev, self.dt)
            sg.window_setup(W, self.th, self.dev, batched=False)
            P = W["P"]
            with torch.no_grad():
                sg.apply(P, self.th, W["var"])
                # the noise from this solve's residual: 1e-2 suffices for its level (decision; the whole piece is slow)
                a, info = P.solve(tol=1e-2, maxiter=150)
                R = (P.Y - P.A(a)).to(F64) * P.fmask[None, :, None]
                bb = torch.as_tensor(st2.band_of_bins(), device=self.dev)
                nf = float(P.fmask.sum())
                if not getattr(self, "keep_noise", False):    # the held-out reading sets its start's noise itself
                    src.pp["log_noise"] = torch.stack([torch.stack([torch.log(torch.sum(R[c][:, bb == b] ** 2) / (nf * int((bb == b).sum())))
                                                                    for b in range(len(st2.OCT))]) for c in range(2)]).to(F64)
                del R
            self.cache(W, a)
            sg.drop_window(W, self.th)
            del W, P
            torch.cuda.empty_cache()
            self.use(src)
            sg.refresh_reference(src, self.th, self.models, self.rp, self.dev, want_E=True, want_blocks=True)
            src.ref_step = 0
            log(f"   start {src.pid[-24:]}: {src.T / SR:.0f} s; first solve {info['iters']} iterations to {info['resid'][-1]:.1e}; "
                f"noise from its residual " + " ".join(f"{v:.1f}" for v in src.pp['log_noise'][0].tolist()) +
                f" (left, log per band); {time.perf_counter() - t0:.0f} s")
        if rows:
            self.start_rows()

    def start_rows(self):
        """The rows' laws at the noise's median where they have energy (as the first night), on a window of piece 0."""
        src = self.sources[0]
        self.use(src)
        L = min(src.T, 30 * SR // NM * NM)
        W = sg.build_window(src, 0, L, L, 0, L // NM - 1, self.th, self.models, self.rp, self.dev, self.dt)
        W["var"].E = sg.window_E(src, 0, W["P"].F).to(self.dev)
        var = W["var"]
        with torch.no_grad():
            Vn = st2.Variance.V(var, self.th)[0]
            for row, leaf in (("open", "open_law"), ("contact", "contact_law"), ("halo", "halo_law")):
                var.use = {row}
                en = var.row_energy(self.th)[0]
                nz = en > 0
                if nz.any():
                    getattr(self.rp, leaf).add_(float(np.log(float(torch.median(Vn[nz]) / torch.median(en[nz])))))
        self.rows_start = {n: getattr(self.rp, n).detach().clone().cpu() for n in ("open_law", "contact_law", "halo_law")}
        sg.drop_window(W, self.th)

    # ---- the amplitudes' cache (a warm start for the strikes' next window)
    def cache(self, W, a):
        D, src = W["P"].D, W["src"]
        ac = a[:D.N].detach().cpu()
        for s in range(D.S):
            if not W["cont"][s]:                       # a continuation's amplitudes are its modes' at the window's start
                src.cache_a[int(W["idx"][s])] = ac[int(D.off[s]):int(D.off[s + 1])].clone()

    def warm(self, W, b):
        P, src = W["P"], W["src"]
        x0 = P.precond(b)
        D = P.D
        for s in range(D.S):
            v = None if W["cont"][s] else src.cache_a.get(int(W["idx"][s]))
            if v is not None:
                x0[int(D.off[s]):int(D.off[s + 1])] = v.to(x0.device, x0.dtype)
        return x0

    # ---- a segment
    def draw(self):
        lo, hi = self.seg
        Ls = int(round(self.rng.uniform(lo, hi) * SR / NM)) * NM
        m5 = 5 * SR // NM * NM
        wts = np.array([s.T + Ls - 2 * m5 for s in self.sources], float)
        i = int(self.rng.choice(len(self.sources), p=wts / wts.sum()))
        src = self.sources[i]
        if self.window and src.pid in self.window:          # segments within a slice [a0, a1) of the piece
            a0, a1 = self.window[src.pid]
            t0 = int(self.rng.integers(a0 // NM, max(a0 // NM + 1, (a1 - Ls) // NM + 1))) * NM
            s_lo, s_hi = t0, min(t0 + Ls, a1)
            return src, lead_w0(src, max(s_lo - LEAD, 0), s_lo), s_lo, s_hi
        t0 = int(self.rng.integers(-(Ls - m5) // NM, (src.T - m5) // NM + 1)) * NM
        s_lo, s_hi = max(t0, 0), min(t0 + Ls, src.T)
        w0 = lead_w0(src, max(s_lo - LEAD, 0), s_lo)
        return src, w0, s_lo, s_hi

    def build_pair(self, src, w0, t0, w1):
        Tw = w1 - w0
        Ff = Tw // NM + 1
        full = sg.build_window(src, w0, w1, Tw, 0, Ff - 2, self.th, self.models, self.rp, self.dev, self.dt)
        lead = None
        if t0 > w0:
            Tl = (t0 - w0) + 2 * NM
            lead = sg.build_window(src, w0, w0 + Tl, Tl, 0, (t0 - w0) // NM, self.th, self.models, self.rp, self.dev, self.dt)
        return full, lead

    def solve(self, W, tol=None, maxiter=None):
        P = W["P"]
        sg.lvl_load(W)                                 # the damper's level term: the rows' levels from the last solve
        with torch.no_grad():
            sg.apply(P, self.th, W["var"])
            b = P.rhs()
            x0 = self.warm(W, b)
            if self.dev.type == "cuda":
                a, info = sg.solve_graph(P, x0, b, tol=tol or self.tol, maxiter=maxiter or self.kmax, alarm=self.kcap)
            else:
                a, info = P.solve(x0=x0, tol=tol or self.tol, maxiter=maxiter or self.kmax, b=b)
        return a, info

    def grads(self, W, a, names):
        th, rp = self.th, self.rp
        tt = th.copy().requires_grad_(True)
        tt._pctx = th._pctx
        rp.requires_grad_(True)
        try:
            parts = sg.wparts(W["P"], a, tt, W["var"])
            tot = sum(parts.values())
            src = {**tt.leaves(), **rp.leaves()}
            gs = torch.autograd.grad(tot, [src[n] for n in names], allow_unused=True)
        finally:
            rp.requires_grad_(False)
        return float(tot), {n: (g.detach() if g is not None else None) for n, g in zip(names, gs)}

    def prior_parts(self, share_total, share_piece):
        """The priors' log density at theta, weighted by the segment's shares (differentiable copy returned)."""
        th = self.th
        tt = th.copy().requires_grad_(True)
        tt._pctx = th._pctx
        lp_shared = sc.CtxTheta.extra_logprior(tt, self.widths)
        for n in ("tune", "inharm", "shift", "decay"):
            lp_shared = lp_shared - 0.5 * torch.sum(getattr(tt, n) ** 2) / self.widths[n] ** 2
        lp_piece = -0.5 * torch.sum(torch.log(tt.gain) ** 2) / self.widths["gain"] ** 2 - 0.5 * tt.pitch ** 2 / WIDTH_PITCH ** 2
        lp_path = self.pp.logp(tt.h)
        tot = share_total * (lp_shared + lp_path) + share_piece * lp_piece
        return tt, tot

    def step(self, pair=None):
        t_start = time.perf_counter()
        sync = torch.cuda.synchronize
        if pair is None:
            src, w0, t0, w1 = self.draw()
            full, lead = self.build_pair(src, w0, t0, w1)
        else:
            (src, w0, t0, w1), (full, lead) = pair
        t_build = time.perf_counter() - t_start
        self.use(src)
        gc.collect()                             # the last windows' cycles (P's lambdas hold P): their GPU memory
        torch.cuda.empty_cache()                 # the windows' sizes vary: release the cache each step (fragmentation)
        names = self.shared + ["h"] + list(PER_PIECE)
        tt0 = time.perf_counter()
        tm, tlast = {}, [time.perf_counter()]
        def mark(k):
            if self.profile:
                torch.cuda.synchronize()
                t_ = time.perf_counter()
                tm[k] = tm.get(k, 0.0) + t_ - tlast[0]
                tlast[0] = t_
        sg.window_setup(full, self.th, self.dev)
        mark("setup")
        a_f, inf_f = self.solve(full)
        mark("solve")
        L_f, g_f = self.grads(full, a_f, names)
        mark("grad")
        k_l, r_l, L_l = 0, 0.0, 0.0
        if lead is not None:
            sg.window_setup(lead, self.th, self.dev)
            mark("setup")
            a_l, inf_l = self.solve(lead)
            mark("solve")
            L_l, g_l = self.grads(lead, a_l, names)
            mark("grad")
            k_l, r_l = inf_l["iters"], inf_l["resid"][-1]
            for n in names:
                if g_l[n] is not None:
                    g_f[n] = -g_l[n] if g_f[n] is None else g_f[n] - g_l[n]
        sync()
        t_grad = time.perf_counter() - tt0
        n_seg = sg.ncoef(full["P"]) - (sg.ncoef(lead["P"]) if lead is not None else 0.0)
        share_total = (n_seg / 2) / self.n_total
        share_piece = (n_seg / 2) / src.T
        tt, lp = self.prior_parts(share_total, share_piece)
        tl = tt.leaves()
        tn = [n for n in names if n in tl]
        gp = dict(zip(tn, torch.autograd.grad(lp, [tl[n] for n in tn], allow_unused=True)))
        g = {}
        for n in names:
            gi = gp.get(n)
            v = g_f.get(n)
            if gi is not None:
                v = gi.detach() if v is None else v + gi.detach()
            g[n] = v
        bits = (L_f - L_l) / (n_seg * math.log(2))
        mark("prior")
        # the updates: Adam on the shared numbers, the per-piece Adam, the path's step
        with torch.no_grad():
            params = {**{n: getattr(self.th, n) for n in type(self.th).KINDS}, **self.rp.leaves()}
            self.opt.step(params, {n: g[n] for n in self.shared if g.get(n) is not None})
            self.th.damp_logw.clamp_(min=math.log(0.5))
            src.opt.step(src.pp, {n: g[n] for n in PER_PIECE if g.get(n) is not None})
            mark("adam")
            Pf = full["P"]
            scale = self.n_total / max(n_seg / 2, 1.0)
        if not self.fit_path:                     # the held-out piece's per-piece fit: the path is the session's
            pstep, palpha = 0.0, (0.0, 0.0)
        else:
          with torch.no_grad():
            Xf, gdf = self.path_data_grad(full, a_f)
            self.path.observe(Pf, Xf, scale)
            terms = [(Pf, Xf, 1.0)]
            gdat = gdf
            if lead is not None:
                Xl, gdl = self.path_data_grad(lead, a_l)
                terms.append((lead["P"], Xl, -1.0))
                gdat = gdat - gdl
            gdat = gdat * scale
            gpri = (g["h"] - (g_f["h"] if g_f.get("h") is not None else 0.0)) / max(share_total, 1e-12)
            pstep, palpha = self.path.apply(self.th, gdat + gpri, terms, scale)
        mark("path")
        self.cache(full, a_f)
        sg.lvl_store(full, a_f)
        if self.fit_em:
            self.em_collect(full, a_f, t0 - w0)
        mark("em")
        post = getattr(self, "post", None)             # rung H: the strikes' times (scripts/stage2_h.py)
        post_info = post(full, a_f, src, w0, t0, w1) if post is not None else None
        mark("post")
        sg.drop_window(full, self.th)
        if lead is not None:
            sg.drop_window(lead, self.th)
        self.step_n += 1
        sync()
        rec = {"step": self.step_n, "pid": src.pid[-24:], "w0": w0 / SR, "t0": t0 / SR, "w1": w1 / SR, "bits": bits,
               "k": inf_f["iters"], "res": inf_f["resid"][-1], "k_lead": k_l, "res_lead": r_l,
               "t_build": t_build, "t_grad": t_grad, "sec": time.perf_counter() - t_start, "path_step": pstep,
               "strikes": full["P"].D.S, "phases": tm, "path_alpha": palpha, "post": post_info}
        return rec

    def path_data_grad(self, W, a):
        """The register signals X [R, T] (strikes, events, attacks) and the data term's gradient in h at fixed weights
        (decision: the path's step leaves out its effect through the predicted variance, the rows' and the attack's
        expected energies, which scale with the path's power and trade with the rows' laws; as the first night's path
        step): sum_c corr(g_c, x_r), g_c = gain_c M^T Lam (Y0 - A a) over the counted frames."""
        P = W["P"]
        with torch.no_grad():
            sg.apply(P, self.th, W["var"])
            P._add_extra = True
            try:
                R = (P.Y0 - P.A(a)).to(F64)
            finally:
                P._add_extra = False
            X = (P.st.synth(a[:P.D.N]) + P.ev.synth(a[P.D.N:]) + P._x_extra).to(F64)
            lw = P.lw.to(F64)
            WR = torch.stack([lw[0] * R[0] + lw[1] * R[1], lw[1] * R[0] + lw[2] * R[1]])
            gsig = P.mdct.inv(WR * P.gain.to(F64)[:, None, None])[:, :P.T]
            gh = r6.path_corr(gsig, X, self.th.h.shape[-1], P.path.nf)
        return X, gh

    # ---- the strike powers' EM (stage2_rung6.em_strike_powers on the windows' strikes)
    def em_collect(self, W, a, lead_len):
        """Per (partial, velocity) cell: tr(P0^-1 E[a a^H]) / m over each segment strike's cluster, E[a a^H] = a a^H +
        the posterior block (the whole piece's H_ss^-1), P0 the prior without the offset (the soft pedal's scale kept):
        stage2_rung6.em_strike_powers, per key in batches. The segment's strikes 5 s or more before the window's end
        (decision: a strike cut by the window's end is less determined than its block says)."""
        if self.freeze:
            return
        P, src, th = W["P"], W["src"], self.th
        D = P.D
        pc = th._pctx[id(D)]
        with torch.no_grad():
            lg = th.prior_logg(D)
            soft = (lg - th.pow_off[pc.kc, pc.vb])
            em_mean = getattr(self, "em_mean", None)   # rung H: the amplitudes' prior mean (the power is about it)
            mu = em_mean(P) if em_mean is not None else None
            on = D.on
            keep = (on >= lead_len) & (on <= D.T - 5 * SR) & ~W["cont"]
            for k in np.unique(D.key[keep]):
                ss = np.nonzero(keep & (D.key == k))[0]
                K = int(D.K[ss[0]])
                B = torch.stack([src.blocks[int(W["idx"][s_])] for s_ in ss]).to(self.dev)
                Si = torch.linalg.inv(B)
                Cc = (Si[:, :K, :K] + Si[:, K:, K:]) + 1j * (Si[:, K:, :K] - Si[:, :K, K:])
                off = torch.as_tensor(D.off[ss], device=self.dev)
                ix = off[:, None] + torch.arange(K, device=self.dev)[None, :]
                x = a[ix].to(torch.complex128)
                if mu is not None:
                    x = x - mu[ix]
                E = x[:, :, None] * x.conj()[:, None, :] + Cc
                Q0 = torch.stack([torch.as_tensor(D.pinv2(int(s_)), device=self.dev) for s_ in ss])
                scl = torch.exp(-0.5 * soft[ix]).to(torch.complex128)
                M = 0.5 * (scl[:, :, None] * Q0 * scl[:, None, :])
                Pm = torch.real(M * E.transpose(1, 2))                                   # [S, K, K]: M_ab E_ba
                kcs = pc.kc[ix[0]]
                u, inv = torch.unique(kcs, return_inverse=True)
                Z = torch.nn.functional.one_hot(inv, len(u)).to(F64)                     # [K, n_cl]
                r = torch.einsum("sab,ac,bc->sc", Pm, Z, Z)
                r = (r / Z.sum(0)[None, :]).cpu().numpy()
                vb = pc.vb[ix[:, 0]].cpu().numpy()
                uu = u.tolist()
                for j in range(len(ss)):
                    for c, kc in enumerate(uu):
                        self.em_acc.setdefault((kc, int(vb[j])), []).append(float(r[j, c]))

    def em_update(self, n0=3.0):
        th = self.th
        moved = []
        if not hasattr(th, "_pow_seen"):
            th._pow_seen = np.zeros(tuple(th.pow_off.shape), bool)
        with torch.no_grad():
            for (kc, vb), rs in self.em_acc.items():
                th._pow_seen[kc, vb] = True
                n = len(rs)
                new = n / (n + n0) * math.log(max(np.mean(rs), 1e-30))
                moved.append(new - float(th.pow_off[kc, vb]))
                th.pow_off[kc, vb] = new
        n = len(self.em_acc)
        self.em_acc = {}
        return n, (float(np.median(np.abs(moved))) * 10 / np.log(10) if moved else 0.0)

    # ---- checkpoints
    def state(self):
        return {"theta": {n: getattr(self.th, n).detach().cpu() for n in type(self.th).KINDS},
                "rows": {n: t.detach().cpu() for n, t in self.rp.leaves().items()},
                "pieces": [{"pid": s.pid, **{n: v.detach().cpu() for n, v in s.pp.items()},
                            "opt": {"m": {k: v.cpu() for k, v in s.opt.m.items()}, "v": {k: v.cpu() for k, v in s.opt.v.items()}, "t": s.opt.t}}
                           for s in self.sources],
                "opt": {"m": {k: v.cpu() for k, v in self.opt.m.items()}, "v": {k: v.cpu() for k, v in self.opt.v.items()}, "t": self.opt.t},
                "path_d": None if self.path.d is None else self.path.d.cpu(), "path_n": self.path.nseen,
                "step": self.step_n, "hist": self.hist, "rng": self.rng.bit_generator.state,
                "pow_seen": getattr(self.th, "_pow_seen", None), "rows_start": getattr(self, "rows_start", None),
                "meta": getattr(self, "meta", None)}

    def save(self, name="ckpt.pt"):
        torch.save(self.state(), os.path.join(self.out, name))

    def load(self, path):
        self.load_state(torch.load(path, weights_only=False))

    def load_state(self, S):
        for n, v in S["theta"].items():
            setattr(self.th, n, v.to(self.dev))
        for n, v in S["rows"].items():
            self.rp._set(n, v.to(self.dev))
        for s, ps in zip(self.sources, S["pieces"]):
            assert s.pid == ps["pid"]
            for n in PER_PIECE:
                s.pp[n] = ps[n].to(self.dev)
            s.opt.m = {k: v.to(self.dev) for k, v in ps["opt"]["m"].items()}
            s.opt.v = {k: v.to(self.dev) for k, v in ps["opt"]["v"].items()}
            s.opt.t = ps["opt"]["t"]
        self.opt.m = {k: v.to(self.dev) for k, v in S["opt"]["m"].items()}
        self.opt.v = {k: v.to(self.dev) for k, v in S["opt"]["v"].items()}
        self.opt.t = S["opt"]["t"]
        self.path.d = None if S["path_d"] is None else S["path_d"].to(self.dev)
        self.path.nseen = S["path_n"]
        self.step_n, self.hist = S["step"], S["hist"]
        self.rng.bit_generator.state = S["rng"]
        if S.get("pow_seen") is not None:
            self.th._pow_seen = S["pow_seen"]
        self.rows_start = S.get("rows_start")


def bands():
    out = []
    for i, c in enumerate(st2.OCT):
        lo = 0.0 if i == 0 else c / np.sqrt(2)
        hi = SR / 2 + 1 if i == len(st2.OCT) - 1 else c * np.sqrt(2)
        out.append((lo, hi))
    return out


def path_outside(h):
    """Per register: the energy outside sample 0 over sample 0's (dB), both channels."""
    h = h.detach().to(F64)
    e0 = (h[:, :, 0] ** 2).sum(0)
    e1 = (h[:, :, 1:] ** 2).sum((0, 2))
    return (10 * torch.log10(e1 / e0)).cpu().numpy()


# ================================================================ running

class Builder:
    """Builds the next step's windows on a thread while the GPU works on this one (the builds are mostly numpy)."""

    def __init__(self, loop):
        self.loop = loop
        self.q_in, self.q_out = queue.Queue(), queue.Queue(maxsize=2)
        self.t = threading.Thread(target=self.work, daemon=True)
        self.t.start()

    def work(self):
        while True:
            item = self.q_in.get()
            if item is None:
                return
            try:
                t = time.perf_counter()
                pair = self.loop.build_pair(*item)
                self.q_out.put((item, pair, None, time.perf_counter() - t))
            except Exception as e:                         # handed to the main thread
                self.q_out.put((item, None, e, 0.0))

    def stop(self):
        """Stop the thread and drop the windows it built ahead (they hold GPU memory: rung E's held-out reading ran out
        of memory after its fit with them kept)."""
        self.q_in.put(None)
        for _ in range(4):
            try:
                while True:
                    item, pair, err, tb = self.q_out.get(timeout=1.0)
                    for W_ in (pair or ()):
                        if W_ is not None:
                            try:
                                sg.drop_window(W_, self.loop.th)
                            except Exception:
                                pass
            except queue.Empty:
                pass
            self.t.join(timeout=20)
            if not self.t.is_alive():
                break
        torch.cuda.empty_cache()


def evaluate(loop, evals):
    """The objective (bits per sample of the segment given its lead) on fixed windows, nothing updated."""
    out = []
    for src, w0, t0, w1 in evals:
        loop.use(src)
        full, lead = loop.build_pair(src, w0, t0, w1)
        sg.window_setup(full, loop.th, loop.dev)
        a, _ = loop.solve(full)
        with torch.no_grad():
            v = float(sum(sg.wparts(full["P"], a, loop.th, full["var"]).values()))
            n = sg.ncoef(full["P"])
            if lead is not None:
                sg.window_setup(lead, loop.th, loop.dev)
                al, _ = loop.solve(lead)
                v -= float(sum(sg.wparts(lead["P"], al, loop.th, lead["var"]).values()))
                n -= sg.ncoef(lead["P"])
        out.append(v / (n * math.log(2)))
        sg.drop_window(full, loop.th)
        if lead is not None:
            sg.drop_window(lead, loop.th)
    return out


def summary_line(loop):
    th, rp = loop.th, loop.rp
    po = path_outside(th.h)
    s = "path outside sample 0 (dB, per register) " + " ".join(f"{v:.1f}" for v in po)
    s += "; rows' laws (mean) " + ", ".join(f"{n} {float(getattr(rp, n).mean()):+.2f}" for n in ("open_law", "contact_law", "halo_law"))
    s += "; kappa (log, mean) " + f"{float(th.log_kappa.mean()):+.2f}"
    return s


def train(loop, minutes, evals, stop_rel=0.005, stop_steps=50, eval_every=25, ckpt_sec=300.0, extra=None,
          min_steps=0):
    log = loop.log
    budget = minutes * 60.0
    t0 = time.perf_counter()
    b = Builder(loop)
    b.q_in.put(loop.draw())
    ev_hist = []
    ref_i = 0
    stop = None
    try:
        while time.perf_counter() - t0 < budget:
            item, pair, err, tb = b.q_out.get()
            if err is not None:
                raise err
            b.q_in.put(loop.draw())
            try:
                rec = loop.step(pair=(item, pair))
            except torch.OutOfMemoryError:
                # a window too large for the memory left (fragmentation): skipped, counted, the run goes on
                for W_ in pair:
                    if W_ is not None:
                        try:
                            sg.drop_window(W_, loop.th)
                        except Exception:
                            pass
                del pair
                gc.collect()
                torch.cuda.empty_cache()
                loop.n_oom = getattr(loop, "n_oom", 0) + 1
                log(f"      OUT OF MEMORY on {item[0].pid[-24:]} [{item[2] / SR:.1f}, {item[3] / SR:.1f}) s: the segment skipped "
                    f"({loop.n_oom} so far)")
                continue
            rec["t_build_bg"] = tb
            loop.hist.append(rec)
            log(f"   step {rec['step']} ({time.perf_counter() - t0:.0f} s): {rec['pid']} [{rec['t0']:.1f}, {rec['w1']:.1f}) s, "
                f"{rec['strikes']} strikes: {rec['bits']:+.3f} bits/sample; solve {rec['k']} it to {rec['res']:.0e} "
                f"(lead {rec['k_lead']} to {rec['res_lead']:.0e}); {rec['sec']:.1f} s (solves and gradients {rec['t_grad']:.1f}, "
                f"build {tb:.1f} on the side); path step {rec['path_step']:.1e} (blocks at {rec['path_alpha'][0]:.2f}{' median' if loop.path.PER_REGISTER else ''}, {rec['path_alpha'][1]:.1e} of their minimiser's length, times eta)")
            if rec.get("post"):
                log("      " + rec["post"])
            if rec["k"] >= loop.kcap or rec["k_lead"] >= loop.kcap:
                log(f"      ALARM: a solve passed the cap of {loop.kcap} iterations (it went on to {loop.tol:.0e}, limit {loop.kmax})")
            elif rec["k"] > 60:
                log(f"      note: the window's solve needed {rec['k']} iterations warm (over 60)")
            n = loop.step_n
            if n % 10 == 0:
                log("      " + summary_line(loop) + "; noise (log, left, piece " + rec["pid"][-6:] + ") " +
                    " ".join(f"{v:.1f}" for v in loop.th.log_noise[0].tolist()))
                if extra is not None:
                    log("      " + extra(loop))
            if not loop.freeze and n % loop.em_every == 0:
                ncell, mv = loop.em_update()
                log(f"      EM of the strike powers: {ncell} (partial, velocity) cells, median move {mv:.2f} dB")
            if n % loop.ref_every == 0:
                src = loop.sources[ref_i % len(loop.sources)]
                ref_i += 1
                tr = time.perf_counter()
                loop.use(src)
                sg.refresh_reference(src, loop.th, loop.models, loop.rp, loop.dev, want_E=True, want_blocks=True)
                log(f"      the reference of {src.pid[-24:]} refreshed (kappa's map and blocks): {time.perf_counter() - tr:.0f} s")
            if n % eval_every == 0:
                te = time.perf_counter()
                ev = evaluate(loop, evals)
                ev_hist.append((n, float(np.mean(ev))))
                log(f"      evaluation on the fixed windows: " + " ".join(f"{v:+.4f}" for v in ev) +
                    f" bits/sample (mean {np.mean(ev):+.4f}); {time.perf_counter() - te:.0f} s")
                back = [v for s_, v in ev_hist if s_ <= n - stop_steps]
                if back and n >= min_steps:
                    gain = ev_hist[-1][1] - back[-1]
                    if abs(gain) < stop_rel * abs(back[-1]):
                        stop = f"the evaluation moved {gain:+.4f} bits/sample over {stop_steps} steps (under {stop_rel * 100:.1f} %)"
                        break
            if time.perf_counter() - loop.t_ckpt > ckpt_sec:
                loop.save("ckpt.pt")
                loop.t_ckpt = time.perf_counter()
    finally:
        b.stop()
        loop.save("ckpt.pt")
    log(f"   stopped after {loop.step_n} steps, {time.perf_counter() - t0:.0f} s: " + (stop or "the budget"))
    return ev_hist


# ================================================================ the rungs

def report_1a(th, init, changed):
    """The adapted numbers against the truth (zero) on the known answer (stage2_rung6.report's medians)."""
    r = r6.report(th, init, changed, None)
    return (f"known answer: changed keys' |error| median tune {r['tune_ch']:.2f} c (start {r['tune_ch0']:.2f}), decay "
            f"{r['decay_ch']:.3f} (start {r['decay_ch0']:.3f}), power {r['pow_ch']:.2f} dB (start {r['pow_ch0']:.2f}); unchanged "
            f"tune {r['tune_un']:.2f} c, decay {r['decay_un']:.3f}; pitch per piece " +
            " ".join(f"{float(s):+.2f}" for s in getattr(th, "_pitches", [])))


def report_1c(th):
    """The per-key numbers' movement from their true values (zero; free on 1c: the resonance is not theirs to take)."""
    a = lambda t: np.abs(t.detach().cpu().numpy())
    seen = getattr(th, "_pow_seen", None)
    P_ = th.pow_off.detach().cpu().numpy() * 10 / np.log(10)
    po = np.abs(P_[seen]) if seen is not None and seen.any() else np.abs(P_.ravel())
    f = lambda x, sc_=1.0, d=2: f"{np.median(x) * sc_:.{d}f} (90 % {np.percentile(x, 90) * sc_:.{d}f})"
    return (f"per-key numbers from the truth, median |move| (90 %): tune {f(a(th.tune))} c, inharm {f(a(th.inharm), 1, 3)} e-4, "
            f"shifts {f(a(th.shift))} c, decay {f(a(th.decay), 100, 1)} %, strike power {f(po)} dB; generic pedal factor "
            f"|log phi| {f(a(th.log_phi), 1, 4)}")


def eval_windows(sources, seg=25.0, at=0.4):
    out = []
    for s in sources:
        t0 = int(at * s.T) // NM * NM
        w1 = min(t0 + int(seg * SR) // NM * NM, s.T)
        out.append((s, lead_w0(s, max(t0 - LEAD, 0), t0), t0, w1))
    return out


def rung_setup(rung, models, damp, dev):
    if rung == "C":
        sources = sources_1a()
        th, changed = init_theta_1a(models, damp, dev)
        init = {n: getattr(th, n).detach().clone() for n in ("tune", "inharm", "shift", "decay", "pow_off")}
        extra = lambda loop: report_1a(loop.th, init, changed)
    elif rung == "D":
        sources = sources_1c()
        th = init_theta_1c(models, damp, dev)
        extra = lambda loop: report_1c(loop.th)
    elif rung in ("E", "G"):
        sources = sources_maestro(MAESTRO_TRAIN)
        th = init_theta_1c(models, damp, dev)
        extra = lambda loop: report_1c(loop.th).replace("from the truth", "from the scaffold")
    else:
        raise SystemExit(f"rung {rung}: not here yet")
    return sources, th, extra


def rows_drop(rows_use, no_phi):
    drop = set()
    if "open" not in rows_use:
        drop.add("open_law")
    if "contact" not in rows_use:
        drop.add("contact_law")
    if "halo" not in rows_use:
        drop |= {"halo_law", "adm_log_fm", "adm_log_eta", "adm_c", "adm_s"}
    if no_phi:
        drop.add("log_phi")
    return drop


VARIANTS = {"no_open": (("contact", "halo"), False),        # the halo without the generic open strings
            "no_halo": (("open", "contact"), False),        # the generic open strings without the halo
            "no_phi": (("open", "contact", "halo"), True),  # the rows without the generic pedal decay
            "no_rows": ((), False)}                         # no rows (rung E: what the rows bought)


def cmd_variants(a):
    """One row at a time (the plan's collinearity rule): from a run's fit, each variant trained warm for a few minutes
    with a row (or the generic pedal decay) left out; the references refreshed once under the fit (decision: shared by
    the variants, as a whole-piece refresh costs minutes per piece)."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    if a.rise:
        sc.ATT_TABLES = "runs/grown/modal/rise1ms"
        sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    rp = rw.RowParams(dev)
    sources, th, extra = rung_setup(a.rung, models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    log0 = logger(os.path.join(a.out, "variants_log.txt"))
    loop = Loop(sources, th, rp, models, dev, log0, a.out, freeze=a.freeze, seg=(a.seg_lo, a.seg_hi), seed=a.seed,
                eta=a.eta, em_every=a.em_every, ref_every=a.ref_every, tol=a.tol, kcap=a.kcap)
    shared0 = list(loop.shared)
    PathStep.PER_REGISTER = {"register": True, "split": "split"}.get(a.path_blocks, False)
    S0 = torch.load(os.path.join(a.out, "fit.pt"), weights_only=False)
    loop.load_state(S0)
    t0 = time.perf_counter()
    sg.ROWS_USE = ("open", "contact", "halo")
    rp_ = os.path.join(a.out, "refs.pt")
    if os.path.exists(rp_):
        load_refs(sources, rp_)
        how = "loaded as the run left them"
    else:
        for src in sources:
            loop.use(src)
            sg.refresh_reference(src, loop.th, models, rp, dev, want_E=True, want_blocks=True)
        how = "refreshed under the fit"
    log0(f"== variants of {os.path.join(a.out, 'fit.pt')} ({S0['step']} steps): the references {how}, "
         f"{time.perf_counter() - t0:.0f} s; each variant {a.minutes:.0f} min warm ==")
    evals = eval_windows(sources)
    for name in a.variants.split(","):
        rows_use, no_phi = VARIANTS[name]
        loop.load_state(S0)
        loop.step_n, loop.hist = 0, []
        loop.rng = np.random.default_rng(a.seed + 1000 + len(name))
        if no_phi:
            loop.th.log_phi = torch.zeros_like(loop.th.log_phi)
        sg.ROWS_USE = rows_use
        loop.shared = [n for n in shared0 if n not in rows_drop(rows_use, no_phi)]
        if a.freeze:
            loop.shared = [n for n in loop.shared if n not in PER_KEY]
        loop.out = os.path.join(a.out, "var_" + name)
        os.makedirs(loop.out, exist_ok=True)
        loop.log = logger(os.path.join(loop.out, "log.txt"))
        loop.meta = {"rung": a.rung, "rows_use": rows_use, "no_phi": no_phi, "init_from": os.path.join(a.out, "fit.pt")}
        loop.t_ckpt = time.perf_counter()
        loop.log(f"== variant {name} of rung {a.rung}: rows {'+'.join(rows_use) or 'none'}; the generic pedal factor "
                 f"{'off (phi = 1)' if no_phi else 'free'}; warm from {os.path.join(a.out, 'fit.pt')}; {a.minutes:.0f} min ==")
        ev0 = evaluate(loop, evals)
        loop.log(f"   evaluation windows at the start (the fit's numbers, this variant's rows): " + " ".join(f"{v:+.4f}" for v in ev0) +
                 f" bits/sample (mean {np.mean(ev0):+.4f})")
        train(loop, a.minutes, evals, stop_rel=a.stop_rel, stop_steps=a.stop_steps, eval_every=a.eval_every,
              extra=extra, min_steps=a.min_steps)
        ev1 = evaluate(loop, evals)
        loop.log(f"   evaluation windows at the end: " + " ".join(f"{v:+.4f}" for v in ev1) + f" bits/sample (mean {np.mean(ev1):+.4f})")
        loop.log("   " + summary_line(loop))
        loop.log("   " + extra(loop))
        loop.save("fit.pt")
        log0(f"   variant {name}: {loop.step_n} steps; evaluation {np.mean(ev0):+.4f} -> {np.mean(ev1):+.4f} bits/sample; "
             f"saved {os.path.join(loop.out, 'fit.pt')}")


def cmd_train(a):
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    out = a.out
    os.makedirs(out, exist_ok=True)
    log = logger(os.path.join(out, "log.txt"))
    if a.rise:
        sc.ATT_TABLES = "runs/grown/modal/rise1ms"         # rung B's table: the takes less the risen modal sum
        sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))       # and the same 1 ms rise in the columns
    models, damp = r1.load_bank()
    if a.inner == "neighbour":                 # step 1b: each partial's inner pattern from the neighbouring key
        models = r6.neighbour_bank(models)
        log("   step 1b: the bank's inner structure from the neighbouring keys (stage2_rung6.neighbour_bank)")
    rp = rw.RowParams(dev)
    sources, th, extra = rung_setup(a.rung, models, damp, dev)
    rows_use = tuple(r for r in ("open", "contact", "halo") if r in a.rows.split(","))
    sg.ROWS_USE = rows_use
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    loop = Loop(sources, th, rp, models, dev, log, out, freeze=a.freeze, seg=(a.seg_lo, a.seg_hi), seed=a.seed,
                eta=a.eta, em_every=a.em_every, ref_every=a.ref_every, tol=a.tol, kcap=a.kcap)
    # the rows left out, and the generic pedal factor off: their numbers are not trained
    drop = rows_drop(rows_use, a.no_phi)
    loop.shared = [n for n in loop.shared if n not in drop]
    loop.meta = {"rung": a.rung, "rows_use": rows_use, "no_phi": bool(a.no_phi), "init_from": a.init_from,
                 "path_blocks": a.path_blocks, "inner": a.inner}
    PathStep.PER_REGISTER = {"register": True, "split": "split"}.get(a.path_blocks, False)
    loop.fit_em = not a.freeze                # the strike powers are per-key numbers: no EM when frozen
    if a.init_from:
        loop.load(a.init_from)
        loop.step_n, loop.hist = 0, []
        loop.rng = np.random.default_rng(a.seed + 1000)
    if a.no_phi:
        th.log_phi = torch.zeros_like(th.log_phi)
    if a.floor:
        # rung C's floor (decision, after the path checks): the path fixed at the planted register means and the
        # per-key numbers at the truth (zero offsets), frozen; the rest trained warm from the fit
        import stage2_reads as R_
        th.h = torch.as_tensor(R_.planted_register_means(), device=dev)
        for n in PER_KEY + ("pow_off",):
            setattr(th, n, torch.zeros_like(getattr(th, n)))
        loop.freeze = True
        loop.shared = [n for n in loop.shared if n not in PER_KEY]
        loop.fit_path, loop.fit_em = False, False
    log(f"== rung {a.rung}: {len(sources)} pieces, {loop.n_total / SR / 60:.1f} min; segments {a.seg_lo:.0f}-{a.seg_hi:.0f} s with a "
        f"{LEAD / SR:.2f} s lead; solve to {a.tol:.0e} (alarm at {a.kcap}); the per-key numbers {'frozen' if a.freeze else 'free'}; "
        f"the onset rise {'1 ms, rung B table' if a.rise else 'none'}; path step eta {a.eta}, blocks per {a.path_blocks}; EM every {a.em_every}, a reference "
        f"refreshed every {a.ref_every} steps; budget {a.minutes:.0f} min; rows {'+'.join(rows_use) or 'none'}; the generic "
        f"pedal factor {'off (phi = 1)' if a.no_phi else 'free'}" + (f"; warm from {a.init_from}" if a.init_from else "") +
        ("; THE FLOOR: the path at the planted, the per-key numbers at the truth, both fixed" if a.floor else "") + " ==")
    if a.init_from:
        for src in sources:
            loop.use(src)
            # twice: the first pass makes kappa's map, the second probes the blocks under the weights with it (one
            # pass probed them without kappa's term; on MAESTRO, kappa near e^-1, rung G's first run then hit the
            # 500-iteration limit at most steps)
            sg.refresh_reference(src, loop.th, models, rp, dev, want_E=True, want_blocks=False)
            sg.refresh_reference(src, loop.th, models, rp, dev, want_E=True, want_blocks=True)
        log("   " + summary_line(loop))
        log("   " + extra(loop))
    elif a.resume and os.path.exists(os.path.join(out, "ckpt.pt")):
        loop.load(os.path.join(out, "ckpt.pt"))
        log(f"   resumed at step {loop.step_n}")
        for src in sources:
            loop.use(src)
            sg.refresh_reference(src, loop.th, models, rp, dev, want_E=True, want_blocks=False)
            sg.refresh_reference(src, loop.th, models, rp, dev, want_E=True, want_blocks=True)
    else:
        t0 = time.perf_counter()
        loop.start()
        log(f"   start: {time.perf_counter() - t0:.0f} s; " + summary_line(loop))
        log("   " + extra(loop))
    evals = eval_windows(sources)
    ev0 = evaluate(loop, evals)
    log(f"   evaluation windows (25 s at 40 % of each piece): " + " ".join(f"{v:+.4f}" for v in ev0) + f" bits/sample (mean {np.mean(ev0):+.4f})")
    hist = train(loop, a.minutes, evals, stop_rel=a.stop_rel, stop_steps=a.stop_steps, eval_every=a.eval_every,
                 extra=extra, min_steps=a.min_steps)
    log("   " + summary_line(loop))
    log("   " + extra(loop))
    loop.save("fit.pt")
    save_refs(sources, os.path.join(out, "refs.pt"))
    log(f"   saved {os.path.join(out, 'fit.pt')} and the pieces' references as training left them ({os.path.join(out, 'refs.pt')})")


def save_refs(sources, path):
    torch.save({s.pid: {"E": s.E, "blocks": s.blocks} for s in sources}, path)


def load_refs(sources, path, log=None):
    """The pieces' references as a run left them (decision for the variants and the readings: a whole-piece refresh
    costs minutes per piece; they are at most a rotation of ref_every steps old)."""
    R = torch.load(path, weights_only=False)
    for s in sources:
        s.E, s.blocks = R[s.pid]["E"], R[s.pid]["blocks"]
    if log:
        log(f"   the references loaded from {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--rung", default="C")
    ap.add_argument("--out", default="runs/two_stage/rungC")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--seg_lo", type=float, default=20.0)
    ap.add_argument("--seg_hi", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eta", type=float, default=0.3)
    ap.add_argument("--em_every", type=int, default=40)
    ap.add_argument("--ref_every", type=int, default=150)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--kcap", type=int, default=200)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--rise", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop_rel", type=float, default=0.005)
    ap.add_argument("--stop_steps", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--min_steps", type=int, default=100)
    ap.add_argument("--rows", default="open,contact,halo")
    ap.add_argument("--no_phi", action="store_true")
    ap.add_argument("--init_from", default="")
    ap.add_argument("--variants", default="no_open,no_halo,no_phi")
    ap.add_argument("--path_blocks", default="joint")    # rung D tried "register": register 6 at +13.5 dB in 10 steps
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--inner", default="own")       # "neighbour": step 1b
    a = ap.parse_args()
    {"train": cmd_train, "variants": cmd_variants}[a.cmd](a)

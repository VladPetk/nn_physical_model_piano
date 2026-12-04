"""Fitting and growing a key's modal bank by the teacher-forced likelihood (docs/grown_synth.md, steps 1-2).

A ``KeyModel`` holds one key's modes (frequency, decay rate, cluster = which partial a mode belongs to) and the
schedule's settings; ``Clip`` is one strike. The loss is the Gaussian prediction-error likelihood with the scale
profiled per frame, in bits per sample over the clip's noise floor (``grown.bits_over_floor``). Frequencies and decays
are fitted by L-BFGS with the gain schedule (the design values, the burst variances, the floor) frozen per stage.
"""

import copy
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from . import grown

SR = grown.SR
FRAME = 8        # schedule frame, samples
LF = 64          # loss frame, samples
# time bins of the attack's noise profile, ms from 1 ms before the note-on
ATTACK_EDGES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512], dtype=np.float64)


@dataclass
class Clip:
    y: np.ndarray
    on: int                 # the MIDI note-on, samples
    R: float                # noise floor variance
    vel: object = None
    take: int = 0
    info: dict = field(default_factory=dict)


@dataclass
class KeyModel:
    f: np.ndarray           # [K] Hz
    rate: np.ndarray        # [K] 1/s
    cluster: np.ndarray     # [K] partial id
    Q: dict                 # vel -> [K] burst variance (variance of a mode's real part after the strike)
    lead_ms: float = 0.5    # the burst window opens this long before the MIDI note-on
    len_ms: float = 4.0     # and lasts this long
    periods: float = 4.0    # the key's modes stay coupled for this many periods of the lowest mode (at least the window)
    max_cpl_ms: float = 40.0  # and at most this long (the cost grows with the square of the modes coupled)
    C0: dict = None         # cluster -> complex [m, m]: the covariance of the cluster's amplitudes at the strike
    gv: dict = None         # vel -> {cluster: scale of C0 at that velocity}
    attack: dict = None     # vel -> [len(ATTACK_EDGES) - 1]: the non-modal attack's variance over the noise floor, per
                            # time bin after the note-on (times the floor R)

    @property
    def K(self):
        return len(self.f)

    def copy(self):
        return copy.deepcopy(self)

    def _g(self, vel):
        if vel in self.gv:
            return self.gv[vel]
        vs = sorted(v for v in self.gv if v is not None)
        return {c: float(np.exp(np.interp(vel, vs, [np.log(self.gv[v][c]) for v in vs]))) for c in self.C0}

    def cx_for(self, vel):
        """The strike's covariance per cluster at this velocity (None without a fitted prior)."""
        if self.C0 is None:
            return None
        g = self._g(vel)
        return {c: g[c] * C for c, C in self.C0.items()}

    def q_for(self, vel):
        if self.C0 is not None:
            g = self._g(vel)
            q = np.zeros(self.K)
            for c, C in self.C0.items():
                q[self.cluster == c] = g[c] * np.diag(C).real / 2
            return q
        if vel in self.Q:
            return self.Q[vel]
        vs = sorted(v for v in self.Q if v is not None)
        if not vs:
            return next(iter(self.Q.values()))
        lq = np.stack([np.log(self.Q[v]) for v in vs])
        return np.exp(np.array([np.interp(vel, vs, lq[:, k]) for k in range(self.K)]))

    def schedule(self, clip):
        NF = len(clip.y) // FRAME + 1
        w = grown.burst_window(NF, FRAME, [clip.on], self.lead_ms, self.len_ms)
        cpl = None
        if self.periods > 0:
            cpl = grown.strike_coupling(NF, FRAME, [clip.on], float(np.min(self.f)), self.periods, self.lead_ms, self.len_ms,
                                        max_ms=max(self.max_cpl_ms, self.len_ms))
        return w, cpl

    def attack_for(self, vel):
        if self.attack is None:
            return None
        if vel in self.attack:
            return self.attack[vel]
        vs = sorted(v for v in self.attack if v is not None)
        la = np.stack([np.log(self.attack[v] + 1e-6) for v in vs])
        return np.exp(np.array([np.interp(vel, vs, la[:, k]) for k in range(la.shape[1])]))

    def noise_frames(self, clip):
        """[NF] the measurement noise variance per frame: the floor plus the strike's attack profile (None: flat)."""
        a = self.attack_for(clip.vel)
        if a is None:
            return None
        NF = len(clip.y) // FRAME + 1
        t = ((np.arange(NF) + 0.5) * FRAME - clip.on) / SR * 1e3 + 1.0          # ms from 1 ms before the note-on
        i = np.searchsorted(ATTACK_EDGES, t, side="right") - 1
        ok = (t >= 0) & (i < len(a))
        return clip.R * (1.0 + np.where(ok, a[np.clip(i, 0, len(a) - 1)], 0.0))

    def bank(self, clip, bw, f=None, rate=None, sched=None):
        """The clip's filter at floor bandwidth bw; f, rate: state values other than the design (self.f, self.rate)."""
        w, cpl = sched if sched is not None else self.schedule(clip)
        return grown.Bank(self.f if f is None else f, self.rate if rate is None else rate, self.q_for(clip.vel),
                          grown.floor_q(bw, self.rate, clip.R), w, clip.R, cluster=self.cluster, f_d=self.f,
                          rate_d=self.rate, cpl=cpl, frame=FRAME, xc=None if self.C0 is None else self.cluster,
                          CX=self.cx_for(clip.vel), Rf=self.noise_frames(clip))

    def add_mode(self, f, rate, cluster, q_ratio=0.25, like=None):
        """Append a mode; its burst variance is q_ratio times mode ``like``'s (or the median's)."""
        self.C0 = self.gv = None
        for v in self.Q:
            ref = self.Q[v][like] if like is not None else np.median(self.Q[v])
            self.Q[v] = np.append(self.Q[v], q_ratio * ref)
        self.f = np.append(self.f, f)
        self.rate = np.append(self.rate, rate)
        self.cluster = np.append(self.cluster, cluster)
        return self.K - 1

    def drop_modes(self, idx):
        self.C0 = self.gv = None
        keep = np.setdiff1d(np.arange(self.K), idx)
        self.f, self.rate, self.cluster = self.f[keep], self.rate[keep], self.cluster[keep]
        self.Q = {v: q[keep] for v, q in self.Q.items()}


def innovations(model, clips, bw):
    return grown.pmap(lambda c: model.bank(c, bw).run(c.y), clips)


WINDOWS = ((0.0, 0.02), (0.02, 0.1), (0.1, 0.5), (0.5, 3.0))


def bits(model, clips, bw, per_clip=False, es=None):
    """Bits per sample over the floor: the mean over the clips' frames (or per clip)."""
    es = innovations(model, clips, bw) if es is None else es
    b = np.array([grown.bits_over_floor(e, c.R, LF) for e, c in zip(es, clips)])
    return b if per_clip else float(b.mean())


def band_bits(model, clips, bw, per_clip=False, es=None, t0=None):
    """The band-wise likelihood (grown.band_loss) in bits per term over the white floor; t0: from this long after the
    note-on only."""
    es = innovations(model, clips, bw) if es is None else es
    out = []
    for e, c in zip(es, clips):
        a = 0 if t0 is None else c.on + int(t0 * SR)
        L, _, n = grown.band_loss(e[a:], c.R, want_grad=False)
        out.append(L / n / np.log(2.0))
    out = np.array(out)
    return out if per_clip else float(out.mean())


def bits_by_window(model, clips, bw, es=None, windows=WINDOWS):
    """Mean bits over the floor in windows after the note-on, and before it."""
    es = innovations(model, clips, bw) if es is None else es
    out = []
    for a, b in windows:
        out.append(float(np.mean([grown.bits_over_floor(e, c.R, LF, c.on + int(a * SR), min(len(e), c.on + int(b * SR)))
                                  for e, c in zip(es, clips) if c.on + int(a * SR) + LF < len(e)])))
    pre = float(np.mean([grown.bits_over_floor(e, c.R, LF, 0, c.on - int(0.02 * SR)) for e, c in zip(es, clips)
                         if c.on - int(0.02 * SR) > LF]))
    return out, pre


def update_Q(model, clips, bw, after_ms=10.0, floor=1.0):
    """Set each mode's burst variance, per velocity, from the states the filter reaches after the strike:
    mean |s|^2 / 2 over that velocity's clips, at after_ms after the coupled phase; at least floor * R."""
    def one(c):
        w, cpl = model.schedule(c)
        n_c = int(cpl.sum()) * FRAME if cpl is not None else int(model.len_ms * 1e-3 * SR)
        t = min(len(c.y) - 1, int(c.on - model.lead_ms * 1e-3 * SR + n_c + after_ms * 1e-3 * SR))
        _, ex = model.bank(c, bw, sched=(w, cpl)).run(c.y, snap_t=[t])
        return np.abs(ex["states"][0]) ** 2 / 2

    P = grown.pmap(one, clips)
    model.C0 = model.gv = None
    for v in sorted({c.vel for c in clips}, key=lambda x: (x is None, x)):
        sel = [p for p, c in zip(P, clips) if c.vel == v]
        Rm = float(np.mean([c.R for c in clips if c.vel == v]))
        model.Q[v] = np.maximum(np.mean(sel, 0), floor * Rm)
    for v in [v for v in model.Q if v not in {c.vel for c in clips}]:
        del model.Q[v]


def fit_stage(model, clips, bw, maxiter=80, f_range=None, fit_rate=True, free=None, log=None, loss="bands",
              polish=0, step0=0.1, f_bounds=None):
    """Fit f (and the decay rates) at floor bandwidth bw, the gain schedule frozen at the model's current values.
    loss: "bands" (grown.band_loss) or "white" (the frame-profiled white likelihood). The optimiser is iRprop- (a step
    per parameter, driven by the gradient's sign: the modes barely interact, and their gradients differ by orders of
    magnitude), then ``polish`` L-BFGS iterations. f_range: how far a frequency may move in this stage (Hz; default
    2 bw, at least 0.5). free: a mask of the modes to fit (default all). Returns the fitted model (a copy) and the
    loss history (bits per term)."""
    m = model.copy()
    K = m.K
    f0, r0 = m.f.copy(), m.rate.copy()
    sf, sr_ = max(bw / 4.0, 0.02), 0.3
    f_range = max(2.0 * bw, 0.5) if f_range is None else f_range
    free = np.ones(K, bool) if free is None else np.asarray(free, bool)
    n = int(free.sum())
    sched = [m.schedule(c) for c in clips]
    hist = []

    def unpack(x):
        f = f0.copy()
        f[free] += sf * x[:n]
        rate = r0.copy()
        if fit_rate:
            rate[free] *= np.exp(sr_ * x[n:])
        return f, rate

    def fg(x):
        f, rate = unpack(x)

        def one(i):
            c = clips[i]
            b = m.bank(c, bw, f, rate, sched[i])
            e = b.run(c.y)
            if loss == "bands":
                L, de, cnt = grown.band_loss(e, c.R)
            else:
                L, de, cnt = grown.frame_loss(e, LF)
                L -= 0.5 * np.log(c.R) * cnt
            gf, gr, _ = b.grad(c.y, de)
            return L, gf, gr, cnt

        res = grown.pmap(one, list(range(len(clips))))
        tot = sum(r[3] for r in res) * np.log(2.0)
        L = sum(r[0] for r in res) / tot
        g = sum(r[1] for r in res)[free] * sf / tot
        if fit_rate:
            g = np.concatenate([g, (sum(r[2] for r in res) * rate)[free] * sr_ / tot])
        if not np.isfinite(L) or not np.all(np.isfinite(g)):
            L, g = 1e6, np.zeros_like(g)
        hist.append(L)
        return L, g

    lo = np.full(n, -f_range / sf)
    hi = np.full(n, f_range / sf)
    if f_bounds is not None:                 # absolute limits (Hz) on top of the stage's range
        lo = np.minimum(np.maximum(lo, (f_bounds[0][free] - f0[free]) / sf), 0.0)
        hi = np.maximum(np.minimum(hi, (f_bounds[1][free] - f0[free]) / sf), 0.0)
    if fit_rate:
        lr = np.log(np.clip(r0[free], 1e-3, None))
        lo = np.concatenate([lo, (np.log(0.05) - lr) / sr_])
        hi = np.concatenate([hi, (np.log(400.0) - lr) / sr_])
    x = np.zeros(len(lo))
    step = np.full(len(lo), step0)
    step_max = np.concatenate([np.full(n, 1.0), np.full(len(lo) - n, 1.0)])
    L, g = fg(x)
    best = (L, x.copy())
    gp = np.zeros_like(g)
    for it in range(maxiter):
        sgn = g * gp
        step = np.where(sgn > 0, np.minimum(step * 1.3, step_max), np.where(sgn < 0, np.maximum(step * 0.5, 1e-7), step))
        g_eff = np.where(sgn < 0, 0.0, g)
        x = np.clip(x - np.sign(g_eff) * step, lo, hi)
        gp = g_eff
        L, g = fg(x)
        if L < best[0]:
            best = (L, x.copy())
        if it > 12 and step.max() < 1e-4:
            break
    x = best[1]
    msg = f"{len(hist)} evaluations"
    if polish:
        res = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                       options={"maxiter": polish, "maxfun": int(polish * 1.5), "ftol": 1e-10, "gtol": 1e-8, "maxcor": 20})
        if res.fun < best[0]:
            best = (res.fun, res.x.copy())
        x = best[1]
        msg += f", polished to {res.fun:.4f}"
    m.f, m.rate = unpack(x)
    if log:
        log(f"      stage floor {bw:6.1f} Hz ({loss}): {hist[0]:.4f} -> {best[0]:.4f} bits ({msg})")
    return m, hist


def fit(model, clips, stages=(100.0, 30.0, 10.0, 3.0, 1.0), maxiter=80, log=None, rounds=1, q_bw=None, loss="bands",
        polish_last=40, f_range=None, max_dev=None):
    """The staged fit: the floor bandwidth lowered step by step; the burst variances reset from the reached states
    before each stage; each stage repeated ``rounds`` times (the design values refreshed in between)."""
    m = model.copy()
    fb = None if max_dev is None else (m.f - max_dev, m.f + max_dev)   # max_dev: how far a mode may leave its seed
    for i, bw in enumerate(stages):
        for _ in range(rounds):
            update_Q(m, clips, bw if q_bw is None else q_bw)
            m, _ = fit_stage(m, clips, bw, maxiter=maxiter, log=log, loss=loss,
                             polish=polish_last if i == len(stages) - 1 else 0,
                             f_range=None if f_range is None else min(f_range, max(2.0 * bw, 0.5)), f_bounds=fb)
    update_Q(m, clips, stages[-1] if q_bw is None else q_bw)
    return m


def innovation_spectrum(model, clips, bw, t0=0.1, t1=None, nfft=None, es=None):
    """The innovations' mean periodogram after the strike (Hann window from t0 s after the note-on), in units of the
    white floor's expectation (1 = the noise). Returns freqs, S."""
    es = innovations(model, clips, bw) if es is None else es
    n = min(len(e) - (c.on + int(t0 * SR)) for e, c in zip(es, clips))
    if t1 is not None:
        n = min(n, int((t1 - t0) * SR))
    nfft = nfft or int(2 ** np.ceil(np.log2(n * 4)))
    win = np.hanning(n)
    S = 0.0
    for e, c in zip(es, clips):
        a = c.on + int(t0 * SR)
        S = S + np.abs(np.fft.rfft(e[a:a + n] * win, nfft)) ** 2 / (c.R * np.sum(win ** 2))
    return np.fft.rfftfreq(nfft, 1 / SR), S / len(clips)


def propose(model, clips, bw, near_hz=4.0, thresh_db=10.0, far_thresh_db=13.0, es=None, max_new=None, f_lo=20.0,
            f_hi=11800.0):
    """Peaks left in the innovation's spectrum. Returns a list of (frequency, cluster or None, peak dB over the floor):
    the strongest peak within near_hz of each cluster's modes (a companion), and peaks elsewhere (a new partial)."""
    fr, S = innovation_spectrum(model, clips, bw, es=es)
    df = fr[1] - fr[0]
    out = []
    taken = np.zeros(len(fr), bool)
    for cl in np.unique(model.cluster):
        fm = model.f[model.cluster == cl]
        sel = (fr > fm.min() - near_hz) & (fr < fm.max() + near_hz)
        taken |= sel
        if not sel.any():
            continue
        i = np.nonzero(sel)[0][np.argmax(S[sel])]
        db = 10 * np.log10(S[i])
        if db > thresh_db:
            out.append((float(fr[i]), int(cl), float(db)))
    # elsewhere: local maxima above the threshold, strongest first, at least 2 near_hz apart
    Sf = np.where(taken | (fr < f_lo) | (fr > f_hi), 0.0, S)
    far = []
    w = max(1, int(round(2 * near_hz / df)))
    while True:
        i = int(np.argmax(Sf))
        db = 10 * np.log10(Sf[i] + 1e-30)
        if db < far_thresh_db or (max_new is not None and len(far) >= max_new):
            break
        far.append((float(fr[i]), None, float(db)))
        Sf[max(0, i - w):i + w + 1] = 0.0
    return out + far


def grow(model, train, bw, proposals, held=None, maxiter=80, log=None, refit=True):
    """Add a mode per proposal (a companion in its cluster, or a new cluster), refit everything at floor bw."""
    m = model.copy()
    new = []
    for f, cl, db in proposals:
        if cl is None:
            cl_new = int(m.cluster.max()) + 1
            k = m.add_mode(f, float(np.median(m.rate)), cl_new, q_ratio=1.0)
        else:
            mates = np.nonzero(m.cluster == cl)[0]
            near = mates[np.argmin(np.abs(m.f[mates] - f))]
            if abs(m.f[near] - f) < 0.08:       # the peak sits on the mode itself: start beside it
                f = m.f[near] + 0.25
            k = m.add_mode(f, float(m.rate[near]), cl, q_ratio=0.25, like=near)
        new.append(k)
    if refit:
        update_Q(m, train, bw)
        m, _ = fit_stage(m, train, bw, maxiter=maxiter, f_range=3.0, log=log)
        update_Q(m, train, bw)
        m, _ = fit_stage(m, train, bw, maxiter=maxiter, f_range=3.0, log=log, polish=40)
        update_Q(m, train, bw)
    return m, new


def leave_one_out(model, clips, bw, modes):
    """How much each of ``modes`` earns on ``clips``: bits without it minus bits with it (no refit), per clip.
    Returns {mode: (mean, standard error)}."""
    base = bits(model, clips, bw, per_clip=True)
    out = {}
    for k in modes:
        m = model.copy()
        m.drop_modes([k])
        d = bits(m, clips, bw, per_clip=True) - base
        out[k] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"))
    return out


def save_model(path, m, **extra):
    vels = list(m.Q)
    kw = {}
    if m.C0 is not None:
        cl = sorted(m.C0)
        mm = max(len(m.C0[c]) for c in cl)
        C = np.zeros((len(cl), mm, mm), complex)
        for i, c in enumerate(cl):
            C[i, :len(m.C0[c]), :len(m.C0[c])] = m.C0[c]
        gvv = sorted(m.gv, key=lambda v: (v is None, v))
        kw = {"C0": C, "C0_cl": np.array(cl), "gv": np.array([[m.gv[v][c] for c in cl] for v in gvv]),
              "gv_vels": np.array([-1 if v is None else v for v in gvv])}
    if m.attack is not None:
        av = sorted(m.attack, key=lambda v: (v is None, v))
        kw.update(attack=np.stack([m.attack[v] for v in av]), attack_vels=np.array([-1 if v is None else v for v in av]))
    np.savez(path, f=m.f, rate=m.rate, cluster=m.cluster, Q=np.stack([m.Q[v] for v in vels]),
             vels=np.array([-1 if v is None else v for v in vels]),
             sched=np.array([m.lead_ms, m.len_ms, m.periods, m.max_cpl_ms]), **kw, **extra)


def load_model(path):
    z = np.load(path)
    vels = [None if v < 0 else int(v) for v in z["vels"]]
    m = KeyModel(z["f"].copy(), z["rate"].copy(), z["cluster"].copy(), {v: q.copy() for v, q in zip(vels, z["Q"])},
                 *[float(v) for v in z["sched"]])
    if "C0" in z:
        cl = [int(c) for c in z["C0_cl"]]
        m.C0 = {c: z["C0"][i][:int(np.sum(m.cluster == c)), :int(np.sum(m.cluster == c))].copy() for i, c in enumerate(cl)}
        m.gv = {(None if v < 0 else int(v)): {c: float(z["gv"][j, i]) for i, c in enumerate(cl)} for j, v in enumerate(z["gv_vels"])}
    if "attack" in z:
        m.attack = {(None if v < 0 else int(v)): a.copy() for v, a in zip(z["attack_vels"], z["attack"])}
    return m


def render(model, clip, bw, burst_ms, rng, e=None, lead_ms=2.0, level="true"):
    """The free run from a mixed innovation: the clip's own innovation from lead_ms before the note-on for burst_ms,
    white noise elsewhere (burst_ms 0: white everywhere; None: the exact innovation everywhere, which returns the
    clip). level "true": the white noise has the innovation's own per-frame level; "model": the level the filter
    predicts (sqrt F_t), i.e. the model's own sample given the burst."""
    b = model.bank(clip, bw)
    if level == "model":
        e, ex = b.run(clip.y, want_F=True)
        lvl = np.sqrt(ex["F"])
    else:
        e = b.run(clip.y) if e is None else e
    if burst_ms is None:
        return b.run(e, freerun=True)
    if level != "model":
        n = len(e) // LF
        lvl = np.sqrt(np.repeat(np.mean(e[:n * LF].reshape(n, LF) ** 2, 1), LF))
        lvl = np.concatenate([lvl, np.full(len(e) - len(lvl), lvl[-1])])
    mix = rng.normal(size=len(e)) * lvl
    a = int(clip.on - lead_ms * 1e-3 * SR)
    z = a + int((burst_ms + lead_ms) * 1e-3 * SR) if burst_ms > 0 else a
    if burst_ms > 0:
        k = min(48, (z - a) // 2)                      # 2 ms cross-fade out of the exact burst
        g = np.ones(z - a)
        g[-k:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
        mix[a:z] = g * e[a:z] + np.sqrt(1 - g ** 2) * mix[a:z]
    return b.run(mix, freerun=True)


# ---- the search step: several modes per partial at once, from the strikes' shared signal subspace ----

def _spectra(clips):
    return [np.fft.fft(c.y) for c in clips]


def _baseband(X, n, fc, half, t_a, t_b, taper=0.25):
    """The band fc +- half of a clip (its FFT X, length n) as a complex baseband signal sampled at 2 half, with a
    Gaussian taper (sigma = taper * half). Returns (z over t_a..t_b seconds of the clip, its sample rate, the
    frequency the band is centred on). z is the complex amplitude: the signal there is Re(z e^{i 2 pi f t})."""
    df = SR / n
    k0 = int(round(fc / df))
    B = int(round(half / df))
    k = np.arange(-B, B)
    tap = np.exp(-0.5 * (k * df / (half * taper)) ** 2)
    z = np.fft.ifft(np.fft.ifftshift(X[(k0 + k) % n] * tap)) * (2 * B / n) * 2
    fs = 2 * B * df
    return z[int(t_a * fs):int(t_b * fs)], fs, k0 * df


def esprit_modes(Xa, Xb, n, on, fc, half, max_modes=8, t0=0.06, t1=None, min_gain_db=0.5, max_off=None,
                 max_rate=80.0, first_db=-0.3):
    """The damped modes near fc that the strikes share. Xa: the FFTs of the strikes the signal subspace is taken from
    (their Hankel matrices side by side); Xb: of the strikes that choose the number of modes (one more mode must
    lower their least-squares residual by min_gain_db). Returns (frequencies Hz, decay rates 1/s, residual dB per
    order tried)."""
    t_end = n / SR - 0.05 if t1 is None else on / SR + t1
    za = [_baseband(X, n, fc, half, on / SR + t0, t_end) for X in Xa]
    zb = [_baseband(X, n, fc, half, on / SR + t0, t_end)[0] for X in Xb]
    fs, f_c = za[0][1], za[0][2]
    za = [z[0] for z in za]
    N = min(len(z) for z in za + zb)
    L = N // 3
    C = 0.0
    for z in za:
        H = np.lib.stride_tricks.sliding_window_view(z[:N], L)         # [N - L + 1, L]
        C = C + H @ H.conj().T
    w, U = np.linalg.eigh(C)
    U = U[:, ::-1]
    max_off = half * 0.6 if max_off is None else max_off
    best, hist = None, []
    tot = sum(np.sum(np.abs(z[:N]) ** 2) for z in zb)
    prev = 0.0
    for M in range(1, max_modes + 1):
        Us = U[:, :M]
        lam = np.linalg.eigvals(np.linalg.lstsq(Us[:-1], Us[1:], rcond=None)[0])
        off = np.angle(lam) * fs / (2 * np.pi)
        rate = -np.log(np.abs(lam) + 1e-300) * fs
        ok = (np.abs(off) < max_off) & (rate > -0.05) & (rate < max_rate)
        if not ok.all():
            hist.append(float("nan"))
            continue
        rate = np.clip(rate, 0.05, None)
        V = np.exp(np.outer(np.arange(N), (-rate + 2j * np.pi * off) / fs))
        res = sum(np.sum(np.abs(z[:N] - V @ np.linalg.lstsq(V, z[:N], rcond=None)[0]) ** 2) for z in zb)
        db = 10 * np.log10(res / tot)
        hist.append(float(db))
        if best is None:
            if db > first_db:               # nothing there
                break
            best = (f_c + off, rate)
            prev = db
        elif db < prev - min_gain_db:
            best = (f_c + off, rate)
            prev = db
        elif len([h for h in hist[-2:] if np.isfinite(h) and h >= prev - min_gain_db]) >= 2:
            break                            # two orders in a row brought nothing
    if best is None:
        return None, None, hist
    return best[0], best[1], hist


def regrow(model, train, bw, max_modes=8, tol=6.0, log=None, val_take=2, maxiter=40, half=None, refit=False,
           f_trust=0.05):
    """Re-seed every partial from the strikes' shared subspace: the modes are clustered by frequency (chains within
    tol Hz), each cluster is replaced by the damped modes found near it (esprit_modes; the take ``val_take`` of each
    velocity chooses how many). Clusters where the search finds nothing keep their modes. refit: a likelihood polish
    at floor bw within +-f_trust Hz (the gains are frozen during a stage, and close modes' gains do not survive
    larger moves). Returns the model and the modes per partial."""
    m = model.copy()
    m.cluster = grown.cluster_by_frequency(m.f, tol)
    qm = np.mean(np.stack(list(m.Q.values())), 0)
    A = [c for c in train if c.take != val_take]
    B = [c for c in train if c.take == val_take]
    if not B:
        A, B = train[::2], train[1::2]
    n = len(train[0].y)
    Xa, Xb = _spectra(A), _spectra(B)
    cents = []
    for cl in np.unique(m.cluster):
        k = np.nonzero(m.cluster == cl)[0]
        cents.append((float(np.sum(m.f[k] * qm[k]) / np.sum(qm[k])), k))
    cents.sort(key=lambda t: t[0])
    fcs = np.array([c[0] for c in cents])
    f_new, r_new, c_new, counts = [], [], [], []
    for i, (fc, k) in enumerate(cents):
        gap = np.min(np.abs(np.delete(fcs, i) - fc)) if len(fcs) > 1 else 100.0
        h = min(25.0, 0.45 * gap) if half is None else half
        f, r, hist = esprit_modes(Xa, Xb, n, train[0].on, fc, h, max_modes=max_modes)
        if f is None:
            f, r = m.f[k], m.rate[k]
            counts.append(0)
        else:
            counts.append(len(f))
        f_new += list(f)
        r_new += list(r)
        c_new += [i] * len(f)
    g = KeyModel(np.array(f_new), np.array(r_new), np.array(c_new), {v: np.full(len(f_new), float(np.median(q))) for v, q in m.Q.items()},
                 m.lead_ms, m.len_ms, m.periods, m.max_cpl_ms)
    update_Q(g, train, bw)
    if log:
        log(f"      search step: {len(cents)} partials -> {g.K} modes (found per partial: " + " ".join(
            f"{c}: {int(np.sum(np.array(counts) == c))}" for c in sorted(set(counts))) + "; 0 = kept as it was)")
    if refit:
        fb = (g.f - f_trust, g.f + f_trust)
        for _ in range(2):
            g, _ = fit_stage(g, train, bw, maxiter=maxiter, f_range=f_trust, log=log, f_bounds=fb, step0=0.02)
            update_Q(g, train, bw)
    return g, counts


def cluster_prior(model, train, iters=40, taper=0.4, log=None, prune_db=None):
    """The strike's prior, fitted by EM in each partial's band: the covariance C0 of the cluster's complex amplitudes
    at the strike (shared by the strikes, scaled per velocity by the band's power), from the strikes' basebands and
    the model's modes: z_i(t) = sum_j a_ij exp((-rate_j + 2 pi i (f_j - fc)) t) + noise, a_i ~ CN(0, g_v C0).
    Sets model.C0, model.gv (and model.Q to match). Returns per cluster: the share of C0's largest eigenvalue (1: the
    strikes share one pattern of amplitudes and phases; 1/m: none), the fit's residual (dB re the band's power), and
    the cluster's power."""
    m = model
    n = len(train[0].y)
    on = train[0].on
    Rs = np.array([c.R for c in train])                             # the floor may differ between strikes
    Xs = _spectra(train)
    vels = sorted({c.vel for c in train}, key=lambda v: (v is None, v))
    cl_ids = list(np.unique(m.cluster))
    fcs = np.array([float(np.mean(m.f[m.cluster == c])) for c in cl_ids])
    C0, gv, info = {}, {v: {} for v in vels}, []
    for ci, c in enumerate(cl_ids):
        k = np.nonzero(m.cluster == c)[0]
        fc = fcs[ci]
        gap = np.min(np.abs(np.delete(fcs, ci) - fc)) if len(fcs) > 1 else 100.0
        half = max(min(25.0, 0.45 * gap), 1.5 * (np.ptp(m.f[k]) + 1.0))
        sig_t = 1.0 / (2 * np.pi * half * taper)
        t_a = on / SR + max(0.03, 3.0 * sig_t)
        zs = [_baseband(X, n, fc, half, t_a, n / SR - 0.05, taper) for X in Xs]
        fs, f0c = zs[0][1], zs[0][2]
        zs = [z[0] for z in zs]
        N = min(len(z) for z in zs)
        t = int(t_a * fs) / fs + np.arange(N) / fs - on / SR
        off = m.f[k] - f0c
        V = np.exp(-0.5 * (off / (half * taper)) ** 2)[None] * np.exp(np.outer(t, -m.rate[k] + 2j * np.pi * off))
        s2s = 8.0 * Rs * half / SR                                  # the band's noise, per independent sample
        df = SR / n
        kk = np.arange(-int(round(half / df)), int(round(half / df)))
        npw = 4.0 * Rs * np.sum(np.exp(-0.5 * (kk * df / (half * taper)) ** 2) ** 2) / n
        noise_pw = float(np.mean(npw))
        G = V.conj().T @ V
        bs = [V.conj().T @ z[:N] for z in zs]
        pw = np.array([np.mean(np.abs(z[:N]) ** 2) for z in zs])
        pv = {v: max(float(np.mean([p for p, cc in zip(pw, train) if cc.vel == v])) - noise_pw, 0.02 * noise_pw) for v in vels}
        gm = float(np.exp(np.mean([np.log(pv[v]) for v in vels])))
        g_i = np.array([pv[cc.vel] / gm for cc in train])
        mm = len(k)
        C = np.eye(mm, dtype=complex) * gm / mm
        I = np.eye(mm)
        for _ in range(iters):
            S = np.zeros((mm, mm), complex)
            for b, g, s2 in zip(bs, g_i, s2s):
                A = g * C
                Sig = np.linalg.solve(I + A @ G / s2, A)
                a = Sig @ b / s2
                S += (np.outer(a, a.conj()) + Sig) / g
            C = S / len(bs)
            C = (C + C.conj().T) / 2
        res = 0.0
        for z, b, g, s2 in zip(zs, bs, g_i, s2s):
            A = g * C
            a = np.linalg.solve(I + A @ G / s2, A) @ b / s2
            res += np.sum(np.abs(z[:N] - V @ a) ** 2)
        ev = np.linalg.eigvalsh(C)
        C0[c] = C
        for v in vels:
            gv[v][c] = pv[v] / gm
        info.append({"cluster": int(c), "f": fc, "modes": mm, "share1": float(ev[-1] / max(ev.sum(), 1e-300)),
                     "res_db": float(10 * np.log10(res / np.sum(pw * N))), "noise_db": float(10 * np.log10(noise_pw * len(pw) / np.sum(pw))),
                     "power_db": float(10 * np.log10(gm / 2))})
    m.C0, m.gv = C0, gv
    m.Q = {v: m.q_for(v) for v in vels}
    if log:
        multi = [d for d in info if d["modes"] > 1]
        wts = np.array([10 ** (d["power_db"] / 10) for d in multi]) if multi else np.array([])
        if multi:
            log(f"      the strike's prior by EM: {len(info)} clusters, {len(multi)} with several modes; the largest eigenvalue's share of "
                f"their covariance: median {np.median([d['share1'] for d in multi]):.2f}, power-weighted {np.sum(wts * [d['share1'] for d in multi]) / wts.sum():.2f}; "
                f"fit residual re the band, median {np.median([d['res_db'] for d in info]):.1f} dB (the noise there {np.median([d['noise_db'] for d in info]):.1f} dB)")
    return info


def attack_profile(model, train, bw, iters=3, log=None):
    """The non-modal attack as noise the schedule knows about: per velocity and time bin after the note-on
    (ATTACK_EDGES), the innovation's power beyond what the filter predicts, in units of the floor. Fixed point:
    profile = mean e^2 - (F - R_t), at least 0; the gains then change, so a few rounds. Sets model.attack."""
    m = model
    vels = sorted({c.vel for c in train}, key=lambda v: (v is None, v))
    nb = len(ATTACK_EDGES) - 1
    if m.attack is None:
        m.attack = {v: np.zeros(nb) for v in vels}
    for it in range(iters):
        def one(c):
            b = m.bank(c, bw)
            e, ex = b.run(c.y, want_F=True)
            Rt = m.noise_frames(c)
            Rt = np.repeat(Rt, FRAME)[:len(e)]
            a0 = c.on - int(1e-3 * SR)
            out = np.zeros(nb)
            for i in range(nb):
                s0, s1 = a0 + int(ATTACK_EDGES[i] * 1e-3 * SR), a0 + int(ATTACK_EDGES[i + 1] * 1e-3 * SR)
                out[i] = np.mean(e[s0:s1] ** 2 - (ex["F"][s0:s1] - Rt[s0:s1])) / c.R - 1.0
            return out
        prof = grown.pmap(one, train)
        new = {}
        for v in vels:
            new[v] = np.maximum(np.mean([p for p, c in zip(prof, train) if c.vel == v], 0), 0.0)
        m.attack = new
    if log:
        log("      the attack's noise profile (dB over the floor) by time bin (ms): " + " ".join(f"{int(a)}" for a in ATTACK_EDGES[1:]))
        for v in vels:
            log(f"         vel {v}: " + " ".join(f"{10 * np.log10(1 + x):.0f}" for x in m.attack[v]))
    return m.attack


def calibration(model, clips, bw, windows=WINDOWS):
    """Mean of e^2 / F (dB) in windows after the note-on: 0 when the filter predicts its innovation's level."""
    def one(c):
        e, ex = model.bank(c, bw).run(c.y, want_F=True)
        return [10 * np.log10(np.mean(e[c.on + int(a * SR):c.on + int(b * SR)] ** 2) / np.mean(ex["F"][c.on + int(a * SR):c.on + int(b * SR)]))
                for a, b in windows]
    return np.mean(grown.pmap(one, clips), 0)


# ---- the strike's amplitudes: what a free run needs set at the note-on ----

def strike_amps(model, clips, R=None, taper=0.4):
    """Each strike's complex mode amplitudes at its note-on, from the whole clip: per cluster, the posterior mean under
    the fitted prior (model.C0, model.gv) given the band's baseband, as in cluster_prior's last pass. The filter's
    state after a short burst does not have them: it splits a cluster's energy between its fast and slow modes by
    the prior until seconds of innovations have corrected it. Returns [len(clips), K] complex A with
    signal(tau) = sum_k Re(A_k exp((-rate_k + 2 pi i f_k) tau)), tau in seconds after the note-on. R: the noise
    variance that regularises the fit (default: each clip's own)."""
    m = model
    n = len(clips[0].y)
    on = clips[0].on
    assert all(c.on == on and len(c.y) == n for c in clips)
    Rs = np.array([c.R if R is None else R for c in clips])
    Xs = _spectra(clips)
    cl_ids = list(np.unique(m.cluster))
    fcs = np.array([float(np.mean(m.f[m.cluster == c])) for c in cl_ids])
    gs = [m._g(c.vel) for c in clips]
    A = np.zeros((len(clips), m.K), complex)
    for ci, c in enumerate(cl_ids):
        k = np.nonzero(m.cluster == c)[0]
        fc = fcs[ci]
        gap = np.min(np.abs(np.delete(fcs, ci) - fc)) if len(fcs) > 1 else 100.0
        half = max(min(25.0, 0.45 * gap), 1.5 * (np.ptp(m.f[k]) + 1.0))
        sig_t = 1.0 / (2 * np.pi * half * taper)
        t_a = on / SR + max(0.03, 3.0 * sig_t)
        zs = [_baseband(X, n, fc, half, t_a, n / SR - 0.05, taper) for X in Xs]
        fs, f0c = zs[0][1], zs[0][2]
        zs = [z[0] for z in zs]
        N = min(len(z) for z in zs)
        t = int(t_a * fs) / fs + np.arange(N) / fs - on / SR
        off = m.f[k] - f0c
        V = np.exp(-0.5 * (off / (half * taper)) ** 2)[None] * np.exp(np.outer(t, -m.rate[k] + 2j * np.pi * off))
        G = V.conj().T @ V
        I = np.eye(len(k))
        rot = np.exp(2j * np.pi * f0c * on / SR)
        for i, z in enumerate(zs):
            s2 = 8.0 * Rs[i] * half / SR
            P = gs[i][c] * m.C0[c]
            a = np.linalg.solve(I + P @ G / s2, P) @ (V.conj().T @ z[:N]) / s2
            A[i, k] = a * rot
    return A


def onset_rise(tau, n):
    """The onset rise: w(tau) = 0.5 (1 - cos(pi tau / n)) for 0 <= tau < n samples, 1 after; tau in samples from the
    sample where the modes start (w(0) = 0). n <= 0: 1 everywhere."""
    tau = np.asarray(tau, dtype=float)
    if n <= 0:
        return np.ones_like(tau)
    return np.where(tau < n, 0.5 * (1.0 - np.cos(np.pi * np.clip(tau, 0, n) / n)), 1.0)


def modal_render(model, A, T, on, end=None, damp=0.0, block=4096, rise=0.0):
    """sum_k Re(A_k exp((-rate_k + 2 pi i f_k) tau)) from sample ``on`` of a buffer of T samples; from ``end`` seconds
    after the note-on every mode decays ``damp`` 1/s faster (the damper). rise (s): the sum (so every mode alike) is
    multiplied by onset_rise(tau, round(rise * SR)), a raised-cosine ramp from 0 at sample ``on``; 0 (the default):
    no ramp, the modes switched on at one sample."""
    y = np.zeros(T)
    lam = (-model.rate + 2j * np.pi * model.f) / SR
    nr = int(round(rise * SR))
    for s in range(on, T, block):
        tau = np.arange(s, min(s + block, T)) - on
        seg = (np.exp(np.outer(tau, lam)) @ A).real
        if end is not None and damp > 0:
            seg *= np.exp(-damp * np.maximum(tau / SR - end, 0.0))
        if nr > 0 and tau[0] < nr:
            seg *= onset_rise(tau, nr)
        y[s:s + len(tau)] = seg
    return y

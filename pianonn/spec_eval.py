"""One evaluator of expected cell levels for music (2026-12-13): every cell's expected level from generated sources alone, used for training and for
judging. scripts/spec_eval_proto.py checks it against a slow reference (audio rendered and filtered by spec_loss.Engine) and profiles it.

The cells are spec_loss's: a look is a set of Gaussian band filters G(f) = exp(-(f - fc)^2 / (2 sf^2)) on positive frequencies, read every `hop`
samples from 0; a cell's level is |z|^2, z the filter's output of the audio y. In time the filter is K(u) = phi_s(u) exp(i 2 pi fc u), phi_s the
normal density of sd s = 1 / (2 pi sf); for y = Re x (x analytic) z = (K * x) / 2 (the image at negative frequencies left out).

The sources (Sources):
  (a) partials. A partial of a strike: up to M modes (f Hz, rate 1/s, complex amplitude a) under one complex gain curve g(tau), tau = t - onset,
      g = exp(l(tau) + i theta(tau)), l (nepers; dB at the interface) and theta (rad) straight between knots (times per partial), held after the
      last, 0 before the onset: x(t) = g(tau) sum_j a_j exp(lam_j tau), lam_j = -rate_j + 2 pi i f_j.
  (b) surfaces: noise with a variance per sample (as white noise of that variance) per frequency band and time knot, straight in time between knots.
Partials of one strike have fixed phases against each other: within a strike they add as complex numbers. Strikes meet at unknown phase: their
levels add. Surfaces add their levels.

The exact filter output of one mode. Between two knots the mode times the gain is one exponential, c exp(kappa (tau - tau_e)), kappa = lam + mu_e,
mu_e the gain's slope there (nepers / s + i rad / s). Its filter output is a sum over the stretches of

  S_e(tau) = int_{tau_e}^{tau_e+1} K(tau - s) c exp(kappa (s - tau_e)) ds,

and with beta = kappa - i wc, x = (edge - tau) per edge, z = (x - s^2 beta) / (s sqrt 2), w the Faddeeva function (w(z) = exp(-z^2) erfc(-i z)):
  decaying (Re kappa <= 0): S_e = F(tau_e) - F(tau_e+1), F(A) = v(A) exp(-i wc x) N(x), N(x) = int_0^inf phi(x + v) exp(beta v) dv
                              = exp(-x^2 / 2 s^2) w(i z) / 2,
  growing  (Re kappa > 0):  S_e = B(tau_e+1) - B(tau_e), B(A) = v(A) exp(-i wc x) Mb(x), Mb(x) = int_0^inf phi(x - v) exp(-beta v) dv
                              = exp(-x^2 / 2 s^2) w(-i z) / 2,
v(A) the stretch's exponential at the edge. Both are bounded by |v(A)|. Where w's argument falls in the lower half plane it is reflected
(w(q) = 2 exp(-q^2) - w(-q)); the reflected part is the "read": v(tau) exp(s^2 beta^2 / 2), the stretch's exponential at the cell times the
filter's response at the complex frequency. So exactly
  z_mode(tau) = sum_e [tau + s^2 Re kappa_e in [tau_e, tau_e+1)] read_e(tau) + sum over the edges near tau of the reflected-free parts,
and an edge's part is under exp(-x^2 / 2 s^2) / 2 of |v(A)|: edges further than EDGE_SD s from the cell are left out (a stated cut).

Use (runs/spec_eval/proto/log.txt has the checks and times):
    gr = Grid([spec_loss.Look(n) for n in ("quarter", "erb", "coarse")], T, dev); p = params(src, dev, grad=True)
    evl = Evaluator(gr, gr.floor(var_floor), N=12, fused=3)       # fused=0: the PyTorch definition (contributions), float64
    E = evl.levels(p)                                              # judging: every cell, no gradient
    pl = evl.plan(p); [mask, w, tiles = sample_tiles(gr, 0.2, seed); pl = restrict(pl, gr, tiles)]   # a training step on a share of the cells
    El = evl.levels_grad(p, pl); cost(El).backward()               # one forward, the kernel's analytic backward
    SurfaceOp(surface, gr).levels(var)                             # noise surfaces: one sparse product, made once per layout
The skip rule (plan()) is decided at every call from the current numbers: a (partial, filter) pair is followed while a bound of the partial's power
there is over `share` x the floor, and where its gain curve's jump and kinks can leak over it.
"""
import math
import os
from dataclasses import dataclass

import numpy as np
import torch

from . import grown

SR = grown.SR
F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128
LN10_20 = math.log(10) / 20
TWO_PI = 2 * math.pi
SQRT2 = math.sqrt(2.0)
SQRTPI = math.sqrt(math.pi)
TAG = ""                # the profile's prefix for the stages' names (backward() sets "bwd ")
PROF = None             # a dict: when set, stages are timed (the card synchronised around each) and their seconds added under their names
EDGE_SD = 4.0           # an edge's part is left out beyond this many s of its filter (exp(-8) / 2 of the edge's value: -76 dB; 6 and 4 read alike on the six windows)


class _T:
    """with _T("name"): ... adds the block's seconds to PROF["name"] (nothing when PROF is None)."""

    def __init__(self, name):
        self.name = TAG + name

    def __enter__(self):
        if PROF is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            import time
            self.t = time.perf_counter()

    def __exit__(self, *a):
        if PROF is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            import time
            PROF[self.name] = PROF.get(self.name, 0.0) + time.perf_counter() - self.t


# ---------------------------------------------------------------- the Faddeeva function

def _weideman(N):
    """Weideman's (1994) coefficients for w(z), Im z >= 0: w = 2 p(Z) / (L - i z)^2 + 1 / (sqrt(pi) (L - i z)), Z = (L + i z) / (L - i z)."""
    M = 2 * N
    M2 = 2 * M
    k = np.arange(-M + 1, M)
    L = math.sqrt(N / math.sqrt(2))
    theta = k * math.pi / M
    t = L * np.tan(theta / 2)
    f = np.exp(-t ** 2) * (L ** 2 + t ** 2)
    f = np.concatenate([[0.0], f])
    a = np.real(np.fft.fft(np.fft.fftshift(f))) / M2
    a = a[1:N + 1][::-1]
    return L, a


_WCO = {}


def faddeeva(z, N=24):
    """w(z) for Im z >= 0 (complex tensor; autograd through it). N terms of Weideman's rational series (N 24: about 1e-10 relative, checked against
    scipy.special.wofz in tests/test_spec_eval.py)."""
    if N not in _WCO:
        _WCO[N] = _weideman(N)
    L, a = _WCO[N]
    iz = 1j * z
    d = L - iz
    Z = (L + iz) / d
    p = torch.zeros_like(z) + float(a[0])
    for c in a[1:]:
        p = p * Z + float(c)
    return 2 * p / (d * d) + (1 / SQRTPI) / d


def faddeeva_any(z, N=24):
    """w(z) anywhere: reflected for Im z < 0 (w(z) = 2 exp(-z^2) - w(-z))."""
    up = z.imag >= 0
    q = torch.where(up, z, -z)
    w = faddeeva(q, N)
    return torch.where(up, w, 2 * torch.exp(-z * z) - w)


# ---------------------------------------------------------------- the sources

@dataclass
class Sources:
    """Partials (P of them, up to M modes, up to NK knots; padded modes have amplitude 0, padded knots repeat the last) and the strikes they belong to."""
    strike: np.ndarray      # [P] int
    on: np.ndarray          # [P] s (the window's time line; may be negative)
    f: np.ndarray           # [P, M] Hz
    rate: np.ndarray        # [P, M] 1/s
    amp: np.ndarray         # [P, M] complex
    nm: np.ndarray          # [P] modes used
    kt: np.ndarray          # [P, NK] s after the onset, non-decreasing, kt[:, 0] = 0
    kdb: np.ndarray         # [P, NK] dB
    krad: np.ndarray        # [P, NK] rad
    nk: np.ndarray          # [P] knots used
    key: np.ndarray         # [P] the key (for the record)
    pn: np.ndarray          # [P] the partial's number in its key
    strikes: list           # dicts: key, vel, on, end, again, soft

    @staticmethod
    def from_list(parts, strikes):
        P = len(parts)
        M = max(len(p["f"]) for p in parts)
        NK = max(len(p["kt"]) for p in parts)
        f, rate, nm = np.zeros((P, M)), np.ones((P, M)), np.zeros(P, int)
        amp = np.zeros((P, M), complex)
        kt, kdb, krad, nk = np.zeros((P, NK)), np.zeros((P, NK)), np.zeros((P, NK)), np.zeros(P, int)
        for i, p in enumerate(parts):
            m = len(p["f"])
            f[i, :m], rate[i, :m], amp[i, :m], nm[i] = p["f"], p["rate"], p["amp"], m
            f[i, m:] = p["f"][0]
            rate[i, m:] = p["rate"][0]
            n = len(p["kt"])
            kt[i, :n], kdb[i, :n], krad[i, :n], nk[i] = p["kt"], p["kdb"], p["krad"], n
            kt[i, n:], kdb[i, n:], krad[i, n:] = p["kt"][-1], p["kdb"][-1], p["krad"][-1]
        g = lambda k: np.array([p[k] for p in parts])
        return Sources(g("strike").astype(int), g("on").astype(float), f, rate, amp, nm, kt, kdb, krad, nk, g("key").astype(int), g("pn").astype(int), strikes)

    def sub(self, ix):
        """The partials ix (the strikes' list kept whole)."""
        return Sources(*(getattr(self, n)[ix] for n in ("strike", "on", "f", "rate", "amp", "nm", "kt", "kdb", "krad", "nk", "key", "pn")), self.strikes)

    def __len__(self):
        return len(self.strike)


@dataclass
class Surface:
    """Noise: a variance per sample `var` [nb, nt] in the bands edges [nb + 1] (Hz) at the times t [nt] (s), straight in time between, held outside."""
    edges: np.ndarray
    t: np.ndarray
    var: np.ndarray


# ---------------------------------------------------------------- the cells

class Grid:
    """The cells of a set of looks (spec_loss.Look) for a window of T samples: per filter its centre, sf, s, hop and its cells (t < T), flat in
    spec_loss.Engine's order (look, group, filter, cell) with the cells at or past T left out."""

    def __init__(self, looks, T, dev):
        self.looks, self.T, self.dev = looks, int(T), dev
        fc, sf, hop, li, ncell, base = [], [], [], [], [], []
        b = 0
        for i, l in enumerate(looks):
            for g in l.groups:
                h = int(g["hop"])
                assert h == int(g["hop_nat"]) and float(g["smooth"]) == 0.0, "a look with its own smoothing: not built"
                nc = -(-self.T // h)                                                   # cells with t < T
                for r in range(len(g["ix"])):
                    fc.append(float(g["fc"][r]))
                    sf.append(float(g["sf"][r]))
                    hop.append(h)
                    li.append(i)
                    ncell.append(nc)
                    base.append(b)
                    b += nc
        self.nf = len(fc)
        self.fc, self.sf, self.hop, self.li, self.ncell, self.base = (np.array(x) for x in (fc, sf, hop, li, ncell, base))
        self.sd = 1.0 / (TWO_PI * self.sf)                                             # s: the amplitude window's sd
        self.ntot = int(b)
        self.fi = np.repeat(np.arange(self.nf), self.ncell)                            # every cell's filter
        self.ci = np.concatenate([np.arange(n) for n in self.ncell])                   # and its number in the filter
        self.t = self.ci * self.hop[self.fi] / SR                                      # s
        T_ = lambda x, d=F64: torch.as_tensor(np.asarray(x), dtype=d, device=dev)
        self.fc_t, self.sd_t, self.hop_t, self.base_t, self.ncell_t = T_(self.fc), T_(self.sd), T_(self.hop), T_(self.base, torch.int64), T_(self.ncell, torch.int64)

    def floor(self, var):
        """[ntot] the expected level of white noise of `var` per sample: var / SR * int G^2 df = var sf sqrt(pi) / SR."""
        return np.repeat(var * self.sf * SQRTPI / SR, self.ncell)

    def from_engine(self, lev):
        """An Engine's levels {li: [groups [nf, n // hop]]} -> [ntot] in this grid's order (the cells at or past T dropped)."""
        flat = []
        for li in sorted(lev):
            for gi, v in enumerate(lev[li]):
                h = int(self.looks[li].groups[gi]["hop"])
                nc = -(-self.T // h)
                flat.append(torch.as_tensor(v)[..., :nc].reshape(*v.shape[:-2], -1))
        return torch.cat(flat, -1)


# ---------------------------------------------------------------- the numbers (what a gradient is taken by)

NAMES = ("are", "aim", "rate", "f", "kdb", "krad")


def params(src, dev, dtype=F64, grad=False):
    """The sources' numbers as tensors: are, aim [P, M] (the amplitudes' real and imaginary parts), rate, f [P, M], kdb, krad [P, NK]; the rest
    (on, kt, nm, nk, strike) fixed. grad: the six named ones require a gradient."""
    T = lambda x, d=dtype: torch.as_tensor(np.asarray(x), dtype=d, device=dev)
    p = dict(are=T(src.amp.real), aim=T(src.amp.imag), rate=T(src.rate), f=T(src.f), kdb=T(src.kdb), krad=T(src.krad),
             on=T(src.on), kt=T(src.kt), nm=T(src.nm, torch.int64), nk=T(src.nk, torch.int64), strike=T(src.strike, torch.int64))
    if grad:
        for n in NAMES:
            p[n].requires_grad_(True)
    return p


def _mu(p):
    """[P, NK] complex: the gain's slope on each stretch (nepers / s + i rad / s); 0 on the last (held) and on stretches of no length."""
    kt, kl, kr, nk = p["kt"], p["kdb"] * LN10_20, p["krad"], p["nk"]
    dt = kt[:, 1:] - kt[:, :-1]
    ok = dt > 0
    d = torch.where(ok, dt, torch.ones_like(dt))
    mu = torch.complex(torch.where(ok, (kl[:, 1:] - kl[:, :-1]) / d, torch.zeros_like(d)), torch.where(ok, (kr[:, 1:] - kr[:, :-1]) / d, torch.zeros_like(d)))
    mu = torch.cat([mu, torch.zeros(mu.shape[0], 1, dtype=mu.dtype, device=mu.device)], 1)
    last = torch.arange(kt.shape[1], device=kt.device)[None] >= (nk[:, None] - 1)
    return torch.where(last, torch.zeros_like(mu), mu)


# ---------------------------------------------------------------- the plan: which (partial, filter) pairs are followed, and for which cells

TG = np.concatenate([[0.0], np.logspace(-4, math.log10(200.0), 160)])     # s after the onset: the bound's grid


def plan(p, gr, fl, share=0.01, edge_sd=EDGE_SD, spread=True):
    """The pairs (partial, filter) followed and their cells, decided at the current numbers: [Np] partial, filter, first and last cell (in the
    filter's own numbering), sorted by strike. A pair is followed
      * where the partial can be over share x the floor in that filter: its power bound B(tau) = (sum_j |a_j| exp(-r_j tau))^2 / 4 x the most
        |g|^2 reaches from tau on (non-increasing, over its true power at every later time), times G^2 at its nearest mode, from edge_sd s of the
        filter before its onset to edge_sd s after the first point of TG where the bound passes under share x the floor;
      * and (spread) where the leak of its gain curve's edges can be: a jump J and kinks K (|g| x the slope's change) seen at a distance |beta| in
        angular frequency (at least 1 / s) leak about (J / |beta| + K / |beta|^2) sum_j |a_j| / (2 s sqrt(2 pi)); there from edge_sd s before the
        onset to edge_sd s after the latest knot whose own kink leaks over share x the floor there.
    fl: [nf] the floor per filter."""
    dev = p["are"].device
    with torch.no_grad():
        A = torch.sqrt(p["are"] ** 2 + p["aim"] ** 2).double()
        r = p["rate"].double().clamp(min=1e-6)
        f = p["f"].double()
        kt, kl, nk = p["kt"].double(), (p["kdb"] * LN10_20).double(), p["nk"]
        P, NK = kt.shape
        tg = torch.as_tensor(TG, dtype=F64, device=dev)
        U = (A[:, :, None] * torch.exp(-r[:, :, None] * tg[None, None])).sum(1) ** 2 / 4                     # [P, Ng]
        j = torch.searchsorted(kt.contiguous(), tg[None].expand(P, -1).contiguous(), right=True)            # knots <= tau
        j0 = (j - 1).clamp(0, NK - 1)
        j1 = j.clamp(max=NK - 1)
        dt = (kt.gather(1, j1) - kt.gather(1, j0))
        u = torch.where(dt > 0, (tg[None] - kt.gather(1, j0)) / torch.where(dt > 0, dt, torch.ones_like(dt)), torch.zeros_like(dt)).clamp(0, 1)
        lt = kl.gather(1, j0) + u * (kl.gather(1, j1) - kl.gather(1, j0))
        suf = torch.flip(torch.cummax(torch.flip(2 * kl, [1]), 1).values, [1])                              # [P, NK] the most from knot k on
        later = torch.where(j < NK, suf.gather(1, j.clamp(max=NK - 1)), torch.full_like(lt, -1e300))
        B = U * torch.exp(torch.maximum(2 * lt, later))                                                     # [P, Ng] non-increasing
        fc, sf, sd = gr.fc_t, torch.as_tensor(gr.sf, dtype=F64, device=dev), gr.sd_t
        flt = torch.as_tensor(fl, dtype=F64, device=dev)
        G2 = torch.zeros(P, gr.nf, dtype=F64, device=dev)
        for m in range(f.shape[1]):
            G2 = torch.maximum(G2, torch.where((A[:, m:m + 1] > 0), torch.exp(-((f[:, m:m + 1] - fc[None]) / sf[None]) ** 2), torch.zeros_like(G2)))
        thr = share * flt[None] / G2.clamp(min=1e-300)
        n_above = torch.searchsorted(-B.contiguous(), -thr.contiguous(), side="left")                        # grid points over the threshold
        steady = n_above > 0
        t_end = torch.where(steady, tg[n_above.clamp(max=len(TG) - 1)], torch.zeros_like(thr))
        t_end = torch.where(n_above >= len(TG), torch.full_like(t_end, 1e9), t_end)
        keep = steady
        if spread:
            mu = _mu(p).detach()
            dmu = torch.cat([torch.zeros_like(mu[:, :1]), mu[:, 1:] - mu[:, :-1]], 1).abs()                 # the slope's change at each knot
            rmin = torch.where(A > 0, r, torch.full_like(r, 1e9)).min(1).values
            gk = torch.exp(kl - rmin[:, None] * kt)
            valid = torch.arange(NK, device=dev)[None] < nk[:, None]
            kink = torch.where(valid, gk * dmu, torch.zeros_like(gk))
            J, K = gk[:, 0], kink.sum(1)
            fb = (A ** 2 * f).sum(1) / (A ** 2).sum(1).clamp(min=1e-300)
            beta = torch.maximum(TWO_PI * (fb[:, None] - fc[None]).abs(), 1.0 / sd[None])
            leak = (J[:, None] / beta + K[:, None] / beta ** 2) * A.sum(1, keepdim=True) / (2 * sd[None] * math.sqrt(TWO_PI))
            sp = leak ** 2 > share * flt[None]
            # the latest knot whose own kink leaks over the threshold in this filter: kink_k > theta = sqrt(share fl) 2 s sqrt(2 pi) beta^2 / sum |a|
            sk = torch.flip(torch.cummax(torch.flip(kink, [1]), 1).values, [1])                            # [P, NK] the largest kink from k on
            theta = torch.sqrt(share * flt[None]) * 2 * sd[None] * math.sqrt(TWO_PI) * beta ** 2 / A.sum(1, keepdim=True).clamp(min=1e-300)
            nkk = torch.searchsorted(-sk.contiguous(), -theta.contiguous(), side="left")                   # knots up to the last one over theta
            ts = torch.where(nkk > 0, kt.gather(1, (nkk - 1).clamp(min=0)), torch.zeros_like(theta))
            t_end = torch.where(sp, torch.maximum(t_end, ts), t_end)
            keep = keep | sp
        on = p["on"].double()
        hop = gr.hop_t / SR
        c0 = torch.ceil((on[:, None] - edge_sd * sd[None]) / hop[None]).clamp(min=0)
        c1 = torch.minimum(torch.floor((on[:, None] + t_end + edge_sd * sd[None]) / hop[None]), (gr.ncell_t - 1)[None].double())
        keep = keep & (c1 >= c0)
        pi, fi = torch.nonzero(keep, as_tuple=True)
        o = torch.argsort(p["strike"][pi] * gr.nf + fi, stable=True)
        pi, fi = pi[o], fi[o]
        return pi, fi, c0[pi, fi].long(), c1[pi, fi].long()


# ---------------------------------------------------------------- the terms

def _expand(lo, n):
    """(the row of each item, lo + its number within the row) for rows of n items starting at lo."""
    rows = torch.repeat_interleave(torch.arange(len(n), device=n.device), n)
    start = torch.cumsum(n, 0) - n
    return rows, lo[rows] + torch.arange(int(n.sum()), device=n.device) - start[rows]


def contributions(p, gr, pi, fi, c, mu=None, edge_sd=EDGE_SD, N=24):
    """z [n] complex: the filter output (x / 2 filtered) of partial pi[k] in filter fi[k] at its cell c[k], every mode and stretch of its gain curve.
    Exact but for the edges left out beyond edge_sd s and Weideman's N terms."""
    mu = _mu(p) if mu is None else mu
    dev = c.device
    tm = _T("terms: stretches"); tm.__enter__()
    kt = p["kt"]
    nk = p["nk"][pi]
    NK = kt.shape[1]
    sd, wc = gr.sd_t[fi], TWO_PI * gr.fc_t[fi]
    tau = c.double() * gr.hop_t[fi] / SR - p["on"][pi]
    ktp = kt[pi]
    seg = lambda u: (torch.searchsorted(ktp, u[:, None], right=True)[:, 0] - 1)
    e_lo = torch.minimum(seg(tau - edge_sd * sd), nk - 1).clamp(min=0)
    e_hi = torch.minimum(seg(tau + edge_sd * sd), nk - 1)
    n = (e_hi - e_lo + 1).clamp(min=0)
    row, e = _expand(e_lo, n)
    # per row: the term, its stretch e, the stretch's ends
    P_, t_, s_, w_ = pi[row], tau[row], sd[row], wc[row]
    last = e >= (nk[row] - 1)
    lo = kt[P_, e]
    e1 = (e + 1).clamp(max=NK - 1)
    hi = torch.where(last, torch.full_like(lo, float("inf")), kt[P_, e1])
    kl, kr = p["kdb"] * LN10_20, p["krad"]
    a = torch.complex(p["are"][P_], p["aim"][P_])                                       # [R, M]
    a = a * (torch.arange(a.shape[1], device=dev)[None] < p["nm"][P_][:, None])          # padding modes stay silent, without a gradient
    lam = torch.complex(-p["rate"][P_], TWO_PI * p["f"][P_])
    kap = lam + mu[P_, e][:, None]
    tm.__exit__()
    tm = _T("terms: read"); tm.__enter__()
    s2 = (s_ * s_)[:, None]
    beta = kap - 1j * w_[:, None]
    t2 = t_[:, None]
    # the read: the stretch whose exponential the window sees at its centre of weight
    sh = t2 + s2 * kap.real
    inside = (sh >= lo[:, None]) & (sh < hi[:, None])
    ex = torch.complex(kl[P_, e], kr[P_, e])[:, None] + lam * lo[:, None] + kap * (t2 - lo[:, None]) + s2 * beta * beta / 2
    ex = torch.where(inside, ex, torch.zeros_like(ex))
    z = torch.where(inside, a * torch.exp(ex), torch.zeros_like(a))
    tm.__exit__()
    # the edges near the cell
    tm = _T("terms: edges"); tm.__enter__()
    sgn = torch.where(kap.real > 0, -1.0, 1.0)
    zs = z.sum(1)
    for A_, g_, side, ok_ in ((lo, e, 1.0, None), (hi, e1, -1.0, ~last)):
        near = (A_ - t_).abs() < edge_sd * s_
        if ok_ is not None:
            near = near & ok_
        ix = torch.nonzero(near)[:, 0]                                                  # only the rows with this edge near the cell
        if len(ix) == 0:
            continue
        x = (A_[ix] - t_[ix])[:, None]
        sq = s_[ix][:, None]
        b_, sg = beta[ix], sgn[ix]
        q = sg * 1j * (x - sq * sq * b_) / (SQRT2 * sq)
        up = q.imag >= 0
        wq = faddeeva(torch.where(up, q, -q), N)
        W = torch.where(up, wq, -wq)
        Pi = P_[ix]
        V = a[ix] * torch.exp(torch.complex(kl[Pi, g_[ix]], kr[Pi, g_[ix]])[:, None] + lam[ix] * A_[ix][:, None].clamp(max=1e9))
        part = (side * sg * V * torch.exp(-1j * w_[ix][:, None] * x - x * x / (2 * sq * sq)) * W / 2).sum(1)
        zs = zs.index_add(0, ix, part)
    out = torch.zeros(len(c), dtype=zs.dtype, device=dev).index_add(0, row, zs)
    tm.__exit__()
    return out / 2


class Evaluator:
    """levels(p): [ntot] the expected level of every cell of the grid from the partials p (params()) and the surfaces; backward(p, G): the gradient of
    sum G x levels by the named numbers. Strikes are taken GROUP at a time (each strike's partials summed as complex numbers over the whole grid), terms
    CHUNK at a time."""

    def __init__(self, gr, fl, share=0.01, edge_sd=EDGE_SD, N=24, group=8, chunk=1 << 20, spread=True, bchunk=None, fused=False):
        self.gr, self.fl, self.share, self.edge_sd, self.N, self.group, self.chunk, self.spread = gr, fl, share, edge_sd, N, group, chunk, spread
        self.fused = fused
        self.bchunk = bchunk or max(chunk // 8, 1 << 14)
        self.fl_f = np.asarray(fl)[gr.base] if len(np.asarray(fl)) == gr.ntot else np.asarray(fl)
        self.stats = {}

    def plan(self, p):
        with _T("plan"):
            pi, fi, c0, c1 = plan(p, self.gr, self.fl_f, self.share, self.edge_sd, self.spread)
        self.last_plan = (pi, fi)
        st = p["strike"][pi]
        u, inv = torch.unique_consecutive(st, return_inverse=True)
        n = c1 - c0 + 1
        self.stats = dict(pairs=len(pi), terms=int(n.sum()), strikes=len(u))
        return pi, fi, c0, c1, inv, len(u)

    def _groups(self, pl):
        pi, fi, c0, c1, inv, ns = pl
        b = torch.searchsorted(inv, torch.arange(0, ns + self.group, self.group, device=inv.device))
        for g0 in range(0, ns, self.group):
            a_, b_ = int(b[g0 // self.group]), int(b[g0 // self.group + 1])
            yield g0, a_, b_

    def _chunks(self, pl, a_, b_, chunk=None):
        """(pi, fi, cell, flat cell, strike within the group) for the pairs a_..b_, a chunk of terms at a time."""
        chunk = chunk or self.chunk
        pi, fi, c0, c1, inv, ns = pl
        n = (c1[a_:b_] - c0[a_:b_] + 1)
        cs = torch.cumsum(n, 0)
        k0 = 0
        while k0 < b_ - a_:
            k1 = int(torch.searchsorted(cs, cs[k0] - n[k0] + chunk, right=True))
            k1 = max(k1, k0 + 1)
            sl_ = slice(a_ + k0, a_ + k1)
            row, c = _expand(c0[sl_], n[k0:k1])
            P_, F_ = pi[sl_][row], fi[sl_][row]
            yield P_, F_, c, self.gr.base_t[F_] + c, inv[sl_][row]
            k0 = k1

    def _acc(self, p, pl, a_, b_, g0, mu):
        acc = torch.zeros(self.group * self.gr.ntot, dtype=C128 if p["are"].dtype == F64 else C64, device=p["are"].device)
        for P_, F_, c, flat, s in self._chunks(pl, a_, b_):
            z = contributions(p, self.gr, P_, F_, c, mu, self.edge_sd, self.N)
            with _T("into cells"):
                acc.index_add_(0, (s - g0) * self.gr.ntot + flat, z.to(acc.dtype))
        return acc.view(self.group, self.gr.ntot)

    def levels(self, p, pl=None):
        pl = pl or self.plan(p)
        if self.fused:
            with torch.no_grad(), _T("kernel"):
                return (fused3_levels if self.fused == 3 else fused_levels)(p, self.gr, pl, self.N, self.edge_sd).double()
        with torch.no_grad():
            mu = _mu(p)
            lev = torch.zeros(self.gr.ntot, dtype=F64, device=p["are"].device)
            for g0, a_, b_ in self._groups(pl):
                acc = self._acc(p, pl, a_, b_, g0, mu)
                with _T("levels"):
                    lev += (acc.real ** 2 + acc.imag ** 2).sum(0).double()
        return lev

    def levels_grad(self, p, pl=None):
        """[ntot] float32 levels that carry their autograd graph (the fused kernels only): a cost on them, then .backward(), costs one forward."""
        pl = pl or self.plan(p)
        with _T("kernel"):
            return fused3_levels(p, self.gr, pl, self.N, self.edge_sd)

    def backward(self, p, G, pl=None):
        """Adds to the .grad of the named numbers of p the gradient of sum(G x levels) (G [ntot], the cost's gradient by each cell's level)."""
        global TAG
        pl = pl or self.plan(p)
        G = G.to(p["are"].device)
        if self.fused:
            with _T("bwd kernel"):
                torch.autograd.backward((fused3_levels if self.fused == 3 else fused_levels)(p, self.gr, pl, self.N, self.edge_sd), G.float())
            return
        TAG = "bwd "
        try:
            for g0, a_, b_ in self._groups(pl):
                with torch.no_grad():
                    acc = self._acc(p, pl, a_, b_, g0, _mu(p))
                    ga = (2 * G[None].to(acc.real.dtype) * acc).reshape(-1)
                TAG = "bwd grad "
                for P_, F_, c, flat, s in self._chunks(pl, a_, b_, self.bchunk):
                    mu = _mu(p)
                    z = contributions(p, self.gr, P_, F_, c, mu, self.edge_sd, self.N)
                    with _T("autograd"):
                        torch.autograd.backward(z, ga[(s - g0) * self.gr.ntot + flat].to(z.dtype))
                TAG = "bwd "
        finally:
            TAG = ""


# ---------------------------------------------------------------- the fused kernel (pianonn/csrc/spec_eval_kernels.cu)

_EXT = None
BS = 128                # cells a unit (a block of the kernel): must match the kernel's BS


def ext():
    """The compiled kernel (built on first use into pianonn/csrc/build/spec_eval)."""
    global _EXT
    if _EXT is None:
        from . import cuda_ext
        cuda_ext._msvc_env()
        from torch.utils.cpp_extension import load
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "%d.%d" % torch.cuda.get_device_capability())
        fast = os.environ.get("PIANONN_EVAL_FAST", "0") == "1"
        tag = "2" + ("_fast" if fast else "")          # "2": the simple runs' read mended (2026-12-14); a new name, so a running process's copy is not overwritten
        build = os.path.join(cuda_ext.SRC, "build", "spec_eval" + tag)
        os.makedirs(build, exist_ok=True)
        _EXT = load(name="pianonn_spec_eval" + tag, build_directory=build, sources=[os.path.join(cuda_ext.SRC, "spec_eval_kernels.cu")],
                    extra_cflags=["/O2"] if os.name == "nt" else ["-O3"], extra_cuda_cflags=["-O3", "-allow-unsupported-compiler"] + (["--use_fast_math"] if os.environ.get("PIANONN_EVAL_FAST", "0") == "1" else []), verbose=False)
    return _EXT


def units(pl, gr):
    """The kernel's units: runs of BS cells of one filter for one strike, each with the range of pairs (of that strike and filter) it reads."""
    pi, fi, c0, c1, inv, ns = pl
    dev = pi.device
    key = inv * gr.nf + fi
    _, cnt = torch.unique_consecutive(key, return_counts=True)
    k0 = torch.cumsum(cnt, 0) - cnt
    gid = torch.repeat_interleave(torch.arange(len(cnt), device=dev), cnt)
    cmin = torch.full((len(cnt),), 1 << 40, dtype=torch.int64, device=dev).scatter_reduce(0, gid, c0, "amin")
    cmax = torch.full((len(cnt),), -1, dtype=torch.int64, device=dev).scatter_reduce(0, gid, c1, "amax")
    nb = (cmax - cmin + BS) // BS
    ug, ub = _expand(torch.zeros_like(nb), nb)
    i32 = lambda x: x.to(torch.int32).contiguous()
    return i32(k0[ug]), i32(k0[ug] + cnt[ug]), i32(fi[k0[ug]]), i32(cmin[ug] + ub * BS)


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, are, aim, rate, f, kl, kr, mur, mui, cfg):
        args = cfg["static"][:10] + [are, aim, rate, f] + [cfg["kt"], kl, kr, mur, mui] + cfg["static"][10:] + [cfg["L"], cfg["edge_sd"], float(SR)]
        ctx.cfg, ctx.args = cfg, args
        return ext().fwd(*args, cfg["ntot"])

    @staticmethod
    def backward(ctx, G):
        gm, gk = ext().bwd(*ctx.args, G.float().contiguous())
        return gm[..., 0], gm[..., 1], gm[..., 2], gm[..., 3].double(), gk[..., 0], gk[..., 1], gk[..., 2], gk[..., 3], None


def fused_levels(p, gr, pl, N=12, edge_sd=EDGE_SD, us=None):
    """[ntot] float32: the levels through the kernel (differentiable by the named numbers through autograd)."""
    pi, fi, c0, c1, inv, ns = pl
    us = us or units(pl, gr)
    if N not in _WCO:
        _WCO[N] = _weideman(N)
    L, a = _WCO[N]
    dev = p["are"].device
    i32 = lambda x: x.to(torch.int32).contiguous()
    cfg = dict(static=[*us, i32(pi), i32(c0), i32(c1), p["on"].double().contiguous(), i32(p["nk"]), i32(p["nm"]),
                       gr.fc_t.contiguous(), gr.sd_t.float().contiguous(), i32(gr.hop_t), gr.base_t.contiguous(), i32(gr.ncell_t),
                       torch.as_tensor(np.asarray(a, np.float32), device=dev)],
               kt=p["kt"].double().contiguous(), L=float(L), edge_sd=float(edge_sd), ntot=gr.ntot)
    mu = _mu(p)
    kl = (p["kdb"] * LN10_20).float().contiguous()
    return _Fused.apply(p["are"].float().contiguous(), p["aim"].float().contiguous(), p["rate"].float().contiguous(), p["f"].double().contiguous(),
                        kl, p["krad"].float().contiguous(), mu.real.float().contiguous(), mu.imag.float().contiguous(), cfg)


CB = 16                 # cells a unit of the v4 kernels (16 cells x 8 modes); v5: 16 runs x 8 modes


def run_length(hop):
    """v5: cells a run (one thread walks them by the recurrence where no knot is near): 16 where hop <= 8, 8 where hop <= 32, else 1."""
    return torch.where(hop <= 8, 16, torch.where(hop <= 32, 8, 1))


def units3(pl, gr, bs=None, runs=False):
    """Pair-major units: (pu_k, pu_cs) runs of BS cells of one pair; per pair its group (strike, filter); per group its filter, its first cell, its
    number of cells, its place in the strikes' buffer; (gu_g, gu_cs) runs of BS cells of one group; the buffer's length."""
    pi, fi, c0, c1, inv, ns = pl
    dev = pi.device
    key = inv * gr.nf + fi
    _, cnt = torch.unique_consecutive(key, return_counts=True)
    k0 = torch.cumsum(cnt, 0) - cnt
    gid = torch.repeat_interleave(torch.arange(len(cnt), device=dev), cnt)
    gc0 = torch.full((len(cnt),), 1 << 40, dtype=torch.int64, device=dev).scatter_reduce(0, gid, c0, "amin")
    gc1 = torch.full((len(cnt),), -1, dtype=torch.int64, device=dev).scatter_reduce(0, gid, c1, "amax")
    gn = gc1 - gc0 + 1
    goff = torch.cumsum(gn, 0) - gn
    bs = bs or BS
    rl = run_length(gr.hop_t[fi]) if runs else torch.ones_like(c0)
    span = (CB * rl) if runs else torch.full_like(c0, bs)
    nb = (c1 - c0 + span) // span
    pk, pb = _expand(torch.zeros_like(nb), nb)
    gnb = (gn + BS - 1) // BS
    gg, gb = _expand(torch.zeros_like(gnb), gnb)
    i32 = lambda x: x.to(torch.int32).contiguous()
    return dict(pu_k=i32(pk), pu_cs=i32(c0[pk] + pb * span[pk]), rv_n=i32(rl[pk]), pr_g=i32(gid), g_off=goff.contiguous(), g_c0=i32(gc0), g_n=i32(gn),
                gu_g=i32(gg), gu_cs=i32(gb * BS), gfi=i32(fi[k0]), nz=int(gn.sum()))


class _Fused3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, are, aim, rate, f, kl, kr, mur, mui, cfg):
        u = cfg["u"]
        head = [u["pu_k"], u["pu_cs"], u["rv_n"], u["pr_g"], u["g_off"], u["g_c0"], u["g_n"], u["gu_g"], u["gu_cs"]]
        tail = [u["gfi"]] + cfg["pairs"] + [are, aim, rate, f, cfg["kt"], kl, kr, mur, mui] + cfg["grid"] + [cfg["L"], cfg["edge_sd"], float(SR)]
        level, Z = ext().fwd3(*head, u["nz"], *tail, cfg["ntot"], cfg["v4"], cfg["vb"])
        ctx.head, ctx.tail, ctx.Z, ctx.cfg = head, tail, Z, cfg
        return level

    @staticmethod
    def backward(ctx, G):
        gm, gk = ext().bwd3(*ctx.head, ctx.Z, *ctx.tail, G.float().contiguous(), ctx.cfg["v4"], ctx.cfg["vb"])
        return gm[..., 0], gm[..., 1], gm[..., 2], gm[..., 3].double(), gk[..., 0], gk[..., 1], gk[..., 2], gk[..., 3], None


VB = True               # the knots' values per mode made once a call (a table) instead of in every cell


def knot_values(p):
    """[P, NK, M, 2] float32: exp(kl_k - r_j t_k + i (kr_k + 2 pi f_j t_k)) at every knot k and mode j (the phase reduced in double), no gradient (the kernel's
    own backward takes the derivatives)."""
    with torch.no_grad():
        kt = p["kt"].double()[:, :, None]
        ph = p["f"].double()[:, None, :] * kt
        ph = TWO_PI * (ph - torch.floor(ph)) + p["krad"].double()[:, :, None]
        mag = torch.exp((p["kdb"].double() * LN10_20)[:, :, None] - p["rate"].double()[:, None, :] * kt)
        return torch.stack([mag * torch.cos(ph), mag * torch.sin(ph)], -1).float().contiguous()


V4 = 2                  # the kernels: 1 one thread a (cell, mode); 2 one thread a run of cells of one mode (v5); 0 one thread a cell


def fused3_levels(p, gr, pl, N=12, edge_sd=EDGE_SD, u=None):
    """[ntot] float32 through the pair-major kernels (differentiable by the named numbers)."""
    pi, fi, c0, c1, inv, ns = pl
    u = u or units3(pl, gr, CB if V4 else BS, runs=V4 == 2)
    if N not in _WCO:
        _WCO[N] = _weideman(N)
    L, a = _WCO[N]
    dev = p["are"].device
    i32 = lambda x: x.to(torch.int32).contiguous()
    cfg = dict(u=u, pairs=[i32(pi), i32(c0), i32(c1), p["on"].double().contiguous(), i32(p["nk"]), i32(p["nm"])],
               grid=[gr.fc_t.contiguous(), gr.sd_t.float().contiguous(), i32(gr.hop_t), gr.base_t.contiguous(), i32(gr.ncell_t),
                     torch.as_tensor(np.asarray(a, np.float32), device=dev)],
               kt=p["kt"].double().contiguous(), L=float(L), edge_sd=float(edge_sd), ntot=gr.ntot, v4=int(V4))
    mu = _mu(p)
    kl = (p["kdb"] * LN10_20).float().contiguous()
    cfg["vb"] = knot_values(p) if VB else torch.zeros(0, device=dev)
    return _Fused3.apply(p["are"].float().contiguous(), p["aim"].float().contiguous(), p["rate"].float().contiguous(), p["f"].double().contiguous(),
                         kl, p["krad"].float().contiguous(), mu.real.float().contiguous(), mu.imag.float().contiguous(), cfg)


# ---------------------------------------------------------------- the surfaces (noise)

def _ramp_smooth(d, s):
    """E[ReLU(d + s Z)], Z standard normal: the ramp max(d, 0) smoothed by a Gaussian of sd s."""
    u = d / s
    return d * 0.5 * torch.erfc(-u / SQRT2) + s * torch.exp(-0.5 * u * u) / math.sqrt(TWO_PI)


def surface_levels(sf, gr, var=None):
    """[ntot] the expected level of every cell from a surface sf (Surface: uniform time knots): for band b and filter i,
    c_ib = (1 / SR) int_band G_i^2 df = sf_i sqrt(pi) / SR (erf((hi - fc) / sf) - erf((lo - fc) / sf)) / 2, times the band's variance per sample,
    straight between the knots and held outside them, smoothed by the filter's energy window (a Gaussian of sd s / sqrt 2):
    level_i(t) = sum_b c_ib sum_k var[b, k] hat_k(t) * gauss. var: [nb, nt] tensor (differentiable) or None for sf.var.
    Left out: a band edge inside a filter's support makes that filter's energy window a little wider than the Gaussian (measured)."""
    dev = gr.dev
    v = torch.as_tensor(sf.var, dtype=F64, device=dev) if var is None else var
    t_k = np.asarray(sf.t, float)
    dt = float(t_k[1] - t_k[0]) if len(t_k) > 1 else 1.0
    assert len(t_k) < 2 or np.allclose(np.diff(t_k), dt), "a surface's knots: uniform in time"
    e = np.asarray(sf.edges, float)
    fc, sfv = gr.fc[:, None], gr.sf[:, None]
    c = torch.as_tensor(gr.sf[:, None] * SQRTPI / SR * 0.5 * (_erf((e[None, 1:] - fc) / sfv) - _erf((e[None, :-1] - fc) / sfv)), dtype=F64, device=dev)  # [nf, nb]
    t = torch.as_tensor(gr.t, dtype=F64, device=dev)
    fi = torch.as_tensor(gr.fi, device=dev)
    s = torch.as_tensor(gr.sd, dtype=F64, device=dev)[fi] / SQRT2
    nt = len(t_k)
    if nt == 1:                                                               # one knot: the same everywhere
        return (c[fi] * v[:, 0][None]).sum(1)
    Lk = c @ v                                                                # [nf, nt] each filter's level at each knot
    x = (t - t_k[0]) / dt                                                     # in knots
    k0 = torch.floor(x).long().clamp(0, nt - 1)
    k1 = (k0 + 1).clamp(max=nt - 1)
    w = (x - k0.double()).clamp(0, 1)
    out = (1 - w) * Lk[fi, k0] + w * Lk[fi, k1]                               # straight between the knots, held outside
    # the smoothing by the energy window where it is 2 % of the knots' spacing or more (elsewhere it moves a level by about 0.02 dB at most)
    sm = torch.nonzero(s >= 0.02 * dt)[:, 0]
    if len(sm):
        ts, ss, fs = t[sm], s[sm], fi[sm]
        k0s = torch.floor((ts - t_k[0]) / dt).long()
        Dc = torch.ceil(6 * ss / dt).long() + 2
        order = torch.argsort(-Dc)
        Dsorted = Dc[order]
        acc = torch.zeros(len(sm), dtype=F64, device=dev)
        for d in range(-int(Dc.max()), int(Dc.max()) + 1):
            na = int((Dsorted >= abs(d)).sum())
            ix = order[:na]
            k = k0s[ix] + d
            ok = (k >= 0) & (k < nt)
            kk = k.clamp(0, nt - 1)
            u = ts[ix] - (t_k[0] + kk.double() * dt)
            si = ss[ix]
            h = (_ramp_smooth(u + dt, si) - 2 * _ramp_smooth(u, si) + _ramp_smooth(u - dt, si)) / dt
            h = torch.where(kk == 0, 1 - (_ramp_smooth(u, si) - _ramp_smooth(u - dt, si)) / dt, h)
            h = torch.where(kk == nt - 1, (_ramp_smooth(u + dt, si) - _ramp_smooth(u, si)) / dt, h)
            acc = acc.index_add(0, ix, torch.where(ok, h * Lk[fs[ix], kk], torch.zeros_like(h)))
        out = out.index_copy(0, sm, acc)
    return out


class SurfaceOp:
    """A surface's levels as one sparse matrix: level = A var.flatten(), A [ntot, nb x nt] made once per grid and knot layout (it holds no number that
    is trained: only the filters' band overlaps c_ib and the smoothed hats of the knots at the cells' times). The same values as surface_levels."""

    def __init__(self, sf, gr, tiny=1e-12):
        dev = gr.dev
        nb, nt = np.asarray(sf.var).shape
        t_k = np.asarray(sf.t, float)
        e = np.asarray(sf.edges, float)
        fc, sfv = gr.fc[:, None], gr.sf[:, None]
        c = torch.as_tensor(gr.sf[:, None] * SQRTPI / SR * 0.5 * (_erf((e[None, 1:] - fc) / sfv) - _erf((e[None, :-1] - fc) / sfv)), dtype=F64, device=dev)
        fi = torch.as_tensor(gr.fi, device=dev)
        t = torch.as_tensor(gr.t, dtype=F64, device=dev)
        rows, cols, vals = [], [], []
        if nt == 1:
            rows.append(torch.arange(gr.ntot, device=dev))
            cols.append(torch.zeros(gr.ntot, dtype=torch.int64, device=dev))
            vals.append(torch.ones(gr.ntot, dtype=F64, device=dev))
        else:
            dt = float(t_k[1] - t_k[0])
            s = torch.as_tensor(gr.sd, dtype=F64, device=dev)[fi] / SQRT2
            x = (t - t_k[0]) / dt
            k0 = torch.floor(x).long()
            smooth = s >= 0.02 * dt
            # straight between the knots where the window is short
            lin = torch.nonzero(~smooth)[:, 0]
            kl0 = k0[lin].clamp(0, nt - 1)
            kl1 = (kl0 + 1).clamp(max=nt - 1)
            w = (x[lin] - kl0.double()).clamp(0, 1)
            rows += [lin, lin]
            cols += [kl0, kl1]
            vals += [1 - w, w]
            sm = torch.nonzero(smooth)[:, 0]
            if len(sm):
                Dc = torch.ceil(6 * s[sm] / dt).long() + 2
                for d in range(-int(Dc.max()), int(Dc.max()) + 1):
                    ix = sm[Dc >= abs(d)]
                    k = k0[ix] + d
                    ok = (k >= 0) & (k < nt)
                    ix, kk = ix[ok], k[ok]
                    u = t[ix] - (t_k[0] + kk.double() * dt)
                    si = s[ix]
                    h = (_ramp_smooth(u + dt, si) - 2 * _ramp_smooth(u, si) + _ramp_smooth(u - dt, si)) / dt
                    h = torch.where(kk == 0, 1 - (_ramp_smooth(u, si) - _ramp_smooth(u - dt, si)) / dt, h)
                    h = torch.where(kk == nt - 1, (_ramp_smooth(u + dt, si) - _ramp_smooth(u, si)) / dt, h)
                    rows.append(ix)
                    cols.append(kk)
                    vals.append(h)
        r, k_, h = torch.cat(rows), torch.cat(cols), torch.cat(vals)
        # every band the cell's filter reaches
        cb = c[fi[r]]                                                            # [n, nb]
        R, B = torch.nonzero(cb > tiny * c.max(), as_tuple=True)
        idx = torch.stack([r[R], B * nt + k_[R]])
        coo = torch.sparse_coo_tensor(idx, h[R] * cb[R, B], (gr.ntot, nb * nt)).coalesce()
        self.A = coo.to_sparse_csr()
        self.AT = coo.t().coalesce().to_sparse_csr()
        self.shape = (nb, nt)

    def levels(self, var):
        """var [nb, nt] tensor (a gradient flows to it) -> [ntot]."""
        return _SurfMul.apply(var.reshape(-1).to(F64), self.A, self.AT)


class _SurfMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, A, AT):
        ctx.AT = AT
        return A @ v

    @staticmethod
    def backward(ctx, g):
        return ctx.AT @ g.contiguous(), None, None


def _erf(x):
    from scipy.special import erf
    return erf(x)


# ---------------------------------------------------------------- a random share of the cells, for a training step

def sample_tiles(gr, q, seed, tile=64):
    """(mask [ntot] bool, weight [ntot]): a random share q of the tiles, a tile being `tile` cells in a row of one filter (a filter with fewer cells
    is one tile), each kept cell weighted 1 / q (the cost and its gradient then unbiased)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    nt = (gr.ncell + tile - 1) // tile
    keep = torch.rand(int(nt.sum()), generator=g).numpy() < q
    t0 = np.concatenate([[0], np.cumsum(nt)])[:-1]
    m = keep[t0[gr.fi] + gr.ci // tile]
    mask = torch.as_tensor(m, device=gr.dev)
    return mask, mask.double() / q, (keep, t0, tile)


def restrict(pl, gr, tiles):
    """A plan cut to the sampled tiles: every pair's cells split at the tiles' bounds, the parts outside sampled tiles dropped."""
    pi, fi, c0, c1, inv, ns = pl
    keep, t0, tile = tiles
    dev = pi.device
    a, b = c0 // tile, c1 // tile
    row, tt = _expand(a, b - a + 1)
    ok = torch.as_tensor(keep, device=dev)[torch.as_tensor(t0, device=dev)[fi[row]] + tt]
    row, tt = row[ok], tt[ok]
    n0 = torch.maximum(c0[row], tt * tile)
    n1 = torch.minimum(c1[row], tt * tile + tile - 1)
    return pi[row], fi[row], n0, n1, inv[row], ns

"""A loss on loudness per patch of time and frequency, without phase (the spectral-loss brief of 2026-12-09).

Every cell is one Gaussian band filter read at one time. The recording's side is |z|^2, the squared filter output; the
model's side is the level the model expects there from the MIDI alone: every strike's amplitudes are a complex
Gaussian with a mean and a covariance (the bank's prior per partial), so its expected level is |T(mean + start)|^2 +
sum over the covariance's root columns of |T(column)|^2 / 4, with T the room path then the filter; strikes add as
levels, the floor adds its own. The comparison is Itakura-Saito, sum over cells of w (r - log r - 1), r = recording /
model.

Filters (decisions, each stated where the brief leaves it open):
  * a filter is a Gaussian in frequency, G(f) = exp(-(f - fc)^2 / (2 sf^2)), on positive frequencies only, with peak 1;
    its width B is the -3 dB width of its power response (sf = 0.6006 B), so filters spaced by B cross at -3 dB.
  * its window is the length of the Hann window of the same width, 1.44 / B (the brief: "about 1 / its width");
    the hop is half of it, rounded DOWN to a power of two samples so that every look's grid nests in every other's
    and in every strike's own frame; each cell then carries the weight hop / (window / 2) (between 0.5 and 1), so a
    filter's loss per second is what the half-window grid would give.
  * a look may ask for windows longer than 1.44 / B (the coarse look under a timing smear): the cell is then the
    filter's |z|^2 averaged over time by a Gaussian, so that the energy envelope has the sd a filter of that window
    would have (0.130 x window); its hop is half of that window, again a power of two.
  * cells are counted when their centre lies in [0, T); outside [0, T) both sides are zero (the audio is cut there and
    every strike's columns are gated to [0, T)); the floor's level is the share of the window inside [0, T).
The model's columns are complex (the analytic modes); their negative-frequency images are left out (the lowest
filters sit far enough above 0 Hz for that to be under -50 dB).
"""

import math

import numpy as np
import torch

from . import grown

SR = grown.SR
C64 = torch.complex64
F32, F64 = torch.float32, torch.float64
SF_PER_B = 1.0 / (2.0 * math.sqrt(math.log(2.0)))       # sf / B: the power response's -3 dB width is B
WIN_PER_B = 1.44                                         # the Hann window of the same width
ENV_SD_PER_WIN = (1.0 / (2 * math.pi * SF_PER_B)) / math.sqrt(2.0) / WIN_PER_B     # energy envelope sd / window
SUPPORT = 4.0                                            # bins kept: fc +- SUPPORT sf
OCTAVES = np.array([0, 125, 250, 500, 1000, 2000, 4000, 8000, 1e9])
OCT_NAMES = ["<125", "125-250", "250-500", "0.5-1k", "1-2k", "2-4k", "4-8k", ">8k"]
TBINS = np.array([0.0, 0.010, 0.040, 0.160, 0.600, np.inf])
TBIN_NAMES = ["0-10ms", "10-40", "40-160", "160-600", "later", "silent"]


def pow2floor(x):
    return 1 << int(math.floor(math.log2(max(x, 1.0))))


def pow2ceil(x):
    return 1 << int(math.ceil(math.log2(max(x, 1.0))))


def erb(f):
    return 24.7 * (4.37 * np.asarray(f, float) / 1000.0 + 1.0)


def look_filters(kind, **kw):
    """(fc, B) for a look. kind 'cq': centres f_lo 2^(i step) up to f_hi, width fc (2^(step/2) - 2^(-step/2));
    'erb': centres one ERB apart (Glasberg and Moore 1990) from f_lo to f_hi, width ERB(fc)."""
    if kind == "cq":
        step = kw["step"]
        n = int(math.floor(math.log2(kw["f_hi"] / kw["f_lo"]) / step)) + 1
        fc = kw["f_lo"] * 2.0 ** (step * np.arange(n))
        B = fc * (2 ** (step / 2) - 2 ** (-step / 2))
    elif kind == "erb":
        e = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
        ie = lambda E: (10 ** (E / 21.4) - 1) / 0.00437
        E = np.arange(e(kw["f_lo"]), e(kw["f_hi"]) + 1e-9, 1.0)
        fc = ie(E)
        B = erb(fc)
    else:
        raise ValueError(kind)
    return fc, B


LOOK_DEFS = {
    "semi": dict(kind="cq", step=1 / 12, f_lo=26.0, f_hi=11500.0),
    "quarter": dict(kind="cq", step=1 / 24, f_lo=26.0, f_hi=11500.0),
    "eighth": dict(kind="cq", step=1 / 48, f_lo=26.0, f_hi=11500.0),
    "erb": dict(kind="erb", f_lo=30.0, f_hi=11500.0),
    "coarse": dict(kind="cq", step=1.0, f_lo=31.25, f_hi=8000.0, min_win_from_smear=True),
}


class Look:
    """One look: its filters grouped by (natural hop, oversampling, target hop, smoothing)."""

    def __init__(self, name, smear_sd=0.0, defs=None):
        d = dict((defs or LOOK_DEFS)[name])
        self.name = name
        fc, B = look_filters(d.pop("kind"), **{k: v for k, v in d.items() if k in ("step", "f_lo", "f_hi")})
        self.fc, self.B = fc, B
        self.sf = SF_PER_B * B
        self.st = 1.0 / (2 * math.pi * self.sf)                       # the amplitude window's sd (s)
        win0 = WIN_PER_B / B
        win = win0.copy()
        if d.get("min_win_from_smear") and smear_sd > 0:
            win = np.maximum(win0, 2.355 * smear_sd)                  # never shorter than the smear's FWHM
        self.win0, self.win = win0, win
        self.hop_nat = np.array([pow2floor(w / 2 * SR) for w in win0])
        self.hop = np.array([pow2floor(w / 2 * SR) for w in win])
        self.hop = np.maximum(self.hop, self.hop_nat)
        self.smooth = np.sqrt(np.maximum((ENV_SD_PER_WIN * win) ** 2 - (ENV_SD_PER_WIN * win0) ** 2, 0.0))   # s
        self.k = np.array([max(2, pow2ceil(2 * SUPPORT * s * h / SR)) for s, h in zip(self.sf, self.hop_nat)])
        self.weight = self.hop / (win / 2 * SR)
        keys = sorted(set(zip(self.hop_nat.tolist(), self.k.tolist(), self.hop.tolist(), np.round(self.smooth, 6).tolist())))
        self.groups = []
        for (hn, k, h, sm) in keys:
            ix = np.nonzero((self.hop_nat == hn) & (self.k == k) & (self.hop == h) & (np.round(self.smooth, 6) == sm))[0]
            self.groups.append(dict(ix=ix, hop_nat=int(hn), k=int(k), hop=int(h), smooth=float(sm), fc=fc[ix], B=B[ix],
                                    sf=self.sf[ix], st=self.st[ix], weight=self.weight[ix]))
        self.hmax = int(self.hop.max())
        self.reach = float(4.5 * self.st.max() + 4 * self.smooth.max())     # s: how far a cell reads around its centre

    def ncells_per_s(self):
        return float(np.sum(SR / self.hop))


class Engine:
    """The transforms of a set of looks for signals of T samples (the global grid), on one device."""

    def __init__(self, looks, T, dev, nfft=None, support=None):
        """support: the filters' cut in sf (None: SUPPORT); a wider cut reads a frame of more bins (audio() and band(); the model's frames keep the looks' own)."""
        self.looks = looks
        self.support = SUPPORT if support is None else float(support)
        self.T, self.dev = int(T), dev
        self.hmax = max(l.hmax for l in looks)
        reach = max(l.reach for l in looks)
        self.n = nfft or pow2ceil(T + reach * SR + 2 * self.hmax)
        self._cache = {}
        self.ps = None          # per-strike buffers (spec_offsets): {"E": {li: [nf, ns, ng]}, "D": ...} when set

    # ---- the per-(frame size, group) gather indices and filter values
    def gk(self, g):
        """The group's oversampling of the band's frame: the look's own, or more where the cut is wider than SUPPORT."""
        if self.support == SUPPORT:
            return g["k"]
        return max(int(g["k"]), pow2ceil(2 * self.support * float(np.max(g["sf"])) * g["hop_nat"] / SR))

    def _gidx(self, n, li, gi):
        key = (n, li, gi)
        if key not in self._cache:
            g = self.looks[li].groups[gi]
            L = n * self.gk(g) // g["hop_nat"]
            df = SR / n
            SUPPORT = self.support
            b0 = np.floor((g["fc"] - SUPPORT * g["sf"]) / df).astype(np.int64)
            b1 = np.ceil((g["fc"] + SUPPORT * g["sf"]) / df).astype(np.int64)
            S = int(min(max(int((b1 - b0).max()) + 1, 1), L))
            idx = b0[:, None] + np.arange(S)[None, :]
            f = idx * df
            G = np.exp(-(f - g["fc"][:, None]) ** 2 / (2 * g["sf"][:, None] ** 2))
            ok = (idx >= 0) & (idx <= n // 2) & (np.abs(f - g["fc"][:, None]) <= SUPPORT * g["sf"][:, None] + df)
            G = np.where(ok, G, 0.0)
            idx = np.clip(idx, 0, n // 2)
            self._cache[key] = (torch.as_tensor(idx, device=self.dev), torch.as_tensor(G, dtype=F32, device=self.dev), L, S)
        return self._cache[key]

    def floor_level(self, li, gi, sigma2, n=None):
        """[n_f] the expected |z|^2 of white noise of variance sigma2 per sample (before the edge share)."""
        n = n or self.n
        idx, G, L, S = self._gidx(n, li, gi)
        return sigma2 * (G.double() ** 2).sum(1) / n

    def band(self, X, n, li, gi, rows=None, smear=0.0):
        """X [B, >= n/2+1] complex spectrum (rfft of a real signal, or the fft of a complex one: positive bins used) of a
        frame of n samples -> levels [B, n_f(rows), n / hop_nat] (|z|^2 at the natural hop; with smear > 0 (s), its
        expectation when the frame's content is moved in time by N(0, smear^2))."""
        idx, G, L, S = self._gidx(n, li, gi)
        g = self.looks[li].groups[gi]
        if rows is not None:
            idx, G = idx[rows], G[rows]
        Xg = X[:, idx] * G.to(X.dtype if X.dtype.is_complex else F32)            # [B, nf, S]
        if S < L:
            Xg = torch.nn.functional.pad(Xg, (0, L - S))
        if smear <= 0:
            z = torch.fft.ifft(Xg, dim=-1)[..., ::self.gk(g)] * (L / n)
            return z.real ** 2 + z.imag ** 2
        # the smear (the strike moved in time by N(0, smear^2) as one piece): |z|^2 on a grid finer than z's own, its
        # step hop_nat / K at most half the smear's sd and at most half z's own step (so |z|^2 is sampled without
        # aliasing), then a sum in time with a non-negative Gaussian kernel whose weights add to 1 (the review of
        # 2026-12-09: the level is non-negative by construction, its round-off relative to the local level), read at
        # the natural hop; the frame carries 4 sd of margin each side
        K = self.fine_k(g, smear)
        L2 = n * K // g["hop_nat"]
        z = torch.fft.ifft(torch.nn.functional.pad(Xg, (0, L2 - Xg.shape[-1])), dim=-1) * (L2 / n)
        p = z.real ** 2 + z.imag ** 2
        del z
        ker = self._gker(g["hop_nat"], K, smear)
        r = (ker.shape[0] - 1) // 2
        sh = p.shape
        with torch.backends.cudnn.flags(enabled=False):          # a plain sum of products (no FFT or TF32 algorithm)
            out = torch.nn.functional.conv1d(p.reshape(-1, 1, L2), ker[None, None, :], stride=K, padding=r)
        return out.reshape(sh[:-1] + (out.shape[-1],))

    def band_d(self, X, n, li, gi):
        """As band (no smear, every filter): the levels |z|^2 and their time derivative d|z|^2/dt (per second) at the
        natural hop. The filter's output is read shifted to baseband; the shift's frequency drops out of |z|^2 and of
        2 Re(conj(z) dz/dt)."""
        idx, G, L, S = self._gidx(n, li, gi)
        g = self.looks[li].groups[gi]
        Xg = X[:, idx] * G.to(X.dtype if X.dtype.is_complex else F32)
        w = torch.arange(Xg.shape[-1], device=self.dev, dtype=F32) * (2 * math.pi * SR / n)
        Xd = Xg * (1j * w).to(Xg.dtype)
        if S < L:
            Xg = torch.nn.functional.pad(Xg, (0, L - S))
            Xd = torch.nn.functional.pad(Xd, (0, L - S))
        z = torch.fft.ifft(Xg, dim=-1)[..., ::self.gk(g)] * (L / n)
        zd = torch.fft.ifft(Xd, dim=-1)[..., ::self.gk(g)] * (L / n)
        return z.real ** 2 + z.imag ** 2, 2 * (z.real * zd.real + z.imag * zd.imag)

    @staticmethod
    def fine_k(g, smear):
        return max(2 * g["k"], pow2ceil(2.0 * g["hop_nat"] / (smear * SR)))

    def _gker(self, hop_nat, K, smear):
        key = ("gker", hop_nat, K, round(smear, 9))
        if key not in self._cache:
            dt = hop_nat / K / SR
            r = int(math.floor(4 * smear / dt + 1e-9))     # the scatter is a Gaussian cut off at 4 sd (the reviewer's decision)
            w = np.exp(-0.5 * (np.arange(-r, r + 1) * dt / smear) ** 2)
            if r > 0 and abs(r * dt - 4 * smear) < 1e-9:
                w[0] *= 0.5; w[-1] *= 0.5               # the end points at 4 sd stand for half a step (as a move rounded to 4 sd)
            self._cache[key] = torch.as_tensor(w / w.sum(), dtype=F32, device=self.dev)
        return self._cache[key]

    def post(self, lev, li, gi, smear=0.0):
        """Time smoothing on the natural grid (the look's own integration, and the model's smear if given), then the
        target hop. lev [..., nf, ncell_nat] (the global grid)."""
        g = self.looks[li].groups[gi]
        sd = math.sqrt(g["smooth"] ** 2 + smear ** 2) * SR / g["hop_nat"]        # in cells
        if sd >= 0.25:
            lev = gauss_smooth(lev, sd)
        r = g["hop"] // g["hop_nat"]
        return lev[..., ::r] if r > 1 else lev

    # ---- the audio
    def audio(self, y):
        """y [T] or [C, T] real -> {li: [levels per group [nf, ncell] (target grid)]}."""
        y = torch.as_tensor(np.asarray(y), dtype=F32, device=self.dev)
        y1 = y.reshape(-1, y.shape[-1])[:, :self.T]
        X = torch.fft.rfft(y1, self.n)
        out = {}
        for li, l in enumerate(self.looks):
            out[li] = [self.post(self.band(X, self.n, li, gi), li, gi) for gi in range(len(l.groups))]
        if y.dim() == 1:
            out = {li: [v[0] for v in vv] for li, vv in out.items()}
        return out

    def floor(self, sigma2):
        """The floor's expected level on the target grid, with the share of each window inside [0, T). sigma2: a
        variance per sample, or [7] per octave band of stage2.OCT (band edges at the geometric means)."""
        out = {}
        s2 = np.atleast_1d(np.asarray(sigma2, float))
        for li, l in enumerate(self.looks):
            out[li] = []
            for gi, g in enumerate(l.groups):
                if len(s2) == 1:
                    lv = self.floor_level(li, gi, float(s2[0])).float()
                else:
                    idx, G, L, S = self._gidx(self.n, li, gi)
                    f = idx.double() * SR / self.n
                    edges = torch.as_tensor(np.array([125, 250, 500, 1000, 2000, 4000, 8000])[1:] / np.sqrt(2), device=self.dev, dtype=F64)
                    b = torch.bucketize(f, edges)
                    v = torch.as_tensor(s2, device=self.dev, dtype=F64)[b]
                    lv = ((G.double() ** 2) * v).sum(1).float() / self.n
                out[li].append(lv[:, None] * self.edge_share(li, gi))
        return out

    def edge_share(self, li, gi):
        """[nf, ncell] (target grid): the share of each cell's energy window (sd st / sqrt 2) inside the clip [0, T)."""
        key = ("share", li, gi)
        if key not in self._cache:
            g = self.looks[li].groups[gi]
            t = torch.arange(self.n // g["hop"], device=self.dev, dtype=F64) * g["hop"] / SR
            s = torch.as_tensor(g["st"] / math.sqrt(2), device=self.dev)[:, None]
            Ts = self.T / SR
            share = 0.5 * (torch.erf((Ts - t[None, :]) / (s * math.sqrt(2))) - torch.erf((0 - t[None, :]) / (s * math.sqrt(2))))
            self._cache[key] = share.float()
        return self._cache[key]

    def zeros(self, extra=()):
        return {li: [torch.zeros(extra + (len(g["ix"]), self.n // g["hop_nat"]), dtype=F32, device=self.dev) for g in l.groups]
                for li, l in enumerate(self.looks)}

    def finish(self, acc, smear=0.0):
        """Natural-grid accumulators (model side) -> target grid, smeared."""
        return {li: [self.post(a, li, gi, smear) for gi, a in enumerate(v)] for li, v in acc.items()}

    # ---- frames: columns living in [s0, s0 + n_loc) of the global time line
    def add_frames(self, acc, X, nloc, s0, scale=None, fmin=None, fmax=None, looks=None, smear=0.0, sid=None):
        """X [B, nloc] spectra of B frames starting at global samples s0 [B] (multiples of hmax); their levels (times
        scale [B], summed over B) are added into acc (natural grid). Only filters within fmin..fmax (plus their
        support) are computed. smear > 0: each frame's levels are its expectation under the strike's time moved by
        N(0, smear^2) (band), so finish() must then be called with smear 0."""
        s0 = np.asarray(s0, np.int64)
        assert np.all(s0 % self.hmax == 0)
        if self.ps is not None and sid is not None:
            return self._add_frames_ps(X, nloc, s0, scale, np.asarray(sid, np.int64), fmin, smear)
        for li, l in enumerate(self.looks):
            if looks is not None and li not in looks:
                continue
            for gi, g in enumerate(l.groups):
                rows = None
                if fmin is not None:
                    sel = (g["fc"] + SUPPORT * g["sf"] >= fmin) & (g["fc"] - SUPPORT * g["sf"] <= fmax)
                    if not sel.any():
                        continue
                    rows = torch.as_tensor(np.nonzero(sel)[0], device=self.dev)
                idx_, G_, L_, S_ = self._gidx(nloc, li, gi)
                nfr = len(g["ix"]) if rows is None else len(rows)
                fk = (3 * self.fine_k(g, smear) // g["k"]) if smear > 0 else 1
                per = max(1, int((1 << 26) // max(nfr * L_ * fk, 1)))   # bound the band's working set
                lev = torch.cat([self.band(X[b0:b0 + per], nloc, li, gi, rows, smear) for b0 in range(0, X.shape[0], per)], 0) \
                    if X.shape[0] > per else self.band(X, nloc, li, gi, rows, smear)  # [B, nf', nloc/hn]
                if scale is not None:
                    lev = lev * scale.to(lev.dtype)[:, None, None]
                hn = g["hop_nat"]
                nc = nloc // hn
                ng = self.n // hn
                off = torch.as_tensor(s0 // hn, device=self.dev)[:, None] + torch.arange(nc, device=self.dev)[None, :]   # [B, nc]
                ok = (off >= 0) & (off < ng)
                offc = torch.where(ok, off, torch.zeros_like(off))
                lev = lev * ok[:, None, :].to(lev.dtype)
                if rows is None and not (lev.requires_grad or acc[li][gi].requires_grad):
                    acc[li][gi].index_add_(1, offc.reshape(-1), lev.permute(1, 0, 2).reshape(lev.shape[1], -1))
                elif rows is None:
                    acc[li][gi] = acc[li][gi].index_add(1, offc.reshape(-1), lev.permute(1, 0, 2).reshape(lev.shape[1], -1))
                else:
                    sub = torch.zeros(len(rows), ng, dtype=lev.dtype, device=self.dev)
                    sub.index_add_(1, offc.reshape(-1), lev.permute(1, 0, 2).reshape(lev.shape[1], -1))
                    acc[li][gi] = acc[li][gi].index_add(0, rows, sub)
        return acc

    def _add_frames_ps(self, X, nloc, s0, scale, sid, fmin, smear):
        """Per-strike levels and time derivatives into self.ps (no smear, every filter, the natural grid)."""
        assert fmin is None and smear <= 0, "per-strike buffers: every filter, no smear"
        for li, l in enumerate(self.looks):
            for gi, g in enumerate(l.groups):
                idx_, G_, L_, S_ = self._gidx(nloc, li, gi)
                per = max(1, int((1 << 25) // max(len(g["ix"]) * L_, 1)))
                hn = g["hop_nat"]
                nc, ng = nloc // hn, self.n // hn
                bufE = self.ps["E"][li][gi]                                     # [nf, ns, ng]
                bufD = self.ps["D"][li][gi] if self.ps.get("D") is not None else None
                nf = bufE.shape[0]
                for b0 in range(0, X.shape[0], per):
                    if bufD is not None:
                        lev, dlev = self.band_d(X[b0:b0 + per], nloc, li, gi)
                    else:
                        lev, dlev = self.band(X[b0:b0 + per], nloc, li, gi), None
                    if scale is not None:
                        sc_ = scale[b0:b0 + per].to(lev.dtype)[:, None, None]
                        lev = lev * sc_
                        dlev = dlev * sc_ if dlev is not None else None
                    off = torch.as_tensor(s0[b0:b0 + per] // hn, device=self.dev)[:, None] + torch.arange(nc, device=self.dev)[None, :]
                    ok = (off >= 0) & (off < ng)
                    flat = torch.as_tensor(sid[b0:b0 + per], device=self.dev)[:, None] * ng + torch.where(ok, off, torch.zeros_like(off))
                    okf = ok[:, None, :].to(lev.dtype)
                    bufE.view(nf, -1).index_add_(1, flat.reshape(-1), (lev * okf).permute(1, 0, 2).reshape(nf, -1))
                    if bufD is not None:
                        bufD.view(nf, -1).index_add_(1, flat.reshape(-1), (dlev * okf).permute(1, 0, 2).reshape(nf, -1))
        return None

    # ---- cell bookkeeping
    def cell_meta(self):
        """Per look: (fc [n], t [n] s, weight [n], valid [n] bool) flattened in the order of flat()."""
        out = {}
        for li, l in enumerate(self.looks):
            fcs, ts, ws, vs = [], [], [], []
            for g in l.groups:
                nc = self.n // g["hop"]
                t = np.arange(nc) * g["hop"] / SR
                fcs.append(np.repeat(g["fc"], nc))
                ts.append(np.tile(t, len(g["fc"])))
                ws.append(np.repeat(g["weight"], nc))
                vs.append(np.tile(t < self.T / SR, len(g["fc"])))
            out[li] = tuple(np.concatenate(v) for v in (fcs, ts, ws, vs))
        return out

    @staticmethod
    def flat(lv):
        return torch.cat([v.reshape(-1) for v in lv])


def gauss_smooth(x, sd):
    """Gaussian smoothing along the last axis (sd in samples), zero padded."""
    r = int(math.ceil(4 * sd))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=F64) / sd) ** 2)
    k = (k / k.sum()).to(x.dtype)
    sh = x.shape
    y = torch.nn.functional.conv1d(x.reshape(-1, 1, sh[-1]), k[None, None, :], padding=r)
    return y.reshape(sh)


def is_div(Y, E, w=None):
    """Itakura-Saito per cell: r - log r - 1 with r = Y / E (both > 0)."""
    r = Y / E
    d = r - torch.log(r) - 1.0
    return d if w is None else d * w


def time_patches(t, t0=0.020):
    """The stretch of time of every cell, t [n] seconds since the event: 0 before it, 1 up to t0, then stretches each twice as long as the last."""
    return np.where(t < 0, 0, np.where(t < t0, 1, 2 + np.floor(np.log2(np.maximum(t, t0) / t0)))).astype(np.int64)


class Tolerant:
    """The same comparison for a model that is only right to within some dB (runs/spec_notes/loud_map). is_div takes every deviation for chance, and a misfit that
    scatters evenly in dB then lifts the level (the mean of r is 1 only for a level s^2 / 2 nepers too high). Here the cells of a patch (a filter, a strike, a
    stretch of time) share an error of the model, level = E exp(u), u normal with sd s x the patch's share of sound over the noise floor, integrated out by
    Laplace's approximation. s = 0 is is_div, to the constant; with s large the cost is (the patch's error in dB)^2, even in dB. s is fitted by the same
    likelihood (fit_s). Notes also differ from strike to strike, and that is chance the expected level knows of: it is their mean, and their mean in dB lies under it (0.2 dB
    early in a note, 2 dB at its end: runs/spec_notes/loud_map, loud_short). strikes() takes that shortfall and its spread, read off the model's own members: u then has the
    shortfall for its centre and the two variances added. stat "mean": the patch is read by the mean of r; "sums": by sum A / sum E, so that within a patch the pattern in time is not read.

    patch [n]: every cell's patch; w [n]: the weights (a patch's sum is its number of independent readings); fl [n]: the noise floor."""

    def __init__(self, patch, w, fl, stat="mean"):
        self.stat, self.n0, self.ix = stat, len(w), torch.nonzero(w > 0)[:, 0]
        self.b = torch.unique(patch[self.ix], return_inverse=True)[1]
        self.nb = int(self.b.max()) + 1
        self.w = w[self.ix].double()
        self.Fl_cells = fl[self.ix].double()
        self.W, self.Fl = self._sum(self.w), self._sum(self.w * self.Fl_cells)
        self.s, self.v = 0.0, None
        self.c = self.t2 = torch.zeros(self.nb, dtype=F64, device=w.device)

    def _sum(self, x):
        return torch.zeros(self.nb, dtype=F64, device=x.device).index_add_(0, self.b, x)

    def _read(self, A, E):
        """(R, the term of log E) per patch."""
        if self.stat == "sums":
            Em = self._sum(self.w * E)
            return self._sum(self.w * A) / Em, self.W * torch.log(Em / self.W)
        return self._sum(self.w * A / E) / self.W, self._sum(self.w * torch.log(E))

    def share(self, pairs):
        """[nb] the share of sound in a patch, the recording's or the model's, whichever is larger, at the pairs [(A, E)] given."""
        o = torch.zeros(self.nb, dtype=F64, device=self.w.device)
        for A, E in pairs:
            for X in (A, E):
                o = torch.maximum(o, 1 - self.Fl / self._sum(self.w * X[self.ix].double()))
        return o

    def strikes(self, members, share):
        """members: the levels [n] of every member of the prediction in turn (an iterable), each times its share, without the floor; share [M, nb] (0: the patch's strike has no
        such member; a patch's shares add to 1). Each member is read as a note against the others."""
        L = [m[self.ix].double() for m in members]
        E, fl = sum(L), self.Fl_cells
        c, c2, n = 0.0, 0.0, 0.0
        for l, p in zip(L, share):
            on = (p > 0) & (p < 1 - 1e-6)
            q = torch.where(on, p, torch.full_like(p, 0.5))
            d = torch.log(self._read(l / q[self.b] + fl, (E - l).clamp(min=0) / (1 - q)[self.b] + fl)[0])
            p = torch.where(on, p, torch.zeros_like(p))
            c, c2, n = c + p * d, c2 + p * d * d, n + p
        n = n.clamp(min=1e-9)
        self.c, self.t2 = c / n, (c2 / n - (c / n) ** 2).clamp(min=0)

    @staticmethod
    def _best(R, W, v):
        """y = W v R exp(-u) at the likeliest u, u = y - W v: the root of y + log y = log(W v R) + W v."""
        x = torch.log((W * v * R).clamp(min=1e-300)) + W * v
        z = torch.where(x > 1, torch.log((x - torch.log(x.clamp(min=1.0))).clamp(min=0.5)), x - 0.5)
        for _ in range(8):
            y = torch.exp(z)
            z = z - (y + z - x) / (y + 1)
        return torch.exp(z)

    def _cost(self, R, v):
        """Per patch, the cost of its mean ratio R but for the term of log E, and y. The centre c of u is taken out of R first."""
        R = R * torch.exp(-self.c)
        y = self._best(R, self.W, v)
        u = y - self.W * v
        return y / v + self.W * u + u * u / (2 * v) + 0.5 * torch.log1p(y), y

    def fit_s(self, pairs, s=None, lo=0.02, hi=3.0, by=None, spread=0.7):
        """Sets the patches' shares of sound at these pairs [(A, E)] and s (nepers of power; None: the likeliest, by golden section on its logarithm).
        by [nb]: a group per patch (its filter): then every group has its own s, the likeliest under a normal prior on log s around the whole's, sd `spread` (a guess, a
        factor of two: it matters only to groups with few sounding patches)."""
        q = self.share(pairs) ** 2
        R = [self._read(A[self.ix].double(), E[self.ix].double())[0] for A, E in pairs]
        var = lambda s: (s * s * q + self.t2).clamp(min=1e-9)
        if s is None:
            f = lambda l: sum(float(self._cost(r, var(math.exp(l)))[0].sum()) for r in R)
            a, b, g = math.log(lo), math.log(hi), (math.sqrt(5) - 1) / 2
            c, d = b - g * (b - a), a + g * (b - a)
            fc, fd = f(c), f(d)
            while b - a > 0.01:
                if fc < fd:
                    b, d, fd = d, c, fc
                    c = b - g * (b - a)
                    fc = f(c)
                else:
                    a, c, fc = c, d, fd
                    d = a + g * (b - a)
                    fd = f(d)
            s = math.exp(0.5 * (a + b))
        self.s, self.q, self.v = s, q, var(s)
        if by is not None:
            ls, n = torch.linspace(math.log(s) - 2.4, math.log(s) + 2.4, 33, dtype=F64, device=q.device), int(by.max()) + 1
            c = torch.stack([torch.zeros(n, dtype=F64, device=q.device).index_add_(0, by, sum(self._cost(r, var(math.exp(l)))[0] for r in R)) for l in ls.tolist()])
            self.sb = torch.exp(ls[(c + (0.5 * ((ls - math.log(s)) / spread) ** 2)[:, None]).argmin(0)])[by]
            self.v = var(self.sb)
        # what the sounding patches still say about their level, as a share of what the old cost takes them to say
        self.kept = float((q * self.W / (1 + self.W * self.v)).sum() / (q * self.W).sum())
        return s

    def _best_log(self, a):
        """The term of log E at E = the recording: a constant of the model."""
        return self._sum(self.w * torch.log(a))

    def errors(self, A, E):
        """[nb] every patch's likeliest u against its centre (nepers; the recording over the model)."""
        R = self._read(A[self.ix].double(), E[self.ix].double())[0] * torch.exp(-self.c)
        return self._best(R, self.W, self.v) - self.W * self.v

    def cost(self, A, E, grad=True, per_patch=False):
        """(the cost, a float, or [nb] per patch; its gradient by E [n], or None)."""
        a, e = A[self.ix].double(), E[self.ix].double()
        R, le = self._read(a, e)
        c, y = self._cost(R, self.v)
        c = c + le - self._best_log(a) - self.W
        tot = c if per_patch else float(c.sum())
        if not grad:
            return tot, None
        k = (y / (self.v * R) + 0.5 * y / (R * (1 + y) ** 2)) / self.W                      # d cost / d R over the patch's weight (the centre falls out: y is R's): near exp(-u)
        if self.stat == "sums":
            g = (self.W / self._sum(self.w * e) * (1 - R * k))[self.b]
        else:
            g = (1 - k[self.b] * a / e) / e
        out = torch.zeros(self.n0, dtype=F32, device=A.device)
        out[self.ix] = (self.w * g).float()
        return tot, out


class Repeating(Tolerant):
    """Tolerant, with the part of the model's error that repeats learnt in place of tolerated (runs/spec_notes/loud_repeat): the expected level of a place (a filter, a stretch
    of time, a strike's velocity) is E exp(share x f), and f has a normal prior: a part the same for all velocities (sd sc) and one that moves with velocity (sd sv,
    correlation exp(-steps / lv)), both correlated over the stretches (exp(-|doublings| / lt)); filters on their own. What is left, per strike, is Tolerant's error (sr).
    joint() gives the cost with f at its best for these levels, so its gradient by the levels is the whole one; fit_prior() sets the five numbers by the evidence.

    Chance is counted as a tone in noise has it: a patch's readings scatter by (1 - share^2) / W, not 1 / W. Tolerant can do without (a patch's own bias is small beside s); here all
    strikes share f and would agree on the bias (planted notes 2 dB off: runs/spec_notes/loud_learnt_known).

    place(): row [nb] every patch's filter, col [nb] its column; vel, pos [ncol] the columns' velocity step and place in time (doublings); columns without a patch are
    predicted from the others."""
    NAMES, LOW, HIGH = ("sc", "sv", "lv", "lt", "sr"), (0.02, 0.02, 0.1, 0.3, 0.02), (3.0, 3.0, 30.0, 30.0, 3.0)

    def place(self, row, col, vel, pos, nrow):
        dev = self.w.device
        self.at, self.shape = row * len(vel) + col, (nrow, len(vel))
        v, p = (torch.as_tensor(x, dtype=F64, device=dev) for x in (vel, pos))
        self.dv, self.dp = (v[:, None] - v[None]).abs(), (p[:, None] - p[None]).abs()
        self.f = torch.zeros(self.shape, dtype=F64, device=dev)
        kind = np.unique(np.stack([np.asarray(pos, float)], 1), axis=0, return_inverse=True)[1].reshape(-1)
        self.spot = row * (int(kind.max()) + 1) + torch.as_tensor(kind, device=dev)[col]                    # the patch's filter and stretch, whatever the strike
        self.c0, self.p, self.W0 = self.c, None, self.W
        assert self.stat == "sums"

    def share(self, pairs):
        """As Tolerant's, but the recording's share is read from all the strikes of a filter and stretch together. Read patch by patch, a patch of noise has a share only when
        the noise happens to be loud; those patches alone then vote on f, f comes out positive in filters with nothing in them, is carried to the filter's other
        patches, and the model's level comes down to make room: 1.0-1.2 dB where nothing is wrong (runs/spec_notes/loud_drift). Two standard errors of chance are taken
        off the pooled level, so that noise alone has no share (two: a guess)."""
        o = Tolerant.share(self, [(E, E) for _, E in pairs])
        s = lambda x: torch.zeros(int(self.spot.max()) + 1, dtype=F64, device=x.device).index_add_(0, self.spot, x)
        a = sum(s(self._sum(self.w * A[self.ix].double())) for A, _ in pairs) / len(pairs)
        a = a * (1 - 2 / torch.sqrt(s(self.W0) * len(pairs)).clamp(min=2.0))
        return torch.maximum(o, (1 - s(self.Fl) / a.clamp(min=1e-30))[self.spot].clamp(min=0))

    def _best_log(self, a):
        return self.W * torch.log(self._sum(self.w * a) / self.W)

    def _grid(self, x):
        return torch.zeros(self.shape[0] * self.shape[1], dtype=F64, device=x.device).index_add_(0, self.at, x).reshape(self.shape)

    def _kernel(self, p):
        sc, sv, lv, lt = (math.exp(x) for x in p[:4])
        return (sc ** 2 + sv ** 2 * torch.exp(-self.dv / lv)) * torch.exp(-self.dp / lt)

    def _solve(self, K, H, b):
        """((1/K + H)^-1 b, the factor's log determinant of 1 + H^.5 K H^.5) per row."""
        h = H.sqrt()
        B = h[:, :, None] * K[None] * h[:, None, :]
        B.diagonal(dim1=1, dim2=2).add_(1.0)
        L = torch.linalg.cholesky(B)
        Kb = b @ K
        x = torch.cholesky_solve((h * Kb)[:, :, None], L)[:, :, 0]
        return b - h * x, 2 * torch.log(L.diagonal(dim1=1, dim2=2)).sum(1)

    def fit_prior(self, pairs, p=None, most=200):
        """The shares of sound, the five numbers (p: their logarithms, given; else by the evidence, the errors taken as normal) and f at these pairs [(A, E)]."""
        from scipy.optimize import minimize
        self.q = self.share(pairs).clamp(min=0) ** 2
        self.ro = self.q.sqrt()
        self.W = self.W0 / (1 - self.q + 1e-3)
        low, var = torch.digamma(self.W) - torch.log(self.W), torch.polygamma(1, self.W)                    # of the logarithm of a mean of W readings
        e = [torch.log(self._read(A[self.ix].double(), E[self.ix].double())[0].clamp(min=1e-30)) - self.c0 - low for A, E in pairs]
        on = self.q > 0.01
        lo, hi = np.log(self.LOW), np.log(self.HIGH)

        def parts(p):
            n = math.exp(2 * p[4]) * self.q + self.t2 + var
            H = len(e) * self._grid(torch.where(on, self.q / n, 0.0))
            return n, H

        def ev(p):
            if (p < lo - 1e-9).any() or (p > hi + 1e-9).any():
                return 1e15
            n, H = parts(p)
            b = self._grid(torch.where(on, self.ro * sum(e) / n, 0.0))
            K = self._kernel(p)
            a, ld = self._solve(K, H, b)
            own = sum(torch.where(on, x * x / n + torch.log(n), 0.0).sum() for x in e)
            return 0.5 * float(own - (b * (a @ K)).sum() + ld.sum())
        if p is None:
            x0 = np.log([0.8, 0.4, 1.5, 3.0, 0.3]) if self.p is None else self.p
            S = np.clip(np.stack([x0] + [x0 + (0.5 if self.p is None else 0.15) * np.eye(5)[i] * (-1 if x0[i] + 0.5 > hi[i] else 1) for i in range(5)]), lo, hi)
            r = minimize(ev, S[0], method="Nelder-Mead", options=dict(initial_simplex=S, maxiter=most, xatol=0.02, fatol=0.5))
            p = np.clip(r.x, lo, hi)
        self.p, self.K, self.s = np.asarray(p), self._kernel(p), math.exp(p[4])
        self.v = (self.s ** 2 * self.q + self.t2).clamp(min=1e-9)
        n, H = parts(self.p)
        a, _ = self._solve(self.K, H, H)
        tot = float((self.q * self.W0).sum()) * len(pairs)
        self.kept = float((H * (1 - a @ self.K)).sum()) / tot                                   # the say on a level common to all the strikes
        self.say = float((self.q * self.W / (1 + self.W * self.v)).sum() / (self.q * self.W0).sum())    # the say of a strike once f is known
        return {q: math.exp(x) for q, x in zip(self.NAMES, self.p)}

    def joint(self, pairs, grad=True):
        """(the cost of these pairs [(A, E)] with f at its best, [the gradient by each E] or None). Leaves f, and the patches' centres at it."""
        R = [self._read(A[self.ix].double(), E[self.ix].double())[0] for A, E in pairs]
        f = self.f
        for _ in range(15):
            self.c = self.c0 + self.ro * f.reshape(-1)[self.at]
            G = H = 0.0
            for r in R:
                y = self._best(r * torch.exp(-self.c), self.W, self.v)
                G = G + self.W - y / self.v - 0.5 * y / (1 + y) ** 2
                H = H + y / (self.v * (1 + y))
            G, H = self._grid(self.ro * G), self._grid(self.q * H)
            a, _ = self._solve(self.K, H, H * f - G)
            new = a @ self.K
            d, f = float((new - f).abs().max()), new
            if d < 1e-5:
                break
        self.f, self.a = f, a
        add = self.ro * f.reshape(-1)[self.at]
        self.c = self.c0 + add
        tot, out = 0.5 * float((a * f).sum()) + len(pairs) * float((self.W * add).sum()), []
        for A, E in pairs:
            c, g = self.cost(A, E, grad)
            tot += c
            out.append(g)
        return tot, out

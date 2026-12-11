"""The fast version of spec_model.expected (no time blur): the model's expected level per cell from closed-form spectra.

The reference (pianonn/spec_model.py, pianonn/spec_loss.py) renders every column of every partial at 24 kHz and filters
it. Here nothing is rendered. A mode phi(n) = exp(lam n) rise(n) damper(n), gated to the clip, has an exact spectrum
    X(w) = [Qf - R](w) + exp(lam er) exp(-i w er) [Qd - Qf](w) - (the gate at the clip's end),
    Qf = 1 / (1 - exp(lam - i w)),  Qd = 1 / (1 - exp(lam - damp / SR - i w)),  R the 1 ms rise (three finite geometric sums),
so a cell is the inverse transform of (filter x path x X) over the few bins the filter passes, folded straight to the
cells' rate. The strike's time is a phase, so it is exact to the sample. Strikes are batched, not looped.

What is approximated (the sizes are measured in runs/spec_loss/h*):
  * a filter more than DFAR of its sd away from a partial (quarter-tone and ERB looks) gets the partial's onset and
    key-up as two short pulses of the right energy (PULSE), not its waveform;
  * a wide filter (8 sd > WIDE Hz) is exact up to TE after the strike; after it only +-WHALF Hz around each partial is
    kept and the rest's energy is added back as pulses; the coarse filters with cells shorter than HOP_LATE samples are
    read every HOP_LATE samples after TE and joined by a cubic;
  * before TE each partial keeps the columns that hold 1 - RANK_TOL of its energy there.

The PyTorch code here is the definition; with FUSED the same plan runs through the kernels of pianonn/spec_cuda.py.
"""

import math

import numpy as np
import torch
import torch.utils.checkpoint

from . import spec_cuda, spec_loss as sl, spec_model as sm, stage2 as st2

SR = sl.SR
F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128
KM = 8                       # modes per partial at most (the bank's)
DFAR = 24.0                  # sd of the filter: beyond it a partial counts as far
DLATE = 5.0                  # the same for wide filters after TE (inside the +-WHALF band)
WIDE = 600.0                 # Hz: filters with 8 sd wider than this are "wide"
WHALF = 1200.0               # Hz kept on each side of a partial in wide filters after TE
TE0, TE1 = 0.100, 0.120      # s: the early frame hands over to the late one between these times after the onset
RANK_TOL = 1e-3
EARLY_PRE = 0.060            # s of it before the onset (the coarse filters read it from EARLY_PRE_C on: their ringing wraps in it)
EARLY_PRE_C = 0.030
ERB_ST = 0.090               # a partial on the edge of a filter's support (4 sd, cut hard) rings before the onset: the narrow ERB frames' reach
NE = 8192                    # the early frame
HOP_LATE = 8                 # samples
FUSED = True
PULSE_S = 2.0                # s of the pulses' response kept
START_PATH_S = 2.4           # s of the path the start is sent through
RCH = 5.5                    # a filter's reach in sd of its window
EDGE_AFTER = 3.0             # s after the onset that ringing is followed
LATE_GUARD = 0.05            # s: the kept band's edge rings before the onset, this keeps it from wrapping
GUARD = 0.5                  # s added to those filters' frames, so that the ringing does not wrap into the cells read
SPLIT_SF = 100.0             # Hz: in a filter wider than this the rise's splash is two pulses, at its two ends
EDGE_ST = 0.060              # narrow filters cut at 0 Hz (g0 > 1e-3) ring as 1 / t: frames of this window's reach, beyond it 1 / t^2
RISE = sm.RISE_N
QN = 17                      # nodes per filter for the far energies
TWO_PI = 2 * math.pi


def _nfft(x, mult):
    """The smallest 2^a or 3 2^b that is >= x and a multiple of mult (a power of two)."""
    p = sl.pow2ceil(max(x, mult))
    q = 3 * (p // 4)
    return q if (q >= x and q % mult == 0) else p


def _cis(num, n):
    """exp(-2 pi i num / n), num an integer tensor (exact phase)."""
    a = (torch.remainder(num, n).to(F32)) * (-TWO_PI / n)
    return torch.complex(torch.cos(a), torch.sin(a))


def _expm1c(a, b):
    """exp(a + ib) - 1 without cancellation near 0 (a, b real tensors)."""
    ea = torch.expm1(a)
    s = torch.sin(b * 0.5)
    return torch.complex(ea * torch.cos(b) - 2 * s * s, (ea + 1) * torch.sin(b))


def _wrap(x):
    return x - TWO_PI * torch.round(x / TWO_PI)


def taper(x):
    """The band kept around a partial: 1 up to 3/4 of WHALF, a raised cosine down to 0 at WHALF (x = offset / WHALF)."""
    u = torch.clamp((x.abs() - 0.75) / 0.25, 0.0, 1.0)
    return 0.5 + 0.5 * torch.cos(math.pi * u)


def chi(tau):
    """0 up to TE0, 1 from TE1 on (tau in s)."""
    u = torch.clamp((tau - TE0) / (TE1 - TE0), 0.0, 1.0)
    return 0.5 - 0.5 * torch.cos(math.pi * u)


class Filters:
    """Every filter of the looks in one list, in the order of Engine.flat per look, with its place in one flat vector."""

    def __init__(self, E):
        self.E = E
        fc, sf, st, hop, li_, rows = [], [], [], [], [], []
        for li, l in enumerate(E.looks):
            for gi, g in enumerate(l.groups):
                assert g["hop"] == g["hop_nat"] and g["smooth"] == 0, "the fast version has no time blur"
                fc += list(g["fc"]); sf += list(g["sf"]); st += list(g["st"])
                hop += [g["hop"]] * len(g["ix"]); li_ += [li] * len(g["ix"]); rows += [(li, gi, r) for r in range(len(g["ix"]))]
        self.fc, self.sf, self.st = np.array(fc), np.array(sf), np.array(st)
        self.hop, self.li, self.rows = np.array(hop), np.array(li_), rows
        self.nc = E.n // self.hop
        self.base = np.concatenate([[0], np.cumsum(self.nc)])
        self.ntot = int(self.base[-1])
        self.base = self.base[:-1]
        self.name = np.array([E.looks[i].name for i in self.li])
        self.wide = 8 * self.sf > WIDE
        self.coarse = self.name == "coarse"
        self.g0 = np.exp(-self.fc ** 2 / (2 * self.sf ** 2)) * (self.fc <= sl.SUPPORT * self.sf)     # what passes at 0 Hz: cut there
        self.edge = self.g0 > 1e-3
        self.ste = np.where(self.edge & ~self.wide, np.maximum(self.st, EDGE_ST), self.st)           # the window's sd for the frames' reach
        self.ste = np.where((self.name == "erb") & ~self.wide, np.maximum(self.ste, ERB_ST), self.ste)
        # the grids the coarse filters of short cells are summed on after TE, behind the cells in the same vector
        late = self.coarse & self.wide & (self.hop < HOP_LATE)
        self.hop_l = np.where(late, HOP_LATE, self.hop)
        self.nc_l = E.n // self.hop_l
        ext = np.cumsum(np.where(late, self.nc_l, 0))
        self.base_l = np.where(late, self.ntot + ext - self.nc_l, self.base)
        self.late_ix = np.nonzero(late)[0]
        self.next = self.ntot + int(ext[-1])
        self.look_slice = {}
        for li in range(len(E.looks)):
            ix = np.nonzero(self.li == li)[0]
            self.look_slice[li] = (int(self.base[ix[0]]), int(self.base[ix[-1]] + self.nc[ix[-1]]))

    def unflatten(self, v):
        """flat [ntot] -> {li: [level per group [nf, ncell]]} (the reference's output form)."""
        out = {}
        for li, l in enumerate(self.E.looks):
            a, _ = self.look_slice[li]
            out[li] = []
            for g in l.groups:
                m = len(g["ix"]) * (self.E.n // g["hop"])
                out[li].append(v[a:a + m].reshape(len(g["ix"]), -1))
                a += m
        return out

    def flat_looks(self, v):
        return {li: v[a:b] for li, (a, b) in self.look_slice.items()}


class Bank:
    """The partials of a set of keys, padded to KM modes: constants on the device."""

    def __init__(self, keys, dev, P=None):
        self.keys = [int(k) for k in sorted(set(keys))]
        self.dev = dev
        kd = [sm.key_data(k) for k in self.keys]
        self.kd = kd
        self.ncl = np.array([len(x.clusters) for x in kd])
        self.p0 = np.concatenate([[0], np.cumsum(self.ncl)])
        n = int(self.p0[-1])
        f, rate, K = np.zeros((n, KM)), np.ones((n, KM)), np.zeros(n, int)
        L, Le = np.zeros((n, KM, KM), complex), np.zeros((n, KM, KM), complex)
        self.kidx, self.re, self.nm = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)             # key, early columns, modes
        t = np.linspace(0, TE1 + 0.03, 160)
        for a, x in enumerate(kd):
            lo = P.lam_override.get(self.keys[a]) if P is not None else None
            fr, ff = (x.rate, x.f) if lo is None else (-np.asarray(lo).real * SR, np.asarray(lo).imag * SR / TWO_PI)
            for ci, c in enumerate(x.clusters):
                ix, L0 = x.mix[c]
                i = self.p0[a] + ci
                m, r = L0.shape
                assert m <= KM
                self.kidx[i], K[i], self.nm[i] = a, r, m
                f[i] = ff[ix].mean()
                f[i, :m], rate[i, :m] = ff[ix], fr[ix]
                L[i, :r, :m] = L0.T
                if r == 0:
                    continue
                U = np.exp(np.outer(t, -fr[ix] + 2j * np.pi * (ff[ix] - ff[ix].mean()))) @ L0
                Ev = (np.abs(U) ** 2).sum(1)
                Es = np.convolve(np.pad(Ev, 20, mode="edge"), np.ones(41) / 41, "valid")
                _, s, Vh = np.linalg.svd(U / np.sqrt(Es)[:, None], full_matrices=False)
                left = 1 - np.cumsum(s ** 2) / np.sum(s ** 2)
                q = int(np.argmax(left < RANK_TOL)) + 1 if np.any(left < RANK_TOL) else r
                Le[i, :q, :m] = (L0 @ Vh[:q].conj().T).T
                self.re[i] = q
        self.n, self.K = n, K
        self.fcen = np.array([f[i].mean() for i in range(n)])
        self.flo, self.fhi = f.min(1), f.max(1)
        self.f = torch.as_tensor(f, device=dev)
        self.rate = torch.as_tensor(rate, device=dev)
        self.L = torch.as_tensor(L, device=dev)
        self.Le = torch.as_tensor(Le, device=dev)
        self.damp = torch.as_tensor(np.array([x.damp for x in kd])[self.kidx] / SR, device=dev)
        self.kidx_t = torch.as_tensor(self.kidx, device=dev)

    def params(self, P):
        """The trained numbers as flat tensors: lvl [np], dec [np], att [nk, NB]."""
        return (torch.cat([P.lvl[k] for k in self.keys]), torch.cat([P.dec[k] for k in self.keys]), torch.stack([P.att[k] for k in self.keys]))


def strike_numbers(clip, lvl, att, lvl_sp=None, att_s=None):
    """Per (strike, partial) the log level, per strike the start's log gains: the key's plus the strike's own when given."""
    l, a = lvl[clip.sp_p_t], att[clip.key_ix_t]
    return (l if lvl_sp is None else l + lvl_sp), (a if att_s is None else a + att_s)


def _tables(a, dw):
    """Qf - R, Qf for modes with real part a [..., 1] and frequency offset dw [..., nb] = 2 pi (f_mode - f_bin) / SR (float32).
    Qf - R as one product (with th = pi / RISE): (1 + q^RISE) (1 - cos th) q (1 + q) / (2 (1 - q) (1 - q e^{i th}) (1 - q e^{-i th})).
    Written as the difference it loses everything far from the mode, where the two nearly cancel (a hiss 100 dB below
    the partial, found in the 10,954 Hz ERB filter, 2026-12-09)."""
    th = math.pi / RISE
    e1 = _expm1c(a, dw)
    Qf = -1.0 / e1
    q = e1 + 1.0
    qr = _expm1c(RISE * a, _wrap(RISE * dw)) + 2.0
    A = qr * q * (1.0 + q) * Qf / (_expm1c(a, dw + th) * _expm1c(a, dw - th)) * math.sin(th / 2) ** 2
    return A, Qf


def _damped(damp, a, dw, Qf):
    """Qd and Qd - Qf (as a product, not a difference); damp per sample, broadcast against a."""
    Qd = -1.0 / _expm1c(a - damp, dw)
    q = _expm1c(a, dw) + 1.0
    return Qd, q * torch.expm1(-damp) * Qd * Qf


class Chunk:
    """One batch of partials' spectra and the filters read from them (built once per clip; no trained number in it)."""
    pass


class Clip:
    """Everything about a clip's strikes that does not depend on the trained numbers nor on the strikes' offsets.

    E: the reference Engine (its looks and grid); S: sm.Strikes; P: sm.Params (its keys, structure and start options);
    path: None, [L] or [R, L] per register. mem: bytes a batch's spectra may take."""

    def __init__(self, E, P, S, path=None, mem=200e6, bank=None, fused=None, parent=None, per_strike=False):
        self.fused = (FUSED if fused is None else fused) and spec_cuda.get() is not None
        self.E, self.S, self.dev = E, S, E.dev
        self.F = Filters(E)
        self.stride = self.F.next + 1 if per_strike else 0             # per_strike: every strike's level in a row of its own
        self.T = E.T
        self.mem = mem
        dev = self.dev
        self.bank = bank or Bank(S.key.tolist(), dev, P)
        B = self.bank
        self.ns = len(S)
        key_ix = np.array([B.keys.index(int(k)) for k in S.key])
        self.key_ix = key_ix
        self.key_ix_t = torch.as_tensor(key_ix, device=dev)
        self.pitch = 2.0 ** (P.cents / 1200.0)
        if path is None:
            self.path, self.reg, self.Lp = None, np.zeros(self.ns, int), 0
        else:
            h = torch.as_tensor(path, device=dev).to(F32)
            self.path = h[None] if h.dim() == 1 else h
            self.reg = np.zeros(self.ns, int) if h.dim() == 1 else np.array([st2.reg_of(k) for k in S.key])
            self.Lp = self.path.shape[-1]
        self._H = {} if parent is None else parent._H
        # strike x partial
        sp_s = np.concatenate([np.full(B.ncl[key_ix[i]], i) for i in range(self.ns)])
        sp_p = np.concatenate([np.arange(B.p0[key_ix[i]], B.p0[key_ix[i] + 1]) for i in range(self.ns)])
        g = np.concatenate([B.kd[key_ix[i]].gscale(S.vel[i]) for i in range(self.ns)])
        sw = np.concatenate([B.kd[key_ix[i]].soft_lr(S.vel[i]) * (S.soft[i] ** P.soft_gamma.get(int(S.key[i]), 1.0)) for i in range(self.ns)])
        for k, vb in P.lvl_vb.items():
            kd = sm.key_data(k)
            vels = np.array(sorted(v for v in kd.m.gv if v is not None))
            for i in np.nonzero(S.key == k)[0]:
                sw[sp_s == i] += np.asarray(vb)[:, int(np.argmin(np.abs(vels - S.vel[i])))]
        self.sp_s, self.sp_p = sp_s, sp_p
        self.sp0 = np.concatenate([[0], np.cumsum(B.ncl[key_ix])])[:-1]               # each strike's first row
        self.scale = torch.as_tensor(g * np.exp(sw) / 4.0, dtype=F64, device=dev)
        self.sp_s_t, self.sp_p_t = torch.as_tensor(sp_s, device=dev), torch.as_tensor(sp_p, device=dev)
        # content of each strike (samples): its 90 dB cut as the reference has it (the slowest mode, 15 % margin for the decays' moves)
        self.cut = np.array([B.kd[key_ix[i]].life(0.85 * B.kd[key_ix[i]].rate.min() * math.exp(float(P.dec[int(S.key[i])].detach().min())),
                                                  min(int(S.end[i]), 1 << 30)) for i in range(self.ns)])
        self.on0 = S.on.copy()
        self.maxmove = int(round(0.020 * SR)) + 1
        self.gated = self.on0 + self.cut + self.maxmove > self.T                    # sounds past the clip's end: cut there
        self.content = np.where(self.gated, np.maximum(self.T - self.on0 + self.maxmove, 1), self.cut)
        if parent is None:
            self._far_tables(P)
        else:                                                              # the same keys, filters and path: the tables shared
            self.far, self.kuc = parent.far, parent.kuc
        self._build_near()
        self._build_start(P)
        self._pulse_tables(parent)
        self._edge_tables(parent)
        if self.fused:
            self.plan = spec_cuda.Plan(self)

    # ------------------------------------------------------------ the path
    def H(self, n, cut=None):
        """[R, n/2 + 1] the path's spectrum at frame n (its first `cut` samples), or None."""
        if self.path is None:
            return None
        key = (n, cut)
        if key not in self._H:
            h = self.path if cut is None else self.path[:, :cut]
            self._H[key] = torch.fft.rfft(h, n)
        return self._H[key]

    # ------------------------------------------------------------ near pairs: batches of spectra
    def _classes(self):
        F = self.F
        nar = ~F.wide & ~F.edge
        fine = ~F.coarse
        out = []
        slow = F.st > 0.060
        for li in sorted(set(F.li[fine].tolist())):
            m = (F.li == li) & nar
            for sel in (m & slow, m & ~slow):
                if sel.any():
                    out.append(dict(ix=np.nonzero(sel)[0], rule="near", D=DFAR, mode="full"))
        m = F.edge & ~F.wide
        if m.any():
            out.append(dict(ix=np.nonzero(m)[0], rule="all", mode="full"))
        if F.wide.any():
            out.append(dict(ix=np.nonzero(F.wide)[0], rule="near", D=DFAR, mode="early"))
            out.append(dict(ix=np.nonzero(F.wide)[0], rule="near", D=DLATE, mode="late"))
        return out

    def _build_near(self):
        F, B = self.F, self.bank
        if F.wide.any():
            self.early_pre = int(EARLY_PRE * SR)
        self.chunks, self.raw = [], []
        for cl in self._classes():
            self._build_class(cl)

    def _build_class(self, cl):
        F, B = self.F, self.bank
        ix = cl["ix"]
        mode = cl["mode"]
        fc, sf, hop = F.fc[ix], F.sf[ix], F.hop[ix]
        reach = int(math.ceil(RCH * F.ste[ix].max() * SR))
        hm = int(max(hop.max(), F.hop_l[ix].max() if mode == "late" else 1))
        ne = len(self.sp_s)
        fp = B.fcen[self.sp_p] * self.pitch
        has = B.K[self.sp_p] > 0
        signs = (1, -1) if mode != "late" else (1,)
        for sg in signs:
            flo, fhi = (x[self.sp_p] * self.pitch for x in (B.flo, B.fhi))
            flo, fhi = (flo, fhi) if sg > 0 else (-fhi, -flo)
            d = np.maximum(np.maximum(flo[:, None] - fc[None, :], fc[None, :] - fhi[:, None]), 0) / sf[None, :]
            if cl["rule"] == "all":
                near = np.ones((ne, len(ix)), bool)
            else:
                near = d < cl["D"]
                if mode == "early":
                    near |= F.coarse[ix][None, :]
            near &= has[:, None]
            direct, use = near, near.any(1)
            ee = np.nonzero(use)[0]
            if not len(ee):
                continue
            # frames
            if mode == "early":
                n_e = np.full(len(ee), NE)
            else:
                need = self.content[self.sp_s[ee]] + self.Lp + 2 * reach + hm + 2 + (int(GUARD * SR) if cl["rule"] == "all" else 0)                     + (int(LATE_GUARD * SR) if mode == "late" else 0)
                n_e = np.array([_nfft(x, hm) for x in need])
            for n in np.unique(n_e):
                n = int(n)
                df = SR / n
                el = ee[n_e == n]
                if mode == "late":
                    blo = np.maximum(np.floor((fp[el] - WHALF) / df), 0).astype(np.int64)
                    bhi = np.minimum(np.ceil((fp[el] + WHALF) / df), n // 2).astype(np.int64)
                elif mode == "early":
                    blo = np.zeros(len(el), np.int64); bhi = np.full(len(el), n // 2)
                else:
                    lo = np.where(direct[el], fc - sl.SUPPORT * sf, np.inf).min(1)
                    hi = np.where(direct[el], fc + sl.SUPPORT * sf, -np.inf).max(1)
                    blo = np.maximum(np.floor(lo / df), 0).astype(np.int64)
                    bhi = np.minimum(np.ceil(hi / df), n // 2).astype(np.int64)
                nb = bhi - blo + 1
                if self.fused:
                    self.raw.append(dict(mode=mode, sg=sg, n=n, hm=hm, reach=reach, ix=ix, el=el, blo=blo, nb=nb, direct=direct[el]))
                    continue
                # batches: entries of one key next to each other (shared tables), similar band widths together
                size_class = np.ceil(np.log(np.maximum(nb, 16)) / math.log(1.35)).astype(int)
                order = np.lexsort((self.sp_p[el], size_class))
                el, blo, nb, size_class = el[order], blo[order], nb[order], size_class[order]
                R = B.re if mode == "early" else B.K
                i = 0
                while i < len(el):
                    j, cols, mx = i, 0, 0
                    while j < len(el) and size_class[j] == size_class[i]:
                        mx2 = max(mx, int(nb[j]))
                        c2 = cols + KM
                        if j > i and c2 * mx2 * 8 * 4 > self.mem:
                            break
                        mx, cols, j = mx2, c2, j + 1
                    self._add_chunk(mode, sg, n, hm, reach, ix, el[i:j], blo[i:j], int(nb[i:j].max()), direct[el[i:j]], R)
                    i = j

    def _add_chunk(self, mode, sg, n, hm, reach, ix, el, blo, NB, direct, R):
        F, B, dev = self.F, self.bank, self.dev
        df = SR / n
        c = Chunk()
        c.mode, c.sg, c.n, c.hm, c.reach, c.NB = mode, sg, n, hm, reach, NB
        # samples before the onset a frame starts; the early frame holds twice its 120 ms of source (and path) and the rest before the onset
        c.pre = self.early_pre if mode == "early" else reach
        s = self.sp_s[el]
        c.sp, c.s = torch.as_tensor(el, device=dev), torch.as_tensor(s, device=dev)
        c.s_np = s
        pt, inv = np.unique(self.sp_p[el], return_inverse=True)
        # the tables' bins: per partial the same band (its filters depend on the partial only)
        first = np.array([np.nonzero(inv == q)[0][0] for q in range(len(pt))])
        assert np.all(blo == blo[first][inv])
        c.pt, c.inv = torch.as_tensor(pt, device=dev), torch.as_tensor(inv, device=dev)
        c.tbin = torch.as_tensor(blo[first], device=dev)[:, None] + torch.arange(NB, device=dev)[None, :]
        c.blo = torch.as_tensor(blo, device=dev)
        c.inside = c.tbin <= n // 2
        c.last = torch.as_tensor(self.content[s] + self.Lp + reach, device=dev)        # cells later than this after the onset hold only wraps
        c.tap = None
        if mode == "late":
            xb = ((c.blo[:, None] + torch.arange(NB, device=dev)[None, :]).double() * df
                  - torch.as_tensor(B.fcen[self.sp_p[el]] * self.pitch, device=dev)[:, None]) / WHALF
            c.tap = taper(xb).to(F32)
        c.reg = torch.as_tensor(self.reg[s], device=dev)
        r = R[self.sp_p[el]]
        c.R = int(r.max())
        c.groups = []
        hops, bases, ncs = (F.hop_l, F.base_l, F.nc_l) if mode == "late" else (F.hop, F.base, F.nc)
        for h in sorted(set(hops[ix].tolist())):
            jj = np.nonzero(hops[ix] == h)[0]
            pe, pf = np.nonzero(direct[:, jj])
            if not len(pe):
                continue
            fi = ix[jj][pf]
            S0 = int(math.ceil(2 * sl.SUPPORT * F.sf[ix[jj]].max() / df)) + 2
            Sg = min(S0, NB)
            b0 = np.floor((F.fc[fi] - sl.SUPPORT * F.sf[fi]) / df).astype(np.int64)
            b0 = np.clip(b0, blo[pe], np.maximum(blo[pe] + NB - Sg, blo[pe]))
            m = np.arange(c.R)[None, :] < r[pe][:, None]
            qe, qm = np.nonzero(m)
            g = Chunk()
            g.hop, g.L, g.S = int(h), n // int(h), Sg
            g.row = torch.as_tensor((pe[qe] * c.R + qm) * NB + (b0 - blo[pe])[qe], device=dev)
            g.pair = torch.as_tensor(qe, device=dev)
            g.np = len(pe)
            g.b0 = torch.as_tensor(b0, device=dev)
            g.fc, g.sf = (torch.as_tensor(v, dtype=F64, device=dev) for v in (F.fc[fi], F.sf[fi]))
            g.e = torch.as_tensor(pe, device=dev)
            g.base = torch.as_tensor(bases[fi], device=dev)
            g.coarse = torch.as_tensor(F.coarse[fi], device=dev)
            g.nc = int(ncs[fi[0]])
            # what one inverse transform may hold
            g.per = max(1, int(self.mem // (8 * max(Sg, g.L) * 2)))
            c.groups.append(g)
        self.chunks.append(c)

    # ------------------------------------------------------------ far pairs: energies and pulses
    def _far_tables(self, P):
        """w[variant] = (onset, key-up) each [np, nf]: the far energy of a partial (both images, unit scale) in a filter as
        the level of a white pulse. Variants: a (narrow filters, always), e (wide, before TE), l (wide, after TE)."""
        F, B, dev = self.F, self.bank, self.dev
        u = np.linspace(-3.5, 3.5, QN)
        nu = F.fc[:, None] + F.sf[:, None] * u[None, :]                                          # [nf, QN]
        wt = np.exp(-u ** 2)[None, :] * (nu > 0) * (nu < SR / 2)
        if self.path is not None:
            n = 1 << 17
            h2 = (torch.fft.rfft(self.path.double(), n).abs() ** 2).mean(0).cpu().numpy()
            cs = np.concatenate([[0], np.cumsum(h2)])
            half = np.maximum(F.sf[:, None] * 0.5 * (u[1] - u[0]), SR / n)
            a = np.clip(np.floor((nu - half) / (SR / n)).astype(int), 0, n // 2 - 1)
            b = np.clip(np.ceil((nu + half) / (SR / n)).astype(int) + 1, a + 1, n // 2 + 1)
            wt = wt * (cs[b] - cs[a]) / (b - a)
        wt = wt / wt.sum(1, keepdims=True)
        nut = torch.as_tensor(nu.reshape(-1), device=dev)
        wtt = torch.as_tensor(wt, device=dev)
        wide = torch.as_tensor(F.wide, device=dev)
        full = torch.as_tensor(F.coarse | F.edge, device=dev)
        fc, sf = torch.as_tensor(F.fc, device=dev), torch.as_tensor(F.sf, device=dev)
        dec = torch.cat([P.dec[k] for k in B.keys]).detach()
        out = {v: [torch.zeros(B.n, len(F.fc), dtype=F64, device=dev) for _ in range(3)] for v in "ael"}     # onset, key-up of +f, of -f
        self.kuc = {sg: torch.zeros(B.n, KM, len(F.fc), dtype=C64, device=dev) for sg in (1, -1)}
        fcen = torch.as_tensor(B.fcen * self.pitch, device=dev)
        for p0 in range(0, B.n, 64):
            p = slice(p0, min(p0 + 64, B.n))
            a = (-B.rate[p] * torch.exp(dec[p])[:, None] / SR)
            for sg in (1, -1):
                dw = _wrap(TWO_PI * (sg * B.f[p][:, :, None] * self.pitch - nut[None, None, :]) / SR)
                A, Qf = _tables(a[:, :, None], dw)
                _, Db = _damped(B.damp[p][:, None, None], a[:, :, None], dw, Qf)
                L = B.L[p] if sg > 0 else B.L[p].conj()
                Xa = (torch.einsum("prj,pjb->prb", L, A).abs() ** 2).sum(1).reshape(-1, len(F.fc), QN)
                # the key-up: the amplitudes' power at that time comes per strike (coherent over the partial's modes); here the event's
                # spectrum for a mode at the partial's main frequency
                Db = Db.reshape(-1, KM, len(F.fc), QN)
                Xb = Db[:, 0].abs() ** 2
                ctr = torch.clamp(Xb[:, :, QN // 2], min=1e-30)[:, :, None]
                Xb = Xb / ctr                                        # relative to its value at the filter's centre
                self.kuc[sg][p] = Db[:, :, :, QN // 2].to(C64)
                lo_, hi_ = (torch.as_tensor(x[p] * self.pitch, device=dev)[:, None] for x in ((B.flo, B.fhi) if sg > 0 else (-B.fhi, -B.flo)))
                off = torch.clamp(torch.maximum(lo_ - fc[None, :], fc[None, :] - hi_), min=0.0)
                far = (off >= DFAR * sf[None, :])
                out_band = 1 - taper((nut.reshape(len(F.fc), QN)[None] - sg * fcen[p][:, None, None]) / WHALF) ** 2
                nearl = off < DLATE * sf[None, :]
                for X, e in ((Xa, 0), (Xb, 1 if sg > 0 else 2)):
                    tot = (X * wtt[None]).sum(-1)
                    ob = (X * wtt[None] * out_band).sum(-1)
                    out["a"][e][p] += torch.where(~wide[None] & far & ~full[None], tot, 0 * tot)
                    out["e"][e][p] += torch.where(wide[None] & far & ~full[None], tot, 0 * tot)
                    out["l"][e][p] += torch.where(wide[None], torch.where(nearl, ob, tot) if sg > 0 else tot, 0 * tot)
        self.far = {v: [x.to(F32) for x in w] for v, w in out.items()}

    def _pulse_tables(self, parent=None):
        """Per hop: log |response of filter (and path) to a unit impulse|^2 on a grid of q = max(1, hop / 32) samples."""
        F, dev = self.F, self.dev
        self.pulses = []
        key = (F.hop.astype(np.int64) * 2 + (F.st > 0.060))
        for kk in sorted(set(key.tolist())):
            ix = np.nonzero(key == kk)[0]
            ix = ix[~(F.edge[ix] & ~F.wide[ix])]                    # the narrow filters cut at 0 Hz have no far pairs
            if not len(ix):
                continue
            h = int(F.hop[ix[0]])
            q = max(1, h // 32)
            reach = (int(math.ceil(RCH * F.st[ix].max() * SR)) // h + 1) * h
            keep = reach + (int(PULSE_S * SR) if self.Lp else 0) + reach
            n = _nfft(keep + self.Lp, h)
            df = SR / n
            L = n // q
            tabs = [] if parent is None else list(parent.pulses[len(self.pulses)].tab)
            for r in range(0 if parent is not None else 1 if self.path is None else self.path.shape[0]):
                rows = []
                for fi in ix:
                    b0 = max(int(math.floor((F.fc[fi] - 4 * F.sf[fi]) / df)), 0)
                    b1 = min(int(math.ceil((F.fc[fi] + 4 * F.sf[fi]) / df)), n // 2)
                    b = torch.arange(b0, b1 + 1, device=dev)
                    G = torch.exp(-(b.double() * df - F.fc[fi]) ** 2 / (2 * F.sf[fi] ** 2)).to(F32)
                    Z = G * _cis(b * reach, n)
                    if self.path is not None:
                        Z = Z * self.H(n)[r, b]
                    z = torch.zeros(L, dtype=C64, device=dev)
                    z.index_add_(0, (b - b0) % L, Z.to(C64))
                    z = torch.fft.ifft(z) * (L / n)
                    rows.append(torch.log(z.real ** 2 + z.imag ** 2 + 1e-38)[:keep // q])
                tabs.append(torch.stack(rows))
            g = Chunk()
            g.ix, g.h, g.q, g.reach, g.keep = torch.as_tensor(ix, device=dev), h, q, reach, keep
            g.tab = torch.stack(tabs)                              # [R, nf, ntab]
            g.base = torch.as_tensor(F.base[ix], device=dev)
            g.nc = int(F.nc[ix[0]])
            g.wide = bool(F.wide[ix].any())
            g.wide_f = torch.as_tensor(F.wide[ix], device=dev)
            g.ncell = keep // h
            self.pulses.append(g)

    def _edge_tables(self, parent=None):
        """Constants of the 0 Hz ringing: H(0) per strike, and before an event, where the path's whole response still lies
        ahead, sum_n h(n) / (t - n)^p in place of H(0) / t^p (p = 1, 2) on 400 points even in log -t."""
        dev = self.dev
        self.edge_h0 = (torch.ones(1, device=dev) if self.path is None else self.path.sum(1))[torch.as_tensor(self.reg, device=dev)]
        self.edge_M = M = int(max(l.reach for l in self.E.looks) * SR)
        self.edge_tab, self.edge_l0, self.edge_dl = None, 0.0, 1.0
        if parent is not None:
            self.edge_tab, self.edge_l0, self.edge_dl = parent.edge_tab, parent.edge_l0, parent.edge_dl
        elif self.path is not None:
            lu = torch.linspace(math.log(200.0), math.log(M + 1e5), 400, device=dev, dtype=F64)
            den = 1.0 / (torch.exp(lu)[:, None] + torch.arange(self.Lp, device=dev, dtype=F64)[None, :])
            self.edge_tab = torch.stack([-(den @ self.path.double().T).T, ((den ** 2) @ self.path.double().T).T], 1).to(F32)        # [R, 2, 400]
            self.edge_l0, self.edge_dl = float(lu[0]), float(lu[1] - lu[0])

    # ------------------------------------------------------------ the start
    def _build_start(self, P):
        F, B, S, dev = self.F, self.bank, self.S, self.dev
        self.with_start = P.with_start
        pairs = sorted(set((int(k), int(round(v))) for k, v in zip(S.key, S.vel)))
        ip = {p: i for i, p in enumerate(pairs)}
        self.start_ix = torch.as_tensor([ip[(int(k), int(round(v)))] for k, v in zip(S.key, S.vel)], device=dev)
        W = np.stack([sm.key_data(k).start(v) for k, v in pairs])                                 # [nd, NB, Lw]
        if P.start_cut is not None:
            W = W * (np.arange(W.shape[-1]) - sm.LEAD < P.start_cut)
        self.start_w = torch.as_tensor(W, dtype=F32, device=dev)
        self.start_delay = np.array([int(P.start_delay.get(int(k), 0)) + int(P.start_shift.get(i, 0)) for i, k in enumerate(S.key)])
        self.Lw = W.shape[-1]
        self.start_m = [self.start_w.double().sum(-1), (self.start_w.double() * torch.arange(self.Lw, device=dev)).sum(-1)]
        self.mu = {int(i): np.atleast_2d(np.asarray(m)) for i, m in P.mu.items()}                  # [members, modes]
        self.mem_w = {}                                                                             # the members' starts [M, NB, Lw], per (key, velocity, soft pedal)
        self.mem_s = {i: np.asarray(P.weight.get(i, np.full(len(m), 1.0 / len(m)))) for i, m in self.mu.items()}
        self.cls = {int(i): np.asarray(c) for i, c in P.cls.items()}
        for i, w in P.start_m.items():
            q = (int(S.key[i]), float(S.vel[i]), float(S.soft[i]))
            if q not in self.mem_w:
                self.mem_w[q] = torch.as_tensor(w, dtype=F32, device=dev)
        self.st_classes = []
        st = F.ste
        e = F.edge
        for sel in (~e & (st > 0.060), ~e & (st <= 0.060) & (st > 0.012), ~e & (st <= 0.012), e):
            ix = np.nonzero(sel)[0]
            if not len(ix):
                continue
            c = Chunk()
            c.ix, c.hm = ix, int(F.hop[ix].max())
            c.guard = int(GUARD * SR) if e[ix[0]] else 0
            c.reach = int(math.ceil(RCH * st[ix].max() * SR))
            self.st_classes.append(c)
        self._sg = {}

    def _start_groups(self, c, n):
        """Per hop of a start class at frame n: the filters' bins and values."""
        key = (id(c), n)
        if key not in self._sg:
            F, dev = self.F, self.dev
            df = SR / n
            out = []
            for h in sorted(set(F.hop[c.ix].tolist())):
                fi = c.ix[F.hop[c.ix] == h]
                S = min(int(math.ceil(8 * F.sf[fi].max() / df)) + 2, n // 2 + 1)
                b0 = np.clip(np.floor((F.fc[fi] - 4 * F.sf[fi]) / df).astype(np.int64), 0, n // 2 + 1 - S)
                b = torch.as_tensor(b0, device=dev)[:, None] + torch.arange(S, device=dev)[None, :]
                d = b.double() * df - torch.as_tensor(F.fc[fi], device=dev)[:, None]
                sf = torch.as_tensor(F.sf[fi], device=dev)[:, None]
                G = (torch.exp(-d ** 2 / (2 * sf ** 2)) * (d.abs() <= 4 * sf + df)).to(F32)
                out.append((int(h), n // int(h), b, G, torch.as_tensor(F.base[fi], device=dev), int(F.nc[fi[0]])))
            self._sg[key] = out
        return self._sg[key]


# ==================================================================== evaluation

class GridSink:
    """Adds levels into one flat vector over all cells, the late grids behind them (the last entry takes what falls outside)."""

    def __init__(self, clip):
        self.n = clip.F.next
        self.acc = torch.zeros(self.n + 1, device=clip.dev)

    def add(self, s, base, nc, cell, lev):
        """s [N] strike, base [N] the filter's place, cell [N, L] cell numbers, lev [N, L]."""
        ok = (cell >= 0) & (cell < nc)
        self.acc.index_add_(0, torch.where(ok, base[:, None] + cell, self.n).reshape(-1), lev.reshape(-1))


def upsample(clip, acc):
    """The late grids (every HOP_LATE samples) joined by a Catmull-Rom cubic (never below 0) onto the filters' own cells;
    returns the cells."""
    F = clip.F
    for fi in F.late_ix:
        a = int(F.base_l[fi])
        x = acc[a:a + int(F.nc_l[fi])]
        k = HOP_LATE // int(F.hop[fi])
        u = (torch.arange(k, device=x.device, dtype=F32) / k)[None, :]
        p0, p1, p2, p3 = torch.cat([x[:1], x[:-1]]), x, torch.cat([x[1:], x[-1:]]), torch.cat([x[2:], x[-1:], x[-1:]])
        c = [v[:, None] for v in (p1, 0.5 * (p2 - p0), p0 - 2.5 * p1 + 2 * p2 - 0.5 * p3, 0.5 * (p3 - p0) + 1.5 * (p1 - p2))]
        b = int(F.base[fi])
        acc[b:b + int(F.nc[fi])] += torch.clamp(((c[3] * u + c[2]) * u + c[1]) * u + c[0], min=0.0).reshape(-1)
    return acc[:F.ntot]


def expected_flat(clip, P, delta=None, sink=None):
    """The expected level (no floor) as one flat vector over all cells, strikes moved by delta (int samples)."""
    S = clip.S
    on = clip.on0 + (0 if delta is None else np.asarray(delta, np.int64))
    if clip.fused and sink is None:
        with torch.no_grad():
            return spec_cuda.expected_flat(clip, P, on)
    sk = sink or GridSink(clip)
    lvl, dec, att = clip.bank.params(P)
    with torch.no_grad():
        ls, att = strike_numbers(clip, lvl, att, P.lvl_sp, P.att_s)
        sc = clip.scale * torch.exp(ls)
        for c in clip.chunks:
            _near(clip, c, sc, dec, on, sk)
        _pulses(clip, sc, dec, on, sk)
        _starts(clip, P, att, on, sk)
        _means(clip, P, on, sk)
        _edges(clip, P, sc, dec, att, on, sk)
        if sink is None:
            return upsample(clip, sk.acc)
    return None


def backward_torch(clip, P, G, delta=None):
    """Backpropagates the sum over the cells of G x level into P's leaves through the PyTorch code, one batch at a time (the
    definition of the gradient, slow; a clip built with fused=False)."""
    assert not clip.fused
    on = clip.on0 + (0 if delta is None else np.asarray(delta, np.int64))
    Ge = torch.cat([G.to(F32), torch.zeros(clip.F.next + 1 - clip.F.ntot, device=clip.dev)])
    x = torch.ones(clip.F.next + 1, device=clip.dev, requires_grad=True)
    (upsample(clip, x * 1.0) * G).sum().backward()
    Ge[clip.F.ntot:] = x.grad[clip.F.ntot:]
    parts = [lambda sc, dec, att, sk, c=c: _near(clip, c, sc, dec, on, sk) for c in clip.chunks]
    parts += [lambda sc, dec, att, sk: _pulses(clip, sc, dec, on, sk), lambda sc, dec, att, sk: _starts(clip, P, att, on, sk),
              lambda sc, dec, att, sk: _edges(clip, P, sc, dec, att, on, sk)]
    if clip.mu:
        g = means_backward(clip, P, on, Ge)
        g["lvl"] = torch.zeros(clip.bank.n, dtype=F64, device=clip.dev).index_add(0, clip.sp_p_t, g["lvl_sp"])
        g["att"] = torch.zeros(len(clip.bank.keys), sm.NB, dtype=F64, device=clip.dev).index_add(0, clip.key_ix_t, g["att_s"])
        for i, k in enumerate(clip.bank.keys):
            q = slice(int(clip.bank.p0[i]), int(clip.bank.p0[i + 1]))
            for leaf, v in ((P.lvl[k], g["lvl"][q]), (P.dec[k], g["dec"][q]), (P.att[k], g["att"][i])):
                leaf.grad = v.clone() if leaf.grad is None else leaf.grad + v
    for f in parts:
        sk = spec_cuda._Surrogate(clip, Ge)
        lvl, dec, att = clip.bank.params(P)
        ls, att = strike_numbers(clip, lvl, att, P.lvl_sp, P.att_s)
        f(clip.scale * torch.exp(ls), dec, att, sk)
        if torch.is_tensor(sk.tot) and sk.tot.requires_grad:
            sk.tot.backward()


def loss_grad(clip, P, A, fl, wk, delta=None, grad=True):
    """The loss sum of wk (r - log r - 1), r = A / (level + fl), flat over the cells (wk: the weight, 0 on cells left out),
    and its gradient as spec_cuda.backward gives it."""
    on = clip.on0 + (0 if delta is None else np.asarray(delta, np.int64))
    with torch.no_grad():
        E = torch.where(wk > 0, expected_flat(clip, P, delta) + fl, torch.ones_like(fl))
        r = torch.where(wk > 0, A / E, torch.ones_like(fl))
        loss = (wk.double() * (r.double() - torch.log(r.double()) - 1)).sum()
        if not grad:
            return loss, None
        return loss, spec_cuda.backward(clip, P, on, wk * (1 - r) / E)


def _event_times(clip, on):
    """Onset clipped to the clip's start, samples from it to the key-up and to the gate at the clip's end."""
    on_c = np.maximum(on, 0)
    er = np.maximum(np.minimum(clip.S.end, 1 << 40) - (on_c - on), 0)
    return on_c, er, clip.T - on_c


def _near(clip, c, sc, dec, on, sk):
    B, dev = clip.bank, clip.dev
    n, NB = c.n, c.NB
    on_c, er, gate = _event_times(clip, on)
    early = c.mode == "early"
    if early:
        L1 = int(TE1 * SR) + c.reach
        gate = np.minimum(gate, L1)
    s = c.s_np
    s0 = ((on_c[s] - c.pre) // c.hm) * c.hm
    # tables per partial
    a = -B.rate[c.pt] * torch.exp(dec[c.pt])[:, None] / SR                                         # [np, K]
    f = c.sg * B.f[c.pt] * clip.pitch
    w = TWO_PI * f / SR
    dw = _wrap(w[:, :, None] - c.tbin[:, None, :].double() * (TWO_PI / n)).to(F32)                  # [np, K, NB]
    af = a.to(F32)[:, :, None]
    A, Qf = _tables(af, dw)
    Qd, Dk = _damped(B.damp[c.pt].to(F32)[:, None, None], af, dw, Qf)
    L = (B.Le if early else B.L)[c.pt][:, :c.R]
    if c.sg < 0:
        L = L.conj()
    L = L[c.inv]                                                                                   # [ne, R, K]
    ae, we = a[c.inv], w[c.inv]
    bins = c.blo[:, None] + torch.arange(NB, device=dev)[None, :]

    def event(m):
        """exp(lam m) per mode [ne, K] for integer times m [ne] (complex128)."""
        mt = torch.as_tensor(m, device=dev, dtype=F64)[:, None]
        return torch.polar(torch.exp(ae * mt), torch.remainder(we * mt, TWO_PI))

    pre = on_c[s] - on[s]
    C0 = L if not pre.any() else L * event(pre)[:, None, :]
    X = torch.einsum("erj,ejb->erb", C0.to(C64), A[c.inv])
    ers, gs = er[s], gate[s]
    up = ers < gs
    if up.any():
        m = np.where(up, ers, 0)
        Cu = (C0 * event(m)[:, None, :] * torch.as_tensor(up, device=dev)[:, None, None]).to(C64)
        X = X + torch.einsum("erj,ejb->erb", Cu, Dk[c.inv]) * _cis(bins * torch.as_tensor(m, device=dev)[:, None], n)[:, None, :]
    need = gs < clip.cut[s]
    if need.any():
        # the gate: what would sound after it is taken away
        m = np.where(need, gs, 0)
        dmp = torch.exp(-B.damp[c.pt][c.inv] * torch.as_tensor(np.maximum(m - ers, 0), device=dev, dtype=F64))
        Cg = C0 * event(m)[:, None, :] * dmp[:, None, None]
        tw = _cis(bins * torch.as_tensor(m, device=dev)[:, None], n)[:, None, :]
        # the early frame's own end is a ramp like the onset's (a sudden one splashes into the filters cut at 12 kHz and at 0 Hz)
        soft = early & (gs == int(TE1 * SR) + c.reach)
        ends = [(Qf, need & ~up & ~soft), (Qd, need & up & ~soft), (A, need & ~up & soft)]
        if (need & up & soft).any():
            ends.append((_tables(af - B.damp[c.pt].to(F32)[:, None, None], dw)[0], need & up & soft))
        for q, msk in ends:
            if msk.any():
                X = X - torch.einsum("erj,ejb->erb", (Cg * torch.as_tensor(msk, device=dev)[:, None, None]).to(C64), q[c.inv]) * tw
    ph = _cis(bins * torch.as_tensor(on_c[s] - s0, device=dev)[:, None], n) * c.inside[c.inv]
    H = clip.H(n, (int(TE1 * SR) + c.reach) if early else None)
    if H is not None:
        ph = ph * H[c.reg[:, None], torch.clamp(bins, max=n // 2)]
    if c.tap is not None:
        ph = ph * c.tap
    X = X * ph[:, None, :]
    Xf = X.reshape(-1)
    sce = sc[c.sp].to(F32)
    ont = torch.as_tensor(on_c[s], device=dev)
    s0t = torch.as_tensor(s0, device=dev)
    df = SR / n
    for g in c.groups:
        bb = g.b0[:, None] + torch.arange(g.S, device=dev)[None, :]
        d = (bb.double() * df - g.fc[:, None])
        G = (torch.exp(-d ** 2 / (2 * g.sf[:, None] ** 2)) * (d.abs() <= sl.SUPPORT * g.sf[:, None] + df)).to(F32)
        fo = -(-g.S // g.L)
        lev = torch.zeros(g.np, g.L, device=dev)
        for q0 in range(0, len(g.row), g.per):
            row, pr = g.row[q0:q0 + g.per], g.pair[q0:q0 + g.per]
            Z = Xf[row[:, None] + torch.arange(g.S, device=dev)[None, :]] * G[pr]
            if fo * g.L > g.S:
                Z = torch.nn.functional.pad(Z, (0, fo * g.L - g.S))
            if fo > 1:
                Z = Z.reshape(len(row), fo, g.L).sum(1)
            z = torch.fft.ifft(Z) * (g.L / n)
            lev = lev.index_add(0, pr, z.real ** 2 + z.imag ** 2)
        lev = lev * sce[g.e][:, None]
        cell = torch.div(s0t[g.e], g.hop, rounding_mode="floor")[:, None] + torch.arange(g.L, device=dev)[None, :]
        lev = lev * (cell * g.hop - ont[g.e][:, None] <= c.last[g.e][:, None])
        if c.mode != "full":
            x = chi((cell * g.hop - ont[g.e][:, None]).to(F32) / SR)
            lev = lev * (x if c.mode == "late" else 1 - x)
            if early:
                lev = lev * ((cell * g.hop >= ont[g.e][:, None] - int(EARLY_PRE_C * SR)) | ~g.coarse[:, None])
        sk.add(c.s[g.e], g.base, g.nc, cell, lev)

def _pulse_weights(clip, sc, dec, on):
    """Per strike and filter the far partials' energies: {variant: (onset, key-up)} each [ns, nf]."""
    B, dev, ns = clip.bank, clip.dev, clip.ns
    on_c, er, gate = _event_times(clip, on)
    up = er < gate
    # the partial's power at the key-up, coherent over its modes
    pt = clip.sp_p_t
    m = torch.as_tensor(np.where(up, er, 0)[clip.sp_s], device=dev, dtype=F64)[:, None]
    a = -B.rate[pt] * torch.exp(dec[pt])[:, None] / SR
    ev = torch.polar(torch.exp(a * m), torch.remainder(TWO_PI * B.f[pt] * clip.pitch / SR * m, TWO_PI))
    ev = ev * torch.as_tensor(up[clip.sp_s], device=dev)[:, None]
    s1 = sc.to(F32)
    nf = len(clip.F.fc)
    z = lambda: torch.zeros(ns, nf, device=dev)
    ku = {v: z() for v in "ael"}
    for sg in (1, -1):
        for q0 in range(0, len(pt), 4096):
            q = slice(q0, q0 + 4096)
            c = B.L[pt[q]] * ev[q][:, None, :]
            c = (c if sg > 0 else c.conj()).to(C64)
            u = torch.einsum("erj,ejf->erf", c, clip.kuc[sg][pt[q]])
            pw = (u.real ** 2 + u.imag ** 2).sum(1) * s1[q][:, None]
            for v in "ael":
                ku[v] = ku[v].index_add(0, clip.sp_s_t[q], clip.far[v][1 if sg > 0 else 2][pt[q]] * pw)
    W = {v: (z().index_add(0, clip.sp_s_t, clip.far[v][0][pt] * s1[:, None]), ku[v]) for v in "ael"}
    return W


def _pulses(clip, sc, dec, on, sk):
    """The far pairs: per strike and filter an onset pulse (centred on the rise) and a key-up pulse."""
    dev, ns = clip.dev, clip.ns
    on_c, er, gate = _event_times(clip, on)
    up = er < gate
    W = _pulse_weights(clip, sc, dec, on)
    onc = torch.as_tensor(on_c, device=dev)
    reg = torch.as_tensor(clip.reg, device=dev)
    split = torch.as_tensor(clip.F.sf > SPLIT_SF, device=dev)
    for e, t0, part in ((0, on_c + RISE // 2, 0), (0, on_c, 1), (0, on_c + RISE, 1), (1, on_c + np.where(up, er, 0), 2)):
        sel = torch.arange(ns, device=dev) if e == 0 else torch.as_tensor(np.nonzero(up)[0], device=dev)
        if not len(sel):
            continue
        t0 = torch.as_tensor(t0, device=dev)
        for g in clip.pulses:
            fac = {0: ~split[g.ix], 1: 0.5 * split[g.ix], 2: torch.ones_like(split[g.ix])}[part].to(F32)[None, :, None]
            if not bool((fac > 0).any()):
                continue
            per = max(1, int(clip.mem // (16 * len(g.ix) * g.ncell)))
            for q0 in range(0, len(sel), per):
                si = sel[q0:q0 + per]
                c0 = torch.div(t0[si] - g.reach, g.h, rounding_mode="floor") + 1
                cell = c0[:, None] + torch.arange(g.ncell, device=dev)[None, :]
                i = cell * g.h - t0[si][:, None] + g.reach                                         # samples from the table's start
                i0 = torch.clamp(torch.div(i, g.q, rounding_mode="floor"), 0, g.tab.shape[-1] - 2)
                fr = ((i - i0 * g.q).to(F32) / g.q)[:, None, :]
                tb = g.tab[reg[si]] if g.tab.shape[0] > 1 else g.tab.expand(len(si), -1, -1)
                ii = i0[:, None, :].expand(-1, len(g.ix), -1)
                lb = torch.gather(tb, 2, ii) * (1 - fr) + torch.gather(tb, 2, ii + 1) * fr
                lev = torch.exp(lb) * ((i >= 0) & (i < g.keep))[:, None, :]
                wa = W["a"][e][si][:, g.ix][:, :, None]
                if g.wide:
                    x = chi((cell * g.h - onc[si][:, None]).to(F32) / SR)[:, None, :]
                    wa = wa + W["e"][e][si][:, g.ix][:, :, None] * (1 - x) + W["l"][e][si][:, g.ix][:, :, None] * x
                lev = lev * wa * fac
                sk.add(si[:, None].expand(-1, len(g.ix)).reshape(-1), g.base[None, :].expand(len(si), -1).reshape(-1), g.nc,
                       cell[:, None, :].expand(-1, len(g.ix), -1).reshape(-1, g.ncell), lev.reshape(-1, g.ncell))


def _edge_amps(clip, P, sc, dec, att, on):
    """Filters cut at 0 Hz while they still pass g0 there ring as 1 / (2 pi t) around every broadband event; outside the
    frames' reach that ringing's level is added here: |g0 H(0) sum over the events X(0) / t|^2 / (2 pi)^2 (t in samples from
    each event; the onset's and the key-up's parts add as waveforms, so do the start's and the repeatable part's)."""
    B, F, dev, ns = clip.bank, clip.F, clip.dev, clip.ns
    on_c, er, gate = _event_times(clip, on)
    up = er < gate
    pt = clip.sp_p_t
    a = -B.rate * torch.exp(dec)[:, None] / SR
    w = TWO_PI * B.f * clip.pitch / SR
    A, Qf = _tables(a.to(F32)[:, :, None], _wrap(w).to(F32)[:, :, None])
    Dk = _damped(B.damp.to(F32)[:, None, None], a.to(F32)[:, :, None], _wrap(w).to(F32)[:, :, None], Qf)[1][:, :, 0].to(C128)
    A = A[:, :, 0].to(C128)
    upt = torch.as_tensor(up, device=dev)
    m = torch.as_tensor(np.where(up, er, 0), device=dev, dtype=F64)
    msp = m[clip.sp_s_t][:, None]
    ev = torch.polar(torch.exp(a[pt] * msp), torch.remainder(w[pt] * msp, TWO_PI)) * upt[clip.sp_s_t][:, None]
    L = B.L[pt]
    x1 = torch.einsum("erj,ej->er", L, A[pt])
    x2 = torch.einsum("erj,ej->er", L, Dk[pt] * ev)
    per = lambda v: torch.zeros(ns, dtype=F64, device=dev).index_add(0, clip.sp_s_t, 2 * sc * v)        # both images
    e11, e22 = per((x1.abs() ** 2).sum(1)), per((x2.abs() ** 2).sum(1))
    e12 = per((x1.conj() * x2).real.sum(1))
    t1 = on_c + RISE // 2
    t2 = on_c + np.where(up, er, 0)
    # the deterministic part: the start (its first moment too, it is long) and the repeatable part's two events
    m0 = m1 = torch.zeros(ns, dtype=F64, device=dev)
    if clip.with_start:
        ga = torch.exp(att)
        m0 = (ga * clip.start_m[0][clip.start_ix]).sum(1)
        m1 = (ga * clip.start_m[1][clip.start_ix]).sum(1)
    d1 = d2 = torch.zeros(ns, dtype=F64, device=dev)
    if clip.mu:                                        # _means has them in frames of the reference's length: nothing to add
        plain = torch.as_tensor([i not in clip.mu for i in range(ns)], device=dev)
        m0, m1 = m0 * plain, m1 * plain
    return (e11, e22, e12, m0, m1, d1, d2), (on_c, t1, t2, on - sm.LEAD + clip.start_delay)


def _edge_limits(clip, on, on_c):
    """Inside these limits the frames hold the ringing: (partials' lo, hi, the start's lo, hi) for the wide filters (from the
    early frame's first cell to TE1) and for the narrow ones."""
    F, ns = clip.F, clip.ns
    cs = next(c for c in clip.st_classes if F.edge[c.ix[0]])
    los = ((on - sm.LEAD - cs.reach) // cs.hm) * cs.hm
    his = on + clip.Lw + cs.reach + min(clip.Lp, int(START_PATH_S * SR))
    ed = F.edge & ~F.wide
    out = [(on_c - int(EARLY_PRE_C * SR), on_c + int(TE1 * SR), los, his)]
    if ed.any():
        rc = int(math.ceil(RCH * F.ste[ed].max() * SR))
        out.append((((on_c - rc) // F.hop[ed].max()) * F.hop[ed].max(), on_c + clip.content + clip.Lp + rc, los, his))
    return out


def _edges(clip, P, sc, dec, att, on, sk):
    """The cells of _edge_amps's ringing."""
    F, dev, ns = clip.F, clip.dev, clip.ns
    (e11, e22, e12, m0, m1, d1, d2), (on_c, t1, t2, t0s) = _edge_amps(clip, P, sc, dec, att, on)
    limits = _edge_limits(clip, on, on_c)
    h0, tab, l0, dl, M = clip.edge_h0, clip.edge_tab, clip.edge_l0, clip.edge_dl, clip.edge_M
    reg = torch.as_tensor(clip.reg, device=dev)
    f = lambda v: v.to(F32)[:, None]
    for fi in np.nonzero(F.edge)[0]:
        h, nc = int(F.hop[fi]), int(F.nc[fi])
        lo, hi, los, his = limits[0 if F.wide[fi] else 1]
        ncell = (M + int((EDGE_AFTER if F.wide[fi] else 2 * EDGE_AFTER) * SR)) // h
        c0 = torch.as_tensor((on_c - M) // h, device=dev)
        g2 = float(F.g0[fi]) ** 2 / TWO_PI ** 2
        step = max(1, int(clip.mem // (64 * ncell)))
        for q0 in range(0, ns, step):
            q = slice(q0, q0 + step)
            cell = c0[q][:, None] + torch.arange(ncell, device=dev)[None, :]

            def rt(t0, p=1):                                        # H(0) / t^p after the event, the path's spread before it
                t = (cell * h - torch.as_tensor(t0, device=dev)[q][:, None]).to(F32)
                v = h0[q][:, None] / torch.where(t.abs() < 200.0, torch.full_like(t, 200.0), t) ** p
                if tab is None:
                    return v
                x = torch.clamp((torch.log(torch.clamp(-t, min=200.0)) - l0) / dl, 0, 398.999)
                i = x.long()
                tb = tab[reg[q], p - 1]
                return torch.where(t < -200.0, torch.gather(tb, 1, i) * (1 - (x - i)) + torch.gather(tb, 1, i + 1) * (x - i), v)

            out = lambda a_, b_: (cell * h < torch.as_tensor(a_, device=dev)[q][:, None]) | (cell * h > torch.as_tensor(b_, device=dev)[q][:, None])
            r1, r2, rs = rt(t1), rt(t2), rt(t0s)
            lev = out(lo, hi) * torch.clamp(f(e11[q]) * r1 ** 2 + f(e22[q]) * r2 ** 2 + 2 * f(e12[q]) * r1 * r2, min=0.0)
            lev = lev + out(los, his) * (f(m0[q]) * rs + f(m1[q]) * rt(t0s, 2) + f(d1[q]) * r1 + f(d2[q]) * r2) ** 2
            sk.add(torch.arange(ns, device=dev)[q], torch.full((cell.shape[0],), int(F.base[fi]), device=dev), nc, cell, lev * g2)


def _starts(clip, P, att, on, sk):
    """The start of the strikes without a repeatable part: one real waveform per strike, every filter."""
    dev = clip.dev
    if not clip.with_start:
        return
    plain = np.array([i for i in range(clip.ns) if i not in clip.mu], int)
    ga = torch.exp(att).to(F32)
    for c in clip.st_classes:
        Lps = min(clip.Lp, int((START_PATH_S if c.reach < 0.2 * SR else 3.0) * SR))
        if not len(plain):
            return
        need = clip.Lw + Lps + 2 * c.reach + c.hm + 2
        n = _nfft(need + c.guard, c.hm)
        per = max(1, int(clip.mem // (8 * n * 4)))
        for si in [plain[i:i + per] for i in range(0, len(plain), per)]:
            st = torch.as_tensor(si, device=dev)
            a0 = on[si] - sm.LEAD + clip.start_delay[si]
            s0 = ((on[si] - sm.LEAD - c.reach) // c.hm) * c.hm
            b = torch.arange(n // 2 + 1, device=dev)
            wav = torch.einsum("sb,sbt->st", ga[st], clip.start_w[clip.start_ix[st]])
            t = torch.as_tensor(a0, device=dev)[:, None] + torch.arange(clip.Lw, device=dev)[None, :]
            wav = wav * ((t >= 0) & (t < clip.T))
            X = torch.fft.rfft(wav, n) * _cis(b[None, :] * torch.as_tensor(a0 - s0, device=dev)[:, None], n)
            H = clip.H(n, Lps if Lps < clip.Lp else None)
            if H is not None:
                X = X * H[torch.as_tensor(clip.reg[si], device=dev)]
            s0t = torch.as_tensor(s0, device=dev)
            for h, L, bins, G, base, nc in clip._start_groups(c, n):
                nf, Sg = bins.shape
                fo = -(-Sg // L)
                per = max(1, int(clip.mem // (16 * nf * max(fo * L, Sg))))
                for q0 in range(0, len(si), per):
                    Z = X[q0:q0 + per][:, bins] * G
                    Z = torch.nn.functional.pad(Z, (0, fo * L - Sg))
                    if fo > 1:
                        Z = Z.reshape(Z.shape[0], nf, fo, L).sum(2)
                    z = torch.fft.ifft(Z) * (L / n)
                    lev = z.real ** 2 + z.imag ** 2
                    m = lev.shape[0]
                    cell = torch.div(s0t[q0:q0 + per], h, rounding_mode="floor")[:, None] + torch.arange(L, device=dev)[None, :]
                    lev = lev * (cell * h - s0t[q0:q0 + per][:, None] <= need)[:, None, :]
                    sk.add(st[q0:q0 + per][:, None].expand(-1, nf).reshape(-1), base[None, :].expand(m, -1).reshape(-1), nc,
                           cell[:, None, :].expand(-1, nf, -1).reshape(-1, L), lev.reshape(-1, L))


MBLK = 4096                  # samples of one block of the mean's waveform


def _mean_jobs(clip, on):
    """The strikes with a repeatable part, batched by key and frame: [((strikes [m], members [m]), frame length, frames' first samples)],
    a row per member. The frames carry the reference's margin (the looks' longest reach) on both sides of the strike's whole content."""
    M, hm = clip.edge_M + 64, clip.E.hmax
    out = {}
    for i in clip.mu:
        lead = max(sm.LEAD - int(clip.start_delay[i]), sm.LEAD)
        s0 = ((on[i] - lead - M) // hm) * hm
        rel = int(clip.S.end[i]) + clip.bank.kd[clip.key_ix[i]].damper.wave.shape[1] if clip.bank.kd[clip.key_ix[i]].damper is not None and clip.S.end[i] < 1 << 39 else 0
        end = min(on[i] + max(int(clip.cut[i]), clip.Lw + int(clip.start_delay[i]), rel), clip.T) + clip.Lp + M
        out.setdefault((int(clip.key_ix[i]), _nfft(int(max(end - s0, hm)), hm)), []).extend([(i, s0, q) for q in range(len(clip.mu[i]))])
    jobs = []
    for (_, n), v in sorted(out.items()):
        per = max(1, int(clip.mem * 5 // (8 * n * 4)))
        jobs += [((np.array([x[0] for x in v[q:q + per]]), np.array([x[2] for x in v[q:q + per]])), n, np.array([x[1] for x in v[q:q + per]])) for q in range(0, len(v), per)]
    return jobs


def _exp_sum(W, lam, n):
    """[m, n] Re sum_k W[m, k] exp(lam[k] t), t = 0 .. n - 1, in blocks of MBLK."""
    dev = W.device
    nb = -(-max(n, 1) // MBLK)
    tb = torch.arange(nb, device=dev, dtype=F64) * MBLK
    phi = torch.exp(lam[:, None] * torch.arange(min(MBLK, max(n, 1)) if nb == 1 else MBLK, device=dev, dtype=F64)[None]).to(C64)      # [K, MBLK]
    Z = (W[:, None, :] * torch.exp(lam[None, :] * tb[:, None])[None]).to(C64)                                      # [m, nb, K]
    return (Z @ phi).real.reshape(len(W), -1)[:, :n]


def _mean_waves(clip, row, n, s0, on, lvl, dec, att, dmp=None, tun=None, shp=None):
    """[m, n] the repeatable part's waveforms of one key's rows (strikes, members) (the mean amplitudes' modes and the start) on frames from s0.
    lvl [m, ncl], att [m, NB] per strike, dec [ncl] the key's (leaves when a gradient is wanted)."""
    dev = clip.dev
    si, mi = row
    kd = clip.bank.kd[clip.key_ix[si[0]]]
    ci = torch.as_tensor([kd.clusters.index(c) for c in kd.cl], device=dev)
    lam = torch.complex(-torch.as_tensor(kd.rate, dtype=F64, device=dev) * torch.exp(dec[ci]) / SR,
                        torch.as_tensor(TWO_PI * kd.f * clip.pitch / SR, dtype=F64, device=dev) * (1.0 if tun is None else 2.0 ** (tun[ci] / 1200)))
    mu = torch.as_tensor(np.stack([clip.mu[int(i)][q] for i, q in zip(si, mi)]), dtype=C128, device=dev) * torch.exp(0.5 * lvl[:, ci])
    if shp is not None and (shp.requires_grad or bool(shp.any())):
        mu = mu * torch.exp(shp[ci] * torch.as_tensor(sm.tilt(kd), dtype=F64, device=dev))[None]
    Lc = int(max(min(clip.T - on[i], clip.cut[i]) for i in si))
    x = _exp_sum(mu, lam, Lc)                                                                                      # from the onset
    tau = torch.arange(x.shape[1], device=dev)
    ont = torch.as_tensor(on[si], device=dev)[:, None]
    env = torch.ones(x.shape[1], device=dev)
    env[:RISE] = 0.5 * (1 - torch.cos(math.pi * tau[:RISE] / RISE))
    over = torch.clamp(tau[None] - torch.as_tensor(np.minimum(clip.S.end[si], 1 << 40), device=dev)[:, None], min=0)
    place = lambda v, a: torch.zeros(len(si), n, device=dev).scatter_add(1, *_into(v, a, n))
    cut, s0t = torch.as_tensor(clip.cut[si], device=dev)[:, None], torch.as_tensor(s0, device=dev)[:, None]
    end = np.minimum(clip.S.end[si], 1 << 40)
    law = kd.damper is not None and kd.damper.law is not None
    if law:
        x = x * env[None] * (over == 0)                                          # the key-up's own sample is free (the law is 0 dB there)
    elif kd.damper is not None:
        x = x * env[None]
    else:
        x = x * env[None] * torch.exp(-(kd.damp / SR) * over.to(F64)).to(F32)
    out = place(x * (tau[None] < cut), ont + tau[None] - s0t)
    Lu = int(np.max(np.minimum(clip.T - on[si], clip.cut[si]) - end))
    if law and Lu > 0:
        # after the key-up: the modes from their state there, without their own decay, times the partial's law: one exponential per knot interval
        kn = kd.damper.knots
        et = torch.as_tensor(np.minimum(end, 1 << 30), device=dev)
        live = torch.as_tensor(end < 1 << 30, device=dev)[:, None]
        W = mu * torch.exp(lam[None] * et[:, None]) * live
        om = 1j * lam.imag
        if kd.damper.lh is None:                                                 # the short holds' law, the long ones'
            pt = np.array([[dict(kd.damper.parts(int(e))).get(h, 0.0) for h in (0, 1)] for e in end])
            laws = [(kd.damper.law[h], pt[:, h]) for h in (0, 1) if pt[:, h].any()]
        else:                                                                    # a law and a turn of phase for every hold
            hd = np.array([int(e) + kd.rep.times(clip.S.vel[i])[1] if e < 1 << 30 else -1 for e, i in zip(end, si)])
            laws = [(kd.damper.curve(h), (hd == h).astype(float)) for h in sorted(set(hd[hd >= 0].tolist()))]
        xa = 0.0
        for law_, part in laws:
            lw = torch.as_tensor(law_.real, dtype=F64, device=dev)
            lw = lw if dmp is None else lw * torch.exp(dmp[:, None])
            lw = (torch.complex(lw, torch.as_tensor(law_.imag, dtype=F64, device=dev)) if np.iscomplexobj(law_) else lw)[ci]           # [K, knots]
            Wh = W * torch.as_tensor(part, device=dev)[:, None]
            seg = []
            for q in range(len(kn) - 1):
                a, b = int(kn[q]), int(min(kn[q + 1], Lu))
                if b <= a:
                    break
                sl_ = (lw[:, q + 1] - lw[:, q]) / float(kn[q + 1] - kn[q])
                seg.append(_exp_sum(Wh * torch.exp(om * a + lw[:, q])[None], om + sl_, b - a))
            xa = xa + torch.cat(seg, 1)
        u = torch.arange(xa.shape[1], device=dev)[None] + et[:, None]
        ri = torch.where(u < RISE, 0.5 * (1 - torch.cos(math.pi * u / RISE)), torch.ones((), device=dev))
        ok = (u < cut) & (torch.arange(xa.shape[1], device=dev)[None] > 0)
        out = out + place(xa * ri * ok, ont + u - s0t)
    if kd.damper is not None and (end < 1 << 30).any():
        L = kd.damper.wave.shape[1]
        w = torch.as_tensor(np.stack([kd.damper.off(clip.S.end[i] + kd.rep.times(clip.S.vel[i])[1], clip.S.vel[i]) if clip.S.end[i] < 1 << 30 else np.zeros(L) for i in si]), dtype=F32, device=dev)
        out = out + place(w, ont + torch.as_tensor(np.minimum(end, 1 << 30), device=dev)[:, None] + torch.arange(L, device=dev)[None] - s0t)
    if clip.with_start:
        if clip.mem_w:
            W0 = torch.stack([clip.mem_w[int(clip.S.key[i]), float(clip.S.vel[i]), float(clip.S.soft[i])][q] for i, q in zip(si, mi)])
        else:
            W0 = clip.start_w[clip.start_ix[torch.as_tensor(si, device=dev)]]
        if kd.damper is not None and (clip.S.end[si] < clip.Lw).any():                                              # released within the start: damped with it
            e = {int(i): kd.damper.start_gains(np.arange(clip.Lw) - sm.LEAD + int(clip.start_delay[i]) - int(min(clip.S.end[i], 1 << 30)), int(min(clip.S.end[i], 1 << 30)) + kd.rep.times(clip.S.vel[i])[1]) for i in set(si.tolist())}
            g, h = (torch.as_tensor(np.stack([e[int(i)][q] for i in si]), dtype=F32, device=dev) for q in (0, 1))
            W0 = W0 * g[:, None] + kd.damper.knock(W0) * h
        w = torch.einsum("sb,sbt->st", torch.exp(att).to(F32), W0)
        a0 = torch.as_tensor(on[si] - sm.LEAD + clip.start_delay[si] - s0, device=dev)[:, None]
        out = out + place(w, a0 + torch.arange(clip.Lw, device=dev)[None])
    t = torch.as_tensor(s0, device=dev)[:, None] + torch.arange(n, device=dev)[None]
    return out * ((t >= 0) & (t < clip.T))


def _into(v, a, n):
    """scatter_add's arguments for values v at places a, those outside [0, n) set to nothing."""
    ok = (a >= 0) & (a < n)
    return torch.where(ok, a, 0), v * ok


def _mean_levels(clip, row, n, s0, x, sk, move=None):
    """The waveforms' levels in every filter over the strike's number of members, added into the sink. move [m]: a shift in samples (0; for its gradient)."""
    dev, F = clip.dev, clip.F
    si = row[0]
    share = torch.as_tensor([clip.mem_s[int(i)][q] for i, q in zip(*row)], device=dev, dtype=F32)[:, None, None]
    X = torch.fft.rfft(x, n)
    H = clip.H(n)
    if H is not None:
        X = X * H[torch.as_tensor(clip.reg[si], device=dev)]
    if move is not None:
        om = torch.arange(n // 2 + 1, device=dev, dtype=F64) * (TWO_PI / n)
        X = X * torch.polar(torch.ones(1, device=dev, dtype=F64), -(om[None] * move[:, None])).to(C64)
    st, s0t = torch.as_tensor(si, device=dev), torch.as_tensor(s0, device=dev)
    cls = torch.as_tensor([clip.cls[int(i)][q] for i, q in zip(*row)], device=dev)[:, None] * (F.next + 1) if clip.cls else 0      # a grid per class
    f0 = 0
    for li, l in enumerate(clip.E.looks):
        for gi, g in enumerate(l.groups):
            nf, h = len(g["ix"]), g["hop"]
            z = _band_z(clip.E, X, n, li, gi)
            lev = (z.real ** 2 + z.imag ** 2) * share                                        # [m, nf, n / h]
            cell = torch.div(s0t, h, rounding_mode="floor")[:, None] + torch.arange(lev.shape[-1], device=dev)[None]
            base = torch.as_tensor(F.base[f0:f0 + nf], device=dev)
            sk.add(st[:, None].expand(-1, nf).reshape(-1), (base[None].expand(len(si), -1) + cls).reshape(-1), int(F.nc[f0]),
                   cell[:, None].expand(-1, nf, -1).reshape(-1, cell.shape[-1]), lev.reshape(-1, lev.shape[-1]))
            f0 += nf


def _band_z(E, X, n, li, gi):
    """[m, nf, n / hop] the filters' complex outputs at the natural hop, as Engine.band's before its square: every k-th sample of an inverse
    transform of length L is the transform of length L / k of the spectrum folded k times."""
    idx, G, L, S = E._gidx(n, li, gi)
    k = E.looks[li].groups[gi]["k"]
    M = L // k
    Z = X[:, idx] * G
    if S > M:
        Z = torch.nn.functional.pad(Z, (0, -S % M))
        Z = Z.reshape(Z.shape[:2] + (-1, M)).sum(2)
    return torch.fft.ifft(Z, M, dim=-1) * (M / n)


def _band_adjoint(clip, row, n, s0, X, Ge):
    """[m, n / 2 + 1] the derivative of the sum over the cells of Ge x level by the members' spectra X (as d = Re sum conj(.) dX)."""
    dev, F, E = clip.dev, clip.F, clip.E
    si = row[0]
    share = torch.as_tensor([clip.mem_s[int(i)][q] for i, q in zip(*row)], device=dev, dtype=F32)[:, None, None]
    s0t = torch.as_tensor(s0, device=dev)
    cls = torch.as_tensor([clip.cls[int(i)][q] for i, q in zip(*row)], device=dev)[:, None, None] * (F.next + 1) if clip.cls else 0
    out = torch.zeros_like(X)
    f0 = 0
    for li, l in enumerate(E.looks):
        for gi, g in enumerate(l.groups):
            nf, h = len(g["ix"]), g["hop"]
            z = _band_z(E, X, n, li, gi)
            cell = torch.div(s0t, h, rounding_mode="floor")[:, None, None] + torch.arange(z.shape[-1], device=dev)[None, None]
            base = torch.as_tensor(F.base[f0:f0 + nf], device=dev)[None, :, None]
            ok = (cell >= 0) & (cell < int(F.nc[f0]))
            w = torch.where(ok, Ge[torch.where(ok, base + cell + cls, F.next)], 0.0) * share
            idx, G, L, S = E._gidx(n, li, gi)
            Y = torch.fft.fft(z * w, dim=-1)                                                  # [m, nf, M]
            M = Y.shape[-1]
            if S > M:
                Y = Y.repeat(1, 1, -(-S // M))
            out.index_add_(1, idx.reshape(-1), (Y[..., :S] * (G * (2.0 / n))).reshape(len(X), -1))
            f0 += nf
    return out


def _means(clip, P, on, sk):
    """The repeatable part (the mean amplitudes' modes and the start, one waveform per strike): its levels."""
    with torch.no_grad():
        for si, n, s0 in _mean_jobs(clip, on):
            _mean_levels(clip, si, n, s0, _mean_waves(clip, si, n, s0, on, *_mean_numbers(clip, P, si[0])), sk)


def _mean_numbers(clip, P, si):
    """lvl [m, ncl], dec [ncl], att [m, NB], dmp [ncl], tun [ncl], shp [ncl] of one key's strikes si."""
    k = int(clip.S.key[si[0]])
    ncl = len(P.lvl[k])
    l, a = P.lvl[k].detach()[None].repeat(len(si), 1), P.att[k].detach()[None].repeat(len(si), 1)
    if P.lvl_sp is not None:
        l = l + torch.stack([P.lvl_sp[clip.sp0[i]:clip.sp0[i] + ncl] for i in si]).detach()
    if P.att_s is not None:
        a = a + P.att_s[torch.as_tensor(si, device=clip.dev)].detach()
    return l, P.dec[k].detach().clone(), a, P.dmp[k].detach().clone(), P.tun[k].detach().clone(), P.shp[k].detach().clone()


class _SplitSink:
    def __init__(self, clip, ncls):
        self.n, self.acc = clip.F.next, torch.zeros(ncls * (clip.F.next + 1), device=clip.dev)

    add = GridSink.add


def split_levels(clip, P, ncls, delta=None, keep=None):
    """A clip of member strikes with classes (P.cls): [ncls, ntot] the levels per class. keep: a list that takes the waveforms
    with their graph, for a split_backward at the same numbers and offsets (then they are not made twice)."""
    on = clip.on0 + (0 if delta is None else np.asarray(delta, np.int64))
    sk = _SplitSink(clip, ncls)
    if keep is None:
        _means(clip, P, on, sk)
    else:
        for row, n, s0 in _mean_jobs(clip, on):
            with torch.enable_grad():
                lv = [v.requires_grad_(True) for v in _mean_numbers(clip, P, row[0])]
                x = _mean_waves(clip, row, n, s0, on, *lv)
            with torch.no_grad():
                _mean_levels(clip, row, n, s0, x.detach(), sk)
            keep.append((row, n, s0, lv, x))
    return sk.acc.reshape(ncls, -1)[:, :clip.F.ntot]


def split_backward(clip, P, G, delta=None, kept=None):
    """means_backward for G [ncls, ntot], a gradient per class. kept: what split_levels kept at these numbers."""
    on = clip.on0 + (0 if delta is None else np.asarray(delta, np.int64))
    pad = torch.zeros(G.shape[0], clip.F.next + 1 - clip.F.ntot, device=clip.dev)
    return means_backward(clip, P, on, torch.cat([G.to(F32), pad], 1).reshape(-1), kept)


def means_backward_ref(clip, P, on, Ge):
    """means_backward through autograd all the way (the definition; two to three times slower)."""
    B, dev = clip.bank, clip.dev
    z = lambda *n: torch.zeros(*n, dtype=F64, device=dev)
    g = dict(lvl_sp=z(len(clip.sp_s)), dec=z(B.n), att_s=z(clip.ns, sm.NB), on=z(clip.ns), dmp=z(B.n), tun=z(B.n), shp=z(B.n))
    for si, n, s0 in _mean_jobs(clip, on):
        row, si = si, si[0]
        a = int(clip.key_ix[si[0]])
        q = slice(int(B.p0[a]), int(B.p0[a + 1]))
        with torch.enable_grad():
            lv = [v.requires_grad_(True) for v in (*_mean_numbers(clip, P, si), z(len(si)))]
            x = _mean_waves(clip, row, n, s0, on, *lv[:6])
            sk = spec_cuda._Surrogate(clip, Ge)
            _mean_levels(clip, row, n, s0, x, sk, lv[6])
            d = torch.autograd.grad(sk.tot, lv, allow_unused=True)
        d = [v if v is not None else torch.zeros_like(u) for v, u in zip(d, lv)]
        for j, i in enumerate(si):
            g["lvl_sp"][clip.sp0[i]:clip.sp0[i] + d[0].shape[1]] += d[0][j]
        st = torch.as_tensor(si, device=dev)
        g["dec"][q] += d[1]
        g["att_s"].index_add_(0, st, d[2])
        g["dmp"][q] += d[3]
        g["tun"][q] += d[4]
        g["shp"][q] += d[5]
        g["on"].index_add_(0, st, d[6])
    return g


def means_backward(clip, P, on, Ge, kept=None):
    """d (sum of G x the repeatable part's level) / d its numbers: lvl_sp [nsp], dec [np], att_s [ns, NB], dmp [np], tun [np], shp [np], on [ns]. The filters by their
    adjoint (_band_adjoint), the waveforms by autograd."""
    B, dev = clip.bank, clip.dev
    z = lambda *n: torch.zeros(*n, dtype=F64, device=dev)
    g = dict(lvl_sp=z(len(clip.sp_s)), dec=z(B.n), att_s=z(clip.ns, sm.NB), on=z(clip.ns), dmp=z(B.n), tun=z(B.n), shp=z(B.n))
    for job in (_mean_jobs(clip, on) if kept is None else kept):
        row, n, s0 = job[:3]
        si = row[0]
        a = int(clip.key_ix[si[0]])
        q = slice(int(B.p0[a]), int(B.p0[a + 1]))
        if kept is None:
            with torch.enable_grad():
                lv = [v.requires_grad_(True) for v in _mean_numbers(clip, P, si)]
                x = _mean_waves(clip, row, n, s0, on, *lv)
        else:
            lv, x = job[3:]
        with torch.no_grad():
            X = torch.fft.rfft(x.detach(), n)
            H = clip.H(n)
            if H is not None:
                H = H[torch.as_tensor(clip.reg[si], device=dev)]
                X = X * H
            Xa = _band_adjoint(clip, row, n, s0, X, Ge)
            om = torch.arange(n // 2 + 1, device=dev, dtype=F32) * (TWO_PI / n)
            don = (om * (Xa.real * X.imag - Xa.imag * X.real)).double().sum(1)                # moved by t the spectrum turns by exp(-i om t)
            if H is not None:
                Xa = Xa * H.conj()
            Xa[:, 1:(n + 1) // 2] *= 0.5
            xa = torch.fft.irfft(Xa, n) * n
        d = [*torch.autograd.grad(x, lv, grad_outputs=xa.to(x.dtype), allow_unused=True), don]
        lv = [*lv, don]
        d = [v if v is not None else torch.zeros_like(u) for v, u in zip(d, lv)]
        for j, i in enumerate(si):
            g["lvl_sp"][clip.sp0[i]:clip.sp0[i] + d[0].shape[1]] += d[0][j]
        st = torch.as_tensor(si, device=dev)
        g["dec"][q] += d[1]
        g["att_s"].index_add_(0, st, d[2])
        g["dmp"][q] += d[3]
        g["tun"][q] += d[4]
        g["shp"][q] += d[5]
        g["on"].index_add_(0, st, d[6])
    return g


def expected(E, P, S, sigma2, path=None, clip=None, delta=None):
    """As spec_model.expected with smear 0 and every filter: {li: [E per group]} with the floor sigma2 added (or None)."""
    c = clip or Clip(E, P, S, path)
    out = c.F.unflatten(expected_flat(c, P, delta))
    if sigma2 is not None:
        fl = E.floor(sigma2)
        out = {li: [a + b for a, b in zip(out[li], fl[li])] for li in out}
    return out

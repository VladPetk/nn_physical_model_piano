"""Stage 2 of docs/two_stage_plan.md: the stereo model of a piece on the GPU (the night brief's rung 1 onward).

    y_c(t) = g_c sum_r (h_cr * x_r)(t) + e_c(t),   c in {left, right}, r one of 8 registers of 11 keys (21-108 in order)

x_r is the sum of register r's strikes' modes as ``grown_ctx.Design`` builds them (block synthesis in blocks of 1024,
columns cut 80 dB down, ends from the pedal). h_cr is a response of 3 s. The residual is modelled per coefficient of
a circular MDCT (frames of 2048 with a sine window, hop 1024) of each channel: a 2 x 2 inverse covariance Lam_k per
coefficient k. The piece is padded with zeros to a whole number of hops; the circular transform is then square and
orthogonal (M^T M = M M^T = I), so a density on the coefficients is one on the samples. The strike prior per cluster
is the bank's ``cx_for(vel)`` with its eigenvalues floored as ``grown_ctx.Design.pinv2`` floors them.

The objective (decision D18 of the plan) is the marginal likelihood with the amplitudes integrated out:

    log p(y) = -J(a*) + 1/2 sum_k log det Lam_k - 1/2 log det H + 1/2 log det Q - (n/2) log 2 pi
    J(a) = 1/2 (Y - A a)^T Lam (Y - A a) + 1/2 x^T Q x,   x = (Re a, Im a),  H = A^T Lam A + Q

with Q the real form of 2 P^-1 and n the number of coefficients. The amplitudes a* (the posterior mean) come from
preconditioned conjugate gradients on H a = A^T Lam Y in the real inner product Re(u^H v), as in ``grown_ctx``. The
preconditioner and the log-determinant's estimate use each strike's own block H_ss, built by pushing the strike's own
columns through the path, the transform and the weights ("probing"; the closed form of ``grown_ctx`` does not exist
with a path).
"""

import math
import os
import numpy as np
import torch

from . import grown, grown_ctx as gc

SR = grown.SR
BLK = gc.BLK
NM = int(os.environ.get("PIANONN_NM", "1024"))   # MDCT hop (frames of 2 NM); the time grid test sets it (scripts/stage2_grid.py)
HLEN = 3 * SR             # the path's length
NREG = 8
DIRECT = int(0.030 * SR)  # the path's direct part
OCT = (125, 250, 500, 1000, 2000, 4000, 8000)


def next_fast(n):
    """The smallest 2^a 3^b 5^c >= n."""
    best = 1 << int(math.ceil(math.log2(n)))
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            best = min(best, p)
            p35 *= 3
        p5 *= 5
    return best


def reg_of(k):
    return min(max((int(k) - 21) // 11, 0), NREG - 1)


def band_of_bins(n=NM):
    """Octave band index (0..6, centres OCT) of each MDCT bin."""
    f = (np.arange(n) + 0.5) * SR / (2 * n)
    edges = np.array(OCT[1:]) / np.sqrt(2)
    return np.searchsorted(edges, f)


# ---------------------------------------------------------------- the transform

class MDCT:
    """The circular MDCT of hop N on signals whose length is a multiple of N; orthonormal."""

    def __init__(self, dev, N=NM):
        self.N, self.dev = N, dev
        n = torch.arange(2 * N, dtype=torch.float64, device=dev)
        b = torch.arange(N, dtype=torch.float64, device=dev)
        n0 = 0.5 + N / 2
        self.w = torch.sin(math.pi * (n + 0.5) / (2 * N))
        self.pre = torch.exp(-1j * math.pi * n / (2 * N))
        self.post = torch.exp(-1j * math.pi * n0 * (b + 0.5) / N) * math.sqrt(2.0 / N)
        self.ipre = torch.exp(1j * math.pi * n0 * b / N)
        self.ipost = torch.exp(1j * math.pi * (n + n0) / (2 * N)) * math.sqrt(2.0 / N)
        self._c = {}

    def _k(self, dtype):
        if dtype not in self._c:
            cd = torch.complex64 if dtype == torch.float32 else torch.complex128
            self._c[dtype] = (self.w.to(dtype), self.pre.to(cd), self.post.to(cd), self.ipre.to(cd), self.ipost.to(cd))
        return self._c[dtype]

    def frames_fwd(self, fr):
        """[..., F, 2N] frames (already cut) -> [..., F, N] coefficients."""
        w, pre, post, _, _ = self._k(fr.dtype)
        U = torch.fft.fft(fr * w * pre, dim=-1)[..., :self.N]
        return (U * post).real

    def frames_inv(self, X):
        """[..., F, N] -> [..., F, 2N] windowed frames (to be overlap-added)."""
        w, _, _, ipre, ipost = self._k(X.dtype)
        Z = torch.zeros(X.shape[:-1] + (2 * self.N,), dtype=ipre.dtype, device=X.device)
        Z[..., :self.N] = X * ipre
        u = torch.fft.ifft(Z, dim=-1) * (2 * self.N)
        return (u * ipost).real * w

    def fwd(self, x):
        """[..., T'] (T' = F N, circular) -> [..., F, N]."""
        N = self.N
        xx = torch.cat([x, x[..., :N]], -1)
        return self.frames_fwd(xx.unfold(-1, 2 * N, N))

    def inv(self, X):
        """[..., F, N] -> [..., T']: the transpose of fwd (= its inverse)."""
        N = self.N
        v = self.frames_inv(X)
        F = X.shape[-2]
        first = v[..., :N].reshape(X.shape[:-2] + (F * N,))
        second = v[..., N:].reshape(X.shape[:-2] + (F * N,))
        return first + torch.roll(second, N, -1)


# ---------------------------------------------------------------- the path

def planted_hall(drr, seed, t60=None, n=HLEN):
    """``hall()`` of runs/plan_checks/u1_hall/drr.py: a direct impulse and a noise tail from 5 ms; per octave band the
    tail decays at t60[band] and holds 10^(-drr/10) of the direct impulse's energy in that band."""
    t60 = t60 or {125: 2.65, 250: 2.30, 500: 1.91, 1000: 1.82, 2000: 1.73, 4000: 1.40, 8000: 1.2}
    bands = OCT
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    f = np.fft.rfftfreq(n, 1 / SR)
    W = np.fft.rfft(rng.standard_normal(n))
    h = np.zeros(n)
    for c in bands:
        lo = 0.0 if c == bands[0] else c / np.sqrt(2)
        hi = SR / 2 + 1 if c == bands[-1] else c * np.sqrt(2)
        band = np.fft.irfft(W * ((f >= lo) & (f < hi)), n) * 10 ** (-3 * t / t60[c])
        band[:int(0.005 * SR)] = 0
        frac = np.mean((f >= lo) & (f < hi))
        h += band * np.sqrt(10 ** (-drr / 10) * frac / np.sum(band ** 2))
    h[0] = 1.0
    return h


class Path:
    """Linear convolution of the registers' signals with h [C, R, L], cropped to the piece: y_c = sum_r h_cr * x_r on
    [0, T); chunked overlap-add with FFTs of nf points (one chunk when nf >= T + L)."""

    def __init__(self, h, T, nf=None):
        self.T, self.L = int(T), h.shape[-1]
        if nf is None:
            nf = 1 << int(math.ceil(math.log2(min(T + self.L, 1 << 22))))
            nf = max(nf, 1 << int(math.ceil(math.log2(2 * self.L))))
        self.nf = nf
        self.lc = nf - self.L
        self.set_h(h)

    def set_h(self, h):
        self.h = h                                        # torch [C, R, L]
        self.Hf = torch.fft.rfft(h, self.nf)              # [C, R, nf/2+1]

    def fwd(self, x):
        T, nf, lc = self.T, self.nf, self.lc
        out = torch.zeros(self.h.shape[0], T + nf, dtype=x.dtype, device=x.device)
        for c0 in range(0, T, lc):
            Xf = torch.fft.rfft(x[:, c0:c0 + lc], nf)
            out[:, c0:c0 + nf] = out[:, c0:c0 + nf] + torch.fft.irfft(torch.einsum("crf,rf->cf", self.Hf, Xf), nf)
        return out[:, :T]

    def adj(self, g):
        T, nf, lc = self.T, self.nf, self.lc
        gp = torch.cat([g, torch.zeros(g.shape[0], nf, dtype=g.dtype, device=g.device)], 1)
        out = torch.zeros(self.h.shape[1], T, dtype=g.dtype, device=g.device)
        for c0 in range(0, T, lc):
            Gf = torch.fft.rfft(gp[:, c0:c0 + nf], nf)
            seg = torch.fft.irfft(torch.einsum("crf,cf->rf", torch.conj(self.Hf), Gf), nf)
            n = min(lc, T - c0)
            out[:, c0:c0 + n] = seg[:, :n]
        return out


# ---------------------------------------------------------------- the strikes' columns on the GPU

class Strikes:
    """The columns of a ``grown_ctx.Design`` (built with ngroup=1) on the GPU, with the modes' lam set from outside so
    that frequencies, rates and the damper can be differentiated. Layout (rows, lengths, cuts) is the Design's, fixed.
    synth(a) -> [NREG, T]; analyse(g [NREG, T]) -> [N] complex."""

    def __init__(self, D, dev, dtype=torch.float32):
        self.D, self.dev, self.dtype = D, dev, dtype
        self.cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.T, self.S, self.N = D.T, D.S, D.N
        self.keys = sorted(D.kd)
        self.reg = np.array([reg_of(k) for k in D.key])
        ar = torch.arange(BLK, dtype=torch.float64, device=dev)
        self.ar = ar
        self.batches = []
        for k in self.keys:
            d = D.kd[k]
            sk = np.nonzero(D.key == k)[0]
            K = d["K"]
            for piece in (0, 1):
                start = np.zeros(len(sk), np.int64) if piece == 0 else D.te[sk].astype(np.int64)
                n = (D.n1 if piece == 0 else D.n2)[sk].astype(np.int64)
                live = n > 0
                sk_, start, n = sk[live], start[live], n[live]
                if not len(sk_):
                    continue
                nb = -(-n // BLK)
                roff = np.concatenate([[0], np.cumsum(nb)])
                rstrike = np.repeat(np.arange(len(sk_)), nb)
                rb = np.arange(roff[-1]) - roff[:-1][rstrike]
                rtau = start[rstrike] + rb * BLK
                Lg = np.stack([D.L[D.off[x]:D.off[x] + K] for x in sk_])
                mask = Lg[rstrike] > rtau[:, None]
                valid = np.clip(n[rstrike] - rb * BLK, 0, BLK)
                rstart = D.on[sk_][rstrike] + rtau
                T = lambda v, dt=torch.int64: torch.as_tensor(np.ascontiguousarray(v), dtype=dt, device=dev)
                self.batches.append({
                    "key": k, "piece": piece, "reg": reg_of(k), "nrows": int(roff[-1]), "ns": len(sk_),
                    "strikes": T(sk_), "cols": T(D.off[sk_][:, None] + np.arange(K)[None, :]), "rs": T(rstrike),
                    "rtau": T(rtau, torch.float64), "er": T(D.er[sk_][rstrike], torch.float64),
                    "mask": T(mask, torch.bool), "valid": T(valid), "rstart": T(rstart)})
        self.base = {k: (D.kd[k]["f"].copy(), D.kd[k]["rate"].copy(), D.kd[k]["cluster"].copy()) for k in self.keys}
        self.dl = {k: torch.tensor(D.kd[k]["dl"], dtype=torch.float64, device=dev) for k in self.keys}
        self.set_lam({k: torch.as_tensor(D.kd[k]["lam"], device=dev) for k in self.keys})

    def set_lam(self, lam, dl=None):
        """lam: {key: complex128 [K] (sorted order)}; dl: {key: float64 tensor} (per sample). Builds F and E (in float64,
        cast to the working dtype; differentiable)."""
        self.lam = lam
        if dl is not None:
            self.dl = dl
        for bt in self.batches:
            k = bt["key"]
            lk, dk = lam[k], self.dl[k]
            x = lk[None, :] * bt["rtau"][:, None]
            if bt["piece"] == 1:
                x = x - (dk * (bt["rtau"] - bt["er"]))[:, None]
                e = lk - dk
            else:
                e = lk
            F = torch.where(bt["mask"], torch.exp(x), torch.zeros((), dtype=x.dtype, device=x.device))
            E = torch.exp(self.ar[:, None] * e[None, :])                       # [BLK, K]
            bt["F"] = F.to(self.cdtype)
            bt["Er"] = torch.cat([E.real.T, E.imag.T], 0).to(self.dtype)        # [2K, BLK]
            bt["Ea"] = torch.cat([E.real, -E.imag], 1).to(self.dtype)           # [BLK, 2K]

    def _dst(self, bt):
        idx = bt["rstart"][:, None] + torch.arange(BLK, device=self.dev)[None, :]
        ok = (torch.arange(BLK, device=self.dev)[None, :] < bt["valid"][:, None]) & (idx < self.T)
        return idx, ok

    def synth(self, a):
        T = self.T
        y = torch.zeros(NREG * (T + BLK), dtype=self.dtype, device=self.dev)
        for bt in self.batches:
            C = bt["F"] * a[bt["cols"]][bt["rs"]]
            Y = torch.cat([C.real, -C.imag], 1) @ bt["Er"]                       # [nrows, BLK]
            idx, ok = self._dst(bt)
            idx = torch.where(ok, idx, torch.full_like(idx, T)) + bt["reg"] * (T + BLK)
            y.index_add_(0, idx.reshape(-1), (Y * ok).reshape(-1))
        return y.view(NREG, T + BLK)[:, :T]

    def analyse(self, g):
        T = self.T
        gp = torch.cat([g, torch.zeros(NREG, BLK, dtype=g.dtype, device=g.device)], 1).reshape(-1)
        p = torch.zeros(self.N, dtype=self.cdtype, device=self.dev)
        for bt in self.batches:
            idx, ok = self._dst(bt)
            idx = torch.where(ok, idx, torch.full_like(idx, T)) + bt["reg"] * (T + BLK)
            Gb = gp[idx] * ok
            Q2 = Gb @ bt["Ea"]
            kg = Q2.shape[1] // 2
            Q = torch.complex(Q2[:, :kg], Q2[:, kg:])
            S = torch.zeros(bt["ns"], kg, dtype=self.cdtype, device=self.dev).index_add_(0, bt["rs"], torch.conj(bt["F"]) * Q)
            p.index_add_(0, bt["cols"].reshape(-1), S.reshape(-1))
        return p

    def columns(self, s, lam=None, dl=None):
        """Strike s's columns as time signals over its support [on, on + Lmax): complex [K, Lmax] (float64 phase),
        cut at each mode's length."""
        D = self.D
        k = int(D.key[s])
        lam = self.lam[k] if lam is None else lam
        dl = self.dl[k] if dl is None else dl
        Ls = torch.as_tensor(D.L[D.off[s]:D.off[s + 1]], device=self.dev)
        Lm = int(Ls.max())
        tau = torch.arange(Lm, dtype=torch.float64, device=self.dev)
        x = lam[:, None] * tau[None, :]
        te, er = float(D.te[s]), float(D.er[s])
        if te < Lm:
            x = torch.where(tau[None, :] >= te, x - dl * (tau[None, :] - er), x)
        return torch.where(tau[None, :] < Ls[:, None], torch.exp(x), torch.zeros((), dtype=x.dtype, device=x.device))


# ---------------------------------------------------------------- the prior

class Prior:
    """2 P^-1 per strike (complex K x K, the design's order), stacked per key."""

    def __init__(self, D, dev, cdtype):
        self.D = D
        self.per_key = {}
        for k in sorted(D.kd):
            sk = np.nonzero(D.key == k)[0]
            K = D.kd[k]["K"]
            Q = np.stack([D.pinv2(s) for s in sk])
            idx = D.off[sk][:, None] + np.arange(K)[None, :]
            self.per_key[k] = (torch.as_tensor(sk, device=dev), torch.as_tensor(idx, device=dev),
                               torch.as_tensor(Q, dtype=cdtype, device=dev))

        self.logg = None                      # a log scale of the prior's variance per mode (design order), or None

    def set_logg(self, logg):
        """P_s -> G^1/2 P_s G^1/2 with G = diag(exp(logg)) (per mode; constant within a cluster); differentiable."""
        self.logg = logg

    def apply(self, a):
        out = torch.zeros_like(a)
        for k, (sk, idx, Q) in self.per_key.items():
            if self.logg is None:
                out[idx] = torch.matmul(Q, a[idx][..., None])[..., 0]
            else:
                sc = torch.exp(-0.5 * self.logg[idx]).to(Q.dtype)
                out[idx] = sc * torch.matmul(Q, (sc * a[idx])[..., None])[..., 0]
        return out

    def real_block(self, s):
        """[2K, 2K] real form of 2 P_s^-1."""
        D = self.D
        Q = torch.as_tensor(D.pinv2(s))
        R = torch.cat([torch.cat([Q.real, -Q.imag], 1), torch.cat([Q.imag, Q.real], 1)], 0)
        if self.logg is not None:
            sc = torch.exp(-0.5 * self.logg[D.off[s]:D.off[s + 1]]).to(R.device, R.dtype)
            sc = torch.cat([sc, sc]).to(R.device)
            R = R.to(sc.device) * sc[:, None] * sc[None, :]
        return R

    def logdet(self):
        """sum over strikes of log det of the real form of 2 P_s^-1 (= 2 log det of the complex one)."""
        tot = 0.0
        for k, (sk, idx, Q) in self.per_key.items():
            tot += 2.0 * float(torch.linalg.slogdet(Q.to(torch.complex128))[1].sum())
        if self.logg is not None:
            tot -= 2.0 * float(self.logg.sum())
        return tot


# ---------------------------------------------------------------- the model of a piece

class Piece:
    """The stereo model of one piece: strikes (columns), path, gains, weights Lam per coefficient, prior.

    y: [2, T] (numpy or torch); h: [2, NREG, L]; lam_w: the weights, either [F, N] (diagonal, equal in both channels)
    or [3, F, N] (ll, lr, rr)."""

    def __init__(self, D, y, h, lam_w, dev, dtype=torch.float32, gain=None, nf=None, st=None):
        self.D, self.dev, self.dtype = D, dev, dtype
        self.st = Strikes(D, dev, dtype) if st is None else st
        self.cdtype = self.st.cdtype
        self.T = D.T
        self.Tp = -(-self.T // NM) * NM
        self.F = self.Tp // NM
        self.mdct = MDCT(dev)
        self.path = Path(torch.as_tensor(h, dtype=dtype, device=dev), self.T, nf)
        self.gain = torch.ones(2, dtype=dtype, device=dev) if gain is None else torch.as_tensor(gain, dtype=dtype, device=dev)
        self.set_weights(lam_w)
        self.prior = Prior(D, dev, self.cdtype)
        yt = torch.as_tensor(np.asarray(y), dtype=dtype, device=dev)
        self.Y = self.mdct.fwd(self.pad(yt))                                         # [2, F, N]
        self.blocks = None

    def pad(self, x):
        return torch.cat([x, torch.zeros(x.shape[:-1] + (self.Tp - x.shape[-1],), dtype=x.dtype, device=x.device)], -1)

    def set_weights(self, lam_w):
        lw = torch.as_tensor(lam_w, dtype=self.dtype, device=self.dev)
        if lw.dim() == 2:
            self.lw = torch.stack([lw, torch.zeros_like(lw), lw])
        else:
            self.lw = lw
        self.blocks = None

    def weight(self, C):
        ll, lr, rr = self.lw
        return torch.stack([ll * C[0] + lr * C[1], lr * C[0] + rr * C[1]])

    # the forward map and its adjoint
    def A(self, a):
        ev = getattr(self, "ev", None)
        x = self.st.synth(a[:self.D.N] if ev is not None else a)
        if ev is not None:
            x = x + ev.synth(a[self.D.N:])
        y = self.path.fwd(x)
        return self.gain[:, None, None] * self.mdct.fwd(self.pad(y))

    def At(self, C):
        g = self.mdct.inv(C * self.gain[:, None, None])[:, :self.T]
        gx = self.path.adj(g)
        p = self.st.analyse(gx)
        ev = getattr(self, "ev", None)
        if ev is not None:
            p = torch.cat([p, ev.analyse(gx)])
        return p

    def prior_apply(self, a):
        """The strikes' 2 P^-1 a, and the events' 2 / sigma^2 a."""
        out = self.prior.apply(a)
        ev = getattr(self, "ev", None)
        if ev is not None:
            out = torch.cat([out[:self.D.N], ev.prior2().to(a.dtype) * a[self.D.N:]])
        return out

    def H(self, a):
        return self.At(self.weight(self.A(a))) + self.prior_apply(a)

    def rhs(self):
        return self.At(self.weight(self.Y))

    # each strike's own block, by pushing its columns through the path, the transform and the weights
    def strike_coefs(self, s, cols=None):
        """Strike s's real columns (Re phi, -Im phi) through gain, path and the transform, on the frames they reach.
        Returns (frames [nf] global indices, C [2, 2K, nf, N])."""
        D, N = self.D, NM
        if cols is None:
            cols = self.st.columns(s)
        Ks = cols.shape[0]
        psi_all = torch.cat([cols.real, -cols.imag], 0)                            # [2K, Lm] (complex parts, float64)
        on = int(D.on[s])
        r = int(self.st.reg[s])
        Lm = psi_all.shape[1]
        ln = min(Lm + self.path.L - 1, self.T - on)                                # the convolved support, cropped
        nf = next_fast(Lm + self.path.L)
        pdt = getattr(self, "probe_dtype", None) or self.dtype
        Hf = torch.fft.rfft(self.path.h[:, r, :].to(pdt), nf)                      # [2, nf/2+1]
        f0 = on // N - 1
        f1 = (on + ln - 1) // N
        whole = f1 - f0 + 1 >= self.F
        nfr = self.F if whole else f1 - f0 + 1
        if not whole:
            pos = (torch.arange((nfr + 1) * N, device=self.dev) + f0 * N) % self.Tp   # circular positions
            rel = pos - on
            ok = (rel >= 0) & (rel < ln)
            rel_ok = rel[ok]
        # columns in chunks, so that a long strike fits
        step = max(1, int(2.5e8 // (nfr * 2 * N * 8 * 2)))
        Cs = []
        for j0 in range(0, 2 * Ks, step):
            psi = psi_all[j0:j0 + step].to(pdt)
            n2 = psi.shape[0]
            z = torch.fft.irfft(Hf[:, None, :] * torch.fft.rfft(psi, nf)[None, :, :], nf)[:, :, :ln]   # [2, n2, ln]
            z = z * self.gain[:, None, None].to(pdt)
            if whole:
                buf = torch.zeros(2, n2, self.Tp, dtype=pdt, device=self.dev)
                buf[:, :, on:on + ln] = z
                Cs.append(self.mdct.fwd(buf))
            else:
                buf = torch.zeros(2, n2, (nfr + 1) * N, dtype=pdt, device=self.dev)
                buf[:, :, ok] = z[:, :, rel_ok]
                Cs.append(self.mdct.frames_fwd(buf.unfold(-1, 2 * N, N)))
        C = Cs[0] if len(Cs) == 1 else torch.cat(Cs, 1)
        frames = torch.arange(self.F, device=self.dev) if whole else (torch.arange(nfr, device=self.dev) + f0) % self.F
        return frames, C

    def strike_gram(self, s, cols=None):
        """Psi_s^T Lam Psi_s [2K, 2K] (real), without the prior."""
        frames, C = self.strike_coefs(s, cols)
        lw = self.lw[:, frames, :].to(C.dtype)                                     # [3, nf, N]
        Z = torch.stack([lw[0] * C[0] + lw[1] * C[1], lw[1] * C[0] + lw[2] * C[1]])
        n2 = C.shape[1]
        return C.reshape(2, n2, -1)[0] @ Z.reshape(2, n2, -1)[0].T + C.reshape(2, n2, -1)[1] @ Z.reshape(2, n2, -1)[1].T

    def build_blocks(self, strikes=None, log=None):
        """H_ss = Psi_s^T Lam Psi_s + Q_s (real [2K, 2K], float64) per strike, and its Cholesky factor."""
        D = self.D
        out = {}
        for i, s in enumerate(range(D.S) if strikes is None else strikes):
            G = self.strike_gram(s).to(torch.float64)
            Hs = G + self.prior.real_block(s).to(G.device)
            Hs = (Hs + Hs.T) / 2
            out[s] = Hs
        self.blocks = out
        self._pc = None
        return out

    def precond_setup(self):
        """Per key: the strikes' block inverses in real form [n_s, 2K, 2K] (working dtype)."""
        if self.blocks is None:
            self.build_blocks()
        self._pc = {}
        self.pc_clipped = 0
        for k, (sk, idx, Q) in self.prior.per_key.items():
            Hs = torch.stack([self.blocks[int(s)] for s in sk.tolist()])
            L, info = torch.linalg.cholesky_ex(Hs)
            if bool((info > 0).any()):
                # a block the working precision left indefinite: its eigenvalues clipped at 1e-7 of its largest
                # (the preconditioner only; the solution does not depend on it)
                bad = torch.nonzero(info > 0)[:, 0]
                w, V = torch.linalg.eigh(Hs[bad])
                w = torch.clamp(w, min=1e-7 * w[:, -1:])
                Hs = Hs.clone()
                Hs[bad] = (V * w[:, None, :]) @ V.transpose(-1, -2)
                L = torch.linalg.cholesky(Hs)
                self.pc_clipped += len(bad)
            I = torch.eye(Hs.shape[-1], dtype=Hs.dtype, device=Hs.device).expand_as(Hs)
            self._pc[k] = (idx, torch.cholesky_solve(I, L).to(self.dtype))

    def precond(self, r):
        if getattr(self, "_pc", None) is None:
            self.precond_setup()
        z = torch.zeros_like(r)
        for k, (idx, Mi) in self._pc.items():
            rv = r[idx]
            K = rv.shape[1]
            v = torch.cat([rv.real, rv.imag], 1)[..., None]
            u = torch.matmul(Mi, v)[..., 0]
            z[idx] = torch.complex(u[:, :K], u[:, K:])
        ev = getattr(self, "ev", None)
        if ev is not None:
            hr, hi = ev.precond_diag()
            z[self.D.N:] = torch.complex(r[self.D.N:].real / hr.to(r.real.dtype), r[self.D.N:].imag / hi.to(r.real.dtype))
        return z

    def solve(self, x0=None, tol=1e-4, maxiter=200, log=None, every=20, b=None):
        """PCG on H a = A^T Lam Y. Returns (a, info: iters, resid history, seconds per iteration)."""
        import time
        b = self.rhs() if b is None else b
        dot = lambda u, v: float(torch.real(torch.vdot(u, v)))
        x = self.precond(b) if x0 is None else x0.clone()
        r = b - self.H(x)
        nb = math.sqrt(dot(b, b))
        z = self.precond(r)
        p = z.clone()
        rz = dot(r, z)
        hist = [math.sqrt(dot(r, r)) / nb]
        it = 0
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        while hist[-1] > tol and it < maxiter:
            Hp = self.H(p)
            alpha = rz / dot(p, Hp)
            x = x + alpha * p
            r = r - alpha * Hp
            hist.append(math.sqrt(dot(r, r)) / nb)
            z = self.precond(r)
            rz_new = dot(r, z)
            p = z + (rz_new / rz) * p
            rz = rz_new
            it += 1
            if log and it % every == 0:
                log(f"      cg {it}: relative residual {hist[-1]:.2e}")
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / max(it, 1)
        return x, {"iters": it, "resid": hist, "sec_per_iter": dt}

    # the objective's parts at given amplitudes
    def J(self, a):
        R = self.Y - self.A(a)
        data = 0.5 * float(torch.sum(R * self.weight(R)))
        pa = self.prior_apply(a)
        pr = 0.5 * float(torch.real(torch.vdot(a, pa)))
        return data, pr

    def logdet_lam(self):
        if getattr(self, "ldl", None) is not None:
            return float(torch.sum(self.ldl.to(torch.float64)))
        ll, lr, rr = self.lw.to(torch.float64)
        return float(torch.sum(torch.log(ll * rr - lr * lr)))


# ================================================================ rung 2: the parameters, the variance, the objective

LN2C = math.log(2.0) / 1200.0     # a cent in log frequency
B_UNIT = 1e-4                     # the inharmonicity departure is counted in units of 1e-4


def partial_numbers(k, f, cluster):
    """Per cluster of key k, its partial number: the cluster's mean frequency over the key's equal-tempered pitch,
    rounded (at least 1). Decision: the stretch makes this read high for the bass's highest partials, which only
    spreads an inharmonicity change differently along them."""
    fet = 440.0 * 2 ** ((int(k) - 69) / 12)
    return {int(c): max(1, int(round(float(np.mean(f[cluster == c])) / fet))) for c in np.unique(cluster)}


def oct_weights(n=NM):
    """[n, 7]: each MDCT bin's linear interpolation between the octave centres in log frequency, held at the ends."""
    f = (np.arange(n) + 0.5) * SR / (2 * n)
    x = np.clip(np.log2(f), np.log2(OCT[0]), np.log2(OCT[-1]))
    kn = np.log2(np.array(OCT, float))
    i = np.clip(np.searchsorted(kn, x, side="right") - 1, 0, len(kn) - 2)
    t = (x - kn[i]) / (kn[i + 1] - kn[i])
    W = np.zeros((n, len(OCT)))
    W[np.arange(n), i] = 1 - t
    W[np.arange(n), i + 1] += t
    return W


class Theta:
    """The numbers that adapt (per key: tuning offset in cents, inharmonicity departure in units of 1e-4; per key and
    cluster: a shift in cents and a log decay factor) and the session's and piece's parameters (the path h [2, 8, L],
    the gains [2], the noise's log variance per channel at the octave knots [2, 7], log kappa per register at the
    knots [8, 7]); all float64 leaves. The modes: f = f0 exp(ln2/1200 (tune + shift) + 1e-4 inharm n^2 / 2),
    rate = rate0 exp(decay) (a cluster's modes move together; the first-order law of sqrt(1 + B n^2))."""

    KINDS = ("tune", "inharm", "shift", "decay", "h", "gain", "log_noise", "log_kappa")

    def __init__(self, st, h, dev, log_noise=None, log_kappa=None):
        self.dev = dev
        self.keys = list(st.keys)
        self.kidx = {k: i for i, k in enumerate(self.keys)}
        self.kc, self.mode_kc, self.mode_n2, self.f0, self.r0 = [], {}, {}, {}, {}
        for k in self.keys:
            f, r, cl = st.base[k]
            pn = partial_numbers(k, f, cl)
            base = len(self.kc)
            cls = sorted(pn)
            self.kc += [(k, c) for c in cls]
            pos = {c: base + i for i, c in enumerate(cls)}
            self.mode_kc[k] = torch.as_tensor([pos[int(c)] for c in cl], device=dev)
            self.mode_n2[k] = torch.as_tensor([float(pn[int(c)] ** 2) for c in cl], dtype=torch.float64, device=dev)
            self.f0[k] = torch.as_tensor(f, dtype=torch.float64, device=dev)
            self.r0[k] = torch.as_tensor(r, dtype=torch.float64, device=dev)
        z = lambda *n: torch.zeros(*n, dtype=torch.float64, device=dev)
        self.tune, self.inharm = z(len(self.keys)), z(len(self.keys))
        self.shift, self.decay = z(len(self.kc)), z(len(self.kc))
        self.h = torch.as_tensor(np.asarray(h), dtype=torch.float64, device=dev).clone()
        self.gain = torch.ones(2, dtype=torch.float64, device=dev)
        self.log_noise = z(2, len(OCT)) if log_noise is None else torch.as_tensor(log_noise, dtype=torch.float64, device=dev).clone()
        self.log_kappa = z(NREG, len(OCT)) if log_kappa is None else torch.as_tensor(log_kappa, dtype=torch.float64, device=dev).clone()

    def lam(self):
        out = {}
        for k in self.keys:
            i, mk = self.kidx[k], self.mode_kc[k]
            f = self.f0[k] * torch.exp(LN2C * (self.tune[i] + self.shift[mk]) + 0.5 * B_UNIT * self.inharm[i] * self.mode_n2[k])
            r = self.r0[k] * torch.exp(self.decay[mk])
            out[k] = torch.complex(-r, 2 * math.pi * f) / SR
        return out

    def leaves(self):
        return {n: getattr(self, n) for n in self.KINDS}

    def requires_grad_(self, flag=True):
        for n in self.KINDS:
            t = getattr(self, n).detach().clone()
            t.requires_grad_(flag)
            setattr(self, n, t)
        return self

    def detach(self):
        return self.requires_grad_(False)

    def copy(self):
        import copy as _c
        new = _c.copy(self)
        for n in self.KINDS:
            setattr(new, n, getattr(self, n).detach().clone())
        return new


class PathPrior:
    """The tail's Gaussian prior (the plan's 2, the path): per channel and register, the tail h[DIRECT:] in its own
    circular MDCT (hop NM), each coefficient zero-mean with variance s0_b exp(-ln(10^6) t_f / T60_b) (an energy decay
    of 60 dB in T60), b the coefficient's octave band, t_f its frame's centre after the direct part. s0 per band and
    the T60 are the session's (given here, learned later)."""

    def __init__(self, dev, t60, log_s0, L=HLEN):
        self.dev = dev
        n = L - DIRECT
        # the transform is circular: one hop of zeros goes before the tail, or the last frame wraps the tail's first
        # hop into the prior's smallest variance (the path check of 2026-12-03: that frame held the whole prior
        # gradient, 1e11 times the data's, and the prior held the tail at zero)
        self.Lt = NM + -(-n // NM) * NM
        self.F = self.Lt // NM
        self.mdct = MDCT(dev)
        bb = band_of_bins()
        tf = np.arange(self.F) * NM / SR                  # frame f's centre: f hops into the tail (frame 0 at its start)
        T6 = np.array([t60[c] for c in OCT])
        self.logvar_t = torch.as_tensor(-np.log(1e6) * tf[:, None] / T6[bb][None, :], device=dev)   # [F, N]
        self.bb = torch.as_tensor(bb, device=dev)
        self.log_s0 = torch.as_tensor(log_s0, dtype=torch.float64, device=dev)                       # [7]

    def coefs(self, h):
        t = h[..., DIRECT:]
        z = lambda m: torch.zeros(t.shape[:-1] + (m,), dtype=t.dtype, device=t.device)
        return self.mdct.fwd(torch.cat([z(NM), t, z(self.Lt - NM - t.shape[-1])], -1))

    def inv(self, C, n):
        """The tail of n samples from coefficients: the transpose of coefs (the padding's transpose is the crop)."""
        return self.mdct.inv(C)[..., NM:NM + n]

    def logp(self, h):
        C = self.coefs(h)
        lv = self.logvar_t + self.log_s0[self.bb][None, :]
        return -0.5 * torch.sum(C ** 2 / torch.exp(lv)) - 0.5 * float(np.prod(C.shape[:-2])) * float(torch.sum(lv + math.log(2 * math.pi)))

    @staticmethod
    def fit_s0(h, t60, dev):
        """log s0 per band, read off a given response (the mean of c^2 exp(+decay) over its tail coefficients)."""
        pp = PathPrior(dev, t60, np.zeros(len(OCT)), h.shape[-1])
        C = pp.coefs(torch.as_tensor(np.asarray(h), dtype=torch.float64, device=dev))
        e = (C ** 2 / torch.exp(pp.logvar_t)).mean(dim=tuple(range(C.dim() - 1)))
        return np.array([float(torch.log(e[pp.bb == b].mean())) for b in range(len(OCT))])


class Variance:
    """The predicted variance per coefficient (2 x 2 across the microphones): the noise spectrum per channel (log
    variance at the octave knots, interpolated in log frequency), plus kappa_r(f) times register r's expected energy
    E_r under the strike prior (the prior predictive, from the probe pass; refreshed between steps, not
    differentiated: decision). Lam = u V^-1 with the Student-t weights u per coefficient (fixed between solves)."""

    def __init__(self, P, nu=None):
        self.P = P
        self.Wb = torch.as_tensor(oct_weights(), device=P.dev)                     # [N, 7]
        self.E = None                                                               # [R, 3, F, N]
        self.S = None                                                               # [3, F, N] posterior predictive
        self.u = torch.ones(P.F, NM, dtype=torch.float64, device=P.dev)
        self.nu = nu

    def V(self, theta):
        noise = torch.exp(theta.log_noise @ self.Wb.T)                             # [2, N]
        Vll = noise[0][None, :].expand(self.P.F, NM)
        Vrr = noise[1][None, :].expand(self.P.F, NM)
        Vlr = torch.zeros_like(Vll)
        if self.E is not None:
            E = self.E
            kap = torch.exp(theta.log_kappa @ self.Wb.T).to(E.dtype)              # [R, N]
            Vll = Vll + torch.einsum("rn,rfn->fn", kap, E[:, 0]).to(Vll.dtype)
            Vlr = Vlr + torch.einsum("rn,rfn->fn", kap, E[:, 1]).to(Vll.dtype)
            Vrr = Vrr + torch.einsum("rn,rfn->fn", kap, E[:, 2]).to(Vll.dtype)
        return Vll, Vlr, Vrr

    def lw(self, theta):
        """Lam = u V^-1. det V = n_l n_r + n_l S_rr + n_r S_ll + det S, with n the noise (diagonal) and S the sum of
        the other terms, each positive semidefinite, so det S >= 0 exactly; it is computed so and held at >= 0
        (decision: the float32 prior-predictive map breaks that by rounding, and where the noise is 1e-10 of S the
        determinant then went negative: rung 6's smoke run)."""
        Vll, Vlr, Vrr = self.V(theta)
        noise = torch.exp(theta.log_noise @ self.Wb.T)                             # [2, N]
        nl, nr = noise[0][None, :].to(Vll.dtype), noise[1][None, :].to(Vll.dtype)
        Sll, Srr = Vll - nl, Vrr - nr
        det = nl * nr + nl * Srr + nr * Sll + torch.clamp(Sll * Srr - Vlr ** 2, min=0.0)
        u = self.u.to(det.dtype)
        # a fourth row: log det Lam = 2 log u - log det V (from the same determinant; the weights' own 2 x 2 cancels)
        return torch.stack([Vrr / det * u, -Vlr / det * u, Vll / det * u, 2 * torch.log(u) - torch.log(det)])

    def estep(self, theta, R):
        """The Student-t E-step: u_k = (nu + 2) / (nu + d_k), d_k = e_k^T V_k^-1 e_k + tr(V_k^-1 S_k) with e the residual
        at the posterior mean and S the posterior predictive covariance (per-strike blocks). Then nu by its M-step
        (if nu is not fixed). Returns the mean of u and nu."""
        from scipy.special import digamma
        from scipy.optimize import brentq
        Vll, Vlr, Vrr = [v.detach().to(torch.float64) for v in self.V(theta)]
        noise = torch.exp(theta.log_noise.detach() @ self.Wb.T).to(torch.float64)
        nl, nr = noise[0][None, :], noise[1][None, :]
        det = nl * nr + nl * (Vrr - nr) + nr * (Vll - nl) + torch.clamp((Vll - nl) * (Vrr - nr) - Vlr ** 2, min=0.0)
        R = R.detach().to(torch.float64)
        d = (Vrr * R[0] ** 2 - 2 * Vlr * R[0] * R[1] + Vll * R[1] ** 2) / det
        if self.S is not None:
            S = self.S.to(torch.float64)
            d = d + (Vrr * S[0] - 2 * Vlr * S[1] + Vll * S[2]) / det
        nu = 4.0 if self.nu is None else self.nu
        u = (nu + 2) / (nu + d)
        if getattr(self, "fit_nu", True):
            Elogu = float(torch.mean(torch.log(u))) + float(digamma((nu + 2) / 2) - np.log((nu + 2) / 2))
            m = Elogu - float(torch.mean(u))
            g = lambda v: 0.5 * np.log(v / 2) + 0.5 - 0.5 * digamma(v / 2) + 0.5 * m
            nu = brentq(g, 0.05, 1e4) if g(0.05) * g(1e4) < 0 else (1e4 if g(1e4) > 0 else 0.05)
            u = (nu + 2) / (nu + d)
        self.nu = float(nu)
        self.u = u
        return float(u.mean()), self.nu


def theta_logprior(theta, widths):
    """The adapted numbers' priors toward piano A (zero departures) and the gains' toward one (in log)."""
    lp = 0.0
    for n in ("tune", "inharm", "shift", "decay"):
        lp = lp - 0.5 * torch.sum(getattr(theta, n) ** 2) / widths[n] ** 2
    lp = lp - 0.5 * torch.sum(torch.log(theta.gain) ** 2) / widths["gain"] ** 2
    if hasattr(theta, "extra_logprior"):
        lp = lp + theta.extra_logprior(widths)
    return lp


def _apply(self, theta, var=None):
    """Set the operator from theta (differentiable when theta's leaves require grad)."""
    if hasattr(theta, "prior_logg"):
        self.prior.set_logg(theta.prior_logg(self.D))
    if hasattr(theta, "apply_strikes"):
        theta.apply_strikes(self.st)
    else:
        self.st.set_lam(theta.lam())
    self.path.set_h(theta.h.to(self.dtype))
    self.gain = theta.gain.to(self.dtype)
    if var is not None:
        if torch.is_grad_enabled():
            # the variance's intermediates recomputed in the backward pass instead of kept (memory: the rows' maps)
            from torch.utils.checkpoint import checkpoint
            lw64 = checkpoint(lambda _d: var.lw(theta), torch.zeros(1, device=self.dev, requires_grad=True), use_reentrant=False)
        else:
            lw64 = var.lw(theta)
        # log det Lam per coefficient from the variance's determinant: the weights' own 2 x 2 cancels where the
        # predicted variance is near rank one across the microphones (rung 6's runs read -inf, then nan)
        self.ldl = lw64[3]
        self.lw = lw64[:3].to(self.dtype)
    if getattr(self, "ev", None) is not None and hasattr(theta, "ev_w"):
        self.ev.set(theta.ev_w, theta.ev_logvar)


def _occam(self, strikes=None):
    """-1/2 sum_s (log det H_ss - log det Q_s): the blocks' estimate of the Occam term (differentiable)."""
    D = self.D
    tot = 0.0
    for s in (range(D.S) if strikes is None else strikes):
        G = self.strike_gram(s, self.st.columns(s)).to(torch.float64)
        Q = self.prior.real_block(s).to(G.device)
        Hs = G + Q
        tot = tot - 0.5 * (torch.linalg.slogdet((Hs + Hs.T) / 2)[1] - torch.linalg.slogdet(Q)[1])
    if strikes is None and getattr(self, "ev", None) is not None and self.ev.E:
        tot = tot + self.occam_events()
    return tot


def _L_parts(self, a, theta, var, widths, pathprior=None, occam=False):
    """The objective's parts at fixed amplitudes a (nats; differentiable in theta): data, the amplitudes' prior,
    1/2 log det Lam, the Occam blocks (optional), the numbers' priors, the path's prior, and -(n/2) log 2 pi."""
    self.apply(theta, var)
    R = self.Y - self.A(a)
    out = {"data": -0.5 * torch.sum(R * self.weight(R)).to(torch.float64),
           "amp_prior": -0.5 * torch.real(torch.vdot(a, self.prior_apply(a))).to(torch.float64)}
    if getattr(self, "ldl", None) is not None:
        out["logdet_lam"] = 0.5 * torch.sum(self.ldl.to(torch.float64))
    else:
        ll, lr, rr = self.lw.to(torch.float64)
        out["logdet_lam"] = 0.5 * torch.sum(torch.log(ll * rr - lr * lr))
    out["const"] = torch.tensor(-0.5 * R.numel() * math.log(2 * math.pi), dtype=torch.float64)
    out["theta_prior"] = theta_logprior(theta, widths)
    if pathprior is not None:
        out["path_prior"] = pathprior.logp(theta.h)
    if occam:
        out["occam"] = self.occam()
    return out


def _probe_pass(self, var=None, want_E=False, want_S=False, strikes=None):
    """One pass over the strikes: each strike's block H_ss (real, float64), and optionally the prior predictive
    energy per register E [R, 3, F, N] and the posterior predictive S [3, F, N] (block approximation)."""
    D = self.D
    blocks = {}
    E = torch.zeros(NREG, 3, self.F, NM, dtype=self.dtype, device=self.dev) if want_E else None
    S = torch.zeros(3, self.F, NM, dtype=self.dtype, device=self.dev) if want_S else None
    for s in (range(D.S) if strikes is None else strikes):
        frames, C = self.strike_coefs(s)
        lw = self.lw[:, frames, :].to(C.dtype)
        Z = torch.stack([lw[0] * C[0] + lw[1] * C[1], lw[1] * C[0] + lw[2] * C[1]])
        n2 = C.shape[1]
        Cf, Zf = C.reshape(2, n2, -1), Z.reshape(2, n2, -1)
        G = (Cf[0] @ Zf[0].T + Cf[1] @ Zf[1].T).to(torch.float64)
        Q = self.prior.real_block(s).to(G.device)
        Hs = G + Q
        Hs = (Hs + Hs.T) / 2
        blocks[s] = Hs
        for want, Sig, acc, r in ((want_E, None, E, int(self.st.reg[s])), (want_S, Hs, S, None)):
            if not want:
                continue
            M = torch.linalg.inv(Q) if Sig is None else torch.linalg.inv(Sig)
            Lc = torch.linalg.cholesky((M + M.T) / 2).to(C.dtype)                    # M = Lc Lc^T
            U = torch.einsum("im,cifn->cmfn", Lc, C)                               # [2, 2K, nf, N]
            e = torch.stack([(U[0] ** 2).sum(0), (U[0] * U[1]).sum(0), (U[1] ** 2).sum(0)]).to(self.dtype)   # [3, nf, N]
            if r is None:
                acc.index_add_(1, frames, e)
            else:
                acc[r].index_add_(1, frames, e)
    self.blocks = blocks
    self._pc = None
    if var is not None:
        if want_E:
            var.E = E
        if want_S:
            var.S = S
    return blocks, E, S


Piece.apply = _apply
Piece.occam = _occam
Piece.L_parts = _L_parts
Piece.probe_pass = _probe_pass


# ================================================================ rung 3: the onset search (D21)

def _backproject(self, Cw, frames, f0u, r, n_out, start):
    """The adjoint from weighted coefficients on a strike's frames ([2, nf, N]; f0u its first frame unwrapped, -1
    allowed) to register r's time signal on [start, start + n_out): the inverse transform locally (circular), the
    observed samples only, then the path's adjoint (correlation with h_cr summed over c) and the gains."""
    N = NM
    nfr = Cw.shape[1]
    v = self.mdct.frames_inv(Cw * self.gain[:, None, None].to(Cw.dtype))         # [2, nf, 2N]
    buf = torch.zeros(2, (nfr + 1) * N, dtype=v.dtype, device=v.device)
    buf[:, :nfr * N] += v[:, :, :N].reshape(2, -1)
    buf[:, N:] += v[:, :, N:].reshape(2, -1)
    if nfr == self.F:                                                             # the whole circle
        buf[:, :N] += buf[:, self.Tp:]
        buf = buf[:, :self.Tp]
        b0 = 0
    else:
        b0 = f0u * N
    L = self.path.L
    t = torch.arange(start, start + n_out + L, device=v.device)
    i = torch.remainder(t - b0, self.Tp)
    ok = (i < buf.shape[1]) & (t >= 0) & (t < self.T)
    seg = torch.where(ok[None, :], buf[:, torch.clamp(i, max=buf.shape[1] - 1)], torch.zeros((), dtype=v.dtype, device=v.device))
    nf = next_fast(n_out + 2 * L)
    G = torch.fft.rfft(seg, nf)
    Hf = torch.fft.rfft(self.path.h[:, r, :].to(seg.dtype), nf)
    return torch.fft.irfft((torch.conj(Hf) * G).sum(0), nf)[:n_out]


def onset_search(self, a, maxlag, strikes=None, g_full=None):
    """For each strike: the profile objective 1/2 b(d)^T H_ss^-1 b(d), b(d) = Psi_s(d)^T Lam r_-s, over integer
    offsets d in [-maxlag, maxlag], r_-s the coefficient residual with the strike's own sound added back (the other
    strikes fixed at a). H_ss at d = 0 stands for every d (exact where the weights do not change over the shift).
    Returns {s: (best offset in samples, profile [2 maxlag + 1])}."""
    D, N = self.D, NM
    if self.blocks is None:
        self.build_blocks()
    with torch.no_grad():
        R = self.Y - self.A(a)
        if g_full is None:
            gt = self.mdct.inv(self.weight(R) * self.gain[:, None, None])[:, :self.T]
            g_full = self.path.adj(gt)                                           # [NREG, T]
        out = {}
        for s in (range(D.S) if strikes is None else strikes):
            cols = self.st.columns(s)
            K = cols.shape[0]
            psi = torch.cat([cols.real, -cols.imag], 0).to(self.dtype)          # [2K, Lm]
            Lm = psi.shape[1]
            frames, C = self.strike_coefs(s, cols)
            av = a[self.D.off[s]:self.D.off[s + 1]]
            x = torch.cat([av.real, av.imag]).to(self.dtype)
            own = torch.einsum("cifn,i->cfn", C, x)                              # the strike's own sound [2, nf, N]
            lw = self.lw[:, frames, :]
            Wown = torch.stack([lw[0] * own[0] + lw[1] * own[1], lw[1] * own[0] + lw[2] * own[1]])
            on = int(D.on[s])
            r = int(self.st.reg[s])
            start = on - maxlag
            n_out = Lm + 2 * maxlag
            g_own = self._backproject(Wown, frames, on // NM - 1, r, n_out, start)
            gw = torch.zeros(n_out, dtype=self.dtype, device=self.dev)
            lo, hi = max(start, 0), min(start + n_out, self.T)
            gw[lo - start:hi - start] = g_full[r, lo:hi]
            gw = gw + g_own
            # b_j(d) = sum_tau gw(maxlag + d + tau) psi_j(tau)
            nf = next_fast(n_out + Lm)
            Bc = torch.fft.irfft(torch.fft.rfft(gw, nf)[None, :] * torch.conj(torch.fft.rfft(psi, nf)), nf)[:, :2 * maxlag + 1]
            Hi = torch.linalg.inv(self.blocks[s]).to(self.dtype)
            if getattr(self, "onset_rotate", True):
                # the shift as a change of each mode's complex amplitude: Psi(d) = Psi(0) diag(exp(-lam d)) + the onset's
                # edge, so H(d) ~ D^T H(0) D and the profile is p'^T H(0)^-1 p' with p'_j = p_j exp(conj(lam_j) d)
                # (decision; exact but for the edge of |d| samples)
                lam = self.st.lam[int(D.key[s])].to(torch.complex128)
                dd = torch.arange(-maxlag, maxlag + 1, dtype=torch.float64, device=self.dev)
                rot = torch.exp(torch.conj(lam)[:, None] * dd[None, :])                       # [K, nd]
                pc = torch.complex(Bc[:K].to(torch.float64), Bc[K:].to(torch.float64)) * rot
                Bc = torch.cat([pc.real, pc.imag], 0).to(self.dtype)
            prof = 0.5 * torch.einsum("id,ij,jd->d", Bc, Hi, Bc)
            out[s] = (int(torch.argmax(prof)) - maxlag, prof.cpu().numpy())
    return out


Piece._backproject = _backproject
Piece.onset_search = onset_search


def columns_at(self, s, on_new):
    """Strike s's columns (complex [K, Lm]) with its onset moved to on_new (the whole strike moves, the damper's
    landing with it), cut at 80 dB and at the piece's end as from there."""
    D = self.D
    k = int(D.key[s])
    d = D.kd[k]
    lam = self.lam[k]
    dl = float(self.dl[k]) if torch.is_tensor(self.dl[k]) else float(self.dl[k])
    room = max(D.T - int(on_new), 0)
    L = gc.column_lengths(d["rate"], int(D.te[s]), float(D.er[s]), dl, room)
    Lm = int(L.max())
    tau = torch.arange(Lm, dtype=torch.float64, device=self.dev)
    x = lam[:, None] * tau[None, :]
    te, er = float(D.te[s]), float(D.er[s])
    if te < Lm:
        x = torch.where(tau[None, :] >= te, x - self.dl[k] * (tau[None, :] - er), x)
    Lt = torch.as_tensor(L, device=self.dev)
    return torch.where(tau[None, :] < Lt[:, None], torch.exp(x), torch.zeros((), dtype=x.dtype, device=x.device))


Strikes.columns_at = columns_at


def _strike_coefs_at(self, s, on_new):
    """strike_coefs with the strike's onset at on_new."""
    D = self.D
    old = int(D.on[s])
    cols = self.st.columns_at(s, on_new)
    D.on[s] = on_new
    try:
        return self.strike_coefs(s, cols)
    finally:
        D.on[s] = old


def onset_search_exact(self, a, maxlag, strikes=None, coarse=24):
    """The exact conditional profile per strike: at each candidate onset the strike's own block probed again,
    profile(d) = 1/2 b^T H(d)^-1 b - 1/2 log det H(d), b = Psi(d)^T Lam r_-s, the other strikes fixed at a. Candidates:
    a grid of `coarse` samples over +-maxlag, then every sample within one coarse step of the best."""
    D = self.D
    out = {}
    with torch.no_grad():
        R = self.Y - self.A(a)
        for s in (range(D.S) if strikes is None else strikes):
            on0 = int(D.on[s])
            frames, C = self.strike_coefs(s)
            av = a[D.off[s]:D.off[s + 1]]
            x = torch.cat([av.real, av.imag]).to(C.dtype)
            Rm = R.clone()
            Rm[:, frames, :] += torch.einsum("cifn,i->cfn", C, x).to(R.dtype)
            Q = self.prior.real_block(s).to(self.dev)
            cache = {}

            def prof(d):
                if d in cache:
                    return cache[d]
                fr, Cd = self._strike_coefs_at(s, on0 + d)
                lw = self.lw[:, fr, :].to(Cd.dtype)
                r = Rm[:, fr, :].to(Cd.dtype)
                Wr = torch.stack([lw[0] * r[0] + lw[1] * r[1], lw[1] * r[0] + lw[2] * r[1]])
                b = torch.einsum("cifn,cfn->i", Cd, Wr).to(torch.float64)
                Z = torch.stack([lw[0] * Cd[0] + lw[1] * Cd[1], lw[1] * Cd[0] + lw[2] * Cd[1]])
                n2 = Cd.shape[1]
                G = (Cd.reshape(2, n2, -1)[0] @ Z.reshape(2, n2, -1)[0].T + Cd.reshape(2, n2, -1)[1] @ Z.reshape(2, n2, -1)[1].T).to(torch.float64)
                H = (G + Q + (G + Q).T) / 2
                Lc = torch.linalg.cholesky(H)
                v = torch.cholesky_solve(b[:, None], Lc)[:, 0]
                val = 0.5 * float(b @ v) - float(torch.log(torch.diagonal(Lc)).sum())
                cache[d] = val
                return val
            grid = list(range(-maxlag, maxlag + 1, coarse))
            best = max(grid, key=prof)
            fine = range(max(-maxlag, best - coarse), min(maxlag, best + coarse) + 1)
            best = max(fine, key=prof)
            out[s] = (best, cache)
    return out


Piece._strike_coefs_at = _strike_coefs_at
Piece.onset_search_exact = onset_search_exact


# ================================================================ the probe in chunks of frames (memory)

PROBE_ONESHOT_BYTES = 6e8          # above this a strike's convolution is done per chunk of frames


def _strike_chunks(self, s, cols=None, max_frames=16):
    """Strike s's real columns through gain, path and the transform, yielded in chunks of at most max_frames frames:
    (frames [nfc] global, C [2, 2K, nfc, N]). The convolution is done once for every column; the transform per chunk."""
    D, N = self.D, NM
    if cols is None:
        cols = self.st.columns(s)
    pdt = getattr(self, "probe_dtype", None) or self.dtype
    psi_all = torch.cat([cols.real, -cols.imag], 0)
    n2, Lm = psi_all.shape
    on = int(D.on[s])
    r = int(self.st.reg[s])
    ln = min(Lm + self.path.L - 1, self.T - on)
    f0 = on // N - 1
    f1 = (on + ln - 1) // N
    whole = f1 - f0 + 1 >= self.F                    # the whole circle: every frame, positions taken modulo Tp
    if whole:
        f0, f1 = 0, self.F - 1
    L = self.path.L
    h_r = self.path.h[:, r, :].to(pdt)
    gain = self.gain[:, None, None].to(pdt)
    small = 2 * n2 * ln * 4 < PROBE_ONESHOT_BYTES
    if small:                                        # one convolution for the whole support
        nf = next_fast(Lm + L)
        Hf = torch.fft.rfft(h_r, nf)
        z = torch.empty(2, n2, ln, dtype=pdt, device=self.dev)
        step = max(1, int(4e8 // (nf * 8 * 4)))
        for j0 in range(0, n2, step):
            psi = psi_all[j0:j0 + step].to(pdt)
            z[:, j0:j0 + step] = torch.fft.irfft(Hf[:, None, :] * torch.fft.rfft(psi, nf)[None, :, :], nf)[:, :, :ln]
        z *= gain

    def seg_z(r0, r1):
        """z over rel in [r0, r1) by overlap-save from the columns' own samples (a long strike)."""
        out = torch.zeros(2, n2, r1 - r0, dtype=pdt, device=self.dev)
        a0, a1 = max(r0 - L + 1, 0), min(r1, Lm)
        if a1 <= a0:
            return out
        nfs = next_fast(a1 - a0 + L)
        Hs = torch.fft.rfft(h_r, nfs)
        step = max(1, int(3e8 // (nfs * 8 * 4)))
        for j0 in range(0, n2, step):
            seg = psi_all[j0:j0 + step, a0:a1].to(pdt)
            full = torch.fft.irfft(Hs[:, None, :] * torch.fft.rfft(seg, nfs)[None, :, :], nfs)
            out[:, j0:j0 + step] = full[:, :, r0 - a0:r1 - a0]
        return out * gain

    nfr = f1 - f0 + 1
    for j in range(0, nfr, max_frames):
        nfc = min(max_frames, nfr - j)
        g0 = f0 + j                                      # this chunk's first frame (unwrapped)
        pos = (torch.arange((nfc + 1) * N, device=self.dev) + g0 * N) % self.Tp
        rel = torch.remainder(pos - on, self.Tp) if whole else pos - on
        ok = (rel >= 0) & (rel < ln)
        buf = torch.zeros(2, n2, (nfc + 1) * N, dtype=pdt, device=self.dev)
        if ok.any():
            if small:
                buf[:, :, ok] = z[:, :, rel[ok]]
            else:
                r0, r1 = int(rel[ok].min()), int(rel[ok].max()) + 1
                buf[:, :, ok] = seg_z(r0, r1)[:, :, rel[ok] - r0]
        C = self.mdct.frames_fwd(buf.unfold(-1, 2 * N, N))
        yield (torch.arange(nfc, device=self.dev) + g0) % self.F, C


def _strike_gram_chunked(self, s, cols=None):
    G = None
    for frames, C in self._strike_chunks(s, cols):
        lw = self.lw[:, frames, :].to(C.dtype)
        Z = torch.stack([lw[0] * C[0] + lw[1] * C[1], lw[1] * C[0] + lw[2] * C[1]])
        n2 = C.shape[1]
        g = C.reshape(2, n2, -1)[0] @ Z.reshape(2, n2, -1)[0].T + C.reshape(2, n2, -1)[1] @ Z.reshape(2, n2, -1)[1].T
        G = g if G is None else G + g
    return G


def _probe_pass_chunked(self, var=None, want_E=False, want_S=False, strikes=None, want_blocks=True):
    """want_blocks=False: kappa's prior predictive map only (it needs no weights), so that the blocks can then be
    probed under the weights that include it."""
    D = self.D
    blocks = {}
    E = torch.zeros(NREG, 3, self.F, NM, dtype=self.dtype, device=self.dev) if want_E else None
    S = torch.zeros(3, self.F, NM, dtype=self.dtype, device=self.dev) if want_S else None
    for s in (range(D.S) if strikes is None else strikes):
        cols = self.st.columns(s)
        Q = self.prior.real_block(s).to(self.dev)
        if want_blocks or want_S:
            G = self._strike_gram(s, cols).to(torch.float64)
            Hs = (G + Q + (G + Q).T) / 2
            blocks[s] = Hs
        if want_E or want_S:
            Ls = {}
            if want_E:
                M = torch.linalg.inv(Q)
                Ls["E"] = torch.linalg.cholesky((M + M.T) / 2)
            if want_S:
                M = torch.linalg.inv(Hs)
                Ls["S"] = torch.linalg.cholesky((M + M.T) / 2)
            r = int(self.st.reg[s])
            for frames, C in self._strike_chunks(s, cols):
                for key, Lc in Ls.items():
                    U = torch.einsum("im,cifn->cmfn", Lc.to(C.dtype), C)
                    e = torch.stack([(U[0] ** 2).sum(0), (U[0] * U[1]).sum(0), (U[1] ** 2).sum(0)]).to(self.dtype)
                    if key == "E":
                        E[r].index_add_(1, frames, e)
                    else:
                        S.index_add_(1, frames, e)
    if want_blocks or want_S:
        self.blocks = blocks
        self._pc = None
    if var is not None:
        if want_E:
            var.E = E
        if want_S:
            var.S = S
    return blocks, E, S


Piece._strike_chunks = _strike_chunks
Piece._strike_gram = _strike_gram_chunked
Piece.probe_pass = _probe_pass_chunked


def _strike_gram_whole(self, s, cols=None):
    """The unchunked Gram (strike_coefs at once), kept to check the chunked one."""
    frames, C = self.strike_coefs(s, cols)
    lw = self.lw[:, frames, :].to(C.dtype)
    Z = torch.stack([lw[0] * C[0] + lw[1] * C[1], lw[1] * C[0] + lw[2] * C[1]])
    n2 = C.shape[1]
    return C.reshape(2, n2, -1)[0] @ Z.reshape(2, n2, -1)[0].T + C.reshape(2, n2, -1)[1] @ Z.reshape(2, n2, -1)[1].T


Piece.strike_gram_whole = _strike_gram_whole
Piece.strike_gram = _strike_gram_chunked


# ================================================================ the onset searches in chunks of frames (memory)

def _own_and_frames(self, s, cols, x):
    """The strike's own sound in coefficients over its frames, from the chunked probe: (frames [nf], own [2, nf, N])."""
    frs, owns = [], []
    for fr, Cc in self._strike_chunks(s, cols):
        frs.append(fr)
        owns.append(torch.einsum("cifn,i->cfn", Cc, x.to(Cc.dtype)))
    return torch.cat(frs), torch.cat(owns, 1)


def onset_search_chunked(self, a, maxlag, strikes=None, g_full=None):
    """onset_search with the strike's coefficients streamed in chunks of frames (the same values)."""
    D, N = self.D, NM
    if self.blocks is None:
        self.build_blocks()
    with torch.no_grad():
        R = self.Y - self.A(a)
        if g_full is None:
            gt = self.mdct.inv(self.weight(R) * self.gain[:, None, None])[:, :self.T]
            g_full = self.path.adj(gt)
        out = {}
        for s in (range(D.S) if strikes is None else strikes):
            cols = self.st.columns(s)
            K = cols.shape[0]
            Lm = cols.shape[1]
            av = a[self.D.off[s]:self.D.off[s + 1]]
            x = torch.cat([av.real, av.imag]).to(self.dtype)
            frames, own = _own_and_frames(self, s, cols, x)
            lw = self.lw[:, frames, :]
            own = own.to(lw.dtype)
            Wown = torch.stack([lw[0] * own[0] + lw[1] * own[1], lw[1] * own[0] + lw[2] * own[1]])
            on = int(D.on[s])
            r = int(self.st.reg[s])
            start = on - maxlag
            n_out = Lm + 2 * maxlag
            g_own = self._backproject(Wown, frames, on // NM - 1, r, n_out, start)
            gw = torch.zeros(n_out, dtype=self.dtype, device=self.dev)
            lo, hi = max(start, 0), min(start + n_out, self.T)
            gw[lo - start:hi - start] = g_full[r, lo:hi]
            gw = gw + g_own.to(self.dtype)
            nf = next_fast(n_out + Lm)
            Gf = torch.fft.rfft(gw, nf)[None, :]
            Bc = torch.empty(2 * K, 2 * maxlag + 1, dtype=self.dtype, device=self.dev)
            step = max(1, int(3e8 // (nf * 16)))                                  # columns per chunk (memory)
            for part, sgn in ((0, 1.0), (1, -1.0)):
                for j0 in range(0, K, step):
                    ps = (cols[j0:j0 + step].real if part == 0 else cols[j0:j0 + step].imag).to(self.dtype) * sgn
                    Bc[part * K + j0:part * K + j0 + ps.shape[0]] = torch.fft.irfft(Gf * torch.conj(torch.fft.rfft(ps, nf)), nf)[:, :2 * maxlag + 1]
            Hi = torch.linalg.inv(self.blocks[s]).to(self.dtype)
            if getattr(self, "onset_rotate", True):
                lam = self.st.lam[int(D.key[s])].to(torch.complex128)
                dd = torch.arange(-maxlag, maxlag + 1, dtype=torch.float64, device=self.dev)
                rot = torch.exp(torch.conj(lam)[:, None] * dd[None, :])
                pc = torch.complex(Bc[:K].to(torch.float64), Bc[K:].to(torch.float64)) * rot
                Bc = torch.cat([pc.real, pc.imag], 0).to(self.dtype)
            prof = 0.5 * torch.einsum("id,ij,jd->d", Bc, Hi, Bc)
            out[s] = (int(torch.argmax(prof)) - maxlag, prof.cpu().numpy())
    return out


def onset_search_exact_chunked(self, a, maxlag, strikes=None, coarse=24):
    """onset_search_exact with the strike's coefficients streamed in chunks of frames (the same values)."""
    D = self.D
    out = {}
    with torch.no_grad():
        R = self.Y - self.A(a)
        for s in (range(D.S) if strikes is None else strikes):
            on0 = int(D.on[s])
            av = a[D.off[s]:D.off[s + 1]]
            x = torch.cat([av.real, av.imag])
            cols0 = self.st.columns(s)
            frames, own = _own_and_frames(self, s, cols0, x)
            Rm = R.clone()
            Rm[:, frames, :] += own.to(R.dtype)
            Q = self.prior.real_block(s).to(self.dev)
            cache = {}

            def prof(d):
                if d in cache:
                    return cache[d]
                cols = self.st.columns_at(s, on0 + d)
                D.on[s] = on0 + d
                try:
                    n2 = 2 * cols.shape[0]
                    b = torch.zeros(n2, dtype=torch.float64, device=self.dev)
                    G = torch.zeros(n2, n2, dtype=torch.float64, device=self.dev)
                    for fr, Cd in self._strike_chunks(s, cols):
                        lw = self.lw[:, fr, :].to(Cd.dtype)
                        r = Rm[:, fr, :].to(Cd.dtype)
                        Wr = torch.stack([lw[0] * r[0] + lw[1] * r[1], lw[1] * r[0] + lw[2] * r[1]])
                        b += torch.einsum("cifn,cfn->i", Cd, Wr).to(torch.float64)
                        Z = torch.stack([lw[0] * Cd[0] + lw[1] * Cd[1], lw[1] * Cd[0] + lw[2] * Cd[1]])
                        G += (Cd.reshape(2, n2, -1)[0] @ Z.reshape(2, n2, -1)[0].T + Cd.reshape(2, n2, -1)[1] @ Z.reshape(2, n2, -1)[1].T).to(torch.float64)
                finally:
                    D.on[s] = on0
                H = (G + Q + (G + Q).T) / 2
                Lc = torch.linalg.cholesky(H)
                v = torch.cholesky_solve(b[:, None], Lc)[:, 0]
                val = 0.5 * float(b @ v) - float(torch.log(torch.diagonal(Lc)).sum())
                cache[d] = val
                return val
            grid = list(range(-maxlag, maxlag + 1, coarse))
            best = max(grid, key=prof)
            fine = range(max(-maxlag, best - coarse), min(maxlag, best + coarse) + 1)
            best = max(fine, key=prof)
            out[s] = (best, cache)
    return out


Piece.onset_search_whole = Piece.onset_search
Piece.onset_search_exact_whole = Piece.onset_search_exact
Piece.onset_search = onset_search_chunked
Piece.onset_search_exact = onset_search_exact_chunked


# ================================================================ the scaffold's attack profile in the predicted variance

ATTACK_FLOOR = 10 ** (-54 / 10)          # the bank's floor (runs/grown/step3/bank_n54): its attack profile is over it


def attack_profile(D, sband=None):
    """[R, F, B] float64: per register, frame and octave knot, the strikes' non-modal attack variance (the plan's 2,
    the predicted variance: "the scaffold's attack profile"): per strike the bank's profile (grown_fit.KeyModel.
    attack_for: the variance over the floor per time bin after the note-on, from 1 ms before it), times the floor,
    averaged over each frame's window (w^2 / N: a white variance's coefficient variance under the orthonormal
    transform), times the strike's spectral level per octave (sband [S, B]: its attack residual's energy share per
    band over the band's share of bins; decision, the bank's profile is white, which puts the attack's energy where
    the residual has none; None: white)."""
    from pianonn import grown_fit as gf
    N = NM
    F = -(-D.T // N)
    Tp = F * N
    w2 = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N)) ** 2 / N
    out = np.zeros((NREG, F, len(OCT)))
    edges = gf.ATTACK_EDGES
    sb_ = np.ones((D.S, len(OCT))) if sband is None else np.asarray(sband, float)
    for s in range(D.S):
        k = int(D.key[s])
        a = D.models[k].attack_for(int(D.vel[s]))
        if a is None:
            continue
        on = int(D.on[s])
        t0 = on - int(round(0.001 * SR))                                    # the profile's time origin: 1 ms before
        n = int(round(edges[len(a)] * 1e-3 * SR))
        tt = np.arange(n)
        i = np.searchsorted(edges, tt / SR * 1e3, side="right") - 1
        var = np.where(i < len(a), a[np.clip(i, 0, len(a) - 1)], 0.0) * ATTACK_FLOOR
        f0 = max((t0 - 2 * N) // N + 1, 0)
        f1 = min((t0 + n) // N + 1, F)
        r = reg_of(k)
        for f in range(f0, f1):
            lo, hi = f * N - t0, f * N + 2 * N - t0                         # the window's samples in the profile's frame
            a0, a1 = max(lo, 0), min(hi, n)
            if a1 > a0:
                out[r, f] += float(np.dot(w2[a0 - lo:a1 - lo], var[a0:a1])) * sb_[s]
    return out


_V_noatt = Variance.V


def _V_att(self, theta):
    Vll, Vlr, Vrr = _V_noatt(self, theta)
    if getattr(self, "use_attack", False):
        if getattr(self, "Att", None) is None or getattr(self, "_att_D", None) is not self.P.D:
            att = getattr(self.P, "att", None)
            sband = att.sband[att.u.cpu().numpy()] if att is not None else None
            A = attack_profile(self.P.D, sband)                                        # [R, F, B]
            self.Att = torch.as_tensor(A.transpose(1, 0, 2).reshape(A.shape[1], -1), device=self.P.dev)   # [F, R B]
            self._att_D = self.P.D
        from pianonn.stage2_rows import path_power
        Pw = path_power(theta.h.to(torch.float64), theta.gain.to(torch.float64))      # [3, R, N]
        Wb = self.Wb.to(torch.float64)                                                 # [N, B]
        out = []
        for c in range(3):
            Kc = (Pw[c][:, None, :] * Wb.T[None, :, :]).reshape(-1, Pw.shape[-1])     # [R B, N]
            out.append(self.Att @ Kc)
        Vll = Vll + out[0].to(Vll.dtype)
        Vlr = Vlr + out[1].to(Vll.dtype)
        Vrr = Vrr + out[2].to(Vll.dtype)
    return Vll, Vlr, Vrr


Variance.V = _V_att

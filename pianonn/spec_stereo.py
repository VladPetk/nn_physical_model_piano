"""The loudness loss for two channels (2026-12-12; nothing is wired into the model, nothing trained with it).

Every cell is one band filter read at one time, as in spec_loss: the recording gives the complex filter outputs of both
channels, x = (zL, zR); the model gives their 2x2 covariance S = [[EL, C], [conj(C), ER]], C = E[zL conj(zR)], summed over
its sources (each strike's partials, noises, the floor). The cost of a cell is the complex-Gaussian likelihood,
x^H S^-1 x + log det S, shifted by a constant of the recording so that with C = 0 it is the sum of the two mono costs:

    D = (ER AL + EL AR - 2 Re(C conj(X))) / det S + log det S - log AL - log AR - 2,     AL = |zL|^2, AR = |zR|^2, X = zL conj(zR)

(the multichannel Itakura-Saito of Duong, Vincent, Gribonval 2010 and Ozerov, Fevotte 2010, for one observation). So only AL,
AR and X of the recording are needed, and cells can be summed over a patch as spec_loss.Tolerant's "sums" reads them
(pair_patch_cost). Unlike the mono cost, D is not 0 at its best: for a draw of the model itself its mean is
log(1 - c^2) + 2 x 0.5772, c = |C| / sqrt(EL ER) (expected_at_truth); it goes to -inf as c goes to 1, and so does its sharpness:
a model of coherence c near 1 says the right channel is the left times a known ratio, and a ratio off by d (relative, complex)
then costs about |d|^2 / (1 - c^2) a cell (kl).

A source that is one channel's sound times a complex ratio rho (right over left, zR = rho zL) with coherence g gives
C = g conj(rho) EL, ER = |rho|^2 EL (source); the floor is independent per channel (C = 0).
"""

import math

import numpy as np
import torch

from . import spec_loss as sl

EULER = 0.5772156649015329
F64 = torch.float64


def cells(E, y):
    """y [2, T] or [B, 2, T] (left, right) -> (AL, AR, X) [.., ntot], X complex: the two channels' levels and their cross term zL conj(zR), in the
    cell order of spec_loss.Engine.flat (looks in order, groups, filters, time). Looks without smoothing only (spec_notes' looks have none)."""
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=E.dev)
    one = y.dim() == 2
    y = y.reshape(-1, 2, y.shape[-1])[..., :E.T]
    X = torch.fft.rfft(y, E.n)                                             # [B, 2, n/2 + 1]
    out = [[], [], []]
    for li, l in enumerate(E.looks):
        for gi, g in enumerate(l.groups):
            assert g["smooth"] == 0 and g["hop"] == g["hop_nat"], "a look with time smoothing: the cross term would need the same"
            idx, G, L, S = E._gidx(E.n, li, gi)
            Z = X[:, :, idx] * G.to(X.dtype)                               # [B, 2, nf, S]
            if S < L:
                Z = torch.nn.functional.pad(Z, (0, L - S))
            z = torch.fft.ifft(Z, dim=-1)[..., ::g["k"]] * (L / E.n)       # [B, 2, nf, ncell]
            zl, zr = z[:, 0], z[:, 1]
            for o, v in zip(out, ((zl.abs() ** 2), (zr.abs() ** 2), zl * zr.conj())):
                o.append(v.reshape(v.shape[0], -1))
    r = [torch.cat(o, 1) for o in out]
    return tuple(v[0] for v in r) if one else tuple(r)


def source(EL, rho, g=1.0):
    """(EL, ER, C) of a source whose right channel is rho times its left (complex, per cell or scalar), coherence g."""
    rho = torch.as_tensor(rho)
    return EL, EL * rho.abs() ** 2, g * EL * rho.conj()


def add(*srcs):
    """The sum of sources' (EL, ER, C)."""
    return tuple(sum(s[i] for s in srcs) for i in range(3))


def floor(flL, flR=None):
    """The floor: independent per channel."""
    flR = flL if flR is None else flR
    return flL, flR, torch.zeros_like(torch.as_tensor(flL), dtype=torch.complex64)


def pair_cost(AL, AR, X, EL, ER, C, w=None):
    """Per cell D (module docstring), times w if given. Inputs [n] (any float/complex types; worked in float64)."""
    AL, AR, EL, ER = (torch.as_tensor(v).to(F64) for v in (AL, AR, EL, ER))
    X, C = (torch.as_tensor(v).to(torch.complex128) for v in (X, C))
    det = EL * ER - C.abs() ** 2
    d = (ER * AL + EL * AR - 2 * (C * X.conj()).real) / det + torch.log(det) - torch.log(AL) - torch.log(AR) - 2.0
    return d if w is None else d * torch.as_tensor(w).to(F64)


def mono_cost(A, E, w=None):
    """Today's cost on one channel (spec_loss.is_div), in float64."""
    return sl.is_div(torch.as_tensor(A).to(F64), torch.as_tensor(E).to(F64), None if w is None else torch.as_tensor(w).to(F64))


def pair_patch_cost(patch, w, AL, AR, X, EL, ER, C):
    """Per patch, the cells read by their sums (as Tolerant's stat "sums" at s = 0): W D(sum w A / W, sum w E / W). With C = 0 it is the sum of the two
    channels' W (R - log R - 1), R = sum w A / sum w E. Returns ([npatch] cost, W)."""
    ix = torch.nonzero(torch.as_tensor(w) > 0)[:, 0]
    b = torch.unique(torch.as_tensor(patch)[ix], return_inverse=True)[1]
    nb = int(b.max()) + 1
    ww = torch.as_tensor(w).to(F64)[ix]

    def s(v):
        v = torch.as_tensor(v)[ix]
        v = v.to(torch.complex128) if v.is_complex() else v.to(F64)
        return torch.zeros(nb, dtype=v.dtype, device=v.device).index_add_(0, b, v * ww.to(v.dtype))
    W = s(torch.ones_like(ww))
    m = [s(v) / (W if not torch.as_tensor(v).is_complex() else W.to(torch.complex128)) for v in (AL, AR, X, EL, ER, C)]
    return W * pair_cost(*m), W


def coherence(EL, ER, C):
    return torch.as_tensor(C).abs() / torch.sqrt(torch.as_tensor(EL).to(F64) * torch.as_tensor(ER).to(F64))


def expected_at_truth(EL, ER, C):
    """E[D] per cell for x drawn from the model itself: log(1 - c^2) + 2 Euler (E log|z|^2 = log E - Euler for a complex Gaussian; E x^H S^-1 x = 2)."""
    c = coherence(EL, ER, C)
    return torch.log1p(-c ** 2) + 2 * EULER


def kl(S_true, S_model):
    """E[D(model)] - E[D(truth)] per cell for x ~ CN(0, S_true): tr(Sm^-1 St) - log det(Sm^-1 St) - 2. Each S as (EL, ER, C)."""
    a, b, c = (torch.as_tensor(v) for v in S_true)
    p, q, r = (torch.as_tensor(v) for v in S_model)
    a, b, p, q = (v.to(F64) for v in (a, b, p, q))
    c, r = c.to(torch.complex128), r.to(torch.complex128)
    dm, dt = p * q - r.abs() ** 2, a * b - c.abs() ** 2
    tr = (q * a + p * b - 2 * (r * c.conj()).real) / dm
    return tr - torch.log(dt / dm) - 2.0

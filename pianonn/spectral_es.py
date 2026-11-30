"""A spectral term that does not average the reference's take-to-take variation (2026-11-12, docs/pianoteq.md 9).

The representation: band levels in dB of left and right (``view="lr"``, the default since 2026-11-12; "ms": mid and
side, which weighs a dB of the 10-20 dB quieter side like a dB of mid and traded the mid for the side,
docs/pianoteq.md 9) at three STFT resolutions (256 / 64 and 1024 / 256 in 1/3-octave
bands, 4096 / 1024 in 1/12-octave bands, which resolve the partials above ~200 Hz), each floored 80 dB below the
reference window's maximum (per example, channel and resolution). Distance: mean |a - b| in dB.

The term is the energy score (Gneiting & Raftery 2007), d(X, Y) - 1/2 d(X, X') with X, X' two independent draws of
the model and Y the reference: strictly proper, so it is lowest when the draws are distributed like the reference's
takes, and a paired comparison against one take does not pull the model to the takes' centre (a plain
E d(X, Y) is lowest for every draw at the per-cell median). Checked on Pianoteq's own takes
(scratch/pianoteq/score_check.py, docs/pianoteq.md 9): the true takes beat collapsed draws in every strike, 0.5 dB of
level costs 0.8 strike-sd.

The gradient: the second draw is rendered without gradient. Since E d(X, X') is symmetric, its gradient is twice
E[d/dX d(X, X')], so ``grad_term`` is d(X, Y) - d(X, X'.detach()) (coefficient 1, not 1/2); ``value`` is the
score itself (as pianonn/composite.py does: value with 1/2, gradient with 1).
"""

import math

import torch
from torch import nn

RES = ((256, 64, 3), (1024, 256, 3), (4096, 1024, 12))  # n_fft, hop, bands per octave
FLOOR_DB = 80.0
F_LO, F_HI = 25.0, 11500.0


class BandLevels(nn.Module):
    """``view``: "ms" (mid and side) or "lr" (left and right: each channel as it is, so the side counts by its share
    of each channel's energy)."""

    def __init__(self, sr=24000, res=RES, view="lr", power=None):
        super().__init__()
        self.res, self.view, self.power = res, view, power  # power: None -> dB; p -> band amplitude ** p
        for i, (n, hop, per_oct) in enumerate(res):
            f = torch.fft.rfftfreq(n, 1 / sr)
            k = torch.arange(math.floor(per_oct * math.log2(F_LO / 1000)), math.ceil(per_oct * math.log2(F_HI / 1000)))
            lo, hi = 1000 * 2 ** ((k - 0.5) / per_oct), 1000 * 2 ** ((k + 0.5) / per_oct)
            M = ((f[None] >= lo[:, None]) & (f[None] < hi[:, None])).float()
            M = M[M.sum(1) > 0]  # bands with at least one bin
            self.register_buffer(f"mask{i}", M, persistent=False)
            self.register_buffer(f"win{i}", torch.hann_window(n), persistent=False)

    def forward(self, x):
        """``x[B, 2, T]`` (L, R) -> list per resolution of ``[B, 2, bands, frames]`` levels in dB."""
        B = x.shape[0]
        ms = (torch.cat([0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])]) if self.view == "ms"
              else torch.cat([x[:, 0], x[:, 1]]))
        out = []
        for i, (n, hop, _) in enumerate(self.res):
            w = getattr(self, f"win{i}")
            X = torch.stft(ms, n, hop, window=w, center=True, return_complex=True) * (2.0 / w.sum())
            P = getattr(self, f"mask{i}") @ (X.real ** 2 + X.imag ** 2)  # [2B, bands, frames]
            v = 10 * torch.log10(P + 1e-20) if self.power is None else (P + 1e-24).pow(self.power / 2)
            out.append(v.view(2, B, *P.shape[1:]).transpose(0, 1))
        return out


def distance(a, b, floors):
    """Mean |a - b| in dB over every resolution's cells, each floored at ``floors`` (per resolution ``[B, 2, 1, 1]``);
    ``[B]``."""
    d = [(torch.maximum(x, f) - torch.maximum(y, f)).abs().mean((1, 2, 3)) for x, y, f in zip(a, b, floors)]
    return torch.stack(d).mean(0)


class EnergyScore(nn.Module):
    """``floor_db``: in the dB view, cells floored this far below the reference window's maximum; ``power``: compare
    band amplitudes to this power instead of dB (no floor needed)."""

    def __init__(self, sr=24000, view="lr", floor_db=FLOOR_DB, power=None):
        super().__init__()
        self.levels = BandLevels(sr, view=view, power=power)
        self.floor_db, self.power = floor_db, power

    def forward(self, x, x2, y):
        """``x`` (with gradient), ``x2`` a second independent draw (no gradient), ``y`` the reference: returns
        ``(grad_term, value, terms)``, scalars averaged over the batch."""
        ly = [v.detach() for v in self.levels(y)]
        floors = ([v.amax((2, 3), keepdim=True) - self.floor_db for v in ly] if self.power is None
                  else [torch.zeros_like(v.amax((2, 3), keepdim=True)) for v in ly])
        lx = self.levels(x)
        with torch.no_grad():
            lx2 = self.levels(x2)
        dxy, dxx = distance(lx, ly, floors), distance(lx, lx2, floors)
        grad_term = (dxy - dxx).mean()
        value = (dxy - 0.5 * dxx).mean()
        return grad_term, value.detach(), {"es_dxy": dxy.mean().detach(), "es_dxx": dxx.mean().detach()}

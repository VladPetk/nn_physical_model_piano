"""The strikes' times found from the audio with the fast loss: the search of scripts/spec_g2.py (grid sweeps per strike with
the others held, then Fisher steps on all at once), every strike's own level kept apart and computed afresh, at the exact
sample, for every candidate. The prior (Gaussian, sd SIG, cut at CUT) is part of the loss."""

import numpy as np
import torch

from . import spec_cuda, spec_fast as fa, spec_loss as sl, spec_model as sm

SR = sl.SR
SIG = 0.005 * SR
CUT = int(round(4 * SIG))
MAXSTEP = int(round(0.005 * SR))
GRID1 = np.arange(-20.0, 20.001, 2.5)            # ms, as scripts/spec_g2.py
GRID2 = np.arange(-7.5, 7.501, 2.5)
GRID3 = np.arange(-2.5, 2.501, 0.5)
ROWMEM = 250e6                                   # numbers in one batch of strikes' rows
ALIGN = 1 << 14


class _Window:
    """An Engine's grid cut to a window of the clip (what Clip needs of it)."""

    def __init__(self, E, T, n):
        self.looks, self.T, self.n, self.dev, self.hmax = E.looks, T, n, E.dev, E.hmax


class Search:
    """clip: the fast clip of all the strikes; A, fl, wk: the audio's cells, the floor, the weights (0: left out), flat."""

    def __init__(self, clip, P, A, fl, wk):
        assert clip.fused and not clip.mu
        self.clip, self.P, self.A, self.fl, self.wk = clip, P, A, fl, wk
        self.on0 = clip.on0
        self.parts = []
        S, E = clip.S, clip.E
        reach = int(max(l.reach for l in E.looks) * SR) + CUT
        order = np.argsort(self.on0, kind="stable")
        per_s = clip.F.ntot / (E.n / SR)
        i = 0
        while i < len(order):
            j, hi = i, 0
            lo = max(int(self.on0[order[i]]) - reach, 0) // ALIGN * ALIGN
            while j < len(order):
                h2 = max(hi, int(min(self.on0[order[j]] + clip.content[order[j]] + clip.Lp + reach, E.n)))
                if j > i and (j - i + 1) * (h2 - lo) / SR * per_s > ROWMEM:
                    break
                hi, j = h2, j + 1
            ix = np.sort(order[i:j])
            n = int(min(-(-(hi - lo) // ALIGN) * ALIGN, E.n - lo))
            W = _Window(E, clip.T - lo, n)
            Ss = sm.Strikes(S.key[ix], S.vel[ix], S.on[ix] - lo, S.end[ix], S.soft[ix])
            c = fa.Clip(W, P, Ss, None if clip.path is None else clip.path, bank=clip.bank, parent=clip, per_strike=True) if clip.path is None or clip.path.shape[0] > 1 \
                else fa.Clip(W, P, Ss, clip.path[0], bank=clip.bank, parent=clip, per_strike=True)
            F, G = c.F, clip.F
            at = torch.cat([torch.arange(int(F.nc[f]), device=E.dev) + int(G.base[f]) + lo // int(F.hop[f]) for f in range(len(F.fc))])
            self.parts.append((ix, lo, c, at))
            i = j
        self.evals = 0

    def _split(self, v):
        return [v[ix] for ix, _, _, _ in self.parts]

    def total(self, delta):
        """The level of everything plus the floor (1 on the cells left out)."""
        self.evals += 1
        with torch.no_grad():
            return torch.where(self.wk > 0, fa.expected_flat(self.clip, self.P, delta) + self.fl, torch.ones_like(self.fl))

    def loss(self, E, delta):
        r = torch.where(self.wk > 0, self.A / E, torch.ones_like(E)).double()
        return float((self.wk.double() * (r - torch.log(r) - 1)).sum()) + float(np.sum(delta.astype(float) ** 2) / (2 * SIG ** 2))

    def grid(self, delta, cands):
        """For each candidate set of offsets (one per strike): every strike's loss with only its own level moved there, the
        others at delta; every strike takes its best."""
        ext = spec_cuda.get()
        E = self.total(delta)
        bestd = delta.copy()
        with torch.no_grad():
            for ix, lo, c, at in self.parts:
                Ew, Aw, ww = E[at], torch.where(self.wk > 0, self.A, torch.ones_like(self.A))[at], self.wk[at]
                cur, _ = spec_cuda.strike_levels(c, self.P, c.on0 + delta[ix])
                best = delta[ix].astype(float) ** 2 / (2 * SIG ** 2)
                for q in cands:
                    q = np.clip(q[ix], -CUT, CUT).astype(np.int64)
                    new, _ = spec_cuda.strike_levels(c, self.P, c.on0 + q)
                    out = torch.zeros(len(ix), dtype=torch.float64, device=E.device)
                    ext.swap_loss(out, cur, new, Ew, Aw, ww, c.stride)
                    l = out.cpu().numpy() + q.astype(float) ** 2 / (2 * SIG ** 2)
                    better = l < best
                    best = np.where(better, l, best)
                    bestd[ix] = np.where(better, q, bestd[ix])
                    del new
                del cur
        self.evals += len(cands) + 1
        return bestd

    def at(self, delta):
        """The loss at delta, its slope and Fisher information in every strike's time (samples), the prior included."""
        ext = spec_cuda.get()
        E = self.total(delta)
        loss = self.loss(E, delta)
        G, Q = torch.where(self.wk > 0, self.wk * (1 - self.A / E) / E, torch.zeros_like(E)), self.wk / E ** 2
        g, H = np.zeros(len(delta)), np.zeros(len(delta))
        with torch.no_grad():
            for ix, lo, c, at in self.parts:
                _, D = spec_cuda.strike_levels(c, self.P, c.on0 + delta[ix], deriv=True)
                a, b = (torch.zeros(len(ix), dtype=torch.float64, device=E.device) for _ in range(2))
                ext.fisher(a, b, D, G[at].contiguous(), Q[at].contiguous(), c.stride)
                g[ix], H[ix] = a.cpu().numpy(), b.cpu().numpy()
                del D
        return loss, g + delta / SIG ** 2, H + 1.0 / SIG ** 2

    def fisher(self, delta, iters=3):
        """scripts/spec_g2.py Fit.run: steps of -slope / Fisher, at most 5 ms, halved when the loss rises."""
        delta = delta.astype(np.int64).copy()
        loss, g, H = self.at(delta)
        damp = 1.0
        for _ in range(iters):
            step = np.clip(-g / H * damp, -MAXSTEP, MAXSTEP)
            new = np.clip(np.round(delta + step), -CUT, CUT).astype(np.int64)
            if np.all(new == delta):
                break
            l2, g2, H2 = self.at(new)
            if l2 > loss:
                damp *= 0.5
                continue
            delta, loss, g, H = new, l2, g2, H2
            if np.max(np.abs(step)) < 0.5:
                break
        return delta, loss, H

    def run(self, delta0=None, sweeps=(1, 2, 3), iters=3, report=None):
        """The whole search. sweeps: which of the three grids (2c's search leaves out the second)."""
        ns = len(self.on0)
        ms = lambda x: int(round(x * 1e-3 * SR))
        d = np.zeros(ns, np.int64) if delta0 is None else np.asarray(delta0, np.int64)
        for k in sweeps:
            c = [np.full(ns, ms(x)) for x in GRID1] if k == 1 else [d + ms(x) for x in (GRID2 if k == 2 else GRID3) if x != 0]
            d = self.grid(d, c)
            if report:
                report(k, d)
        return self.fisher(d, iters)

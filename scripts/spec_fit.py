"""Fits one key's numbers to Pianoteq's real notes with the loudness loss (held notes), and reads the result on the takes
that were held out (runs/spec_notes/<run>/).

    python scripts/spec_fit.py fit RUN [--keys 21,29] [--wrong] [--floor -54] [--free_noise] [--on_draws]
    python scripts/spec_fit.py report RUN

A key's twelve velocities lie one after another in one long clip (10 s each: 2 s silence, 6 s held, 2 s released). Takes 0
and 1 of ten velocities are fitted; velocities 50 and 90 take the mean (in log) of their neighbours' numbers. Cells whose
window reaches the key-up get no weight in the held step. Numbers per key: the level of every partial, the same per velocity,
the decay of every partial, the start's seven band gains per velocity, a time offset per velocity (by search, whole samples).
Priors (decisions): level 6 dB; per velocity 3 dB and 1 dB from one velocity to the next; decay 30 %; start 6 dB and 2 dB from
one velocity to the next; offset 1 ms. They are multiplied by PW: all the cells of a partial share one strike's amplitude,
which the loss does not know (it adds the cells as if they were independent), so it counts a strong partial's evidence about
its level 200-600 times (one take says a partial's level to about 2 dB; the loss's curve says 0.08 dB: m1_repeat/log.txt,
truth); with PW 1 the numbers per velocity follow each take's own scatter (d1_draws).
"""
import argparse
import math
import os
import time

import numpy as np
import torch

import spec_notes as N
from spec_notes import C, SR, fa, sl, sm

DB = math.log(10) / 10                 # a dB of power in log units
NV = len(N.VELS)
FI = [N.VELS.index(v) for v in N.FIT_V]
SEG = N.T
now = lambda: time.strftime("%Y-%m-%d %H:%M")
F64 = torch.float64
SHAPE_SD = 0.5                         # the prior of a partial's shape number: one sd moves a mode ten times slower than another by 10 dB against it (a decision)
TUNE_SD = 20.0                         # cents: the prior of a partial's tuning against the scaffold's (a decision)
STOP, ROUND = 4e-6, 10.0                # the fit's stop: a share of the loss over six evaluations, and over a round in its multiples (runs/spec_notes/s1_stop, s2_stop)


class Grid:
    """The long clip's grid: engine, weights, regions, segment (velocity) of every cell."""

    def __init__(self, dev, nseg=NV, hold=N.HOLD):
        self.S = S = N.Setup(dev, nseg * SEG)
        t = S.t * SR
        self.seg = np.clip((t // SEG).astype(int), 0, nseg - 1)
        tl = t - self.seg * SEG
        win = np.concatenate([np.repeat(l.win[g["ix"]], S.E.n // g["hop"]) for l in S.looks for g in l.groups]) * SR
        inside = S.keep & (tl - win >= 0.020 * SR) & (tl + win <= SEG - 0.020 * SR)
        self.rg = np.where(tl < N.PRE, 0, np.where(tl < N.PRE + 0.040 * SR, 1, np.where(tl < N.PRE + 0.6 * SR, 2, np.where(tl < N.PRE + hold, 3, 4))))
        self.keep = torch.as_tensor(inside, device=dev)
        held = inside & (tl + win <= N.PRE + hold)
        fitv = np.isin(self.seg, FI)
        self.w_all = S.wk * torch.as_tensor(inside, device=dev)
        self.w_fit = S.wk * torch.as_tensor(held & fitv, device=dev)
        self.w_upto = S.wk * torch.as_tensor(inside & fitv, device=dev)          # the cells after the key-up too (--after)
        self.segt = torch.as_tensor(self.seg, device=dev)
        self.base = torch.as_tensor(((self.seg * 3 + S.li) * N.NR + self.rg) * N.NO + S.oct, device=dev)
        self.dev = dev

    def floor(self, db):
        return self.S.floor(db)


def filters(S):
    """[ntot] a number per filter, the same for all its cells."""
    n = np.concatenate([np.full(len(g["ix"]), S.E.n // g["hop"]) for l in S.looks for g in l.groups])
    return np.repeat(np.arange(len(n)), n)


NJ_HELD, NJ = 11, 21                    # the stretches of time of a note: held (0 .. 5.12 s on), after the key-up


def stretch(u):
    """time_patches numbers (the key-up's 40 on) -> 0 .. NJ - 1."""
    return np.where(u >= 40, NJ_HELD + np.minimum(u - 40, NJ - NJ_HELD - 1), np.minimum(u, NJ_HELD - 1))


def takes_long(k, floor, seed=0):
    """[3, NV SEG] the three takes of every velocity, one after another, each with its own noise (the seeds of milestone 0)."""
    out = np.zeros((3, NV * SEG))
    for vi, v in enumerate(N.VELS):
        for t, y in enumerate(N.main_takes(k, v)):
            out[t, vi * SEG:(vi + 1) * SEG] = y + N.noise(SEG, floor, [k, v, t, int(-floor)])
    return out


class Stalled(Exception):
    pass


class KeyFit:
    def __init__(self, g, k, floor, log, on_draws=False):
        self.g, self.k, self.log, self.floor = g, k, log, floor
        dev = g.dev
        scaffold = sm.SCAFFOLD
        sm.set_scaffold(None)                                                 # the classes of the bins: from the old bank, as milestone 0
        N.key_setup(k)
        P = sm.Params([k], dev)
        S0 = sm.Strikes([k] * NV, N.VELS, [vi * SEG + N.PRE for vi in range(NV)], [N.HOLD] * NV)
        with torch.no_grad():
            self.fl = g.floor(floor)
            b = fa.Clip(g.S.E, P, S0)
            self.off = fa.expected_flat(b, P) < 0.01 * self.fl                # the unfitted bank under 1 % of the noise: the classes of milestone 0
            del b
        sm.set_scaffold(scaffold)
        self.kd = kd = sm.key_data(k).use_repeat(N.FIT_T, N.HELD_V)
        P = sm.Params([k], dev)
        self.Q, self.S2 = sm.repeat(P, S0)                                     # the model: every fitted take a member
        self.c = fa.Clip(g.S.E, self.Q, self.S2)
        self.cx = fa.Clip(g.S.E, sm.repeat(P, S0, "each")[0], self.S2)         # for the fit: each take scored on a prediction without it
        # the takes 0, 1 (fitted) and 2 (held out); or on_draws draws of the model to fit and one held out (then the last of A)
        self.nd = int(on_draws)
        if self.nd:
            self.A = torch.cat([g.S.levels(y[None]) for y in self.draws(self.nd + 1, 91)])
        else:
            self.A = g.S.levels(takes_long(k, floor))
        self.ncl = len(kd.clusters)
        self.delta = np.zeros(NV, np.int64)
        z = lambda *n: torch.zeros(*n, dtype=F64, device=dev)
        self.x = dict(lvl=z(self.ncl), vb=z(len(FI), self.ncl), dec=z(self.ncl), att=z(len(FI), sm.NB), noise=z(1), dmp=z(self.ncl), tun=z(self.ncl), shp=z(self.ncl))
        self.after, self.w = False, g.w_fit
        # scales of the variables (L-BFGS works on x / unit)
        self.unit = dict(lvl=0.5 * DB, vb=0.5 * DB, dec=0.05, att=0.5 * DB, noise=0.05, dmp=0.05, tun=1.0, shp=0.05)
        self.free_noise, self.pw = False, 1.0
        # another instrument's notes (scripts/spec_other.py): the priors' centres and widths, the strike times they are centred on, the short releases scored
        self.mid, self.sd, self.d0, self.foreign = {}, dict(lvl=6 * DB, dec=0.3), np.zeros(NV, np.int64), False
        self.free_tune = False                               # the partials' tuning (cents) free: tune()
        self.learn, self.rep, self._kept0 = False, None, (None, None)           # with tol: the part of the model's error that repeats learnt (spec_loss.Repeating); rep: its numbers (places())
        self.tol_by = "key"                                  # with tol: the model's own error, one a key, or ("filter") one a filter
        self.tol_strikes = True                              # with tol: the strikes' own scatter (Tolerant.strikes) in it
        self.tol, self.kept, self._tol, self._rtol = None, 1.0, None, None      # tol "mean" / "sums": the loss with the model's own error in it (spec_loss.Tolerant); None: the old one
        self.free_shape = False                              # the balance between a partial's slow and fast modes (spec_model.tilt) free
        self.long = self.rlong = None                        # the cells read through longer windows (Longer), of the long clip and of the releases
        self.own, self.wb = 1.0, None                        # own_weight's factor (0: a take scored without itself, the runs before 2026-12-10 14:00); outside()
        self.stop, self.trace = STOP, None                   # the stop (fit); trace: a list that takes every round's end
        self.M = z(NV, len(FI))                              # velocities from the fitted ones (50 and 90: the neighbours' mean)
        for vi in range(NV):
            if vi in FI:
                self.M[vi, FI.index(vi)] = 1
            else:
                self.M[vi, FI.index(vi - 1)] = self.M[vi, FI.index(vi + 1)] = 0.5
        p = np.exp(np.log(kd.rep.p).mean(0))
        self.energy = p / p.sum()
        self.neval = 0

    def draws(self, n, seed):
        """Yields n draws of the model at the table's numbers as long clips: per strike one of its members, with
        the chance of its weight (as spec_model.render_gpu draws a strike of members), the noise added."""
        c, dev = self.c, self.g.dev
        with torch.no_grad():
            W = []
            for row, nf, s0 in fa._mean_jobs(c, c.on0):
                x = fa._mean_waves(c, row, nf, s0, c.on0, *fa._mean_numbers(c, self.Q, row[0]))
                W += [(int(i), int(q), int(s), x[j].cpu()) for j, (i, q, s) in enumerate(zip(*row, s0))]
            by = [[(q, s, x) for i, q, s, x in W if i == v] for v in range(NV)]
            for r in range(n):
                rng = np.random.default_rng([self.k, r, seed])
                y = rng.standard_normal(NV * SEG) * 10 ** (self.floor / 20)
                for v in range(NV):
                    w = c.mem_s[v]
                    co = np.eye(len(w))[rng.choice(len(w), p=np.asarray(w, float) / np.sum(w))]      # one member, whole (spec_model.one_member)
                    for q, s, x in by[v]:
                        a, b = max(s, 0), min(s + len(x), NV * SEG)
                        y[a:b] += co[q] * x[a - s:b - s].numpy()
                yield y

    def params(self, x=None):
        x = x or self.x
        P = self.Q.copy()
        P.lvl[self.k], P.dec[self.k], P.dmp[self.k] = x["lvl"].detach(), x["dec"].detach(), x["dmp"].detach()
        P.tun[self.k], P.shp[self.k] = x["tun"].detach(), x["shp"].detach()
        P.lvl_sp = (self.M @ x["vb"].detach()).reshape(-1)
        P.att_s = self.M @ x["att"].detach()
        return P

    def prior(self, x):
        """Value and gradient of the priors (natural units: half squares)."""
        v, g = 0.0, {q: torch.zeros_like(t) for q, t in x.items()}

        def add(q, sd, diff=False):
            nonlocal v
            t = x[q].detach() - self.mid.get(q, 0.0)
            u = (t[1:] - t[:-1]) / sd if diff else t / sd
            v += float(0.5 * (u ** 2).sum())
            if diff:
                g[q][1:] += u / sd
                g[q][:-1] -= u / sd
            else:
                g[q] += u / sd
        add("lvl", self.sd["lvl"]); add("vb", 3 * DB); add("vb", 1 * DB, True); add("dec", self.sd["dec"]); add("dmp", 0.3); add("tun", TUNE_SD); add("shp", SHAPE_SD)
        add("att", 6 * DB / 2); add("att", 2 * DB / 2, True)
        v += float(0.5 * np.sum(((self.delta - self.d0)[FI] / (0.001 * SR)) ** 2))
        pw = self.pw * self.kept                                              # against the old loss PW made up for the misfit a partial's cells share; the part the loss now takes itself is taken off
        return pw * v, {q: pw * t for q, t in g.items()}

    def tolerate(self):
        """With tol set: the patches (a filter, a strike, stretches of time twice as long each, from the note-on and anew from the key-up) and the model's error s as the
        likelihood has it at the numbers as they stand: one for the held notes, one for the short releases. Called before every round of fit()."""
        self._tol = self._rtol = None
        if self.tol is None:
            self.kept = 1.0
            return
        g, w = self.g, (self.w if self.wb is None else self.w * self.wb)
        t = g.S.t * SR - g.seg * SEG - N.PRE
        u = np.where(t >= N.HOLD, 40 + sl.time_patches(t / SR - N.HOLD / SR), sl.time_patches(t / SR))
        fi = filters(g.S)
        m = (sl.Repeating if self.learn else sl.Tolerant)(torch.as_tensor((fi * NV + g.seg) * 80 + u, device=g.dev), w, self.fl, self.tol)
        m.filter = torch.zeros(m.nb, dtype=torch.int64, device=g.dev).scatter_(0, m.b, torch.as_tensor(fi, device=g.dev)[m.ix])
        m.seg = torch.zeros(m.nb, dtype=torch.int64, device=g.dev).scatter_(0, m.b, g.segt[m.ix].long())
        with torch.no_grad():
            E = self.crossed() if not self.nd else [self.level()] * self.nd
        if self.tol_strikes:
            self._strikes(m, self.c, self.params(), self.delta, self.long)
        pairs = [(self.A[i], E[i]) for i in range(len(E))]
        if self.learn:
            j = torch.zeros(m.nb, dtype=torch.int64, device=g.dev).scatter_(0, m.b, torch.as_tensor(stretch(u), device=g.dev)[m.ix])
            v, q = [x.ravel() for x in np.meshgrid(np.arange(NV), np.arange(NJ), indexing="ij")]
            self._learnt(m, m.filter, m.seg * NJ + j, v, np.where(q < NJ_HELD, q, q + 100), int(fi.max()) + 1, pairs, 0)
        else:
            m.fit_s(pairs, by=m.filter if self.tol_by == "filter" else None)
        self._tol, self.kept = m, m.kept
        if self.after and self.kd.damper is not None:
            self._rtol = "due"                                                # _releases() makes it where it has the level

    def _learnt(self, m, row, col, vel, pos, nrow, pairs, which):
        m.place(row, col, vel, pos, nrow)
        was = self._kept0[which]
        if was is not None and was[1].shape == m.shape:
            m.p, m.f = was
        m.numbers = m.fit_prior(pairs, most=200 if was is None else 60)
        self._kept0 = tuple((m.p, m.f) if i == which else x for i, x in enumerate(self._kept0))

    def places(self):
        """(f [filters, NV, NJ], the share of sound it was learnt at, the same shape): the repeating error at the numbers as they stand, predicted for the velocities not fitted."""
        m = self._tol
        with torch.no_grad():
            E = self.crossed() if not self.nd else [self.level()] * self.nd
            m.joint([(self.A[i], E[i]) for i in range(len(E))], False)
        o = torch.zeros(m.shape[0] * m.shape[1], dtype=F64, device=self.g.dev)
        o[m.at] = m.ro
        o = o.reshape(m.shape[0], NV, NJ)
        for v in range(NV):
            if v not in FI:
                o[:, v] = 0.5 * (o[:, v - 1] + o[:, v + 1])
        return m.f.reshape(o.shape), o

    def corrected(self):
        """[ntot] the expected level with the repeating error on it (rep: what places() gave), on the cells the fit reads (held, or after the key-up) at every velocity."""
        g, E = self.g, self.level()
        if self.rep is None:
            return E
        f, sh = self.rep
        t = (g.S.t * SR - g.seg * SEG - N.PRE) / SR
        j = np.where(t >= N.HOLD / SR, 40 + sl.time_patches(t - N.HOLD / SR), sl.time_patches(t))
        at = torch.as_tensor((filters(g.S) * NV + g.seg) * NJ + stretch(j), device=g.dev)
        on = g.keep & torch.as_tensor(t >= 0, device=g.dev) & (g.w_upto > 0 if not hasattr(self, "short") else ~self.short)
        su = lambda x: torch.zeros(f.numel(), dtype=F64, device=g.dev).index_add_(0, at[on], (g.w_all * x)[on].double())
        mine = (1 - su(self.fl) / su(E).clamp(min=1e-30)).clamp(0, 1)
        return E * torch.where(on, torch.exp(torch.maximum(mine, sh.reshape(-1)) * f.reshape(-1))[at], 1.0).float()

    def _strikes(self, m, c, Q, delta, long=None):
        """Tolerant.strikes from the members of clip c at its params Q; m.seg: every patch's strike."""
        M = max(len(x) for x in c.mem_s.values()) if isinstance(c.mem_s, dict) else max(len(x) for x in c.mem_s)
        sh = np.zeros((M, c.ns))
        for i in range(c.ns):
            q = np.asarray(c.mem_s[i], float)
            c.cls[i], sh[:len(q), i] = np.arange(len(q)), q / q.sum()
        with torch.no_grad():
            L = fa.split_levels(c, Q, M, delta)
            c.cls = {}
            m.strikes(L if long is None else long(L), torch.as_tensor(sh, device=self.g.dev)[:, m.seg])

    def deviances(self, pairs, w, grad=True):
        """(the loss of the notes on their expected levels, [(A, E)], [its gradient by each E])."""
        if self._tol is not None and self.learn:
            return self._tol.joint(pairs, grad)
        o = [self.deviance(A, E, w, grad) for A, E in pairs]
        return sum(v for v, _ in o), [G for _, G in o]

    def deviance(self, A, E, w, grad=True):
        """(the loss of the notes A [ntot] on the expected level E, its gradient by E)."""
        if self._tol is not None:
            return self._tol.cost(A, E, grad)
        E = torch.where(w > 0, E, torch.ones_like(E))
        r = torch.where(w > 0, A / E, torch.ones_like(E))
        return float((w.double() * (r.double() - torch.log(r.double()) - 1)).sum()), w * (1 - r) / E if grad else None

    def level(self, x=None, delta=None):
        with torch.no_grad():
            E = fa.expected_flat(self.c, self.params(x), self.delta if delta is None else delta)
            return (E if self.long is None else self.long(E[None])[0]) + self.fl * torch.exp((x or self.x)["noise"]).float()

    def crossed(self, x=None, delta=None):
        """[2, ntot] for takes 0 and 1: the expected level (with the noise) each is scored on, its own member at own_weight()."""
        L = fa.split_levels(self.cx, self.params(x), 3, self.delta if delta is None else delta)
        fl = self.fl * torch.exp((x or self.x)["noise"]).float()
        al, fac = self.own_weight()
        return torch.stack([(L[1 - t] + L[2] + al * L[t]) * fac + fl for t in (0, 1)])

    def own_weight(self):
        """Per cell the weight a fitted take's own member keeps in the prediction it is scored on, and what brings the weights' sum back to one. Left
        out altogether (0) the prediction, a mean of few takes, scatters against the take, and the loss answers scatter by raising the level (0.2-0.4
        dB on keys 61-91); at its full weight (1) the take pulls the prediction's level down to itself. At sum o^2 / sum o of the others' weights o the two
        cancel to first order (runs/spec_notes/s1_rise, s2_rise)."""
        if not hasattr(self, "_own"):
            a, f = np.zeros(NV), np.ones(NV)
            for i in FI:
                _, _, w, own = self.kd.rep.members(N.VELS[i], leave="each")
                w = w / w[own == 0].max()
                o = w[own != 0]
                a[i] = self.own * (o ** 2).sum() / o.sum()
                f[i] = o.sum() / (o.sum() + a[i])
            self._own = [torch.as_tensor(q, device=self.g.dev, dtype=torch.float32)[self.g.segt] for q in (a, f)]
        return self._own

    def excess(self, c, Q, x=None):
        """[ntot] how far notes the prediction does not hold lie over it in the mean, mean(note / predicted), from the members' own scatter. The loss is lowest
        where that mean is 1, and a prediction made of few takes, scattering around the truth, has it above 1 there (0.2-0.9 dB on the loudest partial from key
        41 up: runs/spec_notes/s2_rise). Measured by leaving the members' velocities out in turn: each is a note the others predict; the excess is
        brought from the others' number to the whole's by the weights' sums of squares. c, Q: the clip and its params (repeat)."""
        n = 1
        for i in range(NV):                                                                                # the classes: the members' velocities, two takes each
            M = len(Q.weight[i])
            c.cls[i] = np.arange(M) // len(N.FIT_T)
            n = max(n, int(c.cls[i].max()) + 1)
        W = np.zeros((n, NV))
        for i in range(NV):
            np.add.at(W[:, i], c.cls[i], np.asarray(Q.weight[i]) / np.sum(Q.weight[i]))
        with torch.no_grad():
            L = fa.split_levels(c, Q, n)
            if self.long is not None:
                L = self.long(L)
            c.cls = {}
            E = L.sum(0)
            s, R, k = np.sum(W ** 2, 0), torch.zeros_like(E), np.zeros(NV)
            seg = self.g.segt
            for j in range(n):
                o = 1 - W[j]
                on = (W[j] > 0) & (o > 1e-6)
                wj, oj = (torch.as_tensor(np.where(on, q, 1.0), device=E.device, dtype=torch.float32)[seg] for q in (W[j], o))
                t = wj * (L[j] / wj + self.fl) / ((E - L[j]) / oj + self.fl)
                R += torch.where(torch.as_tensor(on, device=E.device)[seg], t, torch.as_tensor(W[j], device=E.device, dtype=torch.float32)[seg])
                k += np.where(on, W[j] * (s - W[j] ** 2) / np.maximum(o, 1e-6) ** 2, 0.0)
            f = torch.as_tensor(np.where(k > 0, s / np.maximum(k, 1e-9), 0.0), device=E.device, dtype=torch.float32)[seg]
            b = 1 + f * (R - 1)
            return torch.where(torch.isfinite(b), b, torch.ones_like(b)).clamp(0.5, 4.0)

    def outside(self, notes, correct=True, out=None):
        """Fit these notes [n, ntot] (levels), no members of the model: the velocities out (None: every fitted one but the outer two) predicted from the others
        alone; the notes divided by the prediction's excess and weighted by it."""
        g = self.g
        out = N.FIT_V[1:-1] if out is None else out
        S0 = sm.Strikes([self.k] * NV, N.VELS, [vi * SEG + N.PRE for vi in range(NV)], [N.HOLD] * NV)
        self.Q, self.S2 = sm.repeat(sm.Params([self.k], g.dev), S0, out=out)
        self.c = fa.Clip(g.S.E, self.Q, self.S2)
        self.wb = self.excess(self.c, self.Q) if correct else None
        self.nd, self.A = len(notes), (notes if self.wb is None else notes / self.wb[None])

    def evaluate(self, x, grad=True):
        g, w = self.g, self.w
        if self.nd:
            return self._evaluate_draws(x, grad)
        rl, rg_ = self._releases(x, grad) if self.after and self.kd.damper is not None else (0.0, {})
        kept = [] if grad else None
        with torch.no_grad():
            L = fa.split_levels(self.cx, self.params(x), 3, self.delta, kept)
            fl = self.fl * torch.exp(x["noise"]).float()
            al, fac = self.own_weight()
            Ex = [(L[1 - t] + L[2] + al * L[t]) * fac + fl for t in (0, 1)]
            tot, Gt = self.deviances([(self.A[t], Ex[t]) for t in N.FIT_T], w, grad)
            Gt = [G * fac if grad else 0.0 for G in Gt]
            G = Gt[0] + Gt[1]
        self.neval += 1
        tot += rl
        pv, pg = self.prior(x)
        if not grad:
            return tot, pv
        b = fa.split_backward(self.cx, self.params(x), torch.stack([Gt[1] + al * Gt[0], Gt[0] + al * Gt[1], G]), self.delta, kept)
        ls = b["lvl_sp"].reshape(NV, self.ncl)
        out = dict(lvl=ls.sum(0), vb=self.M.T @ ls, dec=b["dec"], dmp=b["dmp"], tun=b["tun"], shp=b["shp"], att=self.M.T @ b["att_s"])
        out["noise"] = ((G / fac).double() * self.fl * math.exp(float(x["noise"]))).sum()[None] if self.free_noise else torch.zeros(1, dtype=F64, device=g.dev)
        for q, v in rg_.items():
            out[q] = out[q] + v
        return tot + pv, {q: out[q] + pg[q] for q in out}

    def _releases(self, x, grad):
        """The loss of velocity 40's three releases (held 0.1, 0.3, 1 s; the takes the damper's law was read on beside the ones held 6 s) and its
        gradient: fitted to the 6 s key-ups alone the law leaves the short holds (fit5_n74: velocity 90's releases from 3.6 to 5.2 dB at the 90 %)."""
        if not hasattr(self, "rc"):
            S, seg, rg, ok = release_grid(self.g.dev)
            y, st = release_takes(self.k, self.floor)
            n = len(RH)                                                      # velocity 40's alone
            Q, S2 = sm.repeat(sm.Params([self.k], self.g.dev), sm.Strikes(st.key[:n], st.vel[:n], st.on[:n], st.end[:n]))
            w = S.wk * torch.as_tensor(ok & (seg < len(RH)), device=self.g.dev)
            if self.foreign:                                                 # from the key-up on, without the cells that follow the pitch's period
                w = w * torch.as_tensor((rg >= 1) & ~short_cells(S, self.k), device=self.g.dev)
            A = S.levels(y[None])
            if self.long is not None:                                        # the short cells too, through longer windows
                self.rlong = Longer(S, self.k, rg >= 1)
                w, A = self.rlong.weights(S.wk * torch.as_tensor(ok & (seg < len(RH)) & (rg >= 1), device=self.g.dev)), self.rlong(A)
            self.rc = (fa.Clip(S.E, Q, S2), Q, A[0], S.floor(self.floor), w, self.M[[N.VELS.index(RV[0])] * n])
        c, Q, A, fl, w, M = self.rc
        P = Q.copy()
        P.lvl[self.k], P.dec[self.k], P.dmp[self.k] = x["lvl"].detach(), x["dec"].detach(), x["dmp"].detach()
        P.tun[self.k], P.shp[self.k] = x["tun"].detach(), x["shp"].detach()
        P.lvl_sp, P.att_s = (M @ x["vb"].detach()).reshape(-1), M @ x["att"].detach()
        kept, dl = [] if grad else None, np.full(len(M), self.delta[N.VELS.index(RV[0])] if self.foreign else 0)
        with torch.no_grad():                                                # no partial has a random part: the members' levels are all there is
            E = fa.split_levels(c, P, 1, dl, kept)
            E = torch.where(w > 0, (E if self.rlong is None else self.rlong(E))[0] + fl * torch.exp(x["noise"]).float(), torch.ones_like(fl))
            if self._rtol == "due":
                S, seg, _, _ = release_grid(self.g.dev)
                u = S.t - seg * RSEG / SR - N.PRE / SR
                up = u - np.array(RH * 2)[seg]
                self._rtol = (sl.Repeating if self.learn else sl.Tolerant)(torch.as_tensor((filters(S) * 6 + seg) * 80 + np.where(up >= 0, 40 + sl.time_patches(up), sl.time_patches(u)), device=self.g.dev), w, fl, self.tol)
                m = self._rtol
                if self.tol_strikes or self.learn:
                    m.seg = torch.zeros(m.nb, dtype=torch.int64, device=self.g.dev).scatter_(0, m.b, torch.as_tensor(seg, device=self.g.dev)[m.ix].long())
                if self.tol_strikes:
                    self._strikes(m, c, P, dl, self.rlong)
                if self.learn:                                                # the holds in the place of the velocities
                    at = lambda x: torch.zeros(m.nb, dtype=torch.int64, device=self.g.dev).scatter_(0, m.b, torch.as_tensor(x, device=self.g.dev)[m.ix].long())
                    v, q = [x.ravel() for x in np.meshgrid(np.arange(6), np.arange(NJ), indexing="ij")]
                    fi = filters(S)
                    self._learnt(m, at(fi), m.seg * NJ + at(stretch(np.where(up >= 0, 40 + sl.time_patches(up), sl.time_patches(u)))), v, np.where(q < NJ_HELD, q, q + 100), int(fi.max()) + 1, [(A, E)], 1)
                else:
                    self._rtol.fit_s([(A, E)])
            if self._rtol is not None:
                l, G = self._rtol.cost(A, E, grad) if not self.learn else [x if i == 0 else x[0] for i, x in enumerate(self._rtol.joint([(A, E)], grad))]
            else:
                r = torch.where(w > 0, A / E, torch.ones_like(fl))
                l, G = (w.double() * (r.double() - torch.log(r.double()) - 1)).sum(), w * (1 - r) / E
            if not grad:
                return float(l), {}
        b = fa.split_backward(c, P, G[None] if self.rlong is None else self.rlong.adjoint(G[None]), dl, kept)
        ls = b["lvl_sp"].reshape(len(M), self.ncl)
        return float(l), dict(lvl=ls.sum(0), vb=M.T @ ls, dec=b["dec"], dmp=b["dmp"], tun=b["tun"], shp=b["shp"], att=M.T @ b["att_s"])

    def _evaluate_draws(self, x, grad):
        """As evaluate for notes that are no members (draws of the model itself, outside()): every note scored on the whole model."""
        w = self.w if self.wb is None else self.w * self.wb
        kept = [] if grad else None
        with torch.no_grad():
            E = fa.split_levels(self.c, self.params(x), 1, self.delta, kept)[0]
            E = (E if self.long is None else self.long(E[None])[0]) + self.fl * torch.exp(x["noise"]).float()
            tot, G = self.deviances([(self.A[t], E) for t in range(self.nd)], w, grad)
            G = sum(G) if grad else None
        rl, rg_ = self._releases(x, grad) if self.foreign and self.after and self.kd.damper is not None else (0.0, {})
        tot += rl
        self.neval += 1
        pv, pg = self.prior(x)
        if not grad:
            return tot, pv
        b = fa.split_backward(self.c, self.params(x), G[None] if self.long is None else self.long.adjoint(G[None]), self.delta, kept)
        ls = b["lvl_sp"].reshape(NV, self.ncl)
        out = dict(lvl=ls.sum(0), vb=self.M.T @ ls, dec=b["dec"], dmp=b["dmp"], tun=b["tun"], shp=b["shp"], att=self.M.T @ b["att_s"], noise=torch.zeros(1, dtype=F64, device=self.g.dev))
        for q, v in rg_.items():
            out[q] = out[q] + v
        return tot + pv, {q: out[q] + pg[q] for q in out}

    def seg_loss(self, delta):
        """[NV] the loss of the fitted takes per velocity at these offsets."""
        w = self.w if self.wb is None else self.w * self.wb
        Ex = self.crossed(None, delta) if not self.nd else [self.level(None, delta)] * self.nd
        o = 0.0
        for t in (range(self.nd) if self.nd else N.FIT_T):
            if self._tol is not None:
                o = o + torch.bincount(self._tol.seg, self._tol.cost(self.A[t], Ex[t], False, True)[0], minlength=NV)
                continue
            E = torch.where(w > 0, Ex[t], torch.ones_like(Ex[t]))
            r = torch.where(w > 0, self.A[t] / E, torch.ones_like(E)).double()
            o = o + torch.bincount(self.g.segt, w.double() * (r - torch.log(r) - 1), minlength=NV)
        self.neval += 1
        return o.cpu().numpy()

    def search(self, steps):
        """Every velocity's offset moved by the best of steps (samples), all velocities at once."""
        sd = 0.001 * SR
        L = np.stack([self.seg_loss(self.delta + s) + self.pw * self.kept * 0.5 * ((self.delta - self.d0 + s) / sd) ** 2 for s in steps])
        d = np.array(steps)[L.argmin(0)]
        d[[i for i in range(NV) if i not in FI]] = 0
        self.delta = self.delta + d
        for vi in range(NV):
            if vi not in FI:
                self.delta[vi] = int(round(0.5 * (self.delta[vi - 1] + self.delta[vi + 1])))
        return d

    def lbfgs(self, iters):
        names = [q for q in self.x if (q != "noise" or self.free_noise) and (q != "dmp" or self.after) and (q != "tun" or self.free_tune) and (q != "shp" or self.free_shape)]
        X = [(self.x[q] / self.unit[q]).detach().clone().requires_grad_(True) for q in names]
        opt = torch.optim.LBFGS(X, lr=1.0, max_iter=iters, history_size=30, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-9, max_eval=int(iters * 1.5))
        hist, best, W = [], [None], 6

        def closure():
            x = dict(self.x)
            x.update({q: (v.detach() * self.unit[q]) for q, v in zip(names, X)})
            t, g = self.evaluate(x)
            for q, v in zip(names, X):
                v.grad = g[q] * self.unit[q]
            hist.append(t)
            if self.stop is not None:
                if t <= min(hist):
                    best[0] = x
                if len(hist) > W + 2 and min(hist[:-W]) - min(hist) < max(self.stop * self.kept * min(hist), 0.2 * self.learn):     # under that share in the last W evaluations
                    raise Stalled
            return torch.tensor(t, dtype=F64)
        try:
            opt.step(closure)
        except Stalled:
            pass
        if self.stop is not None:
            self.x.update(best[0])
        else:
            self.x.update({q: (v.detach() * self.unit[q]) for q, v in zip(names, X)})
        return hist

    def tune(self, iters=60):
        """A descent on the quarter-tone look alone with the partials' tuning free, before the fit proper. Filters whose window is shorter than the pitch's
        period follow the period itself, and a quarter of a cent moves that out of step within seconds: their loss has a pit half a cent wide and is flat
        outside it (runs/spec_notes/s2_tune). The quarter-tone look rises smoothly from the right tuning to a semitone off."""
        self.free_tune, w = True, self.w
        self._tol, self._rtol, self.kept, self._kept0 = None, None, 1.0, (None, None)       # on one look, and by the old loss whatever tol says
        self.w = w * (torch.as_tensor(self.g.S.li, device=self.g.dev) == 0)
        h = self.lbfgs(iters)
        self.w = w
        return h

    def plant(self):
        s = torch.as_tensor((-1.0) ** np.arange(self.ncl), device=self.g.dev)
        self.x["lvl"], self.x["dec"] = 3 * DB * s, -math.log(1.1) * s
        if self.after and self.kd.damper is not None and self.kd.damper.law is not None:
            self.x["dmp"] = math.log(1.1) * s
        self.x["att"] = torch.full_like(self.x["att"], -6 * DB / 2)

    def fit(self, rounds=12, iters=25, tmax=420.0):
        """Descents and searches of the strikes' times in turn, the descent first: from far levels the search has nothing to go by (s1_cold: two
        times 14 samples off). stop (the default STOP): a descent ends when the loss fell by under that share of itself in six evaluations, the
        fit when a whole round, descent and search, brought under ROUND times that and no time moved by more than a sample. stop None: the strict rule."""
        t0 = time.perf_counter()
        self.tolerate()
        l0 = sum(self.evaluate(self.x, False))
        hist, pv0 = [l0], self.prior(self.x)[0]
        why = "the cap of rounds"
        for r in range(rounds):
            s0 = None if not r or self._tol is None else self._tol.numbers["sc"] if self.learn else self._tol.s
            if r:
                self.tolerate()
            h = self.lbfgs(iters if r else max(iters, 60))
            d = self.search(range(-48, 49, 8) if r == 0 else (-4, -2, -1, 0, 1, 2, 4))
            if r == 0:
                d = d + self.search(range(-6, 7, 1))
            hist.append(min(h))
            if self.trace is not None:
                self.trace.append((self.neval, time.perf_counter() - t0, sum(self.evaluate(self.x, False)), {q: v.clone() for q, v in self.x.items()}, self.delta.copy()))
                self.neval -= 1
            if r in (0, 1, 3) or r % 4 == 3:
                self.log(f"      key {self.k} round {r + 1}: {self.neval} evaluations, {time.perf_counter() - t0:.0f} s, loss {hist[-1]:.1f} (start {l0:.1f}); largest move of an offset this round {np.abs(d).max()} samples")
            if self._tol is not None and (r < 6 or r % 4 == 3):
                if self.learn:
                    say = lambda m: f"repeating: constant {m.numbers['sc'] / DB:.2f} dB, moving {m.numbers['sv'] / DB:.2f} (over {m.numbers['lv']:.1f} velocities), over {m.numbers['lt']:.1f} doublings; left per strike {m.s / DB:.2f} dB"
                    self.log(f"      key {self.k} round {r + 1}: {say(self._tol)}" + ("" if self._rtol is None else f" | releases {say(self._rtol)}") + f"; a strike's say once that is known {100 * self._tol.say:.0f} %, the say on the partials' numbers {100 * self.kept:.2f} %")
                rel = "" if self._rtol is None else f", of the releases {self._rtol.s / DB:.2f}"
                self.log(f"      key {self.k} round {r + 1}: the model's own error {self._tol.s / DB:.2f} dB{rel}; the sounding patches keep {100 * self.kept:.0f} % of their say; loss {hist[-1]:.1f}")
            lim = max(2e-7 * hist[-1], 1.0) if self.stop is None else max(ROUND * self.stop * self.kept * hist[-1], 1.0 * self.learn)      # learnt: the loss is in likelihood's own units, a fifth of one in six evaluations, one in a round (a decision)
            size = lambda: self._tol.numbers["sc"] if self.learn else self._tol.s
            still = self._tol is None or (s0 is not None and abs(size() / s0 - 1) < (0.05 if self.learn else 0.02))
            if r > 0 and hist[-2] - hist[-1] < lim and np.abs(d).max() <= 1 and still:
                why = f"stalled (the loss fell by under {lim:.0f} over a round, no offset moved by more than a sample)"
                break
            if time.perf_counter() - t0 > tmax:
                why = "the time cap"
                break
        self.log(f"   key {self.k}: {why} after round {r + 1}, {self.neval} evaluations, {time.perf_counter() - t0:.0f} s; loss {l0:.1f} -> {hist[-1]:.1f} (the priors' part {self.prior(self.x)[0]:.1f}); the loss alone {l0 - pv0:.1f} -> {self.evaluate(self.x, False)[0]:.1f}")
        return hist

    @property
    def cx1(self):
        return self.c

    def bins(self):
        """Per velocity, look, region, octave, class: the sum over the cells of take / expected for each take, and the cells' number; the loss of
        take 2 and of takes 0-1 over the held cells."""
        g = self.g
        nb = NV * 3 * N.NR * N.NO * 2
        b = (g.base * 2 + self.off.long())[g.keep]
        E = self.level()
        R = np.stack([torch.bincount(b, (self.A[t] / E)[g.keep].double(), minlength=nb).cpu().numpy() for t in ((0, 1, self.nd) if self.nd > 1 else (0, 1, 2))], 1)
        n = torch.bincount(b, minlength=nb).cpu().numpy()
        sh = (NV, 3, N.NR, N.NO, 2)
        return np.moveaxis(R, 1, 0).reshape((3,) + sh), n.reshape(sh)


# the release set: velocity 40 (the damper's law was read there, spec_damp.py) and 90 (held out), held 0.1, 0.3 and 1 s, one take each
RV, RH, RSEG = (40, 90), (0.1, 0.3, 1.0), 5 * SR
RW = ((-10.0, 0.0), (0.0, 0.06), (0.06, 0.2), (0.2, 0.6), (0.6, 1.9))            # s after the key-up: held, then four windows
RNAMES = ("held", "0-60 ms", "60-200", "200-600", "0.6-1.9 s")
_RG = []


def short_cells(S, k):
    """[ntot] the cells whose window is shorter than two periods of the key's pitch: they follow the waveform's period (runs/spec_notes/s2_tune, s2_freq)."""
    win = np.concatenate([np.repeat(l.win[g["ix"]], S.E.n // g["hop"]) for l in S.looks for g in l.groups])
    return win < 2 / (440.0 * 2 ** ((k - 69) / 12))


class Longer:
    """The cells of short_cells read through longer windows: their level (an energy under a short bell in time) averaged over neighbouring cells of the same
    filter under a bell that brings the whole to the length of a filter whose window is `periods` periods of the pitch. Audio and model go through the same
    average, so the model's expected level stays an expected level; a ripple at the pitch falls to under a thousandth. Only where `late` holds: the start keeps its
    short windows. weights(): a cell counts for the share of a window it holds, so each counts less as its window grows."""

    def __init__(self, S, k, late, periods=2.0):
        dev, f1 = S.dev, 440.0 * 2 ** ((k - 69) / 12)
        self.take = torch.as_tensor(short_cells(S, k) & late, device=dev)
        self.share = torch.ones(len(late), device=dev)
        self.win2, self.rows, a = periods / f1, [], 0
        ok = np.ones(len(late), bool)
        for l in S.looks:
            for g in l.groups:
                nc = S.E.n // g["hop"]
                for j, i in enumerate(g["ix"]):
                    w = l.win[i]
                    if w < 2 / f1:
                        sd = sl.ENV_SD_PER_WIN * math.sqrt(self.win2 ** 2 - w ** 2) * SR / g["hop"]          # cells
                        m = int(math.ceil(4 * sd))
                        q = np.exp(-0.5 * (np.arange(-m, m + 1) / max(sd, 1e-6)) ** 2)
                        s = slice(a + j * nc, a + (j + 1) * nc)
                        self.rows.append((s, m, torch.as_tensor(q / q.sum(), dtype=torch.float32, device=dev)))
                        self.share[s] = w / self.win2
                        ok[s] = (S.t[s] - self.win2 >= 0.020) & (S.t[s] + self.win2 <= S.T / SR - 0.020)
                a += nc * len(g["ix"])
        self.ok = torch.as_tensor(ok, device=dev)

    def _mean(self, L):
        out = torch.zeros_like(L)
        for s, m, q in self.rows:
            out[:, s] = torch.nn.functional.conv1d(L[:, None, s], q[None, None], padding=m)[:, 0]
        return out

    def __call__(self, L):
        """[.., ntot] levels -> the same with the cells of `take` averaged."""
        return torch.where(self.take, self._mean(L), L)

    def adjoint(self, G):
        return torch.where(self.take, torch.zeros_like(G), G) + self._mean(torch.where(self.take, G, torch.zeros_like(G)))

    def weights(self, w):
        return torch.where(self.take, w * self.share * self.ok, w)


def release_grid(dev):
    """(setup, strike, window, cells read) of the release set's six strikes one after another."""
    if not _RG:
        S = N.Setup(dev, 6 * RSEG)
        t = S.t * SR
        seg = np.clip((t // RSEG).astype(int), 0, 5)
        win = np.concatenate([np.repeat(l.win[g["ix"]], S.E.n // g["hop"]) for l in S.looks for g in l.groups])
        u = (t - seg * RSEG - N.PRE) / SR - np.array(RH * 2)[seg]
        rg = np.full(len(t), -1)
        for i, (a, b) in enumerate(RW):
            rg[(u >= a) & (u < b)] = i
        tl = u + np.array(RH * 2)[seg]
        ok = S.keep & (rg >= 0) & (tl > 0) & (tl + win + N.PRE / SR < RSEG / SR) & ((u + win < 0) | (u >= 0))
        _RG.append((S, seg, rg, ok))
    return _RG[0]


def release_takes(k, floor):
    y = np.concatenate([N.load("release", k, v, 0, h, RSEG) + N.noise(RSEG, floor, [k, v, int(10 * h), 77]) for v in RV for h in RH])
    return y, sm.Strikes([k] * 6, [v for v in RV for _ in RH], [i * RSEG + N.PRE for i in range(6)], [int(round(h * SR)) for _ in RV for h in RH])


def release_bins(f):
    """[strike, look, window, octave] the sum of take / expected, the count, over the cells where the model is over a tenth of the noise."""
    dev, k = f.g.dev, f.k
    S, seg, rg, ok = release_grid(dev)
    y, st = release_takes(k, f.floor)
    Q, S2 = sm.repeat(sm.Params([k], dev), st)
    x = f.x
    Q.lvl[k], Q.dec[k], Q.dmp[k], Q.tun[k], Q.shp[k] = (x[q].detach() for q in ("lvl", "dec", "dmp", "tun", "shp"))
    vi = [N.VELS.index(v) for v in RV for _ in RH]
    Q.lvl_sp, Q.att_s = (f.M[vi] @ x["vb"].detach()).reshape(-1), f.M[vi] @ x["att"].detach()
    with torch.no_grad():
        m = fa.expected_flat(fa.Clip(S.E, Q, S2), Q)
        fl = S.floor(f.floor)
        a = S.levels(y[None])[0]
        on = (m > 0.1 * fl).cpu().numpy()
        r = (a / (m + fl)).double().cpu().numpy()
    q = ok & on
    b = ((seg * 3 + S.li) * 5 + rg) * 8 + S.oct
    sh = (6, 3, 5, 8)
    return np.bincount(b[q], r[q], minlength=720).reshape(sh), np.bincount(b[q], minlength=720).reshape(sh)


# the soft set: velocities 30, 70, 112, two takes each, held 4 s
SV, SSEG = (30, 70, 112), 7 * SR
SW = ((-0.5, 0.0), (0.0, 0.04), (0.04, 0.6), (0.6, 4.0), (4.0, 4.9))             # s after the note-on
_SG = []


def soft_bins(f):
    """As release_bins for the takes with the soft pedal down: [strike (velocity, take), look, window, octave]."""
    dev, k = f.g.dev, f.k
    if not _SG:
        S = N.Setup(dev, 6 * SSEG)
        t = S.t * SR
        seg = np.clip((t // SSEG).astype(int), 0, 5)
        win = np.concatenate([np.repeat(l.win[g["ix"]], S.E.n // g["hop"]) for l in S.looks for g in l.groups])
        tl = (t - seg * SSEG - N.PRE) / SR
        rg = np.full(len(t), -1)
        for i, (a, b) in enumerate(SW):
            rg[(tl >= a) & (tl < b)] = i
        _SG.append((S, seg, rg, S.keep & (rg >= 0) & (tl + win < 5.0) & (tl - win > -1.97) & ((tl + win < 4.0) | (tl >= 4.0))))
    S, seg, rg, ok = _SG[0]
    z = np.load(os.path.join(sm.SCAFFOLD, "table", f"key{k}.npz"))
    sv = list(z["soft_vels"])
    y = np.concatenate([sm.shifted(N.load("soft", k, v, t, 4.0, SSEG)[None], np.array([z["soft_lag"][sv.index(v), t] * SR]))[0] + N.noise(SSEG, f.floor, [k, v, t, 55]) for v in SV for t in (0, 1)])
    st = sm.Strikes([k] * 6, [v for v in SV for _ in (0, 1)], [i * SSEG + N.PRE for i in range(6)], [4 * SR] * 6, [1.0] * 6)
    Q, S2 = sm.repeat(sm.Params([k], dev), st)
    x = f.x
    Q.lvl[k], Q.dec[k], Q.dmp[k], Q.tun[k], Q.shp[k] = (x[q].detach() for q in ("lvl", "dec", "dmp", "tun", "shp"))
    vi = [N.VELS.index(v) for v in SV for _ in (0, 1)]
    Q.lvl_sp, Q.att_s = (f.M[vi] @ x["vb"].detach()).reshape(-1), f.M[vi] @ x["att"].detach()
    with torch.no_grad():
        m = fa.expected_flat(fa.Clip(S.E, Q, S2), Q)
        fl = S.floor(f.floor)
        a = S.levels(y[None])[0]
        on = (m > 0.1 * fl).cpu().numpy()
        r = (a / (m + fl)).double().cpu().numpy()
    q = ok & on
    b = ((seg * 3 + S.li) * 5 + rg) * 8 + S.oct
    sh = (6, 3, 5, 8)
    return np.bincount(b[q], r[q], minlength=720).reshape(sh), np.bincount(b[q], minlength=720).reshape(sh)


def describe(f, log):
    x = {q: v.detach().cpu().numpy() for q, v in f.x.items()}
    w = f.energy
    big = w >= 0.01
    l = (x["lvl"][None] + x["vb"]) / DB
    log(f"   key {f.k}: levels, signed change from the table, energy-weighted over the partials, by velocity (dB): " + " ".join(f"v{v}:{a:+.2f}" for v, a in zip(N.FIT_V, l @ w)) +
        f"; the {int(big.sum())} partials with 1 %+ of the energy: mean {l[:, big].mean():+.2f}, sd {l[:, big].std():.2f}, largest |.| {np.abs(l[:, big]).max():.2f}; the other {int((~big).sum())}: mean {l[:, ~big].mean() if (~big).any() else 0:+.2f}, "
        f"10-90 % {np.quantile(l[:, ~big], 0.1) if (~big).any() else 0:+.2f}..{np.quantile(l[:, ~big], 0.9) if (~big).any() else 0:+.2f}")
    d = 100 * (np.exp(x["dec"]) - 1)
    log(f"      decay rates, signed change (%): 1 %+ partials mean {d[big].mean():+.1f}, sd {d[big].std():.1f} (first four {' '.join(f'{v:+.1f}' for v in d[:4])}); the others mean {d[~big].mean() if (~big).any() else 0:+.1f}")
    if f.after:
        d = 100 * (np.exp(x["dmp"]) - 1)
        log(f"      the damper's law, signed change of its size (%): 1 %+ partials mean {d[big].mean():+.1f}, sd {d[big].std():.1f}; the others mean {d[~big].mean() if (~big).any() else 0:+.1f}, sd {d[~big].std() if (~big).any() else 0:.1f}")
    a = x["att"] * 2 / DB
    log("      start bands (dB; 125 .. 8k): " + "; ".join(f"v{N.FIT_V[i]} " + " ".join(f"{v:+.1f}" for v in a[i]) for i in (0, 2, 5, 8, 9)))
    log("      offsets (ms): " + " ".join(f"v{v}:{f.delta[i] / SR * 1e3:+.2f}" for v, i in zip(N.FIT_V, FI)) + (f"; noise level {f.floor + float(f.x['noise']) / DB:.2f} dBFS" if f.free_noise else ""))


def cmd_fit(a):
    dev = N.dev_()
    out = N.RUNS + a.run + "/"
    os.makedirs(out, exist_ok=True)
    log = C.logger(out + "log.txt")
    keys = [int(k) for k in a.keys.split(",")] if a.keys else list(N.KEYS12)
    log(f"== {a.run} ({now()}): keys {keys}, the model with the repeatable part, noise at {a.floor:g} dBFS; from {'wrong numbers (levels +-3 dB, decays 10 %, the start -6 dB)' if a.wrong else 'the table (all changes 0)'}"
        f"; the priors times {a.pw:g}{'; the noise level free' if a.free_noise else ''}{f'; the audio: {a.on_draws} draws of the model itself' if a.on_draws else ''}; {a.note} ==")
    if a.expect:
        log(f"   expectation (written before the run): {a.expect}")
    g = Grid(dev)
    sm.set_scaffold(a.scaffold or None)
    log(f"   scaffold: {a.scaffold or 'the old bank and its table'}")
    for k in keys:
        t0 = time.perf_counter()
        f = KeyFit(g, k, a.floor, log, a.on_draws)
        f.free_noise, f.pw = a.free_noise, a.pw
        f.own = a.own
        if a.strict:
            f.stop = None
        if a.after:
            f.after, f.w = True, g.w_upto
        rel = release_bins(f) if f.kd.damper is not None else (0, 0)
        R0, n = f.bins()
        l00 = f.evaluate(f.x, False)[0]
        if a.wrong:
            f.plant()
        if a.free_noise:
            f.x["noise"] += 3 * DB
        sof = soft_bins(f) if f.kd.softn is not None else (0, 0)
        hist = f.fit(tmax=a.tmax) if not a.no_fit else [l00]
        R1, _ = f.bins()
        if not a.no_fit:
            describe(f, log)
        rel1 = release_bins(f) if f.kd.damper is not None else (0, 0)
        sof1 = soft_bins(f) if f.kd.softn is not None else (0, 0)
        np.savez(out + f"key{k}.npz", U0=sof[0], U1=sof1[0], Un0=sof[1], Un=sof1[1], L0=rel[0], L1=rel1[0], Ln=rel1[1], Ln0=rel[1], R0=R0, R1=R1, n=n, hist=hist, loss_table=l00, loss=f.evaluate(f.x, False)[0], delta=f.delta, energy=f.energy, **{q: v.detach().cpu().numpy() for q, v in f.x.items()})
        log(f"      ({time.perf_counter() - t0:.0f} s in all)")
        del f
        torch.cuda.empty_cache()


# the marks (the reviewer's go of 2026-12-09): (median, 90 %) of |dB| per region, fitted velocities | 50 and 90; at -74 dBFS made
# as those at -54 from the takes against each other there (m0_takes/log.txt, marks): about 0.1 and 0.3 over take 2 against takes
# 0-1; for 50 and 90 the cost of reading a velocity off its neighbours added in squares
MARKS74 = [((0.6, 1.9), (0.7, 2.2)), ((0.4, 1.2), (0.6, 2.3)), ((0.4, 1.3), (0.5, 1.5)), ((0.4, 2.1), (0.5, 2.4)), ((0.6, 2.6), (0.7, 3.0))]
MARKS54 = [((0.8, 2.0), (0.9, 2.3)), ((0.4, 1.2), (0.6, 1.6)), ((0.4, 1.3), (0.5, 1.4)), ((0.3, 1.5), (0.4, 1.8)), ((0.6, 1.8), (0.7, 2.1))]
VG = {"v10": [0], "v20-30": [1, 2], "v40-60": [3, 5], "v70-80": [6, 7], "v100-127": [9, 10, 11]}


def dB(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def take_limits(floor):
    """Per key: the bins behind its own limits: the signed mean over velocities and looks of take 2 over takes 0-1 (milestone 0)."""
    import spec_n0 as Z
    fi = list(Z.FLOORS).index(floor)
    out = {}
    for name in ("bins.npz", "bins88.npz"):
        if not os.path.exists(Z.OUT + name):
            continue
        z = Z.shaped(name)
        for ki, k in enumerate(z["keys"].tolist() if "keys" in z else N.KEYS12):
            n = z["n"][ki][FI, fi]
            R = z["R"][ki][FI, fi]
            d = dB(R[:, 2] / np.maximum(n, 1)) - dB(R[:, :2].mean(1) / np.maximum(n, 1))            # [v, look, reg, oct, cls]
            out[k] = (d, n)
    return out


def cmd_report(a):
    out = N.RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    ks = sorted(int(f[3:-4]) for f in os.listdir(out) if f.startswith("key") and f.endswith(".npz"))
    if a.keys:
        ks = [int(k) for k in a.keys.split(",")]
    Z = {k: np.load(out + f"key{k}.npz") for k in ks}
    n = np.stack([Z[k]["n"] for k in ks])                                            # [k, v, look, reg, oct, cls]
    hv = [i for i in range(NV) if i not in FI]
    tl = take_limits(a.floor)
    MARKS = {-54.0: MARKS54, -74.0: MARKS74}.get(a.floor, MARKS74)
    log(f"== report of {a.run} ({now()}): {len(ks)} keys {ks}; the held-out take 2 over the expected level, dB, noise {a.floor:g} dBFS; before = the table's numbers, after = the fitted; bins as in milestone 0 ==")
    for tag, q in (("before", "R0"), ("after", "R1")):
        R = np.stack([Z[k][q] for k in ks])                                          # [k, take, v, look, reg, oct, cls]
        D = dB(R[:, 2] / np.maximum(n, 1))
        T = dB(R[:, :2].mean(1) / np.maximum(n, 1))
        ok = n >= 20
        log(f"   {tag}:")
        for g, rn in enumerate(N.REGIONS):
            row = []
            for vs, mk, nm in ((FI, MARKS[g][0], "fitted velocities"), (hv, MARKS[g][1], "v50, v90")):
                d = D[:, vs][:, :, :, g, :, 0][ok[:, vs][:, :, :, g, :, 0]]
                md, q9 = np.median(np.abs(d)), np.quantile(np.abs(d), 0.9)
                row.append(f"{nm} n {len(d)}: median {np.median(d):+.2f}, |.| {md:.2f} (mark {mk[0]}), 90 % {q9:.2f} (mark {mk[1]}) {'pass' if md <= mk[0] and q9 <= mk[1] else 'FAIL'}")
            f = T[:, FI][:, :, :, g, :, 0][ok[:, FI][:, :, :, g, :, 0]]
            log(f"      {rn:12s} " + ";  ".join(row) + f";  the fitted takes themselves |.| {np.median(np.abs(f)):.2f}")
        if all("L0" in Z[k] and Z[k]["L0"].ndim for k in ks):
            L, Ln = (np.stack([Z[k][w] for k in ks]) for w in (("L0", "Ln0") if tag == "before" else ("L1", "Ln")))
            e = dB(L / np.maximum(Ln, 1))                                             # [k, strike, look, window, oct]
            for nm, si in (("v40", [0, 1, 2]), ("v90 (held out)", [3, 4, 5])):
                r_ = []
                for w, wn in enumerate(RNAMES):
                    d = e[:, si][:, :, :, w][Ln[:, si][:, :, :, w] >= 20]
                    r_.append(f"{wn} n {len(d)}: {np.median(d):+.2f}, |.| {np.median(np.abs(d)):.2f}, 90 % {np.quantile(np.abs(d), 0.9):.2f}" if len(d) else f"{wn} n 0")
                log(f"      releases after 0.1, 0.3, 1 s, {nm}: " + ";  ".join(r_))
        if all("U0" in Z[k] and Z[k]["U0"].ndim for k in ks):
            L, Ln = (np.stack([Z[k][w] for k in ks]) for w in (("U0", "Un0") if tag == "before" else ("U1", "Un")))
            e, en = dB(L / np.maximum(Ln, 1)), Ln >= 20
            for nm, d_ in (("take 0", e[:, [0, 2, 4]]), ("take 1", e[:, [1, 3, 5]]), ("take 1 against take 0", e[:, [1, 3, 5]] - e[:, [0, 2, 4]])):
                r_ = []
                for w, wn in enumerate(("before", "0-40 ms", "40-600 ms", "0.6-4 s", "after key-up")):
                    d = d_[:, :, :, w][(en[:, [1, 3, 5]] & en[:, [0, 2, 4]])[:, :, :, w]]
                    r_.append(f"{wn} n {len(d)}: {np.median(d):+.2f}, |.| {np.median(np.abs(d)):.2f}, 90 % {np.quantile(np.abs(d), 0.9):.2f}" if len(d) else f"{wn} n 0")
                log(f"      soft pedal, {nm}: " + ";  ".join(r_))
        row = []
        for nm, ix in VG.items():
            row.append(nm + " " + "/".join(f"{np.median(D[:, ix][:, :, :, g, :, 0][ok[:, ix][:, :, :, g, :, 0]]):+.2f}" for g in range(4)))
        for nm, kk in (("keys <50", [i for i, k in enumerate(ks) if k < 50]), ("50-80", [i for i, k in enumerate(ks) if 50 <= k <= 80]), (">80", [i for i, k in enumerate(ks) if k > 80])):
            if kk:
                row.append(nm + " " + "/".join(f"{np.median(D[kk][:, FI][:, :, :, g, :, 0][ok[kk][:, FI][:, :, :, g, :, 0]]):+.2f}" for g in range(4)))
        log("      signed medians (mark 0.2; before / 0-40 / 40-600 / 0.6-6 s): " + ";  ".join(row))
        bad, exc, tot = [], [], 0
        for i, k in enumerate(ks):
            for g in range(4):
                for o in range(8):
                    for c in range(2):
                        m = ok[i][FI][:, :, g, o, c]
                        if m.sum() < 5:
                            continue
                        tot += 1
                        s = D[i][FI][:, :, g, o, c][m].mean()
                        lim = 0.5
                        if k in tl:
                            td, tn = tl[k]
                            mm = tn[:, :, g, o, c] >= 20
                            tt = abs(td[:, :, g, o, c][mm].mean()) if mm.any() else 0.0
                            if tt > 0.4:
                                lim = 1.5 * tt
                                exc.append(f"k{k} {rn_(g)} {sl.OCT_NAMES[o]}{'' if c == 0 else ' (floor only)'} {lim:.2f}")
                        if abs(s) > lim:
                            bad.append((abs(s), f"k{k} {rn_(g)} {sl.OCT_NAMES[o]}{'' if c == 0 else ' (floor only)'} {s:+.2f}"))
        bad.sort(reverse=True)
        log(f"      per key and octave (held regions): {len(bad)} of {tot} beyond their limit: " + "; ".join(b[1] for b in bad[:40]))
        if tag == "after":
            log(f"      limits wider than 0.5 dB (the takes' own figure over 0.4): " + ("; ".join(exc) or "none"))


def rn_(g):
    return N.REGIONS[g]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("run")
    ap.add_argument("--keys", default="")
    ap.add_argument("--wrong", action="store_true")
    ap.add_argument("--free_noise", action="store_true")
    ap.add_argument("--on_draws", type=int, default=0, help="fit this many draws of the model itself in place of the takes")
    ap.add_argument("--after", action="store_true", help="the cells after the key-up fitted too, with a number per partial on the damper's law")
    ap.add_argument("--no_fit", action="store_true")
    ap.add_argument("--floor", type=float, default=-54.0)
    ap.add_argument("--tmax", type=float, default=420.0)
    ap.add_argument("--own", type=float, default=1.0, help="0: a take scored without itself, as the runs before 2026-12-10 14:00")
    ap.add_argument("--strict", action="store_true", help="the strict stop of the runs before 2026-12-10 13:00")
    ap.add_argument("--pw", type=float, default=300.0)
    ap.add_argument("--scaffold", default="runs/spec_notes/scaffold74e")
    ap.add_argument("--note", default="")
    ap.add_argument("--expect", default="")
    a = ap.parse_args()
    {"fit": cmd_fit, "report": cmd_report}[a.cmd](a)

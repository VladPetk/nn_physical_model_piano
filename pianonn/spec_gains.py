"""The damper's law trained without waveforms (2026-12-11): a window's cells as products of gains.

Under spec_damper's law a strike let go is the sound it would have with today's damper's time taken off its own decay (no release curve on it), each partial times a slow gain, plus its
recorded attack and release, each times a gain. In a cell (one filter at one time) the level, over the strike's members, is
    sum over a, b of  M[a, b] g[a] g[b],     M[a, b] = Re sum over the members of  share x z[a] conj z[b],
z[a] the filtered sound of part a (a partial, the attack, what of the attack the damper leaves, the release's sound), g[a] its gain at the cell's time. The law is only in the gains:
Kept makes the M of a window once, on a sample of its cells (sample()), and levels(), cost() need no waveform, filter, mode or member.

every=True (2026-12-11): the same from the onset on and for the keys without a damper, the attack in its octave bands, so that the keys' own numbers (KEYS) are gains too: a partial's level
and damper factor exactly, its decay and the balance of its modes by its modes' energies and to first order by their beats (each mode's share in
the partial's power as it stands at that time, _beats), the attack's level per band, and how much of the soft pedal's change of level there is (sft, per
key: the change times 1 + sft). One more part a strike, without a number: what the kept parts leave of
the strike's exact waveform at the scaffold's numbers (whole(); at the onset the modes' splash into every filter cancels against the recorded attack, so that small parts may not be dropped). From the
damper's first landing on it goes into the strike's strongest part there and moves with it: a fast decay read through a long filter is sound from earlier in the filter's window.
Then all of a cell is products (k0 = 0), tied to the exact code at one or more laws (rest()), and the release's sounds are together()'s alone.

What is approximated against spec_damper.LawWindow, the exact code (measured in runs/spec_music/gains/):
  * a gain is read at the cell's time, not over the filter's window (a landing within a low filter's window);
  * a partial whose modes' own decays stop for longer or shorter than under today's damper changes by its modes' energies (no beats between them in that change), and by one gain for all of them;
  * the release curve's turn of phase stays today's;
  * (together()) the release's sounds of all strikes added as waveforms, as LawWindow.together has them: left out under a hundredth of SHARE;
  * a part is left out where, with as little contact as LOW allows, it lies under SHARE of the window's level there, the lowest the laws tried leave (E).
At today's law the level is the exact code's (Kept.rest): what no law can move, all before a key-up, is taken from it exactly (fixed()), the products' miss there is a factor on them.
The cells: the judge is never this; a training's loss only."""
import math

import numpy as np
import torch

from . import spec_damper as sd, spec_model as sm, spec_piece as sp

SR, F32, F64, C64, C128, TP = sp.SR, sp.F32, sp.F64, sp.C64, sp.C128, 2 * math.pi
SHARE = 3e-3                 # of the window's level and floor: a part under it is not kept
EXTRA = 6                    # gains beside the partials': the attack, what of it goes on, the release's sound at the first landing, at three later ones
KEYS = ("lvl", "dec", "dmp", "shp", "att", "sft")
FRAME = 196608                # any frame length will do


def keys(tab):
    """The keys' numbers at the scaffold's values."""
    return sp.zeros(tab) | dict(sft=torch.zeros(len(tab.keys), dtype=F64, device=tab.dev))


def sample(F, wk, step, seed):
    """[ntot] 0, or how many cells a kept one stands for: of every filter one cell in each stretch of `step` samples, at a random place in it; filters with wider cells whole."""
    g = torch.Generator(device=wk.device)
    g.manual_seed(seed)
    k = torch.zeros_like(wk)
    for q in range(len(F.fc)):
        a, n, s = int(F.base[q]), int(F.nc[q]), max(step // int(F.hop[q]), 1)
        p = torch.arange(0, n - s + 1, s, device=wk.device)
        k[a + p + torch.randint(0, s, (len(p),), generator=g, device=wk.device)] = float(s)
    return k


_W = {}


def _faddeeva(z):
    """w(z) = exp(-z^2) erfc(-i z) for Im z >= 0 (Weideman 1994, 32 terms: 1e-12)."""
    if z.device not in _W:
        N, M = 32, 128
        L = math.sqrt(N / math.sqrt(2))
        t = L * np.tan(np.arange(-M + 1, M) * np.pi / M / 2)
        f = np.concatenate([[0], np.exp(-t ** 2) * (L ** 2 + t ** 2)])
        a = np.real(np.fft.fft(np.fft.fftshift(f))) / (2 * M)
        _W[z.device] = L, torch.as_tensor(np.flipud(a[1:N + 1]).copy(), dtype=F64, device=z.device)
    L, a = _W[z.device]
    Z = (L + 1j * z) / (L - 1j * z)
    p = torch.zeros_like(z)
    for c in a:
        p = p * Z + c
    return 2 * p / (L - 1j * z) ** 2 + (1 / math.sqrt(math.pi)) / (L - 1j * z)


def _phi(z):
    """The normal distribution function of a complex argument."""
    neg = z.real < 0
    u = torch.where(neg, -z, z) / math.sqrt(2)
    q = 0.5 * torch.exp(-u ** 2) * _faddeeva(1j * u)
    return torch.where(neg, q, 1 - q)


def _gated(g, z):
    """exp(g) times the normal distribution function at z, whatever their sizes one by one."""
    neg = z.real < 0
    u = torch.where(neg, -z, z) / math.sqrt(2)
    q = 0.5 * torch.exp(g - u ** 2) * _faddeeva(1j * u)
    return torch.where(neg, q, torch.exp(g) - q)


def _rise(g, x, a, r):
    """What a mode that rises over r = RISE_N / st as half a cosine gives a filter of time sd st, a = (t - onset) / st after it: g, x as in Kept._strike (the exponent and the mode's turn and
    decay within the filter for a mode that had always been there). 0.5 from the onset, 0.5 from the rise's end, less a quarter each way of the turn by pi / r in between."""
    o = 0.5 * (_gated(g, a + x) + _gated(g, a - r + x))
    for s in (1j, -1j):
        y = x + s * math.pi / r
        h = g + 0.5 * (y ** 2 - x ** 2) + s * math.pi / r * a
        o = o - 0.25 * (_gated(h, a + y) - _gated(h, a - r + y))
    return o


def _first(idx, Gf):
    """[nf] the spectrum's bin each filter's read starts at (a filter cut at 0 Hz starts under it; a bank's rows may be padded)."""
    j = (Gf != 0).int().argmax(1)
    return torch.gather(idx.long(), 1, j[:, None])[:, 0] - j


def _unturn(z, b0, t, n):
    """Window._out's values z at t samples after their frame's first: it leaves out the turn exp(2 pi i b0 t / n) of the filter's first bin, so that values from two frames could not be added."""
    return z * torch.polar(torch.ones_like(z.real), (TP / n * torch.remainder(b0 * t, n)).to(F32))


class Rows(sd.LawWindow):
    """A LawWindow that keeps its members' rows and makes no batch: for Kept."""

    def _batch(self, R, n):
        self.R = getattr(self, "R", []) + list(R)
        return None


def _beats(Ap, w, f, rt, t, C, ok):
    """[P, modes, times] each mode's share in its partial's power over the members, the beats in it, at the times t after the onset with today's damper's time C taken off; the shares of a
    partial sum to 1. In a beat's trough the power is held up by a twentieth of the modes' own."""
    t = torch.clamp(t, min=0)
    y = torch.polar(torch.exp(-rt[..., None] * (t - C)), torch.remainder(TP * f[..., None] / SR * t, TP)) * ok[..., None]
    x = Ap[..., None] * y                                                                # [J, P, km, n]
    S = x.sum(2, keepdim=True)
    v = w.double()[:, None, None, None]
    e = (v * (x.real ** 2 + x.imag ** 2)).sum(0)
    D = (v * (x * S.conj()).real).sum(0) + 0.05 * e
    return (D / torch.clamp(D.sum(1, keepdim=True), min=1e-60)).float().cpu().numpy()


def _whole(w, x):
    """Yields (strike, its members' exact waveforms at the numbers x [J, n], their first sample) of a LawWindow, without the release's sounds (together)."""
    assert w.together
    got, left = {}, {}
    for b in w.batches:
        for i in b.si.tolist():
            left[i] = left.get(i, 0) + 1
    for b in w.batches:
        with torch.no_grad():
            v = w.waves(b, x)
        for i in np.unique(b.si).tolist():
            j = np.nonzero(b.si == i)[0]
            a = int(b.s0[int(j[0])])
            got.setdefault(i, []).append((a, v[int(j[0]):int(j[-1]) + 1] if len(j) == j[-1] - j[0] + 1 else v[torch.as_tensor(j, device=v.device)]))
            left[i] -= len(j)
            if not left[i]:
                q = got.pop(i)
                assert len({(a, u.shape[1]) for a, u in q}) == 1
                yield i, torch.cat([u for _, u in q]), q[0][0]


class Kept:
    """rows: Rows of the window (on the CPU); F its filters; cells the sampled cells (flat numbers) and their share k; E a level the laws will hardly go under there, with the floor.
    tab on the card. After it, only tensors (move()) and no link to the rows."""

    def __init__(self, rows, tab, F, E_, engine, cells, E0, every=None):
        """every: the window's LawWindow with together on (its members in the rows' order): from the onset on, every number."""
        w, self.every = every, every is not None
        self.whole = getattr(w, "wparts", None) if self.every else None                      # (2026-12-12) spec_whole's parts, on the kept cells
        self.wcells = cells.clone()
        self.extra = 2 * sm.NB + 1 if self.every else EXTRA
        self.tab, self.dev, self.T = tab, tab.dev, rows.T
        dev, T = self.dev, lambda x, t=torch.int64: torch.as_tensor(np.asarray(x), dtype=t, device=tab.dev)
        c = rows.ctl
        by = {}
        for r in rows.R:
            by.setdefault(r[2], []).append(r)
        self.S = []                                                                # per kept strike what its gains need
        self.F, self.rows, self.eng = F, rows, engine
        base = T(F.base)
        fi = torch.searchsorted(base, cells, right=True) - 1
        self.c_f, self.c_t = fi, (cells - base[fi]) * T(F.hop)[fi]
        self.fc, self.sf, self.st = T(F.fc, F64), T(F.sf, F64), T(F.st * SR, F64)
        self.eta = SHARE * E0
        self.by = []                                                               # the sampled cells by the bank's groups of filters (the same in every frame length)
        for h, idx, G_, bs, nc, _ in rows._bank(FRAME, None):
            place = torch.full((len(F.fc),), -1, device=dev)
            place[T(np.searchsorted(F.base, bs[:, 0].cpu().numpy()))] = torch.arange(len(bs), device=dev)
            ix = torch.nonzero(place[fi] >= 0)[:, 0]
            ix = ix[torch.argsort(self.c_t[ix], stable=True)]
            self.by.append((ix, place[fi[ix]], self.c_t[ix], self.c_t[ix].cpu().numpy()))
        low = np.select([c["v"] < v for v, _ in sd.LOW], [w for _, w in sd.LOW], 0.0)
        self.low = T(np.concatenate([[0.0], np.cumsum(low[:-1] * np.diff(c["t"]))]), F64), T(low, F64), T(c["t"], F64)
        o = {}
        self.nrow, self.isoff = 0, []
        for i, v, a in _whole(w, sd.start(tab) | keys(tab)) if self.every else ((i, None, None) for i in sorted(by)):
            self.exact = v, a
            self._strike(i, by[i], o)
        self.G = []
        for n, v in sorted(o.items()):
            ia, ib = torch.triu_indices(n, n, device=dev)
            q = [torch.cat(x) for x in zip(*v)]
            self.G.append([n, *q])                                                  # n, cells, node, frac, rows [cells, n], M [cells, pairs]
        self.isoff = torch.tensor(self.isoff, device=dev)
        self._gain_tables()
        self.ncell = len(cells)
        self.k0 = self.k1 = None
        self.exact = None
        del self.F, self.rows, self.eng, self.eta, self.low, self.c_f, self.c_t, self.by

    # ---------------------------------------------------------------- made once
    def _nodes(self, up, last, first=None, on=None):
        """The times (samples from the window's start) the gains are worked out at: close after the key-up and at the pedal's moves, at most 50 ms apart; before it (every), where only the
        decays' change moves them, 100 ms."""
        if first is not None and first < up:
            e = min(up, last)
            t = np.unique(np.clip(np.concatenate([[first], on + np.arange(0, max(e - on, 0) + 1, 2400), [e]]), first, e))
            return np.unique(np.concatenate([t, self._nodes(up, last)])) if up < last else t
        c = self.rows.ctl
        g = np.array([0, 60, 120, 240, 360, 480, 720, 960, 1200, 1440, 1680, 1920, 2400, 2880, 3600, 4800])
        j = np.nonzero((c["t"] > up) & (c["t"] < last) & ((c["v"] < 112) | (np.concatenate([[0], c["v"][:-1]]) < 112)))[0]
        t = np.unique(np.concatenate([up + g, c["t"][j]]))
        t = t[t <= last]
        keep = [t[0]]
        for v in t[1:]:
            if v - keep[-1] >= 60:
                while v - keep[-1] > 1200:
                    keep.append(keep[-1] + 1200)
                keep.append(v)
        while keep[-1] < last:
            keep.append(keep[-1] + 1200)
        return np.array(keep)

    def _strike(self, i, R, out):
        tab, dev, T = self.tab, self.dev, lambda x, t=torch.int64: torch.as_tensor(np.asarray(x), dtype=t, device=self.dev)
        r, c = R[0], self.rows.ctl
        k, on, end, again, sh = r[3], r[5], r[6], r[7], r[9]
        kd = tab.kd[k]
        damped = bool(tab.damped[k])
        if not damped and not self.every:
            return
        d = kd.rep.times(self.rows.S.vel[i])[1]
        up = on + max(int(c["up"][i]) - d, 0) if damped else 1 << 40
        last = on + max(int(r[17].max()), tab.L, *([t + self.rows.off.shape[1] for t in (end, *again[1::2][:3])] if r[16] >= 0 and not self.every else []))       # its partials, its attack, its release's sounds
        last = int(min(last, self.T))
        first = max(on - int(4.5 * float(self.st.max())), 0) if self.every else up
        if first >= last:
            return
        J, K = len(R), r[1]
        A, w = T(np.stack([q[10] for q in R]), C64), T([q[13] for q in R], F32)
        m0, p0, P = int(tab.m0[k]), int(tab.p0[k]), int(tab.P[k])
        part = tab.part_np[m0:m0 + K] - p0
        km = np.bincount(part, minlength=P).max()
        slot = np.concatenate([np.arange(v) for v in np.bincount(part, minlength=P)])
        order = np.argsort(part, kind="stable")
        mi = np.full((P, km), -1)
        mi[part[order], slot] = order
        mi = T(mi)
        ok = mi >= 0
        mi = torch.clamp(mi, min=0)
        f, rt = tab.f[m0:m0 + K][mi], tab.rate[m0:m0 + K][mi] / SR                      # [P, km]
        Ap = A[:, mi] * ok                                                               # [J, P, km]
        pw = (w[:, None, None] * Ap.abs() ** 2).sum(0).double()
        turns = [end, *again] if damped else []
        tu = [(on + turns[q], on + (turns[q + 1] if q + 1 < len(turns) else 1 << 40)) for q in range(0, len(turns), 2)]

        def ref(t):                                                                      # today's damper's time on the string up to t, and whether it lies on it at t
            C, o = torch.zeros_like(t, dtype=F64), torch.zeros_like(t, dtype=torch.bool)
            for lo, hi in tu:
                if lo < self.T:
                    C += torch.clamp(t - lo, 0, hi - lo)
                    o |= (t >= lo) & (t < hi)
            return C, o
        # where a partial may be heard: as little contact as LOW
        grid = torch.arange(first, last + 600, 600, device=dev)
        ci, lw, lt = self.low
        at = lambda t: (lambda e: ci[e] + lw[e] * (t - lt[e]))(torch.clamp(torch.searchsorted(lt, t.double(), right=True) - 1, min=0))
        U = at(torch.clamp(grid.double(), min=up)) - at(torch.tensor([up], device=dev).double())
        if self.every and damped:                                                         # a law may lift the damper while the key is struck again: that time is not counted on
            for p0_, p1_ in c["press"][i]:
                a, b = (at(torch.clamp(torch.clamp(grid, max=int(min(v, 1 << 40))), min=up).double()) for v in (p0_, p1_))
                U = U - (b - a)
        curve = torch.as_tensor(kd.damper.law.max(0), dtype=F64, device=dev) if damped else torch.zeros(P, len(tab.kn), dtype=F64, device=dev)               # [P, knots]
        kn = tab.kn.double()
        q = torch.clamp(torch.searchsorted(kn, U, right=True) - 1, 0, len(kn) - 2)
        u = torch.clamp((U - kn[q]) / (kn[q + 1] - kn[q]), 0, 1)
        lc = curve[:, q] * (1 - u) + curve[:, q + 1] * u - 40.0 * (U >= kn[-1])
        B = pw[..., None] * torch.exp(-2 * rt[:, :, None] * (torch.clamp(grid - on, min=0) - U)[None, None]) * torch.exp(2 * torch.clamp(lc, max=3.0))[:, None] * 0.25         # [P, km, grid] by mode
        sel = torch.nonzero((self.c_t >= first) & (self.c_t < last))[:, 0]
        parts = []
        for s in sel.split(max(int(3e7 // (P * km)), 1)):
            q = self.c_f[s]
            e = (f[None] - self.fc[q][:, None, None]) / self.sf[q][:, None, None]
            tb = self.c_t[s]
            if self.every:                                                                # let go, a filter hears what was a sd of its window before
                tb = torch.where(tb > up, torch.clamp(tb - self.st[q].long(), min=up), tb)
            thr = self.eta[s][:, None]
            if self.whole is not None and "hammer" in self.whole.parts:                   # a struck-again strike's partials kept from its key's next press to 1 s after it, where far quieter
                pr = int(self.whole.press[i])
                thr = torch.where(((self.c_t[s] >= pr) & (self.c_t[s] < pr + SR))[:, None], thr * 1e-3, thr)
            hit = (B[:, :, (tb - first) // 600].permute(2, 0, 1) * torch.exp(-e ** 2) * (e.abs() < 4.0)).sum(2) > thr
            h = torch.nonzero(hit)
            parts.append(torch.stack([s[h[:, 0]], h[:, 1]]))
        parts = torch.cat(parts, 1)
        z = []
        t1 = on + sm.RISE_N / 2 if on >= 0 else 0.0
        for h in parts.split(max(int(1.2e7 // (km * J)), 1), 1):
            s, p = h
            t, q = self.c_t[s], self.c_f[s]
            C, o = ref(t)
            st, dw = self.st[q][:, None], TP * (f[p] - self.fc[q][:, None]) / SR
            inb = dw.abs() * st < 4.0
            dw = torch.where(inb, dw, 0.0)                                                # a mode outside the filter: nothing, and no overflow below
            ro = rt[p] * (~o)[:, None]
            x = torch.complex(-ro, dw) * st
            g = 0.5 * x ** 2 + torch.complex(-rt[p] * ((t - on) - C)[:, None], torch.remainder(TP * f[p] / SR * (t - on)[:, None], TP))
            e = torch.exp(g) * inb
            for at_, sg in ((t1, 1), (float(self.T), -1)):
                a = (t - at_)[:, None] / st
                near = (a < 6 if sg > 0 else a > -6)[:, 0]
                if self.every and sg > 0:                                                  # the onset itself is read: its rise as it is, half a cosine over RISE_N samples
                    if on >= 0:
                        near = ((t - on - sm.RISE_N)[:, None] < 7 * st)[:, 0]
                        if bool(near.any()):
                            e[near] = _rise(g[near], x[near], ((t - on)[:, None] / st)[near], sm.RISE_N / st[near]) * inb[near]
                        continue
                    near = (a < 7)[:, 0]
                if bool(near.any()):
                    v = _phi(a[near] + x[near])
                    e[near] = e[near] * v if sg > 0 else e[near] - torch.exp(g[near]) * inb[near] * v
            z.append(0.5 * torch.einsum("jnk,nk->jn", Ap[:, p], (e * ok[p]).to(C64)))
        cell, comp, Z = [parts[0]], [parts[1]], [torch.cat(z, 1) if z else torch.zeros(J, 0, dtype=C64, device=dev)]
        for kind, v, a, _, width in self._recorded(i, R, k, on, up, end, again, sh, J, d):
            s, zz = self._filtered(v, a, max(a - int(4.5 * float(self.st.max())), first) if self.every else first, min(a + width, self.T))
            if self.every:                                                                # [J x bands, cells]
                zz = zz.reshape(J, sm.NB, -1)
                q, b = torch.nonzero((w[:, None, None] * (zz.real ** 2 + zz.imag ** 2)).sum(0) > self.eta[s], as_tuple=True)
                cell.append(s[b]), comp.append(P + kind * sm.NB + q), Z.append(zz[:, q, b])
                continue
            zz = zz.expand(J, -1)
            big = (w[:, None] * (zz.real ** 2 + zz.imag ** 2)).sum(0) > self.eta[s]
            cell.append(s[big]), comp.append(torch.full((int(big.sum()),), P + kind, device=dev)), Z.append(zz[:, big])
        # what the gains need
        lay = np.zeros((P + 1, len(tab.knots)))
        turn, mean = np.zeros((P, len(tab.knots))), np.zeros((P + 1, len(tab.knots)))
        if damped:                                                                        # a release between two holds may be two curves' sounds added, each with its share
            v = np.stack([sum(wt * tab.law[p0:p0 + P, q].cpu().numpy().astype(complex) for q, wt in lw) for _, lw in R[0][14]])
            sh_ = np.array([s for s, _ in R[0][14]])[:, None, None] * np.exp(v)
            lay[:P] = np.log(np.abs(sh_.sum(0)) + 1e-30)
            turn = np.unwrap(np.angle(sh_.sum(0)), axis=1)
            mean[:P] = (v.real * np.abs(sh_)).sum(0) / (np.abs(sh_).sum(0) + 1e-30) if len(v) > 1 else lay[:P]      # what a damper factor multiplies
        if damped:
            lay[P] = kd.damper.mean if kd.damper.lh is None else sum(wt * kd.damper.means[q] for q, wt in R[0][15])
        cell, comp, Z = torch.cat(cell), torch.cat(comp), torch.cat(Z, 1)
        if self.every:
            if damped:                                                                     # the release curve's turn of phase, today's
                q = torch.nonzero(comp < P)[:, 0]
                tn = T(turn, F32)
                u = ref(self.c_t[cell[q]])[0].to(F32)
                k_ = torch.clamp(torch.searchsorted(tab.kn, u, right=True) - 1, 0, len(tab.kn) - 2)
                a, b = tn[comp[q], k_], tn[comp[q], k_ + 1]
                a = a + (b - a) * torch.clamp((u - tab.kn[k_]) / (tab.kn[k_ + 1] - tab.kn[k_]), 0, 1)
                Z = Z.to(C64)
                Z[:, q] *= torch.polar(torch.ones_like(a), a)
            s, zz = self._filtered(*self.exact, first, last)
            left = torch.zeros(J, len(self.c_t), dtype=C64, device=dev)
            left[:, s] = zz
            nt = T(self._nodes(up, last, first, on), F64)                                 # the parts at their gains under today's law
            y = _curve(T(np.concatenate([lay[:P], lay[P:P + 1]]), F32)[None], tab.kn, ref(nt)[0].to(F32)[None, None].expand(1, P + 1, -1))[0]
            y = torch.cat([y[:P], y[P:].expand(sm.NB, -1), torch.zeros(sm.NB, len(nt), device=dev)])
            e = torch.clamp(torch.searchsorted(nt, self.c_t[cell].double(), right=True) - 1, 0, len(nt) - 2)
            fr = torch.clamp((self.c_t[cell] - nt[e]) / (nt[e + 1] - nt[e]), 0, 1).to(F32)
            g = torch.exp(y[comp, e] * (1 - fr) + y[comp, e + 1] * fr)
            left.index_add_(1, cell, -Z.to(C64) * g)
            if damped and on + end < self.T:
                v = (w[:, None] * (Z.real ** 2 + Z.imag ** 2)).sum(0) * g ** 2
                v = torch.where((self.c_t[cell] > on + end) & (g > 1e-6), v, 0.0)
                top = torch.zeros(len(self.c_t), device=dev).scatter_reduce_(0, cell, v, "amax")
                q = torch.nonzero((v > 0) & (v == top[cell]) & (v > (w[:, None] * (left.real ** 2 + left.imag ** 2)).sum(0)[cell]))[:, 0]      # if it is the larger
                Z = Z.to(C64)
                Z[:, q] += left[:, cell[q]] / g[q]
                left[:, cell[q]] = 0
            s = torch.nonzero((w[:, None] * (left.real ** 2 + left.imag ** 2)).sum(0) > self.eta)[:, 0]
            cell, comp, Z = torch.cat([cell, s]), torch.cat([comp, torch.full((len(s),), P + 2 * sm.NB, device=dev)]), torch.cat([Z.to(C64), left[:, s]], 1)
            del left, zz
        if not len(cell):
            return
        o = torch.argsort(cell, stable=True)
        cell, comp, Z = cell[o], comp[o], Z[:, o]
        uq, n = torch.unique_consecutive(cell, return_counts=True)
        begin = torch.cumsum(n, 0) - n
        node = self._nodes(up, last, first, on) if self.every else self._nodes(up, last)
        if self.every and getattr(self.whole, "has_grid", False):                        # (2026-12-12) spec_whole's context network: its grid's points are nodes
            from .spec_whole import GRID
            node = np.unique(np.concatenate([node, on + GRID * np.arange(max(-(-(first - on) // GRID), 0), (last - on) // GRID + 1)]))
        if self.whole is not None and "hammer" in self.whole.parts and first < int(self.whole.press[i]) < last:   # a step at the key's next press
            from .spec_whole import RAMP
            node = np.unique(np.concatenate([node, int(self.whole.press[i]) + np.array([0, RAMP // 2, RAMP])]))
        nt = T(node, F64)
        e = torch.clamp(torch.searchsorted(nt, self.c_t[uq].double(), right=True) - 1, 0, len(node) - 2)
        fr = torch.clamp((self.c_t[uq] - nt[e]) / (nt[e + 1] - nt[e]), 0, 1).to(F32)
        for m in torch.unique(n).tolist():
            ix = torch.nonzero(n == m)[:, 0]
            ia, ib = torch.triu_indices(m, m, device=dev)
            for s in ix.split(max(int(2e7 // (len(ia) * J)), 1)):
                h = begin[s][:, None] + torch.arange(m, device=dev)
                y = Z[:, h]
                M = torch.einsum("j,jcp->cp", w, (y[..., ia] * y[..., ib].conj()).real) * torch.where(ia == ib, 1.0, 2.0)
                out.setdefault(m, []).append((uq[s].int(), e[s].int(), fr[s], (comp[h] + self.nrow).int(), M))
        land = [on + t for t in again[1::2][:3]] + [1 << 40] * 3
        self.S.append(dict(si=i, P=P, row0=self.nrow, node=node, on=on, up=up, key=k, p0=p0, lay=lay, mean=mean, logp=torch.log(pw + 1e-300).cpu().numpy(), rate=rt.cpu().numpy(), press=c["press"][i],
                           land=land[:3], oa=on + end, lifted=float(on + end > up), Cref=ref(nt)[0].cpu().numpy(),
                           **(dict(beats=_beats(Ap, w, f, rt, (nt - on), ref(nt)[0], ok), tilt=(tab.tilt[m0:m0 + K][mi] * ok).cpu().numpy(), soft=sp.softens(tab, k, self.rows.S.vel[i], self.rows.S.soft[i])) if self.every else {})))
        self.nrow += P + self.extra
        self.isoff += [False] * (P + self.extra) if self.every else [False] * (P + 2) + [True] * (EXTRA - 2)

    def _recorded(self, i, R, k, on, up, end, again, sh, J, d):
        """The strike's recorded sounds: (which gain, the waveforms [J or 1, L], where they begin, the first sample that counts, how long they are with the longest filter's reach)."""
        tab, dev = self.tab, self.dev
        Mg = int(4.5 * float(self.st.max()))
        a0, L = on - sm.LEAD + sh, tab.L
        if a0 + L + Mg > (0 if self.every else up) and a0 < self.T:
            e = torch.as_tensor(np.stack([q[12] for q in R]), dtype=F32, device=dev)
            W0 = torch.stack([tab.st[k][int(q[11])] for q in R])
            if self.every:
                v = e[:, :, None] * W0
                if up - on < L - sm.LEAD + sh:
                    kn = torch.fft.irfft(torch.fft.rfft(v * tab.share[k][None, :, None], 2 * L) * tab.mask[k], 2 * L)[..., :L]
                    yield 0, (v - kn).reshape(-1, L), a0, up, L + Mg
                    v = kn
                yield 1, v.reshape(-1, L), a0, up, L + Mg
                return
            v = torch.einsum("sb,sbt->st", e, W0)
            if up - on < L - sm.LEAD + sh:
                kn = torch.einsum("sb,sbt->st", e * tab.share[k][None], W0)
                kn = torch.fft.irfft(torch.fft.rfft(kn, 2 * L) * tab.mask[k], 2 * L)[:, :L]
                yield 0, v - kn, a0, up, L + Mg
                yield 1, kn, a0, up, L + Mg
            else:
                yield 1, v, a0, up, L + Mg
        if R[0][16] >= 0 and not self.every:
            f = self.rows.off[R[0][16]].to(dev).float()[None]
            for q, t in enumerate([end, *again[1::2][:3]]):
                if on + t < self.T:
                    yield 2 + q, f, on + t, up, f.shape[1] + Mg

    def _filtered(self, v, a, t0, t1):
        """The waveforms v [m, L] laid from sample a on, gated to the window, at the sampled cells of [t0, t1): (which, values [m, cells])."""
        w, dev = self.rows, self.dev
        hm, Mg = self.eng.hmax, int(4.5 * float(self.st.max())) + 64
        s0 = (max(a, 0) - Mg) // hm * hm if a >= 0 else (a - Mg) // hm * hm
        n = sp.fa._nfft(int(v.shape[1] + 2 * Mg + 2 * hm), hm)
        y = torch.zeros(len(v), n, device=dev)
        y[:, a - s0:a - s0 + v.shape[1]] = v
        t = torch.arange(n, device=dev) + s0
        X = torch.fft.rfft(y * ((t >= 0) & (t < self.T)), n)
        s, z = [], []
        for q, (h, idx, Gf, *_) in enumerate(w._bank(n, None)):
            cell, row, t, tn = self.by[q]
            ix = slice(*np.searchsorted(tn, (t0, t1)))                                    # they lie by time
            if ix.stop <= ix.start:
                continue
            row, k = row[ix], torch.div(t[ix] - s0, h, rounding_mode="floor")
            ok, b0 = (k >= 0) & (k < n // h), _first(idx, Gf)[row]
            s.append(cell[ix])
            z.append(torch.cat([_unturn(sp.Window._out(X[j], idx, Gf, n // h)[:, row, torch.clamp(k, 0, n // h - 1)] * ok, b0[None], (k * h)[None], n) for j in sp._slices(len(v), idx)]))
        if not s:
            return torch.zeros(0, dtype=torch.int64, device=dev), torch.zeros(len(v), 0, dtype=C64, device=dev)
        s, z = torch.cat(s), torch.cat(z, 1)
        return s, z

    def _gain_tables(self):
        """The strikes together, those of like size, padded: [(tensors)], and where each row of gains begins in the flat table."""
        dev, T = self.dev, lambda x, t=torch.int64: torch.as_tensor(np.asarray(x), dtype=t, device=self.dev)
        tab, c = self.tab, self.rows.ctl
        self.B = []
        b = self.b = sp.Batch()                                                          # the law's inputs, as LawWindow._plan makes them for a batch
        b.ukey = np.unique([s["key"] for s in self.S])
        kp = [np.arange(tab.p0[k], tab.p0[k + 1]) for k in b.ukey]
        b.cp, b.ck = T(np.concatenate(kp)), T(np.concatenate([np.full(len(v), k) for k, v in zip(b.ukey, kp)]))
        first = dict(zip(b.ukey.tolist(), np.concatenate([[0], np.cumsum([len(v) for v in kp])])[:-1].tolist()))
        e0 = max(int(np.searchsorted(c["t"], min(s["up"] for s in self.S), side="right")) - 2, 0)
        v = c["v"][e0:]
        b.et = T(np.concatenate([[min(int(c["t"][e0]), min(s["up"] for s in self.S) - 10 * SR)], c["t"][e0 + 1:]]), F64)
        vi = np.clip(np.searchsorted(sd.KNOTS, v, side="right") - 1, 0, len(sd.KNOTS) - 2)
        b.vi, b.vw, b.v0 = T(vi), T(np.clip((v - sd.KNOTS[vi]) / (sd.KNOTS[vi + 1] - sd.KNOTS[vi]), 0, 1), F64), T(np.clip(v / 8.0, 0, 1), F64)
        b.down = T(np.concatenate([[True], np.diff(v) <= 0]), torch.bool)
        off = np.zeros(self.nrow, np.int64)
        S, at, i = sorted(self.S, key=lambda s: (int(math.ceil(math.log2(s["P"]))), len(s["node"]))), 0, 0
        while i < len(S):
            j, P, n = i, 0, 0
            X = self.extra
            while j < len(S) and (j - i + 1) * max(P, S[j]["P"]) * max(n, len(S[j]["node"])) <= 1.5e6 and S[j]["P"] <= 2 * max(S[i]["P"], 8):
                P, n, j = max(P, S[j]["P"]), max(n, len(S[j]["node"])), j + 1
            j = max(j, i + 1)
            P, n = max(s["P"] for s in S[i:j]), max(len(s["node"]) for s in S[i:j])
            m, km = j - i, max(s["rate"].shape[1] for s in S[i:j])
            g = sp.Batch()
            t, cr = np.zeros((m, n)), np.zeros((m, n))
            row, lay = np.zeros((m, P + 1), int), np.zeros((m, P + 1, len(tab.knots)))
            lp, rt = np.full((m, P, km), -700.0), np.zeros((m, P, km))
            for q, s in enumerate(S[i:j]):
                e, p = len(s["node"]), s["P"]
                t[q], cr[q] = np.pad(s["node"], (0, n - e), mode="edge"), np.pad(s["Cref"], (0, n - e), mode="edge")
                ref = len(b.cp) + int(np.searchsorted(b.ukey, s["key"]))
                row[q] = np.concatenate([first[s["key"]] + np.arange(p), np.full(P + 1 - p, ref)])
                lay[q, :p], lay[q, P] = s["lay"][:p], s["lay"][p]
                lp[q, :p, :s["logp"].shape[1]], rt[q, :p, :s["rate"].shape[1]] = s["logp"], s["rate"]
                r0 = at + q * (P + X) * n
                off[s["row0"]:s["row0"] + p] = r0 + np.arange(p) * n
                off[s["row0"] + p:s["row0"] + p + X] = r0 + (P + np.arange(X)) * n
            col = lambda k: np.stack([np.asarray(s[k]) for s in S[i:j]])
            g.t, g.cr, g.row, g.lay = T(t, F64), T(cr, F64), T(row), T(lay, F32)
            v_ = t - col("on")[:, None] - cr
            lp -= lp.max(2, keepdims=True)
            if not self.every:
                g.a = T(lp[..., None] - 2 * rt[..., None] * v_[:, None, None], F32)          # [m, P, km, n] each mode's log energy under today's damper
                g.a0 = torch.logsumexp(g.a, 2)
            g.rt = T(2 * rt, F32)
            if self.every:
                pi, tl, so, sb = np.full((m, P), tab.np), np.zeros((m, P, km)), np.zeros((m, P)), np.zeros((m, sm.NB))
                for q, s in enumerate(S[i:j]):
                    pi[q, :s["P"]], tl[q, :s["P"], :s["tilt"].shape[1]] = s["p0"] + np.arange(s["P"]), s["tilt"]
                    so[q, :s["P"]], sb[q] = s["soft"]
                me = np.zeros((m, P + 1, len(tab.knots)))
                for q, s in enumerate(S[i:j]):
                    me[q, :s["P"]] = s["mean"][:s["P"]]
                g.mean = T(me, F32)
                g.pi, g.ki, g.tl, g.so, g.sb = T(pi), T(col("key")), T(2 * tl, F32), T(so, F32), T(sb, F32)
                if self.whole is not None:
                    wh = self.whole
                    spi = np.full((m, P), wh.nsp)
                    for q, s in enumerate(S[i:j]):
                        spi[q, :s["P"]] = wh.sp_off[s["si"]] + np.arange(s["P"])
                    g.si, g.spi = T(col("si")), T(spi)
                    if getattr(wh, "has_grid", False):                                  # the context network: each row's grid (spec_whole.flows' rows), the nodes' cells
                        from .spec_whole import GRID
                        on_ = col("on").astype(np.int64)
                        kg = int(min(wh.KM, max(np.ceil((t.max(1) - on_) / GRID).max(), 0)))
                        lr = np.full((m, P), wh.nl)
                        for q, s in enumerate(S[i:j]):
                            lr[q, :s["P"]] = wh.lrow[wh.sp_off[s["si"]] + np.arange(s["P"])]
                        g.tk, g.lrow = T(on_[:, None] + GRID * np.arange(kg + 1)[None], F64), T(lr)
                        g.nk = T(np.clip(np.floor(np.maximum(t - on_[:, None], 0) / GRID), 0, kg).astype(np.int64))
                D = np.zeros((m, P, km, n), np.float32)
                for q, s in enumerate(S[i:j]):
                    v_ = s["beats"]
                    D[q, :v_.shape[0], :v_.shape[1]] = np.pad(v_, ((0, 0), (0, 0), (0, n - v_.shape[2])), mode="edge")
                g.D = T(D, F32)
                g.lp, g.v, g.on = T(lp, F32), T(np.maximum(t - col("on")[:, None], 0), F64), None
                a = g.lp[..., None] - T(2 * rt, F32)[..., None] * (g.v - g.cr).to(F32)[:, None, None]
                g.a0 = torch.logsumexp(a, 2)
                g.D -= torch.exp(a - g.a0[:, :, None]) * (g.D.sum(2, keepdim=True) > 0)           # over its share in the energies
                del a
                g.a = None
            g.up, g.press, g.land, g.oa, g.lifted = T(col("up")), T(col("press")), T(col("land")), T(col("oa")), T(col("lifted"), F64)
            g.size = m * (P + X) * n
            self.B.append(g)
            at += g.size
            i = j
        self.off, self.ng = T(off), at
        self.S = len(self.S)

    # ---------------------------------------------------------------- with the numbers
    def _gains(self, g, x, law):
        """[flat] the log gains of a group of strikes at their nodes."""
        c, ci, te = law
        P = g.row.shape[1] - 1
        nf = self.whole.flows(x) if self.every and getattr(self, "whole", None) is not None and hasattr(g, "tk") else None
        C, w = sd._clock(x, law, g.row, g.t if nf is None else torch.cat([g.t, g.tk], 1), g.up, g.press, g.land)
        if nf is not None:                                                                   # (2026-12-12) spec_whole's context network: the own time and the clock are its
            from .spec_whole import grid, at as net_at
            n, k1 = g.t.shape[1], g.tk.shape[1]
            Cg, C, w = C[:, :P, n:], C[..., :n], w[..., :n]
            PHI, PSI = (nf[q][:, :k1][g.lrow].reshape(-1, k1) for q in ("PHI", "PSI"))
            Cg = Cg.reshape(-1, k1)
            SE, CE, sk = grid(PHI, PSI, Cg)
            L = torch.arange(len(PHI), device=self.dev).reshape(-1, P)
            own, Cp = net_at(L, g.nk, g.v[:, None] - C[:, :P], C[:, :P], SE, CE, PHI, PSI, sk, Cg)
            C = torch.cat([Cp, C[:, P:]], 1)
        else:
            own = g.v[:, None] - C[:, :P] if self.every else None
        kn = self.tab.kn
        y = _curve(g.lay, kn, (C + w).to(F32))
        if x["travel"].requires_grad or float(x["travel"]) != 0:
            y = y - _curve(g.lay, kn, w.to(F32))
        if self.every:
            f = lambda q: torch.cat([x[q], x[q].new_zeros(1)])[g.pi].to(F32)
            sft, att = x["sft"][g.ki].to(F32)[:, None], x["att"][g.ki].to(F32)
            a = g.lp[..., None] + (g.tl * f("shp")[..., None])[..., None] - (g.rt * torch.exp(f("dec"))[..., None])[..., None] * own.to(F32)[:, :, None]
            d = (g.tl * f("shp")[..., None])[..., None] - g.rt[..., None] * (torch.exp(f("dec"))[..., None, None] * own.to(F32)[:, :, None] - (g.v - g.cr).to(F32)[:, None, None])
            part = y[:, :P] + (_curve(g.mean, kn, (C + w).to(F32)) - _curve(g.mean, kn, w.to(F32)))[:, :P] * torch.expm1(f("dmp"))[..., None] + 0.5 * (torch.logsumexp(a, 2) - g.a0 + torch.tanh((g.D * d).sum(2))) + (0.5 * f("lvl") + 0.5 * sft * g.so)[..., None]
            at = (att + 0.5 * sft * g.sb)[..., None]
            wh = self.whole
            if wh is not None and wh.on_spl(x):
                part = part + 0.5 * wh.spl(x)[g.spi].to(F32)[..., None]
            o = torch.cat([part, y[:, P:] + at, at.expand(-1, -1, g.t.shape[1]), torch.zeros_like(y[:, P:])], 1)
            h = wh.hammer(x) if wh is not None else None
            if h is not None and (h[1].requires_grad or bool((h[1] != 0).any())):
                from .spec_whole import ramp
                o = o + (0.5 * h[1][g.si][:, None] * ramp(g.t - h[0][g.si][:, None].double())).to(F32)[:, None, :]
            return o.reshape(-1)
        dC = (C[:, :P] - g.cr[:, None]).to(F32)
        own = 0.5 * (torch.logsumexp(g.a + g.rt[..., None] * dC[:, :, None], 2) - g.a0)
        G, later, ex = x["rel"]
        at = lambda when: torch.log(torch.clamp(c[g.row[:, -1:].expand(-1, when.shape[1]), torch.clamp(torch.searchsorted(te.detach(), when.to(F64) + 0.05 * SR, right=True) - 1, min=0)], min=1e-12))
        o = (G * g.lifted + ex * at(g.oa[:, None])[:, 0])[:, None]
        l = torch.log(torch.clamp(later, min=1e-6)) + ex * at(torch.clamp(g.land, max=1 << 39))
        z = torch.cat([torch.zeros_like(o), o, l], 1).to(F32)[..., None].expand(-1, -1, g.t.shape[1])
        return torch.cat([y[:, :P] + own, y[:, P:], z], 1).reshape(-1)

    def table(self, x):
        law = sd.LawWindow._law(self, self.b, x)
        return torch.cat([self._gains(g, x, law) for g in self.B])

    def seen(self, x, u, fl):
        """{number: its information} (2026-12-11): the sum over the cells of their weight u times the square of what one unit of the number adds to the cell's log level, every strike for
        itself: the loss's curvature where the model is right, the cells taken as strangers. every=True only."""
        with torch.no_grad():
            L = self.table(x)
            E = self.k0 + self.k1 * self._pass(L) + (self._landings(x) if getattr(self, "O", None) is not None else 0) + fl
            W = torch.zeros(len(L), device=self.dev)
            for n, cell, node, fr, row, M in self.G:
                ia, ib = torch.triu_indices(n, n, device=self.dev)
                for a in range(0, len(cell), max(int(4e7 // M.shape[1]), 1)):
                    s = slice(a, a + max(int(4e7 // M.shape[1]), 1))
                    ix = self.off[row[s].long().reshape(-1)].reshape(-1, n) + node[s].long()[:, None]
                    f = fr[s][:, None]
                    g = torch.exp(L[ix] * (1 - f) + L[ix + 1] * f)
                    c = cell[s].long()
                    d = torch.zeros_like(g).index_add_(1, ib, g[:, ia] * M[s])
                    d = d.index_add_(1, ia, g[:, ib] * M[s]) * g * (self.k1[c] / E[c])[:, None]
                    d = d ** 2 * u[c].to(F32)[:, None]
                    W.index_add_(0, ix.reshape(-1), (d * (1 - f)).reshape(-1))
                    W.index_add_(0, ix.reshape(-1) + 1, (d * f).reshape(-1))
            o = {q: torch.zeros_like(x[q]) for q in KEYS}
            for q in KEYS:
                D = (self.table(x | {q: x[q] + 0.01}) - L) / 0.01                            # a gain has one number of each kind in it
                D, a = W * D ** 2, 0
                for g in self.B:
                    m, P, X = len(g.t), g.row.shape[1] - 1, self.extra
                    r = D[a:a + g.size].reshape(m, P + X, -1).sum(2).double()
                    a += g.size
                    if q == "att":
                        o[q].index_add_(0, g.ki, r[:, P:P + sm.NB] + r[:, P + sm.NB:P + 2 * sm.NB])
                    elif q == "sft":
                        o[q].index_add_(0, g.ki, r.sum(1))
                    else:
                        t = torch.zeros(self.tab.np + 1, dtype=F64, device=self.dev).index_add_(0, g.pi.reshape(-1), r[:, :P].reshape(-1))
                        o[q] += t[:-1]
        return o

    def _pass(self, L, G=None):
        """The level of every sampled cell by the log gains L [flat]; with G [cells] the gradient of sum(G x level) by L instead."""
        out = torch.zeros(self.ncell if G is None else len(L), device=self.dev)
        for n, cell, node, fr, row, M in self.G:
            ia, ib = torch.triu_indices(n, n, device=self.dev)
            per = max(int(4e7 // M.shape[1]), 1)
            for a in range(0, len(cell), per):
                s = slice(a, a + per)
                ix = self.off[row[s].long().reshape(-1)].reshape(-1, n) + node[s].long()[:, None]
                f = fr[s][:, None]
                g = torch.exp(L[ix] * (1 - f) + L[ix + 1] * f)
                c = cell[s].long()
                if G is None:
                    out.index_add_(0, c, (g[:, ia] * g[:, ib] * M[s]).sum(1))
                else:
                    d = torch.zeros_like(g)
                    d.index_add_(1, ib, g[:, ia] * M[s])
                    d.index_add_(1, ia, g[:, ib] * M[s])
                    d *= g * G[c][:, None]
                    out.index_add_(0, ix.reshape(-1), (d * (1 - f)).reshape(-1))
                    out.index_add_(0, ix.reshape(-1) + 1, (d * f).reshape(-1))
        return out

    def rest(self, E0, K0, fl, x=None):
        """Ties the products to the exact code at today's law: E0 [cells] its level, K0 what no law moves of it (fixed()), fl the floor; none has the floor in it. What is off there is a
        factor on the products (x: at these numbers instead of today's) (k1, held within 3 to 1; after together(), with the level of a LawWindow that has its switch on), not a term: a term would stay behind when a law takes the sound away."""
        x = x or sd.start(self.tab) | (keys(self.tab) if self.every else {})
        with torch.no_grad():
            if getattr(self, "O", None) is not None:
                E0 = E0 - self._landings(x)
            self.k0, self.k1 = K0, torch.clamp((E0 - K0 + fl) / (self._pass(self.table(x)) + fl), 1 / 3, 3.0)
        return self

    _law = sd.LawWindow._law

    def together(self, w, cells, E):
        """Adds what LawWindow.together is (w: the window's LawWindow): the release's sounds of all landings, each filtered once, complex, at the sampled cells, where they are heard (E: the level there)."""
        l = self.lands = sd.Lands(w)
        o = []
        if l.m:
            base, hop = (torch.as_tensor(np.asarray(v), device=self.dev) for v in (w.F.base, w.F.hop))
            fi = torch.searchsorted(base, cells, right=True) - 1
            ce = cells - base[fi]
            cnt = torch.bincount(fi, minlength=len(base)).cpu().numpy()
            at = np.concatenate([[0], np.cumsum(cnt)])
            for i, y, s0, n in l.each(w, torch.ones(l.m, device=self.dev), 16):
                X = torch.fft.rfft(y, n)
                for h, idx, Gf, bs, nc, _ in w._bank(n, None):
                    q = np.searchsorted(w.F.base, bs[:, 0].cpu().numpy())
                    ix = torch.cat([torch.arange(at[f], at[f + 1], device=self.dev) for f in q])
                    if not len(ix):
                        continue
                    row = torch.repeat_interleave(torch.arange(len(q), device=self.dev), torch.as_tensor(cnt[q], device=self.dev))
                    for c in sp._slices(len(y), idx):
                        Z = w._out(X[c], idx, Gf, n // h)
                        k = ce[ix][None] - torch.div(s0[c], h, rounding_mode="floor")[:, None]
                        ok = (k >= 0) & (k < n // h)
                        v = torch.gather(Z.reshape(len(Z), -1), 1, row[None] * (n // h) + torch.clamp(k, 0, n // h - 1)) * ok
                        v = _unturn(v, _first(idx, Gf)[row][None], k * h, n)
                        a, b = torch.nonzero(v.real ** 2 + v.imag ** 2 > 0.01 * SHARE * E[ix][None], as_tuple=True)
                        o.append((ix[b].int(), i[c][a].int(), v[a, b]))
        self.O = [torch.cat(v) for v in zip(*o)] if o else None
        for n, _, _, _, row, M in self.G if o else ():                                  # they are in the sum now: out of the notes' products
            ia, ib = torch.triu_indices(n, n, device=self.dev)
            f = self.isoff[row.long()]
            M *= ~(f[:, ia] | f[:, ib])
        return self

    def _landings(self, x, G=None):
        """The level of the release's sounds of all landings added as waveforms, at the sampled cells; with G its gradient by the law's numbers."""
        cell, who, z = self.O[0].long(), self.O[1].long(), self.O[2]
        y = {q: x[q].detach().clone().requires_grad_(G is not None) for q in sd.LAW}
        with torch.set_grad_enabled(G is not None):
            a = self.lands.gains(self, y)
        g = a.detach().to(F32)[who]
        S = torch.zeros(self.ncell, dtype=C64, device=self.dev).index_add_(0, cell, z * g)
        if G is None:
            return S.real ** 2 + S.imag ** 2
        d = 2 * G.to(F32)[cell] * (z * S[cell].conj()).real
        a.backward(torch.zeros_like(a).index_add_(0, who, d.double()))
        return {q: (y[q].grad if y[q].grad is not None else torch.zeros_like(y[q])) for q in sd.LAW}

    def levels(self, x):
        with torch.no_grad():
            E = self.k0 + self.k1 * self._pass(self.table(x))
            E = E if getattr(self, "O", None) is None else E + self._landings(x)
            return E if getattr(self, "whole", None) is None else E + self.whole.levels(x, self.wcells).to(E.dtype)

    def backward(self, x, G, free=None):
        """The gradient of sum(G x level) by the law's numbers."""
        from .spec_whole import NUMBERS
        y = {q: x[q].detach().clone().requires_grad_(free is None or q in free) for q in sd.LAW + (KEYS if self.every else ()) + tuple(q for q in NUMBERS if q in x and getattr(self, "whole", None) is not None)}
        with torch.no_grad():
            L = self.table(x)
            d = self._pass(L, (G * self.k1).to(F32))
        law = sd.LawWindow._law(self, self.b, y)
        lv = [v.detach().requires_grad_(v.requires_grad) for v in law]
        a = 0
        for g in self.B:
            v_ = self._gains(g, y, lv)
            if v_.requires_grad:                        # nothing of the gains free (only the whole model's numbers): no gradient to pass
                v_.backward(d[a:a + g.size])
            a += g.size
        torch.autograd.backward([v for v, q in zip(law, lv) if v.requires_grad and q.grad is not None], [q.grad for v, q in zip(law, lv) if v.requires_grad and q.grad is not None])
        if getattr(self, "whole", None) is not None:
            self.whole.flush()
        o = {q: (v.grad if v.grad is not None else torch.zeros_like(v)) for q, v in y.items()}
        if getattr(self, "O", None) is not None and (free is None or set(free) & set(sd.LAW)):
            for q, v in self._landings(x, G).items():
                if free is None or q in free:
                    o[q] = o[q] + v
        if getattr(self, "whole", None) is not None:
            for q, v in self.whole.backward(x, G, self.wcells, free).items():
                if q in o and (free is None or q in free):
                    o[q] = o[q] + v.to(o[q].dtype)
        return o

    def cost(self, x, A, fl, wk, grad=True, free=None):
        """(sum of wk (r - log r - 1) over the sampled cells, its gradient); A, fl, wk [cells], wk with the cells' share in it."""
        E = self.levels(x) + fl
        r = A / E
        l = float((wk.double() * (r.double() - torch.log(r.double()) - 1)).sum())
        return l, (self.backward(x, wk * (1 - r) / E, free) if grad else None)

    def to(self, dev, tab=None):
        """Its tensors on dev, in place, with the tables there."""
        for k, v in vars(self).items():
            if k == "whole" and v is not None:
                v.to(dev)
            elif k == "lands":
                for a, b in vars(v).items():
                    setattr(v, a, sp.move(b, dev))
            elif k not in ("tab", "dev"):
                setattr(self, k, sp.move(v, dev))
        self.tab, self.dev = tab, torch.device(dev)
        return self

    def size(self):
        """(products, parts, strike-cells, gains) and bytes."""
        ten = lambda o: [o] if torch.is_tensor(o) else [t for v in (vars(o).values() if isinstance(o, sp.Batch) else o if isinstance(o, (list, tuple)) else []) for t in ten(v)]
        return (sum(g[5].numel() for g in self.G), sum(g[4].numel() for g in self.G), sum(len(g[1]) for g in self.G), self.ng), sum(t.numel() * t.element_size() for t in ten([self.G, self.B, self.b, self.off, self.k0, self.k1]))


def _curve(L, kn, u):
    """spec_damper._curve's size: the curves L [m, K, knots] at u [m, K, n]."""
    q = torch.clamp(torch.searchsorted(kn, u.detach().contiguous(), right=True) - 1, 0, len(kn) - 2)
    a, b = torch.gather(L, 2, q), torch.gather(L, 2, q + 1)
    return a + (b - a) * torch.clamp((u - kn[q]) / (kn[q + 1] - kn[q]), 0, 1) - 10.0 * torch.clamp((u - kn[-1]) / sd.GONE, 0, 1)


def fixed(w, x):
    """[ntot] the exact level of what the law cannot move: every strike before its key-up, keys without a damper (a spec_damper.LawWindow w, its numbers x)."""
    acc = torch.zeros(w.ntot + 1, device=w.dev)
    with torch.no_grad():
        for b in w.batches:
            for n, s0, y, wt, high, q in w._tiers(b, w.waves(b, x)):
                X, up = torch.fft.rfft(y, n), b.lup if q is None else b.lup[q.rows]
                for h, idx, G, base, nc, _ in w._bank(n, high):
                    for c in sp._slices(len(y), idx):
                        t = (torch.div(s0[c], h, rounding_mode="floor")[:, None] + torch.arange(n // h, device=w.dev)[None]) * h
                        lev = torch.view_as_real(w._out(X[c], idx, G, n // h)).square().sum(-1) * (wt[c][:, None] * (t < up[c][:, None]))[:, None]
                        acc.index_add_(0, w._cells(n, s0[c], h, base, nc).reshape(-1), lev.reshape(-1))
    return acc[:w.ntot]

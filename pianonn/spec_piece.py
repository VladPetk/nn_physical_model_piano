"""Windows of music under the loudness model, every key together (2026-12-11): the levels of spec_fast.expected_flat for strikes made of members
(spec_model.repeat) and their gradient, fast enough to be called many times.

spec_fast makes a key's strikes one key after another and prepares each strike anew (its members' attacks, 8 MB a strike). Here
  * Tables holds what belongs to the keys, once: modes, release curves, every fitted take's attack;
  * Window holds what belongs to a window's strikes: each member's amplitudes, which attack it takes and at what gain, the frames and the batches.
    No trained number is in either, so both are made once and kept;
  * levels(), backward() make the waveforms of all keys in large batches and filter them.
The waveform is spec_model's definition (_wave_law, release_start, off), to rounding: before the key-up and wherever the damper is off the string a
mode is one exponential; while it is on, one exponential per stretch between two knots of the release curve, written per block of DB samples as a
series in (slope x time) of NT terms. Strikes.again (the damper leaving the string again) is in it; spec_fast has it not.

The numbers (flat over the keys of the Tables): lvl, dec, dmp, shp [partials], att [keys, NB] (spec_model.Params' of the same names). Tuning, the
strikes' times and numbers per strike are not among them.
"""
import math

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from . import spec_fast as fa, spec_model as sm

SR = sm.SR
F32, F64, C64, C128 = fa.F32, fa.F64, fa.C64, fa.C128
TWO_PI = 2 * math.pi
FB = 512                     # samples of one block of a free stretch
DB, DL, LATE, NT = 60, 240, 4080, 7    # samples of one block of a damped stretch, of one from LATE samples of the damper's time on (every knot lies on a
                             # block's first sample in both), terms of its series
FRAMES = (196608, 393216, 786432, 1048576)
AUDIBLE = 1e-3               # a partial is carried until it gives under this share of the noise floor in every filter (and no longer than the model's 90 dB)
QUIET = -74.0                # dBFS: that floor
HIGH_REACH = 0.2             # s: filters that reach no further around a cell than this get frames of their own, as long as anything sounds in them
SLICE = 3e7                  # complex numbers (240 MB) one filter step may hold
CHUNK = 64                   # members at least in a chunk of such frames
FADE = 1024                  # samples over which a waveform is faded out where such a frame ends before it
NAMES = ("lvl", "dec", "dmp", "shp", "att")


def zeros(tab):
    """The numbers at the scaffold's values."""
    z = lambda *n: torch.zeros(*n, dtype=F64, device=tab.dev)
    return dict(lvl=z(tab.np), dec=z(tab.np), dmp=z(tab.np), shp=z(tab.np), att=z(len(tab.keys), sm.NB))


class Tables:
    """What belongs to the keys. kd_: key -> its KeyData with the members chosen (use_repeat)."""

    def __init__(self, keys, kd_, dev):
        self.keys, self.dev = [int(k) for k in sorted(set(keys))], dev
        self.kd = [kd_(k) for k in self.keys]
        self.at = {k: i for i, k in enumerate(self.keys)}
        self.K, self.P = np.array([len(d.f) for d in self.kd]), np.array([len(d.clusters) for d in self.kd])
        self.m0, self.p0 = (np.concatenate([[0], np.cumsum(x)]) for x in (self.K, self.P))
        self.np = int(self.p0[-1])
        T = lambda x, t=F64: torch.as_tensor(np.asarray(x), dtype=t, device=dev)
        self.f, self.rate = T(np.concatenate([d.f for d in self.kd])), T(np.concatenate([d.rate for d in self.kd]))
        self.tilt = T(np.concatenate([sm.tilt(d) for d in self.kd]))
        self.part = T(np.concatenate([self.p0[i] + np.array([d.clusters.index(c) for c in d.cl]) for i, d in enumerate(self.kd)]), torch.int64)      # each mode's partial
        self.knots = next(d.damper.knots for d in self.kd)
        assert all(np.array_equal(d.damper.knots, self.knots) for d in self.kd) and not np.any(self.knots % DB) and not np.any(self.knots[self.knots >= LATE] % DL)
        nk = len(self.knots)
        self.kn = T(self.knots, F32)
        law = np.zeros((self.np, 7, nk), complex)
        mean = np.zeros((len(self.kd), 7, nk))
        for i, d in enumerate(self.kd):
            q = d.damper
            if q.law is not None:
                x = q.law if q.lh is None else q.law + 1j * q.turn
                law[self.p0[i]:self.p0[i + 1], :len(x)] = np.moveaxis(x, 0, 1)
                y = q.mean[None] if q.lh is None else q.means
                mean[i, :len(y)] = y
        self.law, self.mean = T(law, C64), T(mean)
        self.share = T(np.stack([d.damper.share for d in self.kd]), F32)
        self.L = self.kd[0].rep.L
        mask = []
        for d in self.kd:
            d.damper.knock(np.zeros((1, self.L)))
            mask.append(d.damper._mask[2 * self.L])
        self.mask = T(np.stack(mask), F32)
        self.st = []
        for d in self.kd:
            self.st.append(T(d.rep.starts(), F32))
        self.power = T(np.concatenate([(lambda p: p / p.sum())(np.exp(np.log(d.rep.p).mean(0))) for d in self.kd]))      # each partial's share of its key's
        self.part_np = self.part.cpu().numpy()
        self.damped = np.array([d.damper.law is not None for d in self.kd])
        self.lh = np.array([d.damper.lh is not None for d in self.kd])

    def flat(self, P):
        """spec_model.Params -> the numbers, flat."""
        z = zeros(self)
        for i, k in enumerate(self.keys):
            for q in NAMES:
                v = getattr(P, q).get(k)
                if v is not None:
                    z[q][i if q == "att" else slice(int(self.p0[i]), int(self.p0[i + 1]))] = v.detach()
        return z

    def params(self, x):
        """The numbers -> spec_model.Params."""
        P = sm.Params(self.keys, self.dev)
        for i, k in enumerate(self.keys):
            for q in NAMES:
                getattr(P, q)[k] = x[q][i if q == "att" else slice(int(self.p0[i]), int(self.p0[i + 1]))].detach().clone()
        return P


def _refs(tab, memo, k, v, w):
    """A strike's members at this key, velocity, soft pedal (spec_model.repeat's rule)."""
    q = (int(k), float(v), float(w))
    if q not in memo:
        kd = tab.kd[tab.at[q[0]]]
        sn = kd.soft_numbers(v) if w > 0 else None
        a, ref, g, wt = kd.rep.refs(v, None if sn is None else [w * x for x in sn] + [w])
        if w > 0 and sn is None:
            lr = kd.soft_lr(v) * w
            a = a * np.exp(0.5 * lr)[[kd.clusters.index(c) for c in kd.cl]][None]
        memo[q] = a, ref, g, wt, kd.rep.mem.shape[0] * kd.rep.mem.shape[1], kd.rep.mem.shape[1]
    return memo[q]


def softens(tab, k, v, w):
    """(per partial, per band of the attack) what the soft pedal at w (0..1) adds to the log power of key k's (its place) strikes at velocity v: what _refs has put in."""
    sn = tab.kd[k].soft_numbers(v)
    return (w * tab.kd[k].soft_lr(v), np.zeros(sm.NB)) if sn is None else (w * sn[0], w * sn[2])


class Batch:
    pass


class Window:
    """One window's strikes S (as the MIDI has them: sm.Strikes, before spec_model.repeat). E: the engine (looks and grid). halved: of the two takes a
    velocity lends, one is a member, in turn. tight: the frames begin at the window where a strike began before it (spec_fast's begin at the strike) and come in
    few lengths (FRAMES): the calls to the card cost more than the samples."""

    def __init__(self, E, tab, S, F=None, halved=False, tight=True, mem=2.6e9, memo=None, audible=AUDIBLE, ctl=None):
        self.ctl = ctl                                                             # the pedal's messages and the keys' moves (spec_damper.LawWindow)
        self.audible = audible if tight else 0.0
        self.E, self.tab, self.S, self.dev, self.T = E, tab, S, E.dev, E.T
        self.F = F or fa.Filters(E)
        self.ntot = self.F.ntot
        dev, memo = self.dev, {} if memo is None else memo
        Mg, hm = int(max(l.reach for l in E.looks) * SR) + 64, E.hmax
        rows = []
        off = []
        self.high = _high(E)
        self.Hg = bool(self.audible and any(self.high))
        allg = [g for l in E.looks for g in l.groups]
        self.reach = {h: (int(5.5 * max(g["st"].max() for g, q in zip(allg, self.high) if q == h) * SR) + 64, max(g["hop"] for g, q in zip(allg, self.high) if q == h)) for h in (1, 2) if h in self.high}
        for i in range(len(S)):
            ki = tab.at[int(S.key[i])]
            kd = tab.kd[ki]
            h, d = kd.rep.times(S.vel[i])
            on = int(S.on[i]) + d
            live = S.end[i] < 1 << 39
            end = max(int(S.end[i]) - d, 0) if live else 1 << 30
            end = min(end, 1 << 30)
            again = tuple(max(int(t) - d, end) for t in S.after(i))
            again = tuple(t for t in again if on + t < self.T)
            cut = kd.life(0.85 * kd.rate.min(), end, again)
            Lo = kd.damper.wave.shape[1] if live else 0
            a, ref, g, wt, npl, nt = _refs(tab, memo, S.key[i], S.vel[i], S.soft[i])
            tm, tH = np.full(a.shape[1], 1 << 40), {}
            if self.audible:
                tm, tH = self._carried(kd, i, np.abs(a).max(0), on, d, end, again, cut)
                cut = min(cut, int(tm.max())) if ctl is None else int(tm.max())
            last = min(on + max(cut, tab.L + h - d, end + Lo if live else 0), self.T)
            if last <= 0 or on - sm.LEAD + h - d >= self.T:
                continue
            first = on - max(sm.LEAD - (h - d), sm.LEAD)
            s0 = ((max(first, 0) if tight else first) - Mg) // hm * hm
            n = fa._nfft(int(max(last + Mg - s0, hm)), hm)
            n = next((v for v in FRAMES if v >= n and v % hm == 0), n) if tight else n
            rest = max(tab.L + h - d, end + Lo if live else 0)
            if on + max(cut, rest) <= 0:
                continue
            use = np.arange(len(wt))
            if halved:
                use = np.array([q for q in use if q >= npl_members(ref, npl) or (q % nt) == ((q // nt + i) % nt)])
            w = wt[use].copy()
            if halved:
                w[ref[use] < npl] *= nt
            hold = end + d
            if tab.lh[ki]:
                laws, means = [(1.0, kd.damper.between(hold))], kd.damper.between(hold)
            elif tab.damped[ki]:
                laws, means = [(q, [(j, 1.0)]) for j, q in kd.damper.parts(end)], [(0, 1.0)]
            else:
                laws, means = [], [(0, 1.0)]
            oi = -1
            if live and on + end < self.T and on + end + Lo > 0:
                oi = len(off)
                off.append(np.asarray(kd.damper.off(hold, S.vel[i]), np.float32))
            for q, wq in zip(use, w):
                rows.append((n, int(tab.K[ki]), i, ki, s0, on, end, again, cut, h - d, a[q], int(ref[q]), g[q], wq, laws, means, oi, tm, {q: min(on + max(min(v, cut), rest), self.T) for q, v in tH.items()}))
        self.nm = len(rows)
        self.off = torch.as_tensor(np.stack(off), device=dev) if off else None
        cls = lambda k: next(c for c in (96, 256, 1024) if k <= c)
        rows.sort(key=lambda r: (r[0], cls(r[1]), r[18][2] - max(r[5], 0) if self.Hg else 0, r[2]))
        self.batches = []
        a = 0
        while a < len(rows):
            n, c = rows[a][0], cls(rows[a][1])
            per = max(1, int(mem / (40 * n)))
            b = a
            while b < len(rows) and b - a < per and rows[b][0] == n and cls(rows[b][1]) == c:
                b += 1
            self.batches.append(self._batch(rows[a:b], n))
            a = b

    def _carried(self, kd, i, a, on, d, end, again, cut):
        """How long strike i's modes and the high filters' share of it can be heard (_heard)."""
        return _heard(self, kd, a, on, cut, sm.dose(_taus(self, on, cut), end, again) if kd.damper.law is not None else None)

    def _batch(self, R, n):
        tab, dev, T = self.tab, self.dev, lambda x, t=torch.int64: torch.as_tensor(np.asarray(x), dtype=t, device=self.dev)
        b = Batch()
        b.n, b.m = n, len(R)
        col = lambda j: np.array([r[j] for r in R])
        b.si, b.ki = col(2), col(3)
        s0, on, end, cut, sh = col(4), col(5), col(6), col(8), col(9)
        b.K = K = int(col(1).max())
        idx, ok = np.zeros((b.m, K), int), np.zeros((b.m, K), bool)
        A = np.zeros((b.m, K), complex)
        for j, r in enumerate(R):
            idx[j, :r[1]], ok[j, :r[1]], A[j, :r[1]] = tab.m0[r[3]] + np.arange(r[1]), True, r[10]
        b.mode, b.A, b.kt = T(idx), T(A, C128), T(b.ki)
        b.w = T(col(13), F32)
        b.ukey, uinv = np.unique(b.ki, return_inverse=True)                        # the batch's keys: their tables of exponentials are shared
        ui, uo = np.zeros((len(b.ukey), K), int), np.zeros((len(b.ukey), K), bool)
        for j, k in enumerate(b.ukey):
            ui[j, :tab.K[k]], uo[j, :tab.K[k]] = tab.m0[k] + np.arange(tab.K[k]), True
        b.umode, b.uok, b.uinv = T(ui), T(uo, torch.bool), T(uinv)
        # the stretches: (member, first sample after the onset, samples, samples the damper has lain on it at its first, samples free then, law's share, laws)
        fr, da = [], []
        for j, r in enumerate(R):
            top = int(min(cut[j], self.T - on[j]))
            damped = len(r[14]) > 0
            e = int(end[j]) if damped else 1 << 30
            a0 = max(-int(on[j]), 0) // FB * FB
            if min(e + 1, top) > a0:
                fr.append((j, a0, min(e + 1, top) - a0, 0, a0, 1.0, None))
            turns = (e, *r[7], 1 << 40) if damped else ()
            u, free = 0, e
            for q in range(len(turns) - 1):
                t0, t1 = turns[q], min(turns[q + 1], top)
                if t1 < t0 or t0 >= top:
                    break
                on_ = q % 2 == 0                                                      # samples t0 + 1 .. t1 (the last one, top, is outside)
                ln = int(min(t1 + 1, top) - (t0 + 1))
                if ln > 0 and on[j] + t1 >= 0:
                    for share, lw in r[14]:
                        (da if on_ else fr).append((j, int(t0 + 1), ln, u + 1 if on_ else u, free if on_ else free + 1, share, lw))
                if on_:
                    u += t1 - t0
                else:
                    free += t1 - t0
        knots = tab.knots[-1]
        da = [(j, a, int(min(l, knots - u + 1)), u, f_, s, lw) for j, a, l, u, f_, s, lw in da if u <= knots]

        cutat = lambda p: [(p[0], p[1], min(LATE - p[3], p[2]), *p[3:])] * (p[3] < LATE) + [(p[0], p[1] + max(LATE - p[3], 0), p[2] - max(LATE - p[3], 0), max(p[3], LATE), *p[4:])] * (p[3] + p[2] > LATE)
        da = [v for p in da for v in cutat(p)]
        pack = lambda P, size: self._pack(P, size, R, s0, on)
        if self.ctl is not None:
            fr, da = self._plan(b, R, pack), []
        b.free, b.damp = pack(fr, FB), pack([p for p in da if p[3] < LATE], DB) + pack([p for p in da if p[3] >= LATE], DL)
        # the onset's rise, the start, the release's own sound
        b.rise = T(on - s0)
        b.start = T([(tab_i, r[11]) for tab_i, r in zip(b.ki, R)])
        b.sgain = T(np.stack([r[12] for r in R]), F32)
        a0 = on - sm.LEAD + sh
        sx = np.nonzero((a0 + tab.L > 0) & (a0 < self.T))[0]
        b.sx, b.sa = T(sx), T((a0 - s0)[sx])
        let = end if self.ctl is None else b.lup.cpu().numpy() - on                         # from when on the damper may act: the first landing; with a law the key-up
        rel = np.array([j for j, i in enumerate(sx) if let[i] < 1 << 29 and tab.damped[b.ki[i]] and let[i] < tab.L - sm.LEAD + sh[i]], int)
        b.rx = T(rel)
        if len(rel):
            _, first, inv = np.unique(b.si[sx[rel]], return_index=True, return_inverse=True)      # one a strike, its members share it
            b.rs = T(inv)
            one = sx[rel][first]
            b.one = T(one)
        if len(rel) and self.ctl is None:
            u = np.stack([sm.dose(np.arange(tab.L) - sm.LEAD + int(sh[i]), int(end[i]), R[i][7]) for i in one])
            g = np.zeros_like(u, dtype=float)
            for q, i in enumerate(one):
                d = tab.kd[b.ki[i]].damper
                m = d.mean if d.lh is None else sum(w * d.means[j] for j, w in R[i][15])
                g[q] = np.exp(np.interp(u[q], tab.knots, m))
            b.rg = T(g, F32)
        ox = np.array([j for j, r in enumerate(R) if r[16] >= 0], int)
        b.ox, b.oi, b.oa = T(ox), T(col(16)[ox]), T((on + end - s0)[ox])
        b.H = []                                                                   # the high filters' own frames, cut out of the others', members of like length together
        for h, (Mh, hh) in (self.reach.items() if self.Hg else ()):
            e = np.array([r[18][h] for r in R])
            h0 = ((np.maximum(on - sm.LEAD + np.minimum(sh, 0), 0) - Mh) // hh) * hh
            need = np.array([fa._nfft(int(v), hh) for v in np.maximum(e + FADE - h0, hh) + Mh + hh])
            o, left = np.argsort(-need, kind="stable"), len(R)
            c = 0
            while c < len(o):
                k = c + 1
                while k < len(o) and (need[o[k]] == need[o[c]] or k - c < CHUNK or len(o) - k < CHUNK // 2):
                    k += 1
                q = Batch()
                ix = np.sort(o[c:k])
                q.high, q.n, q.rows, q.s0, q.ho, q.he = h, int(need[o[c]]), T(ix), T(h0[ix]), T((h0 - s0)[ix]), T((e - h0)[ix])
                b.H.append(q)
                c = k
        b.s0, b.lo, b.hi = T(s0), T(np.maximum(-s0, 0)), T(self.T - s0)
        return b

    def _pack(self, P, size, R, s0, on, nt=NT):
        """Stretches P [(member, first sample after the onset, samples, the damper's clock there, samples free then, law's share, laws)] cut where half of their modes are gone, each piece with
        the modes that still sound; those of like length and number of modes together, each group under a bound on its memory."""
        o, damped = [], size != FB
        for j, a, l, u, f_, sh_, lw in P:
            tm, cur, stop = R[j][17], a, a + l
            while cur < stop:
                alive = np.nonzero(tm > cur)[0]
                if not len(alive):
                    break
                nxt = int(min(stop, max(np.sort(tm[alive])[(len(alive) - 1) // 2], cur + 8 * size))) if len(alive) > 8 else stop
                nxt = int(min(nxt, max(tm[alive].max(), cur + 1)))
                if self.ctl is not None and damped:
                    v = (u + cur - a) % size
                    nxt = int(min(stop, cur - v + -(-(nxt - cur + v) // size) * size))       # the law's blocks go on where they were
                o.append((j, cur, nxt - cur, u + cur - a if damped else u, f_ if damped else f_ + cur - a, sh_, lw, alive))
                cur = nxt
        P = sorted(o, key=lambda p: (int(math.ceil(math.log2(max(len(p[7]), 16)))), p[2]))
        out, i = [], 0
        while i < len(P):
            k = i
            while k < len(P) and len(P[k][7]) <= 2 * max(len(P[i][7]), 16) and (k - i + 1) * len(P[k][7]) * max((P[k][2] + P[k][3] % size) // size + 2, size) * (nt if damped else 1) <= 4e7 \
                    and (k == i or P[k][2] <= 8 * P[i][2] + 64 * size):
                k += 1
            out.append(self._stretch(P[i:max(k, i + 1)], size, s0, on))
            i = max(k, i + 1)
        return out

    def _stretch(self, P, size, s0, on):
        T = lambda x, t=torch.int64: torch.as_tensor(np.asarray(x), dtype=t, device=self.dev)
        q = Batch()
        j, a, ln, u, fr, sh = (np.array([p[x] for p in P]) for x in range(6))
        mi, mk = np.zeros((len(P), max(len(p[7]) for p in P)), int), np.zeros((len(P), max(len(p[7]) for p in P)), np.float32)
        for i, p in enumerate(P):
            mi[i, :len(p[7])], mk[i, :len(p[7])] = p[7], 1.0
        q.mi, q.mk = T(mi), T(mk, F32)
        q.j, q.share = T(j), T(sh, F32)
        q.law = [p[6] for p in P]
        q.lj = q.lw = None
        if P[0][6] is not None or any(p[6] is not None for p in P):
            lj, lw = np.zeros((len(P), 2), int), np.zeros((len(P), 2))
            for i, p in enumerate(P):
                for c, (h, w) in enumerate(p[6] or []):
                    lj[i, c], lw[i, c] = h, w
            q.lj, q.lw = T(lj), T(lw, F32)
        q.size = size
        q.lead = lead = u % size if size != FB else np.zeros(len(P), int)             # the blocks of a damped stretch lie on the curve's clock
        q.nb = int(np.max((lead + ln - 1) // size + 1))
        bl = np.arange(q.nb) * size
        q.t = T((a - lead)[:, None] + bl[None], F64)                                # samples after the onset at each block's first
        q.u = T((u - lead)[:, None] + bl[None], F32) if size != FB else T(u, F32)
        q.f = T(fr, F32)
        q.a, q.ln, q.off = T(a), T(ln), T(on[j] + a - lead - s0[j])
        q.lo, q.hi = T(lead)[:, None], T(lead + ln)[:, None]
        return q

    # ---------------------------------------------------------------- the waveforms
    def waves(self, b, x):
        """[m, n] the members' waveforms on the batch's frames, with the numbers x (leaves when a gradient is wanted)."""
        tab, dev = self.tab, self.dev
        part, up = tab.part[b.mode], tab.part[b.umode]
        om = TWO_PI * tab.f / SR
        A = b.A * torch.exp(0.5 * x["lvl"][part] + x["shp"][part] * tab.tilt[b.mode])
        sft = self._soft(b) if "sft" in x else None                                    # (2026-12-11) the soft pedal's change of level times 1 + sft, per key
        if sft is not None:
            A = A * torch.exp(0.5 * x["sft"][b.kt][:, None] * sft[0])
        wh = getattr(self, "wparts", None)                                             # (2026-12-12) spec_whole: the per strike-partial parts
        nf = wh.flows(x) if wh is not None else None                                   # (2026-12-12) spec_whole's context network: its factors on the grid
        if wh is not None and (wh.on_spl(x) or nf is not None) and not hasattr(b, "spx"):
            b.spx = wh.sp_index(torch.as_tensor(b.si, device=dev), b.kt, part)
        if nf is not None and not hasattr(b, "lrow"):
            b.lrow = wh.lrow_t[b.spx]
        if wh is not None and wh.on_spl(x):
            A = A * torch.exp(0.5 * wh.spl(x)[b.spx])
        r = tab.rate * torch.exp(x["dec"][tab.part]) / SR
        A, rm, omm, dmp = A.to(C64), r[b.mode].to(F32), om[b.mode], x["dmp"].to(F32)          # single precision from here on but for the phases' arguments
        out = torch.zeros(b.m * b.n, device=dev)
        place = lambda o, j, at, v: o.index_add_(0, *_into(j, at, v, b.n, b.m))
        if b.free:
            t = torch.arange(FB, device=dev, dtype=F64)
            ph = torch.exp(torch.complex(-r[b.umode], om[b.umode])[..., None] * t).to(C64) * b.uok[..., None]
            for q in b.free:
                out = place(out, q.j, q.off, _go(_free, q, b.uinv, A, rm, omm, ph, tab.law, part, dmp, tab.kn, *((b.lrow, nf["PHI"], nf["PC"]) if nf is not None else ())))
        for size in (DB, DL):
            if not any(q.size == size for q in b.damp):
                continue
            t = torch.arange(size, device=dev, dtype=F64) - 0.5 * (size - 1)
            ph = torch.polar(torch.ones((), dtype=F64, device=dev), om[b.umode][..., None] * t) * b.uok[..., None]
            ph = torch.stack([ph * (t / (0.5 * size)) ** k / math.factorial(k) for k in range(NT)], 2).to(C64)                # [keys, K, NT, size]
            for q in b.damp:
                if q.size != size:
                    continue
                out = place(out, q.j, q.off, _go(_damp, q, b.uinv, A, rm, omm, ph, tab.law, part, dmp, tab.kn))
        law = None
        if self.ctl is not None:
            law = self._law(b, x)
            out = self._damped(b, x, law, out, place, A, rm, omm, om, part, dmp)
        c = torch.arange(sm.RISE_N, device=dev)
        at = b.rise[:, None] + c
        ok = (at >= 0) & (at < b.n)
        ramp = torch.ones(b.m, b.n, device=dev)
        ramp[torch.arange(b.m, device=dev)[:, None].expand_as(at)[ok], at[ok]] = (0.5 * (1 - torch.cos(math.pi * c / sm.RISE_N))).expand_as(at)[ok]
        out = (out.reshape(b.m, b.n) * ramp).reshape(-1)
        if len(b.sx):
            e = b.sgain * torch.exp(x["att"])[b.kt].to(F32)
            e = (e if sft is None else e * torch.exp(0.5 * x["sft"][b.kt][:, None] * sft[1]).to(F32))[b.sx]
            W0 = torch.stack([tab.st[int(k)][int(i)] for k, i in b.start[b.sx].tolist()])                                       # [s, NB, L]
            w = torch.einsum("sb,sbt->st", e, W0)
            if len(b.rx):
                k = b.kt[b.sx][b.rx]
                kn = torch.einsum("sb,sbt->st", e[b.rx] * tab.share[k], W0[b.rx])
                kn = torch.fft.irfft(torch.fft.rfft(kn, 2 * tab.L) * tab.mask[k], 2 * tab.L)[:, :tab.L]
                g = (b.rg if law is None else self._start_gain(b, x, law))[b.rs]
                w = w.index_copy(0, b.rx, w[b.rx] * g + kn * (1 - g))
            out = place(out, b.sx, b.sa, w)
        if len(b.ox) and law is None:
            out = place(out, b.ox, b.oa, self.off[b.oi])
        elif len(b.ox):
            out = self._release(b, x, law, out, place)
        t = torch.arange(b.n, device=dev)[None]
        res = out.reshape(b.m, b.n) * ((t >= b.lo[:, None]) & (t < b.hi[:, None]))
        h = wh.hammer(x) if wh is not None else None
        if h is not None and (h[1].requires_grad or bool((h[1] != 0).any())):                # a hammer on a sounding string: the old sound from the key's next press on
            si = torch.as_tensor(b.si, device=dev)
            at = h[0][si] - b.s0
            rows = torch.nonzero((at < b.n) & (h[1][si] != 0) | (at < b.n) & h[1].requires_grad)[:, 0]
            if len(rows):
                from .spec_whole import ramp
                fac = torch.exp(0.5 * h[1][si[rows]][:, None] * ramp((t - at[rows][:, None]).double())).to(res.dtype)
                res = res.index_copy(0, rows, res[rows] * fac)
        return res

    def _soft(self, b):
        """([m, K], [m, NB]) what the soft pedal adds to the log power of a batch's modes and of its attacks' bands at the strikes' own pedal; None: no strike of it has the pedal."""
        if not hasattr(b, "soft"):
            p, e = np.zeros(tuple(b.mode.shape)), np.zeros((b.m, sm.NB))
            for j, (i, k) in enumerate(zip(b.si, b.ki)):
                if self.S.soft[i] > 0:
                    q = softens(self.tab, k, self.S.vel[i], self.S.soft[i])
                    pt = self.tab.part_np[self.tab.m0[k]:self.tab.m0[k + 1]] - self.tab.p0[k]
                    p[j, :len(pt)], e[j] = q[0][pt], q[1]
            b.soft = (torch.as_tensor(p, device=self.dev), torch.as_tensor(e, device=self.dev)) if np.any(p) else None
        return b.soft

    # ---------------------------------------------------------------- the filters
    def _tiers(self, b, v):
        """Yields (frame length, first samples, waveforms, weights, which filter groups, the chunk): the batch's waveforms v [m, n] for all filters (None), or on the long frames for the
        low ones (0) and on frames of their own for the high ones (1, 2)."""
        yield b.n, b.s0, v, b.w, 0 if self.Hg else None, None
        for q in b.H:
            yield q.n, q.s0, self._crop(b, q, v)[0], b.w[q.rows], q.high, q

    def _crop(self, b, q, v):
        """(the waveforms on a chunk's frames, their places in v flat, the fade)."""
        t = torch.arange(q.n, device=self.dev)[None]
        ix = q.ho[:, None] + t
        g = 0.5 + 0.5 * torch.cos(math.pi * torch.clamp((t - q.he[:, None]).float() / FADE, 0, 1))
        g = g * ((ix >= 0) & (ix < b.n))
        ix = q.rows[:, None] * b.n + torch.clamp(ix, 0, b.n - 1)
        return v.reshape(-1)[ix] * g, ix, g

    def _bank(self, n, high):
        """The filters of one kind (None: all; 0, 1, 2: _high) on frames of n samples, those of one hop together whatever their look (their widths, and with them the bins they read, are alike):
        [(hop, bins [nf, S], values [nf, S], the filters' places [nf, 1], cells a filter has, _readers())]. Kept with the engine's own tables."""
        key = ("bank", n, high, id(self.F))
        if key not in self.E._cache:
            by, f0, i = {}, 0, -1
            for li, l in enumerate(self.E.looks):
                for gi, g in enumerate(l.groups):
                    i += 1
                    if high is None or self.high[i] == high:
                        by.setdefault(g["hop"], []).append((self.E._gidx(n, li, gi), np.arange(f0, f0 + len(g["ix"]))))
                        self.E._cache.pop((n, li, gi))                            # its copy is kept here
                    f0 += len(g["ix"])
            o = []
            for h, v in sorted(by.items()):
                S, M = max(q[0][3] for q in v), n // h
                S = S if S <= M else -(-S // M) * M                                 # whole turns of the cells' transform: folded without padding
                pad = lambda t: torch.nn.functional.pad(t, (0, S - t.shape[1]))
                f = np.concatenate([q[1] for q in v])
                idx, G = torch.cat([pad(q[0][0]) for q in v]), torch.cat([pad(q[0][1]) for q in v]) * (M / n)
                o.append((h, idx, G, torch.as_tensor(self.F.base[f], device=self.dev)[:, None], int(self.F.nc[f[0]]), _readers(idx, G)))
                o[-1] = (h, idx.int(), *o[-1][2:])
            self.E._cache[key] = o
        return self.E._cache[key]

    def _cells(self, n, s0, h, base, nc):
        """[m, nf, n / h] the cells' places in the flat vector (ntot: outside the clip)."""
        cell = torch.div(s0, h, rounding_mode="floor")[:, None] + torch.arange(n // h, device=self.dev)[None]
        cell = torch.where((cell >= 0) & (cell < nc), cell, 1 << 40)[:, None] + base[None]
        return torch.clamp(cell, max=self.ntot)

    @staticmethod
    def _out(X, idx, G, M):
        """[m, nf, M] the filters' outputs at the cells."""
        Z = X.index_select(1, idx.reshape(-1)).reshape(len(X), *idx.shape) * G
        if Z.shape[-1] > M:
            Z = Z.reshape(Z.shape[0], Z.shape[1], -1, M).sum(2)
        return torch.fft.ifft(Z, M, dim=-1)

    def _add(self, acc, b, v, rows=None):
        """The waveforms' levels added into acc [.., ntot + 1] (rows [m]: each member's row of acc)."""
        for n, s0, y, wt, high, q in self._tiers(b, v):
            X = torch.fft.rfft(y, n)
            for h, idx, G, base, nc, _ in self._bank(n, high):
                for c in _slices(len(y), idx):
                    ix = self._cells(n, s0[c], h, base, nc)
                    lev = torch.view_as_real(self._out(X[c], idx, G, n // h)).square().sum(-1) * wt[c][:, None, None]
                    if rows is not None:
                        ix = ix + ((rows if q is None else rows[q.rows])[c] * (self.ntot + 1))[:, None, None]
                    acc.reshape(-1).index_add_(0, ix.reshape(-1), lev.reshape(-1))

    def levels(self, x):
        """[ntot] the expected level of every cell, without the floor."""
        acc = torch.zeros(self.ntot + 1, device=self.dev)
        with torch.no_grad():
            for b in self.batches:
                self._add(acc, b, self.waves(b, x))
        return acc[:self.ntot]

    def loudest(self, x, rows=24):
        """(the level, the loudest strike's, which strike) per cell."""
        dev, ns = self.dev, len(self.S)
        tot, top = torch.zeros(self.ntot, device=dev), torch.zeros(self.ntot, device=dev)
        who = torch.zeros(self.ntot, dtype=torch.int64, device=dev)
        by = {}
        for b in self.batches:
            for s in set(b.si.tolist()):
                by.setdefault(int(s), []).append(b)
        left = {s: len(v) for s, v in by.items()}                                   # a strike's members may lie in two batches
        free, row, acc = list(range(rows + 4)), {}, torch.zeros(rows + 4, self.ntot + 1, device=dev)
        with torch.no_grad():
            for b in self.batches:
                v = self.waves(b, x)
                u = np.unique(b.si)
                for c in range(0, len(u), rows):
                    us = u[c:c + rows]
                    for s in us:
                        if int(s) not in row:
                            row[int(s)] = free.pop()
                    keep = np.isin(b.si, us)
                    was, b.w = b.w, b.w * torch.as_tensor(keep, device=dev)
                    self._add(acc, b, v, torch.as_tensor([row[int(s)] if q else 0 for s, q in zip(b.si, keep)], device=dev))
                    b.w = was
                    for s in us:
                        s = int(s)
                        left[s] -= 1
                        if not left[s]:
                            r = row.pop(s)
                            L = acc[r, :self.ntot]
                            tot += L
                            who = torch.where(L > top, s, who)
                            top = torch.maximum(top, L)
                            acc[r] = 0
                            free.append(r)
        return tot, top, who

    def backward(self, x, G, free=None):
        """The gradient of sum(G x level) by the numbers x (free: by these only), G [ntot]."""
        lv = {q: v.detach().clone().requires_grad_(free is None or q in free) for q, v in x.items()}
        Ge = torch.cat([G.to(F32), torch.zeros(1, device=self.dev)])
        for b in self.batches:
            with torch.enable_grad():
                v = self.waves(b, lv)
            with torch.no_grad():
                va = 0.0
                for n, s0, y, wt, high, q in self._tiers(b, v.detach()):
                    X = torch.fft.rfft(y, n)
                    Xa = torch.zeros_like(X)
                    for h, idx, Gf, base, nc, (lo, hi, src) in self._bank(n, high):
                        S, M_ = idx.shape[1], n // h
                        for c in _slices(len(y), idx):
                            Y = torch.fft.fft(self._out(X[c], idx, Gf, M_) * (Ge[self._cells(n, s0[c], h, base, nc)] * wt[c][:, None, None]), dim=-1)
                            if S > M_:
                                Y = Y.repeat(1, 1, S // M_)
                            U = torch.nn.functional.pad((Y[..., :S] * (Gf * (2.0 / M_))).reshape(len(Y), -1), (0, 1))
                            Xa[c, lo:hi] += U.index_select(1, src.reshape(-1)).reshape(len(Y), *src.shape).sum(1)
                    Xa[:, 1:(n + 1) // 2] *= 0.5
                    ya = torch.fft.irfft(Xa, n) * n
                    if high:
                        _, ix, g = self._crop(b, q, v.detach())
                        va.reshape(-1).index_add_(0, ix.reshape(-1), (ya * g).reshape(-1))
                    else:
                        va = ya
            v.backward(va.to(v.dtype))
            del v, X, Xa, va
        if getattr(self, "wparts", None) is not None:
            self.wparts.flush()
        return {q: (t.grad if t.grad is not None else torch.zeros_like(t)) for q, t in lv.items()}

    def cost(self, x, A, fl, wk, grad=True, free=None):
        """(the default loss, sum of wk (r - log r - 1), its gradient by the numbers)."""
        with torch.no_grad():
            E = torch.where(wk > 0, self.levels(x) + fl, torch.ones_like(fl))
            r = torch.where(wk > 0, A / E, torch.ones_like(E))
            l = float((wk.double() * (r.double() - torch.log(r.double()) - 1)).sum())
            G = wk * (1 - r) / E
        return l, (self.backward(x, G, free) if grad else None)

    def heaviest(self):
        """(a batch's likely peak in GB, the batch) of the heaviest batch: its frames, and the amplitudes and phases of its groups."""
        size = lambda b: (30 * b.n * b.m + max([40 * len(q.j) * q.mi.shape[1] * max(q.nb, q.size) * (1 if q.size == FB else NT) for q in b.free + b.damp + getattr(b, "law", [])] + [0]) * 2) / 2 ** 30
        return max(((size(b), i) for i, b in enumerate(self.batches)))

    def draw(self, x, rng):
        """One draw of the model [T] without noise: per strike one member, whole (spec_model.render_gpu's draw at the same generator)."""
        by = {}
        for a, b in enumerate(self.batches):
            for j, s in enumerate(b.si):
                by.setdefault(int(s), []).append((a, j))
        pick = {}
        for s in range(len(self.S)):
            if s in by:
                v = sorted(by[s])
                w = np.array([float(self.batches[a].w[j]) for a, j in v], float)
                a, j = v[int(rng.choice(len(w), p=w / w.sum()))]
                pick.setdefault(a, []).append(j)
            else:
                rng.random()                                                        # a strike over before the window takes its turn too
        y = torch.zeros(self.T, dtype=F64, device=self.dev)
        with torch.no_grad():
            for a, js in pick.items():
                b = self.batches[a]
                v = self.waves(b, x)
                for j in js:
                    s0 = int(b.s0[j])
                    lo, hi = max(-s0, 0), min(self.T - s0, b.n)
                    y[s0 + lo:s0 + hi] += v[j, lo:hi]
        return y


HOLD = 6e6                   # a group's amplitudes or phases, whichever are more: over this many it is made twice


def _go(f, q, uinv, A, *v, hold=HOLD):
    """f(q, uinv, A, *v); a large group is made again for the gradient instead of held."""
    big = len(q.j) * max(q.nb, q.size) * q.mi.shape[1] * (1 if q.size == FB else NT) > hold
    return checkpoint(f, q, uinv, A, *v, use_reentrant=True) if big and torch.is_grad_enabled() else f(q, uinv, A, *v)


def _pick(t, q):
    """t [members, K] at a group's members and modes, [r, K]. index_select: the gradient of t[..] sorts the places at every call."""
    return t.reshape(-1).index_select(0, (q.j[:, None] * t.shape[1] + q.mi).reshape(-1)).reshape(q.mi.shape)


def _inside(q):
    t = torch.arange(q.nb * q.size, device=q.lo.device)[None]
    return (t >= q.lo) & (t < q.hi)


def _spin(r, y):
    """r e^(iy). torch.polar(r, y)'s gradient divides by |r|: nan on the CPU for a sound that has died away."""
    return r * torch.polar(torch.ones_like(y), y)


def _turn(y):
    """A phase (double) within one turn, single."""
    return (y - TWO_PI * torch.round(y / TWO_PI)).to(F32)


def _laws(q, law, part, dmp):
    """[r, K, knots] complex: each stretch's curve by mode, dmp in it."""
    L = 0
    for c in range(2):
        L = L + q.lw[:, c, None, None] * law[part, q.lj[:, c, None]]
    return torch.complex(L.real * torch.exp(dmp).index_select(0, part.reshape(-1)).reshape(part.shape)[..., None], L.imag)


def _free(q, uinv, A, rm, omm, ph, law, part, dmp, knots, *net):
    """[r, samples] stretches with the damper off the string. net (spec_whole's context network): (each member's mode's row of the grid's factors [m, K], the factors PHI, their sum
    PC): the own time at each block's first sample is the network's, and within the block the decay runs at the block's mean factor, a series of `terms` terms in the change."""
    at = lambda t: _pick(t, q)
    sg = None
    if net:
        from .spec_whole import _eff, terms
        L = at(net[0])
        own = q.f[:, None].double() + (q.t - q.t[:, :1])
        e0, e1 = _eff(net[1], net[2], L, own), _eff(net[1], net[2], L, own + FB)
        a = -at(rm)[..., None] * e0.to(F32)                                                        # [r, K, nb]
        sg = (-0.5 * at(rm)[..., None].double() * (e1 - e0 - FB)).to(F32)                           # the decay's change over the block: sg (1 + tau), tau in [-1, 1)
        nterm = terms(float(sg.abs().max())) if sg.numel() else 1
        if nterm == 1:
            sg = None
        else:
            a = a + sg
    else:
        a = -at(rm)[..., None] * (q.f[:, None, None] + (q.t - q.t[:, :1]).to(F32)[:, None])           # [r, K, nb]
    y = _turn(at(omm)[..., None] * q.t[:, None])
    if q.lw is not None:
        g = _at(_laws(q, law, at(part), dmp), knots, q.u[:, None].expand(-1, 1))[0]               # the curve where it stands (0 before the first landing)
        a, y = a + g.real, y + g.imag
    Z = (at(A) * q.mk)[..., None] * _spin(q.share[:, None, None] * torch.exp(a), y)
    if sg is None:
        return torch.bmm(Z.transpose(1, 2), ph[uinv[q.j][:, None], q.mi]).real.reshape(len(q.j), -1) * _inside(q)
    P_ = ph[uinv[q.j][:, None], q.mi]
    tau = (torch.arange(FB, device=Z.device, dtype=F32) - 0.5 * FB) / (0.5 * FB)
    o, Zn = 0, Z
    for n in range(nterm):
        o = o + torch.bmm(Zn.transpose(1, 2), P_).real * tau ** n
        Zn = Zn * sg / (n + 1)
    return o.reshape(len(q.j), -1) * _inside(q)


def _damp(q, uinv, A, rm, omm, ph, law, part, dmp, knots):
    """[r, samples] stretches with the damper on it."""
    at = lambda t: _pick(t, q)
    lw, sl = _at(_laws(q, law, at(part), dmp), knots, q.u)
    mid = 0.5 * (q.size - 1)
    a = lw.real + sl.real * mid - (at(rm) * q.f[:, None])[..., None]
    y = lw.imag + sl.imag * mid + _turn(at(omm)[..., None] * (q.t[:, None] + mid))
    Z = (at(A) * q.mk)[..., None] * _spin(q.share[:, None, None] * torch.exp(a), y)
    s = sl * (0.5 * q.size)
    T = [Z]
    for _ in range(NT - 1):
        T.append(T[-1] * s)
    Z = torch.stack(T, 2)                                                                         # [r, K, NT, nb]
    return torch.bmm(Z.reshape(len(q.j), -1, q.nb).transpose(1, 2), ph[uinv[q.j][:, None], q.mi].reshape(len(q.j), -1, q.size)).real.reshape(len(q.j), -1) * _inside(q)


def _high(E):
    """Per filter group of the looks, in order: 0, or 1 (2 from 1.05 kHz on) if it may have short frames of its own: it reaches no further than HIGH_REACH, and its filters pass little at
    0 Hz, where they are cut and ring as 1 / t (the octave-wide ones do; from 700 Hz on that ringing lies under the floor they let through)."""
    o = []
    for l in E.looks:
        for g in l.groups:
            z = np.exp(-g["fc"] ** 2 / (2 * g["sf"] ** 2)) * (g["fc"] <= 4 * g["sf"])
            o.append((2 if g["fc"].min() > 1050 else 1) if 4.5 * g["st"].max() <= HIGH_REACH and (z.max() < 1e-3 or g["fc"].min() > 700) else 0)
    return o


def _limits(self, kd):
    """Per partial of a key the least level it must have to give `audible` of the floor in some filter: (of all filters, of the high ones 1, 2)."""
    if not hasattr(self, "_lim"):
        self._lim = {}
        self._flt = [(g["fc"], g["sf"], h) for (l, g), h in zip(((l, g) for l in self.E.looks for g in l.groups), self.high)]
    if kd.k not in self._lim:
        fp = np.array([kd.f[kd.cl == c].mean() for c in kd.clusters])
        o = np.full((3, len(fp)), np.inf)
        for fc, sf, h in self._flt:
            d = np.abs(fp[None] - fc[:, None])
            q = (10 ** (QUIET / 10) * sf * math.sqrt(math.pi) / SR)[:, None] * np.exp(np.minimum(d ** 2 / sf[:, None] ** 2, 600.0))
            q = np.where(d < 4 * sf[:, None] + 2.0, q, np.inf).min(0)
            o[0] = np.minimum(o[0], q)
            if h:
                o[h] = np.minimum(o[h], q)
        self._lim[kd.k] = o * self.audible
    return self._lim[kd.k]


def _taus(self, on, cut):
    return np.arange(max(-on, 0), max(min(cut, self.T - on), max(-on, 0)) + 600, 600)


def _heard(self, kd, a, on, cut, U):
    """(per mode the last sample after the onset at which its partial can be heard, the last at which anything can in the high filters 1, 2): the modes' sizes a added up, their decays 15 %
    slower; U: the damper's time on the string at _taus(), None without a damper."""
    step, tau = 600, _taus(self, on, cut)
    ci = np.array([kd.clusters.index(c) for c in kd.cl])
    amp = np.zeros((len(kd.clusters), len(tau)))
    np.add.at(amp, ci, a[:, None] * np.exp(-0.85 * kd.rate[:, None] * (tau - (0 if U is None else U))[None] / SR))
    if U is not None:
        amp *= np.stack([np.interp(U, kd.damper.knots, q) for q in np.exp(kd.damper.law.max(0))]) * (U < kd.damper.knots[-1])
    o = []
    for lim in _limits(self, kd):
        q = amp ** 2 / 4 > lim[:, None]
        o.append(np.where(q.any(1), tau[len(tau) - 1 - np.argmax(q[:, ::-1], 1)] + step, 0))
    return np.minimum(o[0], cut)[ci], {1: int(o[1].max()), 2: int(o[2].max())}


def move(o, dev):
    """The tensors inside o (lists, dicts, Batch, Tables, Window) on dev, in place; returns o."""
    if torch.is_tensor(o):
        return o.to(dev)
    if isinstance(o, (list, tuple)):
        return type(o)(move(v, dev) for v in o)
    if isinstance(o, dict):
        return {k: move(v, dev) for k, v in o.items()}
    if isinstance(o, (Batch, Tables, Window)):
        for k, v in vars(o).items():
            if k in ("E", "F", "kd", "tab", "S", "ctl"):
                continue
            setattr(o, k, torch.device(dev) if k == "dev" else move(v, dev))
    return o


def _slices(m, idx):
    """The rows of a batch in slices whose spectra under the filters idx hold at most SLICE numbers, so that no filter step asks for more memory than that, whatever the batch."""
    per = max(1, int(SLICE // idx.numel()))
    return [slice(c, c + per) for c in range(0, m, per)]


def _readers(idx, G):
    """The sum over a bank's filters of their bins back into the spectrum, as a read: (lo, hi, src [R, hi - lo]): the spectrum's bin lo + i takes the entries src[:, i] of the filters' bins laid
    flat (the place behind the last: nothing). Adding them by index instead took half of the gradient's filter time."""
    f = torch.nonzero(G.reshape(-1) != 0)[:, 0]
    b = idx.reshape(-1)[f]
    o = torch.argsort(b, stable=True)
    f, b = f[o], b[o]
    lo, hi = int(b[0]), int(b[-1]) + 1
    first = torch.searchsorted(b, torch.arange(lo, hi, device=b.device))
    rank = torch.arange(len(b), device=b.device) - first[b - lo]
    src = torch.full((int(rank.max()) + 1, hi - lo), idx.numel(), dtype=torch.int64, device=b.device)
    src[rank, b - lo] = f
    return lo, hi, src.int()


def npl_members(ref, npl):
    """How many of a strike's members are plain takes (the soft takes' stand behind them)."""
    return int((ref < npl).sum())


def _at(L, kn, u):
    """The curves L [r, K, knots] at u [r, nb] samples of the damper's time, and their slopes there: [r, K, nb] each (held after the last knot)."""
    q = torch.clamp(torch.searchsorted(kn, u.contiguous(), right=True) - 1, 0, len(kn) - 2)
    w = torch.clamp(u - kn[q], max=float(1 << 40))
    ix = q[:, None].expand(-1, L.shape[1], -1)
    a, b = torch.gather(L, 2, ix), torch.gather(L, 2, ix + 1)
    sl = (b - a) / (kn[q + 1] - kn[q])[:, None]
    return a + sl * torch.minimum(w, kn[q + 1] - kn[q])[:, None], sl


def _into(j, at, v, n, m):
    """index_add's arguments for rows v [r, L] laid from at [r] on into rows j of m frames of n, flat."""
    ix = at[:, None] + torch.arange(v.shape[1], device=v.device)
    ok = (ix >= 0) & (ix < n)
    return torch.where(ok, j[:, None] * n + ix, 0).reshape(-1), (v * ok).reshape(-1)

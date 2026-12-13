"""A damper with a position for the batched loudness model (spec_piece.Window; 2026-12-11): the pedal's value becomes how hard the damper lies on the string, every choice in it a number that starts
where the model is (the damper down under 64 with the key up, off at 64 and over).

With the key up, the damper's contact c (0 off, 1 as after a key-up with the pedal up) follows the pedal's messages. C(t), its sum over time since the key-up, is the damper's clock:
    a mode's own decay runs over the time without contact, t - C;  the release curve is read at C:  L(C + w) - L(w),  w = travel x min(t - keyup - C, u0).
The numbers (switches: a number not among `free` is held at its start):
    z [17]     the contact at the pedal values KNOTS, 1 / (1 + e^z), straight in z between them; 1 with the pedal up (the release curve is that contact's)
    tilt [7]   added to -z by the partial's frequency, at the octaves OCT: more contact for the upper partials or less (less its mean, which is z's); 0: alike
    key [keys] added to -z by the key; 0: one law for all keys
    delay [2]  s: how long after the pedal the damper follows on its way down (the pedal's value falling), up; not under 0
    travel     0: a light touch slows the whole release curve; 1: its first part, the damper's way to the string (u0 s), passes while the pedal holds it just over the string
    u0         s: the length of that way (nothing sees it while travel is 0)
    again      0: a damper that comes down a second time goes on at once where the curve stood; 1: its first u0 does nothing, as it has its way to go again
    struck     0: a key struck again leaves the damper on the old sound; 1: it lifts it while the key is down
    rel [3]    the release's own sound: log gain after a pedal's lift, size of it at every later landing (0: once only), exponent on the contact 50 ms after the landing
together (LawWindow's switch, off by default): the release's own sounds of all strikes added as waveforms, one known signal beside the notes: the level is the notes' without their release plus
that signal's. They are the same at every take and alike from key to key, so where many dampers land at once (a pedal's lift) they add in step; without it the model adds them as strangers,
eight notes and more to a quarter of the energy they have. Left out with it: how a note's release stands in phase to its own ringing (that turns with the hold's length).
one_lift (with together): a landing by the pedal sounds once, not once a note: the mean of the landing notes' release sounds, e^rel[0] its size at every landing (rel[1] is then without use).
Pianoteq's sound at a pedal's lift has one energy whichever note is held, and is not that key's release (runs/spec_music/runA2).
lag (a switch, off by default; 2026-12-11): in place of delay and travel one number, delay[0] (s): the damper is pushed up by the pedal at once and falls behind it on the way down, the gap
closing as exp(-t / lag) (_lagged); delay[1] and travel have no use then.
It looks at the pedal now and before only. The hold that picks the release curve stays the time to the first landing at 64, the release's own sound is laid at the landings at 64.
"""
import math

import numpy as np
import torch

from . import spec_model as sm, spec_piece as sp, stage2 as st2

SR, F32, F64, C64 = sp.SR, sp.F32, sp.F64, sp.C64
KNOTS = np.array([8, 16, 24, 32, 40, 48, 56, 63, 64, 72, 80, 88, 96, 104, 112, 120, 127], float)
OCT = np.array([125, 250, 500, 1000, 2000, 4000, 8000], float)
LAW = ("z", "tilt", "key", "delay", "travel", "u0", "again", "struck", "rel")
HOLD = sp.HOLD / 6           # the clock's steps are kept for the gradient too: a group is made again sooner than spec_piece's
SOFT_FIRST = 2400            # samples after the pedal's return read in short blocks (a contact that follows late)
GONE = 4800
LOW = ((8.0, 1.0), (64.0, 0.25))          # the least contact counted on when it is decided how long a note is carried: under these pedal values; none above


def start(tab, sharp=16.0):
    """The law's numbers at today's model. sharp: z under 64 and over it, -+; 16 is the step to a ten-millionth (and has no slope: a training starts from less)."""
    d = tab.dev
    f = lambda *v: torch.tensor(v, dtype=F64, device=d)
    return dict(z=torch.as_tensor(np.where(KNOTS < 64, -sharp, sharp), dtype=F64, device=d), tilt=torch.zeros(len(OCT), dtype=F64, device=d), key=torch.zeros(len(tab.keys), dtype=F64, device=d),
                delay=f(0.0, 0.0), travel=f(0.0), u0=f(0.045), again=f(0.0), struck=f(0.0), rel=f(0.0, 0.0, 0.0))


def controls(z, t0, S, T):
    """From a piece's MIDI z: the pedal's messages and each strike's key-up and its key's next presses, samples from the window's start t0 (s). S: the window's strikes."""
    n = np.asarray(z["notes"], float)
    s = lambda t: np.round((np.asarray(t, float) - t0) * SR).astype(np.int64)
    q = {(int(a[0]), int(round((a[1] - t0) * SR))): a for a in n[(n[:, 1] > t0 - 200) & (n[:, 1] < t0 + T / SR)]}
    t, v = s(z["sustain_t"]), np.asarray(z["sustain_v"], float)
    keep = t < T
    t, v = t[keep], v[keep]
    up, press = np.zeros(len(S), np.int64), np.full((len(S), 2, 2), 1 << 40, np.int64)
    for i in range(len(S)):
        a = q[int(S.key[i]), int(S.on[i])]
        up[i] = int(round((a[2] - a[1]) * SR))
        later = n[(n[:, 0] == a[0]) & (n[:, 1] > a[1] + 1e-4)][:2]
        for c, b in enumerate(later):
            press[i, c] = s(b[1]), s(b[2])
    return dict(t=np.concatenate([[-(1 << 24)], t]), v=np.concatenate([[0.0], v]), up=up, press=press)


def latch(z, t0, S, ctl):
    """(2026-12-12, a switch: call it after controls, before snap) the sostenuto's latch: a key down when the sostenuto goes down keeps its damper off until the sostenuto comes up.
    Moves ctl['up'] (the damper's key-up) and S.end (the landing at today's switch: the first time from the new key-up on with the sustain under 64) where it holds. Returns how many strikes."""
    st, sv = np.asarray(z.get("sostenuto_t", []), float), np.asarray(z.get("sostenuto_v", []), float)
    if not len(st):
        return 0
    s = np.round((st - t0) * SR).astype(np.int64)
    prev = np.concatenate([[0.0], sv[:-1]])
    downs, ups = s[(prev < 64) & (sv >= 64)], s[(prev >= 64) & (sv < 64)]
    pt, pv = ctl["t"], ctl["v"]
    n = 0
    for i in range(len(S)):
        on, up = int(S.on[i]), int(S.on[i] + ctl["up"][i])
        held = downs[(downs >= on) & (downs < up)]
        if not len(held):
            continue
        r = ups[ups > held[0]]
        u2 = int(r[0]) if len(r) else 1 << 40
        if u2 <= up:
            continue
        ctl["up"][i] = u2 - on
        if u2 >= 1 << 39:
            S.end[i] = 1 << 40
        else:
            j = max(int(np.searchsorted(pt, u2, side="right")) - 1, 0)
            e = u2 if pv[j] < 64 else next((int(t) for t, v in zip(pt[j + 1:], pv[j + 1:]) if v < 64), 1 << 40)
            S.end[i] = max(int(S.end[i]), e - on) if S.end[i] < 1 << 39 else S.end[i]
        n += 1
    return n


def snap(S, ctl):
    """The strikes with their landings and turns on the samples of the pedal's messages and the key-ups: from_midi rounds them from the note-on, one sample off in a third of them. In place; returns S."""
    t = ctl["t"]

    def near(a, up):
        j = np.clip(np.searchsorted(t, a), 1, len(t) - 1)
        c = min((t[j - 1], t[j], up), key=lambda v: abs(v - a))
        return int(c) if abs(c - a) <= 1 else int(a)
    for i in range(len(S)):
        on, up = int(S.on[i]), int(S.on[i] + ctl["up"][i])
        if S.end[i] < 1 << 39:
            S.end[i] = near(on + int(S.end[i]), up) - on
        if S.again is not None:
            S.again[i] = tuple(near(on + int(v), -(1 << 40)) - on for v in S.again[i])
    return S


def _lagged(b, lag):
    """A batch's messages with the damper behind the pedal: (times, the place among KNOTS, the share of the next one, the share of 8 reached). Between two messages the gap closes as
    exp(-t / lag): cut every 5 ms (from 0.1 s on every 20, to 0.5 s), each piece at the damper's height in its middle. The height's slope by the lag is carried along by hand."""
    if not hasattr(b, "pieces"):
        et, v0, vi, vw = b.et.cpu().numpy(), b.v0.cpu().numpy(), b.vi.cpu().numpy(), b.vw.cpu().numpy()
        v = np.where(v0 < 1, 8 * v0, KNOTS[vi] * (1 - vw) + KNOTS[vi + 1] * vw)
        cut = np.concatenate([np.arange(0, 2400, 120), np.arange(2400, 12001, 480)]).astype(float)
        gap = np.append(np.diff(et), 1e9)
        n = [int(np.searchsorted(cut, max(g, 1.0))) for g in gap]
        m = np.repeat(np.arange(len(et)), n)
        o = np.concatenate([cut[:q] for q in n])
        b.pieces = et, v, gap, m, o, np.append(o[1:], 0.0) * np.append(m[1:] == m[:-1], False)
    et, v, gap, m, o, nx = b.pieces
    T = max(float(lag), 2e-4) * SR
    P, d = np.zeros(len(v)), np.zeros(len(v))                                       # the height at each message, its slope by T
    e = np.exp(-np.minimum(gap / T, 700))
    for i in range(len(v) - 1):
        g = P[i] - v[i] if i else 0.0
        if g > 0:
            P[i + 1], d[i + 1] = v[i] + g * e[i], d[i] * e[i] + g * e[i] * gap[i] / T ** 2
        else:
            P[i + 1] = v[i]
    P[0] = v[0]
    end = np.where(nx > 0, nx, np.minimum(gap[m], o + 480))
    mid = 0.5 * (o + end)
    g, q = np.maximum(P[m] - v[m], 0), np.exp(-mid / T)
    dev = b.et.device
    f = lambda a, t=F64: torch.as_tensor(a, dtype=t, device=dev)
    h = v[m] + g * q
    s = (d[m] * q + g * q * mid / T ** 2) * (g > 0)
    p = f(h) + f(s) * SR * (lag - lag.detach())
    vi = np.clip(np.searchsorted(KNOTS, h, side="right") - 1, 0, len(KNOTS) - 2)
    return f(et[m] + o), f(vi, torch.int64), torch.clamp((p - f(KNOTS[vi])) / f(KNOTS[vi + 1] - KNOTS[vi]), 0, 1), torch.clamp(p / 8, 0, 1)


class LawWindow(sp.Window):
    """Window with ctl = controls(..): the numbers x are spec_piece's and the law's (start())."""

    together = False
    one_lift = False
    whole = False                                                                        # a draw has them where they fall, in the notes

    def draw(self, x, rng):
        """Window.draw; the release's sounds in it where they fall: each note's own (together: the same sum), or with one_lift one a landing."""
        self.whole = not self.one_lift
        try:
            y = super().draw(x, rng)
        finally:
            self.whole = False
        if self.one_lift:
            if not hasattr(self, "lands"):
                self.lands = Lands(self)
            if self.lands.m:
                v, s0, _ = self.lands.sum(self, self.lands.gains(self, x).detach())
                y = y + v[0, -int(s0):self.T - int(s0)].to(y.dtype)
        return y

    def levels(self, x):
        E = super().levels(x)
        E = E + self.landings(x) if self.together else E
        wh = getattr(self, "wparts", None)                                               # (2026-12-12) spec_whole: the ring and the other noises
        return E + wh.levels(x).to(E.dtype) if wh is not None else E

    def landings(self, x, G=None):
        """[ntot] the level of the release's sounds of all strikes added as waveforms. With G: the gradient of sum(G x that) by the law's numbers instead."""
        if not hasattr(self, "lands"):
            self.lands = Lands(self)
        l = self.lands
        y = {q: (v.detach().clone().requires_grad_(G is not None) if q in LAW else v) for q, v in x.items()}
        acc = torch.zeros(self.ntot + 1, device=self.dev)
        if not l.m:
            return acc[:-1] if G is None else {q: torch.zeros_like(y[q]) for q in LAW}
        with torch.set_grad_enabled(G is not None):
            v, s0, n = l.sum(self, l.gains(self, y))
        with torch.no_grad():
            if G is None:
                self._filter(v, n, s0, acc)
                return acc[:-1]
            va = self._filter(v.detach(), n, s0, None, torch.cat([G.to(F32), torch.zeros(1, device=self.dev)]))
        v.backward(va)
        return {q: (y[q].grad if y[q].grad is not None else torch.zeros_like(y[q])) for q in LAW}

    def _filter(self, y, n, s0, acc, Ge=None):
        """The levels of the waveforms y [m, n] added into acc; with Ge instead the gradient of sum(Ge x level) by y."""
        X = torch.fft.rfft(y, n)
        Xa = None if Ge is None else torch.zeros_like(X)
        for h, idx, Gf, base, nc, (lo, hi, src) in self._bank(n, None):
            S, M = idx.shape[1], n // h
            for c in sp._slices(len(y), idx):
                ix, Z = self._cells(n, s0[c], h, base, nc), self._out(X[c], idx, Gf, M)
                if Ge is None:
                    acc.index_add_(0, ix.reshape(-1), torch.view_as_real(Z).square().sum(-1).reshape(-1))
                else:
                    Y = torch.fft.fft(Z * Ge[ix], dim=-1)
                    Y = Y.repeat(1, 1, S // M) if S > M else Y
                    U = torch.nn.functional.pad((Y[..., :S] * (Gf * (2.0 / M))).reshape(len(Y), -1), (0, 1))
                    Xa[c, lo:hi] += U.index_select(1, src.reshape(-1)).reshape(len(Y), *src.shape).sum(1)
        if Xa is None:
            return None
        Xa[:, 1:(n + 1) // 2] *= 0.5
        return torch.fft.irfft(Xa, n) * n

    def backward(self, x, G, free=None):
        g = super().backward(x, G, free)
        if self.together:
            for q, v in self.landings(x, G).items():
                if free is None or q in free:
                    g[q] = g[q] + v
        wh = getattr(self, "wparts", None)
        if wh is not None:
            for q, v in wh.backward(x, G, None, free).items():
                if q in g and (free is None or q in free):
                    g[q] = g[q] + v.to(g[q].dtype)
        return g

    def _carried(self, kd, i, a, on, d, end, again, cut):
        if kd.damper.law is None:
            return sp._heard(self, kd, a, on, kd.life(0.85 * kd.rate.min(), 1 << 30), None)
        c, r = self.ctl, on + max(int(self.ctl["up"][i]) - d, 0)
        low = np.select([c["v"] < v for v, _ in LOW], [w for _, w in LOW], 0.0)
        ci = np.concatenate([[0.0], np.cumsum(low[:-1] * np.diff(c["t"]))])
        far = min(int(sm.LIFE_DB / 20 * math.log(10) / (0.85 * kd.rate.min() / SR)), 1 << 30)
        at = lambda t: np.interp(t, c["t"], ci) + np.maximum(t - c["t"][-1], 0) * low[-1]
        t = on + sp._taus(self, on, far)
        return sp._heard(self, kd, a, on, far, np.where(t > r, at(np.maximum(t, r)) - at(r), 0.0))

    def _plan(self, b, R, pack):
        """The stretches: before the key-up free (returned); from it on the law's (b.law), cut where the pedal passes 64, the first 4080 samples on the string and the first 2400 off it in short blocks."""
        T = lambda x, t=torch.int64: torch.as_tensor(np.asarray(x), dtype=t, device=self.dev)
        c, tab, fr, sh, lo = self.ctl, self.tab, [], [], []
        hold, land = np.zeros(len(R), np.int64), np.full((len(R), 3), 1 << 40, np.int64)
        for j, r in enumerate(R):
            on, top, i = r[5], int(min(r[8], self.T - r[5])), r[2]
            d = tab.kd[r[3]].rep.times(self.S.vel[i])[1]
            up = max(int(c["up"][i]) - d, 0) if len(r[14]) else 1 << 30
            hold[j] = on + min(up, 1 << 30)
            a0 = max(-int(on), 0) // sp.FB * sp.FB
            if min(up, top) > a0:                                                  # the key-up itself is the first sample of the law
                fr.append((j, a0, min(up, top) - a0, 0, a0, 1.0, None))
            if not len(r[14]):
                continue
            again = r[7]
            land[j, :min(3, len(again) // 2)] = [on + t for t in again[1::2][:3]]
            turns = [up, r[6], *[t for t in again if t < r[17].max()]]                 # off, on, off, .. as long as it is heard
            u = 0                                                                      # the clock at today's law: the blocks lie on it, so that the curve's knots lie on their edges at the start
            edge = [(t0, min(t1, top), q % 2 == 1) for q, (t0, t1) in enumerate(zip(turns, turns[1:] + [1 << 40]))]
            for t0, t1, on_ in edge:
                first = sp.LATE if on_ else SOFT_FIRST
                for x0, x1, o in ((t0, min(t0 + first, t1), sh), (t0 + first, t1, lo)):
                    if o is sh and not on_ and t0 == up:                               # held from the key-up on: nothing happens quickly
                        o = lo
                    size = sp.DB if o is sh else sp.DL
                    v = (u + int(x0 - t0)) % size if on_ else 0
                    x0 += max(int(max(-on - x0, 0)) // size * size - v, 0)            # nothing before the window
                    v = (u + int(x0 - t0)) % size if on_ else 0
                    if x1 > x0:
                        for share, lw in r[14]:
                            o.append((j, int(x0), int(x1 - x0), int(v), 0, share, lw))
                u += int(t1 - t0) if on_ else 0
        b.law = pack(sh, sp.DB) + pack(lo, sp.DL)
        for q in b.law:                                                                # a strike's members and curves share its clock: worked out once a stretch
            _, one, inv = np.unique(np.stack([b.si[q.j.cpu().numpy()], q.a.cpu().numpy()]), axis=1, return_index=True, return_inverse=True)
            q.one, q.inv = T(one), T(inv.reshape(-1))
        # the contact's rows: the batch's partials, then its keys (the attack's)
        kp = [np.arange(tab.p0[k], tab.p0[k + 1]) for k in b.ukey]
        b.cp, b.ck = T(np.concatenate(kp)), T(np.concatenate([np.full(len(v), k) for k, v in zip(b.ukey, kp)]))
        at = {int(p): q for q, p in enumerate(np.concatenate(kp))}
        mode = np.zeros((len(R), int(b.K)), int)
        for j, r in enumerate(R):
            p = tab.part_np[tab.m0[r[3]]:tab.m0[r[3] + 1]]
            mode[j, :len(p)] = [at[int(v)] for v in p]
        b.row, b.ref = T(mode), T(len(at) + np.searchsorted(b.ukey, np.array([r[3] for r in R])))
        b.lon, b.lup = T([r[5] for r in R]), T(hold)
        b.press, b.land = T(np.stack([c["press"][r[2]] for r in R])), T(land)
        e0 = max(int(np.searchsorted(c["t"], min(hold.min(), 1 << 29), side="right")) - 2, 0)
        v = c["v"][e0:]
        b.et = T(np.concatenate([[min(int(c["t"][e0]), int(hold.min()) - 10 * SR)], c["t"][e0 + 1:]]), F64)
        vi = np.clip(np.searchsorted(KNOTS, v, side="right") - 1, 0, len(KNOTS) - 2)
        b.vi, b.vw, b.v0 = T(vi), T(np.clip((v - KNOTS[vi]) / (KNOTS[vi + 1] - KNOTS[vi]), 0, 1), F64), T(np.clip(v / 8.0, 0, 1), F64)
        b.down = T(np.concatenate([[True], np.diff(v) <= 0]), torch.bool)
        # the attack's strikes let go within it, the landings of the release's own sound
        n = len(R)
        b.lifted = T([float(R[j][6] > max(int(c["up"][R[j][2]]) - tab.kd[R[j][3]].rep.times(self.S.vel[R[j][2]])[1], 0)) for j in range(n)], F64)
        b.shift = T([r[9] for r in R])
        m = np.zeros((n, len(tab.knots)))
        for j in range(n):
            k = tab.kd[R[j][3]].damper
            m[j] = k.mean if k.lh is None else sum(w * k.means[q] for q, w in R[j][15])
        b.lmean = T(m, F32)
        return fr

    # ---------------------------------------------------------------- with the numbers
    def _law(self, b, x):
        """(contact [rows, messages], its sum up to each message, the messages' times as the damper follows them)."""
        tab = self.tab
        vi, vw, v0 = b.vi, b.vw, b.v0
        if getattr(self, "lag", False):
            te, vi, vw, v0 = _lagged(b, x["delay"][0])
        z = x["z"][vi] * (1 - vw) + x["z"][vi + 1] * vw
        if not hasattr(tab, "fp"):
            w = torch.zeros(tab.np, dtype=F64, device=self.dev).index_add_(0, tab.part, torch.ones_like(tab.f))
            tab.fp = torch.zeros(tab.np, dtype=F64, device=self.dev).index_add_(0, tab.part, tab.f) / w
        o = torch.clamp(torch.log2(tab.fp[b.cp] / OCT[0]), 0, len(OCT) - 1 - 1e-6)
        i = o.long()
        tilt = x["tilt"] - x["tilt"].mean()                                           # one number for all octaves would be z over again
        tl = tilt[i] * (1 - (o - i)) + tilt[i + 1] * (o - i)
        uk = torch.as_tensor(b.ukey, device=self.dev)
        inv = torch.searchsorted(uk, b.ck)
        mean = torch.zeros(len(uk), dtype=F64, device=self.dev).index_add(0, inv, tl * tab.power[b.cp])
        s = torch.cat([tl + x["key"][b.ck], mean + x["key"][uk]])
        c = 1 - v0 * torch.sigmoid(z[None] - s[:, None])
        if getattr(self, "lag", False):
            t = te
        else:
            dl = torch.clamp(x["delay"], min=0) * SR
            t = torch.cummax(b.et + torch.where(b.down, dl[0], dl[1]), 0).values
        ci = torch.cat([torch.zeros(len(c), 1, dtype=F64, device=self.dev), torch.cumsum(c[:, :-1] * (t[1:] - t[:-1])[None], 1)], 1)
        return c, ci, t

    def _release(self, b, x, law, out, place):
        if self.together and not self.whole:                                            # in landings()
            return out
        c, ci, t = law
        g, later, ex = x["rel"]
        at = lambda when: torch.clamp(c[b.ref[b.ox], torch.clamp(torch.searchsorted(t.detach(), when.to(F64) + 0.05 * SR, right=True) - 1, min=0)], min=1e-12)
        a = torch.exp(g * b.lifted[b.ox])
        if x["rel"].requires_grad or float(ex) != 0:
            a = a * at(b.oa + b.s0[b.ox]) ** ex
        w = self.off[b.oi]
        out = place(out, b.ox, b.oa, w * a.to(F32)[:, None])
        if x["rel"].requires_grad or float(later) != 0:
            for q in range(b.land.shape[1]):
                l = b.land[b.ox, q]
                ok = (l < self.T).to(F64)
                l = torch.clamp(l, max=self.T)
                out = place(out, b.ox, l - b.s0[b.ox], w * (later * ok * at(l) ** ex).to(F32)[:, None])
        return out

    def _start_gain(self, b, x, law):
        """[strikes, L] the attack's gain by the damper, read at the partials' mean contact."""
        one = b.one
        t = (b.lon[one] - sm.LEAD + b.shift[one])[:, None] + torch.arange(self.tab.L, device=self.dev)[None]
        C, w = _clock(x, law, b.ref[one][:, None], t, b.lup[one], b.press[one], b.land[one])
        m = b.lmean[one][:, None]
        return torch.exp((sp._at(m, self.tab.kn, (C + w).to(F32)[:, 0])[0] - sp._at(m, self.tab.kn, w.to(F32)[:, 0])[0])[:, 0])

    def _netgrid(self, b, x, law, nf):
        """(each member's mode's row [m, K], the grid's tables SE, CE, PHI, PSI, sk, Ck for the batch's rows, spec_whole.grid) of spec_whole's context network, the clock at the grid's points
        from the law."""
        from .spec_whole import GRID, grid
        if not hasattr(b, "bl"):
            lr = b.lrow
            b.bl, inv = torch.unique(lr, return_inverse=True)
            b.brow = inv.reshape(lr.shape)
            pos = torch.full((len(b.bl),), lr.numel(), device=self.dev).scatter_reduce_(0, inv.reshape(-1), torch.arange(lr.numel(), device=self.dev), "amin")
            b.bl_j, b.bl_c = pos // lr.shape[1], b.row.reshape(-1)[pos]
            b.bk = int(min(self.wparts.KM, max(math.ceil((self.T - float(b.lon.min())) / GRID), 0)))
        j = b.bl_j
        tg = b.lon[j].double()[:, None] + GRID * torch.arange(b.bk + 1, dtype=F64, device=self.dev)[None]
        C = _clock(x, law, b.bl_c[:, None], tg, b.lup[j], b.press[j], b.land[j])[0][:, 0]
        PHI, PSI = nf["PHI"][b.bl, :b.bk + 1], nf["PSI"][b.bl, :b.bk + 1]
        SE, CE, sk = grid(PHI, PSI, C)
        return b.brow, SE, CE, PHI, PSI, sk, C

    def _damped(self, b, x, law, out, place, A, rm, omm, om, part, dmp):
        tab, dev = self.tab, self.dev
        extra = [x[q] for q in LAW]
        wh = getattr(self, "wparts", None)
        nf = wh.flows(x) if wh is not None else None
        if nf is not None:
            extra += list(self._netgrid(b, x, law, nf))
        for size in (sp.DB, sp.DL):
            if not any(q.size == size for q in b.law):
                continue
            t = torch.arange(size, device=dev, dtype=F64) - 0.5 * (size - 1)
            ph = torch.polar(torch.ones((), dtype=F64, device=dev), om[b.umode][..., None] * t) * b.uok[..., None]
            ph = torch.stack([ph * (t / (0.5 * size)) ** k / math.factorial(k) for k in range(sp.NT)], 2).to(C64)
            for q in b.law:
                if q.size == size:
                    g = [b.row, b.lon, b.lup, b.press, b.land]
                    out = place(out, q.j, q.off, sp._go(_lawful, q, b.uinv, A, rm, omm, ph, tab.law, part, dmp, tab.kn, *law, *g, *extra, hold=HOLD))
        return out


def _clock(x, law, row, t, up, press, land):
    """(C, w) [r, K, n]: the damper's clock and the part of its way to the string passed while the pedal held it, at the times t [r, n] (samples from the window's start) for the rows row [r, K]
    of the contact. up [r] the key-ups, press [r, 2, 2], land [r, 3] the later ones of the key and of the damper."""
    c, ci, te = law
    ne = c.shape[1]

    def at(s):                                                                          # the contact's sum up to s [r, n]
        e = torch.clamp(torch.searchsorted(te.detach(), s.contiguous(), right=True) - 1, min=0)
        ix = (row[:, :, None] * ne + e[:, None]).reshape(-1)                             # index_select: the gradient of t[ix] sorts ix at every call
        pick = lambda v: v.reshape(-1).index_select(0, ix).reshape(len(row), row.shape[1], -1)
        return pick(ci) + pick(c) * (s - te.index_select(0, e.reshape(-1)).reshape(e.shape))[:, None]
    t = torch.maximum(t.to(F64), up.to(F64)[:, None])
    u = up.to(F64)[:, None]
    when, by = [t], [None]                                                               # everything read in one call
    if x["struck"].requires_grad or float(x["struck"]) != 0:
        for q in range(press.shape[1]):
            for i, sg in ((1, -1), (0, 1)):
                when.append(torch.maximum(torch.minimum(t, press[:, q, i].to(F64)[:, None]), u))
                by.append(sg * x["struck"])
    if x["again"].requires_grad or float(x["again"]) != 0:
        for q in range(land.shape[1]):
            l = land[:, q].to(F64)[:, None]
            for v, sg in ((l + x["u0"] * SR, -1), (l, 1)):
                when.append(torch.maximum(torch.minimum(t, v), u))
                by.append(sg * x["again"])
    S = at(torch.cat([*when, u], 1))
    C = S[..., :t.shape[1]] - S[..., -1:]
    if len(when) > 1:
        C = C + torch.einsum("rkqn,q->rkn", S[..., t.shape[1]:-1].reshape(*S.shape[:2], len(when) - 1, -1), torch.cat([v.reshape(1) for v in by[1:]]))
    if x["travel"].requires_grad or float(x["travel"]) != 0:
        w = x["travel"] * torch.minimum(torch.clamp((t - u)[:, None] - C, min=0), x["u0"] * SR)
    else:
        w = torch.zeros((), dtype=F64, device=t.device).expand_as(C)
    return C, w


def _lawful(q, uinv, A, rm, omm, ph, law, part, dmp, knots, c, ci, te, row, lon, lup, press, land, *y):
    """[r, samples] stretches after the key-up: at every block's two ends the modes' size and turn from the damper's clock, straight between them. After the law's numbers y may hold
    spec_whole's context network's tables (LawWindow._netgrid): the own time and the clock are then the network's."""
    x, net = dict(zip(LAW, y[:len(LAW)])), y[len(LAW):]
    at = lambda t: sp._pick(t, q)
    tau = torch.cat([q.t, q.t[:, -1:] + q.size], 1)                                      # the blocks' edges within the stretch, samples after the onset, [r, nb + 1]
    tau = torch.maximum(torch.minimum(tau, (q.a + q.ln)[:, None].to(F64)), q.a[:, None].to(F64))
    o = q.one
    j = q.j[o]
    C, w = _clock(x, (c, ci, te), at(row)[o], tau[o] + lon[j][:, None], lup[j], press[j], land[j])
    s_ = tau[o][:, None] - C
    if net:
        from .spec_whole import GRID, at as net_at
        k = torch.clamp(torch.div(tau[o], GRID, rounding_mode="floor"), 0, net[1].shape[1] - 1).long()
        s_, C = net_at(at(net[0])[o], k, s_, C, *net[1:])
    spare, C, w = s_.to(F32)[q.inv], (C + w).to(F32)[q.inv], w.to(F32)[q.inv]          # the own decay's time, the curve's two places
    L = sp._laws(q, law, at(part), dmp)
    g = _curve(L, knots, C)
    if x["travel"].requires_grad or float(x["travel"]) != 0:
        g = g - _curve(L, knots, w)
    a = g.real - at(rm)[..., None] * spare
    sl = torch.complex(a[..., 1:] - a[..., :-1], g.imag[..., 1:] - g.imag[..., :-1]) / torch.clamp(tau[:, 1:] - tau[:, :-1], min=1.0).to(F32)[:, None]
    mid = 0.5 * (q.size - 1)
    m = (q.t + mid - tau[:, :-1]).to(F32)[:, None]                                      # from a block's first edge to its middle
    y_ = g.imag[..., :-1] + sl.imag * m + sp._turn(at(omm)[..., None] * (q.t[:, None] + mid))
    Z = (at(A) * q.mk)[..., None] * sp._spin(q.share[:, None, None] * torch.exp(a[..., :-1] + sl.real * m), y_)
    s = sl * (0.5 * q.size)
    T = [Z]
    for _ in range(sp.NT - 1):
        T.append(T[-1] * s)
    Z = torch.stack(T, 2)
    return torch.bmm(Z.reshape(len(q.j), -1, q.nb).transpose(1, 2), ph[uinv[q.j][:, None], q.mi].reshape(len(q.j), -1, q.size)).real.reshape(len(q.j), -1) * sp._inside(q)


def _curve(L, kn, u):
    """The curves L [r, K, knots] (complex) at u [r, K, n], each mode at its own clock; after the last knot, where the sound is 83 dB down or more, it falls by another 87 dB in GONE samples."""
    q = torch.clamp(torch.searchsorted(kn, u.detach().contiguous(), right=True) - 1, 0, len(kn) - 2)
    a, b = torch.gather(L, 2, q), torch.gather(L, 2, q + 1)
    f = torch.clamp((u - kn[q]) / (kn[q + 1] - kn[q]), 0, 1)
    v = a + (b - a) * f
    return torch.complex(v.real - 10.0 * torch.clamp((u - kn[-1]) / GONE, 0, 1), v.imag)


class Lands:
    """The release's own sounds of a LawWindow's strikes, every landing of every strike: where they lie and how loud the law makes them. No trained number in it."""

    def __init__(self, w):
        tab, dev = w.tab, w.dev
        by, lead = {}, max((b for b in w.batches), key=lambda b: len(b.et), default=None)
        for b in w.batches:
            for x, i, a in zip(b.ox.tolist(), b.oi.tolist(), b.oa.tolist()):
                if i not in by:
                    by[i] = (a + int(b.s0[x]), b.land[x].tolist(), float(b.lifted[x]), int(b.ki[x]))
        self.m = 0
        if not by:
            return
        T = lambda x, t=torch.int64: torch.as_tensor(np.asarray(x), dtype=t, device=dev)
        k = np.array([v[3] for v in by.values()])
        b = self.b = sp.Batch()
        b.ukey = np.unique(k)
        kp = [np.arange(tab.p0[q], tab.p0[q + 1]) for q in b.ukey]
        b.cp, b.ck = T(np.concatenate(kp)), T(np.concatenate([np.full(len(v), q) for q, v in zip(b.ukey, kp)]))
        for q in ("et", "vi", "vw", "v0", "down"):
            setattr(b, q, getattr(lead, q))
        rows = [(i, t, n, ref) for i, v, ref in zip(by, by.values(), len(b.cp) + np.searchsorted(b.ukey, k)) for n, t in enumerate((v[0], *v[1])) if t < w.T]
        self.lift = T([by[i][2] * (n == 0) for i, _, n, _ in rows], F64)
        self.oi, self.at, self.n, self.ref = (T([q[c] for q in rows]) for c in range(4))
        self.m = len(rows)

    def gains(self, w, x):
        """[m] the size of every one; the later landings' is rel[1]'s."""
        c, _, t = w._law(self.b, x)
        g, later, ex = x["rel"]
        if getattr(w, "one_lift", False) and not hasattr(self, "many"):
            ped = (self.lift > 0) | (self.n > 0)                                         # by the pedal; how many land at that instant
            _, inv, cnt = torch.unique(torch.where(ped, self.at, -torch.arange(1, self.m + 1, device=self.at.device) - (1 << 40)), return_inverse=True, return_counts=True)
            self.ped, self.many = ped, cnt[inv].to(F64)
        at = torch.clamp(c[self.ref, torch.clamp(torch.searchsorted(t.detach(), self.at.to(F64) + 0.05 * SR, right=True) - 1, min=0)], min=1e-12)
        if getattr(w, "one_lift", False):
            return torch.where(self.ped, torch.exp(g) / self.many, 1.0) * at ** ex
        return torch.where(self.n == 0, torch.exp(g * self.lift), later) * at ** ex

    def each(self, w, a, per=48):
        """Yields (which, their waveforms of size 1 on frames of their own [m, n], the frames' first samples)."""
        L, hm = w.off.shape[1], w.E.hmax
        Mg = int(max(l.reach for l in w.E.looks) * SR) + 64
        n = sp.fa._nfft(L + 2 * Mg + 2 * hm, hm)
        use = torch.nonzero(a.detach() != 0)[:, 0]
        for i in use.split(per):
            s0 = torch.div(self.at[i] - Mg, hm, rounding_mode="floor") * hm
            t = torch.arange(n, device=w.dev)[None] + s0[:, None]
            y = torch.zeros(len(i), n, device=w.dev)
            ix = (self.at[i] - s0)[:, None] + torch.arange(L, device=w.dev)
            y.scatter_(1, ix, w.off[self.oi[i]].float())
            yield i, y * ((t >= 0) & (t < w.T)), s0, n

    def sum(self, w, a):
        """([1, n] all of them added as waveforms, the frame's first sample)."""
        hm = w.E.hmax
        s0 = -((int(max(l.reach for l in w.E.looks) * SR) + 64) // hm + 1) * hm
        n = sp.fa._nfft(w.T - 2 * s0, hm)
        ix = self.at[:, None] + torch.arange(w.off.shape[1], device=w.dev)
        ok = (ix >= 0) & (ix < w.T)
        y = torch.zeros(n, device=w.dev).index_add(0, torch.where(ok, ix - s0, 0).reshape(-1), (w.off[self.oi].float() * a.to(F32)[:, None] * ok).reshape(-1))
        return y[None], torch.tensor([s0], device=w.dev), n

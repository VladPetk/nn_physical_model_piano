"""The Steinway's music from generated notes (step 3 of the loss redesign, 2026-12-15): the parts a window of music needs beside pianonn/spec_gen.py's notes and
pianonn/spec_eval.py's evaluator. The plan and the reads behind it: scratch/spec_music2/plan.txt.

The cost: pianonn/spec_cost.py.

The window (Window): every strike of a stretch of music as spec_gen makes a note, for one spec_eval.Grid of the whole stretch (no slots).
  * a strike: spec_gen's rows (each member a strike of its own), the gain curve's knots shared by its partials;
  * the damper: spec_gen's law table (dB and turn at knots after the key-up) read at the damper's clock C(t) in place of the time since the key-up, C the sum of the contact since the
    key-up (spec_damper's: 0 off, 1 as with the pedal up; by the pedal's value z at KNOTS, the key, the partial's frequency; a delay down and up). The modes keep their own decay
    throughout, as in spec_gen, so with the pedal up C is the time since the key-up and the strike is spec_gen's note. The knots' times are placed at the current law without a gradient
    (place()), their values carry it (build());
  * the hold that picks the law's row: the time to the first landing at 64 (as spec_damper);
  * the body and the noise (events()): at every strike the note's own pulse and noise; at a key-up that lands (the sustain under 64) its key-up pulse and noise; at a landing by the pedal nothing
    of the notes' (Pianoteq sounds once at a lift, whichever keys are held: runs/spec_music/runA2/log.txt:139-150); at the sustain's crossings of 64 the pedal's own rows (pedal_rows(): down, up);
  * the soft pedal (soft()): at softness q a struck partial's level and late part and the strike's body and noise change by q x (the soft single notes' change x a factor a key + a number a
    partial, or an octave band)."""
import math

import numpy as np
import torch

from . import spec_eval as ev, spec_gen as sg, spec_model as sm
from .spec_cost import Patches, bias, patch_cost, strikes_out  # noqa: F401  (the cost: one for the notes and the music)
from .spec_damper import KNOTS, OCT

SR, KM = ev.SR, sg.KM

F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128


# ---------------------------------------------------------------- the damper's law in music

RAMP_S = 0.050                   # s: a hammer's change of the old sound comes in over this (spec_whole.RAMP)
LATE_S = (8.0, 16.0, 32.0)       # s after the hammer: knots past the curve's last
PIN = 8.0                        # the pedal's values up to this: the contact is 1 (the single notes' pedal up), whatever the law's numbers


def law_start(keys, dev, sharp=3.0):
    """The law's numbers at the softened switch of spec_music's runs (contact 0.95 under 64, 0.05 over; delays 2 ms): z [17] by the pedal's value, tilt [7] by octave, key [keys], delay
    [2] (s: down, up), ham [keys] (log power of the old sound at the key's next press, times 1 - contact). For another piano: spd, spk [keys] the damper's speed (log factors on its clock, the piano's
    and the key's; far under 0: no damper), cents and strc [keys] the key's tuning: its shift, and the log factor on its inharmonicity (tuned())."""
    T = lambda x: torch.as_tensor(np.asarray(x, float), dtype=F64, device=dev)
    return dict(z=T(np.where(KNOTS < 64, -sharp, sharp)), tilt=T(np.zeros(len(OCT))), key=T(np.zeros(len(keys))), delay=T([0.002, 0.002]), ham=T(np.zeros(len(keys))),
                spd=T([0.0]), spk=T(np.zeros(len(keys))), cents=T(np.zeros(len(keys))), strc=T(np.zeros(len(keys))))


def per_partial(statics, keys, dev):
    """The per (key, partial) numbers beside the network's tables, at 0: dec (log factor on the modes' decay rates), dmp (log factor on the law's dB), shp (the balance of a partial's
    slow and fast modes, spec_model.tilt)."""
    n = sum(statics[k].ncl for k in keys)
    return {q: torch.zeros(n, dtype=F64, device=dev) for q in ("dec", "dmp", "shp")}


def stretch(ks):
    """([ncl] each partial's number, its key's inharmonicity B) by the notes' own frequencies, f_n = n f (1 + B n^2)^(1/2): the f (within 4 % of the nominal) and B on a grid that put the lines nearest to whole
    numbers (a line off by over 0.2 counts as 0.2); with a few lines only, held towards this piano's own run of B over the keys (3e-4 at key 60, x 1.1 a key above it)."""
    if not hasattr(ks, "_str"):
        r = np.asarray(ks.fbar, float) / sg.f0_nominal(ks.k)
        f, B = np.linspace(0.96, 1.04, 161)[:, None, None], np.exp(np.linspace(math.log(2e-5), math.log(3e-2), 220))[None, :, None]
        n = np.sqrt((np.sqrt(1 + 4 * B * (r / f) ** 2) - 1) / (2 * B))
        c = (np.minimum(np.abs(n - np.maximum(np.round(n), 1)), 0.2) ** 2).sum(2) + 1e-4 * (np.log(B[:, :, 0]) - math.log(3e-4) - 0.0975 * max(ks.k - 60, 0)) ** 2
        i, j = np.unravel_index(c.argmin(), c.shape)
        ks._str = np.maximum(np.round(n[i, j]), 1), float(B[0, j, 0])
    return ks._str


def tuned(cents, strc, n, B):
    """The factor on a partial's frequency: the key's shift, and its stretch changed from B to B exp(strc) with the first partial where it is."""
    b = B * torch.exp(strc)
    return torch.exp(cents * (math.log(2) / 1200)) * torch.sqrt((1 + b * n ** 2) / (1 + b) * (1 + B) / (1 + B * n ** 2))


def contact(x, v, key_i, fp):
    """[rows, len(v)] the damper's contact at the pedal's values v for rows of keys key_i and partial frequencies fp (spec_damper's form; 1 at v <= PIN, straight to the law's at 2 PIN)."""
    v = np.asarray(v, float)
    j = np.clip(np.searchsorted(KNOTS, v, side="right") - 1, 0, len(KNOTS) - 2)
    dev = x["z"].device
    T = lambda a, t=F64: torch.as_tensor(a, dtype=t, device=dev)
    u, jt = T(np.clip((v - KNOTS[j]) / (KNOTS[j + 1] - KNOTS[j]), 0, 1)), T(j, torch.int64)
    z = x["z"][jt] * (1 - u) + x["z"][jt + 1] * u
    o = torch.clamp(torch.log2(fp / OCT[0]), 0, len(OCT) - 1 - 1e-6)
    i = o.long()
    tilt = x["tilt"] - x["tilt"].mean()
    s = tilt[i] * (1 - (o - i)) + tilt[i + 1] * (o - i) + x["key"][key_i]
    return 1 - T(np.clip((v - PIN) / PIN, 0, 1))[None] * torch.sigmoid(z[None] - s[:, None])


def _thin(t, y, tol):
    """The fewest of the points (t [n], y [n, curves]) by splitting at the worst one until straight lines between those kept miss no point by more than tol (the ends kept): a bool mask."""
    keep = np.zeros(len(t), bool)
    if len(t) == 0:
        return keep
    keep[[0, -1]] = True
    todo = [(0, len(t) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        e = np.abs(y[a] + (y[b] - y[a]) * ((t[a + 1:b] - t[a]) / (t[b] - t[a]))[:, None] - y[a + 1:b]).max(1)
        j = int(e.argmax())
        if e[j] > tol:
            keep[a + 1 + j] = True
            todo += [(a, a + 1 + j), (a + 1 + j, b)]
    return keep


class Window:
    """The strikes of one stretch of music (T samples) for the evaluator. key, vel [S]; on, up, land [S] s on the stretch's time line (land: the first landing at 64, inf: none; up: the
    key-up); press [S] s the key's next press (inf: none); ped (t [m] s rising, v [m]): the pedal's messages, the first before every strike's key-up."""

    def __init__(self, statics, keys, key, vel, on, up, land, press, ped, T, dev, tol=0.25, soft=None):
        self.st, self.keys, self.dev, self.T, self.tol = statics, list(keys), dev, int(T), tol
        self.key, self.vel = np.asarray(key, int), np.asarray(vel, float)
        self.on, self.up, self.land, self.press = (np.asarray(a, float) for a in (on, up, land, press))
        self.pt, self.pv = np.asarray(ped[0], float), np.asarray(ped[1], float)
        self.S = len(self.key)
        self.q = np.zeros(self.S) if soft is None else np.asarray(soft, float)             # the soft pedal at the strike, 0..1
        at = {k: i for i, k in enumerate(self.keys)}
        self.ki = np.array([at[int(k)] for k in self.key], int)
        self.ncl = np.array([statics[k].ncl for k in self.keys])
        self.p0 = np.concatenate([[0], np.cumsum(self.ncl)])                              # the first number of each key in the per (key, partial) tables
        assert all(statics[k].scheme == statics[self.keys[0]].scheme and statics[k].scheme.startswith("ms") for k in self.keys), "the curve's knots must be the same for every partial"
        self.kt = statics[self.keys[0]].kt[0, :statics[self.keys[0]].nk[0]]
        # (key, velocity) pairs: the network's and the members' unit
        self.pairs = sorted(set(zip(self.key.tolist(), self.vel.tolist())))
        pi = {q: i for i, q in enumerate(self.pairs)}
        self.pair = np.array([pi[q] for q in zip(self.key.tolist(), self.vel.tolist())], int)
        self.c0 = np.concatenate([[0], np.cumsum([statics[k].ncl for k, _ in self.pairs])])  # each pair's first row among the curves'
        # rows: one a (strike, partial)
        n = self.ncl[self.ki]
        self.r0 = np.concatenate([[0], np.cumsum(n)])
        self.rs = np.repeat(np.arange(self.S), n)
        self.rc = np.arange(self.r0[-1]) - self.r0[self.rs]
        self.R = len(self.rs)
        I = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.int64, device=dev)
        self.r_s, self.r_k, self.r_part = I(self.rs), I(self.ki[self.rs]), I(self.p0[self.ki[self.rs]] + self.rc)
        self.r_curve = I(self.c0[self.pair[self.rs]] + self.rc)
        self.fp = torch.as_tensor(np.concatenate([statics[k].fbar for k in self.keys]), dtype=F64, device=dev)
        self.pn = torch.as_tensor(np.concatenate([stretch(statics[k])[0] for k in self.keys]), dtype=F64, device=dev)      # every partial's number and its key's inharmonicity
        self.pB = torch.as_tensor(np.repeat([stretch(statics[k])[1] for k in self.keys], self.ncl), dtype=F64, device=dev)
        self.pk = torch.as_tensor(np.repeat(np.arange(len(self.keys)), self.ncl), device=dev)
        self.tilt = torch.as_tensor(np.concatenate([self._tilt(statics[k]) for k in self.keys]), dtype=F64, device=dev)
        self._members()
        self._holds()
        self._soft0()

    @staticmethod
    def _tilt(ks):
        """[ncl, KM] spec_model.tilt of each partial's modes (a row found from the takes: 0)."""
        t = np.concatenate([sm.tilt(ks.kd), np.zeros(len(ks.f) - len(ks.kd.f))])
        out = np.zeros((ks.ncl, KM))
        for c, m in enumerate(ks.modes):
            out[c, :len(m)] = t[m]
        return out

    def _members(self):
        """The evaluator's rows: every member of every strike, every partial (static: modes, amplitudes, the member's strike and weight)."""
        blocks, self.nmem = {}, np.zeros(len(self.pairs), int)
        for i, (k, v) in enumerate(self.pairs):
            ks = self.st[k]
            a, w = ks.members(v)
            f, r, am = np.zeros((ks.ncl, KM)), np.ones((ks.ncl, KM)), np.zeros((len(w), ks.ncl, KM), complex)
            nm = np.array([len(m) for m in ks.modes])
            for c, m in enumerate(ks.modes):
                f[c, :len(m)], f[c, len(m):] = ks.f[m], ks.f[m[0]]
                r[c, :len(m)], r[c, len(m):] = ks.rate[m], ks.rate[m[0]]
                am[:, c, :len(m)] = a[:, m] * np.sqrt(w)[:, None]
            blocks[i] = (f, r, am, nm, w)
            self.nmem[i] = len(w)
        row, strike, f, r, am, nm, w_, par = [], [], [], [], [], [], [], []
        sid = 0
        for s in range(self.S):
            b = blocks[self.pair[s]]
            M, n = b[2].shape[0], b[2].shape[1]
            row.append(np.tile(np.arange(self.r0[s], self.r0[s + 1]), M))
            strike.append(sid + np.repeat(np.arange(M), n))
            f.append(np.tile(b[0], (M, 1))); r.append(np.tile(b[1], (M, 1))); am.append(b[2].reshape(M * n, KM)); nm.append(np.tile(b[3], M))
            w_.append(b[4]); par.append(np.full(M, s))
            sid += M
        F = lambda a, t=F64: torch.as_tensor(np.concatenate(a), dtype=t, device=self.dev)
        self.row, self.strike, self.f, self.rate, self.nm = F(row, torch.int64), F(strike, torch.int64), F(f), F(r), F(nm, torch.int64)
        am = np.concatenate(am)
        self.are, self.aim = torch.as_tensor(am.real, dtype=F64, device=self.dev), torch.as_tensor(am.imag, dtype=F64, device=self.dev)
        self.member_w, self.parent = F(w_), F(par, torch.int64)                            # per evaluator strike: its weight, the strike it is a member of

    def _holds(self):
        """Each row's two rows of the law's tables (laid out key by key, hold by hold, partial by partial) and their weights; keys without a damper: none."""
        self.l0, n = {}, 0
        for k in self.keys:
            if self.st[k].has_law:
                self.l0[k] = n
                n += self.st[k].nh * self.st[k].ncl
        ix, w = np.zeros((2, self.R), int), np.zeros((2, self.R))
        self.damped = np.array([self.st[int(k)].has_law for k in self.key], bool)
        for s in range(self.S):
            if not self.damped[s]:
                continue
            k = int(self.key[s])
            ks = self.st[k]
            hold = self.land[s] - self.on[s]
            a, b = self.r0[s], self.r0[s + 1]
            for q, (j, wq) in enumerate(ks.hold_weights(min(hold, 1e4))):
                assert q < 2, "more than two holds mixed"
                ix[q, a:b], w[q, a:b] = self.l0[k] + j * ks.ncl + np.arange(ks.ncl), wq
        self.l_ix, self.l_w = torch.as_tensor(ix, device=self.dev), torch.as_tensor(w, dtype=F64, device=self.dev)
        d = [self.st[k].dk for k in self.keys if self.st[k].has_law]
        assert all(np.array_equal(q, d[0]) for q in d), "the law's knots must be the same for every key"
        self.dk = d[0] if d else np.array([0.0, 1.0])
        self.dk_t = torch.as_tensor(self.dk, dtype=F64, device=self.dev)

    def _soft0(self):
        """What the soft pedal full down changes on the soft single notes, at every (key, velocity) pair (KeyData.soft_numbers, dB): a partial's level and its late part against that
        [curves], the octave bands' energy of the strike's body and noise [pairs, bands]. A row found from the takes: its nearest partial's."""
        lev, late, band = [], [], []
        for k, v in self.pairs:
            ks = self.st[k]
            n = ks.kd.soft_numbers(v) if (self.q[self.key == k] > 0).any() else None
            a, b, c = (10 / math.log(10) * np.asarray(q, float) for q in n) if n is not None else (np.zeros(len(ks.kd.clusters)), np.zeros(len(ks.kd.clusters)), np.zeros(sm.NB))
            lev.append(a[ks.src]); late.append(b[ks.src]); band.append(c)
        F = lambda a: torch.as_tensor(np.concatenate(a), dtype=F64, device=self.dev)
        self.s_lev, self.s_late, self.s_band = F(lev), F(late), F(band).reshape(len(self.pairs), -1)
        self.q_t = torch.as_tensor(self.q, dtype=F64, device=self.dev)

    # ---------------------------------------------------------------- the knots' times (no gradient)
    def times(self, x):
        """The messages' times as the damper follows them [m] (s; the delay by the direction; with the gradient by delay)."""
        dn = torch.as_tensor(np.concatenate([[True], np.diff(self.pv) <= 0]), device=self.dev)
        d = torch.clamp(x["delay"], min=0)
        return torch.cummax(torch.as_tensor(self.pt, dtype=F64, device=self.dev) + torch.where(dn, d[0], d[1]), 0).values

    def place(self, x, nums):
        """Sets every strike's knots (s after its hammer) at the law x and the numbers nums: the curve's own, the key-up, the law's knots where the clock passes them, the pedal's messages
        thinned so that no partial's law misses a message by more than self.tol dB between knots (the clock of the key's middle partial), the next press. Where the clock has passed the law's
        last knot the messages no longer matter."""
        self.ham_s = self.hams(nums)
        laws = self._laws(nums)
        with torch.no_grad():
            te = self.times(x).cpu().numpy()
            mid = torch.as_tensor([self.p0[i] + self.ncl[i] // 2 for i in range(len(self.keys))], device=self.dev)
            c = (contact(x, self.pv, torch.arange(len(self.keys), device=self.dev), self.fp[mid]) * torch.exp(x["spd"] + x["spk"])[:, None]).cpu().numpy()
        ci = np.concatenate([np.zeros((len(c), 1)), np.cumsum(c[:, :-1] * np.diff(te)[None], 1)], 1)
        end = self.T / SR
        U, self.n_ped = [], np.zeros(self.S, int)
        for s in range(self.S):
            t0 = self.on[s] + self.ham_s[s]
            k = [self.kt, np.array([q for q in LATE_S if t0 + q < end])]
            if self.damped[s] and self.up[s] < end:
                ki, up = self.ki[s], self.up[s]
                C = lambda t: np.interp(t, te, ci[ki]) + c[ki, -1] * np.maximum(t - te[-1], 0)
                c_up = C(up)
                m = te > up
                tm = np.concatenate([[up], te[m], [max(te[-1], up) + 1.0]])                 # the clock's corners, one point past them for the last slope
                Cm = np.concatenate([[0.0], C(te[m]) - c_up, [C(max(te[-1], up) + 1.0) - c_up]])
                g = np.maximum(np.diff(Cm), 1e-9)                                       # the clock strictly rising for its inverse (contact 0: flat)
                Cr = np.concatenate([[0.0], np.cumsum(g)])
                last = c[ki, -1]
                tl = np.where(self.dk <= Cr[-1], np.interp(self.dk, Cr, tm), tm[-1] + (self.dk - Cr[-1]) / max(last, 1e-6))
                tl = tl[tl < end]
                inner = np.nonzero((Cm[1:-1] < self.dk[-1]) & (tm[1:-1] < end))[0] + 1
                al = np.unique(np.concatenate([tl, tm[inner]]))
                ks = self.st[int(self.key[s])]
                L = sum(w_ * laws[ks.k][j_] for j_, w_ in ks.hold_weights(min(self.land[s] - self.on[s], 1e4)))      # [ncl, knots]
                cl = C(al) - c_up
                jj = np.clip(np.searchsorted(self.dk, cl, side="right") - 1, 0, len(self.dk) - 2)
                uu = np.clip((cl - self.dk[jj]) / (self.dk[jj + 1] - self.dk[jj]), 0, 1)
                y = (L[:, jj] * (1 - uu) + L[:, jj + 1] * uu).T                                            # [points, partials]
                kp = _thin(al, y, self.tol) | np.isin(al, tl)
                self.n_ped[s] = int(kp.sum()) - len(tl)
                k += [al[kp] - t0, [up - t0]]
            if self.press[s] < end:
                k += [np.array([self.press[s], self.press[s] + RAMP_S]) - t0]
            q = np.unique(np.round(np.concatenate(k), 9))
            U.append(q[q >= 0])
        NU = max(len(q) for q in U)
        self.nU = np.array([len(q) for q in U])
        self.U = np.array([np.concatenate([q, np.full(NU - len(q), q[-1])]) for q in U])     # [S, NU]
        i0, i1, w = sg._interp_w(self.U.ravel(), self.kt)
        I = lambda a, t=torch.int64: torch.as_tensor(np.asarray(a), dtype=t, device=self.dev)
        self.Ut, self.nUt = I(self.U, F64), I(self.nU)
        self.ci0, self.ci1, self.cw = I(i0.reshape(self.U.shape)), I(i1.reshape(self.U.shape)), I(w.reshape(self.U.shape), F64)
        self.ont = I(self.on + self.ham_s, F64)
        return self

    @staticmethod
    def _from0(L):
        """The law 0 at the key-up whatever its table holds there: at that instant the damper has done nothing (a free number there made notes fade before their key-up)."""
        return torch.cat([torch.zeros_like(L[:, :1]), L[:, 1:]], 1)

    def _laws(self, nums):
        """{key: [nh, ncl, knots] dB} of the damped keys, the law read off the numbers (0 at the key-up, held at -60 dB: below that its shape is not followed)."""
        out = {}
        for k in self.keys:
            if self.st[k].has_law:
                L = nums.p["ldb" + str(k)].detach().cpu().numpy().copy()
                L[..., 0] = 0.0
                out[k] = np.maximum(L, -60.0)
        return out

    # ---------------------------------------------------------------- the numbers into rows
    def clock(self, x):
        """[R, NU] the damper's clock at every row's knots (s of full contact since the key-up; 0 before it), with the gradient by the law's numbers."""
        te = self.times(x)
        uq, inv = torch.unique(self.r_part, return_inverse=True)
        kof = torch.as_tensor(np.repeat(np.arange(len(self.keys)), self.ncl), device=self.dev)
        c = contact(x, self.pv, kof[uq], self.fp[uq])                                      # [partials, messages]
        ci = torch.cat([torch.zeros(len(c), 1, dtype=F64, device=self.dev), torch.cumsum(c[:, :-1] * torch.diff(te)[None], 1)], 1)
        up = torch.as_tensor(self.up, dtype=F64, device=self.dev)

        def one(t):                                                                       # [S, n] s -> [R, n]
            e = torch.clamp(torch.searchsorted(te.detach(), t.contiguous(), right=True) - 1, min=0)
            er = e[self.r_s]
            ix = inv[:, None] * c.shape[1] + er
            return ci.reshape(-1)[ix] + c.reshape(-1)[ix] * (t - te[e])[self.r_s]

        def at(t):                                                                        # the clock bends at the messages, where the knots are put: the mean of both sides
            return 0.5 * (one(t - 1e-7) + one(t + 1e-7))
        t = torch.maximum(self.ont[:, None] + self.Ut, up[:, None])
        return (at(t) - at(torch.clamp(up, max=1e6)[:, None])) * torch.exp(x["spd"] + x["spk"])[self.r_k][:, None]

    def build(self, nums, x, pp, sf=None, ctx=None):
        """The evaluator's numbers (spec_eval.params' form, with the gradient by nums, the law x and the per-partial numbers pp, the soft pedal's sf (soft_start(); None: the soft notes' change as read)) of the struck partials, the rise's twins after them."""
        nums.begin(self.pairs)
        Q = [nums.at(k, v) for k, v in self.pairs]
        cdb, crad = torch.cat([q["cdb"] for q in Q]), torch.cat([q["crad"] for q in Q])     # [curves, NK]
        rs = self.r_s
        g = lambda X, ix: torch.gather(X[self.r_curve], 1, ix[rs])
        W = self.cw[rs]
        kdb = (1 - W) * g(cdb, self.ci0) + W * g(cdb, self.ci1)
        krad = (1 - W) * g(crad, self.ci0) + W * g(crad, self.ci1)
        if self.damped.any():
            tabs = [nums.key(k) for k in self.keys if self.st[k].has_law]
            Ldb, Lrad = (self._from0(torch.cat([q[n].reshape(-1, len(self.dk)) for q in tabs])) for n in ("law_db", "law_rad"))
            C = self.clock(x)
            if ctx is not None:                                                            # the network: how hard the damper bites, a factor on the clock's rate from a knot to the next
                C = torch.cat([C[:, :1], C[:, :1] + torch.cumsum(ctx["psi"][:, :-1] * torch.diff(C, dim=1), 1)], 1)
            Cd = C.detach()
            seg = lambda c: torch.clamp(torch.searchsorted(self.dk_t, c.contiguous(), right=True) - 1, 0, len(self.dk) - 2)
            j, jl, jr = seg(Cd), seg(Cd - 1e-6), seg(Cd + 1e-6)
            sp = self.dk_t[1:] - self.dk_t[:-1]
            u = torch.clamp((Cd - self.dk_t[j]) / sp[j], 0, 1)
            inl, inr = (Cd - 1e-6 < self.dk_t[-1]), (Cd + 1e-6 < self.dk_t[-1])
            on = (self.ont[:, None] + self.Ut >= torch.as_tensor(self.up, dtype=F64, device=self.dev)[:, None] - 1e-9)[rs]
            for X, o, f in ((Ldb, 0, torch.exp(pp["dmp"])[self.r_part]), (Lrad, 1, None)):
                L = self.l_w[0][:, None] * X[self.l_ix[0]] + self.l_w[1][:, None] * X[self.l_ix[1]]      # [R, knots of the law]
                sl = (L[:, 1:] - L[:, :-1]).detach() / sp                                  # the law's slopes; at a bend (where the knots are put) the mean of both sides'
                v = torch.gather(L, 1, j) * (1 - u) + torch.gather(L, 1, j + 1) * u
                v = (v + 0.5 * (torch.gather(sl, 1, jl) * inl + torch.gather(sl, 1, jr) * inr) * (C - Cd)) * on
                if o == 0:
                    kdb = kdb + v * f[:, None]
                else:
                    krad = krad + v
        pr = torch.as_tensor(np.minimum(self.press, 1e9), dtype=F64, device=self.dev)
        if np.isfinite(self.press).any():                                                  # a hammer on the still sounding string
            c = contact(x, self.pv[np.clip(np.searchsorted(self.pt, self.press, side="right") - 1, 0, len(self.pv) - 1)], torch.arange(len(self.keys), device=self.dev),
                        torch.full((len(self.keys),), 1000.0, dtype=F64, device=self.dev))[self.ki, np.arange(self.S)]
            st = x["ham"][torch.as_tensor(self.ki, device=self.dev)] * (1 - c) * (10 / math.log(10))            # dB: the log power ham (1 - contact)
            kdb = kdb + (st[:, None] * torch.clamp((self.ont[:, None] + self.Ut - pr[:, None]) / RAMP_S, 0, 1))[rs]
        if (self.q > 0).any():
            f = 1.0 if sf is None else torch.exp(sf["key"])[self.r_k]
            own = 0.0 if sf is None else sf["part"][self.r_part]
            lw = torch.clamp((self.Ut - 0.256) / (1.024 - 0.256), 0, 1)[rs]                # the late part comes in from 0.256 to 1.024 s
            late = self.s_late[self.r_curve] * f
            if sf is not None and "late" in sf:                                            # a free number a partial beside the soft notes' own (spec_maestro.Numbers, soft_late)
                late = late + sf["late"][self.r_part]
            kdb = kdb + self.q_t[rs][:, None] * ((self.s_lev[self.r_curve] * f + own)[:, None] + lw * late[:, None])
        if ctx is not None:                                                                # its starting level, and a factor on its own decay from a knot to the next
            d = (ctx["phi"][:, :-1] - 1) * ctx["rate"][:, None] * torch.diff(self.Ut[rs], dim=1)
            kdb = kdb + ctx["dl"][:, None] - torch.cat([torch.zeros_like(d[:, :1]), torch.cumsum(d, 1)], 1) / ev.LN10_20
        row = self.row
        if getattr(self, "single", False):                                                 # a busy window: the curves in single precision before every member gets its copy
            kdb, krad = kdb.float(), krad.float()
        part = self.r_part[row]
        sh = torch.exp(pp["shp"][part][:, None] * self.tilt[part])
        p = dict(are=self.are * sh, aim=self.aim * sh, rate=self.rate * torch.exp(pp["dec"][part])[:, None], f=self.f * tuned(x["cents"][self.pk], x["strc"][self.pk], self.pn, self.pB)[part][:, None], kdb=kdb[row], krad=krad[row],
                 on=self.ont[rs][row], kt=self.Ut[rs][row], nm=self.nm, nk=self.nUt[rs][row], strike=self.strike)
        if sg.FORM["rise"] > 0:
            tau = torch.stack([torch.as_tensor(q["tau"], dtype=F64, device=self.dev) for q in Q])
            p = sg.rise_rows(p, tau[torch.as_tensor(self.pair, device=self.dev)][rs][row], sg.FORM["rise"])
        return p, Q

    def _soft_at(self, sf, f):
        """[S, len(f)] dB: the soft pedal's change of every strike's body and noise at the frequencies f (Hz; the octave bands' numbers straight in log frequency)."""
        c = np.array([125 * 2.0 ** i for i in range(self.s_band.shape[1])])                # the attack's octave bands' centres (sm.NB of them)
        x = np.clip(np.log2(np.maximum(f, 1.0) / c[0]), 0, len(c) - 1 - 1e-9)
        j = torch.as_tensor(x.astype(int), device=self.dev)
        u = torch.as_tensor(x - x.astype(int), dtype=F64, device=self.dev)
        pr = torch.as_tensor(self.pair, device=self.dev)
        B = self.s_band[pr]
        if sf is not None:
            B = B * torch.exp(sf["key"])[torch.as_tensor(self.ki, device=self.dev)][:, None] + sf["band"][None]
        return self.q_t[:, None] * (B[:, j] * (1 - u) + B[:, torch.clamp(j + 1, max=len(c) - 1)] * u)

    def events(self, nums, Q, x, ped, sf=None, p=None):
        """(rows, noise): the body's rows of every event in the evaluator's form (strike numbers after self.member_w's; with p, build()'s rows, put behind them), and the noise events
        [(times [E] s, variances [E, NB, inner knots], knots)]. Q: build()'s. ped: the pedal's rows (pedal_rows(); None: none). The times carry no gradient (frozen in music)."""
        M, dev = nums.M, self.dev
        bf, br = nums.body()
        f_np = bf.detach().cpu().numpy()
        fcn = np.sqrt(sg.NOISE_EDGES[:-1] * sg.NOISE_EDGES[1:])                            # the noise bands' centres
        end, pr = self.T / SR, torch.as_tensor(self.pair, device=dev)
        st = lambda n: torch.stack([q[n] for q in Q])[pr]                                  # [S, ..] each strike's numbers
        fv = sg.floor_var(FLOOR_DB)
        soft_b, soft_n = self._soft_at(sf, f_np), self._soft_at(sf, fcn)
        bon = np.array([float(q["bon"].detach()) for q in Q])[self.pair]
        dn = np.array([float(q["dn"].detach()) if "dn" in q else 0.0 for q in Q])[self.pair]
        tint = getattr(self, "tint", None)                                                 # a recording's colour (pianonn/spec_maestro.py), dB: "body" [M], "band" [NB]; None: none
        U = getattr(self, "kd_u", None)                                                    # [the window's keys] dB, every strike of the key and its key-up at it (spec_maestro.KEYPLACE); None: none
        u = (lambda s: 0.0) if U is None else (lambda s: U[torch.as_tensor(self.ki[s], device=dev)])
        t, db, ph, tau = [self.on + bon], [st("bdb_s") + soft_b + (0.0 if U is None else u(slice(None))[:, None])], [st("bph_s")], [st("tau")]
        noise = [(self.on + self.ham_s + dn, sg.tie_knots(fv * 10 ** ((st("ns") + soft_n[:, :, None] + (0.0 if U is None else u(slice(None))[:, None, None])) / 10), sg.NOISE_KS), sg.NOISE_KS)]
        # the key-ups that land
        pv_up = self.pv[np.clip(np.searchsorted(self.pt, self.up + 1e-6, side="right") - 1, 0, len(self.pv) - 1)]
        s = np.nonzero((self.up < end) & (pv_up < 64) & (~self.damped | (np.abs(self.land - self.up) < 2e-3)))[0]
        self.keyups = s
        if len(s):
            K = {k: nums.key(k) for k in set(self.key[s].tolist())}
            hx = np.minimum(self.up[s] - self.on[s], 1.0) - sg.HOLD0
            ud = np.array([float((K[int(k)]["updelay"] + K[int(k)]["slide"] * h).detach()) for k, h in zip(self.key[s], hx)])
            gain = torch.stack([K[int(k)]["gain"] for k in self.key[s]]) * torch.as_tensor(hx, dtype=F64, device=dev)
            if U is not None:                                                              # (the key-up's gain is a loss: the key's level less it)
                gain = gain - u(s)
            si = torch.as_tensor(s, device=dev)
            t.append(self.up[s] + ud); db.append(st("bdb_u")[si] - gain[:, None]); ph.append(st("bph_u")[si]); tau.append(st("tau")[si])
            noise.append((self.up[s] + ud, fv * 10 ** ((st("nu")[si] - gain[:, None, None]) / 10), sg.NOISE_KU))
        # the pedal's crossings
        if ped is not None:
            te = self.times(x).detach().cpu().numpy()
            for d, hit in ((0, (self.pv[:-1] < 64) & (self.pv[1:] >= 64)), (1, (self.pv[:-1] >= 64) & (self.pv[1:] < 64))):
                w = te[1:][hit]
                w = w[w < end]
                if len(w):
                    e = lambda a: a[None].expand(len(w), *a.shape)
                    t.append(w); db.append(e(ped["body"][d])); ph.append(e(ped["phase"][d])); tau.append(torch.full((len(w),), sg.TAU0, dtype=F64, device=dev))
                    noise.append((w, e(fv * 10 ** (ped["noise"][d] / 10)), sg.NOISE_KU))
        t = np.concatenate(t)
        if tint is not None:
            db = [q + tint["body"] for q in db]
            noise = [(te, v * 10 ** (tint["band"][None, :, None] / 10), kn) for te, v, kn in noise]
            self.ev_src = dict(t=t, db=torch.cat(db).double(), ph=torch.cat(ph).double(), tau=torch.cat(tau).double(), rate=br.double(), f=bf.double(), bc=st("bc").double() if "bc" in Q[0] and sg.BODY_KT is not None else None)
        a = torch.polar(10 ** (torch.cat(db).double() / 20), torch.cat(ph).double())
        n = len(t)
        I = lambda q, d=F64: torch.as_tensor(q, dtype=d, device=dev)
        bc = "bc" in Q[0] and sg.BODY_KT is not None                                        # the strike's body under its own gain curve (spec_gen.BODY_KT); the other events' without
        NK = max(p["kt"].shape[1] if p is not None else 1, len(sg.BODY_KT) if bc else 1)
        if p is not None and p["kt"].shape[1] < NK:
            p = dict(p, **{q: torch.cat([p[q], p[q][:, -1:].expand(-1, NK - p[q].shape[1])], 1) for q in ("kt", "kdb", "krad")})
        z = torch.zeros(n * M, KM - 1, dtype=F64, device=dev)
        ex = lambda q: q.double()[None].expand(n, -1).reshape(-1)[:, None].expand(-1, KM)
        s0 = len(self.member_w)
        b = dict(are=torch.cat([a.real.reshape(-1, 1), z], 1), aim=torch.cat([a.imag.reshape(-1, 1), z], 1), rate=ex(br), f=ex(bf), kdb=torch.zeros(n * M, NK, dtype=F64, device=dev),
                 krad=torch.zeros(n * M, NK, dtype=F64, device=dev), on=I(np.repeat(t, M)), kt=torch.zeros(n * M, NK, dtype=F64, device=dev), nm=I(np.ones(n * M), torch.int64),
                 nk=I(np.ones(n * M), torch.int64), strike=I(s0 + np.repeat(np.arange(n), M), torch.int64))
        if bc:
            nb, kt = len(sg.BODY_KT), np.concatenate([sg.BODY_KT, np.full(NK - len(sg.BODY_KT), sg.BODY_KT[-1])])
            m = self.S * M                                                                 # the strikes come first
            c = st("bc").double()
            c = torch.cat([c, c[:, -1:].expand(-1, NK - nb)], 1).repeat_interleave(M, 0)
            b["kdb"] = torch.cat([c, b["kdb"][m:]])
            b["kt"] = torch.cat([I(kt)[None].expand(m, -1), b["kt"][m:]])
            b["nk"] = torch.cat([torch.full((m,), nb, dtype=torch.int64, device=dev), b["nk"][m:]])
        if sg.FORM["rise"] > 0:
            b = sg.rise_rows(b, torch.cat(tau).double().repeat_interleave(M), sg.FORM["rise"])
        self.ev_w = torch.cat([self.member_w, torch.ones(n, dtype=F64, device=dev)])       # chance()'s weights and parents with the body's events behind the members
        self.ev_parent = torch.cat([self.parent, self.S + torch.arange(n, device=dev)])
        return (b if p is None else {k: torch.cat([p[k], b[k].to(p[k].dtype)]) for k in p}), noise

    def hams(self, nums):
        """[S] s: the strikes' hammer delays at the numbers nums (frozen in music: the designer's answer 4)."""
        with torch.no_grad():
            nums.begin(self.pairs)
            h = np.array([float(nums.at(k, v)["ham"]) for k, v in self.pairs])
        return h[self.pair]


def add_tables(nums):
    """Tables per key at 0 beside a spec_gen.Net fitted without them (its own `resid` form): what the music moves; the network's own numbers stop asking for a gradient."""
    for q in nums.parameters():
        q.requires_grad_(False)
    nums.form["resid"] = True
    for k, ks in nums.st.items():
        for n, shape in (("s", (len(sg.FV), nums.nkv)), ("c", (ks.ncl, len(sg.FV), nums.NKc)), ("k", (3,))):
            nums.r[n + str(k)] = torch.nn.Parameter(torch.zeros(*shape, dtype=F64, device=nums.dev))
    return nums


FLOOR_DB = -74.0                 # the cost's floor (scripts/spec_gen.py FLOOR): the noises' dB are re its variance


def soft_start(statics, keys, dev):
    """The soft pedal's free numbers at their start (nothing beside the soft notes' change): key [keys] (log factor on it), part [partials] (dB at full), band [octave bands] (dB at full)."""
    z = lambda n: torch.zeros(n, dtype=F64, device=dev)
    return dict(key=z(len(keys)), part=z(sum(statics[k].ncl for k in keys)), band=z(sm.NB))


def pedal_rows(nums, dev, db=-300.0):
    """The sustain pedal's own sounds, down and up: a pulse on the shared body modes (dB and phase) and noise (dB re the floor's variance, at NOISE_KU after the crossing). At db: nothing; their
    start is read from the music (the plan, 3f)."""
    M = nums.M
    ph = torch.as_tensor(np.random.default_rng(7).uniform(0, 2 * np.pi, (2, M)), dtype=F64, device=dev)
    return dict(body=torch.full((2, M), float(db), dtype=F64, device=dev), phase=ph, noise=torch.full((2, sg.NB, sg.NKU), float(db), dtype=F64, device=dev))


# ---------------------------------------------------------------- the noise of a window

class _Noise(torch.autograd.Function):
    """level = sum over the (event, band, filter) pieces of cband x the hats x the variances; linear in var, the hats made again for the gradient."""

    @staticmethod
    def forward(ctx, var, op, e, b, f, c0, n, t, knots):
        ctx.a = (op, e, b, f, c0, n, t, knots)
        ctx.shape = var.shape
        out = torch.zeros(op.gr.ntot, dtype=F64, device=var.device)
        for e_, b_, flat, H in op.pieces(e, b, f, c0, n, t, knots):
            out.index_add_(0, flat, (H * var[e_, b_]).sum(1))
        return out

    @staticmethod
    def backward(ctx, g):
        op = ctx.a[0]
        out = torch.zeros(ctx.shape, dtype=F64, device=g.device).reshape(-1, ctx.shape[2])
        for e_, b_, flat, H in op.pieces(*ctx.a[1:]):
            out.index_add_(0, e_ * ctx.shape[1] + b_, H * g.double()[flat][:, None])
        return out.reshape(ctx.shape), *([None] * 8)


class NoiseOp:
    """The expected level of noise events on a grid (spec_gen's: each band's variance straight between knots, smoothed by the filter's energy window and the band's own spread), every event where
    it may reach: a piece (event, band, filter) is followed while the band's variance at a later knot could put over share x the floor in the filter (as the evaluator's plan)."""

    def __init__(self, gr, fl_filter, share=0.01, chunk=1 << 22):
        from scipy.special import erf
        self.gr, self.share, self.chunk, dev = gr, share, chunk, gr.dev
        fc, sf, e = gr.fc[:, None], gr.sf[:, None], sg.NOISE_EDGES
        T = lambda a: torch.as_tensor(a, dtype=F64, device=dev)
        self.cb = T(sf * ev.SQRTPI / SR * 0.5 * (erf((e[None, 1:] - fc) / sf) - erf((e[None, :-1] - fc) / sf)))        # [nf, NB]
        self.s = torch.sqrt(gr.sd_t[:, None] ** 2 / 2 + T(sg.band_sd())[None] ** 2)                                        # [nf, NB] s
        self.fl = T(fl_filter)

    def plan(self, t, var, knots):
        """(event, band, filter, first cell, cells) of the pieces followed."""
        with torch.no_grad():
            kn, dev = torch.as_tensor(knots, dtype=F64, device=self.gr.dev), self.gr.dev
            later = torch.flip(torch.cummax(torch.flip(var.detach().double(), [2]), 2).values, [2])                       # [E, NB, K] the most from knot k on
            thr = self.share * self.fl[:, None] / self.cb.clamp(min=1e-300)                                                # [nf, NB]
            o = []
            for e0 in range(0, len(t), 64):
                L = later[e0:e0 + 64]
                nk = (L[:, None] > thr[None, :, :, None]).sum(3)                                                           # [e, nf, NB] knots up to the last one that counts
                e, f, b = torch.nonzero(nk, as_tuple=True)
                last = kn[(nk[e, f, b] + 1).clamp(max=len(kn) - 1)]                                                        # the knot after it
                hop, te = self.gr.hop_t[f] / SR, torch.as_tensor(t[e0:e0 + 64], dtype=F64, device=dev)[e]
                c0 = torch.ceil((te + kn[0] - 6 * self.s[f, b]) / hop).clamp(min=0)
                c1 = torch.minimum(torch.floor((te + last + 6 * self.s[f, b]) / hop), (self.gr.ncell_t[f] - 1).double())
                k = c1 >= c0
                o.append((e[k] + e0, b[k], f[k], c0[k].long(), (c1 - c0 + 1)[k].long()))
            return tuple(torch.cat(q) for q in zip(*o))

    def pieces(self, e, b, f, c0, n, t, knots):
        cs = torch.cumsum(n, 0)
        a = 0
        while a < len(n):
            z = max(int(torch.searchsorted(cs, cs[a] - n[a] + self.chunk, right=True)), a + 1)
            r, c = ev._expand(c0[a:z], n[a:z])
            if self.mask is not None:                                                      # only the cells wanted
                k = self.mask[self.gr.base_t[f[a:z][r]] + c]
                r, c = r[k], c[k]
            e_, b_, f_ = e[a:z][r], b[a:z][r], f[a:z][r]
            H = sg.hat_basis(c.double() * self.gr.hop_t[f_] / SR - t[e_], self.s[f_, b_], knots) * self.cb[f_, b_][:, None]
            yield e_, b_, self.gr.base_t[f_] + c, H
            a = z

    mask = None                  # [ntot] bool: the cells that are made

    def levels(self, events, mask=None):
        """[ntot] of Window.events()'s list; mask [ntot]: only in these cells (nothing in the others)."""
        out = 0.0
        if mask is not None:
            import copy
            self = copy.copy(self)
            self.mask = mask
        for t, var, knots in events:
            pl = self.plan(t, var, knots)
            if len(pl[0]):
                out = out + _Noise.apply(var.double(), self, *pl, torch.as_tensor(t, dtype=F64, device=self.gr.dev), knots)
        return out if torch.is_tensor(out) else torch.zeros(self.gr.ntot, dtype=F64, device=self.gr.dev)


# ---------------------------------------------------------------- the ring of the free strings

RING_CENTS = 0.0                 # > 0: pairs up to this far apart (cents) at the notes' frequencies are kept with a number each, for strings that the music tunes (Ring.lines)
_PAIRS = {}
GAP = 2.0                        # Hz: partials of two keys this near drive each other (spec_whole.GAP)
RDT = 240                        # samples: the ring's time grid (10 ms, spec_whole.DT)
LEAD_S = 20.0                    # s before the window from which the ring is followed
KN_F = 125.0 * 2 ** (np.arange(0, 79) / 12)                                                # Hz: the knock's energy density is made at these (to 11.3 kHz)


KN_READ = (1650.0, 8600.0)         # Hz: the free strings' partials the knock's slope was read on; outside it is held (let run to 100 Hz it added 50 dB)


def ring_start(npair, nkp, nk, dev, pairs_db=-60.0, knock_db=(-60.0, 0.0)):
    """The ring's numbers (log energy). Pairs: rg overall, rk [keys] the ringing key's, rkp [key pairs], rp [pairs] (a chain: each a deviation under a prior), rw the line's width (log). The
    knock's intake: kg overall, ks the slope an octave from 3 kHz, kk [keys] the ringing key's, kp [keys, keys] (struck, ringing) the pair's. knock_db: the overall and the slope read on the single
    notes' takes against the generator's own knock (scratch/spec_music2/knock_start.py, which also gives kk and kp of the undamped strings); the default: nothing (60 dB under unit intake)."""
    z, c = (lambda *n: torch.zeros(*n, dtype=F64, device=dev)), math.log(10) / 10
    return dict(rg=z(1) + pairs_db * c, rk=z(nk), rkp=z(nkp), rp=z(npair), rw=z(1), kg=z(1) + knock_db[0] * c, ks=z(1) + knock_db[1] * c, kk=z(nk), kp=z(nk, nk))


RING_SD = dict(rdg=1.0, rdk=0.3, rk=6.0, rkp=6.0, rp=6.0, rw=0.3, kk=5.0 * math.log(10) / 10, kp=7.0 * math.log(10) / 10)      # the priors' sds (log energy): the pairs' chain as run N_on's, the knock's as read


def _again(f, *a):
    """f(*a), its workings made again for the gradient and not kept."""
    from torch.utils.checkpoint import checkpoint
    return checkpoint(f, *a, use_reentrant=False) if torch.is_grad_enabled() and any(torch.is_tensor(x) and x.requires_grad for x in a) else f(*a)


def log_modes(e0, r0, U, most=2e7):
    """[rows, n] log of the sum of the modes' powers e0 exp(-2 r0 U) [rows, modes] at the times U [rows, n]; a busy window's rows in pieces (in one: over 1 GB a table)."""
    f = lambda e, r, u: torch.log(torch.einsum("rm,rmu->ru", e, torch.exp(-2 * r[:, :, None] * u[:, None])).clamp(min=1e-300))
    n = max(int(most // (U.shape[1] * e0.shape[1])), 1)
    return f(e0, r0, U) if len(U) <= n else torch.cat([_again(f, *q) for q in zip(e0.split(n), r0.split(n), U.split(n))])


class Ring:
    """The energy of every partial of every string that the strikes' sound sets ringing while its damper is off (spec_whole's ring, its sources from the generator's notes):
        dE_b / dt = - d_b(t) E_b + sum_a s_ab 2 r_b g_ab S_a(t) + sum_i k_ib D_i(f_b) delta(t - t_i),
    d_b twice the partial's own rate r_b (_rates()) while free, the key's release rate rho under the damper, between by the law's contact; S_a the power of a sounding partial a of another key within GAP
    (g_ab = 1 / (1 + (gap / width)^2)); D_i the energy density of strike i's knock (its body pulse and noise) round f_b, on every string but its own. keys: every key of the piano (a string need
    not be struck in the window to ring). Amplitudes: E is a mean power (a tone of amplitude a: a^2 / 2); a cell's level is E / 2 x the filter's response."""

    def __init__(self, w, statics, gr):
        self.w, self.gr, dev = w, gr, w.dev
        self.dev, self.keys = dev, sorted(statics)
        st = statics
        I = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.int64, device=dev)
        T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=F64, device=dev)
        n = np.array([st[k].ncl for k in self.keys])
        self.p0 = np.concatenate([[0], np.cumsum(n)])
        self.f0 = np.concatenate([st[k].fbar for k in self.keys])
        self.kof = np.repeat(np.arange(len(self.keys)), n)
        self.rate = T(np.concatenate([self._rates(st[k]) for k in self.keys]))
        self.pn, self.pB = T(np.concatenate([stretch(st[k])[0] for k in self.keys])), T(np.repeat([stretch(st[k])[1] for k in self.keys], n))
        key = (id(statics), RING_CENTS, GAP)
        if key not in _PAIRS:
            _PAIRS[key] = self._pairs(), statics                                          # the same for every window; statics kept so that its id stays its own
        (A, B, kp, kpi), _ = _PAIRS[key]
        self.npair, self.nkp = len(A), len(kp)
        self.cA, self.cB, self.ckpi = A, B, kpi
        # time
        g0 = math.floor(max(float((w.on.min() if w.S else 0.0)), -LEAD_S) * SR / RDT) * RDT
        self.g0, self.nt = g0, (w.T - g0) // RDT + 1
        self.tg = (g0 + RDT * np.arange(self.nt)) / SR
        at = {k: i for i, k in enumerate(self.keys)}
        self.sk = np.array([at[int(k)] for k in w.key], int)
        held = np.zeros((len(self.keys), self.nt), bool)
        for s in range(w.S):
            held[self.sk[s], (self.tg >= w.on[s]) & (self.tg < w.up[s])] = True
        damped = np.array([st[k].has_law for k in self.keys])
        self.open = torch.as_tensor(held | ~damped[:, None], device=dev)
        self.mi = I(np.clip(np.searchsorted(w.pt, self.tg, side="right") - 1, 0, len(w.pt) - 1))
        # the window's rows -> the piano's partials; the pairs whose sounding key is struck in the window
        self.r_p = I(self.p0[self.sk[w.rs]] + w.rc)
        # each row's power by mode at the hammer (its members together)
        e = torch.zeros(w.R, KM, dtype=F64, device=dev).index_add_(0, w.row, (w.are ** 2 + w.aim ** 2) / 2)
        r = torch.ones(w.R, KM, dtype=F64, device=dev)
        r[w.row] = w.rate
        self.e0, self.r0 = e, r
        self.first = torch.full((w.R,), len(w.row), dtype=torch.int64, device=dev).scatter_reduce_(0, w.row, torch.arange(len(w.row), device=dev), "amin")
        self.kof_t = I(self.kof)
        self.lines(self.f0)

    def _pairs(self):
        """(sounding partial, ringing partial, the key pairs, each pair's key pair): the partials of two keys near enough to count, now or when tuned."""
        o = np.argsort(self.f0)
        A, B, fs = [], [], self.f0[o]
        for i in range(len(o)):
            j = i + 1
            while j < len(o) and fs[j] - fs[i] < max(GAP, fs[i] * (2 ** (RING_CENTS / 1200) - 1)):       # RING_CENTS: the pairs that may come near when the strings are tuned anew, each with its number
                if self.kof[o[i]] != self.kof[o[j]]:
                    A += [o[i], o[j]]; B += [o[j], o[i]]
                j += 1
        A, B = np.array(A, int), np.array(B, int)
        kp, kpi = np.unique(self.kof[A] * 1000 + self.kof[B], return_inverse=True)
        return A, B, kp, kpi

    def lines(self, f):
        """The strings' partials at the frequencies f [partials]: the pairs within GAP of each other, and where each lies on the knock and in the filters."""
        dev, gr = self.dev, self.gr
        I = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.int64, device=dev)
        T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=F64, device=dev)
        self.f = np.asarray(f, float)
        d = np.abs(self.f[self.cA] - self.f[self.cB])
        ci = np.nonzero(d < GAP)[0]
        A, B = self.cA[ci], self.cB[ci]
        self.ci, self.pa, self.pb, self.kpi, self.gap = I(ci), I(A), I(B), I(self.ckpi[ci]), T(d[ci])
        self.use = torch.nonzero(torch.as_tensor(np.isin(self.kof[A], self.sk), device=dev))[:, 0]
        self.src, self.src_l = torch.unique(self.pa[self.use], return_inverse=True)
        self.rows = torch.nonzero(torch.isin(self.r_p, self.src))[:, 0]
        self.rows_l = torch.searchsorted(self.src, self.r_p[self.rows])
        x = np.clip(np.log2(np.maximum(self.f, 1) / KN_F[0]) * 12, 0, len(KN_F) - 1 - 1e-9)
        self.fj, self.fu = I(x.astype(int)), T(x - x.astype(int))
        self.oct = T(np.log2(np.clip(self.f, *KN_READ) / 3000.0))
        fc, sf = gr.fc_t.double(), T(gr.sf)
        self.H = 0.5 * torch.exp(-((T(self.f)[None] - fc[:, None]) / sf[:, None]) ** 2)       # [nf, partials]
        return self

    @staticmethod
    def _rates(ks, v=60, t=(0.27, 0.77)):
        """[ncl] 1 / s: the rate (amplitude) a partial's own energy falls at between t[0] and t[1] after its strike. On the takes a string set ringing by another key dies at 1.07 of it (median of 16
        partials of keys 92-108; the mean of its modes' rates, used before, is too quick: 0.56 of it; scratch/spec_music2/ring_rate.py)."""
        a, w = ks.members(v)
        out = []
        for m in ks.modes:
            e, r = (w[:, None] * np.abs(a[:, m]) ** 2).sum(0), ks.rate[m]
            n = np.exp(-2 * r * t[0])
            q = float((e * n).sum()), float((e * n * np.exp(-2 * r * (t[1] - t[0]))).sum())
            out.append(math.log(q[0] / q[1]) / (2 * (t[1] - t[0])) if q[1] > 0 else float(r.min()))
        return out

    def release(self, nums):
        """[keys] 1 / s: how fast (power) a key's sound goes under its damper: the fall of its law over the first 0.3 s, the mean over its partials and holds."""
        if getattr(self, "_rho", None) is None:
            o = []
            for k in self.keys:
                ks = self.w.st.get(k)
                if ks is None or not ks.has_law:
                    o.append(20.0)
                    continue
                L = np.concatenate([np.zeros(ks.ncl * ks.nh)[:, None], nums.p["ldb" + str(k)].detach().cpu().numpy().reshape(-1, len(ks.dk))[:, 1:]], 1)      # the table itself: key() runs the network again for every key the window does not strike
                o.append(max(-np.mean([np.interp(0.3, ks.dk, q) for q in L]) / 0.3 * math.log(10) / 10, 1.0))
            self._rho = torch.tensor(o, dtype=F64, device=self.dev)
        return self._rho

    def freedom(self, x):
        """[keys, nt] how free each key's string is: held, undamped or the damper off: 1 - the law's contact (at 1 kHz, no tilt, the pedal's delay left out); x's key numbers are the window's keys'."""
        nk = len(self.keys)
        k = torch.zeros(nk, dtype=F64, device=self.dev)
        at = {q: i for i, q in enumerate(self.keys)}
        k = k.index_put((torch.as_tensor([at[q] for q in self.w.keys], device=self.dev),), x["key"])
        c = contact(dict(z=x["z"], tilt=torch.zeros_like(x["tilt"]), key=k), self.w.pv, torch.arange(nk, device=self.dev), torch.full((nk,), 1000.0, dtype=F64, device=self.dev))
        fr = 1 - c[:, self.mi]
        return torch.where(self.open, torch.ones_like(fr), fr)

    def knocks(self, nums, Q):
        """[(key, velocity) pairs, len(KN_F)] each strike's knock: the energy density (two-sided, per Hz) of its body pulse and its strike noise at KN_F, smoothed over +-2 semitones (as it was read)."""
        M, dev = nums.M, self.dev
        bf, br = nums.body()
        t = torch.arange(0, int(0.15 * SR), 2, dtype=F64, device=dev) / SR                 # to 6 kHz straight; above it the body has no modes
        tau = torch.stack([q["tau"] for q in Q]).double()[:, None]
        a = torch.polar(10 ** (torch.stack([q["bdb_s"] for q in Q]).double() / 20), torch.stack([q["bph_s"] for q in Q]).double())
        y = a @ torch.exp(torch.complex(-br.double()[:, None] * t, ev.TWO_PI * bf.double()[:, None] * t)) * (1 - torch.exp(-t[None] / tau)) ** max(sg.FORM["rise"], 0)
        if "bc" in Q[0] and sg.BODY_KT is not None:
            kt = torch.as_tensor(sg.BODY_KT, dtype=F64, device=dev)
            j = torch.clamp(torch.searchsorted(kt, t, right=True) - 1, 0, len(kt) - 2)
            u = torch.clamp((t - kt[j]) / (kt[j + 1] - kt[j]), 0, 1)
            c = torch.stack([q["bc"] for q in Q]).double()
            y = y * 10 ** ((c[:, j] * (1 - u) + c[:, j + 1] * u) / 20)
        f = torch.as_tensor(KN_F, dtype=F64, device=dev)
        X = y @ torch.exp(torch.complex(torch.zeros_like(t)[:, None], -ev.TWO_PI * t[:, None] * f[None])) * (2 / SR) / 2
        D = X.real ** 2 + X.imag ** 2
        kn = np.asarray(sg.NOISE_KS)
        span = torch.as_tensor((kn[2:] - kn[:-2]) / 2, dtype=F64, device=dev)
        var = sg.tie_knots(sg.floor_var(FLOOR_DB) * 10 ** (torch.stack([q["ns"] for q in Q]).double() / 10), sg.NOISE_KS)
        g2 = torch.as_tensor(sg.band_gains(KN_F) ** 2, dtype=F64, device=dev)                 # [NB, F]
        D = D + (var @ span) @ g2 / SR
        n = torch.arange(len(KN_F), device=dev)
        S = ((n[:, None] - n[None]).abs() <= 2).double()
        return D @ (S / S.sum(0, keepdim=True))

    def powers(self, p, every=False):
        """(every: [the piano's partials, nt] of all that the window strikes.) [sources, nt] the power of every sounding partial that has a partner (its strikes summed): each row's modes' powers under its gain (p: build()'s), straight in dB between four points a stretch of its curve."""
        w = self.w
        r, rl, ns = (torch.arange(w.R, device=self.dev), self.r_p, len(self.f)) if every else (self.rows, self.rows_l, len(self.src))
        if not len(r):
            return torch.zeros(ns, self.nt, dtype=F64, device=self.dev)
        kdb = p["kdb"][self.first[r], :w.Ut.shape[1]].double()                              # the members share their row's curve: one of them, or the gradient comes once a member
        rs = w.r_s[r]
        fine = lambda a: torch.cat([(a[:, :-1, None] + (a[:, 1:] - a[:, :-1])[:, :, None] * h).reshape(len(a), -1), a[:, -1:]], 1)
        h = torch.tensor([0.0, 0.25, 0.5, 0.75], dtype=F64, device=self.dev)                  # three points more between two knots: the modes' sum bends there (1.5 dB over without them)
        U, kdb = fine(w.Ut[rs]), fine(kdb)
        L = log_modes(self.e0[r], self.r0[r], U) + kdb * (math.log(10) / 10)
        last = 4 * (w.nUt[rs] - 1)[:, None]
        rm = torch.where(self.e0[r] > 0, self.r0[r], torch.full_like(self.r0[r], 1e9)).min(1).values[:, None]
        out = torch.zeros(ns, self.nt, dtype=F64, device=self.dev)
        tg = torch.as_tensor(self.tg, dtype=F64, device=self.dev)
        def piece(Lq, q):                                                                  # [rows, nt] the power of the rows q
            since = tg[None] - w.ont[rs[q]][:, None]
            tau = torch.clamp(since, min=0)                                                # before the strike: its start, zeroed below (run back along the curve it is inf, and inf x 0 in the gradient)
            j = torch.minimum(torch.clamp(torch.searchsorted(U[q].contiguous(), tau.contiguous(), right=True) - 1, min=0), last[q])
            j1 = torch.minimum(j + 1, last[q])
            a, b = torch.gather(U[q], 1, j), torch.gather(U[q], 1, j1)
            u = torch.where(b > a, (tau - a) / torch.where(b > a, b - a, torch.ones_like(a)), torch.zeros_like(a))
            v = torch.gather(Lq, 1, j) * (1 - u) + torch.gather(Lq, 1, j1) * u - 2 * rm[q] * torch.clamp(tau - a, min=0) * (j == last[q])
            return torch.where(since >= 0, torch.exp(v), torch.zeros_like(v))
        for q in torch.arange(len(r), device=self.dev).split(max(int(5e6 // self.nt), 1)):
            out = out.index_add(0, rl[q], _again(piece, L[q], q))
        return out

    def energy(self, n, x, nums, Q, p, parts=("pairs", "knock"), ctx=None, taps=None):
        """[partials, nt] every string partial's ringing power on the grid at the numbers n (ring_start's)."""
        rb = self.rate
        d = self.freedom(x)[self.kof_t]
        rho = self.release(nums)[self.kof_t]
        if "spk_all" in x:                                                                 # the damper's speed: at 1 the release as it was; towards 0 (no damper) the string's own decay
            v = torch.exp(x["spd"] + x["spk_all"])[self.kof_t]
            rho = rho * v + 2 * rb * (1 - v.clamp(max=1.0))
        free, damp = 2 * rb, rho
        if "rdg" in n:                                                                     # another piano: how fast a ringing string dies, free and damped: the piano's two log factors and every key's two
            free = free * torch.exp(n["rdg"][0] + n["rdk"][self.kof_t, 0])
            damp = damp * torch.exp(n["rdg"][1] + n["rdk"][self.kof_t, 1])
        eff = d * free[:, None] + (1 - d) * damp[:, None]
        dt = RDT / SR
        In = torch.zeros(len(self.f), self.nt, dtype=F64, device=self.dev)
        if "pairs" in parts and len(self.use):
            c = self.use
            b = self.pb[c]
            ls = n["rg"] + n["rk"][self.kof_t[b]] + n["rkp"][self.kpi[c]] + n["rp"][self.ci[c]]
            g = 1 / (1 + (self.gap[c] / (torch.exp(n["rw"]) * rb[b] / ev.TWO_PI)) ** 2)
            S = self.powers(p)
            for q in torch.arange(len(c), device=self.dev).split(max(int(2e7 // self.nt), 1)):
                In = In.index_add(0, b[q], (torch.exp(ls[q]) * 2 * rb[b[q]] * g[q])[:, None] * S[self.src_l[q]] * dt)
        if "knock" in parts and self.w.S:
            D = self.knocks(nums, Q)[torch.as_tensor(self.w.pair, device=self.dev)]
            t = (self.w.ont.detach().cpu().numpy() * SR - self.g0) / RDT
            ok = np.nonzero((t >= 0) & (t < self.nt - 1))[0]
            if len(ok):
                o = torch.as_tensor(ok, device=self.dev)
                Dp = D[o][:, self.fj] * (1 - self.fu) + D[o][:, self.fj + 1] * self.fu                # [strikes, partials]
                sk = torch.as_tensor(self.sk[ok], device=self.dev)
                lk = n["kg"] + n["ks"] * self.oct[None] + n["kk"][self.kof_t][None] + n["kp"][sk][:, self.kof_t]
                v = torch.exp(lk) * Dp * (sk[:, None] != self.kof_t[None])
                In = In.index_add(1, torch.as_tensor(np.ceil(t[ok]).astype(int), device=self.dev), v.T)
        if taps is not None:
            taps["in"] = In.detach()
        if ctx is not None:                                                                # the network: factors on what a string takes in and on its decay
            In, eff = In * ctx["intake"], eff * ctx["decay"]
        C = torch.cumsum(eff * dt, 1)
        C = C - C[:, :1]
        return torch.exp(torch.logcumsumexp(torch.log(In.clamp(min=1e-290)) + C, 1) - C)

    def levels(self, E):
        """[ntot] the cells' levels of the energies E [partials, nt] (read at the cell's time, straight between the grid's steps)."""
        L = self.H @ E                                                                      # [nf, nt]
        fi = torch.as_tensor(self.gr.fi, device=self.dev)
        y = (torch.as_tensor(self.gr.t, dtype=F64, device=self.dev) * SR - self.g0) / RDT
        j = torch.clamp(torch.floor(y).long(), 0, self.nt - 2)
        u = torch.clamp(y - j, 0, 1)
        return L[fi, j] * (1 - u) + L[fi, j + 1] * u

    @staticmethod
    def prior(n):
        """(the ring's numbers' prior, in units of a squared sd over 2)"""
        return sum(((n[q] / s) ** 2).sum() for q, s in RING_SD.items()) / 2


# ---------------------------------------------------------------- the context networks (no sound of their own)

NET_IN = ("partial's frequency", "velocity", "soft pedal at the strike", "time since the strike", "key held", "time since the key-up", "sustain's value", "its change over 40 ms", "time since it last went down",
          "time since it last came up", "the law's contact", "old sound of the partial over the new", "free matching strings", "other sounding partials within 2 Hz over this one", "gap to the nearest of them",
          "time since its key was struck")                                                 # and the key's vector of the notes' network (frozen)
RNET_IN = ("partial's frequency", "how free its string is", "sustain's value", "its change over 40 ms", "what flows into it")     # and the key's vector
HID, FMAX, RSTEP = 32, 2.0, 4     # two hidden layers of HID; a factor exp(FMAX tanh(u)), 1/7.4 .. 7.4; the ringing partials' network every RSTEP-th step of the ring's grid (40 ms), held between


def net_start(kdim, dev, seed=20261215):
    """net and rnet (vectors of weights, spec_whole._net's layout): hidden layers at random, the last layers 0: they change nothing."""
    r, o = np.random.default_rng(seed), {}
    for n, (i, k) in dict(net=(len(NET_IN) + kdim, 3), rnet=(len(RNET_IN) + kdim, 2)).items():
        w = [r.normal(0, 1 / math.sqrt(i), i * HID), np.zeros(HID), r.normal(0, 1 / math.sqrt(HID), HID * HID), np.zeros(HID), np.zeros(HID * k + k)]
        o[n] = torch.as_tensor(np.concatenate(w), dtype=F64, device=dev)
    return o


def _lt(t):
    """A time since something (s) as an input; never (inf): 60 s."""
    return torch.log1p(torch.clamp(t, 0, 60) / 0.05) / 4


NET_SD = dict(dl=1.0, phi=0.1, psi=0.2, intake=0.5, decay=0.2)      # the sds of the networks' means per (key, partial): dB, then log factors (mine: each about the size a table moves at its own prior)


class Context:
    """The two networks' inputs for a Song at the current numbers (made at place(), without a gradient) and what they set:
      struck(m)   for every (strike, partial): dl, a change of its level (dB) from the strike on; phi, a factor on its own decay; psi, a factor on the damper's clock, both from each of its curve's knots
                  to the next, from the state at the first: nothing ahead of a moment is used;
      ringing(m)  for every string's partial on the ring's grid: intake and decay, factors.
    The struck partials' act at the knots the curves have (dense after the strike and the key-up, at the pedal's moves, then 1, 2, 4 .. s), not on a grid of their own."""

    def __init__(self, song, m):
        from .spec_whole import _net
        self.net = _net
        w, R, dev = song.win, song.ring, song.gr.dev
        self.R = R
        with torch.no_grad():
            x, pp, sf = m.window(w)
            p, Q = w.build(m.nums, x, pp, sf)
            taps = {}
            R.energy(m.ring, x, m.nums, Q, p, taps=taps)
            S = torch.zeros(len(R.f), R.nt, dtype=F64, device=dev)
            S[R.src] = R.powers(p)
            T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=F64, device=dev)
            ek = (m.nums.ek if getattr(m.nums, "free", None) is None else m.nums.free["ek"]).detach().double()      # the key's vector as the notes have it: an input, not what the music makes of it
            kx = torch.as_tensor([m.nums.kix[k] for k in R.keys], device=dev)
            fq = torch.log2(T(np.maximum(R.f, 1)) / 440) / 4
            # the times: every strike's knots
            t = w.ont[:, None] + w.Ut                                                      # [S, NU]
            pt, pv = T(w.pt), T(w.pv)
            ped = lambda q: pv[torch.clamp(torch.searchsorted(pt, q.contiguous(), right=True) - 1, min=0)]
            cross = lambda a: pt[1:][a]
            dn, upc = cross((pv[:-1] < 64) & (pv[1:] >= 64)), cross((pv[:-1] >= 64) & (pv[1:] < 64))

            def since(e, q):
                if not len(e):
                    return torch.full_like(q, 60.0)
                j = torch.searchsorted(e, q.contiguous(), right=True) - 1
                return torch.where(j >= 0, q - e[j.clamp(min=0)], torch.full_like(q, 60.0))
            up = T(np.minimum(w.up, 1e9))[:, None]
            held = t < up
            v = ped(t)
            c = contact(dict(x, tilt=torch.zeros_like(x["tilt"])), w.pv, torch.arange(len(w.keys), device=dev), torch.full((len(w.keys),), 1000.0, dtype=F64, device=dev))
            ki = torch.as_tensor(w.ki, device=dev)
            ct = c[ki][torch.arange(w.S, device=dev)[:, None], torch.clamp(torch.searchsorted(pt, t.contiguous(), right=True) - 1, min=0)]
            ct = torch.where(held | ~torch.as_tensor(w.damped, device=dev)[:, None], torch.zeros_like(ct), ct)
            Xs = torch.stack([_lt(w.Ut), held.double(), _lt(torch.where(held, torch.zeros_like(t), t - up)), v / 127, (v - ped(t - 0.04)) / 64, _lt(since(dn, t)), _lt(since(upc, t)), ct], 2)      # [S, NU, 8]
            # each row: the old sound of its partial at the strike (the key's strikes before, as the model has them) over its own
            rs, rp = w.r_s, R.r_p
            own0 = R.e0.sum(1)
            g = lambda q: torch.clamp(torch.floor((q * SR - R.g0) / RDT).long(), 0, R.nt - 1)      # the grid's step at or before a time
            gi = g(t)
            prev = np.full(w.S, -1)
            for k in np.unique(w.key):
                i = np.nonzero(w.key == k)[0]
                i = i[np.argsort(w.on[i])]
                prev[i[1:]] = i[:-1]
            pr = torch.as_tensor(prev, device=dev)[rs]
            rc = torch.as_tensor(w.rc, device=dev)
            r0 = torch.as_tensor(w.r0, device=dev)
            j = torch.where(pr >= 0, r0[pr.clamp(min=0)] + rc, torch.zeros_like(rc))        # the row of the same partial in the strike before
            first = R.first
            K = p["kdb"][first, :w.Ut.shape[1]]
            tau = (w.ont[rs] - w.ont[rs[j]])                                                 # s after that strike's hammer
            q = torch.clamp(torch.searchsorted(w.Ut[rs[j]].contiguous(), tau[:, None].contiguous(), right=True) - 1, min=0)
            old = (R.e0[j] * torch.exp(-2 * R.r0[j] * tau.clamp(min=0)[:, None])).sum(1) * 10 ** (K[j].gather(1, q)[:, 0] / 10)
            old = torch.where(pr >= 0, torch.log10((old + 1e-14) / (own0 + 1e-14)).clamp(-6, 2) / 3, torch.full_like(old, -2.0))
            # the other strings at every knot: its partners' freedom, their sound over its own, the nearest sounding one
            fr = R.freedom(x)
            n = len(R.f)
            nf = torch.zeros(n, R.nt, dtype=F64, device=dev)
            oth, gap, tk = torch.zeros_like(nf), torch.full_like(nf, 1.5 * GAP), torch.full_like(nf, 60.0)
            tg = T(R.tg)
            last = torch.stack([since(T(np.sort(w.on[R.sk == i])), tg) for i in range(len(R.keys))])      # [keys, nt] s since a key was struck
            mine = torch.unique(rp)
            c_ = torch.nonzero(torch.isin(R.pa, mine))[:, 0]
            for b in c_.split(max(int(2e7 // R.nt), 1)):
                A, B = R.pa[b], R.pb[b]
                nf.index_add_(0, A, fr[R.kof_t[B]])
                oth.index_add_(0, A, S[B])
                gap.scatter_reduce_(0, A[:, None].expand(-1, R.nt), torch.where(S[B] > 1e-10, R.gap[b][:, None].expand(-1, R.nt), torch.full_like(S[B], 1.5 * GAP)), "amin")
            for b in c_.split(max(int(2e7 // R.nt), 1)):
                A, B = R.pa[b], R.pb[b]
                tk.scatter_reduce_(0, A[:, None].expand(-1, R.nt), torch.where((S[B] > 1e-10) & (R.gap[b][:, None] <= gap[A] + 1e-12), last[R.kof_t[B]], torch.full_like(S[B], 60.0)), "amin")
            at = lambda M: M[rp[:, None], gi[rs]]
            me = torch.einsum("rm,rmk->rk", R.e0, torch.exp(-2 * R.r0[:, :, None] * w.Ut[rs][:, None])) * 10 ** (K / 10)
            Xp = torch.stack([at(nf) / 10, torch.log10((at(oth) + 1e-14) / (me + 1e-14)).clamp(-6, 6) / 3, at(gap) / GAP, _lt(at(tk))], 2)      # [R, NU, 4]
            vel, soft = T(w.vel)[rs] / 127, w.q_t[rs]
            self.Xl = torch.cat([torch.stack([fq[rp], vel, soft], 1), ek[kx][torch.as_tensor(R.kof, device=dev)[rp]]], 1)      # what does not change along a row
            self.Xt = torch.cat([Xs[rs], old[:, None, None].expand(-1, Xp.shape[1], 1), Xp], 2)
            self.rate = R.rate[rp]
            # the ringing partials
            tr = torch.arange(0, R.nt, RSTEP, device=dev)
            vr = ped(tg[tr])
            dv = (vr - ped(tg[tr] - 0.04)) / 64
            e = lambda a: a[None].expand(n, -1)
            infl = (torch.log10(taps["in"][:, tr] + 1e-14) + 6) / 3
            self.Rl = torch.cat([fq[:, None], ek[kx][R.kof_t]], 1).float()
            self.Rt = torch.stack([fr[R.kof_t][:, tr], e(vr / 127), e(dv), infl], 2).float()
            self.ix = torch.arange(R.nt, device=dev) // RSTEP

    def struck(self, m):
        n, k = self.Xt.shape[:2]
        d = self.Xt.shape[2] + self.Xl.shape[1]

        def piece(w, i):                                                                   # rows i; its workings made again for the gradient (in one piece, in double: over 5 GB for 1000 strikes)
            X = torch.cat([self.Xt[i].float(), self.Xl[i][:, None].expand(-1, k, -1).float()], 2).reshape(len(i) * k, -1)
            return self.net(w, X, (d, HID, HID, 3)).double().reshape(len(i), k, 3)
        u = torch.cat([_again(piece, m.net["net"].float(), i) for i in torch.arange(n, device=self.Xt.device).split(max(1 << 18, k) // k)])
        self.u = u
        return dict(dl=u[:, 0, 0] * 10 / math.log(10), phi=torch.exp(FMAX * torch.tanh(u[..., 1])), psi=torch.exp(FMAX * torch.tanh(u[..., 2])), rate=self.rate)

    def ringing(self, m, w=None):
        """w: other weights than m's (the ring held at its start on damped strings): nothing is kept for prior()."""
        n, k = self.Rt.shape[:2]
        o = []
        for a in torch.arange(n, device=self.Rt.device).split(512):
            X = torch.cat([self.Rt[a], self.Rl[a][:, None].expand(-1, k, -1)], 2).reshape(len(a) * k, -1)
            o.append(self.net((m.net["rnet"] if w is None else w).float(), X, (X.shape[1], HID, HID, 2)).double().reshape(len(a), k, 2))
        v = torch.cat(o)
        if w is None:
            self.v = v
        u = torch.exp(FMAX * torch.tanh(v))[:, self.ix]
        return dict(intake=u[..., 0], decay=u[..., 1])

    def prior(self):
        """What the networks set over a window, on average for each (key, partial), held at 0: a constant belongs to the tables, the networks say how a moment differs. In a squared sd over 2; from the
        last struck() and ringing() (with their gradient)."""
        rp = self.R.r_p
        n = torch.zeros(len(self.R.f), dtype=F64, device=rp.device).index_add(0, rp, torch.ones_like(self.rate))
        a = torch.stack([self.u[:, 0, 0] * 10 / math.log(10) / NET_SD["dl"], FMAX * torch.tanh(self.u[..., 1]).mean(1) / NET_SD["phi"], FMAX * torch.tanh(self.u[..., 2]).mean(1) / NET_SD["psi"]], 1)
        a = torch.zeros(len(n), 3, dtype=F64, device=rp.device).index_add(0, rp, a.double())[n > 0] / n[n > 0][:, None]
        b = (FMAX * torch.tanh(self.v)).mean(1) / torch.as_tensor([NET_SD["intake"], NET_SD["decay"]], dtype=F64, device=rp.device)
        return ((a ** 2).sum() + (b ** 2).sum()) / 2


# ---------------------------------------------------------------- the whole model's numbers and one window's cost

LATE_HELD = 1.0                  # s: the music's table corrections of the gain curve at knots from here on are held at 0; dec carries a slow change (it has no velocity axis and reaches past the last knot)


PRIOR_SD = {"table": 0.3, "step": 0.15, "pp.dec": 0.1, "pp.dmp": 0.3, "pp.shp": 0.5, "sf.key": 0.3, "sf.part": 3.0, "sf.late": 3.0, "sf.band": 3.0, "x.z": 5.0, "x.tilt": 1.0, "x.key": 1.0, "x.delay": 0.01, "x.ham": 3.0,
            "x.spd": 1.0, "x.spk": 1.0, "x.cents": 15.0, "x.strc": 0.5,
            "ped.body": 10.0, "ped.phase": 3.0, "ped.noise": 10.0,
            # the notes' network for another piano: a key's vector by about the step to its neighbour (0.33 a number), the last layers by what moves an output by 10 dB (one over the hidden layer's size), the body's
            # modes' log frequencies and log rates by a tenth, the gain free
            "n.gain": 30.0, "n.ek": 0.33, "n.curve_w": 1.0, "n.curve_b": 1.0, "n.strike_w": 0.13, "n.strike_b": 1.0, "n.keyh_w": 0.15, "n.keyh_b": 1.0, "n.bfl": 0.1, "n.blr": 0.1}      # mine, to be set by the planted piano: 0.3 of a table is 3 dB


class Numbers:
    """What the music moves: t (a dict of leaves, by group.name): the tables beside the notes' network (add_tables), the law x, the per-partial pp, the soft pedal sf, the pedal's rows ped, the
    ring's ring. Everything the parts need under the same names."""

    def __init__(self, nums, keys_all, ring, dev, net=True, another=False):
        """another: another piano's music: the notes' network is free (spec_gen.Net.free_net) beside its tables."""
        self.another = another
        if another:
            ring = dict(ring, rdg=torch.zeros(2, dtype=F64, device=dev), rdk=torch.zeros(len(keys_all), 2, dtype=F64, device=dev))
        self.net = net_start(nums.ek.shape[1], dev) if net else {}
        self.nums, self.keys, self.dev, st = nums, list(keys_all), dev, nums.st
        if not nums.form["resid"]:
            add_tables(nums)
        self.x, self.pp, self.sf, self.ped, self.ring = law_start(self.keys, dev), per_partial(st, self.keys, dev), soft_start(st, self.keys, dev), pedal_rows(nums, dev), ring
        self.leaves()

    def leaves(self):
        self.t = {}
        for g in ("x", "pp", "sf", "ped", "ring", "net"):
            d = getattr(self, g)
            for q in d:
                d[q] = d[q].detach().clone().requires_grad_(True)
                self.t[g + "." + q] = d[q]
        for q, v in self.nums.r.items():
            self.t["r." + q] = v
        if self.another:
            for q, v in self.nums.free_net().items():
                self.t["n." + q] = v
        return self

    def window(self, w):
        """(x, pp, sf) for the window's own keys (its key and partial numbering), cut from the piano's."""
        at = {k: i for i, k in enumerate(self.keys)}
        n = np.array([self.nums.st[k].ncl for k in self.keys])
        p0 = np.concatenate([[0], np.cumsum(n)])
        ki = torch.as_tensor([at[k] for k in w.keys], device=self.dev)
        pi = torch.as_tensor(np.concatenate([np.arange(p0[at[k]], p0[at[k] + 1]) for k in w.keys]), device=self.dev)
        return (dict(self.x, key=self.x["key"][ki], ham=self.x["ham"][ki], spk=self.x["spk"][ki], cents=self.x["cents"][ki], strc=self.x["strc"][ki], spk_all=self.x["spk"]), {q: v[pi] for q, v in self.pp.items()}, dict(key=self.sf["key"][ki], part=self.sf["part"][pi], band=self.sf["band"], **({"late": self.sf["late"][pi]} if "late" in self.sf else {})))

    def prior(self, sd=None):
        """What holds the piano's numbers at their start, in a squared sd over 2 (PRIOR_SD; sd: others for some); the networks' is Context.prior, a window's. The tables are in the network's own units
        (10 dB, 1 ms, 1 rad). The start of the ring and of the pedal's rows is where they are held at: what was read from the music."""
        S = PRIOR_SD | (sd or {})
        if not hasattr(self, "at0"):
            self.at0 = {q: v.detach().clone() for q, v in self.t.items() if q.split(".")[0] in ("x", "ped", "ring", "n")}
        out = 0.0
        for q, v in self.t.items():
            g, n = q.split(".")
            if g == "r":
                out = out + (v ** 2).sum() / S["table"] ** 2
                if n[0] in "sc":                                                           # smooth along the velocity: its steps
                    out = out + (torch.diff(v, dim=0 if n[0] == "s" else 1) ** 2).sum() / S["step"] ** 2
            elif g in ("pp", "sf"):
                out = out + ((v / S[q]) ** 2).sum()
            elif g in ("x", "n"):
                out = out + (((v - self.at0[q]) / S[q]) ** 2).sum()
            elif g == "ped":
                out = out + (((v - self.at0[q]) / S[q]) ** 2).sum()
            elif g == "ring" and n in RING_SD:
                out = out + (((v - self.at0[q]) / RING_SD[n]) ** 2).sum()
        return out / 2

    def hold(self):
        """Takes the gradient off what is held: the curves' table corrections at the late knots; with `tunable` ([keys] bool) set, the tuning of the keys outside it: without a place found by a scan a
        gradient would slide their partials to where they are charged least."""
        for q in ("cents", "strc") if getattr(self, "tunable", None) is not None else ():
            if self.x[q].grad is not None:
                self.x[q].grad[~torch.as_tensor(self.tunable, device=self.dev)] = 0
        for k, ks in self.nums.st.items():
            g = self.nums.r["c" + str(k)].grad
            if g is not None:
                g[:, :, :self.nums.NK][:, :, torch.as_tensor(np.concatenate([ks.kt[0], np.full(self.nums.NK - ks.kt.shape[1], np.inf)]) >= LATE_HELD, device=g.device)] = 0


class WindowEvaluator(ev.Evaluator):
    """spec_eval's evaluator with the plan made `rows` partials at a time: the same plan (every partial's cells are its own), without a partial x filter table of the whole window (over 8 GB for 300 strikes)."""
    rows = 1 << 14

    def tiled(self, p, tiles):
        """by_tile(plan(p), tiles), each slice cut to the tiles as it is made: the whole plan of a busy window (5e7 pairs) is never there."""
        o = []
        for a in range(0, len(p["strike"]), self.rows):
            q = ev.plan({k: v[a:a + self.rows] for k, v in p.items()}, self.gr, self.fl_f, self.share, self.edge_sd, self.spread)
            if len(q[0]):
                q = ev.restrict((*q[:4], torch.zeros_like(q[0]), 0), self.gr, tiles)
                o.append((q[0] + a, *q[1:4]))
        pi, fi, c0, c1 = (torch.cat(x) for x in zip(*o))
        nt = int(self.gr.ncell_t.max()) // tiles[2] + 1
        g = p["strike"][pi].long() * nt + c0 // tiles[2]
        i = torch.argsort(pi, stable=True)
        i = i[torch.argsort((g * self.gr.nf + fi)[i], stable=True)]
        u, inv = torch.unique_consecutive(g[i], return_inverse=True)
        return pi[i], fi[i], c0[i], c1[i], inv, len(u)

    def plan(self, p):
        n, o = len(p["strike"]), []
        for a in range(0, n, self.rows):
            q = ev.plan({k: v[a:a + self.rows] for k, v in p.items()}, self.gr, self.fl_f, self.share, self.edge_sd, self.spread)
            o.append((q[0] + a, *q[1:]))
        pi, fi, c0, c1 = (torch.cat(x) for x in zip(*o))
        i = torch.argsort(pi, stable=True)                                                 # as one table gives them: by partial, then by strike and filter
        i = i[torch.argsort(p["strike"][pi[i]] * self.gr.nf + fi[i], stable=True)]
        pi, fi, c0, c1 = pi[i], fi[i], c0[i], c1[i]
        u, inv = torch.unique_consecutive(p["strike"][pi], return_inverse=True)
        self.last_plan, self.stats = (pi, fi), dict(pairs=len(pi), terms=int((c1 - c0 + 1).sum()), strikes=len(u))
        return pi, fi, c0, c1, inv, len(u)


def by_tile(pl, gr, tiles):
    """restrict() with a strike's cells in every tile as a strike of their own: the kernel keeps a strike's outputs in a filter from its first cell to its last, the tiles left out between them too, and
    cut like this only the sampled ones. A cell is in one tile, so each strike's outputs there and the levels are the same."""
    n = 1 << 22                                                                            # pairs at a time: the pairs x their tiles in one piece ran the card out for the busiest windows
    pi, fi, c0, c1, inv = (torch.cat(q) for q in zip(*(ev.restrict((*(v[a:a + n] for v in pl[:5]), pl[5]), gr, tiles)[:5] for a in range(0, max(len(pl[0]), 1), n))))
    t = c0 // tiles[2]
    nt = int(gr.ncell_t.max()) // tiles[2] + 1
    o = torch.argsort((inv * nt + t) * gr.nf + fi, stable=True)
    pi, fi, c0, c1 = pi[o], fi[o], c0[o], c1[o]
    u, inv = torch.unique_consecutive((inv * nt + t)[o], return_inverse=True)
    return pi, fi, c0, c1, inv, len(u)


TINY = 1e-3                      # a strike member's output under this share of the level in its cell is not followed on its own for the bias: its power counts as noise (many small ones at random phases are)


def _groups(p, pl, limit, nf, most=2e7):
    """[(rows, knots, pairs from, pairs to)] whole strikes in their order, rows x knots under `limit` and the outputs the kernel keeps under `most` (a strike alone may be over)."""
    st, nk = p["strike"], p["nk"]
    n = int(st.max()) + 1
    cnt = torch.zeros(n, dtype=torch.int64, device=st.device).index_add_(0, st, torch.ones_like(st)).cpu().numpy()
    mx = torch.zeros(n, dtype=torch.int64, device=st.device).scatter_reduce_(0, st, nk, "amax").cpu().numpy()
    u, gi = torch.unique_consecutive(pl[4] * nf + pl[1], return_inverse=True)               # (strike in a tile, filter): the kernel keeps its cells from the first to the last
    a = torch.full((len(u),), 1 << 40, dtype=torch.int64, device=st.device).scatter_reduce_(0, gi, pl[2], "amin")
    b = torch.zeros(len(u), dtype=torch.int64, device=st.device).scatter_reduce_(0, gi, pl[3], "amax")
    own = torch.zeros(len(u), dtype=torch.int64, device=st.device).scatter_(0, gi, st[pl[0]])
    z = torch.zeros(n, dtype=torch.int64, device=st.device).index_add_(0, own, b - a + 1).cpu().numpy()
    cuts, r, k, q = [0], 0, 0, 0
    for i in range(n):
        if r and ((r + cnt[i]) * max(k, mx[i]) > limit or q + z[i] > most):
            cuts.append(i)
            r, k, q = 0, 0, 0
        r, k, q = r + cnt[i], max(k, mx[i]), q + z[i]
    cuts.append(n)
    b = torch.searchsorted(st[pl[0]].contiguous(), torch.as_tensor(cuts, device=st.device)).tolist()          # the pairs are sorted by strike
    return [(torch.nonzero((st >= a0) & (st < a1))[:, 0], int(mx[a0:a1].max()), b0, b1) for a0, a1, b0, b1 in zip(cuts[:-1], cuts[1:], b[:-1], b[1:]) if b1 > b0]


def _group(p, pl, g):
    """One group's numbers (its curves cut to its own longest) and plan."""
    rows, K, b0, b1 = g
    at = torch.full((len(p["strike"]),), -1, dtype=torch.int64, device=rows.device)
    at[rows] = torch.arange(len(rows), device=rows.device)
    u, inv = torch.unique_consecutive(pl[4][b0:b1], return_inverse=True)                    # the plan's own numbers: a strike, or a strike in a tile (by_tile)
    return {k: (v[rows][:, :K] if k in ("kdb", "krad", "kt") else v[rows]) for k, v in p.items()}, (at[pl[0][b0:b1]], pl[1][b0:b1], pl[2][b0:b1], pl[3][b0:b1], inv, len(u))


class _Strikes(torch.autograd.Function):
    """The levels of the strikes, a group at a time; nothing of a group is kept for the gradient, which makes its forward pass again (a busy window's workings in one piece: over 14 GB)."""

    @staticmethod
    def forward(ctx, cfg, *num):
        evl, p, pl, limit, tiny, under, out = cfg
        p = dict(p, **dict(zip(ev.NAMES, num)))
        ctx.cfg, ctx.groups = (evl, p, pl), _groups(p, pl, limit, evl.gr.nf)
        E, o = torch.zeros(evl.gr.ntot, dtype=F64, device=num[0].device), []
        for g in ctx.groups:
            e, s, f, z = strikes_out(evl, *_group(p, pl, g), False)
            E += e.double()
            if tiny > 0:
                k = z.real ** 2 + z.imag ** 2 > tiny * (e.double() + under).float()[f]
                s, f, z = s[k], f[k], z[k]
            o.append((s.to(torch.int32), f.to(torch.int32), z))
        s, f, z = (torch.cat(x) for x in zip(*o))
        out += [s.long(), f.long(), z]
        return E

    @staticmethod
    def backward(ctx, G):
        evl, p, pl = ctx.cfg
        o = {n: torch.zeros_like(p[n]) for n in ev.NAMES}
        for g in ctx.groups:
            q, pg = _group(p, pl, g)
            q = {k: (v.detach().clone().requires_grad_(True) if k in ev.NAMES else v) for k, v in q.items()}
            with torch.enable_grad():
                e = ev.fused3_levels(q, evl.gr, pg, evl.N, evl.edge_sd) if evl.fused == 3 and q["are"].is_cuda else strikes_out(evl, q, pg, True)[0]
                (e.double() * G).sum().backward()
            for n in ev.NAMES:
                if q[n].grad is not None:
                    if n in ("kdb", "krad"):
                        o[n][g[0], :g[1]] = q[n].grad.to(o[n].dtype)
                    else:
                        o[n][g[0]] = q[n].grad.to(o[n].dtype)
        del p, pl, g, q, pg, e
        ctx.cfg = ctx.groups = None                                                        # the window's tables (2-3 GB) are not needed while the rows' own gradient is made
        return (None, *(o[n] for n in ev.NAMES))


def strikes_parts(evl, p, pl, grad=True, limit=6e6, tiny=0.0, under=None):
    """spec_cost.strikes_out a group of strikes at a time (the kernel makes a table of rows x knots x modes, 6 GB for a busy window in one piece): the same levels and outputs. limit: rows x knots a
    group. tiny: outputs under this share of (the group's level + under [ntot]) are left out of (s, f, Z); the levels keep them."""
    out = []
    with torch.set_grad_enabled(grad):
        E = _Strikes.apply((evl, {k: v.detach() for k, v in p.items()}, pl, limit, tiny, under, out), *(p[n] if grad else p[n].detach() for n in ev.NAMES))
    return E, *out


def rest(Es, f, Z):
    """[ntot] the strikes' power that their followed outputs (f, Z) leave out: noise for the bias."""
    return (Es.detach().double().index_add(0, f, -(Z.real.double() ** 2 + Z.imag.double() ** 2))).clamp(min=0)


BIG = 2e7                        # members' rows x knots


class Song:
    """A window's strikes with everything that does not change while the numbers move (but for place(): the knots, made again now and then). A [ntot], w [ntot]: the recording's levels and the cells'
    weights on the grid gr."""

    hall = None                  # a recording's room (pianonn/spec_maestro.py): hall(m, p, Q, noise, E) -> its level in every cell; None: none

    def __init__(self, win, gr, A, w, statics, N=12, fused=3, like=None):
        self.win, self.gr, self.A, self.w = win, gr, A, w.double()
        if like is not None:                                                               # another window on the same grid and weights: what they share is made once
            self.w, self.fl, self.evl, self.noise, self.full = like.w, like.fl, like.evl, like.noise, like.full
            self.ring = Ring(win, statics, gr)
            return
        fl = gr.floor(sg.floor_var(FLOOR_DB))
        self.fl = torch.as_tensor(fl, dtype=F64, device=gr.dev)
        self.evl = WindowEvaluator(gr, fl, N=N, fused=fused)
        self.noise = NoiseOp(gr, fl[gr.base])
        self.ring = Ring(win, statics, gr)
        self.full = Patches(gr, self.w)

    def to(self, dev):
        """What is the window's own (its strikes, ring, networks' inputs, recording) in main memory or on the card; the grid, the weights and the floor are shared and stay."""
        dev, seen = torch.device(dev), {id(x) for x in (self.gr, self.w, self.fl, self.full, self.evl)}

        def go(x):
            if torch.is_tensor(x):
                return x.to(dev) if x.device.type != dev.type and id(x) not in seen else x
            if isinstance(x, (list, tuple)):
                return type(x)(go(q) for q in x)
            if isinstance(x, dict):
                return type(x)((k, go(q)) for k, q in x.items()) if type(x) is dict else x
            if isinstance(x, (Window, Ring, Context)) and id(x) not in seen:
                seen.add(id(x))
                for k, q in x.__dict__.items():
                    if q is not self.gr:
                        x.__dict__[k] = go(q)
            return x
        self.A, self.win, self.ring, self.ctx = go(self.A), go(self.win), go(self.ring), go(getattr(self, "ctx", None))
        return self

    def place(self, m):
        """The knots at the current law, and the networks' inputs at the current numbers (no gradient)."""
        self.win.place({q: v.detach() for q, v in m.window(self.win)[0].items()}, m.nums)
        self.ring._rho = None
        if bool((m.x["cents"] != 0).any() or (m.x["strc"] != 0).any()):                     # the strings follow the tuning (without a gradient)
            R = self.ring
            with torch.no_grad():
                R.lines(R.f0 * tuned(m.x["cents"][R.kof_t], m.x["strc"][R.kof_t], R.pn, R.pB).cpu().numpy())
        self.ctx = Context(self, m) if m.net else None
        return self

    def busy(self):
        """Its members' rows x knots: what its tables take (8e7: 1e6 rows x 80 knots, near the card's share)."""
        return len(self.win.row) * self.win.Ut.shape[1]

    def rows(self, m):
        """(the evaluator's rows, the strikes' numbers Q, the noise events, the window's law). A big window's workings (over BIG numbers a table) are made again for the gradient and not kept."""
        if torch.is_grad_enabled() and len(self.win.row) * self.win.Ut.shape[1] > BIG:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self._rows, m, use_reentrant=False)
        return self._rows(m)

    def _rows(self, m):
        x, pp, sf = m.window(self.win)
        self.win.single = self.busy() > BIG                                                # (1e6 rows x 130 knots; the kernel takes them in single precision)
        p, Q = self.win.build(m.nums, x, pp, sf, self.ctx.struck(m) if getattr(self, "ctx", None) else None)
        p, noise = self.win.events(m.nums, Q, x, m.ped, sf, p)
        return p, Q, noise, x

    def levels(self, m, tiles=None, grad=True, parts=None, plan=None):
        """(the expected level [ntot] without the floor; what chance() needs: the strikes' outputs and the level that is noise; the plan). tiles: sample_tiles' third value: only there is the level
        whole. parts: a dict to put each part's level in."""
        with torch.set_grad_enabled(grad):
            p, Q, noise, x = self.rows(m)
            det = {k: v.detach() for k, v in p.items()}
            pl = plan or (self.evl.plan(det) if tiles is None else self.evl.tiled(det, tiles))
            cells = None
            if tiles is not None:                                                          # the tiles' cells
                keep, t0, tile = tiles
                cells = torch.as_tensor(keep[t0[self.gr.fi] + self.gr.ci // tile], device=self.gr.dev)
            En = self.noise.levels(noise, cells)
            Es, s, flat, Z = strikes_parts(self.evl, p if grad else det, pl, grad, tiny=TINY, under=En.detach() + self.fl)
            def ring():
                E_ = self.ring.energy(m.ring, x, m.nums, Q, p, ctx=self.ctx.ringing(m) if getattr(self, "ctx", None) else None)
                return self.ring.levels(E_) if self.hall is None else (self.ring.levels(E_), self.hall(m, p, Q, noise, E_))
            if grad:                                                                       # its workings (5 GB for a busy window) made again for the gradient and not kept
                from torch.utils.checkpoint import checkpoint
                Er = checkpoint(ring, use_reentrant=False)
            else:
                Er = ring()
        if self.hall is not None:                                                          # the room counts as noise in the bias
            Er, Eh = Er
            if parts is not None:
                parts["room"] = Eh.detach()
            self.hall.now = Eh.detach()
            En = En + Eh
        left = En.detach() + rest(Es, flat, Z)
        Es = self.spread(Es.double(), cells)
        if parts is not None:
            parts.update(strikes=Es.detach().double(), noise=En.detach() - parts.get("room", 0.0), ring=Er.detach())
        return Es + En + Er, (s, flat, Z, left, Er.detach()), pl

    def spread(self, Es, cells=None):
        """The strikes' expected level as the cost reads it (a hook, spec_maestro.Song: the note times' uncertainty); here as it is. cells: the cells made (None: all)."""
        return Es

    def whole(self, m, parts=None, bias=True, most=1e8):
        """_whole(); when a busy window runs the card out, again in smaller shares."""
        for k in (1, 4, 16):
            try:
                return self._whole(m, parts, bias, min(most, 1e8 if self.busy() <= 4 * BIG else 4e7) / k)
            except torch.OutOfMemoryError:
                if k == 16:
                    raise
            m.nums.cache, m.nums.kcache = {}, {}
            torch.cuda.empty_cache()

    def _whole(self, m, parts=None, bias=True, most=1e8):
        """(the expected level [ntot] without the floor, the cost's bias [patches] or None) on every cell, no gradient: the tiles in as many shares as keep the strikes' outputs under `most` at a time."""
        gr = self.gr
        big = gr.dev.type == "cuda" and self.busy() > BIG
        with torch.no_grad():
            if big:
                torch.cuda.empty_cache()
            p, Q, noise, x = self.rows(m)
            pl = self.evl.plan(p)
            E = self.noise.levels(noise)
            E_ = self.ring.energy(m.ring, x, m.nums, Q, p, ctx=self.ctx.ringing(m) if getattr(self, "ctx", None) else None)
            Er, Eh = self.ring.levels(E_), None
            if self.hall is not None:
                Eh = self.hall(m, p, Q, noise, E_)
                self.hall.now = Eh
                E = E + Eh
            del E_
            g = pl[4] * gr.nf + pl[1]                                                      # a strike's cells in a filter: at most from its first to its last
            _, gi = torch.unique_consecutive(g, return_inverse=True)
            k = int(gi[-1]) + 1
            a = torch.full((k,), 1 << 40, dtype=torch.int64, device=gr.dev).scatter_reduce_(0, gi, pl[2], "amin")
            b = torch.zeros(k, dtype=torch.int64, device=gr.dev).scatter_reduce_(0, gi, pl[3], "amax")
            n = max(1, math.ceil(int((b - a + 1).sum()) / most))
            nt = (gr.ncell + 63) // 64
            t0 = np.concatenate([[0], np.cumsum(nt)])[:-1]
            lab = np.random.default_rng(0).permutation(int(nt.sum())) % n
            Es, bi = torch.zeros(gr.ntot, dtype=F64, device=gr.dev), torch.zeros(self.full.n, dtype=F64, device=gr.dev) if bias else None
            cell = torch.as_tensor(lab[t0[gr.fi] + gr.ci // 64], device=gr.dev)
            if big:                                                                        # the shares' plans wait in main memory, the whole one (2 GB) is let go
                pls = [tuple(q.cpu() if torch.is_tensor(q) else q for q in by_tile(pl, gr, (lab == j, t0, 64))) for j in range(n)]
                del pl, g, gi, a, b
                torch.cuda.empty_cache()
            for j in range(n):
                pj = tuple(q.to(gr.dev) if torch.is_tensor(q) else q for q in pls[j]) if big else by_tile(pl, gr, (lab == j, t0, 64))
                e, s, f, Z = strikes_parts(self.evl, p, pj, False, tiny=TINY, under=E + self.fl)
                Es += e
                if bias:
                    pt = Patches(gr, self.w * (cell == j)) if n > 1 else self.full
                    bi = torch.where(pt.ok, self.bias(pt, (s, f, Z, E + rest(e, f, Z), Er)), bi)
                del e, s, f, Z
            Es = self.spread(Es)
            if parts is not None:
                parts.update(strikes=Es, noise=E if Eh is None else E - Eh, ring=Er, **({} if Eh is None else dict(room=Eh)))
        return Es + E + Er, bi

    def bias(self, pt, out, indep=None):
        """The cost's bias: the ring in it as one more strike (tones at a random phase). indep: spec_cost.bias's (a part of the noise independent between microphones)."""
        s, flat, Z, En, Er = out
        w = self.win
        n = len(w.ev_w)
        c = torch.nonzero((Er > 0.01 * self.fl) & pt.on)[:, 0]
        zr = torch.polar(torch.sqrt(Er[c]), ev.TWO_PI * torch.remainder(self.gr.fc_t[pt.fi[c]] * (c - self.gr.base_t[pt.fi[c]]).double() * self.gr.hop_t[pt.fi[c]] / SR, 1.0))
        par = torch.cat([w.ev_parent, w.ev_parent.new_tensor([int(w.ev_parent.max()) + 1])])
        eh = getattr(self.hall, "now", None)                                               # a room's level, in En with the noises
        return bias(pt, torch.cat([s, torch.full_like(c, n)]), torch.cat([flat, c]), torch.cat([Z.to(C128), zr]), torch.cat([w.ev_w, w.ev_w.new_ones(1)]), par, En + self.fl - (0.0 if eh is None else eh),
                    indep=indep, **({} if eh is None else dict(room=(eh, self.hall.hold))))

    def cost(self, m, q=None, seed=0, grad=True, held=None):
        """(the cost, the weight it stands for, the bias, the plan): on every cell, or on a random share q of the tiles (their weights over q). held: (bias, plan) of an earlier call, kept."""
        tiles, w = None, self.w
        if q is not None:
            mask, up, tiles = ev.sample_tiles(self.gr, q, seed)
            w = self.w * up
        if q is None and not grad and held is None:
            E, b = self.whole(m)
            return patch_cost(self.full, self.A, E + self.fl, b), float(w.sum()), b, None
        pt = self.full if q is None else Patches(self.gr, w)
        E, out, pl = self.levels(m, tiles, grad, plan=None if held is None else held[1])
        with torch.no_grad():
            b = self.bias(pt, out) if held is None else held[0]
        with torch.set_grad_enabled(grad):
            c = patch_cost(pt, self.A, E + self.fl, b)
        return c, float(w.sum()), b, pl

    def draw(self, m, rng, floor_db=None, only=None, quiet=-115.0, send=None, turn=None):
        """[T] float64: the window once as sound: one member a strike by its weight at a random phase (a single draw of a strike can be one whose partial dies early: late reads take several), the
        body's events at random phases, the noises as band noise of their summed variance, the ring as one tone a string's partial at a random phase; floor_db: white noise added. only: the parts
        wanted ("strikes", "body", "noise", "ring"). A partial is followed until it is under `quiet` dBFS for good. send [the piano's keys]: every source times its key's power here (what a room is fed
        with: pianonn/spec_maestro.py), the same chance as without it. turn (with send; spec_maestro.Even): every partial's bus and turn of phase; the buses [turn.n, T] come back, the noises in the first."""
        only = {"strikes", "body", "noise", "ring"} if only is None else set(only)
        w, dev, T = self.win, self.gr.dev, self.win.T
        with torch.no_grad():
            p, Q, noise, x = self.rows(m)
            out = torch.zeros(T if turn is None else turn.n * T, dtype=F64, device=dev)
            ns, nm = len(w.ev_w), len(w.member_w)
            g = torch.zeros(ns, dtype=C128, device=dev)
            mw, par = w.member_w.cpu().numpy(), w.parent.cpu().numpy()
            if "strikes" in only:
                for s in range(w.S):
                    i = np.nonzero(par == s)[0]
                    i = rng.choice(i, p=mw[i] / mw[i].sum())
                    g[i] = complex(np.exp(2j * np.pi * rng.random()) / math.sqrt(mw[i]))
            if "body" in only and ns > nm:
                g[nm:] = torch.as_tensor(np.exp(2j * np.pi * rng.random(ns - nm)), device=dev)
            if send is not None:                                                           # the strikes, the key-ups, the pedal's events
                sk = send[torch.as_tensor(self.ring.sk, device=dev)]
                kw = [sk, sk[torch.as_tensor(w.keyups, device=dev)]]
                kw.append(sk.new_ones(ns - nm - len(kw[0]) - len(kw[1])))
                skw = torch.cat([sk[w.parent], *kw])
                g = g * torch.sqrt(skw)
                sets = [kw[0]] + ([kw[1]] if len(kw[1]) else [])
                sets += [sk.new_ones(len(q[0])) for q in noise[len(sets):]]
                noise = [(te, var * e[:, None, None], kn) for (te, var, kn), e in zip(noise, sets)]
            a = torch.complex(p["are"], p["aim"]) * g[p["strike"]][:, None]
            r = torch.nonzero(a.abs().sum(1) > 0)[:, 0]
            kt, kl, kr, nk, rate, f, on = p["kt"][r], p["kdb"][r] * ev.LN10_20, p["krad"][r], p["nk"][r], p["rate"][r], p["f"][r], p["on"][r]
            a = a[r]
            if turn is not None:
                bus, c = turn(f, rate, a, skw[p["strike"][r]])
                a = a * c[:, None]
            # how long each row is heard: the last knot where its modes' amplitudes under the gain are over `quiet`, and from the last knot on the slowest mode's own decay
            env = torch.einsum("rm,rmk->rk", a.abs(), torch.exp(-rate[:, :, None] * kt[:, None])) * torch.exp(kl)
            lim = 10 ** (quiet / 20)
            k = torch.arange(kt.shape[1], device=dev)[None]
            j = torch.where((env > lim) & (k < nk[:, None]), k, torch.full_like(k, -1)).max(1).values
            slow = torch.where(a.abs() > 0, rate, torch.full_like(rate, 1e9)).min(1).values
            tail = torch.log(env.gather(1, (nk - 1)[:, None])[:, 0].clamp(min=1e-300) / lim).clamp(min=0) / slow
            end = torch.where(j == nk - 1, kt.gather(1, (nk - 1)[:, None])[:, 0] + tail, kt.gather(1, torch.minimum(j + 1, nk - 1)[:, None])[:, 0])
            n0 = torch.ceil(on * SR).clamp(min=0).long()
            n1 = torch.floor((on + end) * SR).clamp(max=T - 1).long()
            ok = torch.nonzero((j >= 0) & (n1 >= n0))[:, 0]
            ok = ok[torch.argsort((n1 - n0)[ok])]
            ln = (n1 - n0 + 1)[ok].cpu().numpy()
            b = 0
            while b < len(ok):
                e = b + 1
                while e < len(ok) and ln[e] * (e + 1 - b) <= 3e6:
                    e += 1
                q, n = ok[b:e], int(ln[e - 1])
                i = torch.arange(n, device=dev)[None]
                t = (n0[q][:, None] + i).double() / SR - on[q][:, None]
                last = (nk[q] - 1)[:, None]
                c = torch.minimum(torch.clamp(torch.searchsorted(kt[q].contiguous(), t.contiguous(), right=True) - 1, min=0), last)
                d = torch.minimum(c + 1, last)
                A, B = torch.gather(kt[q], 1, c), torch.gather(kt[q], 1, d)
                u = torch.where(B > A, (t - A) / torch.where(B > A, B - A, torch.ones_like(A)), torch.zeros_like(A)).clamp(0, 1)
                mix = lambda X: torch.gather(X[q], 1, c) * (1 - u) + torch.gather(X[q], 1, d) * u
                lg, ph = mix(kl), mix(kr)
                y = torch.zeros_like(t)
                for h in range(a.shape[1]):
                    z = a[q, h]
                    if float(z.abs().max()) == 0:
                        continue
                    y += z.abs()[:, None] * torch.exp(lg - rate[q, h][:, None] * t) * torch.cos(ev.TWO_PI * torch.remainder(f[q, h][:, None] * t, 1.0) + ph + torch.angle(z)[:, None])
                idx = n0[q][:, None] + i
                y = torch.where(idx <= n1[q][:, None], y, torch.zeros_like(y))
                idx = idx.clamp(max=T - 1)
                if turn is not None:
                    idx = idx + bus[q][:, None] * T
                out.index_add_(0, idx.reshape(-1), y.reshape(-1))
                b = e
            if "noise" in only:
                out[:T] += self._draw_noise(noise, rng)
            if "ring" in only:
                E = self.ring.energy(m.ring, x, m.nums, Q, p, ctx=self.ctx.ringing(m) if getattr(self, "ctx", None) else None)
                tint = getattr(w, "tint", None)
                E = E if tint is None else E * 10 ** (tint["part"] / 10)[:, None]
                keep = torch.nonzero(E.max(1).values > 10 ** (quiet / 10))[:, 0]
                E = E if send is None else E * send[self.ring.kof_t][:, None]
                amp, fr = torch.sqrt(2 * E[keep]), torch.as_tensor(self.ring.f, dtype=F64, device=dev)[keep]
                ph = torch.as_tensor(rng.random(len(keep)), dtype=F64, device=dev)
                if turn is not None:
                    bus, c_ = turn(fr[:, None], torch.full_like(fr, 0.5)[:, None], amp.max(1).values[:, None].to(C128), send[self.ring.kof_t][keep])
                    ph = ph + torch.angle(c_) / ev.TWO_PI
                n = torch.arange(T, device=dev, dtype=F64)
                y = (n - self.ring.g0) / RDT
                j = torch.clamp(y.floor().long(), 0, self.ring.nt - 2)
                u = (y - j).clamp(0, 1)
                for c in torch.arange(len(keep), device=dev).split(32):
                    v = (amp[c][:, j] * (1 - u) + amp[c][:, j + 1] * u) * torch.sin(ev.TWO_PI * torch.remainder(fr[c][:, None] * n / SR + ph[c][:, None], 1.0))
                    if turn is None:
                        out += v.sum(0)
                    else:
                        out.view(turn.n, T).index_add_(0, bus[c], v)
            out = (out if turn is None else out.view(turn.n, T)).cpu().numpy()
        return out if floor_db is None else out + rng.standard_normal(T) * 10 ** (floor_db / 20)

    def _draw_noise(self, noise, rng):
        """[T] band noise of the events' variances added up (independent noises add their variances): per band white noise times the variance's root, cut to the band (spec_gen.band_gains)."""
        dev, T = self.gr.dev, self.win.T
        lead = int(0.5 * SR)                                                                # the bands' spread in time from before the window
        n = 1 << int(math.ceil(math.log2(T + 2 * lead)))
        t = (torch.arange(T + 2 * lead, device=dev, dtype=F64) - lead) / SR
        v = torch.zeros(sg.NB, len(t), dtype=F64, device=dev)
        for te, var, kn in noise:
            k = torch.as_tensor(kn, dtype=F64, device=dev)
            full = torch.nn.functional.pad(var.detach().double(), (1, 1))
            for i, t0 in enumerate(te):
                a, b = (int(torch.searchsorted(t, float(t0) + float(q))) for q in (k[0], k[-1]))
                if b <= a:
                    continue
                s = t[a:b] - float(t0)
                j = torch.clamp(torch.searchsorted(k, s.contiguous(), right=True) - 1, 0, len(k) - 2)
                u = ((s - k[j]) / (k[j + 1] - k[j])).clamp(0, 1)                         # a rounding outside made a variance under 0
                v[:, a:b] += full[i][:, j] * (1 - u) + full[i][:, j + 1] * u
        G = torch.as_tensor(sg.band_gains(np.fft.rfftfreq(n, 1 / SR)), dtype=F64, device=dev)
        out = torch.zeros(T, dtype=F64, device=dev)
        for b in range(sg.NB):
            if float(v[b].max()) > 0:
                x = torch.as_tensor(rng.standard_normal(len(t)), device=dev) * torch.sqrt(v[b])
                out += torch.fft.irfft(torch.fft.rfft(x, n) * G[b], n)[lead:lead + T]
        return out


# ---------------------------------------------------------------- the starts read from the music

class StartRead:
    """The level each silent part would need, read from the recordings all at once (2026-12-15; under the two-sided cost a part at nothing stays at nothing). Columns: what a part adds to the cells'
    levels at unit size: the ring of each key's strings from the pairs (unit strength), from the knock (unit intake), and for the pedal down and up each noise band at each knot and each body mode
    (at 0 dB). To first order the recording A less the model E without them is their sum with sizes >= 0; a cell's chance is about its level, so the weighted least squares of (A - E) / E on
    U / E: add() gathers one window's normal equations, solve() the sizes over all windows, their scatter by leaving windows out, and nothing for a size under `sigma` of it. All parts at once, so that
    two that lie in the same cells share what is there by their shapes and not by which is read first ("the noises took the resonance", docs/state.md 2a)."""

    def __init__(self, keys, M):
        self.keys, self.M = list(keys), M
        n = len(self.keys)
        self.names = [("pairs", k) for k in self.keys] + [("knock", k) for k in self.keys]
        self.names += [(q, d, b, j) for d in (0, 1) for q, nb, nj in (("noise", sg.NB, sg.NKU), ("body", M, 1)) for b in range(nb) for j in range(nj)]
        self.n, self.N, self.r = n, [], []

    def columns(self, song, m, cells):
        """[columns, len(cells)] float32: every part's unit level in the cells."""
        w, R, gr, dev = song.win, song.ring, song.gr, song.gr.dev
        x, pp, sf = m.window(w)
        out = torch.zeros(len(self.names), len(cells), dtype=F32, device=dev)
        p, Q = w.build(m.nums, x, pp, sf)
        unit = {q: torch.zeros_like(v) for q, v in m.ring.items()}
        fi = torch.as_tensor(gr.fi, device=dev)[cells]
        y = (torch.as_tensor(gr.t, dtype=F64, device=dev)[cells] * SR - R.g0) / RDT
        j = torch.clamp(torch.floor(y).long(), 0, R.nt - 2)
        u = torch.clamp(y - j, 0, 1)
        for c, part in enumerate(("pairs", "knock")):
            E = R.energy(dict(unit, ks=m.ring["ks"].detach()), x, m.nums, Q, p, parts=(part,))
            for i in range(self.n):
                a, b = int(R.p0[i]), int(R.p0[i + 1])
                L = R.H[:, a:b] @ E[a:b]
                out[c * self.n + i] = (L[fi, j] * (1 - u) + L[fi, j + 1] * u).float()
        # the pedal's events: their rows one at a time through the same events() and NoiseOp
        ped = pedal_rows(m.nums, dev)
        o = 2 * self.n
        _, noise = w.events(m.nums, Q, x, {q: v.detach() for q, v in ped.items()}, sf)
        te, v = song.win.times(x).cpu().numpy(), w.pv
        for d, hit in ((0, (v[:-1] < 64) & (v[1:] >= 64)), (1, (v[:-1] >= 64) & (v[1:] < 64))):
            t = te[1:][hit]
            t = t[t < w.T / SR]
            for b in range(sg.NB):
                for q in range(sg.NKU):
                    if len(t):
                        var = torch.zeros(len(t), sg.NB, sg.NKU, dtype=F64, device=dev)
                        var[:, b, q] = sg.floor_var(FLOOR_DB)
                        out[o] = song.noise.levels([(t, var, sg.NOISE_KU)])[cells].float()
                    o += 1
            bf, br = (q.detach().double() for q in m.nums.body())
            G2 = torch.exp(-((bf[None] - gr.fc_t[:, None]) / torch.as_tensor(gr.sf, dtype=F64, device=dev)[:, None]) ** 2) / 4
            tc = torch.as_tensor(gr.t, dtype=F64, device=dev)[cells]
            for t0 in t:                                                                  # a mode at 0 dB: its power under the filter, smoothed over the filter's own window at its start
                s = gr.sd_t.double()[fi] / math.sqrt(2)
                z = (tc - float(t0)) / s
                k = torch.nonzero((z > -4) & (tc - float(t0) < 5))[:, 0]
                on = 0.5 * torch.erfc(-z[k] / math.sqrt(2))
                out[o:o + self.M, k] += (G2[fi[k]] * torch.exp(-2 * br[None] * torch.clamp(tc[k] - float(t0), min=0)[:, None]) * on[:, None]).T.float()
            o += self.M
        assert o == len(self.names)
        return out

    def add(self, U, A, E, w):
        """One window: U [columns, c], the recording A, the model E with its floor, the weights w on the same cells."""
        k = w > 0
        X = U[:, k].double() / E[k] * torch.sqrt(w[k])
        self.N.append((X @ X.T).cpu().numpy())
        self.r.append((X @ ((A[k] - E[k]) / E[k] * torch.sqrt(w[k]))).cpu().numpy())

    def solve(self, sigma=3.0):
        """(size [columns], its scatter [columns], the sizes kept): non-negative least squares over the windows; the scatter by the jackknife over them (so the model's misfit from window to window is
        in it); a size under sigma x its scatter, or read in fewer than three windows, is put at nothing."""
        from scipy.optimize import nnls
        N, r = np.array(self.N), np.array(self.r)

        def fit(i):
            A, b = N[i].sum(0), r[i].sum(0)
            d = np.sqrt(np.maximum(np.diag(A), 1e-300))
            live = np.diag(A) > 0                                                          # not against the largest: the parts' units differ by 14 orders
            q = np.zeros(len(b))
            if live.any():
                S = A[np.ix_(live, live)] / d[live][:, None] / d[live][None] + 1e-6 * np.eye(int(live.sum()))
                C = np.linalg.cholesky(S)
                q[live] = nnls(C.T, np.linalg.solve(C, b[live] / d[live]), maxiter=50 * len(b))[0] / d[live]
            return q
        n = len(N)
        x = fit(np.arange(n))
        J = np.array([fit(np.delete(np.arange(n), i)) for i in range(n)])
        sd = np.sqrt((n - 1) / n * ((J - J.mean(0)) ** 2).sum(0))
        seen = (np.array([np.diag(q) for q in N]) > 0).sum(0)
        return x, sd, np.where((x > sigma * sd) & (seen >= 3), x, 0.0)


# ---------------------------------------------------------------- the notes' times, found by a scan (step 4: MAESTRO's note times are off by ~4 ms)

SWEEP = (0.080, 0.200)           # s before and after its onset: the patches a note's time is judged on (the attack; what follows barely moves with a few ms)
SWEEP_HOP = 0.043                # s: filters with cells further apart say nothing of a few ms and are left out


def _colours(on, gap):
    """Strikes in groups whose onsets lie at least `gap` s apart: [lists of strikes]; notes struck together fall in different groups."""
    last, out = [], []
    for s in np.argsort(on, kind="stable"):
        for c in range(len(out)):
            if on[s] - last[c] >= gap:
                out[c].append(int(s))
                last[c] = on[s]
                break
        else:
            out.append([int(s)])
            last.append(on[s])
    return out


class Onsets:
    """Every strike's own level near its onset on a grid of cells four times as fine (a filter's cells are 1.4 to 2.7 of its sd apart: too far to read between), made once; its level when it comes d s later is
    then read off it, the sound of a moved note being the same sound moved (its partials, the body, the strike's noise)."""

    def __init__(self, song, m, most=0.016):
        w, gr, dev = song.win, song.gr, song.gr.dev
        self.song, self.S, self.most = song, w.S, most
        if not hasattr(gr, "_fine"):                                                       # the same filters, the cells closer
            g = ev.Grid.__new__(ev.Grid)
            g.__dict__.update(gr.__dict__)
            g.hop = np.maximum(gr.hop // 4, 1)
            g.ncell = -(-gr.T // g.hop)
            g.base = np.concatenate([[0], np.cumsum(g.ncell)])[:-1]
            g.ntot = int(g.ncell.sum())
            T_ = lambda q, d=F64: torch.as_tensor(np.asarray(q), dtype=d, device=dev)
            g.hop_t, g.base_t, g.ncell_t = T_(g.hop), T_(g.base, torch.int64), T_(g.ncell, torch.int64)
            flo = song.evl.fl_f
            gr._fine = (g, WindowEvaluator.__new__(WindowEvaluator), NoiseOp(g, flo, chunk=1 << 20))
            gr._fine[1].__dict__.update(song.evl.__dict__)
            gr._fine[1].gr, gr._fine[1].fl_f = g, flo
        g, evl, nop = gr._fine
        self.on = torch.as_tensor(w.on + w.ham_s, dtype=F64, device=dev)
        use = torch.nonzero(gr.hop_t / SR <= SWEEP_HOP)[:, 0]
        hop, hf = gr.hop_t[use] / SR, g.hop_t[use] / SR
        P = song.full.P
        self.np_ = torch.ceil((SWEEP[0] + SWEEP[1]) / (P * hop)).long() + 1                # patches a filter
        p0 = torch.floor((self.on[:, None] - SWEEP[0]) / (P * hop[None])).long()           # [S, filters] the first patch
        # the columns of the table of cells: filter by filter, patch by patch, the patch's cells
        F_, q = ev._expand(torch.zeros_like(self.np_), self.np_)                            # each patch column: its filter, its number
        self.F, self.q = F_, q
        self.patch = song.full.base[use[F_]][None] + p0[:, F_] + q[None]                    # [S, patches]
        last = (gr.ncell_t[use[F_]].long() + P - 1) // P
        self.in_ = (p0[:, F_] + q[None] >= 0) & (p0[:, F_] + q[None] < last[None])
        c = (p0[:, F_] + q[None])[:, :, None] * P + torch.arange(P, device=dev)             # [S, patches, P] the cells' numbers
        self.cin = self.in_[:, :, None] & (c < gr.ncell_t[use[F_]].long()[None, :, None])
        self.flat = torch.where(self.cin, gr.base_t[use[F_]][None, :, None] + c, torch.zeros_like(c))
        mid = (c.double().mean(2)) * hop[F_][None]
        self.in_ &= (mid >= self.on[:, None] - SWEEP[0]) & (mid < self.on[:, None] + SWEEP[1])
        # the fine table: per filter the stretch that the cells, moved by +-most, reach
        n = (self.np_.double() * P * hop / hf + 2 * most / hf).long() + 6
        self.off = torch.cumsum(n, 0) - n
        self.s0 = torch.floor((p0.double() * P * hop[None] - most) / hf[None]).long() - 2   # [S, filters] the fine cell of its first column
        self.n, self.hf = n, hf
        self.pos = (c.double() * hop[F_][None, :, None]) / hf[F_][None, :, None] - self.s0[:, F_][:, :, None]      # [S, patches, P] where an unmoved cell reads in its filter's stretch
        at = torch.full((gr.nf,), -1, dtype=torch.int64, device=dev)
        at[use] = torch.arange(len(use), device=dev)
        W = int(n.sum())
        T = torch.zeros(self.S * W, dtype=F32, device=dev)
        f_of = lambda flat: torch.searchsorted(g.base_t.contiguous(), flat.contiguous(), right=True) - 1
        with torch.no_grad():
            p, Q, noise, x = song.rows(m)
            ns = len(w.member_w)
            own = torch.cat([w.parent, torch.arange(self.S, device=dev)])
            k = torch.nonzero(p["strike"] < ns + self.S)[:, 0]                              # the strikes' members and bodies
            nk = torch.minimum(p["nk"][k], (p["kt"][k] < 1.0).sum(1) + 1).clamp(min=2)     # a second of the curves is all that its onset's cells hear: the rest of a busy window's table did not fit
            K = int(nk.max())
            p = {a: (v[k, :K] if a in ("kdb", "krad", "kt") else v[k]) for a, v in p.items()} | dict(nk=nk)
            pl = evl.plan(p)
            n_, f_ = own[p["strike"][pl[0]]], at[pl[1]]
            ok = f_ >= 0
            a = torch.maximum(pl[2], self.s0[n_, f_.clamp(min=0)]).clamp(min=0)
            e = torch.minimum(pl[3], self.s0[n_, f_.clamp(min=0)] + n[f_.clamp(min=0)] - 1)
            ok &= e >= a
            pl = [pl[0][ok], pl[1][ok], a[ok], e[ok], pl[4][ok]]
            u, iv = torch.unique_consecutive(pl[4], return_inverse=True)
            pl = (pl[0], pl[1], pl[2], pl[3], iv, len(u))

            def put(n_, flat, v):
                f = f_of(flat)
                c_ = flat - g.base_t[f]
                f = at[f]
                i = c_ - self.s0[n_, f.clamp(min=0)]
                ok = (f >= 0) & (i >= 0) & (i < n[f.clamp(min=0)])
                T.index_add_(0, (n_ * W + self.off[f.clamp(min=0)] + i)[ok], v[ok].float())
            for gq in _groups(p, pl, 6e6, g.nf):
                _, s_, fl_, z = strikes_out(evl, *_group(p, pl, gq), False)
                put(own[s_], fl_, z.real ** 2 + z.imag ** 2)
            del p, pl
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            t_n, var, kn = noise[0]
            ev_ = nop.plan(t_n, var, kn)
            te = torch.as_tensor(t_n, dtype=F64, device=dev)
            for e_, b_, fl_, H in nop.pieces(*ev_, te, kn):
                put(e_, fl_, (H * var[e_, b_]).sum(1))
        self.T, self.W = T.view(self.S, W), W

    def level(self, i, d):
        """[len(i), patches, P] the level of the strikes i in their cells when they come d [len(i)] s later (a cubic between the fine cells)."""
        hf = self.hf[self.F][None, :, None]
        x = self.pos[i] - d[:, None, None] / hf
        k = torch.floor(x)
        u = (x - k)
        k = k.long()
        lo, hi = 1, (self.n[self.F] - 3)[None, :, None]
        k = torch.minimum(k.clamp(min=lo), hi)
        o = self.off[self.F][None, :, None]
        T = self.T[i]
        g = lambda q: torch.gather(T, 1, (o + k + q).reshape(len(i), -1)).view(k.shape).double()
        a, b, c, e = g(-1), g(0), g(1), g(2)
        v = b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - e + u * (3 * (b - c) + e - a)))
        return v.clamp(min=0) * self.cin[i]


def sweep_times(song, m, sd=0.0042, reach=0.014, step=0.0005, temper=(30, 20, 10, 5, 5, 5, 5, 5), gap=0.45, curves=None, mean=None):
    """[S] s: how much later every strike of the window should come (0 for one whose onset is outside it): each note's time moved over +-reach in steps of `step`, everything else and the bias held, the notes at least
    `gap` s apart at the same time, group after group, once for every number in temper. A note is put at the mean of its place under exp(-cost / temper - (move / sd)^2 / 2), the cost that of the patches round its onset (SWEEP):
    where the window says nothing of it, it stays at the given time. temper: the cells overlap and the cost counts the same evidence 10 to 30 times (on the model's own draws, scratch/spec_music2/bl/sweep_plant.py);
    high first, while the neighbours are still off. curves: a dict to put the cost curves in. mean [S]: the move the prior
    expects (None: none). The window itself is
    not changed: build it again with the moves as its offsets."""
    w, dev, pt = song.win, song.gr.dev, song.full
    with torch.no_grad():
        E, b = song.whole(m)
        E = E + song.fl
        O = Onsets(song, m, reach + 0.002)
        lA = torch.log(pt.pool(song.A).clamp(min=1e-300))
        on = O.on.cpu().numpy()
        groups = [[s for s in g if 0 <= on[s] < w.T / SR] for g in _colours(on, gap)]
        groups = [torch.as_tensor(g, device=dev) for g in groups if g]
        d = torch.zeros(w.S, dtype=F64, device=dev)
        grid = torch.arange(-round(reach / step), round(reach / step) + 1, dtype=F64, device=dev) * step
        keep = torch.zeros(w.S, len(grid), dtype=F64, device=dev)
        mu = torch.zeros(w.S, dtype=F64, device=dev) if mean is None else torch.as_tensor(np.asarray(mean, float), dtype=F64, device=dev)
        pr = ((grid[None] - mu[:, None]) / sd) ** 2 / 2
        for r, tp in enumerate(temper):
            for g in groups if r % 2 == 0 else groups[::-1]:
                fl, pa = O.flat[g], O.patch[g].clamp(min=0, max=pt.n - 1)
                ok = O.in_[g] & pt.ok[pa]
                W, t, wc = torch.where(ok, pt.W[pa], torch.zeros_like(pt.W[pa])), lA[pa] - b[pa], song.w[fl] * O.cin[g]
                was = O.level(g, d[g])
                rest = torch.maximum(E[fl] - was, 0.5 * song.fl[fl])
                C = torch.stack([(W * (t - torch.log(((rest + O.level(g, v.expand(len(g)))) * wc).sum(2).clamp(min=1e-300))) ** 2).sum(1) / 2 for v in grid], 1)
                C = C - C.min(1, keepdim=True).values
                q = torch.softmax(-C / tp - pr[g], 1)
                new = (q * grid[None]).sum(1)
                E = E.index_put((fl[O.cin[g]],), ((rest + O.level(g, new)) - E[fl])[O.cin[g]], accumulate=True)
                d[g] = new
                keep[g] = C
        if curves is not None:
            curves.update(C=keep.cpu().numpy(), grid=grid.cpu().numpy())
        return d.cpu().numpy()


# ---------------------------------------------------------------- a key's tuning, found by a scan

def key_levels(song, p, until=None, width=None):
    """[window's keys, patches] every key's own pooled level (its partials; the bodies and noises are not of a tuning). until: only what sounds in the cells up to this long (s) after a strike;
    width: only in the filters narrower than this (cents, the sd)."""
    w, pt, dev = song.win, song.full, song.gr.dev
    ns = len(w.member_w)
    at = {int(k): i for i, k in enumerate(w.keys)}
    key = torch.as_tensor([at[int(k)] for k in w.key], device=dev)[w.parent]                # a member -> its key
    r = torch.nonzero(p["strike"] < ns)[:, 0]
    p = {n: v[r] for n, v in p.items()}
    sh = song.evl.share
    try:                                                                                   # a scan needs only what stands out of the floor
        song.evl.share = sh if until is None else 10 * sh
        pl = song.evl.plan(p)
    finally:
        song.evl.share = sh
    if until is not None:
        gr = song.gr
        c1 = torch.minimum(pl[3], torch.floor((p["on"][pl[0]] + until) * SR / gr.hop_t[pl[1]]).long())
        k = (c1 >= pl[2]) & (torch.as_tensor(1731 * gr.sf / gr.fc < width, device=dev)[pl[1]])
        _, inv = torch.unique_consecutive(pl[4][k], return_inverse=True)
        pl = (pl[0][k], pl[1][k], pl[2][k], c1[k], inv, int(inv.max()) + 1)
    K = torch.zeros(len(w.keys) * pt.n, dtype=F64, device=dev)
    for g in _groups(p, pl, 6e6, song.gr.nf):
        _, s_, f_, z = strikes_out(song.evl, *_group(p, pl, g), False)
        K.index_add_(0, key[s_] * pt.n + pt.of[f_], (z.real.double() ** 2 + z.imag.double() ** 2) * pt.w[f_])
    return K.view(len(w.keys), pt.n)


def tune_curves(song, m, moves, until=0.6, width=80.0):
    """[piano's keys, moves] what the window's cost would be, less what it is, with one key alone tuned anew by every one of moves [(cents, log factor on the inharmonicity)], everything else and the bias held.
    Read where a tuning shows (until, width: key_levels)."""
    w, pt, dev = song.win, song.full, song.gr.dev
    with torch.no_grad():
        E, b = song.whole(m)
        T = pt.pool(E + song.fl)
        lA = torch.log(pt.pool(song.A).clamp(min=1e-300)) - b
        ok = pt.ok
        c0 = pt.W[ok] * (lA[ok] - torch.log(T[ok])) ** 2 / 2
        p = song.rows(m)[0]
        K0 = key_levels(song, p, until, width)[:, ok]
        part = w.r_part[w.row]
        r = torch.nonzero(p["strike"] < len(w.member_w))[:, 0]                              # the partials' rows, with the twins of the rise behind them in the same order
        part = part.repeat(len(r) // len(part))
        assert len(part) == len(r)
        o = torch.zeros(len(m.keys), len(moves), dtype=F64, device=dev)
        ki = [m.keys.index(int(k)) for k in w.keys]
        c, v = (m.x[n].detach()[torch.as_tensor(ki, device=dev)][w.pk] for n in ("cents", "strc"))
        was = tuned(c, v, w.pn, w.pB)
        for i, (dc, ds) in enumerate(moves):
            q = dict(p, f=p["f"].clone())
            q["f"][r] = p["f"][r] * (tuned(c + dc, v + ds, w.pn, w.pB) / was)[part][:, None]
            K = key_levels(song, q, until, width)[:, ok]
            for a in range(len(w.keys)):
                d = K[a] - K0[a]
                j = torch.nonzero(d.abs() > 1e-4 * T[ok])[:, 0]
                t = (T[ok][j] + d[j]).clamp(min=1e-3 * T[ok][j])
                o[ki[a], i] += (pt.W[ok][j] * (lA[ok][j] - torch.log(t)) ** 2 / 2 - c0[j]).sum()
    return o.cpu().numpy()


class TuneScan:
    """A key's shift and its stretch scanned together on all its strikes: the cost that trains in every patch of the narrow filters where the key counts, away from its own attacks, at every (shift, stretch) of a grid,
    the rest of the sound and the bias held. A partial's level in a filter: its power in time (Ring.powers) times the filter's response at its moved frequency, so that the grid costs no pass of the evaluator.
    refit: every partial's level put where the cost asks for it at each point of the grid, under a prior of that many dB (one Gauss-Newton step of its log level; 0: as they are): a partial whose level is wrong would
    otherwise slide to where it is charged least. add() a song at a time; read() the keys' places. Strikes fall into `folds` folds, for the scan's own noise."""

    def __init__(self, m, cents, strs, folds=4, refit=6.0, over=10.0, width=80.0, share=0.03, fit_if=8):
        self.m, self.cs, self.ss = m, np.asarray(cents, float), np.asarray(strs, float)
        self.folds, self.refit, self.over, self.width, self.share, self.fit_if = folds, refit, over, width, share, fit_if
        self.nk, G, dev = len(m.keys), len(self.cs) * len(self.ss), m.dev
        self.n = np.array([m.nums.st[k].ncl for k in m.keys])
        self.p0 = np.concatenate([[0], np.cumsum(self.n)])
        Z = lambda *a: torch.zeros(*a, dtype=F64, device=dev)
        self.C = Z(self.nk, folds, G)                                                      # the cost
        self.a, self.b = Z(int(self.p0[-1]), folds, G), Z(int(self.p0[-1]), folds, G)      # every partial's gradient and curvature by its log level
        self.strikes, self.seen = np.zeros(self.nk, int), 0

    def add(self, song, chunk=3e7, keys=None, within=3.0):
        """One song's strikes; keys: only these; within: only up to this long (s) after a strike of the key: later the ring and the noises carry the level, not its own tuning."""
        m, w, pt, gr, dev, R = self.m, song.win, song.full, song.gr, song.gr.dev, song.ring
        G = len(self.cs) * len(self.ss)
        with torch.no_grad():
            E, b = song.whole(m)
            T = pt.pool(E + song.fl)
            la = torch.log(pt.pool(song.A).clamp(min=1e-300)) - b
            p = song.rows(m)[0]
            K0 = key_levels(song, p)
            Pw = R.powers(p, every=True)
            dc, ds = (torch.as_tensor(a, dtype=F64, device=dev).reshape(-1) for a in np.meshgrid(self.cs, self.ss, indexing="ij"))
            fl = pt.pool(song.fl)
            narrow = torch.as_tensor(1731 * gr.sf / gr.fc < self.width, device=dev)
            sf = torch.as_tensor(gr.sf, dtype=F64, device=dev)
            hops = np.unique(gr.hop)
            for a, k in enumerate(w.keys):
                if keys is not None and int(k) not in keys:
                    continue
                ki = m.keys.index(int(k))
                i0, i1 = int(self.p0[ki]), int(self.p0[ki + 1])
                P = Pw[i0:i1]
                mine = np.nonzero((w.key == k) & (w.on < w.T / SR))[0]
                on = np.sort(w.on[mine])
                ont = torch.as_tensor(on, dtype=F64, device=dev)
                self.strikes[ki] += int((on > 0).sum())
                fold0 = self.seen
                pn, pB = R.pn[i0:i1, None], R.pB[i0:i1, None]
                c, v = m.x["cents"][ki].detach() + getattr(song, "cents0", 0.0), m.x["strc"][ki].detach()
                f = torch.as_tensor(R.f0[i0:i1], dtype=F64, device=dev)[:, None] * tuned(c + dc[None], v + ds[None], pn, pB)       # [partials, G]
                rest = torch.maximum(T - K0[a], 0.5 * fl)
                for h in hops:
                    F_ = torch.nonzero((gr.hop_t == float(h)) & narrow)[:, 0]
                    F_ = F_[(gr.fc_t[F_] > 0.8 * f.min()) & (gr.fc_t[F_] < 1.25 * f.max())]
                    if not len(F_):
                        continue
                    n = int(gr.ncell[int(F_[0])]) // pt.P                                  # whole patches
                    H = 0.5 * torch.exp(-((f[None] - gr.fc_t[F_][:, None, None]) / sf[F_][:, None, None]) ** 2)                    # [F, partials, G]
                    tc = (torch.arange(n, device=dev)[:, None] * pt.P + (torch.arange(pt.P, device=dev)[None] if pt.P * h > RDT else torch.full((1, 1), (pt.P - 1) / 2, device=dev))).double() * float(h) / SR
                    y = (tc * SR - R.g0) / RDT
                    j = torch.clamp(torch.floor(y).long(), 0, R.nt - 2)
                    u = torch.clamp(y - j, 0, 1)
                    sd = float(gr.sd_t[F_].max())
                    lo, hi = tc[:, 0] - 2.5 * sd, tc[:, -1] + 2.5 * sd
                    last = torch.searchsorted(ont, lo.contiguous(), right=True) - 1        # the key's last strike before the patch; no strike of it inside
                    use = (last >= 0) & (torch.searchsorted(ont, hi.contiguous(), right=True) - 1 == last)
                    use = torch.nonzero(use & (tc.mean(1) - ont[last.clamp(min=0)] < within))[:, 0]
                    if not len(use):
                        continue
                    ids = pt.base[F_][:, None] + use[None]                                 # [F, t]
                    Pt = (P[:, j[use]] * (1 - u[use])[None] + P[:, j[use] + 1] * u[use][None]).mean(2)                             # [partials, t]
                    most = H.amax(2) @ Pt                                                  # [F, t] at most
                    W = pt.W[ids] * pt.ok[ids]
                    on_ = (W > 0) & (most * W > self.share * T[ids])
                    t_ = torch.nonzero(on_.any(0))[:, 0]
                    f_ = torch.nonzero(on_.any(1))[:, 0]
                    if not len(t_):
                        continue
                    H = H[f_]
                    near = torch.nonzero(H.amax((0, 2)) > 1e-4)[:, 0]
                    H, Pq = H[:, near].float(), Pt[near].float()
                    Hg = H.permute(0, 2, 1).reshape(len(f_) * G, len(near))                # [F G, partials]
                    for q in t_.split(max(int(chunk // (len(f_) * G)), 1)):
                        i_ = ids[f_][:, q]
                        W_ = (W * on_)[f_][:, q][:, None].float()
                        X = (Hg @ Pq[:, q]).view(len(f_), G, len(q)) * W_ + rest[i_][:, None].float()                                      # the level pooled
                        X = torch.where(W_ > 0, X, torch.ones_like(X))                      # a patch of no weight has no level
                        r = torch.where(W_ > 0, la[i_][:, None].float() - torch.log(X), torch.zeros_like(X))
                        fo = (last[use[q]] + fold0) % self.folds
                        self.C[ki].index_add_(0, fo, (W_ * r ** 2 / 2).sum(0).T.double())
                        if self.refit:
                            x1, x2 = W_ * W_ * r / X, W_ * (W_ / X) ** 2
                            for o in range(self.folds):
                                z = torch.nonzero(fo == o)[:, 0]
                                if len(z):
                                    y1 = (x1[:, :, z] @ Pq[:, q[z]].T) * H.permute(0, 2, 1)                                       # [F, G, partials]
                                    y2 = (x2[:, :, z] @ (Pq[:, q[z]] ** 2).T) * H.permute(0, 2, 1) ** 2
                                    self.a[i0 + near, o] += y1.sum(0).T.double()
                                    self.b[i0 + near, o] += y2.sum(0).T.double()
                self.seen += len(on)
        return self

    def curves(self, ki, refit=None):
        """(the cost over `over` by fold [folds, shifts, stretches], of all together) of a key, less nothing: without the prior."""
        i0, i1, q = int(self.p0[ki]), int(self.p0[ki + 1]), self.refit if refit is None else refit
        c = self.C[ki]
        every = c.sum(0)
        if q:
            hold = self.over / (q * math.log(10) / 10) ** 2
            g = lambda a, b: (a ** 2 / (b + hold)).sum(0) / 2
            every = every - g(self.a[i0:i1].sum(1), self.b[i0:i1].sum(1))
            c = c - torch.stack([g(self.a[i0:i1, o], self.b[i0:i1, o] + hold * (1 / self.folds - 1)) for o in range(self.folds)])
        sh = (len(self.cs), len(self.ss))
        return c.view(self.folds, *sh).cpu().numpy() / self.over, every.view(sh).cpu().numpy() / self.over

    def read(self, sds, at0, refit=None):
        """Every key's place: {key: dict(dc, ds: where the cost with the prior (sds: cents, log stretch; about at0 = (cents, strc) [keys]) is least; ok: it moves; why not; gain: what it gains over staying; noise: the
        sd of that gain by the folds; now: the gain with the levels as they are}. A key moves only to a place inside the grid, whose gain is over 2 and over twice its noise. The stretch only of keys with `fit_if` partials or more."""
        i0, l0 = int(np.nonzero(self.cs == 0)[0][0]), int(np.nonzero(self.ss == 0)[0][0])
        was = [self.m.x[n].detach().cpu().numpy() for n in ("cents", "strc")]
        o = {}
        for ki, k in enumerate(self.m.keys):
            if self.strikes[ki] == 0:
                o[k] = dict(dc=0.0, ds=0.0, ok=False, why="not struck", gain=0.0, noise=0.0)
                continue
            c, Z = self.curves(ki, refit)
            assert np.isfinite(Z).all(), k
            pr = ((was[0][ki] + self.cs - at0[0][ki]) / sds[0]) ** 2 / 2, ((was[1][ki] + self.ss - at0[1][ki]) / sds[1]) ** 2 / 2
            Z = Z + pr[0][:, None] + pr[1][None]
            Z0 = self.curves(ki, 0.0)[1] + pr[0][:, None] + pr[1][None]
            one = self.n[ki] < self.fit_if
            Y = Z[:, l0:l0 + 1] if one else Z
            i, l = np.unravel_index(Y.argmin(), Y.shape)
            l1 = l0 if one else l
            D = c[:, i0, l0] - c[:, i, l1]
            gain, noise = float(Z[i0, l0] - Z[i, l1]), float(math.sqrt(self.folds) * D.std(ddof=1))

            def fine(g, z, i):
                if i in (0, len(g) - 1):
                    return g[i]
                a, b, e = z[i - 1], z[i], z[i + 1]
                return g[i] + 0.5 * (a - e) / max(a - 2 * b + e, 1e-12) * (g[i + 1] - g[i])
            edge = i in (0, len(self.cs) - 1) or (not one and l in (0, len(self.ss) - 1))
            why = "at the edge" if edge else "already there" if (i, l1) == (i0, l0) else "no clear gain" if gain < max(2.0, 2 * noise) else ""
            fc, fs = float(fine(self.cs, Z[:, l1], i)), 0.0 if one else float(fine(self.ss, Z[i], l))
            o[k] = dict(dc=fc, ds=fs, ok=why in ("", "already there"), why=why, gain=gain, noise=noise, now=float(Z0[i0, l0] - Z0[i, l1]), at=(float(self.cs[i]), float(self.ss[l1])))
        return o

"""mm4 in the live form (2026-12-18, the brief: scratch/redesign/brief_live.txt): the same model as pianonn/stereo_play.play renders it, made from the MIDI's events in time order, nothing
taken from later than the moment it is used. It is the reference a plugin's engine is checked against: clear rather than fast; it need not run in real time and uses the card.

What is made once at load (Live): the notes network's numbers per (key, velocity) (cached as asked for), each row's microphone gains and delays (stereo_play.Mics), each partial's room path
(a bus and a turn of phase) from a fixed rule per (key, member, partial) at one reference velocity (r16), the room's tails from a fixed seed, the noises' band filters (minimum phase), one
output gain.

What changes against today's render (scripts/stereo_play.py, pianonn/stereo_play.play), each behind a switch so it can be checked alone:
  * knots (LiveWindow.place): every pedal message after a key-up is a knot of the strike (today: thinned to 0.25 dB, which looks ahead); the damper law's crossings, the key-up, the next
    press and press + 50 ms as today. Every knot's value is computed from what is known at the knot before it (its segment's start): the damper law's row by hold is the hold known then
    (the landing, once it has happened; before it, the time so far), not the landing still to come. Every other term of a knot's value already depends on nothing later (read: the curve's
    table at the time since the hammer, the damper's clock from the contact of the messages so far, the press ramp from the press, the soft pedal at the strike, the context network's
    inputs at or before the knot, the colour and the velocity slopes per (key, velocity)). An event between two knots is a knot itself, so the line a segment was started on is the line
    it is played on: what a plugin computes at a knot equals what this module computes for the whole piece at once (check 4, the truncated event list, is the test).
  * the rise: the factor (1 - exp(-t / tau)) on the row's envelope in place of the cancelling twin row (spec_gen.rise_rows with rise = 1: the same sum exactly);
  * a row's end: it stops at the first knot from which its envelope (the modes under the gain) is under `quiet` at that knot and at the next (today: the last knot above it, looking ahead);
  * the noises: per key and band white noise times the root of the variance (from the event on: today's knots start 4 ms before it), into each microphone and the room feed with the key's
    band gains at its delay, then one minimum-phase band filter per band and output (today: zero-phase filters a key at a time);
  * the ring: its amplitude between the grid points before the moment (a 10 ms grid point late; today: towards the next one);
  * the note times: the MIDI's own (today's listening sets: times found against the recording), the model's hammer delay on them;
  * the room: r16 today's 16 tails with each partial's path from the fixed table; r1 one pair of tails; r1e one pair whose spectra are made flat to the room's expected level; fdn five
    feedback delay networks (one per learnt fade);
  * the gain: fixed (the listening sets' -0.5 dB), not set from the peak;
  * pruning (off by default): a strike's row, a ringing partial or a key's noise band stops once it sits `thr` dB under all that sounds in its third-octave band (a running level, causal) and
    under an absolute floor."""
import math

import numpy as np
import torch

from . import spec_eval as ev, spec_gen as sg, spec_maestro as sh, spec_model as sm, spec_music2 as m2, stereo_play as SP

SR = ev.SR
F64, C128 = torch.float64, torch.complex128
BLOCK = 64                                                                                # samples: the block (the designer's)
GAIN_DB = -0.5                                                                            # the fixed output gain (samples/stereo2's common gain)


# ---------------------------------------------------------------- the knots, causal

class LiveWindow(sh.Window):
    """spec_maestro.Window whose knots a plugin can place as the events come (every=True: every pedal message after a key-up a knot) and whose knots' values use only what is known at the
    knot before (causal: the damper law's row by the hold known then: True or "sofar" the time since the note-on so far, "long" the longest recorded hold's until the landing).
    every=False, causal=False: today's Window exactly (the known answer of check 1)."""

    every, causal = True, True

    def place(self, x, nums):
        tol = self.tol
        if self.every:
            self.tol = -1.0                                                                # _thin keeps every point whose miss is over tol: all of them
        super().place(x, nums)
        self.tol = tol
        U = self.Ut
        n = self.nUt[:, None]
        ix = torch.arange(U.shape[1], device=U.device)[None]
        prev = torch.cat([torch.zeros_like(U[:, :1]), U[:, :-1]], 1)                       # the knot before (the first: the hammer itself)
        self.info = torch.where(ix < n, self.ont[:, None] + prev, self.ont[:, None] + U)    # [S, NU] s: when each knot's value is fixed
        self._first_contact(x)
        self._hold_knots()
        return self

    CONTACT0 = 1e-3                                                                        # the contact (of the key's middle partial) from which the damper's clock counts as moving

    def _first_contact(self, x):
        """self.fc [S] s: the first moment from the key-up on at which the damper's contact (the key's middle partial, as place() follows it) is over CONTACT0 (inf: not in the window);
        self.c_mid [keys, messages] that contact, self.te the messages' times as the damper follows them."""
        with torch.no_grad():
            te = self.times(x).cpu().numpy()
            mid = torch.as_tensor([self.p0[i] + self.ncl[i] // 2 for i in range(len(self.keys))], device=self.dev)
            c = (m2.contact(x, self.pv, torch.arange(len(self.keys), device=self.dev), self.fp[mid]) * torch.exp(x["spd"] + x["spk"])[:, None]).cpu().numpy()
        self.te, self.c_mid = te, c
        self.fc = np.full(self.S, np.inf)
        for q in np.nonzero(self.damped)[0]:
            if not self.up[q] < self.T / SR:
                continue
            j0 = max(int(np.searchsorted(te, self.up[q], side="right")) - 1, 0)
            cc = c[self.ki[q]]
            if cc[j0] > self.CONTACT0:
                self.fc[q] = self.up[q]
            else:
                k = np.nonzero(cc[j0 + 1:] > self.CONTACT0)[0]
                if len(k):
                    self.fc[q] = max(te[j0 + 1 + k[0]], self.up[q])

    def _hold_knots(self):
        """The (row, knot) entries whose law row differs from today's: a damped strike's knots from its key-up on whose value is fixed before the landing. For each: the law's two rows and
        weights at the hold known then (the time since the note-on so far)."""
        self.h_e = None
        if not self.causal or not self.damped.any():
            return
        info = self.info.cpu().numpy()
        U = self.Ut.cpu().numpy()
        rs, ix, w = [], [], []
        for s in np.nonzero(self.damped)[0]:
            ks = self.st[int(self.key[s])]
            t = self.on[s] + self.ham_s[s] + U[s, :self.nU[s]]
            if self.causal == "frozen":                                                    # the hold frozen at the first contact, kept from then on (after the landing too)
                late = np.nonzero(t >= self.up[s] - 1e-9)[0]
            else:
                late = np.nonzero((t >= self.up[s] - 1e-9) & (info[s, :self.nU[s]] < self.land[s]))[0]
            if not len(late):
                continue
            for u in late:
                if self.causal == "long":                                                  # as if the damper will not land soon (the longest recorded hold's row)
                    h = 1e4
                elif self.causal == "frozen":
                    h = min((self.fc[s] if info[s, u] >= self.fc[s] else info[s, u]) - self.on[s], 1e4)
                    if abs(h - min(self.land[s] - self.on[s], 1e4)) < 1e-9:
                        continue
                else:                                                                      # "sofar" (True): the time since the note-on known at the knot before
                    h = min(info[s, u] - self.on[s], 1e4)
                hw = ks.hold_weights(h)
                j = [q[0] for q in hw] + [hw[0][0]] * (2 - len(hw))
                ww = [q[1] for q in hw] + [0.0] * (2 - len(hw))
                rs.append((s, u))
                ix.append([self.l0[int(self.key[s])] + jj * ks.ncl for jj in j])
                w.append(ww)
        if rs:
            self.h_e = (np.array(rs, int), np.array(ix, int), np.array(w, float))         # [(strike, knot)], [.., 2] the law rows' first index (the key's partials follow), [.., 2]

    def build(self, nums, x, pp, sf=None, ctx=None):
        """spec_music2.Window.build without the members' copies and without the rise's twins: (P, Q). P: dict(kdb, krad [R, NU] per (strike, partial), tau [R] the rise's time), and with
        the per-knot hold where causal. Context and Ring read P["kdb"] (Song.first is set to one row a (strike, partial))."""
        nums.begin(self.pairs)
        Q = [nums.at(k, v) for k, v in self.pairs]
        cdb, crad = torch.cat([q["cdb"] for q in Q]), torch.cat([q["crad"] for q in Q])
        rs = self.r_s
        g = lambda X, ix: torch.gather(X[self.r_curve], 1, ix[rs])
        W = self.cw[rs]
        kdb = (1 - W) * g(cdb, self.ci0) + W * g(cdb, self.ci1)
        krad = (1 - W) * g(crad, self.ci0) + W * g(crad, self.ci1)
        if self.damped.any():
            tabs = [nums.key(k) for k in self.keys if self.st[k].has_law]
            Ldb, Lrad = (self._from0(torch.cat([q[n].reshape(-1, len(self.dk)) for q in tabs])) for n in ("law_db", "law_rad"))
            C = self.clock(x)
            if ctx is not None:
                C = torch.cat([C[:, :1], C[:, :1] + torch.cumsum(ctx["psi"][:, :-1] * torch.diff(C, dim=1), 1)], 1)
            Cd = C.detach()
            seg = lambda c: torch.clamp(torch.searchsorted(self.dk_t, c.contiguous(), right=True) - 1, 0, len(self.dk) - 2)
            j, jl, jr = seg(Cd), seg(Cd - 1e-6), seg(Cd + 1e-6)
            sp = self.dk_t[1:] - self.dk_t[:-1]
            u = torch.clamp((Cd - self.dk_t[j]) / sp[j], 0, 1)
            inl, inr = (Cd - 1e-6 < self.dk_t[-1]), (Cd + 1e-6 < self.dk_t[-1])
            on = (self.ont[:, None] + self.Ut >= torch.as_tensor(self.up, dtype=F64, device=self.dev)[:, None] - 1e-9)[rs]
            for X, o, f in ((Ldb, 0, torch.exp(pp["dmp"])[self.r_part]), (Lrad, 1, None)):
                L = self.l_w[0][:, None] * X[self.l_ix[0]] + self.l_w[1][:, None] * X[self.l_ix[1]]
                sl = (L[:, 1:] - L[:, :-1]).detach() / sp
                v = torch.gather(L, 1, j) * (1 - u) + torch.gather(L, 1, j + 1) * u
                v = (v + 0.5 * (torch.gather(sl, 1, jl) * inl + torch.gather(sl, 1, jr) * inr) * (C - Cd)) * on
                if self.h_e is not None:                                                   # the knots fixed before the landing: the law's row at the hold known then
                    v = v.clone()
                    (se, ue), ix, ww = self.h_e[0].T, self.h_e[1], self.h_e[2]
                    for s_, u_, i_, w_ in zip(se, ue, ix, ww):
                        a, b = self.r0[s_], self.r0[s_ + 1]
                        Lq = w_[0] * X[i_[0]:i_[0] + b - a] + w_[1] * X[i_[1]:i_[1] + b - a]   # [partials, law knots]
                        jj, uu = j[a:b, u_], u[a:b, u_]
                        v[a:b, u_] = (Lq.gather(1, jj[:, None])[:, 0] * (1 - uu) + Lq.gather(1, (jj + 1)[:, None])[:, 0] * uu) * on[a:b, u_]
                if o == 0:
                    kdb = kdb + v * f[:, None]
                else:
                    krad = krad + v
        pr = torch.as_tensor(np.minimum(self.press, 1e9), dtype=F64, device=self.dev)
        if np.isfinite(self.press).any():
            c = m2.contact(x, self.pv[np.clip(np.searchsorted(self.pt, self.press, side="right") - 1, 0, len(self.pv) - 1)], torch.arange(len(self.keys), device=self.dev),
                           torch.full((len(self.keys),), 1000.0, dtype=F64, device=self.dev))[self.ki, np.arange(self.S)]
            st = x["ham"][torch.as_tensor(self.ki, device=self.dev)] * (1 - c) * (10 / math.log(10))
            kdb = kdb + (st[:, None] * torch.clamp((self.ont[:, None] + self.Ut - pr[:, None]) / m2.RAMP_S, 0, 1))[rs]
        if (self.q > 0).any():
            f = 1.0 if sf is None else torch.exp(sf["key"])[self.r_k]
            own = 0.0 if sf is None else sf["part"][self.r_part]
            lw = torch.clamp((self.Ut - 0.256) / (1.024 - 0.256), 0, 1)[rs]
            late = self.s_late[self.r_curve] * f
            if sf is not None and "late" in sf:
                late = late + sf["late"][self.r_part]
            kdb = kdb + self.q_t[rs][:, None] * ((self.s_lev[self.r_curve] * f + own)[:, None] + lw * late[:, None])
        if ctx is not None:
            d = (ctx["phi"][:, :-1] - 1) * ctx["rate"][:, None] * torch.diff(self.Ut[rs], dim=1)
            kdb = kdb + ctx["dl"][:, None] - torch.cat([torch.zeros_like(d[:, :1]), torch.cumsum(d, 1)], 1) / ev.LN10_20
        tau = torch.stack([torch.as_tensor(q["tau"], dtype=F64, device=self.dev) for q in Q])[torch.as_tensor(self.pair, device=self.dev)][rs]
        return dict(kdb=kdb, krad=krad, tau=tau), Q


class LiveRing(sh.Ring):
    """spec_maestro.Ring whose sounding partials' power on the 10 ms grid is the sum of their modes' powers exactly at each grid time under the gain read straight between knots (today's:
    straight in dB between four points a segment, which a later event moves when it puts a knot in the segment)."""

    def powers(self, p, every=False, raw=False):
        if raw and self.w.col is not None:
            p = dict(p, kdb=p["kdb"][:len(self.w.row)].double() - self.w.col[self.w.row][:, None])
        w = self.w
        r, rl, ns = (torch.arange(w.R, device=self.dev), self.r_p, len(self.f)) if every else (self.rows, self.rows_l, len(self.src))
        out = torch.zeros(ns, self.nt, dtype=F64, device=self.dev)
        if not len(r):
            return out
        tg = torch.as_tensor(self.tg, dtype=F64, device=self.dev)
        for pos in torch.arange(len(r), device=self.dev).split(max(int(2e7 // (self.nt * self.e0.shape[1])), 1)):
            q = r[pos]
            rs = w.r_s[q]
            U = w.Ut[rs]
            kdb = p["kdb"][self.first[q], :U.shape[1]].double()
            since = tg[None] - w.ont[rs][:, None]
            tau = since.clamp(min=0)
            last = (w.nUt[rs] - 1)[:, None]
            j = torch.minimum(torch.clamp(torch.searchsorted(U.contiguous(), tau.contiguous(), right=True) - 1, min=0), last)
            j1 = torch.minimum(j + 1, last)
            a, b = U.gather(1, j), U.gather(1, j1)
            u = torch.where(b > a, (tau - a) / torch.where(b > a, b - a, torch.ones_like(a)), torch.zeros_like(a)).clamp(0, 1)
            g = kdb.gather(1, j) * (1 - u) + kdb.gather(1, j1) * u
            P = torch.einsum("rm,rmt->rt", self.e0[q], torch.exp(-2 * self.r0[q][:, :, None] * tau[:, None])) * 10 ** (g / 10)
            out.index_add_(0, rl[pos], torch.where(since >= 0, P, torch.zeros_like(P)))
        return out


class LiveContext(m2.Context):
    """spec_music2.Context reading the pedal at a knot that sits on a message as the message's own value (the knot is the moment it takes effect). mm4's damper delays are clamped to 0, so
    the pedal's knots fall exactly on messages and today's reading picks the value before or after by the knot time's rounding (1e-9 s)."""

    def __init__(self, song, m):
        w = song.win
        pt = w.pt
        w.pt = pt - 1e-6
        try:
            super().__init__(song, m)
        finally:
            w.pt = pt


def song(S, m, w, every=True, causal=True, off=None, read=None):
    """A window w (piece, t0, from, to) of the session S (scripts/spec_maestro.Session) as a live song: spec_maestro.Song with a LiveWindow, placed as spec_maestro.Song.place does (without
    today's thinning of a busy window). off: the note times' offsets: None the MIDI's own (zeros), "found" the session's (today's listening sets), or an array a strike. read: the context
    network's pedal at a knot on a message, "after" (LiveContext; the live default) or "today" (the default with every=False, check 1's known answer)."""
    key = (w[0], w[1])
    keep = S.off.get(key)
    if off is None:
        S.off[key] = np.zeros(len(S.head(w[0], w[1])[0]))
    elif not isinstance(off, str):
        S.off[key] = np.asarray(off, float)
    try:
        s = S.song(w).to(S.dev)
    finally:
        if keep is None:
            S.off.pop(key, None)
        else:
            S.off[key] = keep
    s.win.__class__ = LiveWindow
    s.win.every, s.win.causal = every, causal
    if every:                                                                              # the live form: the ring's sources exactly on its grid (today's four points a segment look ahead)
        s.ring.__class__ = LiveRing
    s.ring.first = torch.arange(s.win.R, device=s.win.dev)                                 # one row a (strike, partial): LiveWindow.build's
    read = read or ("after" if every else "today")
    s.win.read = read
    ctx0 = m2.Context
    if read == "after":
        m2.Context = LiveContext
    most = sh.MOST
    if every:                                                                              # today's thinning of a busy window (its tolerance raised) is today's only (every=False)
        sh.MOST = float("inf")
    try:
        with torch.no_grad():
            sh.Song.place(s, m)
    finally:
        sh.MOST = most
        m2.Context = ctx0
    return s


# ---------------------------------------------------------------- the rows: what each strike and event sounds

class Rows:
    """The sounding rows of a song as the live form makes them (each a partial of a strike's drawn member, or a body mode of an event), every array on the card:
    f, rate [n, KM] Hz, 1/s; a [n, KM] complex (the member's draw in it); kt, lg, ph [n, NU] the knots (s after `on`), the gain (log amplitude) and the turn of phase there; nk [n];
    on [n] s (the hammer, or the event); tau [n] the rise's time (0: none); key [n]; src [n] the strike (or S + the event) it belongs to; info [n, NU] s: when each knot's value is fixed;
    kind [n] 0 a strike's partial, 1 a body mode; part [n] the (strike, partial) row (strikes; -1 for the body)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __len__(self):
        return len(self.on)

    def take(self, i):
        return Rows(**{k: (v[i] if torch.is_tensor(v) and v.dim() and len(v) == len(self) else v) for k, v in self.__dict__.items()})

    @staticmethod
    def cat(a, b):
        out = {}
        for k in a.__dict__:
            x, y = a.__dict__[k], b.__dict__[k]
            if torch.is_tensor(x) and x.dim() >= 2 and x.shape[1] != y.shape[1]:            # pad the knots' width with the last knot
                n = max(x.shape[1], y.shape[1])
                x, y = (torch.cat([z, z[:, -1:].expand(-1, n - z.shape[1])], 1) for z in (x, y))
            out[k] = torch.cat([x, y]) if torch.is_tensor(x) else x
        return Rows(**out)


def numbers(s, m):
    """(P, Q, b, noise, x, slope): the song's numbers as spec_maestro.Song._rows makes them, with LiveWindow.build (no members' copies, no twins): P per (strike, partial) (kdb with the colour
    and the velocity slopes in it: kdb_c), Q the pairs' numbers (the slopes in the body's and the noise's), b the body's rows (spec_music2.Window.events, its twins in), noise its events."""
    w, R = s.win, s.ring
    x, pp, sf = m.window(w)
    w.single = False
    s.soften(m)
    P, Q = w.build(m.nums, x, pp, sf, struck64(s.ctx, m) if s.ctx is not None else None)
    if s.ctx is not None:                                                                  # the struck network's inputs are done with (GBs for a busy window)
        s.ctx.Xt = s.ctx.Xl = s.ctx.u = None
    d = s.moved(m)
    Q = [dict(q, bdb_s=q["bdb_s"] + s.sl_b[i] * d[i], ns=q["ns"] + s.sl_n[i] * d[i]) for i, q in enumerate(Q)]
    col = lambda f: m.h["gain"][w.file] + sh.curve(m.h["col"], f, sh.COL_F)
    w.tint = dict(part=col(R.f0), body=col(np.abs(m.nums.body()[0].detach().cpu().numpy())), band=col(np.sqrt(sg.NOISE_EDGES[:-1] * sg.NOISE_EDGES[1:])))
    w.col = w.tint["part"][R.r_p]
    slope = (s.sl * d[s.sl_of])[w.r_curve]
    P["slope"] = slope
    P["kdb_c"] = P["kdb"] + (w.col + slope)[:, None]
    b, noise = w.events(m.nums, Q, x, m.ped, sf, None)
    kk = np.asarray(R.keys)[R.sk]
    ne = len(w.ev_w) - len(w.member_w)
    s._ev_k = np.concatenate([kk, kk[w.keyups] if len(w.keyups) else [], np.full(ne - w.S - len(w.keyups), 60)]).astype(int)
    M = len(m.nums.body()[0])
    s._ev_t = b["on"][:ne * M:M].cpu().numpy()
    return P, Q, b, noise, x, pp


def struck64(ctx, m):
    """spec_music2.Context.struck in double precision, a row at a time as far as rounding goes (in single precision a row's outputs move in the 7th digit with the batch it is in, and
    inputs with a threshold in them, "sounding" over 1e-10, then flip with it)."""
    n, k = ctx.Xt.shape[:2]
    d = ctx.Xt.shape[2] + ctx.Xl.shape[1]
    W = m.net["net"].detach().double()
    u = []
    for i in torch.arange(n, device=ctx.Xt.device).split(max(1 << 18, k) // k):
        X = torch.cat([ctx.Xt[i].double(), ctx.Xl[i][:, None].expand(-1, k, -1).double()], 2).reshape(len(i) * k, -1)
        u.append(ctx.net(W, X, (d, m2.HID, m2.HID, 3)).reshape(len(i), k, 3))
    u = torch.cat(u)
    return dict(dl=u[:, 0, 0] * 10 / math.log(10), phi=torch.exp(m2.FMAX * torch.tanh(u[..., 1])), psi=torch.exp(m2.FMAX * torch.tanh(u[..., 2])), rate=ctx.rate)


def freeze(nums, vel_map, log=print):
    """The notes network's numbers made once, in one batch, for every key at every velocity the session's map gives (and those +-3, the velocity slopes', and 60, the key's own head),
    then read from there by every window (a plugin's tables): a window's own batch gives the same numbers to the 7th digit only, and which those are depends on the other strikes."""
    import time
    t = time.time()
    if getattr(nums, "_frozen", None) is not None:
        return nums
    keys = sorted(nums.kix)
    v = np.round(np.interp(np.arange(1, 128), np.arange(1, 128), vel_map), 2) if vel_map is not None else np.arange(1.0, 128.0)
    vs = sorted(set(v.tolist()) | set(np.clip(v - 3, 1, 127).tolist()) | set(np.clip(v + 3, 1, 127).tolist()) | {60.0})
    begin = nums.begin
    begin([(k, q) for k in keys for q in vs])
    nums._frozen = (dict(nums.cache), dict(nums.kcache), begin)

    def frozen(pairs):
        c, kc, _ = nums._frozen
        miss = [q for q in pairs if (int(q[0]), float(q[1])) not in c]
        if miss:
            raise KeyError(f"pairs not in the frozen table: {miss[:4]}")
        nums.cache, nums.kcache = dict(c), dict(kc)
    nums.begin = frozen
    log(f"   the notes network made once for {len(keys)} keys x {len(vs)} velocities ({time.time() - t:.0f} s)")
    return nums


def thaw(nums):
    if getattr(nums, "_frozen", None) is not None:
        nums.begin = nums._frozen[2]
        nums._frozen = None


def draws(s, rng, only, how="today", seed=0):
    """(member [S] the drawn member of each strike (evaluator strike id), g [ns] complex: each member's and event's factor). how "today": spec_music2.Song.draw's draws, in its order from
    rng (each draw's place depends on how many strikes and events there are: a later event moves the earlier ones'); "live": each strike's from default_rng([seed, 1, key, its sample]),
    each event's from default_rng([seed, 2, key + 100, its sample]): nothing depends on another event."""
    w = s.win
    if how == "live":
        ns, nm = len(w.ev_w), len(w.member_w)
        g = np.zeros(ns, complex)
        mw, par = w.member_w.cpu().numpy(), w.parent.cpu().numpy()
        member = np.full(w.S, -1)
        on = np.round((w.on + w.ham_s) * SR).astype(np.int64)
        if "strikes" in only:
            for q in range(w.S):
                r = np.random.default_rng([seed, 1, int(w.key[q]), int(on[q]) + (1 << 40)])
                i = np.nonzero(par == q)[0]
                i = r.choice(i, p=mw[i] / mw[i].sum())
                g[i] = np.exp(2j * np.pi * r.random()) / math.sqrt(mw[i])
                member[q] = i
        if "body" in only and ns > nm:
            t, k = s._ev_t, s._ev_k
            for e in range(ns - nm):
                g[nm + e] = np.exp(2j * np.pi * np.random.default_rng([seed, 2, int(k[e]) + 100, int(round(t[e] * SR)) + (1 << 40)]).random())
        return member, g
    ns, nm = len(w.ev_w), len(w.member_w)
    g = np.zeros(ns, complex)
    mw, par = w.member_w.cpu().numpy(), w.parent.cpu().numpy()
    member = np.full(w.S, -1)
    if "strikes" in only:
        for q in range(w.S):
            i = np.nonzero(par == q)[0]
            i = rng.choice(i, p=mw[i] / mw[i].sum())
            g[i] = np.exp(2j * np.pi * rng.random()) / math.sqrt(mw[i])
            member[q] = i
    if "body" in only and ns > nm:
        g[nm:] = np.exp(2j * np.pi * rng.random(ns - nm))
    return member, g


def rows(s, m, num, member, g, only=("strikes", "body")):
    """Rows of the drawn members' partials and of the body's events (spec_music2.Song.draw's sources, without the twins: their rise is the factor on the envelope)."""
    w, dev = s.win, s.win.dev
    P, Q, b, noise, x, pp = num
    KO = torch.as_tensor(np.asarray(s.ring.keys), device=dev)
    kk = KO[torch.as_tensor(s.ring.sk, device=dev)]
    out = None
    gt = torch.as_tensor(g, dtype=C128, device=dev)
    if "strikes" in only and w.S:
        mr = torch.nonzero(torch.isin(w.strike, torch.as_tensor(member[member >= 0], device=dev)))[:, 0]
        r = w.row[mr]
        part = w.r_part[r]
        shp = torch.exp(pp["shp"][part][:, None] * w.tilt[part])
        f = w.f[mr] * m2.tuned(x["cents"][w.pk], x["strc"][w.pk], w.pn, w.pB)[part][:, None]
        a = torch.complex(w.are[mr] * shp, w.aim[mr] * shp) * gt[w.strike[mr]][:, None]
        st = w.r_s[r]
        first = torch.full((w.S,), len(w.member_w), dtype=torch.int64, device=dev).scatter_reduce_(0, w.parent, torch.arange(len(w.member_w), device=dev), "amin")
        out = Rows(mem=w.strike[mr] - first[st], mode=torch.as_tensor(w.rc, device=dev)[r], f=f, rate=w.rate[mr] * torch.exp(pp["dec"][part])[:, None], a=a, kt=w.Ut[st], lg=P["kdb_c"][r] * ev.LN10_20, ph=P["krad"][r], nk=w.nUt[st], on=w.ont[st],
                   tau=P["tau"][r], key=kk[st], src=st, info=w.info[st], kind=torch.zeros_like(st), part=r)
    if "body" in only and len(b["on"]):
        n = len(b["on"]) // 2 if sg.FORM["rise"] > 0 else len(b["on"])                       # the main rows, then their twins (rate + 1 / tau)
        assert sg.FORM["rise"] in (0, 1)
        tau = (1 / (b["rate"][n:, 0] - b["rate"][:n, 0])) if sg.FORM["rise"] > 0 else torch.zeros(n, dtype=F64, device=dev)
        ne = len(w.ev_w) - len(w.member_w)
        up = kk[torch.as_tensor(w.keyups, device=dev)] if len(w.keyups) else kk[:0]
        ek = torch.cat([kk, up, kk.new_full((ne - len(kk) - len(up),), 60)])
        sid = b["strike"][:n] - len(w.member_w)
        kt = b["kt"][:n]
        nmb = len(m.nums.body()[0])
        bo = Rows(mem=torch.zeros_like(sid), mode=torch.arange(n, device=dev) % nmb, f=b["f"][:n], rate=b["rate"][:n], a=torch.complex(b["are"][:n], b["aim"][:n]) * gt[b["strike"][:n]][:, None], kt=kt, lg=b["kdb"][:n] * ev.LN10_20,
                  ph=b["krad"][:n], nk=b["nk"][:n], on=b["on"][:n], tau=tau, key=ek[sid], src=w.S + sid, info=b["on"][:n][:, None] + torch.zeros_like(kt),
                  kind=torch.ones_like(sid), part=torch.full_like(sid, -1))
        out = bo if out is None else Rows.cat(out, bo)
    keep = torch.nonzero(out.a.abs().sum(1) > 0)[:, 0]
    return out.take(keep)


# ---------------------------------------------------------------- the noises' filters (minimum phase)

def minphase(mag, n, floor=1e-9):
    """[n] the minimum-phase filter of the magnitude mag [n // 2 + 1] (rfft bins), by the real cepstrum (the magnitude floored at `floor`)."""
    lg = np.log(np.maximum(mag, floor))
    c = np.fft.irfft(lg, n)
    f = np.zeros(n)
    f[0], f[n // 2] = c[0], c[n // 2]
    f[1:n // 2] = 2 * c[1:n // 2]
    return np.fft.irfft(np.exp(np.fft.rfft(f)), n)


def band_filters(n=1 << 16, keep=1e-8, floor=-60.0, slope=40.0):
    """[NB, L] spec_gen.band_gains' bands as minimum-phase filters (causal; the same magnitude where it is over the floor), cut where what is left is under `keep` of a band's energy. The
    bands' magnitudes are 0 outside their neighbours' centres, and the cepstrum of a magnitude with exact zeros makes the low bands' energy come seconds late; so the magnitude is floored
    at `floor` dB within an octave of the band's centre and `slope` dB an octave lower beyond (a flat -60 dB floor leaked the loud low bands into the near-empty top octave: +4 dB at
    8-12 kHz under the soft pedal). A causal band cannot answer faster than its width allows: half its energy comes 200 ms after the event at 25 Hz, 100 ms at 50 Hz, 32 ms at 160 Hz
    (today's zero-phase bands spread +-48, 24, 8 ms about it, starting before it)."""
    fr = np.fft.rfftfreq(n, 1 / SR)
    G = sg.band_gains(fr)
    cen = np.sqrt(sg.NOISE_EDGES[:-1] * sg.NOISE_EDGES[1:])
    H = []
    for b in range(sg.NB):
        fl = floor - slope * np.maximum(np.abs(np.log2(np.maximum(fr, 1.0) / cen[b])) - 1.0, 0)
        H.append(minphase(np.maximum(G[b], 10 ** (np.maximum(fl, -290) / 20)), n, 1e-300))
    H = np.stack(H)
    e = np.cumsum((H ** 2)[:, ::-1], 1)[:, ::-1] / (H ** 2).sum(1, keepdims=True)
    L = int(max(np.nonzero((e > keep).any(0))[0]) + 1)
    return H[:, :L]


def conv(x, h):
    """x [.., T] through the causal filters h [.., L] (broadcast), the first T samples, on the card (torch in, torch out)."""
    T = x.shape[-1]
    n = 1 << int(math.ceil(math.log2(T + h.shape[-1])))
    return torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(h, n), n)[..., :T]


# ---------------------------------------------------------------- the room's paths, once (spec_maestro.Even's choice, many at a time)

def even_choose(E, f, rate, a, kw, dev, batch=512):
    """(bus [B], turn [B] complex): spec_maestro.Even.choose (E: a stereo_play.Even of one microphone's tails) for B partials at once on the card: f, rate, a [B, KM] (numpy), kw [B]."""
    T = lambda q, t=F64: torch.as_tensor(np.asarray(q), dtype=t, device=dev)
    n, L, BIN = E.n, E.L, E.BIN
    hr = T(E.h[:, :L * BIN].reshape(n * L, BIN))                                           # [n L, BIN]
    p = T(E.p)                                                                             # [NB, L]
    tau = T((np.arange(L) + 0.5) * BIN / SR)
    AT, now_end = T(E.AT), [(t, t) for t in E.AT] + [(t + d, t) for t, d in E.CUT]
    now, end = T([q[0] for q in now_end]), T([q[1] for q in now_end])
    turn = torch.exp(2j * math.pi * torch.arange(E.phases, dtype=F64, device=dev) / E.phases)
    nA = len(E.AT)
    buses, turns = [], []
    for i in range(0, len(f), batch):
        fb, rb, ab, kb = T(f[i:i + batch]), T(rate[i:i + batch]), T(a[i:i + batch], C128), T(kw[i:i + batch])
        B = len(fb)
        w = ab.abs() ** 2 / rb.clamp(min=0.1)
        f0 = (w * fb).sum(1) / w.sum(1)
        eb = torch.exp(-2j * math.pi * f0[None] * torch.arange(BIN, dtype=F64, device=dev)[:, None] / SR)      # [BIN, B]
        hb = (torch.complex(hr @ eb.real, hr @ eb.imag)).reshape(n, L, B)                                    # [n, L, B] (the bins' own phase below)
        hb = hb * torch.exp(-2j * math.pi * f0[None, None] * (torch.arange(L, dtype=F64, device=dev) * BIN / SR)[None, :, None])
        P = (T(sg.band_gains(f0.cpu().numpy())) ** 2).T @ p                                   # [B, L]
        s = 2j * math.pi * (fb - f0[:, None]) - rb                                          # [B, KM]
        def D(t):                                                                          # t [B, ..] -> [B, ..] complex
            e = torch.exp(s[:, None, :] * t.clamp(min=0).reshape(B, -1, 1)) @ ab[:, :, None]
            return torch.where(t.reshape(B, -1) >= 0, e[..., 0], torch.zeros_like(e[..., 0])).reshape(t.shape)
        d = D(AT[None].expand(B, -1))                                                      # [B, 10]
        tt = (now[:, None] - tau[None])[None].expand(B, -1, -1)                            # [B, 15, L]
        G = torch.where(tt <= end[None, :, None], D(tt), torch.zeros(1, dtype=C128, device=dev))
        H = torch.sqrt(kb)[:, None, None] * torch.einsum("nlb,bkl->bnk", hb, G)            # [B, n, 15]
        K = kb[:, None] * ((G.abs() ** 2) @ P[:, :, None])[..., 0]                         # [B, 15]

        def miss(Pq, Eq, x):
            q = Pq.clamp(min=1e-40) / Eq.clamp(min=1e-40)
            return x * (10 * torch.log10(q.clamp(min=1e-12))) ** 2 + (1 - x) * (4.343 * (q - 1)) ** 2
        Ed = d.abs() ** 2 + K[:, :nA]                                                      # [B, 10]
        wt = Ed / (Ed + 1e-5 * Ed.max(1, keepdim=True).values)
        J = (miss((d[:, None, None] + turn[None, :, None, None] * H[:, None, :, :nA]).abs() ** 2, Ed[:, None, None], E.mix[0]) * wt[:, None, None]).sum(3) / wt.sum(1)[:, None, None]
        J = J + E.own * ((miss(H[:, :, :nA].abs() ** 2, K[:, None, :nA], E.mix[1]) * wt[:, None]).sum(2) / wt.sum(1)[:, None] + miss(H[:, :, nA:].abs() ** 2, K[:, None, nA:], E.mix[1]).mean(2))[:, None]
        b = J.reshape(B, -1).argmin(1)
        buses.append((b % n).cpu().numpy())
        turns.append(turn[b // n].cpu().numpy())
    return np.concatenate(buses), np.concatenate(turns)


def tails(room, rng, seed, d, n=16):
    """[n, 2, L] the room's tails as stereo_play.play draws them: the first from rng (after the seed was drawn from it), the others from default_rng([seed, 77]), every second channel from
    default_rng([seed, 78])."""
    r2, more = np.random.default_rng([seed, 78]), np.random.default_rng([seed, 77])
    H = [room.tails(rng, r2, d, ch=2)] + [room.tails(more, r2, d, ch=2) for _ in range(n - 1)]
    L = max(h.shape[1] for h in H)
    return np.stack([np.pad(h, ((0, 0), (0, L - h.shape[1]))) for h in H])


def pair_rows(st, k, v, x, pp):
    """Every member's rows of key k at velocity v as spec_music2.Window._members and build make them (numpy): f, rate [ncl, KM], a [members, ncl, KM] complex, mw [members]; x, pp the
    piano's (m.x, m.pp; the partials numbered over the piano's keys)."""
    keys = sorted(st)
    p0 = int(np.concatenate([[0], np.cumsum([st[q].ncl for q in keys])])[keys.index(k)])
    ks = st[k]
    a, mw = ks.members(v)
    KM = sg.KM
    f, r, am = np.zeros((ks.ncl, KM)), np.ones((ks.ncl, KM)), np.zeros((len(mw), ks.ncl, KM), complex)
    for c, mm in enumerate(ks.modes):
        f[c, :len(mm)], f[c, len(mm):] = ks.f[mm], ks.f[mm[0]]
        r[c, :len(mm)], r[c, len(mm):] = ks.rate[mm], ks.rate[mm[0]]
        am[:, c, :len(mm)] = a[:, mm] * np.sqrt(mw)[:, None]
    n, B = m2.stretch(ks)
    ki = keys.index(k)
    g = lambda q: q.detach().cpu().numpy() if torch.is_tensor(q) else np.asarray(q)
    tu = g(m2.tuned(x["cents"][ki], x["strc"][ki], torch.as_tensor(n, dtype=F64, device=x["cents"].device), torch.as_tensor(B, dtype=F64, device=x["cents"].device)))
    sl = slice(p0, p0 + ks.ncl)
    shp = np.exp(g(pp["shp"][sl])[:, None] * m2.Window._tilt(ks))
    return f * tu[:, None], r * np.exp(g(pp["dec"][sl]))[:, None], am * shp[None], mw


class Live:
    """The live form of mm4: everything that does not depend on the piece, made once (play() renders a song with it).
      mics      stereo_play.Mics (the audience pair)
      room      "r16" | "r1" | "r1e" | "fdn" | None (dry)
      seed      the room's tails (as stereo_play.play draws them from default_rng([seed, 17]))
      vref      the MIDI velocity the room's paths are chosen at (the session's velocity map applied)
      gain_db   the output's fixed gain"""

    def __init__(self, S, m, mics=None, room="r16", seed=0, vref=64, gain_db=GAIN_DB, quiet=-115.0, log=print, tails_from=None, ntails=16):
        import time
        t0 = time.time()
        self.S, self.m, self.dev = S, m, S.dev
        self.mics = mics if mics is not None else SP.Mics()
        self.R = SP.Room.as_recorded(m)
        self.form, self.quiet, self.gain = room, quiet, 10 ** (gain_db / 20)
        self.Hn = torch.as_tensor(band_filters(), dtype=F64, device=self.dev)                 # [NB, L] the noises' bands, minimum phase
        rng = np.random.default_rng([seed, 17]) if tails_from is None else tails_from
        sd = int(rng.integers(1 << 31))
        self.seed = sd
        self.H = tails(self.R, rng, sd, self.mics.spacing)[:ntails]                       # [ntails, 2, L] (r16 with ntails < 16: Even over the first ntails of them)
        self.even = [SP.Even(self.R, [h[c] for h in self.H]) for c in range(2)]
        self.send = self.R.send(m).detach()                                                # [keys] power
        self.keys = sorted(S.st)
        self.vref = vref
        freeze(m.nums, S.vel, log)
        self.table = None
        self.log = log
        log(f"   live: made in {time.time() - t0:.0f} s; the noise bands' filters {self.Hn.shape[1]} samples ({self.Hn.shape[1] / SR:.2f} s); tails {self.H.shape[2] / SR:.2f} s")

    # ---------------------------------------------------------------- the room's paths
    def make_table(self, log=print):
        """The room's path of every (key, member, partial) at the reference velocity, of every body mode by its key's send, and of every string's partial: (bus, turn) per microphone."""
        import time
        t0 = time.time()
        S, m, st = self.S, self.m, self.S.st
        x, pp = m.x, m.pp
        v = float(np.round(np.interp(self.vref, np.arange(1, 128), S.vel), 2)) if S.vel is not None else float(self.vref)
        A = self.mics
        out = {}
        F, Rr, Aa, Kw, idx = [], [], [], [], []
        for c in range(2):
            pass
        rows_k = {}
        for k in self.keys:
            f, r, a, mw = pair_rows(st, k, v, x, pp)
            rows_k[k] = (f, r, a)
        send = self.send.cpu().numpy()
        for c in range(2):
            F, Rr, Aa, Kw, idx = [], [], [], [], []
            for ki, k in enumerate(self.keys):
                f, r, a = rows_k[k]
                dl = A.delay[c, k - 21]
                ph = np.exp(-2j * np.pi * f * dl / SR)                                     # what the microphone hears of a row against the feed's time (stereo_play.draw's Ge, its row gain left out: one factor)
                for j in range(a.shape[0]):
                    F.append(f); Rr.append(r); Aa.append(a[j] * ph); Kw.append(np.full(len(f), send[ki])); idx.append((k, j, len(f)))
            b, tu = even_choose(self.even[c], np.concatenate(F), np.concatenate(Rr), np.concatenate(Aa), np.concatenate(Kw), self.dev)
            o, i0 = {}, 0
            for k, j, n in idx:
                o[(k, j)] = (b[i0:i0 + n], tu[i0:i0 + n])
                i0 += n
            out[c] = o
            log(f"   the room's paths, microphone {c}: {i0} partials ({time.time() - t0:.0f} s)")
        # the body's modes: one a (mode, key's send); the pedal's events send 1
        bf, br = (q.detach().double().cpu().numpy() for q in m.nums.body())
        self.body_tab = {}
        for c in range(2):
            kw = np.concatenate([send, [1.0]])
            f_ = np.repeat(bf[None], len(kw), 0).reshape(-1, 1)
            r_ = np.repeat(br[None], len(kw), 0).reshape(-1, 1)
            b, tu = even_choose(self.even[c], f_, r_, np.ones_like(f_, complex), np.repeat(kw, len(bf)), self.dev)
            self.body_tab[c] = (b.reshape(len(kw), len(bf)), tu.reshape(len(kw), len(bf)))
        self.table = out
        log(f"   the room's paths made in {time.time() - t0:.0f} s")
        return self

    # ---------------------------------------------------------------- one song
    def play(self, s, rng, only=None, parts=False, end="causal", noise="causal", ring="late", table=True, prune=None, keep=None, how="live"):
        """[2, T] the song at the two microphones in the room, times the fixed gain. rng: as stereo_play.play's (the seed drawn from it, the strikes' draws from default_rng(seed) in
        spec_music2.Song.draw's order). Switches for the checks, each today's form when not the live one: end "causal" | "today"; noise "causal" | "today" (zero-phase, from 4 ms before);
        ring "late" | "today"; table True (the room's paths from the fixed table) | False (spec_maestro.Even on the song's loudest rows, as today). prune: pruning's numbers (Prune) or
        None. parts: dict of the parts apart (strikes+body direct, noise direct, ring direct, room) unscaled. keep: a dict the rows, ring and noise's state go in (the dump)."""
        only = {"strikes", "body", "noise", "ring"} if only is None else set(only)
        m, dev, T = self.m, self.dev, s.win.T
        seed = int(rng.integers(1 << 31))
        r = np.random.default_rng(seed)
        if table and self.form == "r16" and self.table is None:
            self.make_table(self.log)
        F = 2 if self.form == "r16" else (1 if self.form else 0)
        nb = len(self.H) if self.form == "r16" else 1
        out = {}
        with torch.no_grad():
            num = numbers(s, m)
            member, g = draws(s, r, only, how, seed)
            direct = torch.zeros(2, T, dtype=F64, device=dev)
            fed = torch.zeros(max(F, 1), nb, T, dtype=F64, device=dev)
            R = rows(s, m, num, member, g, only & {"strikes", "body"}) if only & {"strikes", "body"} else None
            E = self.ring_energy(s, num) if "ring" in only else None
            nv = self.noise_vars(s, num) if "noise" in only and noise == "causal" else None
            stop = masks = None
            if prune is not None:
                prune.prepare(self, s, R, E, nv)
                stop = prune.rows(self, s, R) if R is not None else None
                E = prune.ring(self, s, E) if E is not None else None
                masks = prune.noise(self, s, nv) if nv is not None else None
            if R is not None:
                y, z = self.synth(s, R, F, nb, end, table, stop, keep, None if prune is None else prune.mode_stop)
                direct += y; fed += z
                out["strikes"] = y
                del R
            if "noise" in only:
                y, z = self.noises(s, num, r if how == "today" else None, noise, masks, keep, nv, seed)
                direct += y
                if F:
                    fed[:, 0] += z
                out["noise"] = y
            if "ring" in only:
                y, z = self.ring(s, num, r if how == "today" else None, F, nb, ring, table, E, keep, seed)
                direct += y; fed += z
                out["ring"] = y
            room = self.reverb(fed) if F else torch.zeros_like(direct)
            out["room"] = room
        if keep is not None:
            keep["seed"] = seed
        if parts:
            return {k: v.cpu().numpy() for k, v in out.items()}
        return (self.gain * (direct + room)).cpu().numpy()

    def _kw(self, s, R):
        """[n] each row's power into the room: its key's send (the pedal's events 1), and [n] whether it is a pedal event's."""
        w = s.win
        ki = torch.as_tensor([self.keys.index(k) for k in range(21, 109)], device=self.dev)
        kw = self.send[ki[(R.key.clamp(21, 108) - 21).long()]].clone()
        ped = (R.kind == 1) & (R.src >= w.S + w.S + len(w.keyups))
        kw[ped] = 1.0
        return kw, ped

    def paths(self, s, R, c, kw, ped, a1, Ge):
        """(bus, turn) [n] of every row for microphone c: from the fixed table, or (table False) spec_maestro.Even on the song's own rows as today."""
        dev = self.dev
        bus = np.zeros(len(R), int)
        turn = np.ones(len(R), complex)
        key, mem, mode, kind = (q.cpu().numpy() for q in (R.key, R.mem, R.mode, R.kind))
        T = self.table[c]
        for i in np.nonzero(kind == 0)[0]:
            b, t = T[(int(key[i]), int(mem[i]))]
            bus[i], turn[i] = b[mode[i]], t[mode[i]]
        bt, tt = self.body_tab[c]
        bi = np.nonzero(kind == 1)[0]
        kx = np.where(ped.cpu().numpy()[bi], len(self.keys), np.searchsorted(self.keys, key[bi]))
        bus[bi], turn[bi] = bt[kx, mode[bi]], tt[kx, mode[bi]]
        return torch.as_tensor(bus, device=dev), torch.as_tensor(turn, device=dev)

    def synth(self, s, R, F, nb, end="causal", table=True, stop=None, keep=None, mstop=None):
        """(direct [2, T], feed [F, nb, T]): the rows (stereo_play.draw's sum, the rise as a factor on the envelope)."""
        m, dev, T, A = self.m, self.dev, s.win.T, self.mics
        kw, ped = self._kw(s, R)
        a0 = R.a
        a1 = a0 * torch.sqrt(kw)[:, None]
        wt = a0.abs() ** 2
        f0 = (wt * R.f.abs()).sum(1) / wt.sum(1).clamp(min=1e-300)
        sg_ = torch.gather(R.f, 1, wt.argmax(1, keepdim=True))[:, 0].sign()
        kx = (R.key.clamp(21, 108) - 21).long()
        G = torch.as_tensor(A.gains((f0 * sg_).cpu().numpy(), R.key.cpu().numpy()), device=dev)
        G = G * torch.polar(torch.ones_like(f0)[None], ev.TWO_PI * torch.remainder((f0 * sg_)[None] * torch.as_tensor(A.arrival, dtype=F64, device=dev)[:, kx], 1.0))
        dl = torch.as_tensor(A.delay, device=dev)[:, kx]
        Ge = G[:, :, None] * torch.polar(torch.ones_like(R.f)[None], -ev.TWO_PI * torch.remainder(R.f[None] * dl[:, :, None] / SR, 1.0))
        bus, cturn = [None] * F, [None] * F
        if F == 2:
            for c in range(2):
                if table:
                    bus[c], cturn[c] = self.paths(s, R, c, kw, ped, a1, Ge)
                else:
                    bus[c], cturn[c] = self.even[c](R.f, R.rate, a1 * Ge[c], kw)
        lim = 10 ** (self.quiet / 20)
        on, kt, nk, rate = R.on, R.kt, R.nk, R.rate

        def ends(a):
            env = torch.cat([torch.einsum("rm,rmk->rk", a[q].abs(), torch.exp(-rate[q][:, :, None] * kt[q][:, None])) for q in torch.arange(len(a), device=dev).split(4000)]) * torch.exp(R.lg)
            k = torch.arange(kt.shape[1], device=dev)[None]
            slow = torch.where(a.abs() > 0, rate, torch.full_like(rate, 1e9)).min(1).values
            tail = torch.log(env.gather(1, (nk - 1)[:, None])[:, 0].clamp(min=1e-300) / lim).clamp(min=0) / slow
            last_t = kt.gather(1, (nk - 1)[:, None])[:, 0]
            above = (env > lim) & (k < nk[:, None])
            if end == "today":                                                             # the last knot over the limit, looking ahead
                j = torch.where(above, k, torch.full_like(k, -1)).max(1).values
                e = torch.where(j == nk - 1, last_t + tail, kt.gather(1, torch.minimum(j + 1, nk - 1)[:, None])[:, 0])
                heard = j >= 0
            else:                                                                          # the first knot under it with the next under it too (both known there)
                nxt = torch.cat([above[:, 1:], torch.zeros_like(above[:, :1])], 1)
                quiet_ = (~above) & (~nxt) & (k < nk[:, None])
                u = torch.where(quiet_, k, torch.full_like(k, 1 << 30)).min(1).values
                e = torch.where(u < (1 << 30), kt.gather(1, u.clamp(max=kt.shape[1] - 1)[:, None])[:, 0], last_t + tail)
                heard = u > 0
            n = torch.floor((on + e) * SR).clamp(max=T - 1).long()
            return heard, n
        n0 = torch.ceil(on * SR).clamp(min=0).long()
        h0, e0 = ends(a0)
        h1, e1 = ends(a1) if F else (torch.zeros_like(h0), torch.full_like(e0, -1))
        e0 = torch.where(h0 & (e0 >= n0), e0, n0 - 1)
        e1 = torch.where(h1 & (e1 >= n0), e1, n0 - 1)
        if stop is not None:                                                               # pruning: the row stops at the start of the block it was found under
            e0, e1 = torch.minimum(e0, stop - 1), torch.minimum(e1, stop - 1)
        if keep is not None:
            keep["rows"] = dict(R={k: v.cpu().numpy() for k, v in R.__dict__.items() if torch.is_tensor(v)}, G=G.cpu().numpy(), dl=dl.cpu().numpy(), n0=n0.cpu().numpy(), e0=e0.cpu().numpy(),
                                e1=e1.cpu().numpy(), kw=kw.cpu().numpy(), bus=[None if q is None else q.cpu().numpy() for q in bus], turn=[None if q is None else q.cpu().numpy() for q in cturn])
        out = torch.zeros(2, T, dtype=F64, device=dev)
        fed = torch.zeros(max(F, 1), nb, T, dtype=F64, device=dev)
        n1 = torch.maximum(e0, e1)
        ok = torch.nonzero(n1 >= n0)[:, 0]
        ok = ok[torch.argsort((n1 - n0)[ok])]
        ln = (n1 - n0 + 1)[ok].cpu().numpy()
        b = 0
        while b < len(ok):
            e = b + 1
            while e < len(ok) and ln[e] * (e + 1 - b) <= 2e6:
                e += 1
            q, n = ok[b:e], int(ln[e - 1])
            i = torch.arange(n, device=dev)[None]
            t = (n0[q][:, None] + i).double() / SR - on[q][:, None]
            last = (nk[q] - 1)[:, None]
            c = torch.minimum(torch.clamp(torch.searchsorted(kt[q].contiguous(), t.contiguous(), right=True) - 1, min=0), last)
            d = torch.minimum(c + 1, last)
            Ak, Bk = torch.gather(kt[q], 1, c), torch.gather(kt[q], 1, d)
            u = torch.where(Bk > Ak, (t - Ak) / torch.where(Bk > Ak, Bk - Ak, torch.ones_like(Ak)), torch.zeros_like(Ak)).clamp(0, 1)
            mix = lambda X: torch.gather(X[q], 1, c) * (1 - u) + torch.gather(X[q], 1, d) * u
            lg, ph = mix(R.lg), mix(R.ph)
            tq = R.tau[q][:, None]
            rise = torch.where(tq > 0, -torch.expm1(-t / torch.where(tq > 0, tq, torch.ones_like(tq))), torch.ones_like(t))
            yd = torch.zeros((2,) + t.shape, dtype=F64, device=dev)
            yf = torch.zeros((max(F, 1),) + t.shape, dtype=F64, device=dev)
            for h in range(a0.shape[1]):
                z = a0[q, h]
                if float(z.abs().max()) == 0:
                    continue
                o = torch.exp(lg - rate[q, h][:, None] * t) * rise
                if mstop is not None:                                                      # pruning: this mode stopped
                    o = o * ((n0[q][:, None] + i) < mstop[q, h][:, None])
                th = ev.TWO_PI * torch.remainder(R.f[q, h][:, None] * t, 1.0) + ph
                cs, sn = torch.cos(th) * o, torch.sin(th) * o
                for k in range(2):
                    v = z * G[k, q]
                    yd[k] += v.real[:, None] * cs - v.imag[:, None] * sn
                for k in range(F):
                    v = a1[q, h] * (1 if cturn[k] is None else cturn[k][q])
                    yf[k] += v.real[:, None] * cs - v.imag[:, None] * sn
            idx = n0[q][:, None] + i
            for k in range(2):
                ix = idx + dl[k, q][:, None]
                kp = (idx <= e0[q][:, None]) & (ix <= T - 1)
                out[k].index_add_(0, ix.clamp(max=T - 1).reshape(-1), torch.where(kp, yd[k], torch.zeros_like(yd[k])).reshape(-1))
            for k in range(F):
                ix = idx.clamp(max=T - 1) + (0 if bus[k] is None else bus[k][q][:, None] * T)
                fed[k].view(-1).index_add_(0, ix.reshape(-1), torch.where(idx <= e1[q][:, None], yf[k], torch.zeros_like(yf[k])).reshape(-1))
            b = e
        return out, fed

    def noise_vars(self, s, num):
        """({key: [NB, len(t)] the summed variance of its events, each from its own time on}, t [s, from 3 s before the window: the filters' memory], lead samples). The pedal's events: key -60."""
        dev, T, w = self.dev, s.win.T, s.win
        noise = num[3]
        kk = np.asarray(s.ring.keys)[s.ring.sk]
        keys = [kk] + ([kk[w.keyups]] if len(w.keyups) else [])
        lead = int(3.0 * SR)
        t = (torch.arange(T + lead, device=dev, dtype=F64) - lead) / SR
        kq = [np.asarray(keys[i] if i < len(keys) and len(keys[i]) == len(q[0]) else np.full(len(q[0]), -60), int) for i, q in enumerate(noise)]
        V = {}
        for k in sorted(set(np.concatenate(kq).tolist()) if kq else []):
            sub = []
            for (te, var, kn), q in zip(noise, kq):
                s_ = q == k
                if s_.any():
                    sub.append((np.asarray(te)[s_], var[torch.as_tensor(s_, device=var.device)], kn))
            V[k] = sub                                                                     # its events: the variance is made a key at a time (all at once: GBs)
        return V, t, lead

    def noises(self, s, num, rng, form="causal", masks=None, keep=None, nv=None, seed=0):
        """(direct [2, T], feed [T]): the noises. causal: per key and band white noise times the root of the summed variance from each event on, into each microphone with the key's band gain
        at its delay and into the feed with the root of its send; then each band's minimum-phase filter once per output. today: stereo_play._noises (zero phase, from 4 ms before)."""
        dev, T, A = self.dev, s.win.T, self.mics
        noise = num[3]
        w = s.win
        KO = np.asarray(s.ring.keys)
        kk = KO[s.ring.sk]
        keys = [kk] + ([kk[w.keyups]] if len(w.keyups) else [])
        send = self.send.cpu().numpy()
        sd = lambda k: float(send[self.keys.index(k)]) if k in self.keys else 1.0
        if form == "today":
            y, z = SP._noises(s, noise, [torch.as_tensor(q, device=dev) for q in keys], rng, A, sd)
            return y, z
        if nv is None:
            nv = self.noise_vars(s, num)
        V, t, lead = nv
        NB = sg.NB
        X = torch.zeros(2, NB, len(t), dtype=F64, device=dev)
        Z = torch.zeros(NB, len(t), dtype=F64, device=dev)
        kept = {}
        for k, sub in V.items():
            v0 = variances(sub, t)
            v = v0 * masks[k][0][:, masks[k][1]].double() if masks is not None and k in masks else v0
            g = torch.as_tensor(A.band_gains(abs(k)), dtype=F64, device=dev)
            dl = A.delay[:, int(np.clip(abs(k), 21, 108)) - 21]
            fs = math.sqrt(sd(k) if k > 0 else 1.0)
            if keep is not None:
                kept[k] = v[:, lead::240].cpu().numpy()
            for b in range(NB):
                if float(v0[b].max()) > 0:                                                 # (the draws as without pruning)
                    wn = rng.standard_normal(len(t)) if rng is not None else np.random.default_rng([seed, 3, k + 100, b]).standard_normal(len(t))      # live: a key's band its own noise
                    x = torch.as_tensor(wn, device=dev) * torch.sqrt(v[b])
                    for c in range(2):
                        X[c, b, dl[c]:] += g[c, b] * x[:len(t) - dl[c]]
                    Z[b] += fs * x
        if keep is not None:
            keep["noise"] = dict(var_10ms=kept, lead=lead)
        y = torch.zeros(2, T, dtype=F64, device=dev)
        z = torch.zeros(T, dtype=F64, device=dev)
        for b in range(NB):                                                                # one band at a time (the card)
            y += conv(X[:, b], self.Hn[b][None])[:, lead:]
            z += conv(Z[b], self.Hn[b])[lead:]
        return y, z

    def ring_energy(self, s, num):
        """[partials, nt] the ringing strings' power on the ring's grid (spec_maestro.Ring.energy, driven by the uncoloured sound), in the recording's colour."""
        m = self.m
        P, Q, b, noise, x, pp = num
        w, Rg = s.win, s.ring
        col, w.col = w.col, None
        try:
            E = Rg.energy(m.ring, x, m.nums, Q, dict(kdb=P["kdb"] + P["slope"][:, None]), ctx=s.ctx.ringing(m) if s.ctx is not None else None)
        finally:
            w.col = col
        return E * 10 ** (w.tint["part"] / 10)[:, None]

    def ring(self, s, num, rng, F, nb, form="late", table=True, E=None, keep=None, seed=0):
        """(direct [2, T], feed [F, nb, T]): the ringing strings (stereo_play.draw's), the amplitude between the grid points before the moment (late) or towards the next (today)."""
        m, dev, T, A = self.m, self.dev, s.win.T, self.mics
        P, Q, b, noise, x, pp = num
        w, Rg = s.win, s.ring
        if E is None:
            E = self.ring_energy(s, num)
        lim = 10 ** (self.quiet / 10)
        if form == "late":                                                                 # live: a partial sounds where it is over `quiet` (today: drawn whole if it is over it anywhere in the window, looking ahead)
            E = torch.where(E > lim, E, torch.zeros_like(E))
        kp = torch.nonzero(E.max(1).values > lim)[:, 0]
        amp, fr = torch.sqrt(2 * E[kp]), torch.as_tensor(Rg.f, dtype=F64, device=dev)[kp]
        if form == "late":
            amp = torch.cat([amp[:, :1], amp[:, :-1]], 1)                                  # grid point j's amplitude from j + 1 on: nothing ahead of the moment
        ph = rng.random(len(kp)) if rng is not None else np.array([np.random.default_rng([seed, 4, int(q)]).random() for q in kp.cpu().numpy()])     # live: a string partial its own phase
        ph = torch.as_tensor(ph, dtype=F64, device=dev)
        KO = torch.as_tensor(np.asarray(Rg.keys), device=dev)
        rk = KO[torch.as_tensor(Rg.kof_t, device=dev)[kp]]
        Gr = torch.as_tensor(A.gains(fr.cpu().numpy(), rk.cpu().numpy()), device=dev)
        sq = torch.sqrt(self.send[torch.as_tensor(Rg.kof_t, device=dev)][kp])
        pf, bs = [ph] * max(F, 1), [None] * max(F, 1)
        if F == 2:
            for c in range(2):
                if table:
                    bt, tt = self.ring_paths(Rg, c)
                    bs[c], cc = torch.as_tensor(bt[kp.cpu().numpy()], device=dev), torch.as_tensor(tt[kp.cpu().numpy()], device=dev)
                else:
                    bs[c], cc = self.even[c](fr[:, None], torch.full_like(fr, 0.5)[:, None], ((amp * sq[:, None]).max(1).values.to(C128) * Gr[c])[:, None], sq ** 2)
                pf[c] = ph + torch.angle(cc) / ev.TWO_PI
        if keep is not None:
            keep["ring"] = dict(f=fr.cpu().numpy(), amp=amp.cpu().numpy(), g0=Rg.g0, phase=ph.cpu().numpy(), G=Gr.cpu().numpy(), key=rk.cpu().numpy(), send_root=sq.cpu().numpy(),
                                bus=[None if q is None else q.cpu().numpy() for q in bs], phase_room=[q.cpu().numpy() for q in pf])
        out = torch.zeros(2, T, dtype=F64, device=dev)
        fed = torch.zeros(max(F, 1), nb, T, dtype=F64, device=dev)
        nn = torch.arange(T, device=dev, dtype=F64)
        yy = (nn - Rg.g0) / m2.RDT
        j = torch.clamp(yy.floor().long(), 0, Rg.nt - 2)
        u = (yy - j).clamp(0, 1)
        for c in torch.arange(len(kp), device=dev).split(32):
            e_ = amp[c][:, j] * (1 - u) + amp[c][:, j + 1] * u
            for k in range(2):
                out[k] += (e_ * Gr[k, c].abs()[:, None] * torch.sin(ev.TWO_PI * torch.remainder(fr[c][:, None] * nn / SR + ph[c][:, None], 1.0) + torch.angle(Gr[k, c])[:, None])).sum(0)
            for k in range(F):
                v = e_ * sq[c][:, None] * torch.sin(ev.TWO_PI * torch.remainder(fr[c][:, None] * nn / SR + pf[k][c][:, None], 1.0))
                if bs[k] is None:
                    fed[k, 0] += v.sum(0)
                else:
                    fed[k].index_add_(0, bs[k][c], v)
        return out, fed

    def ring_paths(self, Rg, c):
        """(bus, turn) [the piano's string partials] of microphone c: one mode at rate 0.5 (as stereo_play.draw asks), by the string's key's send; made once a tuning."""
        if not hasattr(self, "_rp"):
            self._rp = {}
        key = (c, float(np.round(np.sum(Rg.f), 6)))
        if key not in self._rp:
            sq2 = self.send[torch.as_tensor(Rg.kof_t, device=self.dev)].cpu().numpy()
            f = np.asarray(Rg.f, float)[:, None]
            self._rp[key] = even_choose(self.even[c], f, np.full_like(f, 0.5), np.ones_like(f, complex), sq2, self.dev)
        return self._rp[key]

    def reverb(self, fed):
        """[2, T] the room from the feed [F, nb, T]."""
        T = fed.shape[-1]
        if self.form == "r16":
            H = torch.as_tensor(self.H, device=self.dev)                                   # [16, 2, L]
            return torch.stack([conv(fed[c], H[:, c]).sum(0) for c in range(2)])
        return conv(fed[0, 0][None], self.room_ir())

    def room_ir(self):
        """[2, L] the one pair of tails of r1 (today's first tail), r1e (it made even) or fdn (the feedback networks' impulse responses)."""
        if getattr(self, "_ir", None) is None:
            if self.form == "r1":
                ir = self.H[0]
            elif self.form == "r1e":
                ir = flat_tails(self.R, self.H[0])
            elif self.form == "fdn":
                ir = fdn_ir(self.R, self.mics.spacing)
            else:
                raise ValueError(self.form)
            self._ir = torch.as_tensor(ir, dtype=F64, device=self.dev)
        return self._ir


def variances(noise, t):
    """[NB, len(t)] the events' summed variance (stereo_play._variances), each event's from its own time on (today's knots begin 4 ms before it)."""
    dev = t.device
    v = torch.zeros(sg.NB, len(t), dtype=F64, device=dev)
    for te, var, kn in noise:
        k = torch.as_tensor(kn, dtype=F64, device=dev)
        full = torch.nn.functional.pad(var.detach().double(), (1, 1))
        for i, t0 in enumerate(te):
            a, b = (int(torch.searchsorted(t, float(t0) + float(q))) for q in (max(float(k[0]), 0.0), k[-1]))
            if b <= a:
                continue
            x = t[a:b] - float(t0)
            j = torch.clamp(torch.searchsorted(k, x.contiguous(), right=True) - 1, 0, len(k) - 2)
            u = ((x - k[j]) / (k[j + 1] - k[j])).clamp(0, 1)
            v[:, a:b] += full[i][:, j] * (1 - u) + full[i][:, j + 1] * u
    return v


# ---------------------------------------------------------------- the rooms with one path

def expected_power(room, fr):
    """[len(fr)] the expected |H(f)|^2 of one of the room's tails: sum over bands of the band's gain squared times its whole level (the fades' sum)."""
    return (sg.band_gains(fr) ** 2 * room.levels.sum(0)[:, None]).sum(0)


def flat_tails(room, h, iters=40, dev="cuda"):
    """r1e: [2, L] a pair of tails as even over frequency as the room's fall allows: alternating projections from today's tails h [2, L] (Griffin and Lim's way): every frequency bin's
    magnitude set to the room's expected level there (the phases kept), then every band's envelope (rms over 10 ms) set to the room's expected fall in that band (spec_maestro's fades),
    the support kept to [0, L); `iters` times, ending on the band envelopes (the fall exact, the magnitudes as near flat as that allows). A steady partial at any frequency then gets nearly
    the room's expected power (what Even's turn of phase did against the direct sound is not done)."""
    L = h.shape[1]
    N = 1 << int(math.ceil(math.log2(2 * L)))
    T = lambda q: torch.as_tensor(q, dtype=F64, device=dev)
    fr = np.fft.rfftfreq(N, 1 / SR)
    want = T(np.sqrt(expected_power(room, fr)))
    G = T(sg.band_gains(fr))                                                               # [NB, bins]
    t = np.arange(L) / SR
    r, k = room.rates, room.levels
    env = T(np.sqrt((k[:, :, None] * r[:, :, None] / SR * np.exp(-r[:, :, None] * t[None, None])).sum(0)))      # [NB, L] the expected rms a sample of each band's white-noise part
    sh_ = T(SP.band_shares(N))
    W = int(0.01 * SR)
    box = torch.ones(1, 1, W, dtype=F64, device=dev) / W
    y = T(h)
    for it in range(iters):
        Y = torch.fft.rfft(y, N)
        Y = want[None] * Y / Y.abs().clamp(min=1e-30)
        y = torch.fft.irfft(Y, N)[:, :L]
        Yb = torch.fft.rfft(y, N)
        out = torch.zeros_like(y)
        for b in range(sg.NB):
            yb = torch.fft.irfft(Yb * G[b], N)[:, :L]
            e = torch.sqrt(torch.nn.functional.conv1d((yb ** 2)[:, None], box, padding=W // 2)[:, 0, :L].clamp(min=1e-300))
            out += yb * (env[b] * torch.sqrt(sh_[b]) / e).clamp(max=1e6)
        y = out
    return band_eq(room, y.cpu().numpy())


def band_eq(room, h):
    """h [2, L] through one minimum-phase EQ a channel that puts every band's energy (read through the band's own filter, zero phase) at the room's level there."""
    L = h.shape[1]
    N = 1 << int(math.ceil(math.log2(2 * L)))
    fr = np.fft.rfftfreq(N, 1 / SR)
    G2 = sg.band_gains(fr) ** 2
    X = np.fft.rfft(h, N, axis=1)
    want = room.levels.sum(0) * SP.band_shares(N)
    out = np.zeros_like(h)
    from scipy.signal import fftconvolve
    for c in range(len(h)):
        e = G2 @ np.abs(X[c]) ** 2 / len(fr)
        out[c] = fftconvolve(h[c], minphase(np.sqrt(G2.T @ (want / np.maximum(e, 1e-300))), N)[:L])[:L]
    return out


def spread_db(room, h, f=(60.0, 8000.0)):
    """The sd over frequency (dB) of a tail pair's |H(f)|^2 against the room's expected level, 60 Hz .. 8 kHz, each channel: how uneven steady partials come out (one random tail: ~5.6)."""
    L = h.shape[1]
    N = 1 << int(math.ceil(math.log2(L)))
    fr = np.fft.rfftfreq(N, 1 / SR)
    k = (fr >= f[0]) & (fr <= f[1])
    X = np.abs(np.fft.rfft(h, N, axis=1)) ** 2
    d = 10 * np.log10(X[:, k] / expected_power(room, fr[k])[None])
    return [round(float(q), 2) for q in d.std(1)]


def fdn(d, gains, A, x, B):
    """The feedback delay network's outputs x_i(n) = sum_j A_ij g_j x_j(n - d_j) + u_i(n) for inputs u [N, n] (all its lines' states [N, n]), in blocks of B samples (B <= min d)."""
    N, n = x.shape
    s = np.zeros((N, n))
    for a in range(0, n, B):
        b = min(a + B, n)
        r = np.stack([s[i, a - d[i]:b - d[i]] if a - d[i] >= 0 else np.concatenate([np.zeros(min(d[i] - a, b - a)), s[i, max(a - d[i], 0):max(b - d[i], 0)]]) for i in range(N)])
        s[:, a:b] = A @ (gains[:, None] * r) + x[:, a:b]
    return s


FDN_LINES = 32
FDN_SPAN = (0.004, 0.025)                                                                  # each fade's delays, log-spaced between these times its T60 (s): a dense tail
DIFFUSE = ((0.0011, 0.6), (0.0023, 0.6), (0.0041, 0.6), (0.0067, 0.6))                     # s, gain: allpasses before the networks (an impulse in comes out spread over ~15 ms)


def fdn_ir(room, d_mics, length=None, seed=7):
    """fdn: [2, L] the impulse response of five feedback delay networks, one a learnt fade (its T60 the same at every frequency: the fades are), each with FDN_LINES lines (delays log-spaced
    over FDN_SPAN x its T60, rounded to primes; one orthogonal mixing matrix; a gain a line for the fade's decay), fed through DIFFUSE's allpasses; each network's two outputs from two random
    tap vectors, band by band (the noise bands' minimum-phase filters) scaled to the fade's learnt level there, the right channel mixed with the left as the diffuse field at the pair's
    spacing (sinc(2 f d / c) at the band's centre)."""
    from scipy.linalg import hadamard
    rng = np.random.default_rng(seed)
    T60 = 6 * math.log(10) / room.rates[:, 0]
    L = length or int(min(5.0, 1.2 * T60.max()) * SR)
    imp = np.zeros(L)
    imp[0] = 1.0
    for dt, g in DIFFUSE:                                                                  # Schroeder allpasses: y(n) = -g x(n) + x(n - D) + g y(n - D)
        D = int(round(dt * SR))
        y = np.zeros(L)
        for a in range(0, L, D):
            b = min(a + D, L)
            y[a:b] = -g * imp[a:b] + (imp[a - D:b - D] + g * y[a - D:b - D] if a >= D else 0)
        imp = y
    share = SP.band_shares()
    primes = lambda q: np.array([next(p for p in range(int(v), int(v) + 2000) if all(p % k for k in range(2, int(p ** 0.5) + 1))) for v in q])
    out = np.zeros((2, L))
    Hm = hadamard(FDN_LINES) / math.sqrt(FDN_LINES)
    for q in range(len(T60)):
        d = primes(np.exp(np.linspace(math.log(FDN_SPAN[0] * T60[q] * SR), math.log(FDN_SPAN[1] * T60[q] * SR), FDN_LINES)))
        d = np.maximum(d, 8)
        g = np.exp(-0.5 * room.rates[q, 0] * d / SR)                                       # a pass through a line: the power falls as exp(-rate t)
        P = np.diag(rng.choice([-1.0, 1.0], FDN_LINES))
        A = P @ Hm @ np.diag(rng.choice([-1.0, 1.0], FDN_LINES))
        bvec = rng.standard_normal(FDN_LINES) / math.sqrt(FDN_LINES)
        s = fdn(d, g, A, bvec[:, None] * imp[None], int(min(d.min(), 256)))
        c1, c2 = rng.standard_normal(FDN_LINES), rng.standard_normal(FDN_LINES)
        c2 -= c1 * (c1 @ c2) / (c1 @ c1)
        y1, y2 = c1 @ s, c2 @ s
        n = 1 << int(math.ceil(math.log2(2 * L)))
        fr = np.fft.rfftfreq(n, 1 / SR)
        G2 = sg.band_gains(fr) ** 2                                                       # [NB, bins]
        Y1, Y2 = np.fft.rfft(y1, n), np.fft.rfft(y2, n)
        e1, e2 = G2 @ np.abs(Y1) ** 2 / len(fr), G2 @ np.abs(Y2) ** 2 / len(fr)           # each band's energy of the two outputs (Parseval, per bin)
        k = room.levels[q] * share                                                         # what each band should have
        eqm = lambda e: (lambda q: np.maximum(q, 1e-2 * q.max()))(np.sqrt(G2.T @ (k / np.maximum(e, 1e-300))))   # floored: under 20 Hz the bands' gains go to 0 (the cepstrum then misplaces the low end)
        eq1 = minphase(eqm(e1), n)[:L]                                                     # one minimum-phase EQ a fade and output: the band levels exactly
        eq2 = minphase(eqm(e2), n)[:L]
        from scipy.signal import fftconvolve
        out[0] += fftconvolve(y1, eq1)[:L]
        out[1] += fftconvolve(y2, eq2)[:L]
    n = 1 << int(math.ceil(math.log2(2 * L)))                                              # the right channel alike the left as a diffuse field at the pair's spacing (as stereo_play.Room.tails, per bin)
    fr = np.fft.rfftfreq(n, 1 / SR)
    gam = np.sinc(2 * fr * d_mics / SP.C_AIR)
    X0, X1 = np.fft.rfft(out[0], n), np.fft.rfft(out[1], n)
    out[1] = np.fft.irfft(gam * X0 + np.sqrt(1 - gam ** 2) * X1, n)[:L]
    return out


def room_read(room, h):
    """[(band centre Hz, T60 s read by backward integration -5..-35 dB, its setting s, level dB re the direct sound, its setting dB, L/R coherence)] of a pair of tails h [2, L], every third band
    from 100 Hz to 9 kHz (stereo_play's check 5)."""
    L = h.shape[1]
    N = 1 << int(math.ceil(math.log2(L)))
    Gb = sg.band_gains(np.fft.rfftfreq(N, 1 / SR))
    X = np.fft.rfft(h, N, axis=-1)
    sh_ = SP.band_shares(N)
    T60 = room.t60()
    o = []
    for b, c in enumerate(SP.band_centres()):
        if c < 100 or c > 9000 or b % 3:
            continue
        y = np.fft.irfft(X * Gb[b], N, axis=-1)[..., :L]
        edc = np.cumsum((y ** 2).mean(0)[::-1])[::-1]
        tt = np.arange(L) / SR
        Ld = 10 * np.log10(edc / edc[0])
        k = (Ld < -5) & (Ld > -35)
        t60 = -60 / np.polyfit(tt[k], Ld[k], 1)[0]
        lev = 10 * np.log10((y ** 2).sum(-1).mean() / sh_[b])
        coh = (y[0] * y[1]).sum() / np.sqrt((y[0] ** 2).sum() * (y[1] ** 2).sum())
        o.append((round(float(c)), round(float(t60), 2), round(float(T60[b]), 2), round(float(lev), 1), round(float(10 * np.log10(room.levels[:, b].sum())), 1), round(float(coh), 2)))
    return o


# ---------------------------------------------------------------- pruning (off by default)

class Prune:
    """Prunes what cannot be heard, causally, deciding every `every` samples (whole blocks): a source is under when its power is `thr` dB under all that sounds in its third-octave band
    (the noise bands' edges; the band's level the mean over the step) and under `floor` dB (power re 1, about dBFS at the fixed gain). A strike's partial (a row, judged by the sum of its
    modes' powers: a complex sum's beat nulls stopped loud partials) or a body mode stops for good the first time it is under, not before three rise times; a ringing string's partial and
    a key's noise band are gated off while the most they reach over the step is under (an event in the step opens them again). The levels are the dry sound's (a source's mean power over
    the microphones is its power: stereo_play.Mics). The same rule as the C++ engine's (vst2/)."""

    def __init__(self, thr=30.0, floor=-100.0, every=4 * BLOCK):
        self.thr, self.floor, self.every = thr, floor, every
        self.levels = None

    def grid(self, T):
        return torch.arange(0, T, self.every, dtype=F64) / SR

    def _row_power(self, R, q, tg):
        """[len(q), KM, len(tg)] each mode's power at the grid times tg (0 before the row's start)."""
        t = tg[None] - R.on[q][:, None]
        tt = t.clamp(min=0)
        last = (R.nk[q] - 1)[:, None]
        c = torch.minimum(torch.clamp(torch.searchsorted(R.kt[q].contiguous(), tt.contiguous(), right=True) - 1, min=0), last)
        d = torch.minimum(c + 1, last)
        A, B = torch.gather(R.kt[q], 1, c), torch.gather(R.kt[q], 1, d)
        u = torch.where(B > A, (tt - A) / torch.where(B > A, B - A, torch.ones_like(A)), torch.zeros_like(A)).clamp(0, 1)
        lg = torch.gather(R.lg[q], 1, c) * (1 - u) + torch.gather(R.lg[q], 1, d) * u
        tq = R.tau[q][:, None]
        rise = torch.where(tq > 0, -torch.expm1(-tt / torch.where(tq > 0, tq, torch.ones_like(tq))), torch.ones_like(tt))
        P = ((R.a[q].abs() ** 2 / 2)[:, :, None] * torch.exp(-2 * R.rate[q][:, :, None] * tt[:, None])).sum(1) * torch.exp(2 * lg) * rise ** 2   # the sum of the modes' powers (a complex sum's beat nulls stopped loud partials)
        self._young = t < 3 * tq                                                           # not judged before three rise times (the rise is near 0 at the onset)
        return torch.where(t >= 0, P, torch.zeros_like(P))

    def band_of(self, f):
        return torch.clamp(torch.searchsorted(torch.as_tensor(sg.NOISE_EDGES, dtype=F64, device=f.device), f.abs().contiguous()) - 1, 0, sg.NB - 1)

    def prepare(self, live, s, R, E, noise_v):
        """The running level of every band on the grid: the rows' modes, the ringing partials (E [partials, nt] on the ring's grid) and the noises (noise_v: {key: [NB, len(t)]} and t)."""
        dev, T = live.dev, s.win.T
        tg = self.grid(T).to(dev)
        B = torch.zeros(sg.NB, len(tg), dtype=F64, device=dev)
        for q in (torch.arange(len(R), device=dev).split(2000) if R is not None else []):
            P = self._row_power(R, q, tg)
            B.index_add_(0, self.band_of(self._f0(R, q)), P)
        Rg = s.ring
        if E is None:
            E = torch.zeros(len(Rg.f), Rg.nt, dtype=F64, device=dev)
        j = torch.clamp(((tg * SR - Rg.g0) / m2.RDT).floor().long() - 1, 0, Rg.nt - 1)     # a grid point late, as heard
        bf = self.band_of(torch.as_tensor(Rg.f, dtype=F64, device=dev))
        B.index_add_(0, bf, E[:, j])
        shr = torch.as_tensor(SP.band_shares(), dtype=F64, device=dev)
        v, t, lead = noise_v if noise_v is not None else ({}, None, 0)
        ix = torch.searchsorted(t, tg) if t is not None else None
        self.Vg = {}
        ns = len(tg)
        for k, sub in v.items():
            V = variances(sub, t)[:, lead:]
            V = torch.nn.functional.pad(V, (0, ns * self.every - V.shape[1])).reshape(sg.NB, ns, self.every)
            self.Vg[k] = V.amax(2)                                                         # the most the key's started events reach over each step (an event in the step opens it)
            B += V.mean(2) * shr[:, None]
        self.B, self.tg = B, tg
        return self

    def _stop(self, P, band, young=None):
        """[n] the first grid index at which P [n, len(tg)] is under the band's level by thr and under the floor (len(tg): never); young [n, len(tg)]: not judged there."""
        lim = torch.minimum(self.B[band] * 10 ** (-self.thr / 10), torch.full_like(P, 10 ** (self.floor / 10)))
        started = torch.cumsum(P > 0, 1) > 0
        under = (P < lim) & started
        if young is not None:
            under = under & ~young
        idx = torch.arange(P.shape[1], device=P.device)[None].expand_as(P)
        return torch.where(under, idx, torch.full_like(idx, P.shape[1])).min(1).values

    @staticmethod
    def _f0(R, q):
        w = R.a[q].abs() ** 2
        return (w * R.f[q].abs()).sum(1) / w.sum(1).clamp(min=1e-300)

    def rows(self, live, s, R):
        """[n] the sample at which each row stops. A row stops whole: its modes lie within a few Hz and partly cancel, so stopping one alone can make the partial louder (mode_stop: the row's
        stop for each of its modes)."""
        tg = self.tg
        st = torch.zeros(len(R), dtype=torch.int64, device=live.dev)
        for q in torch.arange(len(R), device=live.dev).split(2000):
            P = self._row_power(R, q, tg)
            st[q] = self._stop(P, self.band_of(self._f0(R, q)), self._young) * self.every
        st = torch.where(st >= len(tg) * self.every, torch.full_like(st, 1 << 40), st)
        self.mode_stop = st[:, None].expand(-1, R.a.shape[1])
        return st

    def gate(self, P, band):
        """[n, len(tg)] bool: on, but where P is under its band's level by thr and under the floor (for what is struck again: a ringing string, a key's noise band)."""
        lim = torch.minimum(self.B[band] * 10 ** (-self.thr / 10), torch.full_like(P, 10 ** (self.floor / 10)))
        return ~(P < lim)

    def ring(self, live, s, E):
        """E [partials, nt] at 0 on the ring's grid points heard in a decision step where the partial was under both limits (a gate: a string is set ringing again)."""
        Rg = s.ring
        tg = self.tg
        j0 = torch.clamp(((tg * SR - Rg.g0) / m2.RDT).floor().long() - 1, 0, Rg.nt - 1)
        j1 = torch.clamp((((tg * SR + self.every) - Rg.g0) / m2.RDT).floor().long() - 1, 0, Rg.nt - 1)
        bf = self.band_of(torch.as_tensor(Rg.f, dtype=F64, device=live.dev))
        on = self.gate(torch.maximum(E[:, j0], E[:, j1]), bf)                              # [partials, decisions]: the most over the step (heard straight between grid points)
        g = (Rg.g0 + m2.RDT * torch.arange(Rg.nt, device=live.dev)) + m2.RDT              # a grid point is heard from the next one on
        d = torch.clamp(torch.div(g, self.every, rounding_mode="floor"), 0, len(tg) - 1)
        return E * on[:, d]

    def noise(self, live, s, nv):
        """{key: (gate [NB, decisions], [len(t)] each sample's decision)}: each key's band gated (its power: the variance times the band's share of white noise)."""
        V, t, lead = nv
        shr = torch.as_tensor(SP.band_shares(), dtype=F64, device=live.dev)
        ix = torch.searchsorted(t, self.tg).clamp(max=len(t) - 1)
        bands = torch.arange(sg.NB, device=live.dev)
        out = {}
        d = torch.clamp(torch.div((t * SR).round().long(), self.every, rounding_mode="floor"), 0, len(self.tg) - 1)
        for k in V:
            out[k] = (self.gate(self.Vg[k] * shr[:, None], bands), d)                       # [NB, decisions] and each sample's decision: a gate (the key is struck again)
        return out

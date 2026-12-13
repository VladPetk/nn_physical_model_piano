"""Every part of the sound in the loudness model, each behind a switch and each at its start changing nothing (2026-12-12; the owner's ladder, step 2; the design and its
reasons: runs/spec_music/whole/log.txt).

Whole is made once per window from its LawWindow (spec_damper) and holds what does not change while the numbers move: the window's strike-partials, the ring's pairs, the events
of the other noises, the network's inputs. Its parts:
  per strike-partial log power  spl(x): the soft pedal per partial (sfp), the struck note's own change by its free matching strings (own), the network (net); spec_piece.Window.waves
                                and spec_gains.Kept._gains put it on a strike's partials;
  a hammer on a sounding string hammer(): from the key's next press on, the old strike's whole sound times exp(ham[key] d / 2); the same two places;
  energy added to the cells     levels(x, cells): the ring of the free strings and the other noises, one function for the exact code and the fast step (they agree on it by construction).
Switches: `parts`, a set among PARTS; a part not in it is not in the model, and a number of it at its start changes nothing either way.

The context network (2026-12-12, the owner's go; it replaces the 9-16-16-1 `net`, which was never switched on). It adds no sound: it sets controls of the sources the model has, from the state
at that moment and before, never ahead. Two networks, one per kind of sound (their inputs differ: a ringing partial has no strike, velocity or old sound):
  net  (NET, part "net")   every carried struck partial of every strike, on its own grid of GRID samples from its onset (spec_piece's, the velocity's delay in it), up to where the exact
                           code carries it (held after): (1) at the onset only, a change of its starting log power (into spl); (2) phi, a factor on its own decay rate; (3) psi, a factor
                           on how fast the damper's clock runs for it (how hard the damper bites, on top of spec_damper's law). (2), (3): exp(FMAX tanh(u)), between 1/7 and 7, and on
                           rates: the own time is s_eff(t) = int phi ds (s = t - C, C the damper's clock), the clock read on the release curve is C_eff(t) = int psi dC, so nothing
                           jumps (flows(), grid(), at()). The attack's gain and the travel stay on today's clock.
  rnet (RNET, part "rnet") every ringing partial of a free string (the ring's targets), every RSTEP-th step of the ring's grid, held between: a factor on what it takes in and on its decay.
Every input is made once, from the MIDI and the scaffold at the window's start, none from a number being trained: listed in NET_INPUTS and RNET_INPUTS. Those that read the law (net's
contact and free strings, rnet's string freedom, and the part own's free strings at the strike) are made from the law x0 and again by relaw(x) from any law, without a gradient (2026-12-12:
before, a Whole made without x0 read the hard step at 64 whatever law it was used with). The last layers start at 0: then nothing changes; numbers of the old 9-16-16-1 net load and change nothing (they were never trained).
"""
import math

import numpy as np
import torch

from . import spec_model as sm, spec_piece as sp

SR, F32, F64 = sp.SR, sp.F32, sp.F64
PARTS = ("hammer", "ring", "noise", "softp", "own", "net", "rnet")
NUMBERS = ("sfp", "own", "ham", "noise", "ring", "ringkp", "ringk", "rwid", "net", "rnet")
GAP = 2.0                                                                         # Hz: the ring's pairs
KINDS = ("key down", "pedal down", "soft down", "soft up", "sostenuto down", "sostenuto up", "pedal up")      # pedal up: only with Whole's switch pedal_up (2026-12-12)
BANDS = np.array([125, 250, 500, 1000, 2000, 4000, 8000], float)               # the noises' octaves: under 125, .., over 8000
TBIN = (np.array([0, .01, .02, .04, .08, .16, .32, .64, 1.28, 2.56, 5.12]) * SR).astype(np.int64)
DT, DTN = 240, 60                                                                 # samples: the ring's grid, the noises'
NET = (18, 32, 32, 3)                                                             # the struck partials' network: NET_INPUTS -> start, phi, psi
RNET = (6, 32, 32, 2)                                                             # the ringing partials': RNET_INPUTS -> intake, decay
NET_OLD = (9, 16, 16, 1)                                                          # before the context network (never switched on): loads, changes nothing
NET_INPUTS = ("key", "partial's frequency", "velocity", "soft pedal at the strike", "old sound of the key's last strike", "time since the strike", "key held", "time since the key-up",
              "sustain's value", "sustain's speed", "time since it last went down", "time since it last came up", "sostenuto holds the damper", "the law's contact (x0)",
              "free matching strings", "other sounding partials within 2 Hz over this one", "gap to the nearest sounding one", "time since its key was struck")
RNET_INPUTS = ("key", "partial's frequency", "how free its string is (x0)", "sustain's value", "sustain's speed", "what flows into it (the scaffold's)")
GRID = 960                                                                        # samples (40 ms): the network's grid
RSTEP = 4                                                                         # rnet: every fourth step of the ring's grid (DT): 40 ms
FMAX = 2.0                                                                        # a factor exp(FMAX tanh(u)): 1/7.4 .. 7.4
TAU0, NEVER = 0.05, 60.0                                                          # s: times enter as log(1 + t / TAU0) / 4; "never" is NEVER s ago
ATT_EDGES = np.concatenate([[0.0], np.array([250, 500, 1000, 2000, 4000, 8000], float) / math.sqrt(2), [SR / 2]])     # the attack's octave bands (stage2.OCT), their edges
RAMP = 1200                                                                       # samples: the hammer's change of the old sound comes in over 50 ms (linear in log level)
LEAD = 20 * SR                                                                    # the ring's grid starts at most this long before the window


def ramp(t):
    """0 before the press, 1 from RAMP samples after it, straight between."""
    return torch.clamp(t / RAMP, 0, 1)


def pairs(tab):
    """(a, b, gap Hz, the key pairs' index, their number): every partial a and partial b of another key within GAP Hz, both ways (a sounds, b rings); kept on the tables."""
    if getattr(tab, "_pairs", None) is None:
        f = np.bincount(tab.part_np, weights=tab.f.cpu().numpy(), minlength=tab.np) / np.maximum(np.bincount(tab.part_np, minlength=tab.np), 1)
        key = np.repeat(np.arange(len(tab.keys)), tab.P)
        o = np.argsort(f)
        fs, A, B = f[o], [], []
        for x in range(len(o)):
            y = x + 1
            while y < len(o) and fs[y] - fs[x] < GAP:
                if key[o[x]] != key[o[y]]:
                    A += [o[x], o[y]]
                    B += [o[y], o[x]]
                y += 1
        A, B = np.array(A, np.int64), np.array(B, np.int64)
        kp, kpi = np.unique(key[A] * 1000 + key[B], return_inverse=True)
        tab._pairs = (A, B, np.abs(f[A] - f[B]), kpi, len(kp), f, key)
    return tab._pairs


def noise_weights(fc, sf, flm):
    """[filters, bands] the level band b's noise at the floor's level puts in each filter's cells (2026-12-12): the floor's level inside the filter (flm: not its first cell, which
    holds half a window: -3.01 dB) shared out by the filter's response, exp(-((f - fc) / sf)^2) as the ring's kappa has it, over the band's frequencies. Before, each filter took
    its own band's energy times the first cell's floor: band noise of a table's energy read 3 dB over it in the narrow filters, and the octave filters on a band's edge saw one band."""
    from scipy.special import erf
    ed = np.concatenate([[0.0], BANDS, [SR / 2]])
    fc, sf = np.asarray(fc, np.float64)[:, None], np.asarray(sf, np.float64)[:, None]
    sh = 0.5 * (erf((ed[None, 1:] - fc) / sf) - erf((ed[None, :-1] - fc) / sf))
    return np.asarray(flm, np.float64)[:, None] * sh / np.maximum(sh.sum(1, keepdims=True), 1e-300)


def start(tab, seed=20261212):
    """Every new number at its start: nothing changes. The network's hidden layers at random (seeded), its last layer at 0."""
    d = tab.dev
    z = lambda *n: torch.zeros(*n, dtype=F64, device=d)
    A, B, gap, kpi, nkp, f, key = pairs(tab)
    r = np.random.default_rng(seed)

    def init(sizes):
        w = []
        for a, b in zip(sizes[:-2], sizes[1:-1]):
            w += [r.normal(0, 1 / math.sqrt(a), (b, a)).ravel(), np.zeros(b)]
        w += [np.zeros(sizes[-1] * sizes[-2]), np.zeros(sizes[-1])]
        return torch.as_tensor(np.concatenate(w), dtype=F64, device=d)
    return dict(sfp=z(tab.np), own=z(tab.np), ham=z(len(tab.keys)), noise=z(len(KINDS), len(BANDS) + 1, len(TBIN) - 1), ring=z(len(A)), ringkp=z(nkp), ringk=z(len(tab.keys)),
                rwid=z(1), net=init(NET), rnet=init(RNET))


def nsize(sizes):
    """How many numbers a network of these sizes has."""
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def last(sizes):
    """How many of them are its last layer's (at the end of the vector)."""
    return sizes[-2] * sizes[-1] + sizes[-1]


def bounds(tab):
    """{number: (lowest, highest)} of those with bounds: the noises' and the ring's strengths are energies, at 0 at their start."""
    return dict(noise=(0.0, None), ring=(0.0, None), ringkp=(0.0, None), ringk=(0.0, None))


def _net(w, X, sizes=NET):
    """A network (tanh between its layers, straight at the end) on its inputs X [n, sizes[0]]: [n, sizes[-1]]."""
    o, a = 0, X
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        W = w[o:o + n_in * n_out].reshape(n_out, n_in)
        o += n_in * n_out
        bb = w[o:o + n_out]
        o += n_out
        a = a @ W.T + bb
        if i < len(sizes) - 2:
            a = torch.tanh(a)
    return a


def _lt(t):
    """A time (s, >= 0) as an input."""
    return np.log1p(np.maximum(t, 0) / TAU0) / 4


def _eff(PHI, PC, L, t):
    """The own time the network makes of t (samples after the onset; [r, n]) for the rows L [r, K] of the grid's factors PHI and their sum PC [rows, k] (spec_piece's free stretches,
    where the damper's clock is 0): PC[k] + PHI[k] (t - k GRID), k = t's cell (the last held after the grid). [r, K, n]."""
    k1 = PHI.shape[1]
    k = torch.clamp(torch.div(t, GRID, rounding_mode="floor"), 0, k1 - 1).long()
    ix = (L[..., None] * k1 + k[:, None, :]).reshape(-1)
    return (PC.reshape(-1).index_select(0, ix) + PHI.reshape(-1).index_select(0, ix) * (t - k * GRID)[:, None, :].expand(*L.shape, -1).reshape(-1)).reshape(*L.shape, -1)


def at(L, k, s, C, SE, CE, PHI, PSI, sk, Ck):
    """The own time and the clock the network makes, at times in the cells k [r, n] of rows L [r, K] (into the grid's tables SE, CE, PHI, PSI, sk, Ck [rows, k1], as grid() makes them),
    where the own time is s and the clock C [r, K, n]: (SE[k] + PHI[k] (s - sk[k]), CE[k] + PSI[k] (C - Ck[k]))."""
    k1 = SE.shape[1]
    ix = (L[..., None] * k1 + k[:, None, :]).reshape(-1)
    g = lambda A: A.reshape(-1).index_select(0, ix).reshape(s.shape)
    return g(SE) + g(PHI) * (s - g(sk)), g(CE) + g(PSI) * (C - g(Ck))


def grid(PHI, PSI, Ck):
    """The grid's tables for rows whose clock at the grid's points is Ck [rows, k1] (PHI, PSI [rows, k1] their factors): (SE, CE, sk), the own time and the clock the network makes at
    the points and the own time there. A row at factors 1 gives SE = sk, CE = Ck: no change."""
    sk = GRID * torch.arange(Ck.shape[1], dtype=F64, device=Ck.device)[None] - Ck
    z = torch.zeros(len(Ck), 1, dtype=F64, device=Ck.device)
    return torch.cat([z, torch.cumsum(PHI[:, :-1] * torch.diff(sk, dim=1), 1)], 1), torch.cat([z, torch.cumsum(PSI[:, :-1] * torch.diff(Ck, dim=1), 1)], 1), sk


def terms(s):
    """How many terms of exp(s tau), |tau| <= 1, keep it within 1e-7 of itself where |s| <= s."""
    if s <= 0:
        return 1
    n, t = 1, s
    while t * math.exp(2 * s) >= 1e-7 and n < 60:
        n += 1
        t *= s / n
    return n


def _contact(z, key, v):
    """The law's contact (spec_damper: 1 / (1 + e^z), straight in z between its knots, key added to -z) at pedal values v for keys key; no gradient."""
    from .spec_damper import KNOTS
    zz = np.interp(np.asarray(v, float), KNOTS, z.detach().cpu().numpy()) - key.detach().cpu().numpy()
    return 1 / (1 + np.exp(np.clip(zz, -50, 50)))


def _between(v, dev):
    """(j, u) tensors: pedal values v between the law's knots j and j + 1, u of the way (np.interp's: held at the ends)."""
    from .spec_damper import KNOTS
    v = np.asarray(v, float)
    j = np.clip(np.searchsorted(KNOTS, v, side="right") - 1, 0, len(KNOTS) - 2)
    u = np.clip((v - KNOTS[j]) / (KNOTS[j + 1] - KNOTS[j]), 0, 1)
    return torch.as_tensor(j, device=dev), torch.as_tensor(u, dtype=F64, device=dev)


class Whole:
    """One window's parts. w: its LawWindow (tables, strikes, controls, batches); z: the piece's MIDI (soft and sostenuto lines); t0: the window's start (s); fl [ntot] the floor."""

    def __init__(self, w, z, t0, fl, parts=(), x0=None, pedal_up=False, knock=None):
        """pedal_up (a switch, off by default): the pedal's lift (a crossing of 64 downward) an event of its own kind, KINDS[6]. knock (off by default): (a [keys, bands], p [bands]) the
        key-down's weight per band, e^a[key, band] (v / 64)^p[band], in place of (v / 64)^2 for all bands (the knock's form from the single notes; tables' keys order)."""
        tab, S, c, dev = w.tab, w.S, w.ctl, w.dev
        self._t0 = t0
        self.parts, self.dev, self.T, self.np_ = set(parts), dev, w.T, tab.np
        assert self.parts <= set(PARTS), self.parts - set(PARTS)
        F = w.F
        T = lambda a, t=torch.int64: torch.as_tensor(np.asarray(a), dtype=t, device=dev)
        nS = len(S)
        # the strike-partials
        self.ki = np.array([tab.at[int(k)] for k in S.key])
        self.P = tab.P[self.ki]
        self.sp_off = np.concatenate([[0], np.cumsum(self.P)])
        self.nsp = int(self.sp_off[-1])
        sp_s = np.repeat(np.arange(nS), self.P)
        sp_a = np.concatenate([tab.p0[k] + np.arange(tab.P[k]) for k in self.ki]) if nS else np.zeros(0, int)
        self.sp_s, self.sp_a = T(sp_s), T(sp_a)
        on = np.asarray(S.on, np.int64)
        self.on = on
        land = np.where(np.asarray(S.end) < 1 << 39, on + np.minimum(np.asarray(S.end), 1 << 39), 1 << 40)
        self.land_ = land
        # the soft pedal of each strike-partial (log power at its pedal, sp.softens) and of its attack's bands
        so, sb = np.zeros(self.nsp), np.zeros((nS, sm.NB))
        for i in range(nS):
            if S.soft[i] > 0:
                q = sp.softens(tab, self.ki[i], S.vel[i], S.soft[i])
                so[self.sp_off[i]:self.sp_off[i + 1]], sb[i] = q[0], q[1]
        self.so, self.sb = T(so, F64), T(sb, F64)
        # the pedal at any sample, the keys held, how free every key's string is on the ring's grid
        pt, pv = np.asarray(c["t"]), np.asarray(c["v"], float)
        ped = lambda t: pv[np.clip(np.searchsorted(pt, t, side="right") - 1, 0, len(pv) - 1)]
        g0 = max(int(on.min()) // DT * DT if nS else 0, -LEAD)
        self.g0, self.nt = g0, (self.T - g0) // DT + 1
        tg = g0 + DT * np.arange(self.nt)
        held = np.zeros((len(tab.keys), self.nt), bool)
        up = on + np.asarray(c["up"])
        for i in range(nS):
            held[self.ki[i], (tg >= on[i]) & (tg < up[i])] = True
        self.held, self.pedg, self.damped = held, ped(tg), tab.damped
        # the press after each strike on its key, and the pedal there (a hammer on a sounding string)
        self.press = np.array([int(c["press"][i][0][0]) for i in range(nS)], np.int64)
        self.pv_press = ped(np.minimum(self.press, self.T))
        # the ring's pairs whose sounding partial's key is in the window
        A, B, gap, kpi, nkp, f, key = pairs(tab)
        self.f = f
        keys_in = np.unique(self.ki)
        act = np.isin(key[A], keys_in)
        self.pa, self.pb, self.pgap, self.pi = T(A[act]), T(B[act]), T(gap[act], F64), T(np.nonzero(act)[0])
        self.src = np.unique(A[act])                                               # partials that sound into a ring
        self.tgt = np.unique(B[act])
        self.src_t, self.tgt_t = T(self.src), T(self.tgt)
        self.src_key, self.tgt_key = key[self.src], key[self.tgt]
        self._p0, self.Pk, self.kpi_all = tab.p0, tab.P, kpi
        self._kp_rk = np.unique(key[A] * 1000 + key[B]) % 1000                    # each key pair's receiving key
        self.free = None
        self.pa_l = T(np.searchsorted(self.src, A[act]))
        self.pb_l = T(np.searchsorted(self.tgt, B[act]))
        # each partial's own rate (1/s, amplitude), the mean of its modes'
        cnt = np.bincount(tab.part_np, minlength=tab.np)
        self.rate = T(np.bincount(tab.part_np, weights=tab.rate.cpu().numpy(), minlength=tab.np) / np.maximum(cnt, 1), F64)
        # a key's release under its damper: the mean release curve's fall over its first 0.3 s (power, 1/s)
        kn = tab.knots
        j = int(np.searchsorted(kn, 0.3 * SR))
        mean = tab.mean[:, 0].cpu().numpy()
        self.rho = T(np.maximum(-2 * (mean[:, j] - mean[:, 0]) / (kn[j] / SR), 1.0), F64)
        self.mean_kn, self.mean_v = kn, T(mean, F64)
        # the strike-partials that sound into a ring: their base power (members, without numbers), times, key
        base = np.zeros(self.nsp)
        for b in w.batches:
            Am = (b.A.abs() ** 2).cpu().numpy() * b.w.cpu().numpy()[:, None]
            pa_ = tab.part_np[b.mode.cpu().numpy()]
            ok = np.arange(b.mode.shape[1])[None] < tab.K[b.ki][:, None]
            fl_ = self.sp_off[b.si][:, None] + pa_ - tab.p0[b.ki][:, None]
            np.add.at(base, fl_[ok], Am[ok])
        self.base = T(base, F64)
        isrc = np.isin(sp_a, self.src) & (base > 0)                               # those still sounding in the window's batches
        self.ssp = T(np.nonzero(isrc)[0])                                         # strike-partials into the ring
        self.ssp_src = T(np.searchsorted(self.src, sp_a[isrc]))
        self.ssp_on, self.ssp_land = T(on[sp_s[isrc]], F64), T(land[sp_s[isrc]], F64)
        # the knock: each strike's attack energy per band on the grid (without att), from the members' attacks in the frames
        LK = max((int(tab.st[int(k)].shape[-1]) for k in range(len(tab.keys)) if hasattr(tab.st[int(k)], "shape")), default=DT) // DT + 2
        kb, k0 = np.zeros((nS, sm.NB, LK)), np.zeros(nS, np.int64)                    # each strike's knock from its own first step on
        first = {}
        for b in w.batches:
            if not len(b.sx):
                continue
            W0 = torch.stack([tab.st[int(k)][int(i)] for k, i in b.start[b.sx].tolist()]).double()       # [s, NB, L]
            e = (b.sgain[b.sx].double() ** 2 * b.w[b.sx].double()[:, None])[..., None] * W0 ** 2
            a0 = (b.s0[b.sx] + b.sa).cpu().numpy()
            L = W0.shape[2]
            ix = (a0[:, None] + np.arange(L)[None] - g0) // DT
            ee = e.cpu().numpy()
            for r_, s_ in enumerate(b.si[b.sx.cpu().numpy()]):
                if s_ not in first:
                    first[s_] = int(ix[r_, 0])
                rel = np.clip(ix[r_] - first[s_], 0, LK - 1)
                for band in range(sm.NB):
                    np.add.at(kb[s_, band], rel, ee[r_, band] / DT)
        for s_, v in first.items():
            k0[s_] = v
        self.knock, self.knock0 = T(kb, F32), T(k0)
        self.band_of = None
        # the filters
        fi = np.repeat(np.arange(len(F.fc)), F.nc)
        flq = fl[torch.as_tensor(F.base, device=fl.device)].double().cpu().numpy()
        sig2 = 10 ** (sp.QUIET / 10)
        self.kappa = T(flq / sig2 * (SR / 2) / (F.sf * math.sqrt(math.pi)), F64)
        self.fc, self.sf, self.base_c, self.hop = T(F.fc, F64), T(F.sf, F64), T(F.base), T(F.hop)
        self.flq = T(flq, F64)
        self.fband = T(np.searchsorted(BANDS, F.fc))
        fla = fl.double().cpu().numpy()
        inside = lambda v, q: float(np.median(v[v > 0])) if np.any(v > 0) else 2 * q          # the floor inside the filter: its cells' median where the floor is set
        self.nw = T(noise_weights(F.fc, F.sf, np.array([inside(fla[b_:b_ + c_], q_) for b_, c_, q_ in zip(F.base, F.nc, flq)])), F64)
        self.ntot = int(F.ntot)
        # the noises' events: (kind, sample, weight), on their own grid
        ev = [(0, int(o), (float(v) / 64) ** 2) for o, v in zip(on, S.vel)]
        ev += [(1, int(t), 1.0) for t, a, b_ in zip(pt[1:], pv[:-1], pv[1:]) if a < 64 <= b_]
        if pedal_up:
            ev += [(6, int(t), 1.0) for t, a, b_ in zip(pt[1:], pv[:-1], pv[1:]) if b_ < 64 <= a]
        for name, kd_, ku in (("soft", 2, 3), ("sostenuto", 4, 5)):
            st_, sv_ = np.asarray(z.get(name + "_t", []), float), np.asarray(z.get(name + "_v", []), float)
            ss = np.round((st_ - t0) * SR).astype(np.int64)
            prev = np.concatenate([[0.0], sv_[:-1]])
            ev += [(kd_, int(t), 1.0) for t, a, b_ in zip(ss, prev, sv_) if a < 64 <= b_ and -LEAD < t < self.T]
            ev += [(ku, int(t), 1.0) for t, a, b_ in zip(ss, prev, sv_) if b_ < 64 <= a and -LEAD < t < self.T]
        self.ng0 = -LEAD
        nn = (self.T + LEAD) // DTN + 1
        cw = np.zeros((len(KINDS), nn + 1))
        for k_, t, wt in ev:
            q = (t - self.ng0) // DTN
            if 0 <= q < nn:
                cw[k_, q + 1] += wt
        cw = np.cumsum(cw, 1)                                                      # [kinds, nn + 1]: the events' weight before each step
        tn = np.arange(nn)
        N = np.zeros((len(KINDS), len(TBIN) - 1, nn))
        for j_ in range(len(TBIN) - 1):
            lo, hi = TBIN[j_] // DTN, max(TBIN[j_ + 1] // DTN, TBIN[j_] // DTN + 1)
            N[:, j_] = cw[:, np.clip(tn - lo + 1, 0, nn)] - cw[:, np.clip(tn - hi + 1, 0, nn)]
        self.nevents = len(ev)
        self.N = T(N, F64)
        self.NK = None
        if knock is not None:                                                      # the key-down per band: [bands, steps, grid]
            ka, kp = np.asarray(knock[0], float), np.asarray(knock[1], float)
            NK = np.zeros((len(BANDS) + 1, len(TBIN) - 1, nn))
            for b in range(len(BANDS) + 1):
                cw = np.zeros(nn + 1)
                for o, v, k in zip(on, S.vel, self.ki):
                    q = (int(o) - self.ng0) // DTN
                    if 0 <= q < nn:
                        cw[q + 1] += math.exp(ka[k, b]) * (float(v) / 64) ** kp[b]
                cw = np.cumsum(cw)
                for j_ in range(len(TBIN) - 1):
                    lo, hi = TBIN[j_] // DTN, max(TBIN[j_ + 1] // DTN, TBIN[j_] // DTN + 1)
                    NK[b, j_] = cw[np.clip(tn - lo + 1, 0, nn)] - cw[np.clip(tn - hi + 1, 0, nn)]
            self.NK = T(NK, F64)
        # how many matching strings are free at the strike, the old sound; the networks' inputs
        self._fc = None
        self._inputs(w, x0, S, f)
        if w.batches and hasattr(w.batches[0], "lon"):
            self._net_inputs(w, z, x0, S)

    # ---------------------------------------------------------------- made once
    def _free(self, x):
        """[keys, nt] how free every key's string is on the ring's grid: the key held, no damper, or 1 - the law's contact (spec_damper: 1 / (1 + e^z), z straight between its knots,
        the key's number added to -z); with the gradient by the law's z and key (2026-12-12; before, none)."""
        from .spec_damper import start as law0
        z = (x or {}).get("z", None)
        kk = (x or {}).get("key", None)
        if z is None:
            l0 = law0(type("t", (), {"dev": self.dev, "keys": list(range(len(self.held)))})())
            z, kk = l0["z"], l0["key"]
        if getattr(self, "_pg_j", None) is None:                                     # the pedal on the ring's grid between the law's knots (fixed)
            self._pg_j, self._pg_u = _between(self.pedg, self.dev)
            self._held_t = torch.as_tensor(self.held, device=self.dev)
            self._damped_t = torch.as_tensor(np.asarray(self.damped, bool), device=self.dev)
        z, kk = z.to(self.dev, F64), kk.to(self.dev, F64)
        zt = z[self._pg_j] * (1 - self._pg_u) + z[self._pg_j + 1] * self._pg_u          # [nt]
        fr = torch.sigmoid(zt[None] - kk[:len(self.held), None])                       # 1 - contact
        fr = torch.where(self._held_t, torch.ones_like(fr), fr)
        return torch.where(self._damped_t[:, None], fr, torch.ones_like(fr))

    def _inputs(self, w, x0, S, f):
        tab, dev = w.tab, self.dev
        A, B, gap, kpi, nkp, _, key = pairs(tab)
        cnt = np.zeros((tab.np, len(tab.keys)))                                        # every partial's pairs by the other string's key
        np.add.at(cnt, (A, key[B]), 1.0)
        self._cnt = torch.as_tensor(cnt, dtype=F64, device=dev)
        self._gi = torch.as_tensor(np.clip((self.on - self.g0) // DT, 0, self.nt - 1), device=dev)
        with torch.no_grad():
            self.nf = (self._cnt @ self._free(x0))[self.sp_a, self._gi[self.sp_s]] if self.nsp else torch.zeros(0, dtype=F64, device=dev)
        # the old sound of the same partial at the strike, over the new one: earlier strikes of the key, at their own decay
        old = np.full(self.nsp, -30.0)
        base = self.base.cpu().numpy()
        rate = self.rate.cpu().numpy()
        for i in range(len(self.on)):
            prev = [j for j in range(len(self.on)) if self.ki[j] == self.ki[i] and self.on[j] < self.on[i]]
            if prev:
                j = max(prev, key=lambda q: self.on[q])
                a = slice(self.sp_off[i], self.sp_off[i + 1])
                pa = base[self.sp_off[j]:self.sp_off[j + 1]] * np.exp(-2 * rate[tab.p0[self.ki[i]]:tab.p0[self.ki[i]] + tab.P[self.ki[i]]] * (self.on[i] - self.on[j]) / SR)
                old[a] = np.log(np.maximum(pa, 1e-300) / np.maximum(base[a], 1e-300)).clip(-30, 30)
        self.old = old

    def _net_inputs(self, w, z, x0, S):
        """The networks' grid and inputs (made once; NET_INPUTS, RNET_INPUTS)."""
        tab, dev, T_ = w.tab, self.dev, self.T
        A, B, gap, kpi, nkp, f, key = pairs(tab)
        sp_s, sp_a = self.sp_s.cpu().numpy(), self.sp_a.cpu().numpy()
        # the carried strike-partials: how long the exact code carries each (its modes' stretches), each strike's onset (the velocity's delay in it)
        end, ond = np.full(self.nsp, -np.inf), np.zeros(len(self.on), np.int64)
        for b in w.batches:
            lon, modes = b.lon.cpu().numpy(), b.mode.cpu().numpy()
            ond[b.si] = lon
            for q in b.free + getattr(b, "law", []):
                j, e, mi, mk = q.j.cpu().numpy(), (q.a + q.ln).cpu().numpy(), q.mi.cpu().numpy(), q.mk.cpu().numpy() > 0
                rr, cc = np.nonzero(mk)
                s_ = b.si[j[rr]]
                spi = self.sp_off[s_] + tab.part_np[modes[j[rr], mi[rr, cc]]] - tab.p0[self.ki[s_]]
                np.maximum.at(end, spi, lon[j[rr]] + e[rr])
        self.l_sp = np.nonzero(end > -np.inf)[0]
        nl = self.nl = len(self.l_sp)
        ls, l_ls = np.unique(sp_s[self.l_sp], return_inverse=True)                      # the live strikes, each live row's
        self.ond = ond
        K = np.maximum(np.ceil((np.minimum(end[self.l_sp], T_) - ond[sp_s[self.l_sp]]) / GRID), 0).astype(np.int64)
        KM = self.KM = int(K.max()) if nl else 0
        self.lrow = np.full(self.nsp + 1, nl)
        self.lrow[self.l_sp] = np.arange(nl)
        self.lrow_t = torch.as_tensor(self.lrow, device=dev)
        hold = np.minimum(np.arange(KM + 1)[None], np.concatenate([K, [KM]])[:, None])
        self.hold = torch.as_tensor(hold, device=dev)
        pl = np.repeat(np.arange(nl), K + 1)
        pk = np.arange(len(pl)) - np.repeat(np.cumsum(K + 1) - (K + 1), K + 1)
        self.pt_l, self.pt_k = torch.as_tensor(pl, device=dev), torch.as_tensor(pk, device=dev)
        self.npts = len(pl)
        # the pedal, the keys' moves
        pt, pv = np.asarray(w.ctl["t"]), np.asarray(w.ctl["v"], float)
        ped = lambda t: pv[np.clip(np.searchsorted(pt, t, side="right") - 1, 0, len(pv) - 1)]
        downs = pt[1:][(pv[:-1] < 64) & (pv[1:] >= 64)]
        ups = pt[1:][(pv[1:] < 64) & (pv[:-1] >= 64)]

        def since(ev, t):
            if not len(ev):
                return np.full(np.shape(t), _lt(NEVER))
            j = np.searchsorted(ev, t, side="right") - 1
            return np.where(j >= 0, _lt((t - ev[np.maximum(j, 0)]) / SR), _lt(NEVER))
        up = np.asarray(w.ctl["up"], np.int64).copy()                                  # the key's own up (the MIDI's, if the latch moved ctl's)
        notes = np.asarray(z.get("notes", np.zeros((0, 4))), float)
        if len(notes):
            t0 = self._t0
            q = {(int(a[0]), int(round((a[1] - t0) * SR))): a for a in notes}
            for i in range(len(self.on)):
                a = q.get((int(S.key[i]), int(S.on[i])))
                if a is not None:
                    up[i] = int(round((a[2] - a[1]) * SR))
        st_, sv_ = np.asarray(z.get("sostenuto_t", []), float), np.asarray(z.get("sostenuto_v", []), float)
        ss = np.round((st_ - self._t0) * SR).astype(np.int64)
        prev = np.concatenate([[0.0], sv_[:-1]])
        sdn, sup = ss[(prev < 64) & (sv_ >= 64)], ss[(prev >= 64) & (sv_ < 64)]
        from .spec_damper import start as law0, KNOTS
        if x0 is not None and "z" in x0:
            lz, lk = x0["z"].detach().cpu().numpy(), x0["key"].detach().cpu().numpy()
        else:
            l0 = law0(type("t", (), {"dev": dev, "keys": list(range(len(tab.keys)))})())
            lz, lk = l0["z"].cpu().numpy(), l0["key"].cpu().numpy()
        # per live strike and grid step
        son, sup_ = self.on[ls], self.on[ls] + up[ls]
        tt = ond[ls][:, None] + GRID * np.arange(KM + 1)[None]                         # [strikes, k] samples
        held = tt < sup_[:, None]
        sost = np.zeros_like(held)
        for r, i in enumerate(ls):
            h = sdn[(sdn >= son[r]) & (sdn < sup_[r])]
            if len(h):
                u2 = sup[sup > h[0]]
                sost[r] = (tt[r] >= sup_[r]) & (tt[r] < (u2[0] if len(u2) else 1 << 62))
        pvt = ped(tt)
        cont = 1 / (1 + np.exp(np.clip(np.interp(pvt, KNOTS, lz) - lk[self.ki[ls]][:, None], -50, 50)))
        cont = np.where(held | sost, 0.0, cont)
        self._ct_j, self._ct_u = _between(pvt, dev)                                    # kept for relaw
        self._ct_k, self._ct_m = torch.as_tensor(self.ki[ls], device=dev), torch.as_tensor(held | sost, device=dev)
        self.Xs = torch.as_tensor(np.stack([_lt((tt - son[:, None]) / SR), held, _lt((tt - sup_[:, None]) / SR), pvt / 127, (pvt - ped(tt - GRID)) / 64, since(downs, tt),
                                            since(ups, tt), sost, cont], 2), dtype=F64, device=dev)
        self.l_ls = torch.as_tensor(l_ls, device=dev)
        # per live strike-partial
        ls_ = sp_s[self.l_sp]
        fa = f[sp_a[self.l_sp]]
        self.Xl = torch.as_tensor(np.stack([(np.asarray(S.key)[ls_] - 64) / 24, np.log2(np.maximum(fa, 1) / 440) / 4, np.asarray(S.vel)[ls_] / 127, np.asarray(S.soft)[ls_],
                                            self.old[self.l_sp] / 10], 1), dtype=F64, device=dev)
        # per point: the other strings (the scaffold's sound at the window's start numbers, the law x0's free strings)
        with torch.no_grad():
            fr = self._free(x0).cpu().numpy()                                           # [keys, nt]
        x_ = sp.zeros(tab)
        with torch.no_grad():
            S0 = self.source(x_).cpu().numpy()                                          # [sources, nt]
            tp = (ond[sp_s[self.l_sp]][pl] + GRID * pk).astype(np.int64)
            own = self._power(x_, torch.as_tensor(self.l_sp[pl], device=dev), torch.as_tensor(tp, dtype=F64, device=dev)[:, None])[:, 0].cpu().numpy()
        qp = np.clip((tp - self.g0) // DT, 0, self.nt - 1)
        a_p = sp_a[self.l_sp][pl]
        self._pt_a, self._pt_q = torch.as_tensor(a_p, device=dev), torch.as_tensor(qp, device=dev)       # kept for relaw
        o = np.argsort(A, kind="stable")
        As = A[o]
        lo, hi = np.searchsorted(As, a_p), np.searchsorted(As, a_p, side="right")
        n_ = hi - lo
        rp = np.repeat(np.arange(len(pl)), n_)                                          # (point, pair)
        pr = o[np.repeat(lo, n_) + np.arange(len(rp)) - np.repeat(np.cumsum(n_) - n_, n_)]
        b_ = B[pr]
        nfp = (self._cnt @ torch.as_tensor(fr, dtype=F64, device=dev))[self._pt_a, self._pt_q].cpu().numpy()      # the same as summing fr over each point's pairs
        bl = np.clip(np.searchsorted(self.src, b_), 0, max(len(self.src) - 1, 0))
        ok = (self.src[bl] == b_) if len(self.src) else np.zeros(len(b_), bool)
        sb = np.where(ok, S0[bl, qp[rp]] if len(self.src) else 0.0, 0.0)
        oth = np.bincount(rp, weights=sb, minlength=len(pl))
        sound = sb > 10 ** (sp.QUIET / 10)
        gp = np.full(len(pl), 1.5 * GAP)
        np.minimum.at(gp, rp[sound], gap[pr][sound])
        near = np.full(len(pl), -1)                                                    # the nearest sounding one's key
        c = np.nonzero(sound)[0]
        c = c[np.lexsort((gap[pr[c]], rp[c]))]
        c = c[np.concatenate([[True], rp[c][1:] != rp[c][:-1]])] if len(c) else c
        near[rp[c]] = key[b_[c]]
        tk = np.full(len(pl), _lt(NEVER))
        kon = {k: np.sort(self.on[self.ki == k]) for k in np.unique(near[near >= 0])}
        for k, v in kon.items():
            m = near == k
            j = np.searchsorted(v, tp[m], side="right") - 1
            tk[m] = np.where(j >= 0, _lt((tp[m] - v[np.maximum(j, 0)]) / SR), _lt(NEVER))
        self.Xp = torch.as_tensor(np.stack([nfp / 10, np.clip(np.log10((oth + 1e-14) / (own + 1e-14)), -6, 6) / 3, gp / GAP, tk], 1), dtype=F64, device=dev)
        # the ringing partials, every RSTEP-th step of the ring's grid
        nr = self.nr = (self.nt - 1) // RSTEP + 1
        tr = self.g0 + DT * RSTEP * np.arange(nr)
        tk_ = self.tgt_key
        self.Rk = torch.as_tensor(np.stack([(np.asarray(tab.keys)[tk_] - 64) / 24, np.log2(np.maximum(f[self.tgt], 1) / 440) / 4], 1), dtype=torch.float32, device=dev)
        self.Rf = torch.as_tensor(fr[:, ::RSTEP], dtype=torch.float32, device=dev)
        pr_ = ped(tr)
        self.Rp = torch.as_tensor(np.stack([pr_ / 127, (pr_ - ped(tr - GRID)) / 64], 1), dtype=torch.float32, device=dev)
        g0_ = 1 / (1 + (self.pgap.cpu().numpy() / (self.rate[self.tgt_t].cpu().numpy() / (2 * math.pi))[self.pb_l.cpu().numpy()]) ** 2)
        inf = np.zeros((len(self.tgt), nr))
        if len(self.pa_l):
            np.add.at(inf, self.pb_l.cpu().numpy(), g0_[:, None] * S0[self.pa_l.cpu().numpy()][:, ::RSTEP])
        self.Ri = torch.as_tensor((np.log10(inf + 1e-14) + 6) / 3, dtype=torch.float32, device=dev)
        self.has_grid = True

    def relaw(self, x):
        """Makes the inputs that read the law again from the law in x (its z and key), without a gradient: own's free strings at the strike; with the networks' grid, net's contact
        and free strings, rnet's string freedom (2026-12-12). With the law x0 the Whole was made with, nothing changes."""
        with torch.no_grad():
            fr = self._free(x)
            G = self._cnt @ fr                                                          # [partials, nt] the free strings each partial's pairs reach
            if self.nsp:
                self.nf = G[self.sp_a, self._gi[self.sp_s]]
            if getattr(self, "has_grid", False):
                self.flush()
                self._fc = None
                z, kk = x["z"].to(self.dev, F64), x["key"].to(self.dev, F64)
                zt = z[self._ct_j] * (1 - self._ct_u) + z[self._ct_j + 1] * self._ct_u
                c = torch.sigmoid(-(zt - kk[self._ct_k][:, None]))
                self.Xs[..., 8] = torch.where(self._ct_m, torch.zeros_like(c), c)
                if self.npts:
                    self.Xp[:, 0] = G[self._pt_a, self._pt_q] / 10
                self.Rf = fr[:, ::RSTEP].float()
        return self

    # ---------------------------------------------------------------- the networks
    def X(self):
        """[points, 18] the struck partials' network's inputs (NET_INPUTS)."""
        return torch.cat([self.Xl[self.pt_l], self.Xs[self.l_ls[self.pt_l], self.pt_k], self.Xp], 1)

    def XR(self):
        """[targets x nr, 6] the ringing partials' (RNET_INPUTS), float."""
        nt_, nr = len(self.tgt), self.nr
        tk = torch.as_tensor(self.tgt_key, device=self.dev)
        return torch.cat([self.Rk[:, None].expand(nt_, nr, 2), self.Rf[tk][..., None], self.Rp[None].expand(nt_, nr, 2), self.Ri[..., None]], 2).reshape(-1, 6)

    def flows(self, x):
        """The struck partials' network at the numbers x (None: off): dict(dl [nsp + 1] a change of log power at the onset, PHI, PSI [live rows + 1, KM + 1] the factors on the grid (held
        after a row's last point; the last row: 1), PC [same] the own time at the grid's points before any clock). Made once for a number vector and kept (a leaf for each, flush() passes
        their gradient on)."""
        if not getattr(self, "has_grid", False) or "net" not in self.parts or "net" not in x or x["net"].numel() != nsize(NET):
            return None
        w = x["net"]
        if self._fc is not None:
            if self._fc[0] is w and self._fc[1] == w._version:
                return self._fc[3]
            self.flush()
        with torch.set_grad_enabled(w.requires_grad):
            u = _net(w, self.X(), NET)
            k0 = self.pt_k == 0
            dl = torch.zeros(self.nsp + 1, dtype=F64, device=self.dev).index_put((torch.as_tensor(self.l_sp, device=self.dev)[self.pt_l[k0]],), u[k0, 0])
            fac = torch.exp(FMAX * torch.tanh(u[:, 1:]))
            D = [torch.ones(self.nl + 1, self.KM + 1, dtype=F64, device=self.dev).index_put((self.pt_l, self.pt_k), fac[:, c]).gather(1, self.hold) for c in range(2)]
            z = torch.zeros(self.nl + 1, 1, dtype=F64, device=self.dev)
            out = dict(dl=dl, PHI=D[0], PSI=D[1], PC=torch.cat([z, torch.cumsum(D[0][:, :-1] * GRID, 1)], 1))
        leaves = {q: v.detach().requires_grad_(v.requires_grad) for q, v in out.items()}
        self._fc = (w, w._version, out, leaves)
        return leaves

    def flush(self):
        """Passes the gradient gathered on flows()' leaves on to the network's numbers; forgets them."""
        if getattr(self, "_fc", None) is None:
            return
        out, leaves = self._fc[2], self._fc[3]
        o = [(out[q], leaves[q].grad) for q in out if out[q].requires_grad and leaves[q].grad is not None]
        self._fc = None
        if o:
            torch.autograd.backward([a for a, _ in o], [g for _, g in o])

    # ---------------------------------------------------------------- the per strike-partial parts
    def spl(self, x):
        """[nsp + 1] each strike-partial's change of log power (the last a zero for padding)."""
        o = torch.zeros(self.nsp, dtype=F64, device=self.dev)
        if "softp" in self.parts and "sfp" in x:
            o = o + x["sfp"][self.sp_a] * self.so
        if "own" in self.parts and "own" in x:
            o = o + x["own"][self.sp_a] * self.nf
        if "net" in self.parts and "net" in x:
            fl = self.flows(x)
            if fl is not None:
                o = o + fl["dl"][:self.nsp]
            elif x["net"].numel() == nsize(NET_OLD):                                  # the old net: never trained
                assert float(x["net"][-last(NET_OLD):].abs().max()) == 0, "the old 9-16-16-1 network with a last layer: not carried"
        return torch.cat([o, o.new_zeros(1)])

    def on_spl(self, x):
        return bool({"softp", "own", "net"} & self.parts) and any(q in x for q in ("sfp", "own", "net"))

    def sp_index(self, si, ki, part):
        """The strike-partial of members: strikes si [m], their keys' places ki [m], their modes' partials part [m, K] (global; out of the key: padding)."""
        tab_p0 = torch.as_tensor(self.p0_of(), device=self.dev)
        loc = part - tab_p0[ki][:, None]
        ok = (loc >= 0) & (loc < torch.as_tensor(self.Pk, device=self.dev)[ki][:, None])
        return torch.where(ok, torch.as_tensor(self.sp_off[:-1], device=self.dev)[si][:, None] + loc, torch.full_like(loc, self.nsp))

    def p0_of(self):
        return self._p0

    def hammer(self, x):
        """(per strike: the press, its log power step) or None: from the key's next press on the old sound times exp(step / 2)."""
        if "hammer" not in self.parts or "ham" not in x:
            return None
        if "z" in x:
            from .spec_damper import KNOTS
            zz = np.interp(self.pv_press, KNOTS, x["z"].detach().cpu().numpy()) - x["key"].detach().cpu().numpy()[self.ki]
            d = 1 - 1 / (1 + np.exp(np.clip(zz, -50, 50)))
        else:
            d = (self.pv_press >= 64).astype(float)
        return torch.as_tensor(self.press, device=self.dev), x["ham"][torch.as_tensor(self.ki, device=self.dev)] * torch.as_tensor(d, dtype=F64, device=self.dev)

    # ---------------------------------------------------------------- the energy added to the cells
    def _grid(self, cells):
        f = torch.searchsorted(self.base_c, cells, right=True) - 1
        return f, (cells - self.base_c[f]) * self.hop[f]

    def levels(self, x, cells=None):
        """[cells] (or [ntot]) the energy the ring and the noises add."""
        cells = torch.arange(self.ntot, device=self.dev) if cells is None else cells
        f, t = self._grid(cells)
        E = torch.zeros(len(cells), dtype=F64, device=self.dev)
        if "noise" in self.parts and "noise" in x and (x["noise"].requires_grad or float(x["noise"].abs().sum()) > 0):
            K = x["noise"].shape[0]                                                # numbers from before pedal_up have six kinds
            if self.NK is None:
                En = torch.einsum("kbj,kjt->bt", x["noise"], self.N[:K])             # [bands, grid]
            else:
                En = torch.einsum("kbj,kjt->bt", x["noise"][1:], self.N[1:K]) + torch.einsum("bj,bjt->bt", x["noise"][0], self.NK)
            q = torch.clamp((t - self.ng0) // DTN, 0, self.N.shape[2] - 1)
            nw = self.nw if hasattr(self, "nw") else torch.as_tensor(noise_weights(self.fc.cpu().numpy(), self.sf.cpu().numpy(), 2 * self.flq.cpu().numpy()), dtype=F64, device=self.dev)
            for b in range(En.shape[0]):                                           # (2026-12-12) what band noise of that energy reads in each filter
                E = E + nw[f, b] * En[b, q]
        if "ring" in self.parts and "ring" in x and (float(x["ring"].abs().sum()) > 0 or x["ring"].requires_grad):
            if torch.is_grad_enabled() and getattr(self, "has_grid", False):        # (2026-12-12) its graph made again for the gradient, not kept: the Bluethner's windows
                from torch.utils.checkpoint import checkpoint
                self.flows(x)                                                      # made (and kept) before, so that the pass and its recomputation save the same
                r = checkpoint(self.ring, x, use_reentrant=False)
            else:
                r = self.ring(x)                                                   # [targets, nt]
            Hq =2 * self.kappa[:, None] * torch.exp(-((self.f_t[None] - self.fc[:, None]) / self.sf[:, None]) ** 2)       # [filters, targets]
            Eq = Hq @ r
            q = torch.clamp((t - self.g0) // DT, 0, self.nt - 1)
            E = E + Eq[f, q]
        return E

    @property
    def f_t(self):
        return torch.as_tensor(self.f[self.tgt], dtype=F64, device=self.dev)

    def _power(self, x, sps, tg):
        """[n, m] the expected power of the strike-partials sps [n] at the times tg [n or 1, m] (samples): its level, its own decay, the mean release curve from its landing on, the hammer;
        with the network its decay and the release curve's clock as flows() sets them."""
        s_ = self.sp_s[sps]
        a = self.sp_a[sps]
        ks = torch.as_tensor(self.ki, device=self.dev)[s_]
        lv = x["lvl"][a] + self.spl(x)[sps]
        if "sft" in x:
            lv = lv + x["sft"][ks] * self.so[sps]
        P = self.base[sps] * torch.exp(lv)
        rt = self.rate[a] * torch.exp(x["dec"][a])
        on = torch.as_tensor(self.on, dtype=F64, device=self.dev)[s_][:, None]
        if not hasattr(self, "land_"):                                             # a Whole made before _power (its sources' landings only)
            self.land_ = np.full(len(self.on), 1 << 40, np.int64)
            self.land_[self.sp_s[self.ssp].cpu().numpy()] = self.ssp_land.cpu().numpy().astype(np.int64)
        land = torch.as_tensor(np.minimum(self.land_, 1 << 50), dtype=F64, device=self.dev)[s_][:, None]
        dtau = (tg - on) / SR
        after = torch.clamp(tg - land, min=0)
        fl = self.flows(x)
        if fl is not None:
            L = self.lrow_t[sps]
            od = torch.as_tensor(self.ond, dtype=F64, device=self.dev)[s_][:, None]
            tl = torch.clamp(tg - od, min=0).expand(len(sps), -1)
            dtau = dtau + (_eff(fl["PHI"], fl["PC"], L[:, None], tl)[:, 0] - tl) / SR
            ak = torch.clamp(od + GRID * torch.arange(self.KM + 1, dtype=F64, device=self.dev)[None] - land, min=0)       # the release curve's clock at the grid's points
            PSI = fl["PSI"][L]
            AC = torch.cat([torch.zeros_like(ak[:, :1]), torch.cumsum(PSI[:, :-1] * torch.diff(ak, dim=1), 1)], 1)
            k = torch.clamp(torch.div(tl, GRID, rounding_mode="floor"), 0, self.KM).long()
            after = torch.gather(AC, 1, k) + torch.gather(PSI, 1, k) * (after - torch.gather(ak, 1, k))
        after = after / SR
        kn = torch.as_tensor(self.mean_kn / SR, dtype=F64, device=self.dev)
        mv = self.mean_v[ks]                                                       # [n, knots]
        j = torch.clamp(torch.searchsorted(kn, after.contiguous(), right=True) - 1, 0, len(kn) - 2)
        u = torch.clamp((after - kn[j]) / (kn[j + 1] - kn[j]), 0, 1)
        rel = torch.gather(mv, 1, j) * (1 - u) + torch.gather(mv, 1, j + 1) * u - mv[:, :1] - 40.0 * (after >= kn[-1])
        pw = P[:, None] * torch.exp(-2 * rt[:, None] * torch.clamp(dtau, min=0) + 2 * rel) * (dtau >= 0)
        h = self.hammer(x)
        if h is not None:
            pr, st = h
            pw = pw * torch.exp(st[s_][:, None] * ramp(tg - pr[s_][:, None].double()))
        return pw

    def source(self, x):
        """[sources, nt] the expected power of every partial that sounds into a ring (its strikes summed), the knock near its frequency included."""
        tg = self.g0 + DT * torch.arange(self.nt, device=self.dev, dtype=F64)
        if self.flows(x) is not None and torch.is_grad_enabled():                   # with the network the power's graph is large: made again for the gradient, a chunk of rows at a time
            from torch.utils.checkpoint import checkpoint
            per = max(int(4e6 // self.nt), 1)
            pw = torch.cat([checkpoint(self._power, x, c, tg[None], use_reentrant=False) for c in self.ssp.split(per)])
        elif self.flows(x) is not None:                                             # without the gradient too, a chunk of rows at a time (2026-12-12: the Bluethner's windows)
            pw = torch.cat([self._power(x, c, tg[None]) for c in self.ssp.split(max(int(4e6 // self.nt), 1))])
        else:
            pw = self._power(x, self.ssp, tg[None])
        S_ = torch.zeros(len(self.src), self.nt, dtype=F64, device=self.dev).index_add_(0, self.ssp_src, pw)
        # the knock: the strikes' attack energy in the band holding f_a, spread over the band, the share in the partial's line (pi gamma)
        fa = torch.as_tensor(self.f[self.src], dtype=F64, device=self.dev)
        edges = torch.as_tensor(ATT_EDGES, dtype=F64, device=self.dev)
        band = torch.clamp(torch.searchsorted(edges, fa) - 1, 0, sm.NB - 1)
        bw = edges[band + 1] - edges[band]
        gam = self.rate[self.src_t] * torch.exp(x["dec"][self.src_t]) / (2 * math.pi)
        kst = torch.as_tensor(self.ki, device=self.dev)
        att = torch.exp(2 * x["att"][kst]) * (torch.exp(x["sft"][kst][:, None] * self.sb) if "sft" in x else 1.0)   # [strikes, NB]
        s_ = self.sp_s[self.ssp]
        v = self.knock[s_, band[self.ssp_src]].double() * (att[s_, band[self.ssp_src]] * (math.pi * gam / bw)[self.ssp_src])[:, None]   # [strike-partials, LK]
        ix = self.knock0[s_][:, None] + torch.arange(v.shape[1], device=self.dev)[None]
        ok = (ix >= 0) & (ix < self.nt)
        Kn = torch.zeros(len(s_), self.nt, dtype=F64, device=self.dev).index_put((torch.arange(len(s_), device=self.dev)[:, None].expand_as(ix)[ok], ix[ok]), v[ok], accumulate=True)
        return S_.index_add(0, self.ssp_src, Kn)

    def ring(self, x):
        """[targets, nt] the ring's energy of every partial of a free string."""
        S_ = self.source(x)
        fr = self.free if getattr(self, "free", None) is not None else self._free(x)
        tk = torch.as_tensor(self.tgt_key, device=self.dev)
        rb = self.rate[self.tgt_t] * torch.exp(x["dec"][self.tgt_t])               # [targets] amplitude rate, 1/s
        eff = fr[tk] * (2 * rb[:, None]) + (1 - fr[tk]) * self.rho[tk][:, None]   # [targets, nt] power, 1/s
        lin = None                                                                 # [targets, nt] the intake's change in log (rnet)
        if "rnet" in self.parts and "rnet" in x and getattr(self, "has_grid", False):  # the network: a factor on the intake and on the decay, each held over RSTEP steps
            u = _net(x["rnet"].float(), self.XR(), RNET).double().reshape(len(self.tgt), self.nr, 2)
            ix = torch.arange(self.nt, device=self.dev) // RSTEP
            eff = eff * torch.exp(FMAX * torch.tanh(u[..., 1]))[:, ix]
            lin = (FMAX * torch.tanh(u[..., 0]))[:, ix]
        D = torch.cumsum(eff * DT / SR, 1)
        gam = torch.exp(x["rwid"][0]) * rb / (2 * math.pi)
        g = 1 / (1 + (self.pgap / gam[self.pb_l]) ** 2)
        s = x["ring"][self.pi] * 2 * rb[self.pb_l] * g

        def part(S_, D, lin, s, a, b):                                             # [chunk, nt] what a chunk of pairs (a sounding, b ringing) puts into b
            lS = torch.log(torch.clamp(S_[a], min=1e-200))
            if lin is not None:
                lS = lS + lin[b]
            Db = D[b]
            return s[:, None] * torch.exp(torch.logcumsumexp(lS + Db, 1) - Db) * (DT / SR)
        out = torch.zeros(len(self.tgt), self.nt, dtype=F64, device=self.dev)
        per = max(int(4e6 // self.nt), 1)                                          # (2026-12-13) a chunk of pairs at a time, made again for the gradient: the Bluethner's windows
        grad = torch.is_grad_enabled() and any(torch.is_tensor(v) and v.requires_grad for v in (S_, D, lin, s))
        for c in torch.arange(len(self.pa_l), device=self.dev).split(per):
            a, b = self.pa_l[c], self.pb_l[c]
            if grad:
                from torch.utils.checkpoint import checkpoint
                q = checkpoint(part, S_, D, lin, s[c], a, b, use_reentrant=False)
            else:
                q = part(S_, D, lin, s[c], a, b)
            out = out.index_add(0, b, q)
        return out

    def backward(self, x, G, cells=None, free=None):
        """The gradient of sum(G x levels(x, cells)) by the numbers."""
        y = {q: v.detach().clone().requires_grad_(free is None or q in free) for q, v in x.items() if torch.is_tensor(v) and v.is_floating_point()}
        E = self.levels(y, cells)
        if not E.requires_grad:
            return {q: torch.zeros_like(v) for q, v in y.items()}
        (E * G.double()).sum().backward()
        self.flush()
        return {q: (v.grad if v.grad is not None else torch.zeros_like(v)) for q, v in y.items()}

    def prior(self, x, sd=(1.0, 1.0, 1.0)):
        """(the ring's prior, its gradient): every pair's strength to its key pair's, that to the receiving key's, that to 0; sds in the strengths' own units (set at the fit)."""
        kp = torch.as_tensor(self.kpi_all, device=self.dev)
        rk_of_kp = torch.as_tensor(self._kp_rk, device=self.dev)
        y = {q: x[q].detach().clone().requires_grad_(True) for q in ("ring", "ringkp", "ringk")}
        p = (((y["ring"] - y["ringkp"][kp]) / sd[0]) ** 2).sum() + (((y["ringkp"] - y["ringk"][rk_of_kp]) / sd[1]) ** 2).sum() + ((y["ringk"] / sd[2]) ** 2).sum()
        p = 0.5 * p
        p.backward()
        return float(p), {q: v.grad for q, v in y.items()}

    def to(self, dev):
        self._fc = None
        for k, v in vars(self).items():
            if torch.is_tensor(v):
                setattr(self, k, v.to(dev))
        self.dev = torch.device(dev)
        return self

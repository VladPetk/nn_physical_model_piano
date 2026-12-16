"""Single notes from learnt numbers only (step 2 of the loss redesign, 2026-12-13; scripts/spec_gen.py, runs/spec_gen/).

A note of key k at velocity v, held `hold` s, is made of sources pianonn/spec_eval.py takes (nothing recorded is replayed):
  * the struck partials: each partial's modes (frequency, decay) and their complex amplitudes at the strike kept from the scaffold (the owner,
    2026-12-04: a key's inner workings and its unison strings are kept from Pianoteq because the music has not been able to teach them). The takes'
    scatter is carried as today's model carries it (spec_model.Repeat.refs): every member (a fitted take of the strike's velocity or of a neighbouring
    one, its partials' powers brought to this velocity) is a strike of its own with weight w, its amplitudes times sqrt(w): the expected level is the
    members' weighted mean level, as in today's model, and nothing is averaged as complex numbers. The modes begin at the hammer's time (one learnt
    number per key and velocity, `ham`, s after the note-on) under one complex gain curve per (key, partial, velocity): dB and turn (rad) at knots
    from the hammer on (KNOTS_MS, or the partial's own periods), straight between, held after the last;
  * after the key-up the damper's law, per key, partial and recorded hold (dB and turn at its knots after the key-up, added to the curve; between
    holds mixed in the log of the hold as today's Damper); its start is today's law with each partial's mean own decay given back (the modes keep their
    own decay here), as scripts/spec_eval_proto.py made it. Keys without a damper ring on;
  * the body: M modes shared by all keys (frequency, decay), struck by the strike (a level per key, velocity and mode; its own onset `bon` after the
    note-on) and by the key-up (a level per key, velocity and mode). The key-up's events (the body's and the noise's) come at
    up + updelay_k + slide_k (min(hold, 1) - HOLD0) and are quieter by gain_k (min(hold, 1) - HOLD0) dB: OFF_SLIDE and OFF_GAIN made numbers per key.
    A body mode is a one-mode partial in a strike of its own (the body's modes add as levels: decision);
  * noise: per event (the strike, at the hammer; the key-up) a variance per third-octave band and time knot since the event (NOISE_KS, NOISE_KU),
    straight between, zero at the first and the last knot, per key and velocity, its level in a cell exactly as spec_eval's surfaces (the band's
    overlap with the filter times the variance smoothed by the filter's energy window);
  * the floor: white, at the test's level.
Clips lie on one long time line in slots of SEG samples (a multiple of every look's hop, so each slot's cells are a clip's own grid); every source
is followed only inside its own slot (SegEvaluator).
"""
import math

import numpy as np
import scipy.fft as sfft
import torch

from . import grown, spec_eval as ev, spec_loss as sl, spec_model as sm

SR = grown.SR
SEG = 15 * 16384                 # 245760 samples (10.24 s): a clip's slot; every look's hop (up to 16384) divides it
PRE = 2 * SR                     # the note-on in the slot (as spec_notes)
LN = math.log(10) / 20
F32, F64 = torch.float32, torch.float64
FV = (10, 20, 30, 40, 60, 70, 80, 100, 112, 127)       # the table velocities with numbers (spec_notes.FIT_V); 50 and 90 between them
KNOTS_MS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0)
LAST_S = 0.512
KNOTS_LATE_MS = (1024.0, 2048.0, 4096.0)       # scheme "ms_late": the gain curve's knots after KNOTS_MS
HOLD0 = 0.035                    # the shortest recorded hold: the key-up events' time and level are read from it
KM = 8                           # modes a partial (spec_eval's M)
_C = 25.0 * 2 ** (np.arange(0, 27) / 3)                 # third-octave centres 25 Hz .. 10.2 kHz (the last band's top at Nyquist; before 2026-12-13 evening the
                                                         # centres ran to 16 kHz and the top band came out inverted, [14.5k, 12k]: a negative overlap, NaN levels)
NOISE_EDGES = np.concatenate([[_C[0] / 2 ** (1 / 6)], _C * 2 ** (1 / 6)])
NOISE_EDGES[-1] = SR / 2
NB = len(NOISE_EDGES) - 1
NOISE_KS = np.array([-4, 0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]) / 1e3      # s after the hammer; the first and last fixed at 0
NOISE_KU = np.array([-4, 0, 2, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560]) / 1e3          # s after the key-up's event
NKS, NKU = len(NOISE_KS) - 2, len(NOISE_KU) - 2


def set_noise(per_octave=3, ks=None, ku=None):
    """The noise's bands (per_octave a octave, from 25 Hz to 10 kHz) and knots (s); call before Grids and numbers are made."""
    global NOISE_EDGES, NB, NOISE_KS, NOISE_KU, NKS, NKU
    c = 25.0 * 2 ** (np.arange(0, int(math.floor(per_octave * math.log2(SR / 2 / 25) - 0.5)) + 1) / per_octave)
    NOISE_EDGES = np.concatenate([[c[0] / 2 ** (0.5 / per_octave)], c * 2 ** (0.5 / per_octave)])
    NOISE_EDGES[-1] = SR / 2
    NB = len(NOISE_EDGES) - 1
    if ks is not None:
        NOISE_KS = np.asarray(ks, float)
    if ku is not None:
        NOISE_KU = np.asarray(ku, float)
    NKS, NKU = len(NOISE_KS) - 2, len(NOISE_KU) - 2


def floor_var(db):
    return 10 ** (db / 10)


def strike_knots(fbar, scheme):
    """s after the hammer: "ms" KNOTS_MS; "periods": 0, 1, 2, 4, .. periods of the partial while under LAST_S, then LAST_S."""
    if scheme == "ms":
        return np.array(KNOTS_MS) / 1e3
    if scheme == "ms_late":                      # KNOTS_MS + 1024, 2048, 4096 ms (the designer's brief_r5_tone C: the gain held from 512 ms on traded the
        return np.array(KNOTS_MS + KNOTS_LATE_MS) / 1e3     # first second against a tail it could not follow), held after
    if scheme == "rise":
        return rise_knots()
    if scheme == "ms2":                          # denser early (the attack): 0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, .. 512 ms
        return np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128, 256, 512]) / 1e3
    p = 1.0 / max(fbar, 1.0)
    k = [0.0]
    j = 0
    while (2 ** j) * p < LAST_S - 1e-9:
        k.append((2 ** j) * p)
        j += 1
    k.append(LAST_S)
    return np.array(k)


def vel_weights(v, fv=FV):
    """[(index into fv, weight)]: straight between the two table velocities around v, held outside."""
    fv = np.asarray(fv, float)
    if v <= fv[0]:
        return [(0, 1.0)]
    if v >= fv[-1]:
        return [(len(fv) - 1, 1.0)]
    i = int(np.searchsorted(fv, v) - 1)
    w = (v - fv[i]) / (fv[i + 1] - fv[i])
    return [(j, q) for j, q in ((i, 1 - w), (i + 1, w)) if q > 0]


# ---------------------------------------------------------------- a key's fixed part

FOUND = {}                       # key -> the partials found from the takes: [dict(kind "add" | "replace", ci (replace), f [m] Hz, rate [m] 1/s, vdb
                                 # {table velocity: each mode's amplitude, dB})]; set_found(path); empty: the bank as it is


def set_found(path):
    """The rows found from the takes (scripts/spec_gen.py findrows: RUN/found.pt) for every KeyStatic made after this; None: none."""
    global FOUND, FOUND_PATH
    FOUND_PATH = path
    FOUND = {} if path is None else {int(k): v for k, v in torch.load(path, weights_only=False)["rows"].items()}


FOUND_PATH = None
FOUND_NONE = -300.0              # dB: no level, at a table velocity where the row's line was not read (2026-12-15: a part with nothing over the floor
                                 # starts at nothing; before, the level was carried down the key's velocity law and sounded 30 dB over the takes)


def found_amp(vdb, v):
    """A found row's amplitude a mode at velocity v: dB between two table velocities where the line was read, held outside the table; beside one
    where it was not read, straight in amplitude (from nothing there to the read one's level, no step)."""
    vs = np.array(sorted(vdb), float)
    db = np.array([vdb[x] for x in sorted(vdb)], float)
    near = vel_weights(v, vs)
    if any(db[j] <= FOUND_NONE for j, _ in near):
        return float(sum(q * 10 ** (db[j] / 20) for j, q in near))
    return 10 ** (float(np.interp(v, vs, db)) / 20)


class KeyStatic:
    """What is kept from the scaffold for key k (spec_model's scaffold must be set; the members from takes 0-1 of the fitted velocities): the partials'
    modes, the members per velocity, the knots of each partial's curve, the damper's recorded holds and the law's start."""

    def __init__(self, k, scheme="ms", nk=None):
        kd = sm.key_data(k)
        if kd.rep is None:
            kd.use_repeat((0, 1), (50, 90))
        self.k, self.kd, self.scheme = k, kd, scheme
        self.cl = list(kd.clusters)
        self.ncl = len(self.cl)
        self.modes = [np.nonzero(kd.cl == c)[0] for c in self.cl]
        assert max(len(m) for m in self.modes) <= KM
        self.f, self.rate = kd.f.copy(), kd.rate.copy()
        self.fbar = np.array([float(np.mean(self.f[m])) for m in self.modes])
        self.src = list(range(self.ncl))                       # the bank's cluster whose damper law a row takes (its own; a found row the nearest's)
        self.extra = []                                         # the found rows' modes: (columns in f, {table velocity: dB})
        for e in FOUND.get(k, []):                              # the partials found from the takes (scripts/spec_gen.py findrows; set_found)
            i0 = len(self.f)
            self.f = np.concatenate([self.f, np.asarray(e["f"], float)])
            self.rate = np.concatenate([self.rate, np.asarray(e["rate"], float)])
            idx = np.arange(i0, len(self.f))
            self.extra.append((idx, dict(e["vdb"])))
            if e["kind"] == "replace":                          # a misplaced cluster: its modes left out, the found line in its row
                self.modes[e["ci"]] = idx
            else:
                self.src.append(int(np.argmin(np.abs(self.fbar - float(np.mean(e["f"]))))))
                self.modes.append(idx)
                self.cl.append(-1 - len(self.cl))
        self.ncl = len(self.modes)
        self.fbar = np.array([float(np.mean(self.f[m])) for m in self.modes])
        kts = [strike_knots(f, scheme) for f in self.fbar]
        self.nk = np.array([len(x) for x in kts])
        NK = nk or int(self.nk.max())
        self.kt = np.array([np.concatenate([x, np.full(NK - len(x), x[-1])]) for x in kts])          # [ncl, NK]
        self._mem = {}
        D = kd.damper
        self.has_law = D is not None and D.law is not None
        if self.has_law:
            self.dk = D.knots / SR                                                                      # s after the key-up
            self.second = D.lh is not None
            self.lholds = np.array(D.lh) if self.second else np.array([sm.SHORT, sm.LONG])
            self.nh = len(self.lholds)

    def members(self, v):
        """(amplitudes [M, K] complex at the modes' onset, weights [M]) at velocity v (Repeat.refs: the members' own power brought to v). FORM early
        False (2026-12-14): the modes start at the hammer, their amplitudes carried back over today's gap from the hammer to the modes' time (each mode
        by its own exp(-lambda gap): the same waveform after the gap; today's modes set in 3-10 ms after the hammer, the replayed start covering it)."""
        v = float(v)
        key = (v, FORM["early"])
        if key not in self._mem:
            a, _, _, w = self.kd.rep.refs(v)
            for idx, vdb in self.extra:                         # a found row: every member the same amplitude (its level at v)
                a = np.concatenate([a, np.full((a.shape[0], len(idx)), found_amp(vdb, v), complex)], 1)
            if not FORM["early"]:
                h, m = self.kd.rep.times(v)
                gap = (m - h) / SR
                a = a * np.exp((self.rate - 2j * np.pi * self.f) * gap)[None, :]
            self._mem[key] = (a, np.asarray(w, float))
        return self._mem[key]

    def ham0(self, v):
        """s after the note-on: today's modes' time (Repeat.times), the hammer's start; FORM early False: today's hammer's time (the takes' onset)."""
        return self.kd.rep.times(float(v))[0 if not FORM["early"] else 1] / SR

    def hold_weights(self, hold):
        """[(row of the law, weight)] after `hold` s: today's mixing (the second form in the log of the hold; the first form's short and long laws)."""
        D = self.kd.damper
        h = int(round(hold * SR))
        return D.between(h) if self.second else D.parts(h)

    def law0(self):
        """(dB [nh, ncl, nkd], rad [nh, ncl, nkd]): today's law per recorded hold (the partial's whole fall after the key-up, read from the takes) with
        the partial's own decay given back while the damper lies on (the members at velocity 60, their power at the landing; its modes keep their decay
        here, today's model stops it there), kept from rising.
        FORM law_modes False: one mean rate a partial, its modes' weighted at the landing. Right after a strike the fast modes carry it (5.6 times the
        slowest mode's rate after 35 ms, the median); later, with only the slow modes left, the partial stands over its read law, 7.5 dB at 1.1 s in the
        median and 36 dB in a tenth of them. True: the sum of the modes' powers, each falling at its own rate, so the partial falls as it was read."""
        D = self.kd.damper
        a, w = self.members(60)
        db = np.zeros((self.nh, self.ncl, len(self.dk)))
        rad = np.zeros_like(db)
        for h in range(self.nh):
            land = self.lholds[h]
            law = D.law[h]
            for ci, m in enumerate(self.modes):
                p0 = (w[:, None] * np.abs(a[:, m]) ** 2).sum(0)
                if FORM["law_modes"]:
                    e = np.log(np.maximum(p0, 1e-300))[None] - 2 * self.rate[m][None] * (land + self.dk)[:, None]            # [nkd, modes] log power
                    own = np.logaddexp.reduce(e, axis=1)
                    db[h, ci] = np.minimum.accumulate(law[self.src[ci]] / LN - (own - own[0]) * 10 / np.log(10))
                else:
                    pw = p0 * np.exp(-2 * self.rate[m] * land)
                    rbar = float(np.sum(pw * self.rate[m]) / max(pw.sum(), 1e-300))
                    db[h, ci] = np.minimum.accumulate(law[self.src[ci]] / LN + rbar * self.dk / LN)
                rad[h, ci] = D.turn[h, self.src[ci]] if self.second else 0.0
        return db, rad


# ---------------------------------------------------------------- a clip

class Clip:
    """One condition read against one or more takes: key, velocity, hold (s), the takes' ids (set, take), the slot's end of data (s)."""

    def __init__(self, key, vel, hold, takes, t_end=None, role="fit"):
        self.key, self.vel, self.hold, self.takes, self.role = int(key), float(vel), float(hold), list(takes), role
        self.t_end = t_end if t_end is not None else min(PRE / SR + hold + 2.0, SEG / SR)

    def __repr__(self):
        return f"Clip(k{self.key} v{self.vel:g} h{self.hold:g} {self.takes} {self.role})"


# ---------------------------------------------------------------- the grids

TWIN_SPAN = 0.5              # s: a rise's twins followed this long after their onset (a twin's amplitude is exp(-j t / tau): at tau 20 ms, -109 dB by then)


def plan_twins(p, planfn, hop_t=None, span=TWIN_SPAN):
    """(pi, fi, c0, c1) of planfn (spec_eval.plan's form) with every row whose p["par"] names another row (a rise's twin, rise_rows_law) given its
    parent's pairs and cells: the parents planned alone, each pair repeated for the parent's twins. A twin decays faster than its parent and, alone,
    reaches wider in frequency, but the rows' sum (the rise) does not (hop_t: the twins cut TWIN_SPAN after their onset): planned alone, each twin's cells moved with tau, n and a and the cost stepped
    where they moved (the gradient check of 2026-12-14: with the plan rebuilt, differences 4 times autograd for a, the sign flipped for n_b)."""
    if "par" not in p:
        return planfn(p)
    par = p["par"]
    R = len(par)
    own = par == torch.arange(R, device=par.device)
    rows = torch.nonzero(own)[:, 0]
    q = {k: (v[rows] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == R else v) for k, v in p.items() if k != "par"}
    pi, fi, c0, c1 = planfn(q)
    pa = rows[pi]                                                                   # the parents' own row numbers
    order = torch.argsort(par, stable=True)
    cnt = torch.bincount(par, minlength=R)
    start = torch.cumsum(cnt, 0) - cnt
    reps = cnt[pa]
    e = torch.repeat_interleave(torch.arange(len(pa), device=par.device), reps)
    k = torch.arange(int(reps.sum()), device=par.device) - torch.repeat_interleave(torch.cumsum(reps, 0) - reps, reps)
    child = order[start[pa[e]] + k]
    fi_, c0_, c1_ = fi[e], c0[e], c1[e]
    if hop_t is not None:                                                           # the twins cut at a span after their onset that no number moves
        tw = par[child] != child
        last = torch.ceil((p["on"][child].double() + span) * SR / hop_t[fi_].double()).long()
        c1_ = torch.where(tw, torch.minimum(c1_, last), c1_)
        ok = c1_ >= c0_
        child, fi_, c0_, c1_ = child[ok], fi_[ok], c0_[ok], c1_[ok]
    srt = torch.argsort(p["strike"][child], stable=True)
    return child[srt], fi_[srt], c0_[srt], c1_[srt]


class SegEvaluator(ev.Evaluator):
    """spec_eval.Evaluator whose plan keeps each partial inside its slot (p["seg"]): cells of another slot never see it. Rows with a parent (p["par"],
    a rise's twins) take their parent's plan (plan_twins)."""

    def plan(self, p):
        with ev._T("plan"):
            pi, fi, c0, c1 = plan_twins(p, lambda q: ev.plan(q, self.gr, self.fl_f, self.share, self.edge_sd, self.spread), self.gr.hop_t)
            s = p["seg"][pi]
            hop = self.gr.hop_t[fi].long()
            lo = s * SEG // hop
            hi = (s + 1) * SEG // hop - 1
            c0 = torch.maximum(c0, lo)
            c1 = torch.minimum(c1, hi)
            ok = c1 >= c0
            pi, fi, c0, c1 = pi[ok], fi[ok], c0[ok], c1[ok]
        self.last_plan = (pi, fi)
        st = p["strike"][pi]
        u, inv = torch.unique_consecutive(st, return_inverse=True)
        n = c1 - c0 + 1
        self.stats = dict(pairs=len(pi), terms=int(n.sum()), strikes=len(u))
        return pi, fi, c0, c1, inv, len(u)


class Grids:
    """A slot's grid (spec_eval.Grid of SEG samples, in its order) with the single-note code's weights and floor, and the long grids of B slots."""

    def __init__(self, dev, floor_db, looks=("quarter", "erb", "coarse"), support=None):
        self.dev = dev
        self.looks = [sl.Look(n) for n in looks]
        self.E = sl.Engine(self.looks, SEG, dev, support=support)
        self.g1 = ev.Grid(self.looks, SEG, dev)
        g = self.g1
        # the Engine's flat order (n // hop cells a filter) -> the grid's (cells t < SEG)
        e2g, off = [], 0
        for l in self.looks:
            for gr_ in l.groups:
                ncE = self.E.n // gr_["hop"]
                ncG = -(-SEG // gr_["hop"])
                for r in range(len(gr_["ix"])):
                    e2g.append(off + r * ncE + np.arange(ncG))
                off += len(gr_["ix"]) * ncE
        self.e2g = torch.as_tensor(np.concatenate(e2g), device=dev)
        self.n = g.ntot
        self.t = g.t                                                   # s
        self.fi = g.fi
        self.fc = g.fc[g.fi]
        self.li = g.li[g.fi]
        self.oct = np.searchsorted(sl.OCTAVES, self.fc, side="right") - 1
        meta = self.E.cell_meta()
        w = np.concatenate([meta[li][2] for li in range(len(self.looks))])
        self.w = torch.as_tensor(w, dtype=F32, device=dev)[self.e2g]
        win = np.concatenate([np.repeat(l.win[gg["ix"]], self.E.n // gg["hop"]) for l in self.looks for gg in l.groups])
        self.win = win[self.e2g.cpu().numpy()]
        fl = sl.Engine.flat([v for li in sorted(self.E.floor(floor_var(floor_db))) for v in self.E.floor(floor_var(floor_db))[li]])
        self.floor = fl[self.e2g].double()
        self.floor_db = floor_db
        self.fl_filter = np.asarray(g.floor(floor_var(floor_db)))[g.base]
        self._long = {}
        # noise: each filter's overlap with each band, (1 / SR) int_band G^2 df [nf, NB]
        from scipy.special import erf
        fc, sf = g.fc[:, None], g.sf[:, None]
        e = NOISE_EDGES
        assert np.all(np.diff(e) > 0), "the noise's band edges must rise"
        self.cband = torch.as_tensor(g.sf[:, None] * ev.SQRTPI / SR * 0.5 * (erf((e[None, 1:] - fc) / sf) - erf((e[None, :-1] - fc) / sf)), dtype=F64, device=dev)
        self.sm = torch.as_tensor(g.sd / math.sqrt(2), dtype=F64, device=dev)       # the energy window's sd per filter
        self.t_t = torch.as_tensor(self.t, dtype=F64, device=dev)
        self.fi_t = torch.as_tensor(self.fi, device=dev)

    def _ci_t(self):
        if not hasattr(self, "_ci"):
            self._ci = torch.as_tensor(self.g1.ci, device=self.dev)
        return self._ci

    def keep(self, t_end):
        """[n] bool: cells a window and 20 ms inside [0, t_end) (the single-note code's rule, with the data's end)."""
        return (self.t - self.win >= 0.020) & (self.t + self.win <= t_end - 0.020)

    def long(self, B):
        """(grid of B slots, evaluator, [B, n] the long index of every slot's cell)."""
        if B not in self._long:
            gr = ev.Grid(self.looks, B * SEG, self.dev)
            evl = SegEvaluator(gr, gr.floor(floor_var(self.floor_db)), N=12, fused=3)
            g = self.g1
            ncs = torch.as_tensor(g.ncell, device=self.dev)[self.fi_t]
            ci = torch.as_tensor(g.ci, device=self.dev)
            base = torch.as_tensor(gr.base, device=self.dev)[self.fi_t]
            idx = torch.stack([base + b * ncs + ci for b in range(B)])
            self._long[B] = (gr, evl, idx)
        return self._long[B]

    def levels(self, ys):
        """[C, n] the recording's levels of clips ys [C, SEG] (float32)."""
        a = self.E.audio(np.asarray(ys))
        C_ = len(ys)
        return torch.cat([v.reshape(C_, -1) for li in sorted(a) for v in a[li]], 1)[:, self.e2g]


# ---------------------------------------------------------------- noise levels

def _ramp_s(d, s):
    u = d / s
    return d * 0.5 * torch.erfc(-u / ev.SQRT2) + s * torch.exp(-0.5 * u * u) / math.sqrt(ev.TWO_PI)


def hat_basis(t, s, knots):
    """[n, len(knots) - 2] the hats of the inner knots (the outer two hold 0) at times t [n] (s after the event), smoothed by Gaussians of sd s [n]."""
    kn = np.asarray(knots, float)
    k = torch.as_tensor(kn, dtype=F64, device=t.device)
    d = np.diff(kn)
    a = torch.as_tensor(d[:-1], dtype=F64, device=t.device)
    b = torch.as_tensor(d[1:], dtype=F64, device=t.device)
    R = _ramp_s(t[:, None] - k[None], s[:, None])                                   # [n, len(knots)]: every knot's ramp at once (as the loop over knots)
    return R[:, :-2] / a - R[:, 1:-1] * (1 / a + 1 / b) + R[:, 2:] / b


def noise_levels(G, t_ev, var, knots, rows=None):
    """[n] (or [len(rows)]) the expected level of a noise event at t_ev (s, the slot's time; a tensor carries its gradient) with variance var
    [NB, nk inner] in the slot's cells. FORM spread: each band smoothed also by its own spread in time (band_sd), band by band over the cells whose
    filter overlaps it."""
    if FORM.get("spread") and rows is None:
        return noise_levels_spread(G, t_ev, var, knots)
    rows = torch.arange(G.n, device=G.dev) if rows is None else rows
    t = G.t_t[rows] - t_ev
    s = G.sm[G.fi_t[rows]]
    lo = float(knots[0]) - 6 * float(s.max())
    H = torch.zeros(len(rows), var.shape[1], dtype=F64, device=G.dev)
    live = torch.nonzero((t > float(knots[0]) - 6 * s) & (t < float(knots[-1]) + 6 * s))[:, 0]
    if len(live):
        H[live] = hat_basis(t[live], s[live], knots)
    Lk = G.cband @ var.to(F64)                                                         # [nf, nk]
    return (H * Lk[G.fi_t[rows]]).sum(1)


def _band_cells(G):
    """[NB] index tensors: the cells whose filter has 1e-3 or more of the largest overlap with the band."""
    if not hasattr(G, "_bcells") or G._bkey != tuple(np.round(NOISE_EDGES, 6)):
        cb = G.cband
        G._bcells = []
        for b in range(NB):
            fsel = cb[:, b] > 1e-3 * cb[:, b].max()                     # under 1e-3 of the band's largest overlap: left out (a speed cut)
            G._bcells.append(torch.nonzero(fsel[G.fi_t])[:, 0])
        G._bkey = tuple(np.round(NOISE_EDGES, 6))
    return G._bcells


def noise_levels_spread(G, t_ev, var, knots):
    """noise_levels with each band's spread in time added to the cells' (s_eff^2 = s_filter^2 + s_band^2)."""
    out = torch.zeros(G.n, dtype=F64, device=G.dev)
    sb = band_sd()
    var = var.to(F64)
    for b, rows in enumerate(_band_cells(G)):
        if len(rows) == 0:
            continue
        t = G.t_t[rows] - t_ev
        s = torch.sqrt(G.sm[G.fi_t[rows]] ** 2 + float(sb[b]) ** 2)
        live = torch.nonzero((t > float(knots[0]) - 6 * s) & (t < float(knots[-1]) + 6 * s))[:, 0]
        if len(live) == 0:
            continue
        H = hat_basis(t[live], s[live], knots)
        out = out.index_add(0, rows[live], (H @ var[b]) * G.cband[G.fi_t[rows[live]], b])
    return out


# ---------------------------------------------------------------- the sources of a batch of clips

def _interp_w(x, xs):
    """(i0, i1, w) for x [n] in the non-decreasing knots xs [m]: straight between, held outside (both ends)."""
    i = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 1)
    i1 = np.minimum(i + 1, len(xs) - 1)
    d = xs[i1] - xs[i]
    w = np.where(d > 0, np.clip((x - xs[i]) / np.where(d > 0, d, 1.0), 0.0, 1.0), 0.0)
    return i, i1, w


FORM0 = dict(phase="turn", rise=0, early=True, body="levels", spread=False, resid=False, qmin=0.0, noise_lo=0.0, rise_each=False, tie=0.0,
             rise_law=False, body_rise=False, body_tie=False, tie_shape="oct", qmax=0.0, up_zero=True, law_modes=False)
FORM = dict(FORM0)
"""The form (brief_fix B1-B7, 2026-12-14; the defaults are the form as built before, which d_final3 and older numbers need, up_zero apart):
  up_zero  True (the default, for old numbers too; a bug mended 2026-12-15): the damper's law is 0 dB and no turn at the key-up itself, so nothing
         of it acts while the key is held. False: as built before, only to reproduce an old read: the law's first value was a free number, applied
         or not by how the key-up's time rounds at the 9th decimal; applied, the curve ran to it from the last knot before the key-up;
  law_modes  how the damper's law starts (KeyStatic.law0; only numbers being made: a file's tables are its own, whatever this says). False (the
         default, what d_start48k .. d_r7 and the music's first notes were made with): one mean rate a partial given back; True (2026-12-15): each mode's
         own, so that the start falls as the law read from the takes;
  phase  "turn": dB and turn at every knot; "const": one phase per (key, partial, velocity), constant from the hammer on (B1: a turning phase is a
         frequency, and frequency belongs to the modes);
  rise   n > 0: every partial's modes and the body's times (1 - exp(-tau / tau_r))^n from the hammer (B2: the hammer's contact; tau_r learnt per key
         and velocity), made exact as n twin rows of each row in the same strike, amplitude C(n, j)(-1)^j a and decay rate + j / tau_r;
  early  True: the built-in early starts (the strike noise's first knot 4 ms before the hammer, the body's onset 2 ms before it); False (B3): the body
         and the strike noise from the hammer, each with a delay (learnt, under a prior centred on 0);
  body   "levels": every body mode a strike of its own (levels add); "pulse": the body's modes of one event in one strike with learnt phases (B4,
         from A2: under 2 kHz 76-100 % of what lies between the partials repeats from take to take);
  spread the strike's and key-up's noise expected with each band's own spread in time (B6: the drawn band is cut by band_gains, whose spread the
         expectation must hold);
  resid  the network's outputs plus a table per key (and per key and partial) at the table velocities, straight between (B7);
  qmin   > 0: the body's decay rates kept under pi f / qmin (a smooth bound: 1 / rate = 1 / exp(blr) + qmin / (pi f));
  qmax   > 0: the body's decay rates kept over pi f / qmax, i.e. Q <= qmax (the mirror: rate = exp(blr) + pi f / qmax): the designer's decision of
         2026-12-14 night, Q 200 from the knock's modes read in the clear (Q 11-150; scratch/redesign/knock_read.txt): r4c and r5a's key 60 had its
         strongest body mode on partial 2 (523 Hz) at 2-3 /s (Q 550-820), carrying the partial in the expectation and beating with it in a render;
  rise_each  each partial's and each body mode's rise its own: the note's rise time times exp(a number per (key, partial or mode, velocity)) under
         a prior (round 2 on the bench, 2026-12-14: one rise a note left the high partials near a step and the body's upper modes too loud early);
  tie    > 0: in each noise band the strike's inner knots earlier than tie x the band's spread in time (band_sd) are not free: the variance there is
         straight from 0 at the event to the first free knot (round 4: a band can follow only as many knots as its spread supports);
  noise_lo  Hz: the noise's bands whose top edge is at or under it hold nothing (B4 from A2: under 2 kHz what lies between the partials repeats from
         take to take at 0.76-1.00 and is the body's; bands under 500 Hz spread 5-48 ms in time and cannot follow the strike's first knots);
  rise_law  (with rise > 0) the partials' rise a law over partial number: (1 - exp(-t / tau_k))^n, tau_k = tau (k / 2)^-a, k = the partial's mean
         frequency over the key's nominal f0, n real in [1, RISE_NMAX) (straight between the integer n's either side, so the rows stay exponentials):
         three numbers a note (tau at k 2, a, n) under a prior (n on 2, a on 0.5); the gain curve's knots before 10 ms held at 0 dB by a prior ten times
         the curves' (the law carries the onset, not the knots). The trace of key 60 in r4c (runs/spec_gen/f_fix/log.txt, 2026-12-14): the take's
         500 Hz-1 kHz is 9 dB under the model's partials at 0-5 ms, and 1-2 kHz rises sooner than 500 Hz-1 kHz;
  body_rise  (with rise_law) the body's strike rows their own rise (tau_b, n_b) and their onset's delay after the hammer under a wide prior centred on
         none (sd 5 ms where the old prior had 2 ms at a hundred times the weight): the trace found the body's pulse all at 0-5 ms, the take's
         between-partials energy at 250-500 Hz peaking at 10-20 ms;
  body_tie  (with body "pulse") the strike body tied over velocity: its levels and phases one set a key ([M]), and per table velocity a gain (dB) and
         a tilt (dB / octave about TILT_F0) on every strike mode, both 0 at velocity 100 (the reference; not free there) and the tilt under a prior
         centred on 0, sd 1 dB / octave (the designer's brief_r5 from the takes, scratch/redesign/knock_tilt.txt: over velocity the knock's level by
         octave band is flat within ~1.5 dB, tilt at most 0.9 dB / octave; its waveform 0.92-1.00 from v30 to v127). The key-up body stays per
         velocity (a decision of the brief: not read). Cited there: commuted synthesis (Smith & Van Duyne 1995), one stored body response driven
         by a velocity-filtered pulse;
  tie_shape  body_tie's per-velocity shape over frequency: "oct" the tilt above; "f2" - w (f / 1 kHz)^2 dB (the designer's read of the takes,
         scratch/redesign/knock_tilt_hi.txt: above ~3 kHz the attack brightens with velocity far more than a tilt, roughly straight in f^2, as a
         force pulse shortening with velocity gives), w 0 at v100 and under a wide prior (sd 1 dB per kHz^2)."""
NOISE_KS_LATE = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]) / 1e3    # B3: the strike noise from its event on
NOISE_START = -50.0          # dB re the floor's variance: the new form's noise where a fit starts (B5: what the data do not hold defaults to absent; the
                             # bench f_bench_new2 left 8-12 kHz noise at its start of -20 dB, 20-40 dB over the takes and under the loss's floor)
RISE_NMAX = 4                # rise_law: n below it (the rows: RISE_NMAX + 1 per row at most)
TILT_F0 = 500.0              # Hz: body_tie's tilt is about this frequency
THIN_MASK = None             # [n] bool or None: the cells the noise is computed at (the fit's thinned late cells; scripts/spec_gen.py thin); None: all
THIN_KEY = None              # a key naming THIN_MASK (the band's cells under it are cached by it)
_THIN_ROWS = {}
TAU0 = 5e-4                  # s: the rise's time at the start of a fit (the hammer's contact, about 0.5-4 ms: general piano acoustics; the bench fit f_bench_rise moved 1 ms to 0.3-0.6 ms on all four keys)


def from_zero(law):
    """The damper's law [ncl, nkd] with its first knot (the key-up itself) at 0 (FORM up_zero); as it is with up_zero False."""
    return torch.cat([torch.zeros_like(law[:, :1]), law[:, 1:]], 1) if FORM["up_zero"] else law


def set_form(**kw):
    """Set the form (FORM) for the numbers about to be made or loaded; the noise's knots follow `early`."""
    FORM.clear()
    FORM.update(FORM0)
    FORM.update(kw)
    set_noise(3, ks=NOISE_KS_LATE if not FORM["early"] else np.array([-4, 0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]) / 1e3)


def body_rate(bf, blr):
    """The body's decay rates from their logs: as they are, over pi f / qmax (FORM qmax), under pi f / qmin (FORM qmin)."""
    r = torch.exp(blr)
    if FORM.get("qmax", 0.0) > 0:
        r = r + math.pi * bf.abs().clamp(min=1.0) / FORM["qmax"]
    if FORM.get("qmin", 0.0) > 0:
        r = 1.0 / (1.0 / r + FORM["qmin"] / (math.pi * bf.abs().clamp(min=1.0)))
    return r


def rise_rows(p, tau_rows, n):
    """The rows of p (spec_eval params of partials, each with its rise time tau_rows [P] (tensor)) times (1 - exp(-t / tau))^n: the rows and n twins of
    each, amplitude C(n, j)(-1)^j a and rate + j / tau, in the same strikes (they add as complex numbers there)."""
    if n <= 0:
        return p
    out = {k: [v] for k, v in p.items()}
    for j in range(1, n + 1):
        c = math.comb(n, j) * (-1) ** j
        for k, v in p.items():
            if k in ("are", "aim"):
                out[k].append(v * c)
            elif k == "rate":
                out[k].append(v + j / tau_rows.to(v.dtype)[:, None])
            else:
                out[k].append(v)
    return {k: torch.cat(v) for k, v in out.items()}


_BINOM = np.array([[math.comb(m, j) * (-1) ** j for j in range(RISE_NMAX + 1)] for m in range(RISE_NMAX + 1)], float)


def rise_coefs(n, nmax=RISE_NMAX):
    """[R, nmax + 1] the coefficients of exp(-j t / tau), j = 0..nmax, in (1 - exp(-t / tau))^n for real n (tensor [R]) clamped to [1, nmax): straight
    between the integer n's either side, (1 - w)(1 - x)^n0 + w (1 - x)^(n0 + 1), n0 = floor(n), w = n - n0 (the gradient by n through w)."""
    n = n.clamp(1.0, nmax - 1e-6)
    n0 = torch.floor(n.detach()).long()
    w = (n - n0.to(n.dtype))[:, None]
    B = torch.as_tensor(_BINOM[:nmax + 1, :nmax + 1], dtype=n.dtype, device=n.device)
    return (1 - w) * B[n0] + w * B[n0 + 1]


def rise_rows_law(p, tau_rows, n_rows, nmax=RISE_NMAX):
    """rise_rows with a real n per row (n_rows [P]): the rows and up to nmax twins, amplitude rise_coefs(n)[:, j] a and rate + j / tau; twins whose
    coefficient is 0 for every row (j over the largest floor(n) + 1) left out."""
    c = rise_coefs(n_rows.to(F64), nmax)
    jmax = int(torch.floor(n_rows.detach().clamp(1.0, nmax - 1e-6)).max()) + 1
    P_ = p["are"].shape[0]
    base = torch.arange(P_, device=p["are"].device)
    out = {k: [v] for k, v in p.items()}
    out["par"] = [base]
    for j in range(1, jmax + 1):
        cj = c[:, j:j + 1]
        for k, v in p.items():
            if k in ("are", "aim"):
                out[k].append(v * cj.to(v.dtype))
            elif k == "rate":
                out[k].append(v + j / tau_rows.to(v.dtype)[:, None])
            else:
                out[k].append(v)
        out["par"].append(base)                                                       # the twins planned with their parent (plan_twins)
    return {k: torch.cat(v) for k, v in out.items()}


def f0_nominal(key):
    return 440.0 * 2 ** ((key - 69) / 12)


_BAND_SD = {}


def band_sd():
    """[NB] s: each noise band's spread in time as the drawer cuts it (band_gains): the sd of its impulse response's energy."""
    key = tuple(np.round(NOISE_EDGES, 6))
    if key not in _BAND_SD:
        n = 1 << 20
        fr = np.fft.rfftfreq(n, 1 / SR)
        g = band_gains(fr)
        t = np.fft.fftfreq(n) * n / SR                          # s: the impulse response's time (zero phase, centred on 0)
        out = []
        for b in range(NB):
            h = np.fft.irfft(g[b], n)
            e = h * h
            out.append(math.sqrt(float((t * t * e).sum() / e.sum())))
        _BAND_SD[key] = np.array(out)
    return _BAND_SD[key]


BODY_KT = None               # s after the body's onset: knots of a gain curve per (key, velocity) shared by the body's strike modes (None: none, a step onset)
IMAGES = False               # Batch.build: every source's mirror at negative frequency added as a strike of its own (A2)


def mirrored(p):
    """The sources and their images: y = Re x reads in a filter, at a uniform random common phase, |K x / 2|^2 + |K conj(x) / 2|^2; conj(x) is the
    modes at -f with amplitudes conj(a) under the gain conj(g) (the turn negated), a strike apart from x's (the cross term averages out)."""
    s0 = int(p["strike"].max()) + 1
    q = dict(p)
    q["f"], q["aim"], q["krad"], q["strike"] = -p["f"], -p["aim"], -p["krad"], p["strike"] + s0
    if "par" in p:
        q["par"] = p["par"] + p["par"].shape[0]
    return {k: torch.cat([p[k], q[k]]) for k in p}


class Batch:
    """The sources of B clips in slots 0..B-1 from the numbers (a Numbers): build(nums, shift) -> (spec_eval params (torch, a gradient to the numbers
    but for the times), ctx). The times (hammer, body onset, key-up event) enter as numbers without a gradient: ctx["tt"] holds them as tensors for a
    gradient by finite differences. shift: s added to every hammer (with the strike's noise), body onset, or key-up event (body and noise)."""

    def __init__(self, clips, statics, body_m):
        self.clips, self.st, self.M = clips, statics, body_m
        self.B = len(clips)

    def numbers(self, nums):
        if hasattr(nums, "begin"):
            nums.begin([(c.key, c.vel) for c in self.clips])
        return [nums.at(c.key, c.vel) for c in self.clips], {k: nums.key(k) for k in sorted(set(c.key for c in self.clips))}

    def build(self, nums, shift=None, dev=None, body=True, qs=None, images=None):
        sh = dict(ham=0.0, bon=0.0, up=0.0, nd=0.0) if shift is None else dict(dict(ham=0.0, bon=0.0, up=0.0, nd=0.0), **shift)
        dev = dev or nums.dev
        Q, PK = qs if qs is not None else self.numbers(nums)
        rows_U, rows_nk = [], []
        part = dict(strike=[], on=[], f=[], rate=[], amp=[], nm=[], seg=[], row=[])
        info = []                                                                     # per strike: (slot, member or -1 for the body, weight)
        tf, tt = [], []                                                               # per clip: the times as floats (with the shift) and as tensors
        R = 0
        S_ix, S_w, L_ix, L_w = [], [], [], []
        cdb_rows, crad_rows, ldb_rows, lrad_rows = [], [], [], []
        for b, c in enumerate(self.clips):
            ks = self.st[c.key]
            q, pk = Q[b], PK[c.key]
            t0 = b * SEG / SR
            hx = min(c.hold, 1.0) - HOLD0
            up_t = pk["updelay"] + pk["slide"] * hx
            tt.append(dict(ham=q["ham"], bon=q["bon"], up=up_t, nd=q.get("dn", 0.0)))
            hv = float(q["ham"].detach()) + sh["ham"]
            on = t0 + PRE / SR + hv
            up = t0 + PRE / SR + c.hold
            tf.append(dict(ham=hv, bon=float(q["bon"].detach()) + sh["bon"], up=c.hold + float(up_t.detach()) + sh["up"], hx=hx,
                           nd=(float(q["dn"].detach()) if "dn" in q else 0.0) + sh["nd"]))
            a, w = ks.members(c.vel)
            cdb_rows.append(q["cdb"])
            crad_rows.append(q["crad"])
            if ks.has_law:
                hw = ks.hold_weights(c.hold)
                ldb_rows.append(from_zero(sum(wq * pk["law_db"][j] for j, wq in hw)))
                lrad_rows.append(from_zero(sum(wq * pk["law_rad"][j] for j, wq in hw)))
            else:
                ldb_rows.append(torch.zeros(ks.ncl, 1, dtype=F64, device=dev))
                lrad_rows.append(torch.zeros(ks.ncl, 1, dtype=F64, device=dev))
            for ci in range(ks.ncl):
                kts = ks.kt[ci, :ks.nk[ci]]
                if ks.has_law:
                    rel = (up - on) + ks.dk
                    U = np.unique(np.round(np.concatenate([kts, rel[rel > 0]]), 9))
                    j0, j1, u = _interp_w(U - (up - on), ks.dk)
                    act = (U > (up - on) + 1e-8 if FORM["up_zero"] else U >= (up - on) - 1e-12).astype(float)     # up_zero: never at the key-up's own knot
                else:
                    U = kts.copy()
                    j0 = j1 = np.zeros(len(U), int)
                    u, act = np.zeros(len(U)), np.zeros(len(U))
                i0, i1, wq = _interp_w(U, kts)
                S_ix.append((i0, i1))
                S_w.append(wq)
                L_ix.append((j0, j1))
                L_w.append((u, act))
                rows_U.append(U)
                rows_nk.append(len(U))
            for mi in range(len(w)):
                sid = len(info)
                info.append((b, mi, float(w[mi])))
                for ci, m in enumerate(ks.modes):
                    part["strike"].append(sid)
                    part["on"].append(on)
                    part["f"].append(ks.f[m])
                    part["rate"].append(ks.rate[m])
                    part["amp"].append(a[mi, m] * math.sqrt(w[mi]))
                    part["nm"].append(len(m))
                    part["seg"].append(b)
                    part["row"].append(R + ci)
            R += ks.ncl
        NU = max(rows_nk)
        P = len(part["strike"])
        pad = lambda x, n: torch.cat([x, x[:, -1:].expand(-1, n - x.shape[1])], 1) if x.shape[1] < n else x
        NK = max(x.shape[1] for x in cdb_rows)
        cdb = torch.cat([pad(x, NK) for x in cdb_rows])
        crad = torch.cat([pad(x, NK) for x in crad_rows])
        ND = max(x.shape[1] for x in ldb_rows)
        ldb = torch.cat([pad(x, ND) for x in ldb_rows])
        lrad = torch.cat([pad(x, ND) for x in lrad_rows])
        i0_, i1_, w_ = np.zeros((R, NU), int), np.zeros((R, NU), int), np.zeros((R, NU))
        j0_, j1_, u_, a_ = np.zeros((R, NU), int), np.zeros((R, NU), int), np.zeros((R, NU)), np.zeros((R, NU))
        kt = np.zeros((R, NU))
        for r in range(R):
            n = rows_nk[r]
            U = rows_U[r]
            kt[r, :n], kt[r, n:] = U, U[-1]
            i0, i1 = S_ix[r]
            j0, j1 = L_ix[r]
            u, act = L_w[r]
            for X, x in ((i0_, i0), (i1_, i1), (w_, S_w[r]), (j0_, j0), (j1_, j1), (u_, u), (a_, act)):
                X[r, :n], X[r, n:] = x, x[-1]
        T_ = lambda x, d=F64: torch.as_tensor(np.asarray(x), dtype=d, device=dev)
        ri = torch.arange(R, device=dev)[:, None].expand(-1, NU)
        g = lambda X, I: X[ri, T_(I, torch.int64)]
        W, A_, U_ = T_(w_), T_(a_), T_(u_)
        kdb_r = (1 - W) * g(cdb, i0_) + W * g(cdb, i1_) + A_ * ((1 - U_) * g(ldb, j0_) + U_ * g(ldb, j1_))
        krad_r = (1 - W) * g(crad, i0_) + W * g(crad, i1_) + A_ * ((1 - U_) * g(lrad, j0_) + U_ * g(lrad, j1_))
        row = torch.as_tensor(np.array(part["row"]), device=dev)
        f = np.zeros((P, KM))
        rate = np.ones((P, KM))
        amp = np.zeros((P, KM), complex)
        for i in range(P):
            m = part["nm"][i]
            f[i, :m], f[i, m:] = part["f"][i], part["f"][i][0]
            rate[i, :m], rate[i, m:] = part["rate"][i], part["rate"][i][0]
            amp[i, :m] = part["amp"][i]
        p = dict(are=T_(amp.real), aim=T_(amp.imag), rate=T_(rate), f=T_(f), kdb=kdb_r[row], krad=krad_r[row],
                 on=T_(part["on"]), kt=T_(kt)[row], nm=T_(part["nm"], torch.int64), nk=T_(np.array(rows_nk)[part["row"]], torch.int64),
                 strike=T_(part["strike"], torch.int64), seg=T_(part["seg"], torch.int64))
        if FORM["rise"] > 0 and FORM.get("rise_law"):
            tau_r, n_r = [], []
            for b, c in enumerate(self.clips):
                ks = self.st[c.key]
                kn = torch.as_tensor(ks.fbar / f0_nominal(c.key), dtype=F64, device=dev)
                tq = torch.as_tensor(Q[b]["tau"], dtype=F64, device=dev)
                tau_r.append(tq * (kn / 2.0) ** (-Q[b]["ra"]))
                n_r.append(torch.as_tensor(Q[b]["rn"], dtype=F64, device=dev).expand(ks.ncl))
            p = rise_rows_law(p, torch.cat(tau_r)[row], torch.cat(n_r)[row])
        elif FORM["rise"] > 0:
            if "tap" in Q[0]:
                tau_part = torch.cat([Q[b]["tau"] * torch.exp(Q[b]["tap"]) for b in range(self.B)])    # [R] in the rows' order
                p = rise_rows(p, tau_part[row], FORM["rise"])
            else:
                tau_c = torch.stack([torch.as_tensor(Q[b]["tau"], dtype=F64, device=dev) for b in range(self.B)])
                p = rise_rows(p, tau_c[p["seg"]], FORM["rise"])
        ctx = dict(Q=Q, PK=PK, tf=tf, tt=tt, info=info, nmember=len(info))
        if body:
            p = self._body(p, nums, ctx, NU, dev)
        if IMAGES if images is None else images:
            p = mirrored(p)
        return p, ctx

    def _body(self, p, nums, ctx, NU, dev):
        """The body's modes as one-mode partials: at the strike (the body's onset) and at the key-up's event. FORM body "levels": each mode a strike of
        its own; "pulse": the modes of one event in one strike, with their phases (bph_s, bph_u). FORM rise: the body's rows rise as the partials'."""
        M = self.M
        bf, br = nums.body()                                                         # [M] Hz, 1/s (tensors)
        pulse = FORM["body"] == "pulse"
        ons, amps, segs, taus, nbs = [], [], [], [], []
        info = ctx["info"]
        s0 = int(p["strike"].max()) + 1
        sids = []
        for b, c in enumerate(self.clips):
            q, pk, tf = ctx["Q"][b], ctx["PK"][c.key], ctx["tf"][b]
            t0 = b * SEG / SR
            ons.append(np.full(M, t0 + PRE / SR + tf["bon"]))
            a_s = 10 ** (q["bdb_s"] / 20)
            ons.append(np.full(M, t0 + PRE / SR + tf["up"]))
            a_u = 10 ** ((q["bdb_u"] - pk["gain"] * tf["hx"]) / 20)
            if pulse:
                a_s = torch.polar(a_s.double(), q["bph_s"].double())
                a_u = torch.polar(a_u.double(), q["bph_u"].double())
                sids += [s0 + len(info) - ctx["nmember"]] * M
                info.append((b, -1, 1.0))
                sids += [s0 + len(info) - ctx["nmember"]] * M
                info.append((b, -1, 1.0))
            else:
                for _ in range(2 * M):
                    sids.append(s0 + len(info) - ctx["nmember"])
                    info.append((b, -1, 1.0))
            amps += [a_s, a_u]
            segs += [b] * (2 * M)
            if FORM["rise"] > 0:
                tq = q["tau"] if torch.is_tensor(q["tau"]) else torch.tensor(float(q["tau"]), dtype=F64, device=dev)
                if FORM.get("rise_law"):                                              # the strike's rows: the body's own rise (body_rise) or the note's
                    ts, ns_ = (q["btau"], q["bn"]) if FORM.get("body_rise") else (tq, q["rn"])
                    taus.append(torch.cat([torch.as_tensor(ts, dtype=F64, device=dev).expand(M), tq.expand(M)]))
                    nbs.append(torch.cat([torch.as_tensor(ns_, dtype=F64, device=dev).expand(M), torch.as_tensor(q["rn"], dtype=F64, device=dev).expand(M)]))
                else:
                    taus.append(torch.cat([tq * torch.exp(q["tab"]), tq.expand(M)]) if "tab" in q else tq.expand(2 * M))
        n = 2 * M * self.B
        on = torch.as_tensor(np.concatenate(ons), dtype=F64, device=dev)
        a = torch.cat(amps)
        zero = lambda w: torch.zeros(n, w, dtype=F64, device=dev)
        if torch.is_complex(a):
            are = torch.cat([a.real.double()[:, None], zero(KM - 1)], 1)
            aim = torch.cat([a.imag.double()[:, None], zero(KM - 1)], 1)
        else:
            are, aim = torch.cat([a.double()[:, None], zero(KM - 1)], 1), zero(KM)
        fq = bf.double()[None].expand(2 * self.B, -1).reshape(-1)[:, None].expand(-1, KM)
        rt = br.double()[None].expand(2 * self.B, -1).reshape(-1)[:, None].expand(-1, KM)
        kdb, kt, nk = zero(NU), zero(NU), torch.ones(n, dtype=torch.int64, device=dev)
        if BODY_KT is not None and "bc" in ctx["Q"][0]:
            nb_ = len(BODY_KT)
            assert nb_ <= NU
            kt = torch.as_tensor(np.concatenate([BODY_KT, np.full(NU - nb_, BODY_KT[-1])]), dtype=F64, device=dev)[None].expand(n, -1).clone()
            rows = []
            for b in range(self.B):
                c_ = ctx["Q"][b]["bc"]
                rows += [torch.cat([c_, c_[-1:].expand(NU - nb_)])[None].expand(M, -1), torch.zeros(M, NU, dtype=F64, device=dev)]
            kdb = torch.cat(rows)
            nk = torch.cat([torch.cat([torch.full((M,), nb_, device=dev), torch.ones(M, device=dev)]) for _ in range(self.B)]).long()
        pb = dict(are=are, aim=aim, rate=rt, f=fq, kdb=kdb, krad=zero(NU), on=on, kt=kt,
                  nm=torch.ones(n, dtype=torch.int64, device=dev), nk=nk,
                  strike=torch.as_tensor(sids, device=dev), seg=torch.as_tensor(segs, device=dev))
        if FORM["rise"] > 0 and FORM.get("rise_law"):
            pb = rise_rows_law(pb, torch.cat(taus), torch.cat(nbs))
        elif FORM["rise"] > 0:
            pb = rise_rows(pb, torch.cat(taus), FORM["rise"])
        if "par" in p or "par" in pb:                                                  # rows numbered on: the body's after the partials'
            P0 = p["are"].shape[0]
            p = dict(p, par=p.get("par", torch.arange(P0, device=p["are"].device)))
            pb = dict(pb, par=pb.get("par", torch.arange(pb["are"].shape[0], device=pb["are"].device)) + P0)
        return {k: torch.cat([p[k], pb[k].to(p[k].dtype)]) for k in p}


# ---------------------------------------------------------------- the model's levels and the cost

def model_levels(G, batch, nums, shift=None, grad=True, parts=None, qs=None, noise=True, body=True, images=None):
    """([B, n] the expected levels (no floor) of the batch's slots: the evaluator's (partials and body) plus the noise, ctx). parts: a dict to put the
    two apart in ("eval", "noise")."""
    p, ctx = batch.build(nums, shift, qs=qs, body=body, images=images)
    gr, evl, idx = G.long(batch.B)
    det = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in p.items()}
    if grad:
        Elong = evl.levels_grad(p, evl.plan(det))
    else:
        with torch.no_grad():
            Elong = evl.levels(det, evl.plan(det)).float()
    E = Elong[idx].double()                                                         # [B, n]
    Nz = noise_batch(G, batch, ctx, grad) if noise else torch.zeros_like(E)
    if parts is not None:
        parts["eval"], parts["noise"] = E.detach(), Nz.detach()
    return E + Nz, ctx


def noise_levels_spread_batch(G, t_ev, var, knots):
    """[B, n] noise_levels_spread for B events at once: t_ev [B] floats (s), var [B, NB, nk inner] (a tensor with its graph)."""
    B = len(t_ev)
    out = torch.zeros(B, G.n, dtype=F64, device=G.dev)
    sb = band_sd()
    te = torch.as_tensor(np.asarray(t_ev, float), dtype=F64, device=G.dev)[:, None]
    var = var.to(F64)
    bc = _band_cells(G)
    if THIN_MASK is not None:                                                        # the band's cells under the thinning's mask, cached by its key
        if THIN_KEY not in _THIN_ROWS:
            _THIN_ROWS[THIN_KEY] = [r[THIN_MASK[r]] for r in bc]
        bc = _THIN_ROWS[THIN_KEY]
    for b, rows in enumerate(bc):
        if len(rows) == 0 or NOISE_EDGES[b + 1] <= FORM.get("noise_lo", 0.0):
            continue
        with torch.no_grad():
            t = G.t_t[rows][None] - te                                              # [B, r]
            s_ = torch.sqrt(G.sm[G.fi_t[rows]] ** 2 + float(sb[b]) ** 2)[None].expand(B, -1)
            live = (t > float(knots[0]) - 6 * s_) & (t < float(knots[-1]) + 6 * s_)
            ix = torch.nonzero(live)
            if len(ix) == 0:
                continue
            H = hat_basis(t[ix[:, 0], ix[:, 1]], s_[ix[:, 0], ix[:, 1]], knots)    # [L, nk]
            cb = G.cband[G.fi_t[rows[ix[:, 1]]], b]
        val = (H * var[ix[:, 0], b]).sum(1) * cb
        out = out.index_put((ix[:, 0], rows[ix[:, 1]]), val, accumulate=True)
    return out


def noise_unit_knots(G, t_ev, b, knots):
    """[nk inner, n] each inner knot's unit level in band b (the band's variance 1 at that knot alone, 0 at the others; FORM spread's smoothing,
    no tie): noise_levels_spread_batch's terms for one event at t_ev (s), every knot at once (the start procedure's per-knot read)."""
    rows = _band_cells(G)[b]
    nk = len(knots) - 2
    out = torch.zeros(nk, G.n, dtype=F64, device=G.dev)
    if len(rows) == 0:
        return out
    sb = band_sd()
    with torch.no_grad():
        t = G.t_t[rows] - float(t_ev)
        s_ = torch.sqrt(G.sm[G.fi_t[rows]] ** 2 + float(sb[b]) ** 2)
        live = (t > float(knots[0]) - 6 * s_) & (t < float(knots[-1]) + 6 * s_)
        r = rows[live]
        H = hat_basis(t[live], s_[live], knots) * G.cband[G.fi_t[r], b][:, None]          # [L, nk]
        out[:, r] = H.T
    return out


def tie_knots(var, knots):
    """var [.., NB, nk inner] (variances, not dB) with FORM tie: per band the inner knots earlier than tie x band_sd replaced by the straight line from 0
    at knots[0] to the band's first free knot (the gradient goes to that knot)."""
    if FORM.get("tie", 0.0) <= 0:
        return var
    inner = np.asarray(knots[1:-1], float)
    sb = band_sd()
    out = []
    for b in range(var.shape[-2]):
        lim = FORM["tie"] * sb[b]
        free = np.nonzero(inner >= lim)[0]
        j0 = int(free[0]) if len(free) else len(inner) - 1
        if j0 == 0:
            out.append(var[..., b, :])
            continue
        frac = torch.as_tensor((inner[:j0] - knots[0]) / (inner[j0] - knots[0]), dtype=var.dtype, device=var.device)
        out.append(torch.cat([var[..., b, j0:j0 + 1] * frac, var[..., b, j0:]], -1))
    return torch.stack(out, -2)


def noise_batch(G, batch, ctx, grad=True):
    if FORM.get("spread"):
        with (torch.enable_grad() if grad else torch.no_grad()):
            fl = floor_var(G.floor_db)
            Q, PK, TF = ctx["Q"], ctx["PK"], ctx["tf"]
            cl = batch.clips
            vs = tie_knots(torch.stack([fl * 10 ** (Q[b]["ns"] / 10) for b in range(len(cl))]), NOISE_KS)
            vu = torch.stack([fl * 10 ** ((Q[b]["nu"] - PK[c.key]["gain"] * TF[b]["hx"]) / 10) for b, c in enumerate(cl)])
            ts = [PRE / SR + TF[b]["ham"] + TF[b]["nd"] for b in range(len(cl))]
            tu = [PRE / SR + TF[b]["up"] for b in range(len(cl))]
            return noise_levels_spread_batch(G, ts, vs, NOISE_KS) + noise_levels_spread_batch(G, tu, vu, NOISE_KU)
    out = []
    with (torch.enable_grad() if grad else torch.no_grad()):
        for b, c in enumerate(batch.clips):
            q, pk, tf = ctx["Q"][b], ctx["PK"][c.key], ctx["tf"][b]
            vs = floor_var(G.floor_db) * 10 ** (q["ns"] / 10)
            vu = floor_var(G.floor_db) * 10 ** ((q["nu"] - pk["gain"] * tf["hx"]) / 10)
            t_s = PRE / SR + tf["ham"] + tf["nd"]                  # the strike noise's delay by differences, as the other times (no graph through its shape)
            out.append(noise_levels(G, t_s, vs, NOISE_KS) + noise_levels(G, PRE / SR + tf["up"], vu, NOISE_KU))
    return torch.stack(out)


LOGSQK_CAL = "runs/spec_gen/logsqk_cal/kf_P{P}.npz"     # logsqk's calibration (scratch/spec_gen/r5/cal_bias.py; its log beside it)
_KF = {}


def logsqk_kf(P, dev):
    """[nf] logsqk's factor per filter of the grid: the measured mean log of a patch of pure floor noise over psi(W) - log W (the exponential
    assumption); loaded once."""
    key = (P, str(dev))
    if key not in _KF:
        z = np.load(LOGSQK_CAL.format(P=P))
        assert int(z["P"]) == P
        _KF[key] = torch.as_tensor(z["kf"], dtype=F64, device=dev)
    return _KF[key]


def pooled_cost(A, E, w, fi, ci, kind="logsq", P=16, S=None):
    """A test of the cost's two sides (off by default, nothing uses it unless asked; 2026-12-14, the owner: "A proper loss / training loop that
    doesn't cover up misses with loudness is a precondition"). Patches: P consecutive cells of one filter (fi [n], ci [n] the cell's number in its
    filter); r = sum w A / sum w E over a patch (pooled: a cell near zero cannot blow it up); per patch W x
      "sym"   (r + 1/r) / 2 - 1         (over charged as under);
      "logsq" (log r)^2 / 2             (quadratic in dB on both sides);
      "revis" q - log q - 1, q = 1 / r  (the IS cost with the model and the take exchanged);
      "logsqc" (log r - s (psi(W) - log W))^2 / 2: logsq with the known bias of the log of a mean of W noise-like readings taken out, s the patch's
              noise-like share (S [B, n]: the noise and the floor over the total; W the patch's summed weight, at least 1). Known answers:
              scratch/spec_gen/cost_table4.py (the start comes back from 5 ms late and early at P 4, not at P 16);
      "logsqk" logsqc with the bias calibrated: s k_f (psi(W) - log W), k_f per filter measured on pure floor noise through the Engine (logsqk_kf;
              2026-12-14 night: on pure floor a patch's mean log is -0.15..-0.18 where the exponential assumption gives -0.19..-0.20, so logsqc's
              optimum sat at E x 1.01-1.04 and the strike noise's late knots filled it: a hiss 10-14 dB under the cost's floor).
    All have the IS cost's curvature at r = 1. Known answers: scratch/spec_gen/cost_table.py (runs/spec_gen/f_fix/log.txt, step 3). A [B, n] or [B, T, n]
    (takes), E [B, n], w [B, n]; returns [B]."""
    pid = fi * 100000 + ci // P
    u, inv = torch.unique(pid, return_inverse=True)
    if A.dim() == 2:
        A = A[:, None]
    out = []
    for b in range(E.shape[0]):
        tot = 0.0
        Wp = torch.zeros(len(u), dtype=torch.float64, device=E.device).index_add(0, inv, w[b].double())
        Ep = torch.zeros_like(Wp).index_add(0, inv, (w[b] * E[b]).double())
        ok = Wp > 0
        if kind in ("logsqc", "logsqk"):
            Sp = torch.zeros_like(Wp).index_add(0, inv, (w[b] * S[b]).double().detach())[ok] / Wp[ok]
            Wc = torch.clamp(Wp[ok], min=1.0)
            bias = Sp * (torch.special.digamma(Wc) - torch.log(Wc))
            if kind == "logsqk":
                bias = bias * logsqk_kf(P, E.device)[(u[ok] // 100000).long()]
        for t in range(A.shape[1]):
            Ap = torch.zeros_like(Wp).index_add(0, inv, (w[b] * A[b, t]).double())
            r = Ap[ok] / Ep[ok]
            if kind == "sym":
                c = (r + 1 / r) / 2 - 1
            elif kind == "logsq":
                c = torch.log(r) ** 2 / 2
            elif kind in ("logsqc", "logsqk"):
                c = (torch.log(r) - bias) ** 2 / 2
            else:
                q = 1 / r
                c = q - torch.log(q) - 1
            tot = tot + (Wp[ok] * c).sum()
        out.append(tot)
    return torch.stack(out)


def sym_cost(A, E, w, fi, ci, P=4):
    return pooled_cost(A, E, w, fi, ci, "sym", P)


def is_cost(A, E, w):
    """sum w (r - log r - 1), r = A / E, per row: A [B, T, n] (takes) or [B, n], E [B, n], w [B, n]."""
    if A.dim() == 3:
        r = A.double() / E[:, None]
        return (w[:, None].double() * (r - torch.log(r) - 1)).sum((1, 2))
    r = A.double() / E
    return (w.double() * (r - torch.log(r) - 1)).sum(1)


# ---------------------------------------------------------------- the drawer

def strike_waves(p, ctx, B, T=SEG, dev=None, only=None):
    """{strike id: complex128 [T] tensor}: every strike's analytic waveform on its own slot's time line (the members at their weighted amplitudes
    sqrt(w) a, as the sources hold them; the body's modes as they are). only: the strike ids wanted (None: all)."""
    dev = dev or p["are"].device
    info = ctx["info"]
    on, seg, strike = (p[k].detach().cpu().numpy() for k in ("on", "seg", "strike"))
    kt, kdb, krad, nk = (p[k].detach().cpu().numpy() for k in ("kt", "kdb", "krad", "nk"))
    amp = (p["are"] + 1j * p["aim"]).detach().cpu().numpy()
    f, rate, nm = p["f"].detach().cpu().numpy(), p["rate"].detach().cpu().numpy(), p["nm"].cpu().numpy()
    tt = torch.arange(T, device=dev, dtype=F64) / SR
    out = {}
    for i in range(len(on)):
        s = int(strike[i])
        if only is not None and s not in only:
            continue
        b = int(seg[i])
        tau = tt - (on[i] - b * SEG / SR)
        ok = tau >= 0
        n = int(nk[i])
        K = torch.as_tensor(kt[i, :n], device=dev)
        tz = tau.clamp(min=0).contiguous()
        j = torch.clamp(torch.searchsorted(K, tz, right=True) - 1, 0, n - 1)
        j1 = torch.clamp(j + 1, max=n - 1)
        d = (K[j1] - K[j]).clamp(min=1e-300)
        u = torch.where(j1 > j, ((tz - K[j]) / d).clamp(0, 1), torch.zeros_like(tau))
        kl = torch.as_tensor(kdb[i, :n] * LN, device=dev)
        kr = torch.as_tensor(krad[i, :n], device=dev)
        g = torch.exp(torch.complex(kl[j] + u * (kl[j1] - kl[j]), kr[j] + u * (kr[j1] - kr[j])))
        x = torch.zeros(T, dtype=torch.complex128, device=dev)
        for q in range(int(nm[i])):
            x += complex(amp[i, q]) * torch.exp(complex(-rate[i, q], 2 * np.pi * f[i, q]) * tz)
        w = torch.where(ok, g * x, torch.zeros_like(x))
        out[s] = out[s] + w if s in out else w
    return out


def draw(batch, nums, G, rng, T=SEG, members="draw", floor_db=None, body=True, noise=True, partials=True, dev=None, cut="smooth", frozen=None):
    """[B, T] float64 audio of the batch's clips from the same numbers (each clip on its own time line, the note-on at PRE): one member per strike
    drawn by its weight (members "draw") or member `members`, at a random common phase; the body's modes at random phases; the noise drawn at the
    surfaces' variance (white noise times the variance's square root per sample, then cut to its band); the floor white at floor_db (None: none)."""
    dev = dev or nums.dev
    with torch.no_grad():
        p, ctx = batch.build(nums, body=body, images=False)        # the images are the expectation's, not the sound's
    info = ctx["info"]
    chosen = {}
    for b in range(batch.B):
        ws = [(s, w) for s, (bb, mi, w) in enumerate(info) if bb == b and mi >= 0]
        if not ws:
            continue
        wv = np.array([w for _, w in ws])
        i = rng.choice(len(ws), p=wv / wv.sum()) if members == "draw" else int(members)
        chosen[b] = ws[i][0]
    want = set(chosen.values()) if partials else set()
    if body:
        want |= {s for s, (bb, mi, w) in enumerate(info) if mi < 0}
    X = strike_waves(p, ctx, batch.B, T, dev, only=want)
    acc = torch.zeros(batch.B, T, dtype=torch.complex128, device=dev)
    for s, x in X.items():
        b, mi, w = info[s]
        acc[b] += x * complex(np.exp(2j * np.pi * rng.random())) / (math.sqrt(w) if mi >= 0 else 1.0)
    out = acc.real.cpu().numpy()
    if noise:
        for b, c in enumerate(batch.clips):
            q, pk, tf = ctx["Q"][b], ctx["PK"][c.key], ctx["tf"][b]
            vs = tie_knots(floor_var(G.floor_db) * 10 ** (q["ns"].detach() / 10), NOISE_KS).cpu().numpy()
            vu = floor_var(G.floor_db) * 10 ** ((q["nu"] - pk["gain"] * tf["hx"]).detach().cpu().numpy() / 10)
            rs = np.random.default_rng([frozen, c.key]) if frozen is not None else rng     # frozen: the same strike noise waveform every strike of a key
            out[b] += draw_noise(vs, NOISE_KS, PRE / SR + tf["ham"] + tf["nd"], T, rs, cut) + draw_noise(vu, NOISE_KU, PRE / SR + tf["up"], T, rng, cut)
    if floor_db is not None:
        out += rng.standard_normal(out.shape) * 10 ** (floor_db / 20)
    return out


def band_gains(fr):
    """[NB, len(fr)] each noise band's amplitude response at the frequencies fr (Hz): smooth in log frequency, rising from the band below's centre to the
    band's own centre and falling to the next band's centre (sin and cos of a smoothstep, so the squares sum to 1 from the lowest centre's neighbour to
    Nyquist); the top band flat from its centre to Nyquist. A band's spread in time is then about the inverse of its own width, not the 1/t tails of a
    brick-wall cut (2026-12-14: the brick-wall cut put the strike noise 100s of ms before the note-on in the listening set)."""
    e = NOISE_EDGES
    c = np.sqrt(e[:-1] * e[1:])
    c[-1] = e[-2] * (e[-2] / e[-3]) ** 0.5                     # the top band's centre as its neighbours' spacing gives (its upper edge is Nyquist)
    lc = np.log2(c)
    step = lc[1] - lc[0]
    lo = np.concatenate([[lc[0] - step], lc[:-1]])
    hi = np.concatenate([lc[1:], [np.inf]])
    lf = np.log2(np.maximum(fr, 1e-3))[None, :]
    sstep = lambda u: u * u * (3 - 2 * u)
    up = np.clip((lf - lo[:, None]) / (lc - lo)[:, None], 0, 1)
    dn = np.clip((lf - lc[:, None]) / np.where(np.isfinite(hi), hi - lc, 1.0)[:, None], 0, 1)
    dn[-1] = 0.0
    g = np.where(lf < lc[:, None], np.sin(0.5 * np.pi * sstep(up)), np.cos(0.5 * np.pi * sstep(dn)))
    return g


def draw_noise(var, knots, t_ev, T, rng, cut="smooth"):
    """[T] band noise: per band white noise times the square root of its variance (straight between the knots, 0 at the outer two), cut to the band:
    cut "smooth" by band_gains (the default since 2026-12-14), "brick" the brick-wall FFT cut the first listening set (samples/gen_notes) was drawn with."""
    t = np.arange(T) / SR - t_ev
    full = np.concatenate([np.zeros((var.shape[0], 1)), var, np.zeros((var.shape[0], 1))], 1)
    n = 1 << int(math.ceil(math.log2(T + (1 << 16))))         # room for the bands' spread at both ends (no wrap into the clip)
    fr = np.fft.rfftfreq(n, 1 / SR)
    out = np.zeros(T)
    live = (t > knots[0]) & (t < knots[-1])
    if not live.any():
        return out
    gains = band_gains(fr) if cut == "smooth" else None
    for bnd in range(var.shape[0]):
        if full[bnd].max() <= 0 or NOISE_EDGES[bnd + 1] <= FORM.get("noise_lo", 0.0):
            continue
        v = np.interp(t, knots, full[bnd], left=0.0, right=0.0)
        x = rng.standard_normal(T) * np.sqrt(v)
        X = sfft.rfft(x, n, workers=-1)
        if cut == "smooth":
            X *= gains[bnd]
        else:
            X[(fr < NOISE_EDGES[bnd]) | (fr >= NOISE_EDGES[bnd + 1])] = 0
        out += sfft.irfft(X, n, workers=-1)[:T]
    return out


# ---------------------------------------------------------------- the numbers: free (part C)

OFF_SLIDE0, OFF_GAIN0 = sm.OFF_SLIDE, sm.OFF_GAIN      # their start (read on keys 92 and 100), each key's own from there


def rise_knots():
    """s: today's 1 ms raised-cosine rise sampled every 1/12 ms, then 2, 4, .. 512 ms (the known answer: the generated model as today's)."""
    return np.concatenate([np.arange(13) / 12e3, np.array([2, 4, 8, 16, 32, 64, 128, 256, 512]) / 1e3])


def rise_db(kt):
    x = np.clip(kt / 1e-3, 0, 1)
    return np.maximum(20 * np.log10(np.maximum(0.5 * (1 - np.cos(np.pi * x)), 1e-6)), -100.0)


class Free(torch.nn.Module):
    """Free numbers per key and table velocity of FV (between them straight in velocity, held outside), per key, and the body's modes (shared)."""

    def __init__(self, statics, body_f, body_rate, dev, body_db=-80.0, noise_db=-20.0, law=True):
        super().__init__()
        self.dev, self.st, self.M = dev, statics, len(body_f)
        nv = len(FV)
        P = lambda x: torch.nn.Parameter(torch.as_tensor(np.asarray(x, float), dtype=F64, device=dev))
        self.p = torch.nn.ParameterDict()
        for k, ks in statics.items():
            K = str(k)
            self.p["ham" + K] = P([ks.ham0(v) for v in FV])
            NK = ks.kt.shape[1]
            init = np.zeros((ks.ncl, nv, NK))
            if ks.scheme == "rise":
                init += rise_db(ks.kt)[:, None, :]
            self.p["cdb" + K] = P(init)
            self.p["crad" + K] = P(np.zeros((ks.ncl, nv, 1 if FORM["phase"] == "const" else NK)))
            self.p["bon" + K] = P([ks.ham0(v) - (0.002 if FORM["early"] else 0.0) for v in FV])
            if FORM["rise"] > 0:
                self.p["tau" + K] = P(np.zeros(nv))                                  # log(tau / TAU0)
                if FORM.get("rise_law"):
                    self.p["rn" + K] = P(np.full(nv, math.log(2.0)))                 # log n
                    self.p["ra" + K] = P(np.full(nv, 0.5))                           # a: tau_k = tau (k / 2)^-a
                    if FORM.get("body_rise"):
                        self.p["bt" + K] = P(np.full(nv, math.log(4.0)))             # log(tau_b / TAU0)
                        self.p["bn" + K] = P(np.full(nv, math.log(2.0)))             # log n_b
                if FORM.get("rise_each"):
                    self.p["tap" + K] = P(np.zeros((ks.ncl, nv)))                    # log factor per partial
                    self.p["tab" + K] = P(np.zeros((nv, self.M)))                    # log factor per body mode (the strike's)
            if not FORM["early"]:
                self.p["dn" + K] = P(np.zeros(nv))                                   # ms
            if FORM.get("body_tie"):                                          # the strike body tied over velocity: [M] a key, gain and tilt a velocity
                assert FORM["body"] == "pulse", "body_tie needs body pulse"
                self.p["bk" + K] = P(np.full(self.M, body_db))
                self.p["bkp" + K] = P(np.zeros(self.M))
                self.p["bg" + K] = P(np.zeros(nv))
                self.p["btl" + K] = P(np.zeros(nv))
                self.p["bpu" + K] = P(np.zeros((nv, self.M)))
            elif FORM["body"] == "pulse":
                self.p["bps" + K] = P(np.zeros((nv, self.M)))
                self.p["bpu" + K] = P(np.zeros((nv, self.M)))
            if not FORM.get("body_tie"):
                self.p["bs" + K] = P(np.full((nv, self.M), body_db))
            self.p["bu" + K] = P(np.full((nv, self.M), body_db))
            self.p["ns" + K] = P(np.full((nv, NB, NKS), noise_db))
            self.p["nu" + K] = P(np.full((nv, NB, NKU), noise_db))
            if BODY_KT is not None:
                self.p["bc" + K] = P(np.zeros((nv, len(BODY_KT))))
            self.p["ud" + K] = P(0.0)
            self.p["sl" + K] = P(OFF_SLIDE0)
            self.p["gn" + K] = P(OFF_GAIN0)
            if ks.has_law and law:
                db, rad = ks.law0()
                self.p["ldb" + K] = P(db)
                self.p["lrad" + K] = P(rad)
        self.p["bf"] = P(body_f)
        self.p["blr"] = P(np.log(body_rate))
        self.register_buffer("vref", torch.as_tensor([0.0 if v == 100 else 1.0 for v in FV], dtype=F64, device=dev), persistent=False)   # body_tie: 0 at v100
        if FORM["body"] == "pulse":                                             # the body's phases start at fixed random values (seed 5)
            self.register_buffer("bph0", torch.as_tensor(np.random.default_rng(5).uniform(0, 2 * np.pi, 2 * self.M), dtype=F64, device=dev))

    def at(self, k, v):
        K = str(k)
        w = vel_weights(v)
        mix = lambda X, ax: sum(q * X.select(ax, j) for j, q in w)
        out = dict(ham=mix(self.p["ham" + K], 0), cdb=mix(self.p["cdb" + K], 1), crad=mix(self.p["crad" + K], 1), bon=mix(self.p["bon" + K], 0),
                   bdb_u=mix(self.p["bu" + K], 0), ns=mix(self.p["ns" + K], 0), nu=mix(self.p["nu" + K], 0))
        if "bk" + K in self.p:                                                   # body_tie: the key's levels + the velocity's gain and tilt
            g = mix(self.p["bg" + K] * self.vref, 0)
            tl = mix(self.p["btl" + K] * self.vref, 0)
            if FORM.get("tie_shape", "oct") == "f2":
                out["bdb_s"] = self.p["bk" + K] + g - tl * (self.p["bf"] / 1000.0) ** 2
            else:
                out["bdb_s"] = self.p["bk" + K] + g + tl * torch.log2(self.p["bf"] / TILT_F0)
            out["bph_s"] = self.bph0[:self.M] + self.p["bkp" + K]
            out["bph_u"] = self.bph0[self.M:] + mix(self.p["bpu" + K], 0)
        else:
            out["bdb_s"] = mix(self.p["bs" + K], 0)
        if out["crad"].shape[1] == 1:
            out["crad"] = out["crad"].expand(-1, out["cdb"].shape[1])
        if "bc" + K in self.p:
            out["bc"] = mix(self.p["bc" + K], 0)
        if "tau" + K in self.p:
            out["tau"] = TAU0 * torch.exp(mix(self.p["tau" + K], 0))
        if "rn" + K in self.p:
            out["rn"] = torch.exp(mix(self.p["rn" + K], 0))
            out["ra"] = mix(self.p["ra" + K], 0)
        if "bt" + K in self.p:
            out["btau"] = TAU0 * torch.exp(mix(self.p["bt" + K], 0))
            out["bn"] = torch.exp(mix(self.p["bn" + K], 0))
        if "tap" + K in self.p:
            out["tap"] = mix(self.p["tap" + K], 1)
            out["tab"] = mix(self.p["tab" + K], 0)
        if "dn" + K in self.p:
            out["dn"] = 1e-3 * mix(self.p["dn" + K], 0)
        if "bps" + K in self.p:
            out["bph_s"] = self.bph0[:self.M] + mix(self.p["bps" + K], 0)
            out["bph_u"] = self.bph0[self.M:] + mix(self.p["bpu" + K], 0)
        return out

    def key(self, k):
        K = str(k)
        out = dict(updelay=self.p["ud" + K], slide=self.p["sl" + K], gain=self.p["gn" + K])
        if "ldb" + K in self.p:
            out.update(law_db=self.p["ldb" + K], law_rad=self.p["lrad" + K])
        return out

    def body(self):
        return self.p["bf"], body_rate(self.p["bf"], self.p["blr"])


# ---------------------------------------------------------------- the numbers: one network (part D)

def vel_feats(v):
    x = np.asarray(v, float) / 127.0
    return np.stack([x, x * x, np.log(x)], -1)


class Net(torch.nn.Module):
    """One network for every key (part D): a learnt vector per key (KDIM numbers) and per (key, partial) (PDIM), so that neighbouring keys need not
    sound alike (the owner: "We should definitely allow the network to learn non smooth transitions"). Heads:
      curve: (key vector, partial vector, the partial's number and frequency, the velocity) -> the knots' dB and turn;
      strike: (key vector, velocity) -> the hammer's time (ms from the scaffold's modes' time), the body's onset (ms from the hammer), the body's
              levels at the strike and the key-up, the noise's levels (strike and key-up, every band and knot);
      key: (key vector) -> the key-up's delay, slide and gain.
    The damper's law stays a table per key (numbers, as in part C); the body's frequencies and rates are shared numbers. Every head's last layer
    starts at zero, so the network starts where part C's free numbers start. No output is bounded."""

    def __init__(self, statics, body_f, body_rate, dev, kdim=16, pdim=4, hidden=96):
        super().__init__()
        self.dev, self.st, self.M = dev, statics, len(body_f)
        keys = sorted(statics)
        self.kix = {k: i for i, k in enumerate(keys)}
        self.NK = max(ks.kt.shape[1] for ks in statics.values())
        g = torch.Generator().manual_seed(0)
        self.ek = torch.nn.Parameter((0.1 * torch.randn(len(keys), kdim, generator=g)).to(dev))
        self.poff = {}
        n = 0
        for k in keys:
            self.poff[k] = n
            n += statics[k].ncl
        self.up = torch.nn.Parameter((0.1 * torch.randn(n, pdim, generator=g)).to(dev))

        def mlp(i, o):
            m = torch.nn.Sequential(torch.nn.Linear(i, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, o)).to(dev)
            torch.nn.init.zeros_(m[-1].weight)
            torch.nn.init.zeros_(m[-1].bias)
            return m
        self.form = dict(FORM)
        if self.form.get("rise_law") or self.form.get("body_rise") or self.form.get("body_tie"):
            raise NotImplementedError("rise_law / body_rise / body_tie: the network's outputs for them are not built yet (Free numbers only)")
        self.NKc = self.NK + 1 if self.form["phase"] == "const" else 2 * self.NK
        self.curve = mlp(kdim + pdim + 2 + 3, self.NKc)
        self.nbc = len(BODY_KT) if BODY_KT is not None else 0
        self.e0 = 2 + 2 * self.M + NB * (NKS + NKU) + self.nbc                      # the new form's outputs after the old ones
        self.nx = (1 if self.form["rise"] > 0 else 0) + (0 if self.form["early"] else 1) + (2 * self.M if self.form["body"] == "pulse" else 0)
        self.nkv = self.e0 + self.nx
        self.strike = mlp(kdim + 3, self.nkv)
        self.keyh = mlp(kdim, 3)
        if self.form["body"] == "pulse":
            self.register_buffer("bph0", torch.as_tensor(np.random.default_rng(5).uniform(0, 2 * np.pi, 2 * self.M), dtype=F64, device=dev))
        self.p = torch.nn.ParameterDict()
        self.r = torch.nn.ParameterDict()                                         # B7: the tables per key beside the network (FORM resid)
        if self.form["resid"]:
            for k, ks in statics.items():
                self.r["s" + str(k)] = torch.nn.Parameter(torch.zeros(len(FV), self.nkv, dtype=F64, device=dev))
                self.r["c" + str(k)] = torch.nn.Parameter(torch.zeros(ks.ncl, len(FV), self.NKc, dtype=F64, device=dev))
                self.r["k" + str(k)] = torch.nn.Parameter(torch.zeros(3, dtype=F64, device=dev))
        for k, ks in statics.items():
            if ks.has_law:
                db, rad = ks.law0()
                self.p["ldb" + str(k)] = torch.nn.Parameter(torch.as_tensor(db, dtype=F64, device=dev))
                self.p["lrad" + str(k)] = torch.nn.Parameter(torch.as_tensor(rad, dtype=F64, device=dev))
        self.bf = torch.nn.Parameter(torch.as_tensor(np.asarray(body_f, float), dtype=F64, device=dev))
        self.blr = torch.nn.Parameter(torch.as_tensor(np.log(np.asarray(body_rate, float)), dtype=F64, device=dev))
        self.cache = {}
        self.pfeat = {}
        for k, ks in statics.items():
            self.pfeat[k] = torch.as_tensor(np.stack([np.log2(np.arange(ks.ncl) + 1.0) / 5, np.log2(ks.fbar / 440.0) / 4], 1), dtype=F32, device=dev)

    def begin(self, pairs):
        """Every (key, velocity) of a batch through the network at once; at() then reads from here."""
        self.cache = {}
        pairs = sorted(set((int(k), float(v)) for k, v in pairs))
        ki = torch.as_tensor([self.kix[k] for k, _ in pairs], device=self.dev)
        vf = torch.as_tensor(vel_feats([v for _, v in pairs]), dtype=F32, device=self.dev)
        e = self.ek[ki]
        o = self.strike(torch.cat([e, vf], 1)).double()
        if self.form["resid"]:
            mixv = lambda X, v, ax: sum(q * X.select(ax, j) for j, q in vel_weights(v))
            o = o + torch.stack([mixv(self.r["s" + str(k)], v, 0) for k, v in pairs])
        rows, idx = [], []
        for i, (k, v) in enumerate(pairs):
            ks = self.st[k]
            n = ks.ncl
            rows.append(torch.cat([e[i:i + 1].expand(n, -1), self.up[self.poff[k]:self.poff[k] + n], self.pfeat[k], vf[i:i + 1].expand(n, -1)], 1))
            idx.append(n)
        cv = self.curve(torch.cat(rows)).double()
        if self.form["resid"]:
            cv = cv + torch.cat([mixv(self.r["c" + str(k)], v, 1) for k, v in pairs])
        cs = 0
        self.rows_out = cv
        for i, (k, v) in enumerate(pairs):
            ks = self.st[k]
            n = idx[i]
            c = cv[cs:cs + n]
            cs += n
            q = o[i]
            M = self.M
            ham = torch.as_tensor(ks.ham0(v), dtype=F64, device=self.dev) + 1e-3 * q[0]
            n0 = -20.0 if self.form["early"] else NOISE_START       # dB re the floor's variance where the head reads 0
            nkk = ks.kt.shape[1]
            crad = c[:, self.NK:self.NK + 1].expand(-1, nkk) if self.form["phase"] == "const" else c[:, self.NK:self.NK + nkk]
            self.cache[(k, v)] = dict(ham=ham, bon=ham + 1e-3 * (q[1] - (2.0 if self.form["early"] else 0.0)), cdb=10.0 * c[:, :nkk], crad=crad,
                                      bdb_s=-80.0 + 10.0 * q[2:2 + M], bdb_u=-80.0 + 10.0 * q[2 + M:2 + 2 * M],
                                      ns=n0 + 10.0 * q[2 + 2 * M:2 + 2 * M + NB * NKS].reshape(NB, NKS),
                                      nu=n0 + 10.0 * q[2 + 2 * M + NB * NKS:2 + 2 * M + NB * (NKS + NKU)].reshape(NB, NKU))
            if self.nbc:
                self.cache[(k, v)]["bc"] = 10.0 * q[2 + 2 * M + NB * (NKS + NKU):self.e0]
            j = self.e0
            if self.form["rise"] > 0:
                self.cache[(k, v)]["tau"] = TAU0 * torch.exp(q[j])
                j += 1
            if not self.form["early"]:
                self.cache[(k, v)]["dn"] = 1e-3 * q[j]
                j += 1
            if self.form["body"] == "pulse":
                self.cache[(k, v)]["bph_s"] = self.bph0[:M] + q[j:j + M]
                self.cache[(k, v)]["bph_u"] = self.bph0[M:] + q[j + M:j + 2 * M]
        ks_ = sorted(set(k for k, _ in pairs))
        kh = self.keyh(self.ek[torch.as_tensor([self.kix[k] for k in ks_], device=self.dev)]).double()
        if self.form["resid"]:
            kh = kh + torch.stack([self.r["k" + str(k)] for k in ks_])
        self.kcache = {k: kh[i] for i, k in enumerate(ks_)}
        if getattr(self, "free", None) is not None:                                       # the music moves the network (free_net): one gain on everything a strike makes, the times as they were
            self._freed(pairs, ks_, vf, ki)

    def free_net(self):
        """For another piano's music: every key's vector, the three heads' last layers, the body's modes and one overall gain (dB) ask for a gradient; the hammer's, the body's, the noise's and the
        key-up's times, which have none, are read off a copy of the network as it is now (a key's vector moves them too). Returns {name: the numbers}."""
        import copy
        self.free = dict(ek=self.ek.detach().clone(), strike=copy.deepcopy(self.strike), keyh=copy.deepcopy(self.keyh))
        self.gain = torch.nn.Parameter(torch.zeros(1, dtype=F64, device=self.dev))
        self.bfl = torch.nn.Parameter(torch.zeros(self.M, dtype=F64, device=self.dev))    # log factors on the body's modes' frequencies
        o = dict(gain=self.gain, ek=self.ek, bfl=self.bfl, blr=self.blr)
        for n, h in (("curve", self.curve), ("strike", self.strike), ("keyh", self.keyh)):
            o[n + "_w"], o[n + "_b"] = h[-1].weight, h[-1].bias
        for q in o.values():
            q.requires_grad_(True)
            q.grad = None                                                                  # none left from a fit of the notes
        return o

    def _freed(self, pairs, ks_, vf, ki):
        with torch.no_grad():
            e = self.free["ek"]
            o = self.free["strike"](torch.cat([e[ki], vf], 1)).double()
            kh = self.free["keyh"](e[torch.as_tensor([self.kix[k] for k in ks_], device=self.dev)]).double()
        j = self.e0 + (1 if self.form["rise"] > 0 else 0)
        for i, (k, v) in enumerate(pairs):
            q = self.cache[(k, v)]
            ham = torch.as_tensor(self.st[k].ham0(v), dtype=F64, device=self.dev) + 1e-3 * o[i, 0]
            q.update(ham=ham, bon=ham + 1e-3 * (o[i, 1] - (2.0 if self.form["early"] else 0.0)))
            if "dn" in q:
                q["dn"] = 1e-3 * o[i, j]
            for n in ("cdb", "bdb_s", "bdb_u", "ns", "nu"):
                q[n] = q[n] + self.gain
        self.kcache = {k: torch.cat([kh[i, :2], self.kcache[k][2:]]) for i, k in enumerate(ks_)}

    def at(self, k, v):
        if (int(k), float(v)) not in self.cache:
            self.begin(list(self.cache) + [(k, v)])
        return self.cache[(int(k), float(v))]

    def key(self, k):
        if k not in self.kcache:
            self.begin(list(self.cache) + [(k, 60.0)])
        h = self.kcache[k]
        out = dict(updelay=1e-3 * h[0], slide=OFF_SLIDE0 * (1.0 + h[1]), gain=OFF_GAIN0 + 10.0 * h[2])
        if "ldb" + str(k) in self.p:
            out.update(law_db=self.p["ldb" + str(k)], law_rad=self.p["lrad" + str(k)])
        return out

    def body(self):
        bf = self.bf if getattr(self, "free", None) is None else self.bf * torch.exp(self.bfl)
        return bf, body_rate(bf, self.blr)

    def prior(self, lam, rows_scale=1.0, sd_db=10.0, sd_rad=2.0):
        """lam (|key vectors|^2 + |partial vectors|^2 + the batch's curves (dB / sd_db)^2 + (turn / sd_rad)^2 x rows_scale) / 2."""
        c = self.rows_out
        NK = self.NK
        out = (self.ek.double() ** 2).sum() + (self.up.double() ** 2).sum()
        out = out + rows_scale * (((10.0 * c[:, :NK]) / sd_db) ** 2).sum() + rows_scale * ((c[:, NK:] / sd_rad) ** 2).sum()
        return lam * out / 2

    def prior_form(self, pr, rows_scale=1.0):
        """The new form's prior (pr: a PriorSet): the vectors and the batch's curves as prior(), their roughness, the delays, the noise's pull, the tables
        per key."""
        c = self.rows_out
        NK = self.NK
        out = pr.lam * ((self.ek.double() ** 2).sum() + (self.up.double() ** 2).sum()) / 2
        out = out + rows_scale * pr.curves(10.0 * c[:, :NK], c[:, NK:] if self.form["phase"] != "const" else None)
        vals = list(self.cache.values())
        out = out + rows_scale * sum(pr.event(q) for q in vals)
        if self.form["resid"]:
            r2 = sum((x ** 2).sum() for x in self.r.values())
            rv = sum((torch.diff(self.r["s" + str(k)], dim=0) ** 2).sum() + (torch.diff(self.r["c" + str(k)], dim=1) ** 2).sum() for k in self.st)
            out = out + pr.lam_r * r2 / 2 + pr.lam_rv * rv / 2
        return out


class PriorSet:
    """The priors of the new form (brief_fix B1, B3, B5, B7), in units of the cost's sum (each clip's cost is its takes' sum over weighted cells):
      lam    (x / 10 dB)^2 / 2 for every curve knot (the old prior), and the network's vectors;
      rough  ((second difference of a curve's dB from knot to knot) / 3 dB)^2 / 2 (B1, F12: a zigzag in dB spreads a partial's energy as a turn does);
      lam_t  ((the body's onset - the hammer) / 2 ms)^2 / 2 + (the strike noise's delay / 2 ms)^2 / 2 (B3: one mechanical event);
      pull   x the noise's expected energy over the floor's (each band's variance re the floor's x its share of the band to Nyquist x its knot's span in
             s, summed): linear in energy, so it acts where the data are indifferent (B5). On the noises only: until 2026-12-15 it charged the partials'
             energy after the key-up too (PriorSet.law), without the band's share (1,500 times too much on key 60's first partial) and whatever the takes
             held: d_r5-d_r7's law at holds under 1 s fell 35-55 dB under the takes';
      lam_r, lam_rv  the tables per key: (x)^2 / 2 and (their step from one table velocity to the next)^2 / 2 in the network's raw units (B7)."""

    def __init__(self, lam=100.0, rough=30.0, lam_t=100.0, pull=0.0, lam_r=100.0, lam_rv=100.0, floor_db=-74.0):
        self.lam, self.rough, self.lam_t, self.pull, self.lam_r, self.lam_rv = lam, rough, lam_t, pull, lam_r, lam_rv
        self.floor_db = floor_db
        self._w = None

    def curves(self, db, turn=None):
        out = self.lam * ((db / 10.0) ** 2).sum() / 2
        if self.rough > 0 and db.shape[-1] > 2:
            d2 = db[..., 2:] - 2 * db[..., 1:-1] + db[..., :-2]
            out = out + self.rough * ((d2 / 3.0) ** 2).sum() / 2
        if turn is not None:
            out = out + self.lam * ((turn / 2.0) ** 2).sum() / 2
        return out

    def weights(self, dev):
        if self._w is None or self._w[0].device != dev:
            wb = torch.as_tensor(np.diff(NOISE_EDGES) / (SR / 2), dtype=F64, device=dev)
            span = lambda k: torch.as_tensor((k[2:] - k[:-2]) / 2, dtype=F64, device=dev)
            self._w = (wb, span(NOISE_KS), span(NOISE_KU))
        return self._w

    def event(self, q):
        out = 0.0
        if self.lam_t > 0:
            if FORM.get("body_rise"):                                                   # the body's delay under a wide prior centred on none
                out = out + self.lam_t * 0.1 * (((q["bon"] - q["ham"]) / 5e-3) ** 2) / 2
            else:
                out = out + self.lam_t * (((q["bon"] - q["ham"]) / 2e-3) ** 2) / 2
            if "dn" in q:
                out = out + self.lam_t * ((q["dn"] / 2e-3) ** 2) / 2
        if self.pull > 0:
            wb, ks, ku = self.weights(q["ns"].device)
            out = out + self.pull * ((10 ** (q["ns"] / 10) * wb[:, None] * ks[None]).sum() + (10 ** (q["nu"] / 10) * wb[:, None] * ku[None]).sum())
        return out


def free_prior(nums, pr, clips=None, rows_scale=1.0):
    """The new form's prior for free numbers (Free): every key's curves (as PriorSet.curves, over the table velocities) and the events of the table
    velocities (delays, the noise's pull)."""
    out = 0.0
    for k, ks in nums.st.items():
        K = str(k)
        cr = nums.p["crad" + K]
        out = out + pr.curves(nums.p["cdb" + K], cr if cr.shape[-1] > 1 else None)
        for j, v in enumerate(FV):
            q = dict(ham=nums.p["ham" + K][j], bon=nums.p["bon" + K][j], ns=nums.p["ns" + K][j], nu=nums.p["nu" + K][j])
            if "dn" + K in nums.p:
                q["dn"] = 1e-3 * nums.p["dn" + K][j]
            out = out + pr.event(q)
        if "rn" + K in nums.p:                                                    # rise_law: n on 2 (log sd 0.5), a on 0.5 (sd 0.5), the knots before 10 ms
            out = out + pr.lam_t * 0.1 * ((((nums.p["rn" + K] - math.log(2.0)) / 0.5) ** 2).sum() + (((nums.p["ra" + K] - 0.5) / 0.5) ** 2).sum()) / 2
            early = torch.as_tensor(ks.kt < 0.010, device=nums.p["cdb" + K].device)[:, None, :]
            out = out + pr.lam * 10.0 * (((nums.p["cdb" + K] * early) / 10.0) ** 2).sum() / 2
        if "btl" + K in nums.p:                                                   # body_tie: the tilt on 0, sd 1 dB / octave (the curves' lam)
            out = out + pr.lam * ((nums.p["btl" + K] * nums.vref / 1.0) ** 2).sum() / 2     # sd 1 dB / octave ("oct") or 1 dB / kHz^2 ("f2")
        if "bn" + K in nums.p:
            out = out + pr.lam_t * 0.1 * (((nums.p["bn" + K] - math.log(2.0)) / 0.5) ** 2).sum() / 2
        if "tap" + K in nums.p:                                                   # the rises' factors pulled to the note's (sd 1 in the log)
            out = out + pr.lam_t * 0.1 * ((nums.p["tap" + K] ** 2).sum() + (nums.p["tab" + K] ** 2).sum()) / 2
    return out


def drop_bands(state, net=None, old_nb=29):
    """Numbers saved with the 29 bands of before the fix: the two above Nyquist dropped (free numbers: ns, nu [.., NB, K]; the network: the strike
    head's last layer rows for them)."""
    keep = NB
    out = {}
    for k, v in state.items():
        if (k.startswith("p.ns") or k.startswith("p.nu")) and v.dim() == 3 and v.shape[1] == old_nb:
            out[k] = v[:, :keep].clone()
        else:
            out[k] = v
    if net is not None:
        M, nbc = net.M, net.nbc
        rows = list(range(2 + 2 * M))
        b0 = 2 + 2 * M
        rows += [b0 + b * NKS + j for b in range(keep) for j in range(NKS)]
        b1 = b0 + old_nb * NKS
        rows += [b1 + b * NKU + j for b in range(keep) for j in range(NKU)]
        b2 = b1 + old_nb * NKU
        rows += [b2 + j for j in range(nbc)]
        ix = torch.as_tensor(rows)
        for k in ("strike.4.weight", "strike.4.bias"):
            if k in out and out[k].shape[0] == b2 + nbc:
                out[k] = out[k][ix].clone()
    return out

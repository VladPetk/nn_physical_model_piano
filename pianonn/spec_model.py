"""The model's expected level per cell (pianonn/spec_loss.py) from the MIDI alone: the bank's strikes (the scaffold).

Per strike of key k at velocity v, onset `on` (sample), effective end `end` (samples after the onset; the damper's
extra rate from there), soft pedal value w:
    x(t) = Re sum_j a_j phi_j(t - on) + start(t - on + LEAD) (+ path, per register)
    phi_j(tau) = exp(lam_j tau) rise(tau) damper(tau),  lam_j = (-rate_j exp(dec_c) + 2 pi i f_j 2^(cents/1200)) / SR
    a_c ~ CN(mu_c, g_c(v) exp(lvl_c + w lr_c) C0_c) per partial c (the bank's prior: cx_for), independent between
    partials and strikes.
The start is piano A's attack residual as the stage-2 model has it (runs/grown/modal/rise1ms: the mean over the three
takes, scaled to the velocity as grown_modal.strike_for scales it, with the 1 ms rise of the modes), split into the
seven octave bands of stage2.OCT with a gain each (att, log).
Expected level: sum over strikes of [ |T(Re mu^T phi + start)|^2 + sum_c scale_c sum_m (|T u_cm|^2 + |T conj u_cm|^2) / 4 ],
u_cm = sum_j L0_c[j, m] phi_j with C0_c = L0_c L0_c^H. The columns of a partial live in a frame of their own on the
global time line (gated to [0, T)); a column is cut where its slowest mode is 90 dB down.
"""

import argparse
import copy
import json
import math
import os
import sys

import numpy as np
import torch

from . import grown, grown_fit as gf, stage2 as st2, spec_loss as sl

SR = grown.SR
F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128
BANK = "runs/grown/step3/bank_n54"
ATT = "runs/grown/modal/rise1ms"
SOFT_TABLES = "runs/grown/modal/table_n54"
SCAFFOLD = None                 # a folder made by scripts/spec_table.py (bank/, table/): the keys' modes and takes for the repeatable part
LEAD = 48
RISE_N = int(round(1e-3 * SR))
LIFE_DB = 90.0
NB = len(st2.OCT)


def band_masks(n):
    f = np.fft.rfftfreq(n, 1 / SR)
    out = []
    for i, c in enumerate(st2.OCT):
        lo = 0.0 if i == 0 else c / np.sqrt(2)
        hi = SR / 2 + 1 if i == NB - 1 else c * np.sqrt(2)
        out.append((f >= lo) & (f < hi))
    return np.stack(out)


def split_bands(x):
    """[..., NB, n] x [..., n] split in the octave bands, their sum x. On twice the length: split on its own length the attack's
    ringing wraps round to the start's end, 1.5 s later, at -79 dBFS (key 45 v90; it cancels in the sum only while every band has
    one and the same gain)."""
    n = x.shape[-1]
    return np.fft.irfft(np.fft.rfft(x, 2 * n)[..., None, :] * band_masks(2 * n), 2 * n)[..., :n]


class KeyData:
    """The bank's key: modes, partials, prior roots, damper, start tables."""

    def __init__(self, k):
        sys.path.insert(0, "scripts")
        import grown_modal as gm
        self.k = k
        bank = BANK if SCAFFOLD is None else os.path.join(SCAFFOLD, "bank")
        self.scaffold = SCAFFOLD
        m = gf.load_model(os.path.join(bank, f"key{k}.npz"))
        self.m = m
        self.damp = float(np.load(os.path.join(bank, f"key{k}.npz"))["damp"])
        self.f, self.rate, self.cl = m.f.copy(), m.rate.copy(), m.cluster.copy()
        self.clusters = sorted(m.C0)
        self.mix = {}
        for c in self.clusters:
            ix = np.nonzero(self.cl == c)[0]
            C = m.C0[c]
            C = (C + C.conj().T) / 2
            w, V = np.linalg.eigh(C)
            w = np.maximum(w, 0.0)
            L0 = V * np.sqrt(w)[None, :]
            keep = w > 1e-12 * max(w.max(), 1e-300)
            self.mix[c] = (ix, L0[:, keep])
        self.tab = gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=ATT), k) if SCAFFOLD is None else None
        self._gm = gm
        self.mix_bank, self.rep = self.mix, None
        self._start = {}
        self._soft = {}
        q = os.path.join(SCAFFOLD, "damper", f"key{k}.npz") if SCAFFOLD is not None else ""
        self.damper = Damper(self, q) if READ_DAMPER and os.path.exists(q) else None
        q = q.replace("damper", "soft")
        self.softn = dict(np.load(q)) if os.path.exists(q) else None
        self.pnum = {c: i for i, c in enumerate(sorted(self.clusters, key=lambda c: float(np.mean(self.f[self.cl == c]))))}

    def use_repeat(self, takes=None, drop=(), spread="takes"):
        """The strike as a repeatable part plus a small scatter (class Repeat; 2026-12-10), made from the bank's table of
        fitted takes: `takes` (None: all) and every velocity but `drop`. repeat(P, S) must then prepare the strikes. spread
        "takes": each take's whole waveform (partials and start) is a member of the strike, the expected level the mean of
        the members' levels; "pooled": the members' mean plus a random part per partial, its pattern pooled over the velocities."""
        self.rep = Repeat(self, takes, drop)
        self.rep.spread = spread
        self.mix, self._start = self.rep.mix, {}
        if spread != "takes":
            self.damper = None                                           # the law is the members' only
        if spread == "takes":
            self.mix = {c: (m, np.zeros((len(m), 0), complex)) for c, (m, _) in self.rep.mix.items()}
        return self

    def use_gaussian(self):
        """The strike as before 2026-12-10: amplitudes all random around zero (the bank's prior), the start added as a level."""
        self.mix, self.rep, self._start = self.mix_bank, None, {}
        return self

    def life(self, rate_min, er, again=()):
        """As life(), with this key's damper."""
        return life(rate_min, er, self.damp) if self.damper is None else self.damper.life(rate_min, er, again)

    def gscale(self, vel):
        if self.rep is not None:
            return self.rep.power(vel) * self.rep.ratio(vel)
        g = self.m._g(float(vel))
        return np.array([g[c] for c in self.clusters])

    def start(self, vel):
        """[NB, Lw] the start at this velocity split in octave bands (the mean over the takes)."""
        v = int(round(vel))
        if v not in self._start and self.rep is not None:
            self._start[v] = split_bands(self.rep.start(v))
        if v not in self._start:
            r = np.mean([self._gm.strike_for(self.m, self.tab, float(v), take=t)[1] for t in range(self.tab["resid"].shape[1])], 0)
            R = np.fft.rfft(r)
            self._start[v] = np.fft.irfft(R[None, :] * band_masks(len(r)), len(r))
        return self._start[v]

    def soft_lr(self, vel):
        v = int(round(vel))
        if v not in self._soft and self.scaffold is not None:
            self._soft[v] = self._soft_scaffold(v)
        if v not in self._soft:
            from . import stage2_ctx as sc
            keep = sc.TABLES
            sc.TABLES = SOFT_TABLES
            try:
                lr = sc.soft_log_ratio(self.m, self.k, v)
            finally:
                sc.TABLES = keep
            self._soft[v] = np.array([float(lr[self.cl == c][0]) for c in self.clusters])
        return self._soft[v]

    def soft_numbers(self, vel):
        """What the soft pedal (full) changes, from scripts/spec_soft.py: (per partial the log of its power over 0-0.6 s against the
        plain takes', the change of its late part (0.6-3 s) against that, per octave band the log of the start's energy), interpolated
        over the velocities the soft takes have, held outside them. None without the file."""
        if self.softn is None:
            return None
        z, vs = self.softn, self.softn["vels"]
        ix = [list(z["clusters"]).index(c) for c in self.clusters]
        at = lambda a: np.array([np.interp(vel, vs, a[:, i]) for i in range(a.shape[1])])
        return at(z["power"][:, ix]), at(z["late"][:, ix]), at(z["band"])

    def _soft_scaffold(self, v):
        """Per partial the log of the soft takes' power over the plain takes' (the sound's over the first second, the mean over the
        takes), at the soft set's velocities, interpolated in log, held outside them."""
        z = np.load(os.path.join(self.scaffold, "table", f"key{self.k}.npz"))
        if "soft_vels" not in z:                                        # an instrument without soft takes: no change by the pedal
            return np.zeros(len(self.clusters))
        vs, vm = z["soft_vels"], list(z["vels"])
        E = np.exp(np.outer(np.arange(0, SR, 48), (-self.rate + 2j * np.pi * self.f) / SR))
        out = np.zeros((len(vs), len(self.clusters)))
        for ci, c in enumerate(self.clusters):
            m = self.cl == c
            pw = lambda A: np.mean(np.abs(A[..., m].astype(complex) @ E[:, m].T) ** 2) + 1e-30
            out[:, ci] = [np.log(pw(z["soft_A"][i]) / pw(z["A"][vm.index(x)])) for i, x in enumerate(vs)]
        return np.array([np.interp(v, vs, out[:, ci]) for ci in range(out.shape[1])])


NEIGHBOUR, REACH = 0.5, 2       # Repeat.members: the weight of a take of a neighbouring velocity against one of the strike's own (its
                                # power for the next ones), how many velocities on each side
SOFT_PLAIN = 0.5                # Repeat.members: the weight of the plain takes' members with the pedal full down (the soft takes' own: 1); on the soft takes
                                # left out 0.25, 0.5 and 1 read alike (12 keys, 2026-12-10)
TREND = True                    # Repeat.members: the neighbours' late part brought to the strike's velocity
KNOCK_TOP, KNOCK = 11.0, 0.85   # knock_prior: up to which multiple of the key's pitch what sounds between the partials is the knock, and its share that goes
                                # on after the key-up (velocity 90's releases on keys 21-84: runs/spec_notes/f88/log.txt, 2026-12-10)
SHORT, LONG = 1.0, 6.0          # Damper.parts: s of hold up to which the short releases' law holds, and from which the 6 s takes' does
READ_DAMPER = True              # off while scripts/spec_damp.py makes the files
LAST_STEINWAY = 91              # G6, the Steinway D's last key with a damper in Pianoteq (the bank's `damp` is 0-8 /s from 92 on, 8-19 below)
LAST_DAMPER = LAST_STEINWAY     # the scaffold's instrument's (set_scaffold)
BETWEEN = "line"                # Repeat between table velocities: "line", a straight line (in log) between the two that bracket the velocity; "cubic", a
                                # monotone cubic (PCHIP) through all of them, for the level, the start's energy and the hammer's time (log): an instrument
                                # whose level bends or whose hammer jumps between velocities (the Bluethner, 2026-12-12: runs/spec_notes/bluethner/log.txt)
OWN_START = False               # Repeat.members, refs: True, every member's start is one of the strike's own velocity's (between table velocities, the
                                # bracketing velocity's on the member's side); the neighbours lend their modes only. For an instrument whose start changes
                                # across neighbouring velocities (the Bluethner's hammer 17 -> 6 ms from v30 to v40). instrument.json "starts": "own"
TIMING = "gap"                  # Repeat's times: "gap", the hammer where the takes' sound begins (a millionth of the first 100 ms' energy) and the modes one
                                # distance after it for the whole key, looked for up to GAP_MAX; "onset" (2026-12-13), per velocity the modes at the string's
                                # real onset (where they leave the least start energy, ONSET_BY), no cap, interpolated between velocities, every member's start
                                # placed so its own onset lands there and cut before the note-on: an instrument whose sound has a precursor before the
                                # string's onset (the Bluethner's damped keys: 35-45 ms at v10-30, runs/spec_notes/bluethner/log.txt). instrument.json "timing"
ONSET_BY = "err"                # TIMING "onset": "err", where the modes leave the least start energy; "level", where 300-4000 Hz reaches a tenth of its 0-150 ms peak
GAP_MAX = int(0.020 * SR)       # TIMING "gap": the hammer-to-modes distance looked for up to this (a key at it is recorded: Repeat.at_cap, GAP_AT_CAP)
GAP_AT_CAP = set()              # (scaffold, key) whose distance sits at GAP_MAX
CUT_FADE = 24                   # TIMING "onset": samples of fade before the note-on where a member's start is cut
OFF_SLIDE, OFF_GAIN = 0.193, 16.6   # Damper.off: s and dB per second of hold (under 1 s), read on keys 92 and 100
DMAX_REP = int(0.045 * SR)      # the latest hammer looked for
DLATE_REP = int(0.025 * SR)     # past a later hammer, how far the modes' time is looked for (only where a hammer comes after DMAX_REP)
START_S, START_FADE = 1.5, 0.3  # s: the start's length (the bank's table stops at 0.15), its fade at the end


def dose(tau, end, again=()):
    """Samples the damper has lain on the string by tau (numpy or torch, samples after the modes' onset): from `end` on, less the times it was off again.
    again: the moments after `end` where it leaves the string, comes back, leaves .. (Strikes.again; empty: it stays down for good)."""
    t = (end, *again)
    on = tau > t[0]
    u = (tau - t[0]) * on
    for j in range(1, len(t)):                                                    # from t[1] on the damper is up, from t[2] down again, ..
        u = u + ((tau - t[j]) * (tau > t[j])) * (-1 if j % 2 else 1)
    return u


def rise_(n):
    """The modes' 1 ms onset at sample n (0 before it)."""
    n = np.asarray(n, float)
    return np.where(n <= 0, 0.0, np.where(n < RISE_N, 0.5 * (1 - np.cos(np.pi * n / RISE_N)), 1.0))


def knock_mask(f, f1, n):
    """[n // 2 + 1] 1 at the frequencies of a frame of n between the partials f (and the first ten multiples of f1), 0 near them."""
    fr = np.arange(n // 2 + 1) * SR / n
    p = np.sort(np.concatenate([f, f1 * np.arange(1, 11)]))
    i = np.clip(np.searchsorted(p, fr), 1, len(p) - 1)
    d = np.minimum(np.abs(fr - p[i - 1]), np.abs(fr - p[i]))
    w = max(7.0, 0.18 * f1)
    return 0.5 * (1 - np.cos(np.pi * np.clip(2 * d / w - 1, 0, 1)))


def knock_prior(f1):
    """[NB] the knock's share that goes on after the key-up, as far as the key's pitch tells: KNOCK up to KNOCK_TOP times it, over an
    octave down to nothing (above, what lies between the partials is the strings' and is damped with them)."""
    return KNOCK * np.clip(1.0 - np.log2(np.array(st2.OCT) / (KNOCK_TOP * f1)), 0.0, 1.0)


class Damper:
    """What the key-up does, read from the takes (scripts/spec_damp.py; 2026-12-10). Per partial a gain law(u), dB at the times
    `knots` after the key-up and straight between them: the partial's modes go on from their state at the key-up without their
    own decay (the law holds all of it), each at its own frequency. The same law at every velocity; two laws by the hold
    (parts()): after 6 s it differs by 10-16 dB at 200-450 ms from the one after 0.1-1 s. Keys above LAST_DAMPER go on freely.
    The start (release_start()) is the knock and the strings' attack: between the partials a share `share` of it, per octave, goes on as
    if the key were held, the rest and what is near the partials follows the partials' mean law. off(hold): the sound of the
    release itself, the same whatever the velocity, louder and earlier after a short hold (known at 0.1, 0.3 and 1 s or more; between
    them carried along the delay OFF_SLIDE and the gain OFF_GAIN per second of hold).
    The second form (2026-12-11, scripts/spec_rel.py; a file with `law_holds`): a law and a turn of phase per partial at every recorded hold,
    read on three velocities together (curve(): between the holds straight in dB and in phase over the log of the hold), the start's mean law
    per hold likewise, and the release's own sound in two parts: one the same at every velocity, one per octave band that grows with the
    strike as the start's energy in that band does."""

    def __init__(self, kd, path):
        z = np.load(path)
        self.knots = np.round(z["knots"] * SR).astype(int)                       # samples, from 0
        ix = [list(z["clusters"]).index(c) for c in kd.clusters]
        self.law = None if kd.k > LAST_DAMPER else z["law"][:, ix] * (math.log(10) / 20)   # [short, long; ncl; knots] log amplitude, 0 at the key-up
        self.wave, self.holds = z["off"], z["off_holds"]
        self.mean = z["mean"] * (math.log(10) / 20) * (self.law is not None)        # the start's: log amplitude
        self.share, self.f, self.f1 = z["share"], z["f"], 440.0 * 2 ** ((kd.k - 69) / 12)
        self._off, self._mask = {}, {}
        self.lh = z["law_holds"] if "law_holds" in z.files and self.law is not None else None
        if self.lh is not None:                                                  # law [holds, ncl, knots]
            self.turn, self.means = z["turn"][:, ix], z["means"] * (math.log(10) / 20)
            self.kd, self.grown, self.ref_e = kd, z["grown"], z["ref_e"]         # grown [holds, NB, L], at the velocity whose start has the energies ref_e [NB]

    def between(self, hold):
        """[(which recorded hold, weight)] after `hold` samples (the key's own, from the note-on), the weight in the log of the hold."""
        x = np.log(self.lh)
        q = float(np.interp(math.log(max(hold, 1) / SR), x, np.arange(len(x))))
        i = min(int(q), len(x) - 2)
        return [(j, w) for j, w in ((i, i + 1 - q), (i + 1, q - i)) if w > 0]

    def curve(self, hold):
        """[ncl, knots] complex: the log amplitude and, its imaginary part, the turn of phase after `hold` samples (the second form)."""
        return sum(w * (self.law[j] + 1j * self.turn[j]) for j, w in self.between(hold))

    def parts(self, hold):
        """[(which law, weight)] after `hold` samples: their sum in amplitude, the weight going over in the log of the hold."""
        w = float(np.clip(math.log(max(hold, 1) / SR / SHORT) / math.log(LONG / SHORT), 0.0, 1.0))
        return [(i, q) for i, q in ((0, 1.0 - w), (1, w)) if q > 0]

    def life(self, rate_min, er, again=()):
        a, r = LIFE_DB / 20 * math.log(10), rate_min / SR
        if len(again) and r * er < a and self.law is not None:                    # the damper off and on again: stretch by stretch
            top, t, u, free = self.law.max((0, 1)), (er, *again, 1 << 40), 0, er
            for j in range(len(t) - 1):
                n = int(t[j + 1] - t[j])
                if j % 2:                                                         # off: the slowest mode's own decay
                    left = a + float(np.interp(u, self.knots, top)) - r * free
                    if r * n >= left:
                        return int(t[j] + max(left, 0) / r)
                    free += n
                else:
                    v = np.arange(u, min(u + n, self.knots[-1]) + 1, 48)
                    g = np.interp(v, self.knots, top)
                    if (g <= r * free - a).any() or u + n >= self.knots[-1]:
                        return int(t[j] + ((v[np.argmax(g <= r * free - a)] if (g <= r * free - a).any() else self.knots[-1]) - u))
                    u += n
            return int(t[-2])
        if r * er >= a or self.law is None:
            return int(a / r)
        top, left = self.law.max((0, 1)), -(a - r * er)
        u = np.arange(0, self.knots[-1], 48)
        g = np.interp(u, self.knots, top)
        return int(er + (u[np.argmax(g <= left)] if (g <= left).any() else self.knots[-1]))

    def knock(self, W):
        """The part between the partials of starts W [..., L] (numpy or torch)."""
        n = 2 * W.shape[-1]
        if n not in self._mask:
            self._mask[n] = knock_mask(self.f, self.f1, n)
        if isinstance(W, np.ndarray):
            return np.fft.irfft(np.fft.rfft(W, n) * self._mask[n], n)[..., :n // 2]
        return torch.fft.irfft(torch.fft.rfft(W, n) * torch.as_tensor(self._mask[n], dtype=W.dtype, device=W.device), n)[..., :n // 2]

    def start_gains(self, u, hold=None):
        """(the gain [len(u)] of all of the start, the gain [NB, len(u)] its part between the partials gets on top), u samples after the
        key-up: 1 and 0 before it. hold: the key's own, samples from the note-on (the second form)."""
        m = self.mean if self.lh is None else sum(w * self.means[j] for j, w in self.between(hold))
        g = np.exp(np.interp(u, self.knots, m))
        return g, self.share[:, None] * (1 - g)[None]

    def release_start(self, W, u, hold=None):
        """The start's bands W [NB, L] (numpy) with the key let go: u [L] samples after the key-up."""
        g, h = self.start_gains(u, hold)
        return W * g + self.knock(W) * h

    def off(self, hold, vel=None):
        """[L] the release's own sound from the key-up on, after `hold` samples."""
        if self.lh is not None:
            return self._off2(hold, vel)
        h = round(float(np.clip(hold / SR, self.holds[0], self.holds[-1])), 3)
        if h not in self._off:
            i = int(np.clip(np.searchsorted(self.holds, h) - 1, 0, len(self.holds) - 2))
            w = (h - self.holds[i]) / (self.holds[i + 1] - self.holds[i])
            out = 0.0
            for j, q in ((i, 1 - w), (i + 1, w)):
                if q > 0:
                    d = h - self.holds[j]                                        # longer by d: later by OFF_SLIDE d, quieter by OFF_GAIN d
                    out = out + q * 10 ** (-OFF_GAIN * d / 20) * shifted(self.wave[j].astype(float), np.array(-OFF_SLIDE * d * SR))
            self._off[h] = out
        return self._off[h]


    def _off2(self, hold, vel):
        """The second form: the part that is the same at every velocity, carried between the recorded holds as off() does, and the part that grows with the strike."""
        h = float(np.clip(hold / SR, self.lh[0], self.lh[-1]))
        q = (round(h, 4), float(vel))
        if q not in self._off:
            rep, out = self.kd.rep, 0.0
            a = np.sqrt(rep.energy(vel) / self.ref_e)
            for j, p in self.between(int(round(h * SR))):
                d = min(h, 1.0) - min(float(self.lh[j]), 1.0)
                x = self.wave[j].astype(float)
                if abs(d) > 1e-4:
                    x = 10 ** (-OFF_GAIN * d / 20) * shifted(x, np.array(-OFF_SLIDE * d * SR))
                out = out + p * (x + a @ self.grown[j])
            self._off[q] = out
        return self._off[q]


class Repeat:
    """What repeats from strike to strike and what does not (2026-12-10; the evidence: runs/spec_notes/m0_takes, over three
    takes a partial's size varies by about 1 dB and its phase hardly at all, and the bank's start is the take minus the
    modal sum, so that start and modal sum cancel in the first 10 ms and must be added as waveforms).

    From a table (scripts/spec_table.py: per velocity and take the modes' amplitudes A at the note-on and the take's time against
    the others') and the takes themselves (clean, left channel), all carried to the takes' common time: the hammer lands 1 ms
    apart at velocity 10, 0.2 ms at 20 and under 0.1 ms above (sd), and unaligned that reads as scatter (the share at velocity
    10: 0.97 at key 68, 0.51 at key 45). What is left when the modes' sum is taken off is kept for START_S, not for the table's 0.15 s: below 350 Hz it
    is the knock's ring, the same in every take (0.97-1.00 of its power) and 5-20 dB over -54 dBFS noise at 150-300 ms
    (runs/spec_notes/r0_table/log.txt).
      * two times after the note-on: the hammer's, hit(v), where the takes' sound begins (a millionth of the energy of the
        first 100 ms is reached), and the modes', set(v), where they must set in (1 ms rise) for the least energy to be left
        to the start: some ms after the hammer, because the modes carried back to the note-on overshoot the take. The
        amplitudes are carried there; the start, from LEAD before the hammer, is what is then left, the takes' mean;
      * mean(v): the amplitudes' mean over the takes, complex, per mode;
      * the scatter: per partial the takes' deviations from that mean, pooled over the velocities relative to the
        partial's own power, times one number per velocity (the key's), so that |mean|^2 + scatter is the takes' mean power.
    Between table velocities: the nearest one's pattern and start, each partial's power (and the start's) brought to the
    value interpolated in log power, the hammer's time interpolated, the modes as long after it as at the nearest."""

    def __init__(self, kd, takes=None, drop=()):
        if kd.scaffold is None:
            tab = kd._gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=ATT), kd.k, drop=drop)
            tab["lag"] = np.zeros(tab["A"].shape[:2])
        else:
            z = np.load(os.path.join(kd.scaffold, "table", f"key{kd.k}.npz"))
            keep = ~np.isin(z["vels"], drop)
            tab = dict(vels=z["vels"][keep], A=z["A"][keep].astype(complex), lag=z["lag"][keep])
        takes = list(range(tab["A"].shape[1])) if takes is None else list(takes)
        self.jitter = tab["lag"][:, takes].std(1) * SR                                  # samples, per velocity (the record and the draws)
        A = tab["A"][:, takes]                                                           # [nv, nt, K]
        nv, nt, K = A.shape
        self.L = LEAD + int(START_S * SR)
        self.kd, self.vels = kd, tab["vels"].astype(float)
        lam = (-kd.rate + 2j * np.pi * kd.f) / SR
        n = self.L - LEAD                                                                # samples from the note-on on
        y0 = np.einsum("vtk,kn->vtn", A, np.exp(np.outer(lam, np.arange(n)))).real        # the modes' sum, no onset
        ix = np.arange(n)
        clean = kd._gm.s2.load_key(kd.k, -200.0, START_S + 0.2)[2]
        on = kd._gm.s2.load_key(kd.k, -200.0, 0.01)[0][0].on
        full = np.array([[clean[(int(v), t)] for t in takes] for v in tab["vels"]])
        full_w = shifted(full, tab["lag"][:, takes] * SR)
        full = full_w[..., on - LEAD:on + n]                                                                    # from LEAD before the note-on
        take = full[..., LEAD:]
        left = take - y0
        c_take = np.concatenate([np.zeros((nv, nt, 1)), np.cumsum(take ** 2, -1)], -1)
        ce = c_take.mean(1)
        hit = np.array([int(np.argmax(ce[i] >= 1e-6 * ce[i, min(int(0.1 * SR), n)])) for i in range(nv)])
        D = max(DMAX_REP, int(hit.max()) + DLATE_REP)                                   # a hammer later than DMAX_REP (the Bluethner's soft touch over key 88: 53-60 ms)
        self.timing = TIMING
        if TIMING == "onset":                                                           # the string's onset by level, for the record and the search's reach
            fr = np.fft.rfftfreq(2 * n, 1 / SR)
            mid = ((fr >= 300) & (fr < 4000)).astype(float)
            m2 = int(0.002 * SR)
            pw = (np.fft.irfft(np.fft.rfft(take, 2 * n) * mid, 2 * n)[..., :75 * m2] ** 2).mean(1).reshape(nv, 75, m2).mean(-1)
            self.onset_level = np.array([int(np.argmax(q >= 0.1 * q.max())) * m2 for q in pw])          # samples after the note-on, 2 ms frames
            D = max(D, int(self.onset_level.max()) + int(0.015 * SR))
        c_left = np.concatenate([np.cumsum(left[..., ::-1] ** 2, -1)[..., ::-1], np.zeros((nv, nt, 1))], -1)
        err = np.zeros((nv, D))
        w = rise_(np.arange(RISE_N))
        for d in range(D):
            q = slice(d, d + RISE_N)
            err[:, d] = (c_take[..., d] + ((take[..., q] - y0[..., q] * w) ** 2).sum(-1) + c_left[..., d + RISE_N]).mean(1)
        self.hit_ = hit
        for i in range(nv):
            err[i, :self.hit_[i]] = np.inf
        # one distance from the hammer to the modes for the whole key (the minima are flat, and the velocities then exchange members)
        if TIMING == "onset":
            # per velocity the modes where they leave the least start energy (no cap); every start then begins gap before them, gap the longest
            # precursor of the key (hit to the modes) plus LEAD, so hit_ is the start's anchor (LEAD after its beginning; it may be before the note-on)
            self.onset_err = np.array([int(np.argmin(err[i])) for i in range(nv)])
            s_ = self.onset_err if ONSET_BY == "err" else np.maximum(self.onset_level, self.hit_)
            self.gap = int(max(0, int((s_ - self.hit_).max())))
            self.hit0_ = self.hit_
            self.set_ = s_.astype(int)
            self.hit_ = self.set_ - self.gap
            self.at_cap = False
        else:
            rel = np.arange(0, GAP_MAX)
            cost = sum(err[i, np.minimum(self.hit_[i] + rel, D - 1)] / ce[i, D] for i in range(nv))
            self.gap = int(rel[np.argmin(cost)])
            self.set_ = self.hit_ + self.gap
            self.at_cap = self.gap >= GAP_MAX - 1
            if self.at_cap and (kd.scaffold, kd.k) not in GAP_AT_CAP:
                GAP_AT_CAP.add((kd.scaffold, kd.k))
                import warnings
                warnings.warn(f"Repeat: key {kd.k} of {kd.scaffold}: the hammer-to-modes distance sits at its cap ({GAP_MAX / SR * 1e3:.0f} ms)")
        self.err0, self.err1, self.etake = np.array([err[i, h] for i, h in enumerate(self.hit_)]), err.min(1), ce[:, D]     # for the record
        self.mu = np.zeros((nv, K), complex)
        self.mem, self.st_m = np.zeros((nv, nt, K), complex), np.zeros((nv, nt, self.L))         # every take's own
        self.st = np.zeros((nv, self.L))
        dev = np.zeros((nv, nt, K), complex)
        nf = int(START_FADE * SR)
        fade = np.ones(self.L)
        fade[-nf:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(nf) / nf)
        fade[:24] = 0.5 - 0.5 * np.cos(np.pi * np.arange(24) / 24)
        P0 = max(0, -int(self.hit_.min()))                                                 # the starts may begin before the note-on less LEAD
        if P0:
            full = full_w[..., on - LEAD - P0:on + n]
        for i, (h, d) in enumerate(zip(self.hit_, self.set_)):
            a = A[i] * np.exp(lam * d)
            self.mu[i] = a.mean(0)
            dev[i] = a - self.mu[i]
            x = full[i].copy()
            x[:, P0 + LEAD:] -= y0[i] * rise_(ix - d)[None]
            self.mem[i] = a
            seg = x[:, P0 + h:P0 + h + self.L]
            self.st_m[i, :, :seg.shape[-1]] = seg
            self.st_m[i] *= fade
            self.st[i] = self.st_m[i].mean(0)                                               # from LEAD before the hammer
        # the partials' own power: the mean square of the mean's envelope over the first second
        tt = np.arange(0, SR, 48)
        self.mix, self.p = {}, np.zeros((nv, len(kd.clusters)))
        self.share = np.zeros(len(kd.clusters))
        pd_ = np.zeros_like(self.p)
        for ci, c in enumerate(kd.clusters):
            m = np.nonzero(kd.cl == c)[0]
            E = np.exp(np.outer(tt, lam[m]))
            pd_[:, ci] = np.mean(np.abs(dev[:, :, m] @ E.T) ** 2, (1, 2))
            self.p[:, ci] = np.maximum(np.mean(np.abs(self.mu[:, m] @ E.T) ** 2, -1) + pd_[:, ci], 1e-30)
        w = self.p / self.p.sum(1, keepdims=True)
        sh = pd_ / self.p                                                                        # [nv, ncl] the scatter's share
        pool = (w * sh).sum(0) / np.maximum(w.sum(0), 1e-30)
        self.r = np.maximum((w * sh).sum(1) / np.maximum((w * pool[None]).sum(1), 1e-30), 1e-3)     # per velocity
        for ci, c in enumerate(kd.clusters):
            m = np.nonzero(kd.cl == c)[0]
            E = np.exp(np.outer(tt, lam[m]))
            z = (dev[:, :, m] / np.sqrt(self.p[:, ci] * self.r)[:, None, None]).reshape(-1, len(m))
            C = z.T @ z.conj() / len(z)
            wv, V = np.linalg.eigh((C + C.conj().T) / 2)
            keep = wv > 1e-6 * max(wv.max(), 1e-300)
            self.mix[c] = (m, V[:, keep] * np.sqrt(wv[keep])[None, :])
            self.share[ci] = np.mean(np.sum(np.abs(E @ self.mix[c][1]) ** 2, 1))            # the scatter's part of the power

    def _at(self, vel):
        """The nearest table velocity, the interval and the weight in it (held within the table's range plus one step down)."""
        v = self.vels
        i = int(np.clip(np.searchsorted(v, vel) - 1, 0, len(v) - 2))
        return int(np.argmin(np.abs(v - vel))), i, float(np.clip((vel - v[i]) / (v[i + 1] - v[i]), -1.0, 1.0))

    def _log_between(self, vel, name, Y, i, w):
        """exp of log Y [nv, ...] at vel: the straight line between i and i + 1 (weight w), or with BETWEEN "cubic" and vel strictly inside the table
        and not one of its velocities, the monotone cubic through all of them (cached per table: without() starts afresh)."""
        if BETWEEN == "cubic" and self.vels[0] < vel < self.vels[-1] and vel not in self.vels:
            if not hasattr(self, "_cub"):
                self._cub = {}
            if name not in self._cub:
                from scipy.interpolate import PchipInterpolator
                self._cub[name] = PchipInterpolator(self.vels, np.log(Y), axis=0)
            return np.exp(self._cub[name](vel))
        return np.exp((1 - w) * np.log(Y[i]) + w * np.log(Y[i + 1]))

    def power(self, vel):
        _, i, w = self._at(vel)
        return self._log_between(vel, "p", self.p, i, w)

    def _start_of(self, j, vel, near, i):
        """The velocity whose starts member velocity j's takes carry (OWN_START): the strike's own, or between table velocities the bracketing one on j's side."""
        if not OWN_START:
            return j
        if vel == self.vels[near]:
            return near
        return i if j <= i else i + 1

    def energy(self, vel):
        """[NB] the start's energy per octave band at this velocity."""
        _, i, w = self._at(vel)
        return self._log_between(vel, "e", self._bands()[1], i, w)

    def ratio(self, vel):
        """The scatter's size at this velocity against the pooled one."""
        _, i, w = self._at(vel)
        return math.exp((1 - w) * math.log(self.r[i]) + w * math.log(self.r[i + 1]))

    def times(self, vel):
        """(the hammer's time, the modes' time) after the note-on, samples."""
        near, i, w = self._at(vel)
        if getattr(self, "timing", "gap") == "onset":
            s_ = self.hit_ + self.gap
            if BETWEEN == "cubic":
                d = int(round(max(float(self._log_between(vel, "set", s_ + 1.0, i, w)) - 1.0, 0)))
            else:
                d = int(round(max((1 - w) * s_[i] + w * s_[i + 1], 0)))
            return d - self.gap, d
        if BETWEEN == "cubic":
            h = int(round(max(float(self._log_between(vel, "hit", self.hit_ + 1.0, i, w)) - 1.0, 0)))
        else:
            h = int(round(max((1 - w) * self.hit_[i] + w * self.hit_[i + 1], 0)))
        return h, h + self.gap

    def note_on_at(self, vel):
        """The sample of a start (as starts(), members(), start() give it) where the strike's note-on falls: under TIMING "onset" nothing of a start
        may sound before it (members(), start() cut there; a user of refs() must cut there too). LEAD - h."""
        return LEAD - self.times(vel)[0]

    def _cut(self, vel):
        """[L] the window that keeps a start from sounding before the note-on (ones under TIMING "gap", or where the start begins after it)."""
        c = self.note_on_at(vel)
        if getattr(self, "timing", "gap") != "onset" or c <= 0:
            return None
        w = np.zeros(self.L)
        f = 0.5 - 0.5 * np.cos(np.pi * np.arange(CUT_FADE) / CUT_FADE)
        a = max(c - CUT_FADE, 0)
        w[a:c] = f[CUT_FADE - (c - a):]
        w[c:] = 1.0
        return w

    def mean(self, vel):
        near, _, _ = self._at(vel)
        g = np.sqrt(self.power(vel) / self.p[near])
        out = self.mu[near].copy()
        for ci, c in enumerate(self.kd.clusters):
            out[self.kd.cl == c] *= g[ci]
        return out

    def start(self, vel):
        near, i, w = self._at(vel)
        cw = self._cut(vel)
        return self.st[near] * self._start_gain(near, i, w) * (1.0 if cw is None else cw)

    def _start_gain(self, near, i, w):
        e = np.sum(self.st ** 2, 1) + 1e-30
        return math.sqrt(math.exp((1 - w) * math.log(e[i]) + w * math.log(e[i + 1])) / e[near])

    def _bands(self):
        """The starts in octave bands [nv, nt, NB, L] and their energies per velocity and band (the takes' mean)."""
        if not hasattr(self, "_se"):
            self._sb = split_bands(self.st_m).astype(np.float32)
            self._se = np.sum(self._sb.astype(float) ** 2, -1).mean(1) + 1e-30
        return getattr(self, "_sb", None), self._se                            # (the starts may have been let go: spec_judge.build_store)

    def _late(self):
        """Per partial: the power as a quadratic form of the modes' gains over 0-0.6 s and 0.6-3 s (per velocity, the takes' mean), and
        the trend of their log ratio over the velocities (a parabola: loud notes fade faster after the first half second, 2-5 dB at
        velocity 127 against 40-70 on keys 53-92, runs/spec_notes/fit2/log.txt)."""
        if not hasattr(self, "_lt"):
            kd, v = self.kd, self.vels / 127.0
            B = np.stack([np.ones_like(v), v, v ** 2], 1)
            self._lt = []
            for c in kd.clusters:
                m = np.nonzero(kd.cl == c)[0]
                lam = -kd.rate[m] + 2j * np.pi * kd.f[m]
                S = lam[:, None] + lam.conj()[None, :]
                A = self.mem[:, :, m]
                M = []
                for t0, t1 in ((0.0, 0.6), (0.6, 3.0)):
                    W = (np.exp(S * t1) - np.exp(S * t0)) / S / (t1 - t0)
                    M.append(np.einsum("vti,vtj,ij->vij", A, A.conj(), W).real / A.shape[1])
                M = np.stack(M)                                                                  # [2, nv, k, k]
                P = np.maximum(M.sum((2, 3)), 1e-30)
                R = np.log(P[1] / P[0])
                co = np.linalg.lstsq(B, R, rcond=None)[0]
                self._lt.append((m, M, co, np.exp(-kd.rate[m])))
        return self._lt

    def _gains(self, j, vel, p, late=None):
        """The gain of every mode that brings velocity j's takes to velocity vel: each partial's first-second power to p, the balance of
        0-0.6 s against 0.6-3 s moved along the partial's trend, by a gain smooth in the mode's rate, exp(a + b exp(-rate))."""
        g = np.ones(self.mem.shape[-1])
        x, y = vel / 127.0, self.vels[j] / 127.0
        for ci, (m, M, co, u) in enumerate(self._late()):
            a = 0.5 * math.log(p[ci] / self.p[j, ci])
            want = float(co[1] * (x - y) + co[2] * (x ** 2 - y ** 2)) if TREND else 0.0
            if late is not None:
                want = want + float(late[ci])
            h = np.full(len(m), math.exp(a))
            if len(m) > 1 and abs(want) > 1e-6:
                want = float(np.clip(want, -2.0, 2.0))
                r0 = math.log(max(M[1, j].sum(), 1e-30) / max(M[0, j].sum(), 1e-30))

                bs = np.linspace(-2.0, 2.0, 81)
                q = np.exp(bs[:, None] * u)
                e, l = (np.maximum(((q @ M[i, j]) * q).sum(1), 1e-30) for i in (0, 1))
                i = int(np.argmin((np.log(l / e) - r0 - want) ** 2 + 0.01 * bs ** 2))
                h = h * q[i] * math.sqrt(max(M[0, j].sum(), 1e-30) / e[i])                                       # the early power kept
            g[m] = h
        return g

    def members(self, vel, rho=None, leave=None, soft=None):
        """The waveforms a strike at this velocity may take: (amplitudes [M, K], starts in octave bands [M, NB, L], weights [M], their sum 1).
        At a table velocity its own takes (weight 1 each) and those of REACH velocities on each side (weight rho ** steps); between
        table velocities the neighbours' takes on both sides by the interpolation's weights. Every partial's power and every octave band of the
        start is brought to the value at this velocity (interpolated in log), so the neighbours lend their beating, not their level.
        leave: a take left out at the strike's own velocity: a take must not be scored on a prediction it is a member of (it then pulls
        the level down: runs/spec_notes/fit3/log.txt, item 3). leave "each": every member, the weights over their sum less one own take,
        and as a fourth value each member's class: t for take t of the strike's own velocity, nt for the rest; the prediction
        without take t is the sum over the other classes.
        soft: (power, late, band, depth), log changes by the soft pedal (KeyData.soft_numbers times the pedal's depth): the plain members
        changed by them, at SOFT_PLAIN of their weight, and the soft takes themselves (_soft_members)."""
        rho = NEIGHBOUR if rho is None else rho
        near, i, w = self._at(vel)
        sb, se = self._bands()
        p = self.power(vel)
        e = self.energy(vel)
        if soft is not None:
            p, e = p * np.exp(soft[0]), e * np.exp(soft[2])
        if vel == self.vels[near]:
            use = [(near, 1.0)] + [(j, rho ** abs(j - near)) for j in range(near - REACH, near + REACH + 1) if j != near and 0 <= j < len(self.vels) and rho > 0]
        elif w <= 0:
            use = [(near, 1.0)]
        else:
            use = [(j, (1 - w if j <= i else w) * rho ** (i - j if j <= i else j - i - 1)) for j in range(i - REACH + 1, i + 1 + REACH) if 0 <= j < len(self.vels)]
        a, st, wt = [], [], []
        nt = self.mem.shape[1]
        cw = self._cut(vel)
        for j, q in use:
            a.append(self.mem[j] * self._gains(j, vel, p, None if soft is None else soft[1])[None])
            js = self._start_of(j, vel, near, i) if len(use) > 1 else j
            st.append(sb[js] * np.sqrt(e / se[js])[None, :, None])
            if cw is not None:
                st[-1] = st[-1] * cw
            wt += [0.0 if (leave is not None and j == near and vel == self.vels[near] and t == leave) else q for t in range(nt)]
        if soft is not None:
            wt = [q * (1 - soft[3] + soft[3] * SOFT_PLAIN) for q in wt]
            for q, A, s_ in self._soft_members(vel, p, e, rho):
                a.append(A)
                st.append(s_ if cw is None else s_ * cw)
                wt += [q * soft[3]] * len(A)
        wt = np.array(wt)
        if leave is not None and soft is not None:
            raise ValueError("a take left out: only for strikes without the soft pedal")
        if leave == "each":
            own = np.array([t if (j == near and vel == self.vels[near]) else nt for j, _ in use for t in range(nt)])
            return np.concatenate(a), np.concatenate(st), wt / (wt.sum() - (1.0 if (own < nt).any() else 0.0)), own
        if leave is not None:
            return np.concatenate(a)[wt > 0], np.concatenate(st)[wt > 0], wt[wt > 0] / wt.sum()
        return np.concatenate(a), np.concatenate(st), wt / wt.sum()


    def refs(self, vel, soft=None):
        """As members (leave None), the starts by reference: (amplitudes [M, K], which start [M] of starts(), its gain per octave band [M, NB], weights)."""
        rho = NEIGHBOUR
        near, i, w = self._at(vel)
        se, p = self._bands()[1], self.power(vel)
        e = self.energy(vel)
        if soft is not None:
            p, e = p * np.exp(soft[0]), e * np.exp(soft[2])
        if vel == self.vels[near]:
            use = [(near, 1.0)] + [(j, rho ** abs(j - near)) for j in range(near - REACH, near + REACH + 1) if j != near and 0 <= j < len(self.vels) and rho > 0]
        elif w <= 0:
            use = [(near, 1.0)]
        else:
            use = [(j, (1 - w if j <= i else w) * rho ** (i - j if j <= i else j - i - 1)) for j in range(i - REACH + 1, i + 1 + REACH) if 0 <= j < len(self.vels)]
        nt = self.mem.shape[1]
        a = [self.mem[j] * self._gains(j, vel, p, None if soft is None else soft[1])[None] for j, _ in use]
        js = [self._start_of(j, vel, near, i) if len(use) > 1 else j for j, _ in use]
        ref, g, wt = [jj * nt + t for jj in js for t in range(nt)], [np.sqrt(e / se[jj]) for jj in js for _ in range(nt)], [q for _, q in use for _ in range(nt)]
        if soft is not None:
            wt = [q * (1 - soft[3] + soft[3] * SOFT_PLAIN) for q in wt]
            for q, A, r, b in self._soft_members(vel, p, e, rho, True):
                a.append(A)
                ref += r
                g += [b] * len(A)
                wt += [q * soft[3]] * len(A)
        return np.concatenate(a), np.array(ref), np.stack(g), np.array(wt) / np.sum(wt)

    def starts(self):
        """[.., NB, L] float32: every fitted take's start in octave bands, velocity by velocity, the soft takes' behind them (refs)."""
        sb = self._bands()[0]
        z, o = self.kd.softn, [sb.reshape(-1, *sb.shape[2:])]
        if z is not None:
            if "sb" not in z:
                z["sb"] = split_bands(z["st"].astype(float)).astype(np.float32)
            o.append(z["sb"].reshape(-1, *sb.shape[2:]))
        return np.concatenate(o)

    def without(self, vel):
        """This table without the velocity vel: what a note at a velocity without takes is predicted from (the powers, the start's
        energies and the hammer's time interpolated, the neighbours' takes as members)."""
        if not hasattr(self, "_wo"):
            self._wo = {}
        if vel not in self._wo:
            q = np.nonzero(self.vels != vel)[0]
            self._bands(), self._late()
            o = copy.copy(self)
            for n in ("vels", "p", "r", "mu", "mem", "hit_", "st", "_sb", "_se"):
                setattr(o, n, getattr(self, n)[q])
            o._cub = {}
            o._lt = [(m, M[:, q], co, u) for m, M, co, u in self._lt]
            o._wo = {}
            self._wo[vel] = o
        return self._wo[vel]

    def _soft_members(self, vel, p, e, rho, by_ref=False):
        """The soft takes themselves as members: [(weight, amplitudes [nt, K], starts in bands [nt, NB, L])], every partial's power and
        every band of the start brought from the value at their own velocity to p and e (the values wanted, with the pedal)."""
        z, kd = self.kd.softn, self.kd
        vs = z["vels"]
        if not by_ref and "sb" not in z:
            z["sb"] = split_bands(z["st"].astype(float)).astype(np.float32)
        i = int(np.clip(np.searchsorted(vs, vel) - 1, 0, len(vs) - 2))
        w = float(np.clip((vel - vs[i]) / (vs[i + 1] - vs[i]), 0.0, 1.0))
        out = []
        for j, q in ((i, 1 - w), (i + 1, w)):
            if q <= 0:
                continue
            pw, _, bd = kd.soft_numbers(vs[j])
            g = np.sqrt(p / (np.exp(pw) * self.power(vs[j])))
            k = list(self.vels).index(vs[j])
            gm = np.ones(len(kd.cl))
            for ci, c in enumerate(kd.clusters):
                gm[kd.cl == c] = g[ci]
            gb = np.sqrt(e / (np.exp(bd) * self._bands()[1][k]))
            if by_ref:
                nt = z["mem"].shape[1]
                out.append((q, z["mem"][j] * gm[None], [self.mem.shape[0] * self.mem.shape[1] + j * nt + t for t in range(nt)], gb))
                continue
            out.append((q, z["mem"][j] * gm[None], z["sb"][j] * gb[None, :, None]))
        return out


def repeat(P, S, leave=None, out=()):
    """The strikes and params with each strike's repeatable part set (keys switched by KeyData.use_repeat): the onsets moved
    to the modes' time, the start placed at the hammer's (the key-ups stay where they are), the mean amplitudes lowered by
    the soft pedal like the rest. leave: the index of a take (of the ones the members are made from) that does not count as a member
    at its own velocity: for scoring that take. out: velocities whose own takes are left out altogether (Repeat.without)."""
    Q, on, end = P.copy(), S.on.copy(), S.end.copy()
    again = None if S.again is None else list(S.again)
    for i in range(len(S)):
        kd = key_data(int(S.key[i]))
        if kd.rep is None:
            continue
        rep = kd.rep.without(S.vel[i]) if S.vel[i] in out else kd.rep
        h, d = rep.times(S.vel[i])
        Q.start_shift[i] = h - d
        on[i] += d
        end[i] = max(end[i] - d, 0) if end[i] < 1 << 39 else end[i]
        if S.again is not None:
            again[i] = tuple(max(int(t) - d, int(end[i])) for t in S.again[i])
        depth = S.soft[i] ** P.soft_gamma.get(int(S.key[i]), 1.0) if S.soft[i] > 0 else 0.0
        sn = kd.soft_numbers(S.vel[i]) if depth > 0 and kd.rep.spread == "takes" else None
        if kd.rep.spread == "takes":
            mu, Q.start_m[i], Q.weight[i], *own = rep.members(S.vel[i], leave=leave, soft=None if sn is None else [depth * a for a in sn] + [depth])
            if own:
                Q.cls[i] = own[0]
        else:
            mu = kd.rep.mean(S.vel[i])
        if depth > 0 and sn is None:
            sw = kd.soft_lr(S.vel[i]) * depth
            for ci, c in enumerate(kd.clusters):
                mu[..., kd.cl == c] *= math.exp(0.5 * sw[ci])
        Q.mu[i] = mu
    return Q, Strikes(S.key, S.vel, on, end, S.soft, again)


_KEYS = {}


def set_scaffold(path):
    """The modes and takes from a folder of scripts/spec_table.py (None: the bank and its table); every key is loaded again.
    An instrument other than the Steinway D says so in the folder's instrument.json (2026-12-12): its last key with a damper (`last_damper`),
    and the folder of its takes (`takes`, which the scripts read through PIANONN_TAKES: check_takes raises if another is in force), and how Repeat goes
    between velocities (`between`, BETWEEN), and how it times a strike (`timing`, TIMING)."""
    global SCAFFOLD, LAST_DAMPER, BETWEEN, OWN_START, TIMING, ONSET_BY
    q = os.path.join(path, "instrument.json") if path else ""
    inst = json.load(open(q)) if q and os.path.exists(q) else {}
    if "takes" in inst:
        check_takes(inst["takes"], path)
    SCAFFOLD = path
    LAST_DAMPER = int(inst.get("last_damper", LAST_STEINWAY))
    BETWEEN = inst.get("between", "line")
    OWN_START = inst.get("starts", "all") == "own"
    TIMING = inst.get("timing", "gap")
    ONSET_BY = inst.get("onset_by", "err")
    _KEYS.clear()


TAKES_HELD = (("grown_step2", "ROOT"), ("grown_step3", "NOTES"), ("spec_common", "TAKES"))   # the scripts' modules that read PIANONN_TAKES at their import


def check_takes(folder, scaffold=None):
    """Raise if the takes the scripts read are not `folder` (a scaffold's instrument.json names its takes, 2026-12-13: a scaffold set with another
    instrument's takes in force reads them silently, as spec-net's Bluethner store did): the variable PIANONN_TAKES, which modules not yet imported will
    read, and every module of TAKES_HELD already imported. Paths compared after normalising."""
    norm = lambda x: os.path.normcase(os.path.abspath(x))
    held = [("PIANONN_TAKES", os.environ.get("PIANONN_TAKES"))]
    held += [(f"{m}.{a}", getattr(sys.modules[m], a)) for m, a in TAKES_HELD if m in sys.modules and hasattr(sys.modules[m], a)]
    wrong = [(n, v) for n, v in held if v is None or norm(v) != norm(folder)]
    if wrong:
        raise ValueError(f"the scaffold {scaffold} is of the takes in {folder}, but " + "; ".join(f"{n} is {v}" for n, v in wrong)
                         + f": set PIANONN_TAKES={folder} before the scripts are imported")


def shifted(x, d):
    """x [..., n] earlier by d samples (a fraction too; d broadcast over the leading axes), by a phase ramp; the ends are zero-padded."""
    n = x.shape[-1]
    X = np.fft.rfft(x, 2 * n)
    return np.fft.irfft(X * np.exp(2j * np.pi * np.arange(n + 1) / (2 * n) * np.asarray(d)[..., None]), 2 * n)[..., :n]


def key_data(k):
    if k not in _KEYS:
        _KEYS[k] = KeyData(k)
    return _KEYS[k]


class Params:
    """The numbers trained or changed: per key lvl [ncl], dec [ncl], att [NB] (logs, zero = the scaffold); global
    cents; per key start_delay (samples); start_cut (samples after the onset, or None); mean amplitudes per strike
    (complex [K], optional, dict strike index -> array)."""

    def __init__(self, keys, dev, cents=0.0):
        self.dev = dev
        self.lvl = {k: torch.zeros(len(key_data(k).clusters), dtype=F64, device=dev) for k in keys}
        self.dec = {k: torch.zeros(len(key_data(k).clusters), dtype=F64, device=dev) for k in keys}
        self.att = {k: torch.zeros(NB, dtype=F64, device=dev) for k in keys}
        self.dmp = {k: torch.zeros(len(key_data(k).clusters), dtype=F64, device=dev) for k in keys}      # log factor on the damper's law (Damper), per partial
        self.tun = {k: torch.zeros(len(key_data(k).clusters), dtype=F64, device=dev) for k in keys}      # cents per partial (the fast version's repeatable part only)
        self.shp = {k: torch.zeros(len(key_data(k).clusters), dtype=F64, device=dev) for k in keys}      # the balance between a partial's slow and fast modes (tilt)
        self.cents = cents
        self.start_delay = {}
        self.start_shift = {}         # strike index -> samples: the start against the modes' onset (Repeat)
        self.start_m = {}             # strike index -> [M, NB, L] the members' starts (mu then [M, K]: one row per member)
        self.cls = {}                 # strike index -> [M] the members' classes (Repeat.members, leave "each"; the fast version's split_levels)
        self.weight = {}              # strike index -> [M] the members' weights (their sum 1)
        self.start_cut = None
        self.mu = {}
        self.with_start = True
        self.lam_override = {}        # key -> complex [K] per-sample lam of the bank's modes (pitch and dec still applied)
        self.lvl_vb = {}              # key -> [ncl, nvb] log power offsets per velocity bin (nearest of the bank's velocities)
        self.lvl_sp = None            # the fast version only: log power offsets per (strike, partial), [nsp] in Clip.sp_s, sp_p's order
        self.att_s = None             # the same for the start: log gains per strike and band [ns, NB]
        self.soft_gamma = {}          # key -> exponent on the soft pedal's value (1 when absent)

    def copy(self):
        p = Params([], self.dev, self.cents)
        p.lvl = {k: v.detach().clone() for k, v in self.lvl.items()}
        p.dec = {k: v.detach().clone() for k, v in self.dec.items()}
        p.att = {k: v.detach().clone() for k, v in self.att.items()}
        p.dmp = {k: v.detach().clone() for k, v in self.dmp.items()}
        p.tun = {k: v.detach().clone() for k, v in self.tun.items()}
        p.shp = {k: v.detach().clone() for k, v in self.shp.items()}
        p.start_delay = dict(self.start_delay)
        p.start_shift = dict(self.start_shift)
        p.start_m, p.weight = dict(self.start_m), dict(self.weight)
        p.cls = dict(self.cls)
        p.start_cut = self.start_cut
        p.mu = dict(self.mu)
        p.with_start = self.with_start
        p.lam_override = dict(self.lam_override)
        p.lvl_vb = dict(self.lvl_vb)
        p.soft_gamma = dict(self.soft_gamma)
        p.lvl_sp, p.att_s = self.lvl_sp, self.att_s
        return p


class Strikes:
    """key, vel, on (sample), end (samples after the onset; large = never), soft (0..1), register. again (2026-12-11; None, the default:
    the damper stays down from `end` on for good): per strike the samples after the onset where it leaves the string, comes back, leaves .. after
    `end` (dose()). While it is off, what is left of the note rings on at its own decay; back down, the release curve goes on from where it
    stood. Only with a Damper's law, and not in the fast version of spec_fast.py (pianonn/spec_piece.py has it)."""

    def __init__(self, key, vel, on, end=None, soft=None, again=None):
        self.key = np.asarray(key, int)
        self.vel = np.asarray(vel, float)
        self.on = np.asarray(on, np.int64)
        self.end = np.full(len(self.key), 1 << 40, np.int64) if end is None else np.asarray(end, np.int64)
        self.soft = np.zeros(len(self.key)) if soft is None else np.asarray(soft, float)
        self.again = None if again is None else [tuple(int(t) for t in a) for a in again]

    def after(self, i):
        """Strike i's `again`, () without one."""
        return () if self.again is None else self.again[i]

    def sub(self, ix):
        """The strikes ix (indices or a mask)."""
        ix = np.arange(len(self))[ix]
        return Strikes(self.key[ix], self.vel[ix], self.on[ix], self.end[ix], self.soft[ix], None if self.again is None else [self.again[i] for i in ix])

    def __len__(self):
        return len(self.key)

    @staticmethod
    def from_midi(z, t0=0.0, t1=None, pad=0.0, again=False):
        """From a piece's MIDI dict (notes [n, 4]: key, on s, off s, vel; sustain_t/v; soft_t/v), the strikes with an
        onset in [t0 - pad, t1), times relative to t0. The end is the key-up, or the pedal's lift if it is down then. again (the switch, off by
        default): after it the damper follows the pedal, off the string at 64 and over, on it under 64; the key struck again changes nothing (a decision)."""
        from .bench import effective_ends
        notes = np.asarray(z["notes"], float)
        ends = effective_ends(notes, z["sustain_t"], z["sustain_v"])
        t1 = np.inf if t1 is None else t1
        m = (notes[:, 1] >= t0 - pad) & (notes[:, 1] < t1)
        st, sv = np.asarray(z["soft_t"], float), np.asarray(z["soft_v"], float)
        idx = np.searchsorted(st, notes[m, 1], side="right") - 1
        soft = np.where(idx >= 0, sv[np.clip(idx, 0, None)] / 127.0, 0.0) if len(st) else np.zeros(int(m.sum()))
        on = np.round((notes[m, 1] - t0) * SR).astype(np.int64)
        end = np.round((ends[m] - notes[m, 1]) * SR).astype(np.int64)
        if again and len(z["sustain_t"]):                                          # the pedal down to the piece's end: the note is never damped (effective_ends ends it after 10 s)
            st_, dn = np.asarray(z["sustain_t"], float), np.asarray(z["sustain_v"]) >= 64
            up = np.concatenate([[-np.inf], st_[~dn]])[-1]
            end[(ends[m] > notes[m, 2]) & (ends[m] > up + 1e-9)] = 1 << 40
        return Strikes(notes[m, 0].astype(int), notes[m, 3], on, end, soft, None if not again else
                       [tuple(int(round((t - a) * SR)) for t in pedal_turns(z["sustain_t"], z["sustain_v"], b, c) if t < t1) for a, b, c in zip(notes[m, 1], notes[m, 2], ends[m])])


def pedal_turns(st, sv, up, end):
    """The times after a note's end (its key-up `up`, or the pedal's lift: bench.effective_ends) where the pedal passes 64: down, up, down .. (s)."""
    st, down = np.asarray(st, float), np.asarray(sv) >= 64
    j = np.searchsorted(st, end, side="right")                                    # the messages after the end
    if end > up and (j == 0 or down[j - 1]):                                      # the pedal never lifts (the end is effective_ends' 10 s)
        return ()
    d = np.concatenate([[False], down[j:]])
    return tuple(st[j:][d[1:] != d[:-1]])


def life(rate_min, er, damp):
    """Samples until the slowest mode is LIFE_DB down (the damper's extra rate from er samples on)."""
    a = LIFE_DB / 20 * math.log(10)
    r = rate_min / SR
    d = damp / SR
    if r * er >= a:
        return int(a / r)
    return int(er + (a - r * er) / (r + d))


def margin(engine, fc):
    """Samples a frame carries beyond a strike's content: the longest reach of any filter of the looks (item 1, 2026-12-09:
    a strike's onset is broadband, so every filter holds some of its level, and a margin set by the filters near its
    partials let the lowest filters' responses wrap around the frame; before, the narrowest filter within 3 sf of fc)."""
    return int(max(l.reach for l in engine.looks) * SR) + 64


def margin_near(engine, fc):
    """The margin before 2026-12-09 (the narrowest filter within 3 sf of fc over the looks); kept for the record."""
    m = 0.0
    for l in engine.looks:
        near = np.abs(l.fc - fc) <= 3 * l.sf + 1.0
        if near.any():
            m = max(m, 4.5 * float(l.st[near].max()) + 4 * float(l.smooth[near].max()))
        else:
            m = max(m, 4.5 * float(l.st.min()))
    return int(m * SR) + 64


def synth_cols(lam, L0, on, end, s0, nloc, T, damp, cut, dev):
    """Columns u_m = sum_j L0[j, m] phi_j on frames [s0_b, s0_b + nloc) for strikes b: complex64 [B, M, nloc].
    lam [K] complex128 (per sample; differentiable), L0 [K, M] complex128. T: the clip's end (gated to [0, T)), or
    (lo, hi) to gate to [lo, hi) instead."""
    lo, hi = (0, T) if np.isscalar(T) else T
    B = len(on)
    t = torch.as_tensor(s0, device=dev, dtype=F64)[:, None] + torch.arange(nloc, device=dev, dtype=F64)[None, :]   # global
    tau = t - torch.as_tensor(on, device=dev, dtype=F64)[:, None]
    er = torch.as_tensor(end, device=dev, dtype=F64)[:, None]
    over = torch.clamp(tau - er, min=0.0)
    ok = (tau >= 0) & (tau < torch.as_tensor(cut, device=dev, dtype=F64)[:, None]) & (t >= lo) & (t < hi)
    tz = torch.where(ok, tau, torch.zeros_like(tau))
    env = -(damp / SR) * torch.where(ok, over, torch.zeros_like(over))
    rise = torch.where(tz < RISE_N, 0.5 * (1 - torch.cos(math.pi * tz / RISE_N)), torch.ones_like(tz))
    rise = torch.where(ok, rise, torch.zeros_like(rise))
    # e^{lam tau}: in float64 (phase), then the root's mix
    E = torch.exp(lam[None, :, None] * tz[:, None, :] + env[:, None, :])      # [B, K, n]
    E = E * rise[:, None, :]
    U = torch.einsum("km,bkn->bmn", L0, E)
    return U.to(C64)


def expected(engine, P, S, sigma2, smear=0.0, path=None, reg=None, full=True, grad=False, keys=None,
             parts=("modes", "start"), max_elems=1 << 25, det_only=False, only=None, smear_mode="fine"):
    """{li: [E per group]} on the target grid: the strikes S under params P, the floor sigma2 (a variance, or [7] per
    octave band of stage2.OCT), the smear (s; a float, or an array per strike), the path (torch [L], [R, L] per
    register, or [C, R, L] per channel and register: then a list over the channels is returned, the floor then [C] or
    [C, 7]). full: every filter for every partial (else only filters near the partial). smear_mode "fine" (from
    2026-12-09, item 1's fix): every strike's level is averaged over its time moved by N(0, smear^2) on a grid finer
    than z's own, per frame, never skipped; "grid" (stage 1 and item 1 before the fix): a Gaussian on the cells' natural
    grid, skipped under a quarter of a cell."""
    dev = engine.dev
    T = engine.T
    nch = path.shape[0] if (path is not None and path.dim() == 3) else 0
    paths = [path[c] for c in range(nch)] if nch else [path]
    smear_arr = np.broadcast_to(np.asarray(smear, float), (len(S),))
    classes = sorted(set(np.round(smear_arr, 6).tolist())) if len(S) else [0.0]
    out_total = [None] * len(paths)
    fine = smear_mode == "fine"
    for sm_ in classes:
        fs = float(sm_) if fine else 0.0
        accs = [engine.zeros() for _ in paths]
        sel_s = np.nonzero(np.round(smear_arr, 6) == sm_)[0]
        ks = sorted(set(S.key[sel_s].tolist())) if keys is None else [k for k in keys if k in set(S.key[sel_s].tolist())]
        for k in ks:
            sk = sel_s[S.key[sel_s] == k]
            kd = key_data(k)
            if "modes" in parts and not det_only:
                _modes(engine, accs, P, S, sk, kd, paths, reg, full, max_elems, only, fs)
            if "start" in parts and (P.with_start or P.mu):
                _det(engine, accs, P, S, sk, kd, paths, reg, max_elems, fs)
        for c, acc in enumerate(accs):
            tot = engine.finish(acc, smear=0.0 if fine else float(sm_))
            if fs > 0:      # smeared without the clip's cut (the strike moves, the clip's ends do not): the cut applied now
                tot = {li: [a * engine.edge_share(li, gi) for gi, a in enumerate(v)] for li, v in tot.items()}
            out_total[c] = tot if out_total[c] is None else {li: [a + b for a, b in zip(out_total[c][li], tot[li])] for li in tot}
    if sigma2 is not None:
        for c in range(len(paths)):
            s2 = sigma2[c] if nch else sigma2
            if np.all(np.asarray(s2) <= 0):
                continue
            fl = engine.floor(s2)
            out_total[c] = {li: [a + b for a, b in zip(out_total[c][li], fl[li])] for li in out_total[c]}
    return out_total if nch else out_total[0]


def _gate(engine, smear):
    """Where a strike's columns are gated: the clip [0, T) without smear; with it, 4 sd (+1 sample) wider on both
    sides, so that the strike is smeared without the clip's cut (applied after the smear as the window's share)."""
    if smear <= 0:
        return (0, engine.T)
    G0 = int(math.ceil(4 * smear * SR)) + 1
    return (-G0, engine.T + G0)


def _path_spec(path, reg, k, nloc, dev, cplx):
    if path is None:
        return None
    h = path if path.dim() == 1 else path[st2.reg_of(k)]
    return torch.fft.fft(h.to(F32), nloc) if cplx else torch.fft.rfft(h.to(F32), nloc)


def _modes(engine, accs, P, S, sk, kd, paths, reg, full, max_elems, only=None, smear=0.0):
    """full: all the key's (selected) partials in one block of columns, every filter; else one partial at a time, only
    the filters near it."""
    cis = [ci for ci in range(len(kd.clusters)) if (only is None or ci in only) and kd.mix[kd.clusters[ci]][1].shape[1] > 0]
    blocks = [cis] if full else [[ci] for ci in cis]
    for blk in blocks:
        if blk:
            _modes_block(engine, accs, P, S, sk, kd, paths, reg, full, max_elems, blk, smear)


def _modes_block(engine, accs, P, S, sk, kd, paths, reg, full, max_elems, blk, smear=0.0):
    dev = engine.dev
    k = kd.k
    pitch = 2.0 ** (P.cents / 1200.0)
    dec = P.dec[k]
    lvl = P.lvl[k]
    ixs = [kd.mix[kd.clusters[ci]][0] for ci in blk]
    L0s = [kd.mix[kd.clusters[ci]][1] for ci in blk]
    ix = np.concatenate(ixs)
    Kt, Mt = len(ix), sum(L.shape[1] for L in L0s)
    L0 = np.zeros((Kt, Mt), complex)
    colc = np.zeros(Mt, int)                       # each column's position in blk
    r = c = 0
    for j, L in enumerate(L0s):
        L0[r:r + L.shape[0], c:c + L.shape[1]] = L
        colc[c:c + L.shape[1]] = j
        r += L.shape[0]; c += L.shape[1]
    modec = np.concatenate([np.full(len(i_), ci) for i_, ci in zip(ixs, blk)])
    if k in P.lam_override:
        lo = np.asarray(P.lam_override[k])[ix]
        r0, f0 = -lo.real * SR, lo.imag * SR / (2 * np.pi)
    else:
        r0, f0 = kd.rate[ix], kd.f[ix]
    rate = torch.as_tensor(r0, dtype=F64, device=dev) * torch.exp(dec[torch.as_tensor(modec, device=dev)])
    lam = torch.complex(-rate / SR, torch.as_tensor(2 * np.pi * f0 * pitch / SR, dtype=F64, device=dev))
    L0t = torch.as_tensor(L0, dtype=C128, device=dev)
    M = margin(engine, float(np.min([np.mean(kd.f[i_]) for i_ in ixs]))) + int(math.ceil(4 * smear * SR))
    if paths[0] is not None:
        M += paths[0].shape[-1]
    rmin = float(rate.detach().min())
    # per strike and column: the scale
    g = np.array([kd.gscale(v)[blk] for v in S.vel[sk]])                                  # [ns, nb]
    gam = P.soft_gamma.get(k, 1.0)
    sw = np.array([kd.soft_lr(v)[blk] for v in S.vel[sk]]) * (S.soft[sk] ** gam)[:, None]
    if k in P.lvl_vb:
        vels = np.array(sorted(v for v in kd.m.gv if v is not None))
        vb = np.array([int(np.argmin(np.abs(vels - v))) for v in S.vel[sk]])
        sw = sw + np.asarray(P.lvl_vb[k])[np.asarray(blk)][:, vb].T
    scale = torch.as_tensor(g * np.exp(sw) / 4.0, dtype=F64, device=dev) * torch.exp(lvl[torch.as_tensor(blk, device=dev)])[None, :]
    scale = scale[:, torch.as_tensor(colc, device=dev)]                                     # [ns, Mt]
    cut = np.array([life(rmin, min(int(e), 1 << 30), kd.damp) for e in S.end[sk]])
    on = S.on[sk]
    hm = engine.hmax
    s0 = (np.floor((on - M) / hm) * hm).astype(np.int64)
    gate = _gate(engine, smear)
    need = on + np.minimum(cut, gate[1] - on + 1) + M - s0
    nl = np.array([max(sl.pow2ceil(x), hm) for x in need])
    fmin = fmax = None
    if not full:
        spread = 3 * float(rate.detach().max()) / (2 * np.pi) + 2.0
        fmin, fmax = float(kd.f[ix].min()) * pitch - spread, float(kd.f[ix].max()) * pitch + spread
    for n in np.unique(nl):
        bix = np.nonzero(nl == n)[0]
        per = max(1, int(max_elems // (int(n) * Mt + int(n) * Kt)))
        for b0 in range(0, len(bix), per):
            bb = bix[b0:b0 + per]
            U = synth_cols(lam, L0t, on[bb], S.end[sk][bb], s0[bb], int(n), gate, kd.damp, cut[bb], dev)   # [b, Mt, n]
            X0 = torch.fft.fft(U, dim=-1)
            del U
            for acc, path in zip(accs, paths):
                Hs = _path_spec(path, reg, k, int(n), dev, True)
                X = X0 * Hs if Hs is not None else X0
                # the real signal Re(w u) = (w u + conj(w) conj(u)) / 2: both halves, E|z|^2 = (|T u|^2 + |T conj u|^2) / 4
                Xc = torch.conj(torch.roll(torch.flip(X, [-1]), 1, -1))
                X = torch.cat([X, Xc], 1)
                nb = X.shape[0]
                X = X.reshape(nb * 2 * Mt, int(n))
                sc = torch.cat([scale[bb], scale[bb]], 1).reshape(-1)
                engine.add_frames(acc, X, int(n), np.repeat(s0[bb], 2 * Mt), scale=sc.float(), fmin=fmin, fmax=fmax, smear=smear,
                                  sid=np.repeat(sk[bb], 2 * Mt))


def _det(engine, accs, P, S, sk, kd, paths, reg, max_elems, smear=0.0):
    """The deterministic part per strike: the start (band gains, delay, cut) plus the mean amplitudes' sum."""
    dev = engine.dev
    k = kd.k
    hm = engine.hmax
    Mg = int(max(l.reach for l in engine.looks) * SR) + 64 + (paths[0].shape[-1] if paths[0] is not None else 0) \
        + int(math.ceil(4 * smear * SR))
    att = torch.exp(P.att[k]).to(F32)
    delay = int(P.start_delay.get(k, 0))
    gate = _gate(engine, smear)
    for s in np.array_split(sk, max(1, len(sk) // 16)):
        if not len(s):
            continue
        waves, s0s, ns, sc_, who = [], [], [], [], []
        for i, mem in [(i, m) for i in s for m in range(len(P.start_m[int(i)]) if int(i) in P.start_m else 1)]:
            parts = []
            on = int(S.on[i])
            Lw = 0
            if P.with_start:
                W = torch.as_tensor(P.start_m[int(i)][mem] if int(i) in P.start_m else kd.start(S.vel[i]), dtype=F32, device=dev)           # [NB, Lw]
                if kd.damper is not None and S.end[i] < W.shape[1]:
                    W = torch.as_tensor(kd.damper.release_start(W.cpu().numpy().astype(float), dose(np.arange(W.shape[1]) - LEAD + delay + P.start_shift.get(int(i), 0), S.end[i], S.after(i)), S.end[i] + kd.rep.times(S.vel[i])[1]), dtype=F32, device=dev)
                w = (att[:, None] * W).sum(0)
                if P.start_cut is not None:
                    tt = torch.arange(w.shape[0], device=dev) - LEAD
                    w = torch.where(tt < P.start_cut, w, torch.zeros_like(w))
                sh = delay + P.start_shift.get(int(i), 0)
                parts.append((on - LEAD + sh, w))
                Lw = w.shape[0] + sh
            mu = P.mu.get(int(i))
            if int(i) in P.start_m:
                mu = mu[mem]
            if mu is not None:
                L_mu = int(min(engine.T - on, 30 * SR))
                parts.append(("mu", L_mu))
            if kd.damper is not None and S.end[i] < 1 << 39:
                w = torch.as_tensor(kd.damper.off(S.end[i] + kd.rep.times(S.vel[i])[1], S.vel[i]), dtype=F32, device=dev)
                parts.insert(0, (on + int(S.end[i]), w))
                Lw = max(Lw, int(S.end[i]) + w.shape[0])
            s0 = int(math.floor((on - LEAD + min(P.start_shift.get(int(i), 0), 0) - Mg) / hm) * hm)
            L_mu = parts[-1][1] if (parts and parts[-1][0] == "mu") else 0
            end = on + max(Lw, L_mu) + Mg
            n = max(sl.pow2ceil(end - s0), hm)
            x = torch.zeros(n, dtype=F32, device=dev)
            for p0, w in parts:
                if p0 == "mu":
                    x = x + _mean_wave(kd, P, mu, on, s0, n, engine.T, S.end[i], dev, 0 if kd.rep is None else kd.rep.times(S.vel[i])[1], S.after(i))
                    continue
                a = p0 - s0
                w = w[:max(n - a, 0)]
                x[a:a + w.shape[0]] = x[a:a + w.shape[0]] + w
            t = s0 + torch.arange(n, device=dev)
            x = torch.where((t >= gate[0]) & (t < gate[1]), x, torch.zeros_like(x))
            waves.append(x)
            s0s.append(s0)
            ns.append(n)
            sc_.append(float(P.weight[int(i)][mem]) if int(i) in P.start_m else 1.0)
            who.append(i)
        for n in sorted(set(ns)):
            ii = [j for j in range(len(ns)) if ns[j] == n]
            X0 = torch.fft.rfft(torch.stack([waves[j] for j in ii]), dim=-1)
            for acc, path in zip(accs, paths):
                Hs = _path_spec(path, reg, k, n, dev, False)
                X = X0 * Hs if Hs is not None else X0
                engine.add_frames(acc, X, n, np.array([s0s[j] for j in ii]), smear=smear, sid=np.array([who[j] for j in ii]),
                                  scale=torch.as_tensor([sc_[j] for j in ii], device=dev, dtype=F32) if P.start_m else None)


def _mean_wave(kd, P, mu, on, s0, n, T, end, dev, on_shift=0, again=()):
    """Re sum_j mu_j phi_j on the frame (mu complex [K], the bank's order)."""
    lam = torch.complex(-torch.as_tensor(kd.rate, dtype=F64, device=dev) * torch.exp(P.dec[kd.k][torch.as_tensor(
        [kd.clusters.index(c) for c in kd.cl], device=dev)]) / SR,
        torch.as_tensor(2 * np.pi * kd.f * 2.0 ** (P.cents / 1200.0) / SR, dtype=F64, device=dev))
    lv = torch.exp(0.5 * P.lvl[kd.k][torch.as_tensor([kd.clusters.index(c) for c in kd.cl], device=dev)])
    m = torch.as_tensor(mu, dtype=C128, device=dev) * lv.to(C128)
    if kd.damper is not None:
        return _wave_law(kd, P, lam, m, on, s0, n, T, end, dev, on_shift, again).float()
    U = synth_cols(lam, torch.diag(m), np.array([on]), np.array([end]), np.array([s0]), n, T, kd.damp,
                   np.array([life(float(kd.rate.min()), min(int(end), 1 << 30), kd.damp)]), dev)    # [1, K, n]
    return U[0].sum(0).real.float()


def _wave_law(kd, P, lam, m, on, s0, n, T, end, dev, on_shift=0, again=()):
    """_mean_wave with the damper's law (Damper): float64 [n]. on_shift: samples from the note-on to the modes' onset (the hold is counted from the note-on)."""
    tau = s0 + torch.arange(n, device=dev) - on
    t1 = min(int(end), 1 << 30)
    er = t1 if kd.damper.law is not None else 1 << 30
    cut = kd.life(float(kd.rate.min()), t1, again)
    ok = (tau >= 0) & (tau < cut) & (tau + on >= 0) & (tau + on < T)
    tz = torch.where(ok, tau, torch.zeros_like(tau)).to(F64)
    before, over = torch.clamp(tz, max=er), torch.clamp(tz - er, min=0)
    if len(again) and kd.damper.law is not None:
        over = dose(tz, er, again)
        before = tz - over
    rise = torch.where(tz < RISE_N, 0.5 * (1 - torch.cos(math.pi * tz / RISE_N)), torch.ones_like(tz)) * ok
    out = torch.zeros(n, dtype=F64, device=dev)
    two = None if kd.damper.lh is None else kd.damper.curve(t1 + on_shift)
    for ci, c in enumerate(kd.clusters):
        j = torch.as_tensor(np.nonzero(kd.cl == c)[0], device=dev)
        g = 1.0
        if two is not None:
            o = over.cpu().numpy()
            g = torch.polar(torch.exp(torch.as_tensor(np.interp(o, kd.damper.knots, two[ci].real), device=dev) * torch.exp(P.dmp[kd.k][ci])),
                            torch.as_tensor(np.interp(o, kd.damper.knots, two[ci].imag), device=dev))
            out = out + (g * (m[j, None] * torch.exp(lam[j, None] * before[None] + 1j * lam[j, None].imag * over[None])).sum(0)).real
            continue
        if kd.damper.law is not None:
            g = 0.0
            for h, q in kd.damper.parts(t1):
                g = g + q * torch.exp(torch.as_tensor(np.interp(over.cpu().numpy(), kd.damper.knots, kd.damper.law[h, ci]), device=dev) * torch.exp(P.dmp[kd.k][ci]))
        out = out + g * (m[j, None] * torch.exp(lam[j, None] * before[None] + 1j * lam[j, None].imag * over[None])).sum(0).real
    return out * rise


# ---------------------------------------------------------------- draws (for the checks): the same model rendered

def _add_off(y, kd, S, i, on, T):
    if S.end[i] < 1 << 39:
        w, a = kd.damper.off(S.end[i] + kd.rep.times(S.vel[i])[1], S.vel[i]), on + int(S.end[i])
        lo, hi = max(a, 0), min(a + len(w), T)
        if hi > lo:
            y[lo:hi] += w[lo - a:hi - a]


def _tuned(kd, P):
    """[K] every mode's frequency by its partial's tuning (Params.tun, cents)."""
    return 2.0 ** (P.tun[kd.k].detach().cpu().numpy()[[kd.clusters.index(c) for c in kd.cl]] / 1200) if kd.k in P.tun else 1.0


def tilt(kd):
    """[K] what one unit of a partial's shape number (Params.shp) adds to the log amplitude of each of its modes: the log of the partial's middle rate over the
    mode's own, so that a mode's amplitude goes as its rate to the power -shp: above 0 the slow modes gain on the fast ones. The middle rate: the geometric mean,
    weighted by the modes' energies in the first second, so that the partial's level stays about where it was."""
    if not hasattr(kd, "_tilt"):
        r = np.maximum(kd.rate, 0.02)
        e = np.mean(np.abs(kd.rep.mem) ** 2, (0, 1)) * (1 - np.exp(-2 * r)) / (2 * r) + 1e-30
        kd._tilt = np.zeros(len(r))
        for c in kd.clusters:
            m = kd.cl == c
            kd._tilt[m] = np.average(np.log(r[m]), weights=e[m]) - np.log(r[m])
    return kd._tilt


def _shaped(kd, P):
    """[K] every mode's gain by its partial's shape number."""
    s = P.shp[kd.k].detach().cpu().numpy() if kd.k in P.shp else np.zeros(1)
    return np.exp(s[[kd.clusters.index(c) for c in kd.cl]] * tilt(kd)) if np.any(s) else 1.0


def one_member(rng, wt, *parts):
    """One strike drawn from its members: one of them, whole, with the chance of its weight, so that the mean power over the draws is the expected
    level. (Until 2026-12-10 the members' weighted mean plus normal weights on their deviations: the same mean power, but members of different
    phase then add or cancel: on keys 92-108 a partial's size varied by 2.8 dB from draw to draw, the takes' by 0.5: scratch/drawspread.py.)"""
    j = int(rng.choice(len(wt), p=np.asarray(wt, float) / np.sum(wt)))
    return [np.asarray(v[j]) for v in parts]


def render_draw(P, S, T, rng, sigma2=0.0, path=None, dev=None):
    """One draw of the model as audio [T]: amplitudes from the prior (with the mean), the start, the floor."""
    y = np.zeros(T)
    pitch = 2.0 ** (P.cents / 1200.0)
    for i in range(len(S)):
        k = int(S.key[i])
        kd = key_data(k)
        dec = P.dec[k].detach().cpu().numpy()
        lvl = P.lvl[k].detach().cpu().numpy()
        g = kd.gscale(S.vel[i])
        sw = kd.soft_lr(S.vel[i]) * S.soft[i]
        a = np.zeros(len(kd.f), complex)
        for ci, c in enumerate(kd.clusters):
            ix, L0 = kd.mix[c]
            wv = (rng.standard_normal(L0.shape[1]) + 1j * rng.standard_normal(L0.shape[1])) / np.sqrt(2)
            a[ix] = L0 @ wv * np.sqrt(g[ci] * np.exp(sw[ci] + lvl[ci]))
        mu = P.mu.get(i)
        W_m = None
        if i in P.start_m:
            wt = P.weight[i]
            mu, W_m = one_member(rng, wt, mu, P.start_m[i])
        if mu is not None:
            lv = np.exp(0.5 * lvl[[kd.clusters.index(c) for c in kd.cl]])
            a = a + np.asarray(mu) * lv * _shaped(kd, P)
        on = int(S.on[i])
        rate = kd.rate * np.exp(dec[[kd.clusters.index(c) for c in kd.cl]])
        lam = (-rate + 2j * np.pi * kd.f * pitch * _tuned(kd, P)) / SR
        er = int(min(S.end[i], 1 << 30))
        cut = kd.life(float(rate.min()), er, S.after(i))
        n = int(min(T - on, cut))
        if kd.damper is not None:
            y += _wave_law(kd, P, torch.as_tensor(lam), torch.as_tensor(a), on, 0, T, T, S.end[i], torch.device("cpu"), kd.rep.times(S.vel[i])[1], S.after(i)).numpy()
            _add_off(y, kd, S, i, on, T)
        elif n > 0:
            tau = np.arange(n)
            seg = np.zeros(n)
            for b in range(0, n, 8192):
                tt = tau[b:b + 8192]
                seg[b:b + 8192] = (np.exp(np.outer(tt, lam)) @ a).real
            seg *= np.exp(-kd.damp / SR * np.maximum(tau - er, 0))
            seg[:RISE_N] *= 0.5 * (1 - np.cos(np.pi * tau[:RISE_N] / RISE_N))
            y[on:on + n] += seg
        if P.with_start:
            W = kd.start(S.vel[i]) if W_m is None else W_m
            if kd.damper is not None and S.end[i] < W.shape[1]:
                W = kd.damper.release_start(np.asarray(W, float), dose(np.arange(W.shape[1]) - LEAD + int(P.start_delay.get(k, 0)) + P.start_shift.get(i, 0), S.end[i], S.after(i)), S.end[i] + kd.rep.times(S.vel[i])[1])
            w = (np.exp(P.att[k].detach().cpu().numpy())[:, None] * W).sum(0)
            if P.start_cut is not None:
                w = np.where(np.arange(len(w)) - LEAD < P.start_cut, w, 0.0)
            a0 = on - LEAD + int(P.start_delay.get(k, 0)) + P.start_shift.get(i, 0)
            lo, hi = max(a0, 0), min(a0 + len(w), T)
            if hi > lo:
                y[lo:hi] += w[lo - a0:hi - a0]
    if path is not None:
        from scipy.signal import oaconvolve
        y = oaconvolve(y, np.asarray(path, float))[:T]
    if sigma2 > 0:
        y = y + rng.standard_normal(T) * math.sqrt(sigma2)
    return y


def render_gpu(P, S, T, rng, sigma2=0.0, dev=None):
    """As render_draw, the modes on the GPU (one strike at a time); numpy [T]."""
    dev = dev or torch.device("cuda")
    y = torch.zeros(T, dtype=F64, device=dev)
    pitch = 2.0 ** (P.cents / 1200.0)
    for i in range(len(S)):
        k = int(S.key[i])
        kd = key_data(k)
        dec = P.dec[k].detach().cpu().numpy()
        lvl = P.lvl[k].detach().cpu().numpy()
        g = kd.gscale(S.vel[i])
        sw = kd.soft_lr(S.vel[i]) * S.soft[i]
        a = np.zeros(len(kd.f), complex)
        for ci, c in enumerate(kd.clusters):
            ix, L0 = kd.mix[c]
            wv = (rng.standard_normal(L0.shape[1]) + 1j * rng.standard_normal(L0.shape[1])) / np.sqrt(2)
            a[ix] = L0 @ wv * np.sqrt(g[ci] * np.exp(sw[ci] + lvl[ci]))
        mu = P.mu.get(i)
        W_m = None
        if i in P.start_m:
            wt = P.weight[i]
            mu, W_m = one_member(rng, wt, mu, P.start_m[i])
        if mu is not None:
            a = a + np.asarray(mu) * np.exp(0.5 * lvl[[kd.clusters.index(c) for c in kd.cl]]) * _shaped(kd, P)
        on = int(S.on[i])
        rate = kd.rate * np.exp(dec[[kd.clusters.index(c) for c in kd.cl]])
        lam = torch.as_tensor((-rate + 2j * np.pi * kd.f * pitch * _tuned(kd, P)) / SR, dtype=C128, device=dev)
        er = int(min(S.end[i], 1 << 30))
        cut = kd.life(float(rate.min()), er, S.after(i))
        s0 = max(on, 0)
        n = int(min(T, on + cut) - s0)
        if kd.damper is not None:
            y[s0:s0 + n] += _wave_law(kd, P, lam, torch.as_tensor(a, dtype=C128, device=dev), on, s0, max(n, 0), T, S.end[i], dev, kd.rep.times(S.vel[i])[1], S.after(i))
            o = np.zeros(T)
            _add_off(o, kd, S, i, on, T)
            y += torch.as_tensor(o, device=dev)
            n = 0
        Ad = torch.diag(torch.as_tensor(a, dtype=C128, device=dev))
        for c0 in range(s0, s0 + max(n, 0), 1 << 17):
            m = min(1 << 17, s0 + n - c0)
            U = synth_cols(lam, Ad, np.array([on]), np.array([er]), np.array([c0]), m, T, kd.damp, np.array([cut]), dev)[0]
            y[c0:c0 + m] += U.to(C128).sum(0).real
        if P.with_start:
            W = kd.start(S.vel[i]) if W_m is None else W_m
            if kd.damper is not None and S.end[i] < W.shape[1]:
                W = kd.damper.release_start(np.asarray(W, float), dose(np.arange(W.shape[1]) - LEAD + int(P.start_delay.get(k, 0)) + P.start_shift.get(i, 0), S.end[i], S.after(i)), S.end[i] + kd.rep.times(S.vel[i])[1])
            w = (np.exp(P.att[k].detach().cpu().numpy())[:, None] * W).sum(0)
            if P.start_cut is not None:
                w = np.where(np.arange(len(w)) - LEAD < P.start_cut, w, 0.0)
            a0 = on - LEAD + int(P.start_delay.get(k, 0)) + P.start_shift.get(i, 0)
            lo, hi = max(a0, 0), min(a0 + len(w), T)
            if hi > lo:
                y[lo:hi] += torch.as_tensor(w[lo - a0:hi - a0], device=dev)
    y = y.cpu().numpy()
    if sigma2 > 0:
        y = y + rng.standard_normal(T) * math.sqrt(sigma2)
    return y

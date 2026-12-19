"""MAESTRO's music in one channel (step 5 of the loss redesign, 2026-12-16; the brief: scratch/redesign/brief_mm.txt): what a real recording has beside the piano of pianonn/spec_music2.py.

  * the floor (FloorRead, Song.floor_at): per recorded file a smooth spectrum and steady lines (mains hum, a machine), read from the pauses, then free under a prior; the lines are tones in the cost's
    chance term, the rest noise;
  * the microphone's colour: a level over frequency shared by all keys and a gain per file, put on every source (a partial, a body mode, a noise band, a ringing string) at its own frequency;
  * the room (Hall): one exponential tail a frequency on the expected power, the same for every key but for a level offset a key. The expected power of a random diffuse tail h on a sound x is
    E |G * h * x|^2 (t) = int E h(s)^2 |G * x|^2 (t - s) ds: each filter's dry level run through r exp(-r s) times the level. The filters' dry levels are made on a 10 ms grid from the parts' powers
    (the evaluator is not needed): a partial's modes added as waves (coherence()), its attack's rise in it; the ring; each body pulse's energy through each filter; the noise bands;
  * the velocity mapping: a rising curve about the identity, read before everything that takes a velocity. The notes' members are made at the mapped velocity; until the windows are made again what the
    curve has moved since acts to first order, through every partial's, body mode's and noise band's slope by velocity (Song.slopes);
  * the soft pedal's depth: value / 127 to a learnt power;
  * the ring on damped strings held at its start: what a string takes in and how fast it dies are a mix, by how free it is, of the free numbers' and the start's (Ring.energy).

The old paths do not change: every part is a subclass here or a hook in spec_music2 that is off."""
import math

import numpy as np
import torch

from . import spec_cost as sc, spec_eval as ev, spec_gen as sg, spec_music2 as m2

SR, KM, RDT = ev.SR, sg.KM, m2.RDT
F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128
LN10 = math.log(10)

COL_F = 31.25 * 2 ** (np.arange(0, 18) / 2)                                               # Hz: the colour's knots, half an octave apart, 31 Hz .. 11.3 kHz
FL_F = 31.25 * 2 ** (np.arange(0, 18) / 2)                                                # the floor's free knots
ROOM_F = np.array([125, 250, 500, 1000, 2000, 4000, 8000], float)                        # the room's: level and decay; outside them held at the nearest (a guess: the floor hides the room there)
DECAY_F = np.array([187.5, 375, 750, 1500, 3000, 6000], float)                           # Hz, the octaves' middles, and the decays read there (s of T60; scratch/maestro_reads/f.txt)
DECAY_T = np.array([1.90, 1.90, 1.90, 1.75, 1.60, 1.15])
VEL_K = np.array([10, 30, 45, 60, 75, 95, 127], float)                                    # MIDI velocities: the mapping's knots
SD = {"h.bank": 6.0, "h.bank2": 2.0, "h.gain": 30.0, "h.col": 8.0, "h.col2": 3.0, "h.fl": 1.5, "h.ln": 3.0, "h.lev": 3.0, "h.lev2": 2.0, "h.rk": 2.0, "h.dec": 0.05, "h.cents": 3.0, "h.vel": 8.0, "h.vel2": 4.0,
      "h.sq": 0.4, "h.damp": 0.2, "l.law": 3.0}                # the priors' sds (rk and lev the brief's, the rest mine): dB, cents, velocity units, logs; a "2": of the second differences between knots
                                                                                          # (h.bank, h.bank2: the designer's, brief_room.txt 1)
ROOM_FADES = None                # (2026-12-17, brief_room.txt; the owner approved it) T60s (s), e.g. (0.25, 0.5, 1, 2, 4): the room a bank of fixed fades, each with its own level at ROOM_F (h.bank
                                 # [fades, ROOM_F], dB over the direct sound) in place of the one fade's level and decay (h.lev, h.dec). None: one fade, as mm1 and mm2
KEYPLACE = False                 # (2026-12-19, brief_even.txt D1; scripts/spec_maestro.py switches(): keyplace=1) a key's level at the recording's place, h.kd [keys] dB (sd SD["h.kd"]), beside the piano's own level
                                 # of the key, x.kl [keys] dB (sd m2.PRIOR_SD["x.kl"]): their sum scales everything that comes from a strike of the key (its partials, body, noises, key-up, the knock it feeds
                                 # the ring with, and so what it rings and sends to the room), so that x.kl down by c and h.kd up by c leave every cell the same. False: neither, as mm4
SD_KD, SD_KL = 2.0, float("inf")  # dB: the brief's for h.kd (as h.rk); x.kl none (a decision: a prior at 0 would hold the piano at its tables' uneven levels against the levelling; the split
                                 # of what the data sees is then the levelling's and h.kd's prior's; as scratch/keys_even/level_solve.py, which charges the move to the place alone)


def room_fades(m, f):
    """(rates [fades, len(f)] 1 / s of power, levels [fades, len(f)] power over the direct sound) of the room at the frequencies f (numpy), torch on m's device, with the gradient. One fade (ROOM_FADES
    None): its decay from DECAY_T times exp(-h.dec), its level h.lev."""
    f = np.asarray(f, float)
    if "bank" in m.h:
        r = torch.as_tensor(6 * LN10 / np.asarray(ROOM_FADES, float), dtype=F64, device=m.h["bank"].device)[:, None].expand(-1, len(f))
        return r, torch.stack([torch.exp(curve(b, f, ROOM_F) * (LN10 / 10)) for b in m.h["bank"]])
    base = np.interp(np.log2(np.maximum(f, 1)), np.log2(DECAY_F), DECAY_T)
    r = 6 * LN10 / torch.as_tensor(base, dtype=F64, device=m.h["dec"].device) * torch.exp(-curve(m.h["dec"], f, ROOM_F))
    return r[None], torch.exp(curve(m.h["lev"], f, ROOM_F) * (LN10 / 10))[None]


def bank_start(lev, dec, fades, floor=-20.0, dt=0.01, down=20.0):
    """[fades, ROOM_F] dB: the bank nearest one fade (lev, dec at ROOM_F, as h.lev and h.dec) knot by knot: least squares in dB on the energy curve r L exp(-r t), every 10 ms from 0 to where it is `down` dB down (20: where the fit is within a dB; further down
    the fades held at `floor` (brief_room.txt) keep it louder than the one fade: +3.5 dB at 30 dB down, +15 at 60, with mm2's room); no fade under `floor` dB below the knot's total (a bound on each level: a level that starts at nothing has no gradient)."""
    from scipy.optimize import least_squares
    rb = 6 * LN10 / np.asarray(fades, float)
    out = np.zeros((len(fades), len(ROOM_F)))
    for j, f in enumerate(ROOM_F):
        r0 = 6 * LN10 / (float(np.interp(np.log2(f), np.log2(DECAY_F), DECAY_T)) * math.exp(float(dec[j])))
        L0 = 10 ** (float(lev[j]) / 10)
        t = np.arange(0, down / 10 * LN10 / r0, dt)
        e = 10 * np.log10(L0 * r0) - 10 * math.log10(math.e) * r0 * t
        miss = lambda x: 10 * np.log10((10 ** x[:, None] * rb[:, None] * np.exp(-rb[:, None] * t[None])).sum(0)) - e
        lo = np.full(len(fades), math.log10(L0) + floor / 10)
        x0 = np.maximum(np.log10(L0 / len(fades)) + np.zeros(len(fades)), lo + 1e-6)
        x = least_squares(miss, x0, bounds=(lo, np.full(len(fades), math.log10(L0) + 1))).x
        out[:, j] = 10 * x
    return out


def hats(x, knots):
    """(i, u): x between the knots i and i + 1 at the share u; outside: the end knots."""
    x, k = np.asarray(x, float), np.asarray(knots, float)
    i = np.clip(np.searchsorted(k, x, side="right") - 1, 0, len(k) - 2)
    return i, np.clip((x - k[i]) / (k[i + 1] - k[i]), 0, 1)


def curve(v, f, knots):
    """The numbers v at the knots (Hz), straight between them in log frequency, at f (numpy)."""
    i, u = hats(np.log2(np.maximum(f, 1e-3)), np.log2(knots))
    i, u = torch.as_tensor(i, device=v.device), torch.as_tensor(u, dtype=F64, device=v.device)
    return v[i] * (1 - u) + v[i + 1] * u


# ---------------------------------------------------------------- the floor

class FloorRead:
    """A recorded file's floor from its pauses. ys: the stretches [n] (one channel) or [n, channels] where nothing sounds (2026-12-18, brief_mm4.txt: with two channels every frame's power is the mean of
    the channels' powers, the rest as with one). S (one-sided density per Hz of full scale^2) on f: the smooth part; lines [(Hz, mean square)]."""

    def __init__(self, ys, n=24000, over=8.0):
        from scipy.ndimage import median_filter
        w = np.hanning(n)
        if ys[0].ndim == 1:
            X = np.concatenate([np.stack([np.abs(np.fft.rfft(y[a:a + n] * w)) ** 2 for a in range(0, len(y) - n + 1, n // 2)]) for y in ys if len(y) >= n]) * 2 / (SR * (w ** 2).sum())
            under = 0.5772                                                                 # noise's log averages that much under its level; a steady line's does not
        else:                                                                              # two channels: the mean of their powers. Its noise's log averages under its level by the exact mean log of
            Z = np.concatenate([np.stack([np.fft.rfft(y[a:a + n] * w[:, None], axis=0) for a in range(0, len(y) - n + 1, n // 2)]) for y in ys if len(y) >= n])     # [frames, bins, ch]
            X = (np.abs(Z) ** 2).mean(2) * 2 / (SR * (w ** 2).sum())                       # a sum of exponentials whose weights are the eigenvalues of the channels' cross-spectrum over its trace
            Cx = np.einsum("tfa,tfb->fab", Z, Z.conj()) / len(Z)                           # (one channel: Euler's constant, as above; two independent alike: 0.27; the same sound in both: 0.58),
            Cx = np.stack([np.stack([np.convolve(Cx[:, a, b].real, np.ones(21) / 21, "same") + 1j * np.convolve(Cx[:, a, b].imag, np.ones(21) / 21, "same")
                                     for b in range(Cx.shape[2])], 1) for a in range(Cx.shape[1])], 1)      # the cross-spectrum over 21 bins (17.5 Hz)
            lam = np.clip(np.linalg.eigvalsh(Cx), 0, None)
            lam = lam / np.maximum(lam.sum(1, keepdims=True), 1e-300)
            from .spec_cost import gauss_log
            under = -torch.cat([gauss_log(q) for q in torch.as_tensor(lam).split(500)]).numpy()                               # [bins] (2026-12-18, brief_mm4.txt 2: with the constant the mean power's floor read ~1.3 dB high)
        f = np.fft.rfftfreq(n, 1 / SR)
        self.frames = len(X)
        S0 = np.exp(np.log(np.maximum(X, 1e-30)).mean(0))                                  # the mean of the logs: a knock in one frame hardly moves it
        S = S0 * np.exp(under)
        L = 10 * np.log10(S)
        med, low = median_filter(L, 51), f < 60
        med[low] = median_filter(L, 9)[low]                                                # the spectrum falls fast down there
        d, self.lines = L - med, []
        for j in range(40, int(4000 * n / SR)):
            if d[j] >= over and d[j] == d[j - 3:j + 4].max():
                q = slice(j - 2, j + 3)
                self.lines.append((float((f[q] * S[q]).sum() / S[q].sum()), float((S0[q] - 10 ** (med[q] / 10)).clip(min=0).sum() * (f[1] - f[0]))))
        g = 20.0 * 2 ** (np.arange(0, 29) / 3)                                             # the smooth part on a third of an octave's knots: the logs' mean under a triangle, the lines cut off
        lv = []
        for c in g:
            u = np.clip(1 - np.abs(np.log2(np.maximum(f, 1e-3) / c)) * 3, 0, 1)
            lv.append((u * np.minimum(L, med + 3)).sum() / u.sum())
        self.f, self.S = f, 10 ** (np.interp(np.log2(np.maximum(f, 1e-3)), np.log2(g), np.array(lv)) / 10)

    def level(self, gr):
        """[nf] the smooth part's level in the cells of every filter."""
        G2 = np.exp(-((self.f[None] - gr.fc[:, None]) / gr.sf[:, None]) ** 2)
        return (G2 * self.S[None]).sum(1) / np.maximum(G2.sum(1), 1e-300) * (SR / 2) * gr.sf * ev.SQRTPI / SR


def tone_response(gr, f):
    """[nf, len(f)] a steady tone's level in a filter over its mean square."""
    return 0.5 * np.exp(-((np.asarray(f, float)[None] - gr.fc[:, None]) / gr.sf[:, None]) ** 2)


# ---------------------------------------------------------------- the window and the ring

class Window(m2.Window):
    """spec_music2.Window with each strike's MIDI velocity vel0 (vel: the mapped one its notes are made at), the soft pedal's value q0 (0..1) and its file's number."""

    file, vel0, q0, floor = 0, None, None, None
    tint = col = kd_u = None


class Ring(m2.Ring):
    """The ring driven by the uncoloured sound; on damped strings at the start's numbers (n0, ctx0: Song.place) but for two factors of the whole piano (damp [2]: the logs of the one on what a damped string
    takes in and of the one on how fast it dies), under a tight prior."""

    n0 = ctx0 = damp = pdec = None

    def powers(self, p, every=False, raw=False):
        """raw: without the recording's colour and gain (w.col [R], dB)."""
        if raw and self.w.col is not None:
            p = dict(p, kdb=p["kdb"][:len(self.w.row)].double() - self.w.col[self.w.row][:, None])
        return super().powers(p, every)

    def energy(self, n, x, nums, Q, p, parts=("pairs", "knock"), ctx=None, taps=None):
        n0 = self.n0 if self.n0 is not None else {k: v.detach() for k, v in n.items()}
        rb = self.rate
        d = self.freedom(x)[self.kof_t]
        rho = self.release(nums)[self.kof_t]
        v = torch.exp(x["spd"] + x["spk_all"])[self.kof_t]
        rho = rho * v + 2 * rb * (1 - v.clamp(max=1.0))
        if RING_DECAY == "own":                                                            # a string ringing with its damper off dies as when struck (its partial's own rate)
            free = 2 * rb
        elif RING_DECAY == "string":                                                       # ... and by the factor the strikes learn on it (pp.dec, set by Song.place, no gradient from here)
            free = 2 * rb * self.pdec
        else:
            free = 2 * rb * torch.exp(n["rdg"][0] + n["rdk"][self.kof_t, 0])
        one = dict(intake=1.0, decay=1.0)
        c1, c0 = ctx or one, self.ctx0 or one
        fi, fd = (1.0, 1.0) if self.damp is None else torch.exp(self.damp)
        eff = d * free[:, None] * c1["decay"] + (1 - d) * rho[:, None] * c0["decay"] * fd
        dt = RDT / SR
        In, I0 = (torch.zeros(len(self.f), self.nt, dtype=F64, device=self.dev) for _ in range(2))
        if "pairs" in parts and len(self.use):
            c = self.use
            b = self.pb[c]
            S = self.powers(p, raw=True)
            gap = self.gap[c]
            if GAP_GRAD and "cents_all" in x:                                              # the gap at the present tuning, with its gradient (the pairs as place() chose them)
                f = torch.as_tensor(self.f0, dtype=F64, device=self.dev) * m2.tuned(x["cents_all"][self.kof_t], x["strc_all"][self.kof_t], self.pn, self.pB)
                gap = (f[self.pa[c]] - f[b]).abs()

            def way(n):
                ls = n["rg"] + n["rk"][self.kof_t[b]] + n["rkp"][self.kpi[c]] + n["rp"][self.ci[c]]
                return torch.exp(ls) * 2 * rb[b] / (1 + (gap / (torch.exp(n["rw"]) * rb[b] / ev.TWO_PI)) ** 2)
            g, g0 = way(n), way(n0)
            for q in torch.arange(len(c), device=self.dev).split(max(int(2e7 // self.nt), 1)):
                z = S[self.src_l[q]] * dt
                In = In.index_add(0, b[q], g[q][:, None] * z)
                I0 = I0.index_add(0, b[q], g0[q][:, None] * z)
        if "knock" in parts and self.w.S:
            D = self.knocks(nums, Q)[torch.as_tensor(self.w.pair, device=self.dev)]
            t = (self.w.ont.detach().cpu().numpy() * SR - self.g0) / RDT
            ok = np.nonzero((t >= 0) & (t < self.nt - 1))[0]
            if len(ok):
                o = torch.as_tensor(ok, device=self.dev)
                Dp = D[o][:, self.fj] * (1 - self.fu) + D[o][:, self.fj + 1] * self.fu
                if getattr(self.w, "kd_u", None) is not None:                               # KEYPLACE: the knock is the struck key's sound: its level (x.kl + h.kd) on it
                    Dp = Dp * torch.exp(self.w.kd_u[torch.as_tensor(self.w.ki[ok], device=self.dev)] * (LN10 / 10))[:, None]
                sk = torch.as_tensor(self.sk[ok], device=self.dev)
                own = sk[:, None] != self.kof_t[None]
                at = torch.as_tensor(np.ceil(t[ok]).astype(int), device=self.dev)

                def hit(n):
                    return torch.exp(n["kg"] + n["ks"] * self.oct[None] + n["kk"][self.kof_t][None] + n["kp"][sk][:, self.kof_t])
                In = In.index_add(1, at, (hit(n) * Dp * own).T)
                I0 = I0.index_add(1, at, (hit(n0) * Dp * own).T)
        if taps is not None:
            taps["in"] = (d * In + (1 - d) * I0 * fi).detach()
        In = d * In * c1["intake"] + (1 - d) * I0 * c0["intake"] * fi
        C = torch.cumsum(eff * dt, 1)
        C = C - C[:, :1]
        return torch.exp(torch.logcumsumexp(torch.log(In.clamp(min=1e-290)) + C, 1) - C)

    def lines(self, f):
        """RING_TUNING ("start"): which partials ring each other and their gaps from the untuned strings (the Steinway's: a tuned piano's coincidences kept; the music gives a key's tuning to
        about a cent, the ring needs 0.2-0.4 cents), where each ringing partial sounds (the filters, the knock) at the tuned frequency f. None: all from f, as mm1."""
        if RING_TUNING != "start":
            return super().lines(f)
        super().lines(self.f0)
        dev, gr = self.dev, self.gr
        T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=F64, device=dev)
        self.f = np.asarray(f, float)
        x = np.clip(np.log2(np.maximum(self.f, 1) / m2.KN_F[0]) * 12, 0, len(m2.KN_F) - 1 - 1e-9)
        self.fj, self.fu = torch.as_tensor(x.astype(int), dtype=torch.int64, device=dev), T(x - x.astype(int))
        self.oct = T(np.log2(np.clip(self.f, *m2.KN_READ) / 3000.0))
        fc, sf = gr.fc_t.double(), T(gr.sf)
        self.H = 0.5 * torch.exp(-((T(self.f)[None] - fc[:, None]) / sf[:, None]) ** 2)
        return self

    def levels(self, E):
        tint = self.w.tint
        return super().levels(E if tint is None else E * 10 ** (tint["part"] / 10)[:, None])


# ---------------------------------------------------------------- the room

COH_T = np.concatenate([np.arange(0, 400) * 0.010 + 0.005, 4.0 + np.arange(0, 200) * 0.040 + 0.020])      # s after the hammer: the middles of coherence()'s bins


def coherence(ks, v, tau):
    """[ncl, len(COH_T)] float32: log of a partial's mean power (its modes added as waves, the attack's rise (1 - exp(-t / tau))^n on them, the members by weight) over the sum of its modes' powers,
    averaged over each bin. What Ring.powers() leaves out: modes that start against each other, beats."""
    a, w = ks.members(v)
    out = np.zeros((ks.ncl, len(COH_T)), np.float32)
    ta = (COH_T[:400, None] + (np.arange(4) + 0.5)[None] / 4 * 0.010 - 0.005).ravel()
    tb = (COH_T[400:, None] + (np.arange(8) + 0.5)[None] / 8 * 0.040 - 0.020).ravel()
    n = max(sg.FORM["rise"], 0)
    for c, m in enumerate(ks.modes):
        r, f = ks.rate[m], ks.f[m]
        x = a[:, m] * np.sqrt(w)[:, None]
        e = (np.abs(x) ** 2).sum(0)
        q = []
        for t, k in ((ta, 4), (tb, 8)):
            E = np.exp(((r.min() - r)[:, None] + 2j * np.pi * (f - f[0])[:, None]) * t[None])     # the slowest mode's fall taken out of both
            pc = (np.abs(x @ E) ** 2).sum(0) * (1 - np.exp(-t / tau)) ** (2 * n)
            pi = e @ np.abs(E) ** 2
            q.append(np.log(np.maximum(pc.reshape(-1, k).mean(1), 1e-300) / np.maximum(pi.reshape(-1, k).mean(1), 1e-300)))
        out[c] = np.concatenate(q)
    return np.clip(out, -12, 3)


_COH, COH_V = {}, 4.0


class Hall:
    """The room of a song: its level in every cell from the window's rows p, noises and ringing energy E (spec_music2.Song.hall), on the ring's 10 ms grid."""

    def __init__(self, song):
        self.s, self._c, self.now, self.hold = song, None, None, None                      # now, hold: its level at the last call and what of a steady sound it is, for the bias
        gr, dev = song.gr, song.gr.dev
        if not hasattr(gr, "_hall"):
            T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=F64, device=dev)
            t = np.arange(0, int(0.4 * SR), 2) / SR                                        # 0.4 s of a body pulse, to 6 kHz
            nu = np.arange(2.0, 6000.0, 4.0)
            z = nu[:, None] + (np.arange(16) + 0.5)[None] / 4 - 2                          # a filter's response: its mean over a step of 4 Hz
            G2 = np.stack([np.exp(-((z - c) / s) ** 2).mean(1) for c, s in zip(gr.fc, gr.sf)])
            gr._hall = dict(t=T(t), G2=T(G2) * 4.0, dft=torch.exp(torch.complex(torch.zeros(1, 1, dtype=F64, device=dev), -ev.TWO_PI * T(t)[:, None] * T(nu)[None])).to(C64) / SR,
                            sd=T(1 / (ev.TWO_PI * gr.sf) / math.sqrt(2)), fi=torch.as_tensor(gr.fi, dtype=torch.int64, device=dev), ct=T(gr.t))
        self.g = gr._hall

    def coh(self):
        """[the window's curves, bins] its coherence table on the card (made once a (key, velocity) in main memory)."""
        w = self.s.win
        if self._c is None:
            near = lambda v: float(min(max(COH_V * round(v / COH_V), 4.0), 124.0))          # a table for the velocities round it: made for each alone they took minutes a run, and they change slowly
            for k, v in w.pairs:
                if (k, near(v)) not in _COH:
                    _COH[(k, near(v))] = torch.as_tensor(coherence(w.st[k], near(v), self.s.taus[(k, v)]))
            self._c = torch.cat([_COH[(k, near(v))] for k, v in w.pairs]).to(w.dev).float()
        return self._c

    def struck(self, m, p, kw):
        """[the piano's partials, nt] the struck partials' power on the grid, coloured, times kw [the piano's partials] (the room's offset by key)."""
        R, w = self.s.ring, self.s.win
        kdb = p["kdb"][R.first, :w.Ut.shape[1]].double()
        h = torch.tensor([0.0, 0.25, 0.5, 0.75], dtype=F64, device=R.dev)
        fine = lambda a: torch.cat([(a[:, :-1, None] + (a[:, 1:] - a[:, :-1])[:, :, None] * h).reshape(len(a), -1), a[:, -1:]], 1)
        rs = w.r_s
        U, kdb = fine(w.Ut[rs]), fine(kdb)
        r0 = R.r0 * torch.exp(m.pp["dec"])[R.r_p][:, None]
        e0 = R.e0 * torch.exp(2 * m.pp["shp"][R.r_p][:, None] * w.tilt[w.r_part])
        L = m2.log_modes(e0, r0, U) + kdb * (LN10 / 10) + torch.log(kw)[R.r_p][:, None]
        last = 4 * (w.nUt[rs] - 1)[:, None]
        rm = torch.where(e0 > 0, r0, torch.full_like(r0, 1e9)).min(1).values[:, None]
        tg = torch.as_tensor(R.tg, dtype=F64, device=R.dev)
        C, cu = self.coh(), w.r_curve
        out = torch.zeros(len(R.f), R.nt, dtype=F64, device=R.dev)

        def piece(Lq, q):
            since = tg[None] - w.ont[rs[q]][:, None]
            tau = torch.clamp(since, min=0)
            j = torch.minimum(torch.clamp(torch.searchsorted(U[q].contiguous(), tau.contiguous(), right=True) - 1, min=0), last[q])
            j1 = torch.minimum(j + 1, last[q])
            a, b = torch.gather(U[q], 1, j), torch.gather(U[q], 1, j1)
            u = torch.where(b > a, (tau - a) / torch.where(b > a, b - a, torch.ones_like(a)), torch.zeros_like(a))
            v = torch.gather(Lq, 1, j) * (1 - u) + torch.gather(Lq, 1, j1) * u - 2 * rm[q] * torch.clamp(tau - a, min=0) * (j == last[q])
            bi = torch.where(tau < 4.0, tau / 0.010, 400 + (tau - 4.0) / 0.040).long().clamp(max=C.shape[1] - 1)
            return torch.where(since >= 0, torch.exp(v + torch.gather(C[cu[q]], 1, bi)), torch.zeros_like(v))
        for q in torch.arange(w.R, device=R.dev).split(max(int(5e6 // R.nt), 1)):
            out = out.index_add(0, R.r_p[q], m2._again(piece, L[q], q))
        return out

    def bodies(self, ew):
        """[nf, nt] the body pulses' level on the grid: each pulse's energy through each filter, put at its middle. ew [events]: the room's offset of its key."""
        g, R, e = self.g, self.s.ring, self.s.win.ev_src
        t, dev = g["t"], R.dev
        a = torch.polar(10 ** (e["db"] / 20), e["ph"]).to(C64)
        y = a @ torch.exp(torch.complex(-e["rate"][:, None] * t, ev.TWO_PI * e["f"][:, None] * t)).to(C64) * ((1 - torch.exp(-t[None] / e["tau"][:, None])) ** max(sg.FORM["rise"], 0)).float()
        if e["bc"] is not None:                                                            # the strikes' own gain curve (they come first)
            kt = torch.as_tensor(sg.BODY_KT, dtype=F64, device=dev)
            j = torch.clamp(torch.searchsorted(kt, t, right=True) - 1, 0, len(kt) - 2)
            u = torch.clamp((t - kt[j]) / (kt[j + 1] - kt[j]), 0, 1)
            c = 10 ** ((e["bc"][:, j] * (1 - u) + e["bc"][:, j + 1] * u) / 20)
            y = torch.cat([y[:len(c)] * c.float(), y[len(c):]])
        X = y @ g["dft"]
        En = ((X.real ** 2 + X.imag ** 2).double() * ew[:, None]) @ g["G2"].T              # [events, nf] the energy through each filter
        with torch.no_grad():
            pw = (y.real ** 2 + y.imag ** 2).double()
            mid = (pw @ t) / pw.sum(1).clamp(min=1e-300)
            at = ((torch.as_tensor(e["t"], dtype=F64, device=dev) + mid) * SR - R.g0) / RDT
            j = torch.floor(at).long()
            u = at - j
        out = torch.zeros(self.s.gr.nf, R.nt, dtype=F64, device=dev)
        for q, s in ((j, 1 - u), (j + 1, u)):
            k = (q >= 0) & (q < R.nt)
            out = out.index_add(1, q[k], (En[k] * s[k][:, None]).T * (SR / RDT))
        return out

    def noises(self, noise, ews):
        """[NB, nt] the noise bands' variance on the grid, every event's hats smoothed over the step and the band's own spread. ews: per list of events its offsets."""
        R = self.s.ring
        dev, V = R.dev, torch.zeros(sg.NB * R.nt, dtype=F64, device=R.dev)
        s = np.sqrt(np.asarray(sg.band_sd()) ** 2 + (0.5 * RDT / SR) ** 2)
        for (te, var, kn), ew in zip(noise, ews):
            if not len(te):
                continue
            var = var.double() * ew[:, None, None]
            te_, pre, post = torch.as_tensor(te, dtype=F64, device=dev), 0.10, float(kn[-1]) + 0.10
            n = int((pre + post) * SR / RDT) + 1
            j = torch.floor(((te_ - pre) * SR - R.g0) / RDT).long()[:, None] + torch.arange(n, device=dev)[None]
            t = (j.double() * RDT + R.g0) / SR - te_[:, None]
            e, i = torch.nonzero((j >= 0) & (j < R.nt), as_tuple=True)
            for b in range(sg.NB):
                H = sg.hat_basis(t[e, i], torch.full((len(e),), float(s[b]), dtype=F64, device=dev), kn)
                V = V.index_add(0, b * R.nt + j[e, i], (H * var[e, b]).sum(1))
        return V.view(sg.NB, R.nt)

    def dry(self, m, p, noise, E):
        """[nf, nt] every filter's dry level on the grid, the keys' offsets in it."""
        s, R, w = self.s, self.s.ring, self.s.win
        kw = torch.exp(m.h["rk"] * (LN10 / 10))                                            # the piano's keys (m.keys: R.keys)
        L = R.H @ (self.struck(m, p, kw[R.kof_t]) + E * (kw[R.kof_t] * 10 ** (w.tint["part"] / 10))[:, None])
        sk = kw[torch.as_tensor(R.sk, device=R.dev)]
        up = sk[torch.as_tensor(w.keyups, device=R.dev)]
        L = L + self.bodies(torch.cat([sk, up, sk.new_ones(len(w.ev_src["t"]) - w.S - len(up))]))
        ews = [sk] + ([up] if len(up) else [])
        return L + s.noise.cb @ self.noises(noise, ews + [sk.new_ones(len(q[0])) for q in noise[len(ews):]])

    def rate(self, m):
        """[fades, nf] 1 / s: each fade's decay of power."""
        return room_fades(m, self.s.gr.fc)[0]

    def level(self, m):
        """[nf] the room over the direct sound, power: the sum of the fades' levels."""
        return room_fades(m, self.s.gr.fc)[1].sum(0)

    def grid(self, m, p, noise, E):
        """[nf, nt] the room's level on the grid: the dry level spread as the filter's window spreads it, then the tail (both as one product in frequency)."""
        L = self.dry(m, p, noise, E)
        n, dt = 1 << int(math.ceil(math.log2(2 * L.shape[1]))), RDT / SR
        om = ev.TWO_PI * torch.fft.rfftfreq(n, dt, device=L.device, dtype=F64)
        z = torch.polar(torch.ones_like(om), -om * dt)[None]
        K = 0.0
        for r, k in zip(*room_fades(m, self.s.gr.fc)):                                      # each fade's weights (their sum 1) times its level: one product in frequency for all
            a = torch.exp(-r[:, None] * dt)
            K = K + k[:, None] * (1 - a) / (1 - a * z)
        K = K * torch.exp(-(om[None] * self.g["sd"][:, None]) ** 2 / 2)
        return torch.fft.irfft(torch.fft.rfft(L, n, dim=1) * K, n, dim=1)[:, :L.shape[1]].clamp(min=0)

    def __call__(self, m, p, Q, noise, E):
        y, R, fi = self.grid(m, p, noise, E), self.s.ring, self.g["fi"]
        self.hold = self.level(m).detach()[fi]
        x = (self.g["ct"] * SR - R.g0) / RDT
        j = torch.clamp(torch.floor(x).long(), 0, R.nt - 2)
        u = torch.clamp(x - j, 0, 1)
        return y[fi, j] * (1 - u) + y[fi, j + 1] * u


def tail_of(gr, E, rate, level):
    """[ntot] the same tail run over every cell of a level E [ntot] (the hall's known answer; rate, level [nf]; or [fades, nf]: the fades' tails added)."""
    if rate.dim() == 2:
        return sum(tail_of(gr, E, r, k) for r, k in zip(rate, level))
    out = torch.zeros_like(E)
    for h in np.unique(gr.hop):
        F_ = np.nonzero(gr.hop == h)[0]
        n, Ft = int(gr.ncell[F_[0]]), torch.as_tensor(F_, device=E.device)
        ix = torch.as_tensor(gr.base[F_][:, None] + np.arange(n)[None], device=E.device)
        r = rate[Ft][:, None] * float(h) / SR
        k = torch.arange(n, device=E.device, dtype=F64)[None] * r
        out[ix] = torch.exp(torch.logcumsumexp(torch.log(E[ix].clamp(min=1e-290)) + k, 1) - k) * (1 - torch.exp(-r)) * level[Ft][:, None]
    return out


# ---------------------------------------------------------------- the numbers

class Numbers(m2.Numbers):
    """spec_music2.Numbers for another piano, with the recording's group "h": gain [files] dB, col [COL_F] dB, fl [files, FL_F] dB and ln [files, lines] dB about the floor as read, lev [ROOM_F] the room's
    level (dB over the direct sound), dec [ROOM_F] a log factor on its decay time, rk [keys] dB, cents [files], vel [VEL_K] velocity units, sq [1] the log of the power on the soft pedal's depth,
    damp [2] the damped strings' ring (Ring)."""

    def __init__(self, nums, keys_all, ring, dev, floors, lev=-3.0, soft_late=False):
        """floors: [FloorRead], one a file. soft_late: a free number a partial for the late part under the soft pedal (sf.late, dB at full)."""
        self.soft_late = soft_late
        self.floors, nl = floors, max(len(f.lines) for f in floors)
        z = lambda *n: torch.zeros(*n, dtype=F64, device=dev)
        self.h = dict(gain=z(len(floors)), col=z(len(COL_F)), fl=z(len(floors), len(FL_F)), ln=z(len(floors), nl), lev=z(len(ROOM_F)) + lev, dec=z(len(ROOM_F)), rk=z(len(keys_all)),
                      cents=z(len(floors)), vel=z(len(VEL_K)), sq=z(1), damp=z(2))
        if ROOM_FADES:                                                                     # the bank in place of the one fade (each fade at lev less its share)
            del self.h["lev"], self.h["dec"]
            self.h["bank"] = z(len(ROOM_FADES), len(ROOM_F)) + lev - 10 * math.log10(len(ROOM_FADES))
        if KEYPLACE:
            self.h["kd"] = z(len(keys_all))
        super().__init__(nums, keys_all, ring, dev, another=True)

    def leaves(self):
        if self.soft_late and "late" not in self.sf:
            self.sf["late"] = torch.zeros_like(self.sf["part"])
        if KEYPLACE and "kl" not in self.x:                                                # the piano's own level of a key (KEYPLACE)
            self.x["kl"] = torch.zeros(len(self.keys), dtype=F64, device=self.dev)
        super().leaves()
        for q in self.h:
            self.h[q] = self.h[q].detach().clone().requires_grad_(True)
            self.t["h." + q] = self.h[q]
        if FREE_LAW:                                                                       # the damper's law of every damped key (spec_gen's tables, the Steinway's) free, held at its start
            for q, v in self.nums.p.items():
                if q.startswith("ldb"):
                    v.requires_grad_(True)
                    self.t["l." + q] = v
        return self

    def window(self, w):
        x, pp, sf = super().window(w)
        return dict(x, cents=x["cents"] + self.h["cents"][w.file], cents_all=self.x["cents"] + self.h["cents"][w.file], strc_all=self.x["strc"]), pp, sf

    def mapped(self, v):
        """The velocities v (numpy) mapped, with the gradient; rising everywhere (a slope under 0.2 counts as 0.2); past the end knots on the end slopes; within 1 to 127."""
        k = torch.as_tensor(VEL_K, dtype=F64, device=self.dev)
        sl = (1 + torch.diff(self.h["vel"]) / torch.diff(k)).clamp(min=0.2)
        y = torch.cat([k[:1] * 0, torch.cumsum(sl * torch.diff(k), 0)])
        y = y + (k + self.h["vel"] - y).mean()
        i = torch.as_tensor(hats(v, VEL_K)[0], device=self.dev)
        return (y[i] + sl[i] * (torch.as_tensor(np.asarray(v, float), dtype=F64, device=self.dev) - k[i])).clamp(1.0, 127.0)

    def start(self):
        """The numbers as they are now are what the priors and the ring on damped strings hold to."""
        self.__dict__.pop("at0", None)
        self.h0 = {q: v.detach().clone() for q, v in self.h.items()}
        self.sf0 = {q: v.detach().clone() for q, v in self.t.items() if q.startswith("sf.")}
        self.law0 = {q: v.detach().clone() for q, v in self.t.items() if q.startswith("l.")}
        self.net0 = self.net["rnet"].detach().clone() if self.net else None
        super().prior()
        return self

    def prior(self, sd=None):
        S = m2.PRIOR_SD | SD | (sd or {})
        out = super().prior(sd)
        if NEIGHBOURS:
            out = out + self.neighbours(S, *NEIGHBOURS)
        for q, v in getattr(self, "law0", {}).items():                                     # FREE_LAW: dB about the Steinway's law
            if q in self.t:
                out = out + (((self.t[q] - v) / S["l.law"]) ** 2).sum() / 2
        if FREE_LAW and NEIGHBOURS and getattr(self, "law0", None):                             # a rare key's damper follows its neighbours' (by hold and partial number)
            out = out + self.law_neighbours(S, *NEIGHBOURS)
        if RING_HOLD:
            out = out + self.ring_hold(RING_HOLD)
        if LATE_SD:
            out = out + self.late_prior()
        if NOISE_NB:
            out = out + self.noise_prior(NOISE_NB)
        for q, v in self.sf0.items():                                                    # held at what the single notes and the earlier music gave, not at nothing
            out = out + ((((self.t[q] - v) / S[q]) ** 2).sum() - ((self.t[q] / S[q]) ** 2).sum()) / 2
        for q, v in self.h.items():
            if q == "kd":                                                                  # KEYPLACE: h.kd's prior is the levelling's alone (scripts/spec_maestro.py level_solve); it takes no step
                continue
            out = out + (((v - self.h0[q]) / S[f"h.{q}"]) ** 2).sum() / 2
            if f"h.{q}2" in S:
                out = out + ((torch.diff(v - self.h0[q], 2) / S[f"h.{q}2"]) ** 2).sum() / 2
        return out


    def late_prior(self):
        """LATE_SD > 0 (brief_room.txt 3): every key's strike noise at its knots from LATE_FROM s on, at the tables' velocities, held at at0["late.ns"] (dB) by LATE_SD dB."""
        if not LATE_SD or "late.ns" not in getattr(self, "at0", {}):
            return 0.0
        d = 10.0 * (noise_out(self.nums, self.keys, late=True) - self.at0["late.ns"])
        return (d ** 2).sum() / LATE_SD ** 2 / 2

    def noise_prior(self, sn):
        """NOISE_NB (brief_even.txt D4): every key's noise outputs (noise_out, dB, by velocity, band and knot) less the straight line through its up to six nearest keys' (line_w), by sd sn dB."""
        X = 10.0 * noise_out(self.nums, self.keys)                                         # [keys, FV, ..] dB
        W = torch.as_tensor(line_w(len(self.keys)), dtype=X.dtype, device=X.device)
        d = X - torch.einsum("ij,j...->i...", W, X)
        return (d ** 2).sum() / sn ** 2 / 2

    def ring_hold(self, f):
        """The ring's numbers held at their start by f x their sds (m2.RING_SD; RING_SD_MORE for those it gave none), m2's own prior on them taken out."""
        out = 0.0
        for n, sd in (m2.RING_SD | RING_SD_MORE).items():
            q = "ring." + n
            if q in self.t and q in self.at0:
                d2 = ((self.t[q] - self.at0[q]) ** 2).sum()
                out = out + d2 / (f * sd) ** 2 / 2 - (d2 / sd ** 2 / 2 if n in m2.RING_SD else 0.0)
        return out

    def law_neighbours(self, S, sn, far):
        """FREE_LAW with NEIGHBOURS: each damped key's move of its law from the Steinway's (dB, [holds, partials, knots], by index) held at its damped neighbours' mean move by sn x SD["l.law"] and at
        nothing by far x it; the plain prior on it (in prior()) taken out where a neighbour has the entry."""
        ks = sorted(int(q[5:]) for q in self.law0 if q in self.t)
        D = [self.t[f"l.ldb{k}"] - self.law0[f"l.ldb{k}"] for k in ks]
        sh_ = [max(d.shape[i] for d in D) for i in range(3)]
        X = torch.stack([torch.nn.functional.pad(d, (0, sh_[2] - d.shape[2], 0, sh_[1] - d.shape[1], 0, sh_[0] - d.shape[0])) for d in D])
        M = torch.stack([torch.nn.functional.pad(torch.ones_like(d), (0, sh_[2] - d.shape[2], 0, sh_[1] - d.shape[1], 0, sh_[0] - d.shape[0])) for d in D])
        s0 = S["l.law"]
        num, cnt = torch.zeros_like(X), torch.zeros_like(X)
        K = len(ks)
        for d in (-2, -1, 1, 2):
            a, b = max(0, -d), min(K, K - d)
            num[a:b] = num[a:b] + (X * M)[a + d:b + d]
            cnt[a:b] = cnt[a:b] + M[a + d:b + d]
        has = (cnt > 0).to(X.dtype) * M
        nb = num / cnt.clamp(min=1)
        return (has * ((X - nb) ** 2 / (sn * s0) ** 2 + X ** 2 / (far * s0) ** 2 - X ** 2 / s0 ** 2)).sum() / 2

    def neighbours(self, S, sn, far):
        """What NEIGHBOURS changes in the prior: every key's tables (r.s, r.c, r.k; a partial by its number) and its key vector's move from the start (n.ek) are held at the mean of up to two
        keys either side, by sd sn x the old prior's sd, and at nothing (the old place) by far x it; an entry no neighbour has keeps the old prior. The old prior on them is taken out here."""
        out = 0.0
        D = [-2, -1, 1, 2]

        def term(X, M, s0):
            """X [K, ...] (keys in order, padded), M [K, ...] 1 where the entry is."""
            num, cnt = torch.zeros_like(X), torch.zeros_like(X)
            K = X.shape[0]
            for d in D:
                a, b = max(0, -d), min(K, K - d)
                num[a:b] = num[a:b] + (X * M)[a + d:b + d]
                cnt[a:b] = cnt[a:b] + M[a + d:b + d]
            has = (cnt > 0).to(X.dtype) * M
            nb = num / cnt.clamp(min=1)
            return (has * ((X - nb) ** 2 / (sn * s0) ** 2 + X ** 2 / (far * s0) ** 2 - X ** 2 / s0 ** 2)).sum() / 2
        keys = self.keys
        if all(f"r.c{k}" in self.t for k in keys):
            st = S["table"]
            for kind in ("s", "k"):
                X = torch.stack([self.t[f"r.{kind}{k}"] for k in keys])
                out = out + term(X, torch.ones_like(X), st)
            n = [self.t[f"r.c{k}"].shape[0] for k in keys]
            X = torch.stack([torch.cat([self.t[f"r.c{k}"], self.t[f"r.c{k}"].new_zeros(max(n) - n[i], *self.t[f"r.c{k}"].shape[1:])]) for i, k in enumerate(keys)])
            M = torch.stack([torch.cat([torch.ones_like(self.t[f"r.c{k}"]), self.t[f"r.c{k}"].new_zeros(max(n) - n[i], *self.t[f"r.c{k}"].shape[1:])]) for i, k in enumerate(keys)])
            out = out + term(X, M, st)
        if "n.ek" in self.t and hasattr(self, "at0") and "n.ek" in self.at0:
            dX = self.t["n.ek"] - self.at0["n.ek"]
            order = torch.as_tensor([self.nums.kix[k] for k in keys], device=self.dev)
            dX = dX[order].double()
            out = out + term(dX, torch.ones_like(dX), S["n.ek"])
        return out


LATE_SD = 0.0                    # dB (2026-12-17, brief_room.txt 3, the designer): > 0, the strike noise's late knots held at their start (Numbers.late_prior); 0: off, as mm2
LATE_FROM = 0.064                # s: the knots held
NOISE_NB = 0.0                   # dB (2026-12-19, brief_even.txt D4): > 0, every key's noise outputs held at the line through its neighbours' (Numbers.noise_prior); 0: off, as mm4


def line_w(n, h=3):
    """[n, n]: (line_w @ y)[i] the straight line through the up to 2h nearest of n keys (i itself left out; at the ends the 2h + 1 keys at that end without i), least squares, read at i
    (scratch/keys_even/level_solve.py line_dev's: y less this)."""
    W = np.zeros((n, n))
    for i in range(n):
        j = np.array([q for q in range(i - h, i + h + 1) if q != i and 0 <= q < n])
        if i < h:
            j = np.arange(0, 2 * h + 1)[np.arange(0, 2 * h + 1) != i]
        if i > n - h - 1:
            j = np.arange(n - 2 * h - 1, n)[np.arange(n - 2 * h - 1, n) != i]
        A = np.stack([np.ones(len(j)), j - i], 1)
        W[i, j] = np.linalg.pinv(A)[0]                                                     # the line's value at i: the intercept
    return W


def noise_out(nums, keys, late=False):
    """[keys, FV, NB * (NKS + NKU)] the notes' network and tables' noise outputs (network units, 10 dB; strike's then key-up's) of every key at the tables' velocities (where the tables are exact), with
    the gradient; late: [keys, FV, NB, the strike's knots from LATE_FROM on] only."""
    M, ki = nums.M, torch.as_tensor([nums.kix[k] for k in keys], device=nums.dev)
    a, b = 2 + 2 * M, 2 + 2 * M + sg.NB * (sg.NKS + sg.NKU)
    o = []
    for j, v in enumerate(sg.FV):
        vf = torch.as_tensor(sg.vel_feats([float(v)] * len(keys)), dtype=F32, device=nums.dev)
        o.append(nums.strike(torch.cat([nums.ek[ki], vf], 1)).double()[:, a:b] + torch.stack([nums.r["s" + str(k)][j, a:b] for k in keys]))
    o = torch.stack(o, 1)
    if not late:
        return o
    ks = sg.NOISE_KS[1:-1] >= LATE_FROM - 1e-9
    return o[..., :sg.NB * sg.NKS].reshape(len(keys), len(sg.FV), sg.NB, sg.NKS)[..., torch.as_tensor(ks, device=nums.dev)]


FREE_LAW = False                 # (2026-12-17, brief_faults F4) the damper's law of each damped key (dB at the damper's clock knots, per hold and partial; spec_gen's ldb tables, read from the Steinway's takes)
                                 # free under a prior of SD["l.law"] dB about the Steinway's: after mm1 the sound after a release falls slower than the recording's, more the longer after it, in every band, and
                                 # the piano's damper speed and the room's tail are at their best (scratch/faults/scan4.log). False: fixed, as mm1
RING_DECAY = None                # (2026-12-17, the designer) "own": a free string's ring dies at its partial's own rate (2 rb; rdg[0], rdk[:, 0] out of the model); "string": times exp(pp.dec);
                                 # None: rb times the free numbers exp(rdg[0] + rdk[key, 0]), as mm1 (they went to x0.11 .. x27 by key)
RING_TUNING = None               # (2026-12-17, the designer) "start": the ring's pairs and gaps from the untuned strings (Ring.lines); None: from the tuning, as mm1
GAP_GRAD = False                 # (2026-12-17, the designer, F7) the ring's gap between two strings' partials at the present tuning with its gradient (the tuning charged for the coincidences it makes and
                                 # breaks); False: as mm1, the gap of the tuning at place(), no gradient
RING_HOLD = 0.0                  # (2026-12-17, the designer, F7) > 0: the ring's numbers held at their start by this times their sds (RING_SD, and RING_SD_MORE for those m2 gave none); 0: as mm1
RING_SD_MORE = dict(rg=6.0, kg=5.0 * math.log(10) / 10, ks=1.0)                           # mine: rg as rk, kg as kk (log energy), ks a log factor an octave
NEIGHBOURS = None                # (sn, far) (2026-12-17, brief_faults F5; the owner, 2026-12-16: "whatever difference/adaptation was learnt for key 25 could be extapolated to key 21"): a key's tables and
                                 # key vector held at their neighbours' mean move by sn x their old sd, and at their start by far x it (Numbers.neighbours). None: off, as mm1


# ---------------------------------------------------------------- the song

VG = np.arange(1.0, 128.0, 3.0)
MOST = 2.5e7                     # members' rows x knots that are sure to fit the card with what a step makes of them: over it the pedal's messages are thinned more (Window.tol, 0.25 dB; up to 1.02 dB)
BUSY = 8e6                       # members' rows x knots from which a window's workings are in single precision and made again for the gradient (spec_music2.BIG, 2e7: a window just under it took more than
                                 # the densest: 415 strikes did not fit)
_LV = {}


def member_levels(ks):
    """[velocities VG, ncl] dB: a partial's power in the members by velocity (the bank's; a found row's as found)."""
    if ks.k not in _LV:
        o = np.zeros((len(VG), ks.ncl))
        nb, K0 = len(ks.kd.clusters), len(ks.kd.f)
        for i, v in enumerate(VG):
            p = np.asarray(ks.kd.rep.power(float(v)), float)
            assert len(p) == nb, "power(): a number a partial"
            for c, md in enumerate(ks.modes):
                if md[0] >= K0:
                    vdb = next(vd for ix, vd in ks.extra if ix[0] == md[0])
                    o[i, c] = 10 * math.log10(max(float((np.abs(sg.found_amp(vdb, float(v))) ** 2).sum()), 1e-30))
                else:
                    o[i, c] = 10 * math.log10(max(float(p[c]), 1e-30))
        _LV[ks.k] = o
    return _LV[ks.k]


EVEN = False                                                                              # Song.draw's room: evened (Even) or one random tail as it falls
JITTER = 0.0                     # s (2026-12-17, brief_faults F1): the sd of what is left of a note time's error after the times are found; > 0: the strikes' expected level is the average over a note
                                 # time off by N(0, JITTER) (Song.spread), the cost no longer asking the start's levels to stand in for it. 0: off, as mm1 was trained and judged


def jitter(gr, E, sd, have=None):
    """[ntot] the level E [ntot] averaged over a time off by N(0, sd s): along each filter's cells, by a Gaussian of sd / its hop cells (filters whose hop is over 4 sd are left as they are).
    have [ntot] bool: the cells made (a step's tiles); the average is over those alone, so that a tile's edge does not read the cells not made as silent."""
    if sd <= 0:
        return E
    out, dev = E, E.device
    for h in np.unique(gr.hop):
        r = sd * SR / float(h)
        if r < 0.25:
            continue
        F_ = np.nonzero(gr.hop == h)[0]
        n = int(gr.ncell[F_[0]])
        ix = torch.as_tensor(gr.base[F_][:, None] + np.arange(n)[None], device=dev)
        K = int(math.ceil(3 * r))
        k = torch.exp(-0.5 * (torch.arange(-K, K + 1, device=dev, dtype=E.dtype) / r) ** 2)
        k = (k / k.sum()).view(1, 1, -1)
        conv = lambda x: torch.nn.functional.conv1d(x[:, None], k, padding=K)[:, 0]
        X = E[ix]
        if have is None:
            Y = conv(X) / conv(torch.ones_like(X))
        else:
            M = have[ix].to(E.dtype)
            num, den = conv(X * M), conv(M)
            Y = torch.where(den > 1e-6, num / den.clamp(min=1e-6), X)
        out = out.index_put((ix.reshape(-1),), Y.reshape(-1))
    return out


class Even:
    """The room played without a chance colour of its own (2026-12-16). One random tail adds to or cancels a held partial by an amount fixed for its frequency, the same at every strike of a key (2-4 dB, one
    key's against the next's), where the cost expects the two powers added; the recording's own colour is in the keys' learnt levels already. Here n tails are drawn; every partial is sent through the one, and at
    the turn of phase of its send, under which the direct sound and the room together follow the expected power best from the strike on, the room alone and what is left of it after a release kept to
    their expected power too. The partial is taken whole, with all its modes (its loudest can be a short one of the attack, 3 Hz off). Nothing is scaled; the dry sound is as it was."""
    AT = (0.03, 0.07, 0.12, 0.2, 0.3, 0.45, 0.7, 1.1, 1.8, 2.5)                             # s after the strike
    CUT = ((0.15, 0.1), (0.15, 0.3), (0.6, 0.1), (0.6, 0.3), (0.6, 0.8))                   # s of sound before a release, s after it
    BIN = 120                                                                              # samples (5 ms): the tails are taken to the partial's own frequency and summed in such steps

    def __init__(self, m, tails, phases=24, own=0.1, mix=(0.25, 0.9)):
        self.n, self.phases, self.own, self.mix, self.got = len(tails), phases, own, mix, {}
        self.h = np.stack(tails)
        self.L = self.h.shape[1] // self.BIN
        c = np.sqrt(sg.NOISE_EDGES[:-1] * sg.NOISE_EDGES[1:])
        with torch.no_grad():
            r, k = (q.cpu().numpy() for q in room_fades(m, c))                              # [fades, bands]
        e = np.arange(self.L + 1) * self.BIN / SR
        self.p = (k[:, :, None] * (np.exp(-r[:, :, None] * e[:-1]) - np.exp(-r[:, :, None] * e[1:]))).sum(0)      # [bands, bins] the room's expected power in every bin
        self.t = np.arange(self.h.shape[1]) / SR

    def fields(self, f, rate, a, kw):
        """One partial (its modes f Hz, rate 1/s, a complex; kw: its key's power in the room) at AT and after CUT's releases: (the direct sound [10], the room of each tail [n, 15], its expected power [15])."""
        w = np.abs(a) ** 2 / np.maximum(rate, 0.1)
        f0 = float((w * f).sum() / w.sum())
        x = np.exp(-2j * np.pi * f0 * self.t[:self.L * self.BIN])
        h = (self.h[:, :self.L * self.BIN] * x[None]).reshape(self.n, self.L, self.BIN).sum(2)
        P = (sg.band_gains(np.array([f0]))[:, 0] ** 2) @ self.p
        s = (2j * np.pi * (f - f0) - rate)
        tau = (np.arange(self.L) + 0.5) * self.BIN / SR
        D = lambda t: np.where(t[:, None] >= 0, np.exp(s[None] * np.maximum(t, 0)[:, None]), 0) @ a
        T_ = [(t, t) for t in self.AT] + [(t + d, t) for t, d in self.CUT]                  # (now, the sound's end)
        G = np.stack([np.where(now - tau <= end, D(now - tau), 0) for now, end in T_])      # [15, bins] what left the string tau before now
        return D(np.array(self.AT)), math.sqrt(kw) * (h @ G.T), kw * (np.abs(G) ** 2 @ P)

    def choose(self, f, rate, a, kw):
        """(the tail, the turn of phase)."""
        d, H, K = self.fields(f, rate, a, kw)
        n = len(self.AT)
        def miss(P, E, x):                                                                 # in dB, and in power (its mean stays the expected one)
            q = np.maximum(P, 1e-40) / np.maximum(E, 1e-40)
            return x * (10 * np.log10(np.maximum(q, 1e-12))) ** 2 + (1 - x) * (4.343 * (q - 1)) ** 2
        turn = np.exp(2j * np.pi * np.arange(self.phases) / self.phases)
        E = np.abs(d) ** 2 + K[:n]
        w = E / (E + 1e-5 * E.max())                                                       # not where the note is gone (50 dB down)
        J = (miss(np.abs(d + turn[:, None, None] * H[None, :, :n]) ** 2, E, self.mix[0]) * w).sum(2) / w.sum()      # [phases, n]
        J = J + self.own * ((miss(np.abs(H[:, :n]) ** 2, K[:n], self.mix[1]) * w).sum(1) / w.sum() + miss(np.abs(H[:, n:]) ** 2, K[n:], self.mix[1]).mean(1))[None]
        b = int(J.argmin())
        return b % self.n, complex(turn[b // self.n])

    def __call__(self, f, rate, a, kw):
        """(bus, turn) of every row [R, modes]; the same partial of the same key always the same (chosen on its loudest row)."""
        f_, r_, a_, w_ = (q.detach().cpu().numpy() for q in (f, rate, a, kw))
        u, of = np.unique(np.concatenate([np.round(f_ * 1e3), np.round(w_ * 1e4)[:, None]], 1), axis=0, return_inverse=True)
        of, loud = of.reshape(-1), (np.abs(a_) ** 2).sum(1)
        o = np.lexsort((-loud, of))
        at = o[np.searchsorted(of[o], np.arange(len(u)))]
        g = []
        for q, i in zip(u, at):
            q = q.tobytes()
            if q not in self.got:
                self.got[q] = self.choose(f_[i].astype(float), r_[i].astype(float), a_[i].astype(complex), float(w_[i]))
            g.append(self.got[q])
        return torch.as_tensor(np.array([q[0] for q in g], int)[of], device=f.device), torch.as_tensor(np.array([q[1] for q in g])[of], device=f.device)


class Song(m2.Song):
    """A window of MAESTRO: the recording's levels A, its weights w on the part `span` (s) of the window, its file's floor."""

    def __init__(self, win, gr, A, like, span=None):
        """like: what the file's windows share: evl, noise, fl0 [nf], resp [nf, lines], w(span) -> (weights, patches)."""
        self.win, self.gr, self.A, self.span = win, gr, A, span
        self.evl, self.noise, self.fl0, self.resp = like["evl"], like["noise"], like["fl0"], like["resp"]
        self.weights = like["w"]
        self.w, self.full = self.weights(span)
        self.ring, self.hall = Ring(win, win.st, gr), None
        self.hall = Hall(self)
        self.ctx, self.taus, self.cents0 = None, {}, 0.0
        self.fl = self.fl0[self.hall.g["fi"]]
        self.ln = torch.zeros_like(self.fl)

    def to(self, dev):
        """The window's own parts in main memory (the recording in single precision) or on the card. What place() makes is let go on the way out."""
        dev = torch.device(dev)
        if dev.type == "cpu":
            if self.ctx is not None:                                                       # they hold a busy window's checkpointed workings, which hold them: 2-3 GB a window stayed on the card
                self.ctx.u = self.ctx.v = None
            self.ctx = self.hall._c = self.hall.now = self.hall.hold = self.ring.damp = self.ring.ctx0 = self.ring.n0 = self.ring.H = self.win.col = self.win.tint = None
            for o, names in ((self.win, ("ev_src", "ev_w", "ev_parent", "kd_u")), (self, ("sl", "sl_of", "sl_b", "sl_n", "fl", "ln"))):
                for q in names:
                    o.__dict__.pop(q, None)
            self.win.q_t = self.win.q_t.detach()
            self.evl.last_plan = None                                                      # a whole plan: 1-2 GB for a busy window
            self.w = self.full = None                                                      # shared: asked for again on the way in
        else:
            self.w, self.full = self.weights(self.span)
        for o in (self.win, self.ring):
            for k, q in o.__dict__.items():
                if torch.is_tensor(q) and q.device.type != dev.type:
                    o.__dict__[k] = q.detach().to(dev)
                elif isinstance(q, tuple) and len(q) and torch.is_tensor(q[0]):
                    o.__dict__[k] = tuple(z.detach().to(dev) for z in q)
            o.dev = dev
        if self.A is not None:
            self.A = self.A.to(dev).to(F32 if dev.type == "cpu" else F64)
        return self

    def spread(self, Es, cells=None):
        """The strikes' expected level averaged over the note times' uncertainty (JITTER; 0: as it is)."""
        return jitter(self.gr, Es, JITTER, cells) if JITTER > 0 else Es

    def floor_at(self, m):
        """(the smooth floor, the lines' tones) [nf] at the numbers m, with the gradient."""
        f = self.win.file
        ln = torch.as_tensor([q[1] for q in m.floors[f].lines], dtype=F64, device=m.dev)
        return self.fl0 * 10 ** (curve(m.h["fl"][f], self.gr.fc, FL_F) / 10), self.resp @ (ln * 10 ** (m.h["ln"][f, :len(ln)] / 10))

    def place(self, m):
        """The knots, the strings' lines, the networks' inputs, the slopes by velocity, the rises and the floor at the present numbers, without a gradient."""
        w, R = self.win, self.ring
        w.col = w.tint = None
        with torch.no_grad():
            self.cents0 = float(m.h["cents"][w.file])
            self.soften(m)
            x = {q: v.detach() for q, v in m.window(w)[0].items()}
            w.place(x, m.nums)
            while self.busy() > MOST and w.tol < 1.0:                                      # every strike's curve is as long as the longest: under a busy pedal 340 knots
                w.tol *= 1.6
                w.place(x, m.nums)
            R._rho = None
            R.lines(R.f0 * m2.tuned(m.x["cents"][R.kof_t] + self.cents0, m.x["strc"][R.kof_t], R.pn, R.pB).cpu().numpy())
            R.n0, R.ctx0 = {k[5:]: v for k, v in m.at0.items() if k.startswith("ring.")}, None
            R.pdec = torch.exp(m.pp["dec"].detach()).to(R.dev)                             # RING_DECAY "string": the strikes' decay factor of every partial of the piano
            R.damp = m.h["damp"]
            self.slopes(m)
            fl, ln = self.floor_at(m)
            fi = self.hall.g["fi"]
            self.fl, self.ln = (fl + ln)[fi], ln[fi]                                       # what every reader adds to the model's level
            w.single = self.busy() > BUSY
            if w.single:
                torch.cuda.empty_cache()
            self.ctx = m2.Context(self, m) if m.net else None
            if self.ctx is not None:
                R.ctx0 = self.ctx.ringing(m, m.net0)
        m.nums.cache, m.nums.kcache = {}, {}
        return self

    def soften(self, m):
        w = self.win
        q = torch.as_tensor(w.q0, dtype=F64, device=w.dev)
        w.q_t = torch.where(q > 0, torch.exp(torch.exp(m.h["sq"]) * torch.log(q.clamp(min=1e-6))), torch.zeros_like(q))

    def slopes(self, m, step=3.0):
        """What one unit of velocity changes at every (key, velocity) pair, dB: its partials' levels [curves], its body's modes and its noises [pairs, ..]."""
        w, n = self.win, m.nums
        lo, hi = ([(k, float(np.clip(v + d, 1, 127))) for k, v in w.pairs] for d in (-step, step))
        n.begin(lo + hi + w.pairs)
        d = torch.as_tensor([b[1] - a[1] for a, b in zip(lo, hi)], dtype=F64, device=w.dev)
        early = torch.as_tensor(w.kt <= 0.25, device=w.dev)
        net = torch.cat([(n.at(*b)["cdb"] - n.at(*a)["cdb"])[:, :len(early)][:, early].mean(1) for a, b in zip(lo, hi)])
        mem = []
        for a, b in zip(lo, hi):
            L = member_levels(w.st[a[0]])
            at = lambda v: L[int((v - 1) // 3)] + (L[min(int((v - 1) // 3) + 1, len(VG) - 1)] - L[int((v - 1) // 3)]) * ((v - 1) / 3 % 1)
            mem.append(at(b[1]) - at(a[1]))
        self.sl_of = torch.as_tensor(np.repeat(np.arange(len(w.pairs)), [w.st[k].ncl for k, _ in w.pairs]), device=w.dev)
        self.sl = (net + torch.as_tensor(np.concatenate(mem), dtype=F64, device=w.dev)) / d[self.sl_of]
        self.sl_b, self.sl_n = ((torch.stack([n.at(*b)[q] - n.at(*a)[q] for a, b in zip(lo, hi)]).double() / d.view(-1, *([1] * z))) for q, z in (("bdb_s", 1), ("ns", 2)))
        self.taus = {q: float(n.at(*q)["tau"]) for q in w.pairs}

    def moved(self, m):
        """[pairs] how far the mapping has moved every pair's velocity since its notes were made, with the gradient."""
        w = self.win
        v0 = np.zeros(len(w.pairs))
        v0[w.pair] = w.vel0
        return m.mapped(v0) - torch.as_tensor([v for _, v in w.pairs], dtype=F64, device=w.dev)

    def rows(self, m):
        if torch.is_grad_enabled() and self.busy() > BUSY:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self._rows, m, use_reentrant=False)
        return self._rows(m)

    def _rows(self, m):
        w, R = self.win, self.ring
        x, pp, sf = m.window(w)
        w.single = self.busy() > BUSY
        self.soften(m)
        p, Q = w.build(m.nums, x, pp, sf, self.ctx.struck(m) if self.ctx is not None else None)
        d = self.moved(m)
        Q = [dict(q, bdb_s=q["bdb_s"] + self.sl_b[i] * d[i], ns=q["ns"] + self.sl_n[i] * d[i]) for i, q in enumerate(Q)]
        col = lambda f: m.h["gain"][w.file] + curve(m.h["col"], f, COL_F)
        w.tint = dict(part=col(R.f0), body=col(np.abs(m.nums.body()[0].detach().cpu().numpy())), band=col(np.sqrt(sg.NOISE_EDGES[:-1] * sg.NOISE_EDGES[1:])))
        w.col = w.tint["part"][R.r_p]
        z = (w.col + (self.sl * d[self.sl_of])[w.r_curve])[w.row]
        w.kd_u = None
        if "kd" in m.h:                                                                    # KEYPLACE: every strike of a key at x.kl + h.kd (dB), outside w.col so that the ring's raw feed keeps it
            at = {k: i for i, k in enumerate(m.keys)}
            w.kd_u = (m.x["kl"] + m.h["kd"])[torch.as_tensor([at[k] for k in w.keys], device=m.dev)]
            z = z + w.kd_u[w.r_k][w.row]
        p = dict(p, kdb=p["kdb"] + z.repeat(len(p["kdb"]) // len(z))[:, None].to(p["kdb"].dtype))
        p, noise = w.events(m.nums, Q, x, m.ped, sf, p)
        return p, Q, noise, x

    def bias(self, pt, out):
        """The floor's lines are tones, beside the ring's. With two microphones (spec_cost.MICS > 1) the smooth floor (the recording's hiss) is independent between them."""
        s, flat, Z, En, Er = out
        return super().bias(pt, (s, flat, Z, En - self.ln, Er + self.ln), indep=(self.fl - self.ln) if sc.MICS > 1 else None)

    def cost(self, m, q=None, seed=0, grad=True, held=None):
        """spec_music2.Song.cost on the window's span, the floor's numbers with their gradient."""
        tiles, w = None, self.w
        if q is None and not grad and held is None:
            E, b = self.whole(m)
            return m2.patch_cost(self.full, self.A, E + self.fl, b), float(w.sum()), b, None
        if q is not None:
            _, up, (keep, t0, tile) = ev.sample_tiles(self.gr, q, seed)
            of = torch.as_tensor(t0[self.gr.fi] + self.gr.ci // tile, device=self.gr.dev)
            has = torch.zeros(len(keep), dtype=F64, device=self.gr.dev).index_add_(0, of, self.w).cpu().numpy() > 0
            tiles, w = (keep & has, t0, tile), self.w * up                                 # a tile without weight is not made
        pt = self.full if q is None else m2.Patches(self.gr, w)
        E, out, pl = self.levels(m, tiles, grad, plan=None if held is None else held[1])
        with torch.no_grad():
            b = self.bias(pt, out) if held is None else held[0]
        with torch.set_grad_enabled(grad):
            fl, ln = self.floor_at(m)
            c = m2.patch_cost(pt, self.A, E + (fl + ln)[self.hall.g["fi"]], b)
        return c, float(w.sum()), b, pl

    # ---------------------------------------------------------------- as sound
    def draw(self, m, rng, floor=True, room=True, only=None, quiet=-115.0, even=None, tails=16):
        """[T] the window once as sound, coloured as the recording: the dry draw, the dry draw (the keys' offsets in it) through a random tail of the learnt decay and level, the file's floor with its lines. even (None: EVEN): the
        room evened over `tails` tails, the first the one it has without (Even); the dry sound and the floor are the same either way."""
        seed = int(rng.integers(1 << 31))
        y = super().draw(m, np.random.default_rng(seed), only=only, quiet=quiet)
        if room:
            kw = torch.exp(m.h["rk"].detach() * (LN10 / 10))
            if EVEN if even is None else even:
                h, more = self.tail(m, rng), np.random.default_rng([seed, 77])
                t = Even(m, [h] + [self.tail(m, more) for _ in range(tails - 1)])
                z = super().draw(m, np.random.default_rng(seed), only=only, quiet=quiet, send=kw, turn=t)
                n = 1 << int(math.ceil(math.log2(z.shape[1] + len(h))))
                y = y + np.fft.irfft(sum(np.fft.rfft(a, n) * np.fft.rfft(b, n) for a, b in zip(z, t.h)), n)[:len(y)]
                return y + self.hiss(m, rng) if floor else y
            z = super().draw(m, np.random.default_rng(seed), only=only, quiet=quiet, send=kw)
            h = self.tail(m, rng)
            n = 1 << int(math.ceil(math.log2(len(z) + len(h))))
            y = y + np.fft.irfft(np.fft.rfft(z, n) * np.fft.rfft(h, n), n)[:len(y)]
        return y + self.hiss(m, rng) if floor else y

    def tail(self, m, rng, length=2.6, most=5.0):
        """[n] one random tail: in each third-octave band white noise whose variance falls as the band's power decay (the fades' added), its energy the room's level there. With a bank (ROOM_FADES)
        it is longer than `length` until what is cut is 60 dB under its start in every band, at most `most` s."""
        c = np.sqrt(sg.NOISE_EDGES[:-1] * sg.NOISE_EDGES[1:])
        with torch.no_grad():
            r, k = (q.cpu().numpy() for q in room_fades(m, c))                              # [fades, bands]
        dens = lambda t: (k * r * np.exp(-r * t)).sum(0)                                   # [bands] the power density at t
        if "bank" in m.h:
            while length < most and (dens(length) > 1e-6 * dens(0.0)).any():
                length = min(length + 0.1, most)
        n = int(round(length * SR))
        N = 1 << int(math.ceil(math.log2(2 * n)))
        t = np.arange(n) / SR
        G = sg.band_gains(np.fft.rfftfreq(N, 1 / SR))
        out = np.zeros(n)
        for b in range(len(c)):
            x = np.fft.irfft(np.fft.rfft(rng.standard_normal(N)) * G[b], N)[:n]
            out += x * np.sqrt((k[:, b, None] * r[:, b, None] / SR * np.exp(-r[:, b, None] * t[None])).sum(0))
        return out

    def hiss(self, m, rng):
        """[T] the file's floor: noise of the smooth spectrum and the lines at random phases."""
        T, f = self.win.T, self.win.file
        R = getattr(self.win, "floor", None) or m.floors[f]                                 # the piece's own floor read (scripts' FLOOR_PIECE) or the file's
        n = 1 << int(math.ceil(math.log2(T)))
        fr = np.fft.rfftfreq(n, 1 / SR)
        S = np.interp(fr, R.f, R.S) * 10 ** (curve(m.h["fl"][f].detach(), fr, FL_F).cpu().numpy() / 10)
        y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * np.sqrt(S * SR / 2), n)[:T]
        for (q, ms), d in zip(R.lines, m.h["ln"][f].detach().cpu().numpy()):
            y += math.sqrt(2 * ms * 10 ** (d / 10)) * np.sin(2 * np.pi * (q * np.arange(T) / SR + rng.random()))
        return y

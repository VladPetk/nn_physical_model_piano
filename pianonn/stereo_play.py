"""A learnt piano (spec_maestro's Song: mm3) played in two microphones and a room that can be changed (2026-12-18; the brief: scratch/redesign/brief_stereo.txt; the form is the stereo design
session's throwaway, scratch/stereo/plate.py and st_draw.py, taken over and cleaned up). Nothing here is learnt and nothing is fitted.

  * The piano at the microphones (Mics, draw): every partial, body mode and ringing string gets a complex gain per microphone from a simulated soundboard (Board): a simply supported plate of a grand's
    outline (its modes the Laplacian's on the polygon), driven at the key's place on the bridges, heard at the microphones through the Rayleigh integral, the open lid a mirror. Each gain is divided by the
    root of the mean power over the microphones at that (frequency, key): every source keeps the level the model learnt as the mean power over the pair, the board only splits it between the
    microphones, phase differences kept (the owner's mild preference). The noises are split by the same rule a noise band at a time (Mics.band_gains); every source of a key reaches each microphone late
    by its own path from the key's place on the bridge (Mics.delay): a row (a partial, a body mode) is moved whole and given one gain, the path time taken out of its phase.
  * The room (Room, play): smooth random tails only, no discrete echoes (the owner heard the echo box "hollow"): per third-octave band white noise whose power falls at the band's rates from the first
    sample; the microphones' two tails alike as a diffuse field is at their spacing d (coherence sinc(2 f d / c), made per frequency bin). Fed by the one-channel dry sound times each key's send, as
    the one-channel room (spec_maestro.Song.draw). Presets: "as recorded" (mm3's learnt bank h.bank and per-key send h.rk), "small", "hall" (fade times and level settable).
  * The evening (spec_maestro.Even) in two channels: each microphone's room is evened as the one channel is (its own Even over its own 16 tails, against the direct sound at that microphone); the
    two sets of tails are pairwise alike as the diffuse field (so below ~300 Hz, where the tails of a pair are nearly the same, the two choices mostly agree). With one microphone of unit gains this
    is the one-channel room exactly (the known answer; scripts/stereo_play.py check). A made room has no send per key (h.rk belongs to the recorded room; a decision). The recording's hiss is
    off by default; on, each channel draws its own.

Real time is not built. It would need: the gains as a table per (key, partial) made when the microphones move (the board's sum, seconds) and two multiplies a partial a microphone; the delays as
per-key offsets; the room as a two-channel partitioned convolution, the evening's choice of tail and turn made once per (key, partial) and kept.

From papers: one board mode per 22 Hz (Suzuki; Ege & Boutillon), loss factor 0.02. Guesses (the design session's): the board's outline, the bridges' lines, the lid's plane, angle and reflection. A place
far from the default changes the tone only through Mics(ref=...): that path is kept but NOT validated."""
import hashlib
import math
import os

import numpy as np
import torch

from . import spec_eval as ev, spec_gen as sg, spec_maestro as sh, spec_music2 as m2

SR = ev.SR
F64, C128 = torch.float64, torch.complex128
LN10 = math.log(10)
C_AIR = 343.0                                                                             # m/s

# ---------------------------------------------------------------- the board (guesses marked)

GRID = 0.022                                                                              # m: the plate's grid
OUTLINE = np.array([(0, 0), (1.48, 0), (1.48, .75), (1.30, 1.15), (1.02, 1.50), (.85, 1.85), (.60, 2.02), (.25, 2.02), (0, 1.80)])     # m, a guess: x bass -> treble, y from the keyboard's end to the tail
MODE_HZ, ETA, NMODES = 22.0, 0.02, 560                                                    # one mode a 22 Hz, loss factor 0.02 (papers); modes kept (to ~12.3 kHz)
LID = dict(angle=40.0, hinge=(0.0, 0.0, 0.25), gain=0.7)                                  # a guess: hinged on the bass side (x = 0) 0.25 m up, open 40 deg, reflecting 0.7 of the pressure
AUDIENCE = ((3.5, 0.65, 1.3), (3.5, 1.15, 1.3))                                           # m: the pair the owner heard (left, right), 2 m out from the treble side, 0.5 m apart, 1.3 m up
CACHE = "data/stereo/"


def inside(p, poly):
    x, y, c = p[..., 0], p[..., 1], np.zeros(p.shape[:-1], bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        k = (y0 > y) != (y1 > y)
        c ^= k & (x < (x1 - x0) * (y - y0) / ((y1 - y0) if y1 != y0 else 1e-9) + x0)
    return c


def _grid():
    gx, gy = np.meshgrid(np.arange(GRID / 2, OUTLINE[:, 0].max() + GRID / 2, GRID), np.arange(GRID / 2, OUTLINE[:, 1].max() + GRID * 1.5, GRID), indexing="ij")
    IN = inside(np.stack([gx, gy], -1), OUTLINE)
    return IN, np.stack([gx, gy], -1)[IN]


def bridge(k):
    """(x, y) m: key k's place on the bridges (a guess: a bass bridge for keys 21-40, the long bridge for 41-108 along five points)."""
    if k <= 40:
        u = (k - 21) / 19
        return np.array([.28 + .42 * u, 1.72 - .28 * u])
    u = (k - 41) / 67
    a = np.array([[.42, 1.62], [.62, 1.18], [.92, .72], [1.22, .40], [1.40, .22]])
    t = u * 4
    i = min(int(t), 3)
    return a[i] * (1 - t + i) + a[i + 1] * (t - i)


def modes():
    """(f [NMODES] Hz, V [points, NMODES]): the plate's modes (zero at the edge, half a cell out), the frequencies scaled so the k-th is at k x MODE_HZ (Weyl). Made once (about a minute) and kept in
    data/stereo/."""
    IN, XY = _grid()
    tag = hashlib.md5(repr((OUTLINE.tolist(), GRID, MODE_HZ, NMODES)).encode()).hexdigest()[:10]
    path = CACHE + f"plate_modes_{tag}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return z["f"], z["V"].astype(float)
    from scipy.linalg import eigh
    n = len(XY)
    ID = -np.ones(IN.shape, int)
    ID[IN] = np.arange(n)
    L = np.zeros((n, n))
    for a, (i, j) in enumerate(zip(*np.nonzero(IN))):
        L[a, a] = 4
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = ID[i + di, j + dj] if 0 <= i + di < IN.shape[0] and 0 <= j + dj < IN.shape[1] else -1
            if q >= 0:
                L[a, q] = -1
            else:
                L[a, a] += 1
    lam, V = eigh(L / GRID ** 2, subset_by_index=(0, NMODES - 1))
    f = lam * n * GRID * GRID / (4 * np.pi) * MODE_HZ
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, f=f, V=(V / GRID).astype(np.float32))
    return f, V / GRID


class Board:
    """The pressure at each microphone of a partial at frequency f struck at key k: sum over the modes of the modes' radiation to the microphone (the Rayleigh integral over the board's points and
    their mirror images in the lid, tabulated on a 4 Hz grid: it turns over tens of Hz, the distances being metres) times the mode's response to a force at the key's place."""

    def __init__(self, mics, lid=True, step=4.0, top=12400.0):
        self.f, V = modes()
        _, XY = _grid()
        B = np.array([bridge(k) for k in range(21, 109)])
        self.ph = V[np.array([np.argsort(((XY - b) ** 2).sum(1))[:4] for b in B])].mean(1)          # [88, modes] the modes' shape at each key's place
        S = np.c_[XY, np.zeros(len(XY))]
        src = [(S, 1.0)]
        if lid:
            a = np.radians(LID["angle"])
            nrm = np.array([-np.sin(a), 0, np.cos(a)])
            d = (S - np.asarray(LID["hinge"])) @ nrm
            src.append((S - 2 * d[:, None] * nrm, LID["gain"]))
        self.step, g, W = step, np.arange(0, top + step, step), V.astype(np.float32)
        self.r = [float(np.sqrt(((S - np.asarray(q)) ** 2).sum(1)).min()) for q in mics]     # the nearest point's delay taken out before the grid, put back after
        self.T = []
        for q, r0 in zip(mics, self.r):
            R = [(np.sqrt(((s - np.asarray(q)) ** 2).sum(1)), x) for s, x in src]
            o = np.zeros((len(g), V.shape[1]), np.complex64)
            for a in range(0, len(g), 256):
                k = 2 * np.pi * g[a:a + 256, None] / C_AIR
                G = (sum(x * np.exp(-1j * k * (r - r0)[None]) / r[None] for r, x in R) * GRID * GRID).astype(np.complex64)
                o[a:a + 256] = G.real @ W + 1j * (G.imag @ W)
            self.T.append(o)

    def __call__(self, fs, keys):
        """[mics, len(fs)] complex: fs > 0 Hz, keys 21..108."""
        fs, keys = np.asarray(fs, float), np.asarray(keys)
        out = np.zeros((len(self.T), len(fs)), complex)
        for a in range(0, len(fs), 2048):
            x = fs[a:a + 2048] / self.step
            i = np.minimum(x.astype(int), len(self.T[0]) - 2)
            u = (x - i)[:, None]
            w, wm = 2 * np.pi * fs[a:a + 2048, None], 2 * np.pi * self.f[None]
            Y = 1j * w / (wm ** 2 - w ** 2 + 1j * ETA * w * wm) * self.ph[keys[a:a + 2048] - 21] * 1j * w
            for m, T in enumerate(self.T):
                out[m, a:a + 2048] = ((T[i] * (1 - u) + T[i + 1] * u) * Y).sum(1) * np.exp(-1j * w[:, 0] * self.r[m] / C_AIR)
        return out


# ---------------------------------------------------------------- the microphones

class Mics:
    """Microphones at pos [(x, y, z) m] in the board's frame (default: the audience pair). gains(f, k): [mics, n] complex, the mean power over the microphones 1 at every (f, k) (ref None). delay:
    [mics, 88] samples, each key's arrival at each microphone after the earliest. ref (a Mics): every source also times this place's smooth (third of an octave) level over the ref place's, so moving
    changes the tone -- kept from the design session, NOT validated."""

    def __init__(self, pos=AUDIENCE, lid=True, ref=None):
        self.pos, self.ref, self.c = np.asarray(pos, float), ref, {}
        self.board = Board(self.pos, lid)
        B = np.c_[np.array([bridge(k) for k in range(21, 109)]), np.zeros(88)]
        self.arrival = np.sqrt(((B[None] - self.pos[:, None]) ** 2).sum(2)) / C_AIR         # [mics, 88] s, from the key's place on the board (z = 0)
        self.delay = np.rint((self.arrival - self.arrival.min()) * SR).astype(int)
        self._bands = {}

    @property
    def spacing(self):
        return float(np.sqrt(((self.pos[0] - self.pos[1]) ** 2).sum())) if len(self.pos) > 1 else 0.0

    def smooth(self, f, k):
        g = 2 ** np.linspace(-1 / 6, 1 / 6, 9)
        return (abs(self.board((f[:, None] * g).ravel(), np.repeat(k, 9))) ** 2).mean(0).reshape(-1, 9).mean(1)

    def gains(self, f, k):
        f, k = np.atleast_1d(np.asarray(f, float)), np.clip(np.atleast_1d(np.asarray(k)), 21, 108).astype(int)
        if not f.size:
            return np.zeros((len(self.pos), 0), complex)
        neg = f < 0                                                                        # a negative frequency: the conjugate gain
        u, inv = np.unique(np.round(np.maximum(np.abs(f), 20.0) * 20).astype(np.int64) * 128 + k, return_inverse=True)
        fu, ku = (u // 128) / 20.0, u % 128
        miss = np.array([i for i, q in enumerate(u) if q not in self.c], int)
        if len(miss):
            H = self.board(fu[miss], ku[miss])
            pw = (abs(H) ** 2).mean(0)
            if self.ref is not None:
                pw = pw * self.ref.smooth(fu[miss], ku[miss]) / self.smooth(fu[miss], ku[miss])
            for j, i in enumerate(miss):
                self.c[u[i]] = H[:, j] / np.sqrt(pw[j])
        G = np.stack([self.c[q] for q in u], 1)[:, inv.reshape(-1)]
        return np.where(neg[None], np.conj(G), G)

    def band_gains(self, k):
        """[mics, NB] real: each noise band's amplitude at each microphone for key k: the root of the microphone's share of the band's power (the board's power at that key weighted by the band's
        filter), so their mean power is 1 in every band (with ref: times the place's band level over the ref's)."""
        k = int(np.clip(k, 21, 108))
        if k not in self._bands:
            fr = 20.0 * 2 ** (np.arange(0, int(48 * math.log2(11900 / 20)) + 1) / 48)       # 48 points an octave, 20 Hz .. 11.9 kHz; on a log grid each point stands for df ~ f
            w = sg.band_gains(fr) ** 2 * fr[None]
            P = (abs(self.board(fr, np.full(len(fr), k))) ** 2) @ w.T                      # [mics, NB]
            g = P / P.mean(0, keepdims=True)
            if self.ref is not None:
                Pr = (abs(self.ref.board(fr, np.full(len(fr), k))) ** 2) @ w.T
                g = g * (P.mean(0) / Pr.mean(0))[None]
            self._bands[k] = np.sqrt(g)
        return self._bands[k]


class Unit:
    """One microphone that hears the dry sound as it is: gains 1, no delay. draw() with it is the one-channel draw (the known answer)."""
    pos, spacing, ref = np.zeros((1, 3)), 0.0, None
    delay, arrival = np.zeros((1, 88), int), np.zeros((1, 88))

    def gains(self, f, k):
        return np.ones((1, np.atleast_1d(np.asarray(f)).size), complex)

    def band_gains(self, k):
        return np.ones((1, sg.NB))


# ---------------------------------------------------------------- the room

def band_centres():
    return np.sqrt(sg.NOISE_EDGES[:-1] * sg.NOISE_EDGES[1:])


def band_shares(n=1 << 18):
    """[NB] each noise band's share of a unit impulse's energy (the mean of its filter's square over 0 .. SR / 2)."""
    return (sg.band_gains(np.fft.rfftfreq(n, 1 / SR)) ** 2).mean(1)


SMALL = {125: 0.6, 250: 0.55, 500: 0.5, 1000: 0.5, 2000: 0.45, 4000: 0.4, 8000: 0.35}      # s of T60: the small room the owner heard (scratch/seat/room_test.py), -4 dB
HALL = {125: 2.2, 250: 2.1, 500: 2.0, 1000: 1.9, 2000: 1.7, 4000: 1.3, 8000: 0.9}          # the hall of the design session (scratch/stereo/set1.py), -3 dB


class Room:
    """A room as smooth random tails. rates, levels [fades, NB]: each fade's decay of power (1 / s) and level (its energy over the direct sound's, power) in each noise band; send [the piano's keys]
    (torch): each key's power into the room (None: 1)."""

    def __init__(self, rates, levels, send=None, name="room"):
        self.rates, self.levels, self.sends, self.name = np.atleast_2d(rates), np.atleast_2d(levels), send, name

    @classmethod
    def as_recorded(cls, m):
        """mm3's own room: the bank of fixed fades with a level per frequency (h.bank) and the send per key (h.rk), as spec_maestro plays it."""
        with torch.no_grad():
            r, k = (q.cpu().numpy() for q in sh.room_fades(m, band_centres()))
            return cls(r, k, torch.exp(m.h["rk"].detach() * (LN10 / 10)), "as recorded")

    @classmethod
    def made(cls, t60, level_db, name="made", levels=None):
        """One fade a band: T60 t60 {Hz: s} (between the given frequencies by log frequency, outside held); the level in each band in proportion to its T60 (a diffuse field's energy goes as the
        reverberation time: Sabine) and level_db the impulse response's whole energy over the direct sound's for a white input (how the owner's small room was set); or levels [NB] dB per band."""
        bf = np.array(sorted(t60), float)
        T = np.interp(np.log2(band_centres()), np.log2(bf), [t60[q] for q in bf])
        if levels is None:
            k = T * 10 ** (level_db / 10) / (band_shares() * T).sum()
        else:
            k = 10 ** (np.asarray(levels, float) / 10)
        return cls(6 * LN10 / T, k, None, name)

    def send(self, m):
        return self.sends if self.sends is not None else torch.ones(len(m.h["rk"]), dtype=F64, device=m.h["rk"].device)

    def t60(self):
        """[NB] s: where each band's expected energy still to come is 60 dB under its start (the fades' sum)."""
        out = []
        for r, k in zip(self.rates.T, self.levels.T):
            t = np.linspace(0, 20, 20001)
            e = (k[:, None] * np.exp(-r[:, None] * t[None])).sum(0)
            out.append(float(np.interp(6.0, -np.log10(np.maximum(e / e[0], 1e-300)), t)))
        return np.array(out)

    def tails(self, rng, rng2, d=0.0, ch=2, length=2.6, most=5.0):
        """[ch, n] one random tail at ch microphones (1 or 2) d m apart. Channel 0 is spec_maestro.Song.tail's (the same draws from rng: with mm3's room it is that tail); channel 1 per frequency
        bin gamma x channel 0's noise + sqrt(1 - gamma^2) x its own (from rng2), gamma = sinc(2 f d / c), under the same fall. As long as Song.tail: until every band is 60 dB down, at most `most` s."""
        c, r, k = band_centres(), self.rates, self.levels
        dens = lambda t: (k * r * np.exp(-r * t)).sum(0)
        while length < most and (dens(length) > 1e-6 * dens(0.0)).any():
            length = min(length + 0.1, most)
        n = int(round(length * SR))
        N = 1 << int(math.ceil(math.log2(2 * n)))
        t = np.arange(n) / SR
        fr = np.fft.rfftfreq(N, 1 / SR)
        G = sg.band_gains(fr)
        gam = np.sinc(2 * fr * d / C_AIR)
        out = np.zeros((ch, n))
        for b in range(len(c)):
            X = np.fft.rfft(rng.standard_normal(N)) * G[b]
            env = np.sqrt((k[:, b, None] * r[:, b, None] / SR * np.exp(-r[:, b, None] * t[None])).sum(0))
            out[0] += np.fft.irfft(X, N)[:n] * env
            if ch > 1:
                Y = gam * X + np.sqrt(1 - gam ** 2) * np.fft.rfft(rng2.standard_normal(N)) * G[b]
                out[1] += np.fft.irfft(Y, N)[:n] * env
        return out


class Even(sh.Even):
    """spec_maestro.Even for a Room: the expected power from the room's own fades (with mm3's room the same numbers as Even(m, ..))."""

    def __init__(self, room, tails, phases=24, own=0.1, mix=(0.25, 0.9)):
        self.n, self.phases, self.own, self.mix, self.got = len(tails), phases, own, mix, {}
        self.h = np.stack(tails)
        self.L = self.h.shape[1] // self.BIN
        r, k = room.rates, room.levels
        e = np.arange(self.L + 1) * self.BIN / SR
        self.p = (k[:, :, None] * (np.exp(-r[:, :, None] * e[:-1]) - np.exp(-r[:, :, None] * e[1:]))).sum(0)
        self.t = np.arange(self.h.shape[1]) / SR


# ---------------------------------------------------------------- the draw

def _variances(s, noise, t):
    """[NB, len(t)] the events' summed variance (spec_music2.Song._draw_noise's)."""
    dev = s.gr.dev
    v = torch.zeros(sg.NB, len(t), dtype=F64, device=dev)
    for te, var, kn in noise:
        k = torch.as_tensor(kn, dtype=F64, device=dev)
        full = torch.nn.functional.pad(var.detach().double(), (1, 1))
        for i, t0 in enumerate(te):
            a, b = (int(torch.searchsorted(t, float(t0) + float(q))) for q in (k[0], k[-1]))
            if b <= a:
                continue
            x = t[a:b] - float(t0)
            j = torch.clamp(torch.searchsorted(k, x.contiguous(), right=True) - 1, 0, len(k) - 2)
            u = ((x - k[j]) / (k[j + 1] - k[j])).clamp(0, 1)
            v[:, a:b] += full[i][:, j] * (1 - u) + full[i][:, j + 1] * u
    return v


def _noises(s, noise, keys, rng, mics, send):
    """(direct [C, T], feed [T]): the noises. Each key's events drawn alone (band noise of their summed variance, as Song._draw_noise); at each microphone every band times the microphone's share of
    the board's power there at that key (Mics.band_gains) and late by the key's arrival, the same white noise at every microphone; the room's feed the same noise times the key's send (send: key ->
    power, or None). The band filters are spec_gen.band_gains' (smooth, zero phase, their spread band_sd()); the delay is a phase in the same transform, padded half a second each side: nothing wraps."""
    dev, T = s.gr.dev, s.win.T
    lead = int(0.5 * SR)
    n = 1 << int(math.ceil(math.log2(T + 2 * lead)))
    t = (torch.arange(T + 2 * lead, device=dev, dtype=F64) - lead) / SR
    fr = torch.as_tensor(np.fft.rfftfreq(n, 1 / SR), dtype=F64, device=dev)
    G = torch.as_tensor(sg.band_gains(fr.cpu().numpy()), dtype=F64, device=dev)
    C = len(mics.pos)
    out, feed = torch.zeros(C, T, dtype=F64, device=dev), torch.zeros(T, dtype=F64, device=dev)
    kq = [np.asarray(keys[i].cpu().numpy() if i < len(keys) and len(keys[i]) == len(q[0]) else np.full(len(q[0]), -60), int) for i, q in enumerate(noise)]  # the pedal's events: -60, split as key 60 (a guess), send 1
    for k in sorted(set(np.concatenate(kq).tolist()) if kq else []):
        sub = []
        for (te, var, kn), kk in zip(noise, kq):
            s_ = kk == k
            if s_.any():
                sub.append((np.asarray(te)[s_], var[torch.as_tensor(s_, device=var.device)], kn))
        v = _variances(s, sub, t)
        g = torch.as_tensor(mics.band_gains(abs(k)), dtype=F64, device=dev)
        Y, M = torch.zeros(C, len(fr), dtype=C128, device=dev), torch.zeros(len(fr), dtype=C128, device=dev)
        for b in range(sg.NB):
            if float(v[b].max()) > 0:
                X = torch.fft.rfft(torch.as_tensor(rng.standard_normal(len(t)), device=dev) * torch.sqrt(v[b]), n) * G[b]
                M += X
                Y += g[:, b, None] * X[None]
        d = torch.as_tensor(mics.delay[:, int(np.clip(abs(k), 21, 108)) - 21] / SR, dtype=F64, device=dev)
        Y = Y * torch.polar(torch.ones_like(fr)[None], -ev.TWO_PI * fr[None] * d[:, None])
        out += torch.fft.irfft(Y, n)[:, lead:lead + T]
        if send is not None:
            feed += math.sqrt(send(k) if k > 0 else 1.0) * torch.fft.irfft(M, n)[lead:lead + T]
    return out, feed


def draw(s, m, rng, mics, only=None, quiet=-115.0, send=None, turns=None):
    """(direct [C, T], feed [F, buses, T] or None) float64 numpy: spec_music2.Song.draw at C microphones (the same draws from rng: strikes' members and phases, body phases, the noises, the ring's
    phases). Every partial's and body mode's row times its microphone's complex gain at the row's frequency and key (the key's path time out of its phase), the row moved whole late by the key's
    arrival (whole samples); the ring's strings times their gains (their 10 ms envelope not moved: at most ~3 ms here); the noises by _noises. send [the piano's keys] (torch): the room's feed, the dry sound times
    each key's power (F = 1, one bus); turns (with send: an Even a microphone): the feed evened at each microphone (F = C, buses = turns[0].n, the noises in bus 0)."""
    only = {"strikes", "body", "noise", "ring"} if only is None else set(only)
    w, dev, T = s.win, s.gr.dev, s.win.T
    C = len(mics.pos)
    with torch.no_grad():
        p, Q, noise, x = s.rows(m)
        out = torch.zeros(C, T, dtype=F64, device=dev)
        nb = 1 if turns is None else turns[0].n
        F = 0 if send is None else (1 if turns is None else C)
        fed = torch.zeros(F, nb * T, dtype=F64, device=dev)
        ns, nm = len(w.ev_w), len(w.member_w)
        g = torch.zeros(ns, dtype=C128, device=dev)
        mw, par = w.member_w.cpu().numpy(), w.parent.cpu().numpy()
        if "strikes" in only:
            for q in range(w.S):
                i = np.nonzero(par == q)[0]
                i = rng.choice(i, p=mw[i] / mw[i].sum())
                g[i] = complex(np.exp(2j * np.pi * rng.random()) / math.sqrt(mw[i]))
        if "body" in only and ns > nm:
            g[nm:] = torch.as_tensor(np.exp(2j * np.pi * rng.random(ns - nm)), device=dev)
        KO = torch.as_tensor(np.asarray(s.ring.keys if hasattr(s.ring, "keys") else m.keys), device=dev)
        sk_i = torch.as_tensor(s.ring.sk, device=dev)
        kk = KO[sk_i]                                                                      # the strikes' keys
        up = kk[torch.as_tensor(w.keyups, device=dev)]
        ek = torch.cat([kk[w.parent], kk, up, kk.new_full((ns - nm - len(kk) - len(up),), 60)])      # every source's key (the pedal's events: 60, a guess)
        skw = torch.ones(ns, dtype=F64, device=dev)
        if send is not None:
            sk = send[sk_i]
            kw = [sk, sk[torch.as_tensor(w.keyups, device=dev)]]
            kw.append(sk.new_ones(ns - nm - len(kw[0]) - len(kw[1])))
            skw = torch.cat([sk[w.parent], *kw])
        a0 = torch.complex(p["are"], p["aim"]) * g[p["strike"]][:, None]                  # the dry sound
        r = torch.nonzero(a0.abs().sum(1) > 0)[:, 0]
        kt, kl, kr, nk, rate, f, on = p["kt"][r], p["kdb"][r] * ev.LN10_20, p["krad"][r], p["nk"][r], p["rate"][r], p["f"][r], p["on"][r]
        a0, keyr = a0[r], ek[p["strike"][r]]
        a1 = a0 * torch.sqrt(skw[p["strike"][r]])[:, None]                                  # the room's feed
        # one gain a row (a partial of a strike, a body mode), at its modes' frequency weighted by their amplitudes' power. Not by power over rate: the attack's rise splits every row in three
        # (spec_gen.rise_rows: the same modes at three rates, cancelling at the onset), and the three must get one gain, or the onsets click (+4-8 dB at 8-12 kHz, +1-2 at 31 Hz; 2026-12-18).
        # The row is moved whole by its key's arrival, so the gain is the board's at f0 with the key's path time taken out of its phase (a phase alone moves the carriers, not the envelope).
        wt = a0.abs() ** 2
        f0 = (wt * f.abs()).sum(1) / wt.sum(1).clamp(min=1e-300)
        sg_ = torch.gather(f, 1, wt.argmax(1, keepdim=True))[:, 0].sign()
        kx = (keyr.clamp(21, 108) - 21).long()
        G = torch.as_tensor(mics.gains((f0 * sg_).cpu().numpy(), keyr.cpu().numpy()), device=dev)          # [C, rows]
        G = G * torch.polar(torch.ones_like(f0)[None], ev.TWO_PI * torch.remainder((f0 * sg_)[None] * torch.as_tensor(mics.arrival, dtype=F64, device=dev)[:, kx], 1.0))
        dl = torch.as_tensor(mics.delay, device=dev)[:, kx]                                # [C, rows] samples
        Ge = G[:, :, None] * torch.polar(torch.ones_like(f)[None], -ev.TWO_PI * torch.remainder(f[None] * dl[:, :, None] / SR, 1.0))      # what each microphone hears of a row against the feed's time (for the evening)
        bus = [None] * F
        cturn = [None] * F
        if turns is not None:
            for c in range(C):
                bus[c], cturn[c] = turns[c](f, rate, a1 * Ge[c], skw[p["strike"][r]])
        lim = 10 ** (quiet / 20)

        def ends(a):
            env = torch.einsum("rm,rmk->rk", a.abs(), torch.exp(-rate[:, :, None] * kt[:, None])) * torch.exp(kl)
            k = torch.arange(kt.shape[1], device=dev)[None]
            j = torch.where((env > lim) & (k < nk[:, None]), k, torch.full_like(k, -1)).max(1).values
            slow = torch.where(a.abs() > 0, rate, torch.full_like(rate, 1e9)).min(1).values
            tail = torch.log(env.gather(1, (nk - 1)[:, None])[:, 0].clamp(min=1e-300) / lim).clamp(min=0) / slow
            end = torch.where(j == nk - 1, kt.gather(1, (nk - 1)[:, None])[:, 0] + tail, kt.gather(1, torch.minimum(j + 1, nk - 1)[:, None])[:, 0])
            return j, torch.floor((on + end) * SR).clamp(max=T - 1).long()
        n0 = torch.ceil(on * SR).clamp(min=0).long()
        j0, e0 = ends(a0)
        if F:
            j1, e1 = ends(a1)
        else:
            j1, e1 = torch.full_like(j0, -1), torch.full_like(e0, -1)
        e0 = torch.where((j0 >= 0) & (e0 >= n0), e0, n0 - 1)                               # a row not heard: ends before it starts
        e1 = torch.where((j1 >= 0) & (e1 >= n0), e1, n0 - 1)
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
            A, B = torch.gather(kt[q], 1, c), torch.gather(kt[q], 1, d)
            u = torch.where(B > A, (t - A) / torch.where(B > A, B - A, torch.ones_like(A)), torch.zeros_like(A)).clamp(0, 1)
            mix = lambda X: torch.gather(X[q], 1, c) * (1 - u) + torch.gather(X[q], 1, d) * u
            lg, ph = mix(kl), mix(kr)
            yd = torch.zeros((C,) + t.shape, dtype=F64, device=dev)
            yf = torch.zeros((F,) + t.shape, dtype=F64, device=dev)
            for h in range(a0.shape[1]):
                z = a0[q, h]
                if float(z.abs().max()) == 0:
                    continue
                o = torch.exp(lg - rate[q, h][:, None] * t)
                th = ev.TWO_PI * torch.remainder(f[q, h][:, None] * t, 1.0) + ph
                cs, sn = torch.cos(th) * o, torch.sin(th) * o
                for k in range(C):
                    v = z * G[k, q]
                    yd[k] += v.real[:, None] * cs - v.imag[:, None] * sn
                for k in range(F):
                    v = a1[q, h] * (1 if cturn[k] is None else cturn[k][q])
                    yf[k] += v.real[:, None] * cs - v.imag[:, None] * sn
            idx = n0[q][:, None] + i
            for k in range(C):
                ix = idx + dl[k, q][:, None]
                keep = (idx <= e0[q][:, None]) & (ix <= T - 1)
                out[k].index_add_(0, ix.clamp(max=T - 1).reshape(-1), torch.where(keep, yd[k], torch.zeros_like(yd[k])).reshape(-1))
            for k in range(F):
                ix = idx.clamp(max=T - 1) + (0 if bus[k] is None else bus[k][q][:, None] * T)
                fed[k].index_add_(0, ix.reshape(-1), torch.where(idx <= e1[q][:, None], yf[k], torch.zeros_like(yf[k])).reshape(-1))
            b = e
        if "noise" in only:
            keys = [kk] + ([up] if len(up) else [])
            sd = None if send is None else (lambda k, _s=send.cpu().numpy(), _k=np.asarray(KO.cpu().numpy()): float(_s[np.nonzero(_k == k)[0][0]]) if (_k == k).any() else 1.0)
            y, z = _noises(s, noise, keys, rng, mics, sd)
            out += y
            for k in range(F):
                fed[k, :T] += z
        if "ring" in only:
            E = s.ring.energy(m.ring, x, m.nums, Q, p, ctx=s.ctx.ringing(m) if getattr(s, "ctx", None) else None)
            tint = getattr(w, "tint", None)
            E = E if tint is None else E * 10 ** (tint["part"] / 10)[:, None]
            keep = torch.nonzero(E.max(1).values > 10 ** (quiet / 10))[:, 0]
            amp, fr = torch.sqrt(2 * E[keep]), torch.as_tensor(s.ring.f, dtype=F64, device=dev)[keep]
            ph = torch.as_tensor(rng.random(len(keep)), dtype=F64, device=dev)
            rk = KO[torch.as_tensor(s.ring.kof_t, device=dev)[keep]]
            Gr = torch.as_tensor(mics.gains(fr.cpu().numpy(), rk.cpu().numpy()), device=dev)
            if F:
                sq = torch.sqrt(send[torch.as_tensor(s.ring.kof_t, device=dev)][keep])
                pf = [ph] * F
                bs = [None] * F
                if turns is not None:
                    for k in range(C):
                        bs[k], c_ = turns[k](fr[:, None], torch.full_like(fr, 0.5)[:, None], ((amp * sq[:, None]).max(1).values.to(C128) * Gr[k])[:, None], sq ** 2)
                        pf[k] = ph + torch.angle(c_) / ev.TWO_PI
            nn = torch.arange(T, device=dev, dtype=F64)
            yy = (nn - s.ring.g0) / m2.RDT
            j = torch.clamp(yy.floor().long(), 0, s.ring.nt - 2)
            u = (yy - j).clamp(0, 1)
            for c in torch.arange(len(keep), device=dev).split(32):
                e_ = amp[c][:, j] * (1 - u) + amp[c][:, j + 1] * u
                th = ev.TWO_PI * torch.remainder(fr[c][:, None] * nn / SR + ph[c][:, None], 1.0)
                for k in range(C):
                    out[k] += (e_ * Gr[k, c].abs()[:, None] * torch.sin(th + torch.angle(Gr[k, c])[:, None])).sum(0)
                for k in range(F):
                    v = e_ * sq[c][:, None] * torch.sin(ev.TWO_PI * torch.remainder(fr[c][:, None] * nn / SR + pf[k][c][:, None], 1.0))
                    if bs[k] is None:
                        fed[k, :T] += v.sum(0)
                    else:
                        fed[k].view(nb, T).index_add_(0, bs[k][c], v)
        return out.cpu().numpy(), (fed.view(F, nb, T).cpu().numpy() if F else None)


def _conv(x, h, T):
    """x [.., T] (numpy) through h [.., L] (same leading shape or broadcast), the first T samples, on the card."""
    n = 1 << int(math.ceil(math.log2(T + h.shape[-1])))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.fft.rfft(torch.as_tensor(x, device=dev), n)
    H = torch.fft.rfft(torch.as_tensor(h, device=dev), n)
    return torch.fft.irfft(X * H, n)[..., :T].cpu().numpy()


def play(s, m, rng, mics, room=None, even=True, hiss=False, tails=16, only=None, quiet=-115.0, parts=False):
    """[C, T]: the window at the microphones in the room (None: dry). As spec_maestro.Song.draw: the seed from rng; the dry sound and the feed from default_rng(seed); the first tail from rng (its
    channel 0 Song.tail's), the others from default_rng([seed, 77]) (their second channels from [seed, 78]); even: each microphone's room evened (Even) over `tails` tails; hiss: the recording's
    floor (spec_maestro.Song.hiss), drawn on its own a channel. parts: (direct, room, hiss) apart."""
    seed = int(rng.integers(1 << 31))
    C = len(mics.pos)
    if C > 2 and room is not None:
        raise ValueError("a room for more than two microphones: their tails' coherence pairwise is not built")
    if room is None:
        y, _ = draw(s, m, np.random.default_rng(seed), mics, only, quiet)
        R = np.zeros_like(y)
    else:
        d, r2 = mics.spacing, np.random.default_rng([seed, 78])
        H = [room.tails(rng, r2, d, ch=C)]
        if even:
            more = np.random.default_rng([seed, 77])
            H += [room.tails(more, r2, d, ch=C) for _ in range(tails - 1)]
            turns = [Even(room, [h[c] for h in H]) for c in range(C)]
            y, z = draw(s, m, np.random.default_rng(seed), mics, only, quiet, send=room.send(m), turns=turns)
            R = np.stack([_conv(z[c], np.stack([h[c] for h in H]), z.shape[-1]).sum(0) for c in range(C)])
        else:
            y, z = draw(s, m, np.random.default_rng(seed), mics, only, quiet, send=room.send(m))
            R = _conv(z[0, 0][None], H[0], z.shape[-1])
    N = np.zeros_like(y)
    if hiss:
        N = np.stack([s.hiss(m, rng if c == 0 else np.random.default_rng([seed, 79 + c])) for c in range(C)])
    return (y, R, N) if parts else y + R + N

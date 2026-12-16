"""The audit of single notes as written (brief_fix A1, 2026-12-14): reads of a played note y against a reference take x, both float64 at grown.SR with the
note-on at sample `on` and the key-up at `up`. Pure numpy, so that it can later be pointed at music (a strike's stretch of a piece against the recording).
scripts/spec_gen.py audit RUN runs it on a model's draws, sets the flags' levels from the takes' own scatter, and checks each read on plants.

The reads (each two-sided: the model and the reference read the same way):
  start   the 1 ms rms envelope's first crossing of -20 and -40 dB re the note's peak (ms re the note-on);
  pre     the whole band's and the band over 2 kHz's mean square before the note-on (-300..-20 ms, -20..0 ms), dBFS;
  band    octave band x time stretch mean square (dBFS), smooth octave filters (squares summing to 1; a band's spread in time about its own inverse width);
  glide   the first partials' frequency per stretch by the slope of the phase in a narrow band around each (a spectral peak cannot see 5 Hz in 100 ms;
          the phase can); a stretch is read only when it is 3 or more of the band's own time sd long;
  between the power between the key's partials (spec_model.knock_mask) per octave in 0-10, 10-40, 40-150 ms (dBFS).
Audibility (a level a band must reach in a file with no floor to be called audible; set once, for every band, mine): the threshold of hearing in quiet
(ISO 226, about: 37, 17, 8, 4, 1, -3, -1, 14 dB SPL at the octaves' centres 88 Hz .. 10 kHz) with a playback where a full-scale sine is 100 dB SPL
(a mean square of 0 dBFS = 103 dB SPL) and the listening sets' gain of +12 dB (gen_notes2's): AUD = threshold - 103 - 12 dBFS (mean square).
"""
import math

import numpy as np
import scipy.fft as sfft

SR = 24000
BANDS = [(0, 125), (125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 12000)]
BNAME = ["<125", "125-250", "250-500", "500-1k", "1-2k", "2-4k", "4-8k", "8-12k"]
THR_SPL = np.array([37.0, 17.0, 8.0, 4.0, 1.0, -3.0, -1.0, 14.0])
GAIN_DB = 12.0
AUD = THR_SPL - 103.0 - GAIN_DB                      # dBFS mean square in the model's units
PRE_ST = [("-300..-20 ms", -0.300, -0.020), ("-20..0 ms", -0.020, 0.0)]
GL_WIN = [(2, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)]
BT_WIN = [(0, 10), (10, 40), (40, 150)]
dB = lambda x: 10 * np.log10(np.maximum(x, 1e-30))


def stretches(hold):
    """[(name, a, b, base)]: base "on" (s after the note-on, cut at the key-up) or "up" (s after the key-up)."""
    st = [("-300..-20 ms", -0.3, -0.02, "on"), ("-20..0 ms", -0.02, 0.0, "on"), ("0-10 ms", 0.0, 0.01, "on"), ("10-40 ms", 0.01, 0.04, "on"),
          ("40-150 ms", 0.04, 0.15, "on"), ("0.15-0.6 s", 0.15, 0.6, "on"), ("0.6 s-up", 0.6, 1e9, "on"), ("up..+150 ms", 0.0, 0.15, "up"),
          ("up+0.15..1 s", 0.15, 1.0, "up"), ("up+1..2 s", 1.0, 2.0, "up")]
    return st


SNAMES = [s[0] for s in stretches(6.0)]


def octave_gains(fr):
    """[8, len(fr)] smooth octave filters: rising from the band below's centre to the band's own and falling to the next band's (sin / cos of a smoothstep
    in log frequency; the squares sum to 1); the first flat below its centre, the last flat above its centre."""
    c = np.array([88.4, 176.8, 353.6, 707.1, 1414.2, 2828.4, 5656.9, 9798.0])
    lc = np.log2(c)
    lf = np.log2(np.maximum(fr, 1e-3))[None, :]
    sstep = lambda u: u * u * (3 - 2 * u)
    lo = np.concatenate([[lc[0] - 1], lc[:-1]])
    hi = np.concatenate([lc[1:], [lc[-1] + 1]])
    up = np.clip((lf - lo[:, None]) / (lc - lo)[:, None], 0, 1)
    dn = np.clip((lf - lc[:, None]) / (hi - lc)[:, None], 0, 1)
    g = np.where(lf < lc[:, None], np.sin(0.5 * np.pi * sstep(up)), np.cos(0.5 * np.pi * sstep(dn)))
    g[0, lf[0] < lc[0]] = 1.0
    g[-1, lf[0] >= lc[-1]] = 1.0
    return g


class Reader:
    """Reads of clips of one length T (the FFT size and the filters made once)."""

    def __init__(self, T):
        self.T = T
        self.n = 1 << int(math.ceil(math.log2(T + 8192)))
        self.fr = np.fft.rfftfreq(self.n, 1 / SR)
        self.og = octave_gains(self.fr)

    def bands(self, y):
        """[8, T] the octave bands' squared signals."""
        Y = sfft.rfft(y, self.n, workers=-1)
        return np.stack([sfft.irfft(Y * g, self.n, workers=-1)[:self.T] ** 2 for g in self.og]), Y

    def read(self, y, on, up, parts):
        """dict of reads of y (note-on at sample on, key-up at up; parts: [(frequency Hz, the band's FWHM Hz)] of the first partials)."""
        T = self.T
        out = {}
        # start: the 1 ms rms envelope, hop 0.25 ms
        h, w = SR // 4000, SR // 1000
        e2 = np.convolve(y * y, np.ones(w) / w, "same")[::h]
        te = np.arange(len(e2)) * h
        a0 = max(on - int(0.3 * SR), 0)
        pk = e2[(te >= on - int(0.02 * SR)) & (te <= on + int(0.3 * SR))].max()
        for thr in (20, 40):
            q = np.nonzero((te >= a0) & (e2 >= pk * 10 ** (-thr / 10)))[0]
            out[f"t{thr}"] = (te[q[0]] - on) / SR * 1e3 if len(q) else np.nan
        out["peak"] = dB(pk)
        # pre: whole band and over 2 kHz
        Y = sfft.rfft(y, self.n, workers=-1)
        yh = sfft.irfft(Y * (self.fr >= 2000), self.n)[:T]
        out["pre"] = np.array([[dB(np.mean(z[on + int(a * SR):on + int(b * SR)] ** 2)) for _, a, b in PRE_ST] for z in (y, yh)])
        # band x stretch
        B = np.stack([sfft.irfft(Y * g, self.n, workers=-1)[:T] ** 2 for g in self.og])
        st = stretches((up - on) / SR)
        L = np.full((len(st), 8), np.nan)
        for i, (_, a, b, base) in enumerate(st):
            if base == "on":
                i0, i1 = on + int(a * SR), min(on + int(min(b, 1e3) * SR), up if a >= 0 else on + int(b * SR))
            else:
                i0, i1 = up + int(a * SR), up + int(b * SR)
            i0, i1 = max(i0, 0), min(i1, T)
            if i1 - i0 >= int(0.002 * SR):
                L[i, :] = dB(B[:, i0:i1].mean(1))
        out["band"] = L
        # glide: the phase slope in a narrow band per partial
        G = np.full((3, len(GL_WIN)), np.nan)                      # always three rows (a key with fewer partials: nan)
        Lg = np.full((3, len(GL_WIN)), np.nan)
        for j, (fp, bw) in enumerate(parts[:3]):
            sdf = bw / 2.355
            z = sfft.ifft(np.concatenate([Y, np.zeros(self.n - len(Y))]) * 2 * np.exp(-0.5 * ((np.fft.fftfreq(self.n, 1 / SR) - fp) / sdf) ** 2))[:T]
            sdt = 1.0 / (2 * np.pi * sdf)
            for i, (a, b) in enumerate(GL_WIN):
                if (b - a) / 1e3 < 3 * sdt or on + int(b * SR / 1e3) > up:
                    continue
                s = z[on + int(a * SR / 1e3):on + int(b * SR / 1e3)]
                G[j, i] = np.angle(np.sum(s[1:] * np.conj(s[:-1]))) * SR / (2 * np.pi) - fp
                Lg[j, i] = dB(np.mean(np.abs(s) ** 2) / 2)
        out["glide"], out["glide_lv"] = G, Lg
        return out

    def between(self, y, on, mask_fn):
        """[3, 8] dBFS: the power between the partials (mask_fn(n) -> [n // 2 + 1] weights) per octave in 0-10, 10-40, 40-150 ms (per sample)."""
        nf = 1 << 13
        m = mask_fn(nf)
        fr = np.fft.rfftfreq(nf, 1 / SR)
        out = np.zeros((len(BT_WIN), 8))
        for i, (a, b) in enumerate(BT_WIN):
            s = y[on + int(a * SR / 1e3):on + int(b * SR / 1e3)]
            P = np.abs(sfft.rfft(s, nf)) ** 2 * 2 / (nf * len(s))         # Parseval: the sum over the bins is the segment's mean square
            for k, (lo, hi) in enumerate(BANDS):
                sel = (fr >= lo) & (fr < hi)
                out[i, k] = dB((P * m)[sel].sum())
        return out


def compare(rm, rr):
    """The model's reads minus the reference's (dB, ms, Hz)."""
    d = dict(t20=rm["t20"] - rr["t20"], t40=rm["t40"] - rr["t40"], pre=rm["pre"] - rr["pre"], band=rm["band"] - rr["band"],
             glide=rm["glide"] - rr["glide"])
    if "between" in rm:
        d["between"] = rm["between"] - rr["between"]
    return d


# ---------------------------------------------------------------- plants (each read is shown to see a fault of the size heard before it is believed)

def analytic(y):
    n = len(y)
    Y = np.fft.fft(y)
    h = np.zeros(n)
    h[0] = 1
    h[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        h[n // 2] = 1
    return sfft.ifft(Y * h)


def plant_glide(y, on, df=5.0, dur=0.1):
    """Every frequency shifted up by df Hz at the note-on, the shift falling straight to 0 over dur s (a single-sideband shift of the analytic signal)."""
    t = (np.arange(len(y)) - on) / SR
    d = np.where(t < 0, 0.0, np.where(t < dur, df * (1 - t / dur), 0.0))
    ph = 2 * np.pi * np.cumsum(d) / SR
    return np.real(analytic(y) * np.exp(1j * ph))


def plant_early(y, ms=5.0):
    s = int(round(ms * SR / 1e3))
    return np.concatenate([y[s:], np.zeros(s)])


def plant_hiss(y, db=-80.0, seed=0, lo=4000.0, hi=12000.0):
    """White noise of mean square db dBFS in lo..hi Hz over the whole clip."""
    rng = np.random.default_rng(seed)
    n = len(y)
    X = sfft.rfft(rng.standard_normal(n))
    fr = np.fft.rfftfreq(n, 1 / SR)
    x = sfft.irfft(X * ((fr >= lo) & (fr < hi)), n)
    x *= 10 ** (db / 20) / np.sqrt(np.mean(x ** 2))
    return y + x


def plant_ring(y, up, f=1000.0, db=-70.0, tau=0.4):
    """A tone at f Hz from the key-up on, mean square db dBFS at its start, decaying with time constant tau s (energy)."""
    t = (np.arange(len(y)) - up) / SR
    a = np.sqrt(2) * 10 ** (db / 20)
    return y + np.where(t >= 0, a * np.exp(-t / (2 * tau)) * np.sin(2 * np.pi * f * t), 0.0)


def plant_zigzag(y, on, fp, bw, db=6.0, knots_ms=(0, 1, 2, 4, 8, 16)):
    """The partial at fp (a band of FWHM bw) times a gain zigzagging +-db dB at the knots (straight in dB between, 0 dB after the last)."""
    n = len(y)
    Y = np.fft.fft(y)
    f = np.fft.fftfreq(n, 1 / SR)
    z = sfft.ifft(Y * 2 * np.exp(-0.5 * ((np.abs(f) - fp) / (bw / 2.355)) ** 2) * (f > 0))
    kd = np.array([db if i % 2 else -db for i in range(len(knots_ms))], float)
    kd[-1] = 0.0
    t = (np.arange(n) - on) / SR * 1e3
    g = 10 ** (np.interp(t, knots_ms, kd, left=0.0, right=0.0) / 20)
    return y + np.real(z * (g - 1))


def plant_burst(y, on, lo, hi, dur, over_db, seed=0):
    """Noise in lo..hi Hz over the first dur s after the note-on, its mean square over_db dB over y's own in that band and stretch (a strike noise of
    the size heard on file 01 of gen_notes2)."""
    n = len(y)
    fr = np.fft.rfftfreq(n, 1 / SR)
    m = (fr >= lo) & (fr < hi)
    yb = np.fft.irfft(np.fft.rfft(y) * m, n)
    a, b = on, on + int(dur * SR)
    ref = np.mean(yb[a:b] ** 2)
    x = np.fft.irfft(np.fft.rfft(np.random.default_rng(seed).standard_normal(n)) * m, n)
    env = np.zeros(n)
    env[a:b] = 1.0
    x = x * env
    x *= np.sqrt(ref * 10 ** (over_db / 10) / max(np.mean(x[a:b] ** 2), 1e-300))
    return y + x

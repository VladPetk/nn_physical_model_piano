"""E0b (docs/likelihood.md): when a note's sound first rises above its background, re its MIDI note-on.

A strictly causal player hears a note-on and must start the sound after it. In MAESTRO the sound starts ~7 ms after
the note-on at middle C and earlier in the treble (``losses.ONSET_DELAY_MS``, from the N0 detector); training on the
raw MIDI would teach a 7 ms lag, or sound before its cue. This module measures, per note, the earliest time the
note's band rises 3 dB over its background ("first rise"), without N0's threshold (10 % of the rise above a background
measured from the detected rise), and with no filter that spreads sound earlier than it starts:

- band: a causal Butterworth high-pass (forward filtering only: no pre-ringing; delay only, small in the band) at
  ``max(hp_min, 1.5 f0)``; both channels' power summed (a spaced pair can cancel a band in one channel);
- envelope: a trailing 1 ms average of the power (a step reaches +3 dB over a 20 dB lower background ~0.02 ms after
  it starts; a centred average would cross ~0.5 ms early);
- background: the median of the envelope in ``bg`` (s re the MIDI note-on);
- first rise: the first time after the background window where the envelope is >= ``rise_db`` over the background
  and stays there for ``hold`` s.
"""

import math

import numpy as np
from scipy.signal import butter, sosfilt


def f0_of(pitch):
    return 440.0 * 2.0 ** ((pitch - 69) / 12.0)


def band_power(x, sr, f0, hp_min=500.0, order=4):
    """``x[ch, n]`` -> summed causal high-passed power per sample."""
    fc = min(max(hp_min, 1.5 * f0), 0.4 * sr)
    sos = butter(order, fc, "highpass", fs=sr, output="sos")
    y = sosfilt(sos, np.asarray(x, np.float64), axis=-1)
    return (y * y).sum(0)


def trailing_mean(p, n):
    c = np.cumsum(np.concatenate([np.zeros(n), p]))
    return (c[n:] - c[:-n]) / n


def first_rise(x, sr, t0, f0, bg=(-0.100, -0.050), search_end=0.080, rise_db=3.0, hold=0.003, win=0.001,
               hp_min=500.0):
    """First rise (s re the MIDI onset) of the note whose MIDI onset is at sample ``t0`` of ``x[ch, n]``.

    Returns ``(rise, bg_power, peak_power)``; ``rise`` is NaN if the envelope never holds over the threshold.
    ``x`` must start at least 0.1 s before ``t0 + bg[0] * sr`` (the filter settles)."""
    p = trailing_mean(band_power(x, sr, f0, hp_min), max(1, int(round(win * sr))))
    i_bg0, i_bg1 = t0 + int(bg[0] * sr), t0 + int(bg[1] * sr)
    i_end = min(len(p), t0 + int(search_end * sr))
    b = float(np.median(p[i_bg0:i_bg1]))
    pk = float(p[i_bg1:i_end].max()) if i_end > i_bg1 else float("nan")
    above = p[i_bg1:i_end] >= b * 10 ** (rise_db / 10)
    h = max(1, int(round(hold * sr)))
    # first index where `above` holds for h samples in a row
    run = np.convolve(above.astype(np.int32), np.ones(h, np.int32), "valid")
    idx = np.nonzero(run == h)[0]
    rise = (i_bg1 + idx[0] - t0) / sr if len(idx) else float("nan")
    return rise, b, pk


def isolated(onsets, i, before, after):
    """True if no other onset lies within ``[t_i - before, t_i + after]``."""
    t = onsets[i]
    lo, hi = np.searchsorted(onsets, t - before), np.searchsorted(onsets, t + after, side="right")
    return hi - lo == 1


def quantile_fit(X, y, q=0.5, iters=200, eps=1e-4):
    """Linear quantile regression by iteratively reweighted least squares."""
    w = np.ones(len(y))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ beta
        w = np.where(r >= 0, q, 1 - q) / np.maximum(np.abs(r), eps)
        Xw = X * w[:, None]
        nb = np.linalg.solve(X.T @ Xw + 1e-9 * np.eye(X.shape[1]), Xw.T @ y)
        if np.max(np.abs(nb - beta)) < 1e-7:
            beta = nb
            break
        beta = nb
    return beta


def design(pitch, velocity):
    pitch, velocity = np.asarray(pitch, float), np.asarray(velocity, float)
    return np.stack([np.ones_like(pitch), pitch - 60, velocity - 64], 1)


def margin_for_share(resid_early, share):
    """The margin M (s) that leaves ``share`` of notes with sound before the retimed note-on.

    ``resid_early`` = law - first rise per note (positive: the sound starts before the law's time)."""
    return float(np.quantile(resid_early, 1 - share)) if len(resid_early) else float("nan")


def _self_check():  # a quick known answer (the unit test is tests/test_onset_timing.py)
    sr = 24000
    rng = np.random.default_rng(0)
    n = int(0.4 * sr)
    t0 = int(0.25 * sr)
    x = 1e-3 * rng.standard_normal((2, n))
    tt = np.arange(n - t0) / sr
    note = sum(np.sin(2 * math.pi * k * 261.6 * tt) / k for k in range(1, 20)) * np.exp(-tt / 0.5)
    x[:, t0:] += 0.3 * note
    r, b, pk = first_rise(x, sr, t0, 261.6)
    return r


if __name__ == "__main__":
    print(_self_check())

"""E0b's first-rise measure on synthetic notes with a known onset (pianonn/onset_timing.py)."""

import math

import numpy as np
import pytest

from pianonn.onset_timing import f0_of, first_rise, isolated, margin_for_share, quantile_fit, design

SR = 24000


def synth(pitch, onset_s, snr_db=30.0, rise_ms=1.0, seed=0, burst=None, n_s=0.45):
    """A note (decaying partials, a short hammer noise, an attack ramp) starting at ``onset_s`` in white noise
    ``snr_db`` under the note's peak; ``burst = (t_s, level_db_re_peak, dur_s)`` adds a noise burst."""
    rng = np.random.default_rng(seed)
    n = int(n_s * SR)
    i0 = int(round(onset_s * SR))
    f0 = f0_of(pitch)
    t = np.arange(n - i0) / SR
    ramp = np.minimum(1.0, t / (rise_ms * 1e-3)) if rise_ms > 0 else np.ones_like(t)
    ks = [k for k in range(1, 40) if k * f0 < 0.45 * SR]
    note = sum(np.sin(2 * math.pi * k * f0 * t + k) / k for k in ks) * np.exp(-t / 0.6)
    note = note + 0.3 * rng.standard_normal(len(t)) * np.exp(-t / 0.004)  # hammer noise
    note = note * ramp
    x = np.zeros((2, n))
    x[:, i0:] = note
    peak = np.sqrt(np.mean(x[0, i0:i0 + SR // 50] ** 2))
    x += peak * 10 ** (-snr_db / 20) * rng.standard_normal((2, n))
    if burst is not None:
        bt, lev, dur = burst
        j0, j1 = int(bt * SR), int((bt + dur) * SR)
        x[:, j0:j1] += peak * 10 ** (lev / 20) * rng.standard_normal((2, j1 - j0))
    return x


@pytest.mark.parametrize("pitch", [21, 40, 60, 84, 103])
def test_known_onset(pitch):
    onset = 0.25
    x = synth(pitch, onset)
    r, b, pk = first_rise(x, SR, int(onset * SR), f0_of(pitch))
    assert 0.0 <= r <= 0.0015, r  # at, or at most 1.5 ms after, the true onset; never before it


def test_moved_onset_moves_rise():
    for d in (-0.004, 0.003):
        x = synth(60, 0.25 + d)
        r, _, _ = first_rise(x, SR, int(0.25 * SR), f0_of(60))
        assert abs(r - d) <= 0.0015, (d, r)


def test_sees_early_burst():
    # a burst 6 ms before the onset, 15 dB under the note's peak (the background is 30 dB under): found
    x = synth(60, 0.25, burst=(0.244, -15.0, 0.004))
    r, _, _ = first_rise(x, SR, int(0.25 * SR), f0_of(60))
    assert -0.0065 <= r <= -0.005, r


def test_noise_only_is_nan_mostly():
    hits = 0
    for s in range(40):
        x = 1e-3 * np.random.default_rng(s).standard_normal((2, int(0.45 * SR)))
        r, _, _ = first_rise(x, SR, int(0.25 * SR), f0_of(60))
        hits += not math.isnan(r)
    assert hits <= 2, hits  # a 3 dB, 3 ms hold over white noise's median is rare


def test_helpers():
    on = np.array([0.0, 1.0, 1.05, 2.0])
    assert isolated(on, 0, 0.1, 0.04) and not isolated(on, 1, 0.1, 0.06) and isolated(on, 3, 0.1, 0.04)
    rng = np.random.default_rng(1)
    p, v = rng.integers(21, 109, 2000), rng.integers(20, 120, 2000)
    y = 7.0 - 0.3 * (p - 60) - 0.07 * (v - 64) + rng.laplace(0, 1.0, 2000)
    beta = quantile_fit(design(p, v), y)
    assert np.allclose(beta, [7.0, -0.3, -0.07], atol=0.15)
    assert abs(margin_for_share(rng.normal(0, 1, 100000), 0.05) - 1.645) < 0.03

"""The partial / between split of scripts/error_predict.py recovers known answers (docs/physics_revamp.md 15.8)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from error_predict import BANDS, NS, SR, band_db, band_split_db, key_partial_masks  # noqa: E402


def _freqs(B=4e-4):
    """An inharmonic partial table ``[88, 40]`` (the model's form, f_n = n f0 sqrt(1 + B n^2))."""
    f0 = 440.0 * 2 ** ((np.arange(88) + 21 - 69) / 12)
    n = np.arange(1, 41)
    return f0[:, None] * n * np.sqrt(1 + B * n ** 2)


def _tone(f, seconds, amps):
    t = np.arange(int(seconds * SR)) / SR
    return sum(a * np.cos(2 * np.pi * x * t + 0.7 * i) for i, (x, a) in enumerate(zip(f, amps)) if x < 0.45 * SR)


def test_tone_goes_to_partials_noise_between():
    rng = np.random.default_rng(0)
    freqs = _freqs()
    km = key_partial_masks(freqs)
    k = 36  # MIDI 57, A3, 220 Hz
    tone = _tone(freqs[k], 2.0, 1 / np.arange(1, 41))
    noise = 0.01 * rng.standard_normal(len(tone))
    x = np.stack([tone + noise] * 2, 1)
    F = len(band_db(x)[1])
    snd = np.zeros((F, 88))
    snd[:, k] = 64
    p, b, nb = band_split_db(x, snd, km)
    _, tot, _ = band_split_db(x, np.zeros_like(snd), km)  # nothing sounding: everything is "between"
    # power is conserved: partial + between = total
    assert np.allclose(10 * np.log10(10 ** (p / 10) + 10 ** (b / 10)), tot, atol=0.01)
    assert len(p) == F
    # in bands holding partials 2-10, the tone sits in "partials", and "between" holds about the noise
    tp, _, _ = band_split_db(np.stack([tone] * 2, 1), snd, km)
    _, nbb, _ = band_split_db(np.stack([noise] * 2, 1), snd, km)
    for j, (lo, hi) in enumerate(BANDS):
        has = np.any((freqs[k][1:10] >= lo) & (freqs[k][1:10] < hi))
        if has and nb[0, j] > 5:
            assert np.median(p[:, j] - tp[:, j]) < 0.5  # the noise adds little to the partials' bins
            assert np.median(b[:, j] - nbb[:, j]) < 3.0  # and the tone's leakage little to the between bins
            assert np.median(tp[:, j] - b[:, j]) > 15  # the partials stand well over the between level
    p0, _, nb0 = band_split_db(x, np.zeros_like(snd), km)
    f = np.fft.rfftfreq(NS, 1 / SR)
    assert np.all(p0 < -100) and np.all(nb0[0] == np.array([np.sum((f >= lo) & (f < hi)) for lo, hi in BANDS]))


def test_mistuned_partials_leave_the_mask():
    """A tone 50 cents off the table falls between: the split reads what the table says sounds."""
    freqs = _freqs()
    km = key_partial_masks(freqs)
    k = 60
    tone = _tone(freqs[k] * 2 ** (50 / 1200), 2.0, np.ones(40))
    x = np.stack([tone] * 2, 1)
    F = len(band_db(x)[1])
    snd = np.zeros((F, 88))
    snd[:, k] = 64
    p, b, _ = band_split_db(x, snd, km)
    j = next(j for j, (lo, hi) in enumerate(BANDS) if lo <= freqs[k][3] < hi)  # partial 4's band
    assert np.median(b[:, j] - p[:, j]) > 6

"""The causal graphic equaliser of scripts/error_correct.py (docs/physics_revamp.md 15.13)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from error_correct import GraphicEQ  # noqa: E402
from error_predict import BANDS, HOP, SR, band_db  # noqa: E402


def test_cascade_lands_on_targets():
    eq = GraphicEQ()
    rng = np.random.default_rng(0)
    for _ in range(5):  # smooth targets of a few dB, as the predictor's
        t = np.convolve(rng.normal(0, 3, len(BANDS) + 4), np.ones(5) / 5, mode="valid")
        r = eq.band_db(eq.gains_for(t))
        assert np.max(np.abs(r - t)) < 0.6, np.max(np.abs(r - t))


def test_flat_is_identity_and_bands_follow():
    eq = GraphicEQ()
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 4 * SR))
    F = x.shape[1] // HOP + 1
    assert np.allclose(eq.apply(x, np.zeros((F, len(BANDS))), HOP), x, atol=1e-9)
    t = np.linspace(-4, 4, len(BANDS))
    y = eq.apply(x, np.tile(t, (F, 1)), HOP)
    d = (band_db(y.T)[0] - band_db(x.T)[0])[20:].mean(0)  # after the first frames
    assert np.max(np.abs(d[2:] - t[2:])) < 1.0, d - t  # the 30-100 and 100-126 Hz bands span few STFT bins

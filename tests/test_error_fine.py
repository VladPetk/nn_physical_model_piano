"""The per-note partial measure of scripts/error_fine.py recovers known answers (docs/physics_revamp.md 15.10)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from error_fine import KNOTS, attack_db, long_power, partial_curves, partial_regions  # noqa: E402
from error_predict import SR, key_partial_masks  # noqa: E402


def _freqs(B=4e-4):
    f0 = 440.0 * 2 ** ((np.arange(88) + 21 - 69) / 12)
    n = np.arange(1, 97)
    return f0[:, None] * n * np.sqrt(1 + B * n ** 2)


def _note(f, t, on, amps, rates):
    """Partials ``f`` from ``on`` s, amplitude ``amps`` decaying at ``rates`` (1/s, amplitude)."""
    d = t - on
    y = np.zeros_like(t)
    m = d >= 0
    for i, (x, a, r) in enumerate(zip(f, amps, rates)):
        if x < 0.45 * SR:
            y[m] += a * np.exp(-r * d[m]) * np.cos(2 * np.pi * x * d[m] + 0.3 * i)
    return y


def _setup(seconds=7.0):
    freqs = _freqs()
    lo, hi = partial_regions(freqs)
    return freqs, key_partial_masks(freqs), lo, hi, np.arange(int(seconds * SR)) / SR


def test_known_level_and_decay_changes():
    freqs, km, lo, hi, t = _setup()
    k, on = 36, 0.5  # A3
    P = 96
    amps, rates = 1 / np.arange(1, P + 1), np.full(P, 1.0)
    a2, r2 = amps.copy(), rates.copy()
    a2[2] *= 10 ** (3 / 20)  # partial 3: +3 dB
    r2[5] += 6 * np.log(10) / 20  # partial 6: 6 dB/s faster
    rng = np.random.default_rng(0)
    noise = 1e-4 * rng.standard_normal(len(t))
    xr = np.stack([_note(freqs[k], t, on, a2, r2) + noise] * 2, 1)
    xm = np.stack([_note(freqs[k], t, on, amps, rates) + noise] * 2, 1)
    Pr, ft = long_power(xr)
    Pm, _ = long_power(xm)
    snd = np.zeros((len(ft), 88))
    snd[ft >= on, k] = 64
    ons = np.array([[k, on, 64, 1e9]])
    rec, ren, fl, nfr, _, _ = partial_curves(Pr, Pm, ft, ons, snd, km, lo, hi)
    d = rec[0] - ren[0]  # [K, NP]
    assert np.all(nfr[0, :, :10] > 0)
    assert np.allclose(d[:, 2], 3.0, atol=0.1)
    others = [0, 1, 3, 4, 6, 7, 8, 9, 15, 20]
    assert np.all(np.abs(d[:, others]) < 0.1)
    for j, (a, b) in enumerate(KNOTS):  # partial 6: -6 dB/s at the knot's frames (power-mean of the envelopes)
        tt = ft[(ft - on >= a) & (ft - on < b)] - on
        expect = 10 * np.log10(np.mean(np.exp(-2 * r2[5] * tt)) / np.mean(np.exp(-2 * rates[5] * tt)))
        assert abs(d[j, 5] - expect) < 0.3, (j, d[j, 5], expect)
    assert np.all(rec[0, :, :10] > fl[0, :, :10] + 20)  # the tone stands well over the clip's floor


def test_overlapping_partials_are_left_out():
    """With A4 sounding too, A3's even partials lie on A4's: not read; the odd ones still are."""
    freqs, km, lo, hi, t = _setup(3.0)
    k, on = 36, 0.3
    x = _note(freqs[k], t, on, np.ones(96), np.ones(96)) + _note(freqs[k + 12], t, on, np.ones(96), np.ones(96))
    x = np.stack([x] * 2, 1)
    Pw, ft = long_power(x)
    snd = np.zeros((len(ft), 88))
    snd[ft >= on, k] = snd[ft >= on, k + 12] = 64
    rec, _, _, _, _, _ = partial_curves(Pw, Pw, ft, np.array([[k, on, 64, 1e9]]), snd, km, lo, hi)
    # read exactly where no bin of the partial's region is in A4's regions (inharmonicity parts the high ones)
    shared = np.array([km[k + 12, lo[k, n]: hi[k, n] + 1].any() for n in range(16)])
    assert shared[1:8:2].all() and not shared[0:16:2].any()  # A3's partials 2, 4, 6, 8 lie on A4's 1-4
    assert np.array_equal(np.isnan(rec[0, :3, :16]), np.broadcast_to(shared, (3, 16)))
    # struck again: the first strike's frames end where the next one's window begins
    rec2, _, _, nfr, _, _ = partial_curves(Pw, Pw, ft, np.array([[k, on, 64, on + 0.5]]), snd, km, lo, hi)
    assert np.all(nfr[0, 3:] == 0) and np.all(nfr[0, 0, 0:16:2] > 0)


def test_attack_bands_see_a_click():
    t = np.arange(SR) / SR
    x = np.zeros((len(t), 2))
    x[12000:12024] = 1.0  # a 1 ms click at 0.5 s
    db, at = attack_db(x)
    j = np.argmax(db[:, 3])
    assert abs(at[j] - 0.5) < 0.006 and db[j, 3] > db[0, 3] + 100


def test_prominence_over_the_gaps():
    """A partial over quiet surroundings stands far over its gaps; buried in noise of its own level per bin, not."""
    from error_fine import partial_gaps

    freqs, km, lo, hi, t = _setup(3.0)
    gaps = partial_gaps(freqs)
    k, on = 48, 0.3  # A4
    tone = _note(freqs[k], t, on, np.full(96, 0.1), np.ones(96))
    rng = np.random.default_rng(1)
    snd = None
    out = {}
    for name, level in (("quiet", 1e-5), ("noisy", 1.0)):
        x = np.stack([tone + level * rng.standard_normal(len(t))] * 2, 1)
        Pw, ft = long_power(x)
        snd = np.zeros((len(ft), 88))
        snd[ft >= on, k] = 64
        out[name] = partial_curves(Pw, Pw, ft, np.array([[k, on, 64, 1e9]]), snd, km, lo, hi, gaps)[4][0]
    assert np.all(out["quiet"][:3, :8] > 40)
    assert np.all(out["noisy"][:3, :8] < 10)

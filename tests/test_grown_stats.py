"""scripts/grown_stats.py: the notes' ends, and the energy fit on a made-up band whose tables are known."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import grown_stats as G  # noqa: E402
from pianonn.bench import effective_ends  # noqa: E402


def test_fast_ends_matches_effective_ends():
    rng = np.random.default_rng(0)
    on = np.sort(rng.uniform(0, 60, 400))
    notes = np.stack([rng.integers(21, 109, 400), on, on + rng.uniform(0.05, 3.0, 400), rng.integers(1, 128, 400)], 1).astype(float)
    pt = np.sort(rng.uniform(0, 62, 150))
    pv = rng.choice([0.0, 30.0, 64.0, 127.0], 150)
    assert np.allclose(G.fast_ends(notes, pt, pv), effective_ends(notes, pt, pv))
    assert np.allclose(G.fast_ends(notes, np.zeros(0), np.zeros(0)), notes[:, 2])


def test_energy_fit_recovers_known_tables():
    """Two keys with a partial in one band, struck at random and often together, each strike with a random phase:
    the fitted tables are the energies the strikes were made with."""
    rng = np.random.default_rng(1)
    fs, dur = 48.0, 2400.0
    parts = [(60, 1, 261.6, 12.0), (48, 2, 262.0, 12.0)]
    rate = {60: 1.5, 48: 0.6}                                     # energy decay 1/s
    level = {60: 1.0, 48: 0.3}
    n = 1500
    key = rng.choice([60, 48], n)
    on = np.sort(rng.uniform(1, dur - 20, n))
    on[1::3] = on[0:-1:3][:len(on[1::3])] + rng.normal(0, 0.015, len(on[1::3]))      # a third struck with the one before
    o = np.argsort(on)
    key, on = key[o], on[o]
    end = on + rng.uniform(0.3, 4.0, n)
    vel = np.full(n, 70.0)
    t = np.arange(int(dur * fs)) / fs
    z = np.zeros(len(t), complex)
    for k, t0, t1 in zip(key, on, end):
        m = (t >= t0) & (t < t1)
        z[m] += np.sqrt(level[k] * np.exp(-rate[k] * (t[m] - t0))) * np.exp(2j * np.pi * rng.uniform())
    B = G.Band(261.8, parts, no_pedal=True)
    B.add_piece(z, fs, key, on, end, vel, np.zeros(n), np.zeros(n))
    B.solve(iters=300)
    cen = 0.5 * (G.EDGES[:-1] + G.EDGES[1:])
    for u, k in (((60, 1), 60), ((48, 2), 48)):
        T, N = B.table(u)[0, 0, 2], B.support(u)[0, 0, 2]
        ok = (G.EDGES[:-1] >= 0.03) & (N >= 100)
        truth = level[k] * (np.exp(-rate[k] * G.EDGES[:-1]) - np.exp(-rate[k] * G.EDGES[1:])) / (rate[k] * np.diff(G.EDGES))
        err = 10 * np.log10(T[ok] / truth[ok])
        assert ok.sum() >= 8
        assert np.median(np.abs(err)) < 0.5, (u, err)
        assert np.max(np.abs(err)) < 2.0, (u, err, cen[ok])

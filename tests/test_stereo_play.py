"""pianonn/stereo_play.py on known answers, without a learnt model (the checks with mm3: scripts/stereo_play.py check)."""
import math

import numpy as np
import pytest
import torch

from pianonn import spec_gen as sg, spec_maestro as sh, stereo_play as SP


@pytest.fixture(scope="module")
def mics():
    return SP.Mics()


def test_gains_keep_the_mean_power(mics):
    rng = np.random.default_rng(0)
    f, k = rng.uniform(30, 11000, 500), rng.integers(21, 109, 500)
    G = mics.gains(f, k)
    assert G.shape == (2, 500)
    assert np.allclose((abs(G) ** 2).mean(0), 1.0)
    assert np.allclose(mics.gains(-f, k), np.conj(G))                                    # a negative frequency: the conjugate
    assert np.std(20 * np.log10(abs(G[0]) / abs(G[1]))) > 2.0                             # it does split them


def test_band_gains_keep_the_mean_power(mics):
    for k in (21, 60, 108):
        g = mics.band_gains(k)
        assert g.shape == (2, sg.NB)
        assert np.allclose((g ** 2).mean(0), 1.0)


def test_arrivals_from_geometry(mics):
    d = mics.delay
    assert d.min() == 0 and d.shape == (2, 88)
    B = np.array([*SP.bridge(21), 0.0])
    want = np.sqrt(((B - mics.pos[0]) ** 2).sum()) / SP.C_AIR
    top = min(np.sqrt(((np.array([*SP.bridge(k), 0.0]) - p) ** 2).sum()) for k in range(21, 109) for p in mics.pos) / SP.C_AIR
    assert abs(d[0, 0] - (want - top) * SP.SR) <= 0.5                                     # key 21 at the left microphone
    assert d[:, 0].mean() > d[:, -1].mean()                                               # the pair is on the treble side: the bass comes later


def test_unit():
    U = SP.Unit()
    assert np.all(U.gains([100.0, 200.0], [60, 61]) == 1) and U.band_gains(60).shape == (1, sg.NB)


@pytest.mark.parametrize("t60,lev", [(SP.SMALL, -4.0), (SP.HALL, -3.0)])
def test_made_room(t60, lev):
    """Each band's decay (backward integration of its own band in the tail) and level against the setting; the whole energy against level_db for a white input."""
    R = SP.Room.made(t60, lev)
    assert abs(10 * np.log10((SP.band_shares() * R.levels[0]).sum()) - lev) < 1e-9
    H = np.stack([R.tails(np.random.default_rng([j, 1]), np.random.default_rng([j, 2]), 0.5) for j in range(8)])
    whole = 10 * np.log10((H ** 2).sum(-1).mean())
    assert abs(whole - lev) < 0.3
    n = H.shape[-1]
    N = 1 << int(math.ceil(math.log2(n)))
    f = np.fft.rfftfreq(N, 1 / SP.SR)
    Gb = sg.band_gains(f)
    X = np.fft.rfft(H, N, axis=-1)
    T60 = R.t60()
    for b, c in enumerate(SP.band_centres()):
        if c < 120 or c > 8500:
            continue
        y = np.fft.irfft(X * Gb[b], N, axis=-1)[..., :n]
        L = 10 * np.log10(np.cumsum(((y ** 2).mean((0, 1)))[::-1])[::-1])
        L -= L[0]
        t = np.arange(n) / SP.SR
        s = (L < -5) & (L > -35)
        got = -60 / np.polyfit(t[s], L[s], 1)[0]
        assert abs(got / T60[b] - 1) < 0.08, (c, got, T60[b])


def test_tails_coherence():
    """The two channels alike as a diffuse field at d: their correlation in a band against sinc(2 f d / c), at a low and a high band."""
    R = SP.Room.made(SP.HALL, -3.0)
    H = np.stack([R.tails(np.random.default_rng([j, 3]), np.random.default_rng([j, 4]), 0.5) for j in range(8)])
    n = H.shape[-1]
    N = 1 << int(math.ceil(math.log2(n)))
    f = np.fft.rfftfreq(N, 1 / SP.SR)
    Gb = sg.band_gains(f)
    X = np.fft.rfft(H, N, axis=-1)
    for c0 in (125.0, 2000.0):
        b = int(np.argmin(abs(SP.band_centres() - c0)))
        y = np.fft.irfft(X * Gb[b], N, axis=-1)[..., :n]
        got = (y[:, 0] * y[:, 1]).sum() / np.sqrt((y[:, 0] ** 2).sum() * (y[:, 1] ** 2).sum())
        want = (Gb[b] ** 2 @ np.sinc(2 * f * 0.5 / SP.C_AIR)) / (Gb[b] ** 2).sum()
        assert abs(got - want) < 0.06, (c0, got, want)
    one = R.tails(np.random.default_rng(1), np.random.default_rng(2), 0.0)
    assert np.allclose(one[0], one[1])                                                    # d = 0: the same tail


class _M:
    """The numbers room_fades reads, a bank of five fades."""

    def __init__(self):
        rng = np.random.default_rng(4)
        self.h = {"bank": torch.as_tensor(rng.uniform(-30, -5, (5, len(sh.ROOM_F))), dtype=torch.float64), "rk": torch.as_tensor(rng.normal(0, 2, 88), dtype=torch.float64)}


@pytest.fixture
def bank():
    old = sh.ROOM_FADES
    sh.ROOM_FADES = (0.25, 0.5, 1, 2, 4)
    yield _M()
    sh.ROOM_FADES = old


def test_recorded_room_is_the_one_channel_tail(bank):
    R = SP.Room.as_recorded(bank)
    h = R.tails(np.random.default_rng(9), np.random.default_rng(10), 0.5)
    h0 = sh.Song.tail(None, bank, np.random.default_rng(9))
    assert h.shape[1] == len(h0) and np.allclose(h[0], h0, rtol=0, atol=1e-12 * np.abs(h0).max())
    assert torch.allclose(R.send(bank), torch.exp(bank.h["rk"] * math.log(10) / 10))
    tails = [R.tails(np.random.default_rng(j), np.random.default_rng(j + 50), 0.5)[0] for j in range(3)]
    assert np.allclose(SP.Even(R, tails).p, sh.Even(bank, tails).p)


def test_made_room_has_no_send(bank):
    R = SP.Room.made(SP.SMALL, -4.0)
    assert torch.all(R.send(bank) == 1)

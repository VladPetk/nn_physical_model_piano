"""pianonn/live.py on known answers, without a learnt model (CPU, small). The checks with mm4 itself (check 1: today's knots give today's rows; check 4: the events after T removed
leave the samples before T): scripts/live.py check1 / check4 and scratch/live/check1_*.json, check4.json."""
import math
import types

import numpy as np
import pytest
import torch

from pianonn import live as L, spec_gen as sg, stereo_play as SP

SR = L.SR
F64 = torch.float64


@pytest.fixture(scope="module")
def live():
    """A Live with what synth() needs and nothing learnt: the audience pair, unit sends, no room."""
    lv = L.Live.__new__(L.Live)
    lv.dev, lv.mics, lv.quiet, lv.form, lv.gain = torch.device("cpu"), SP.Mics(), -115.0, None, 1.0
    lv.keys = list(range(21, 109))
    lv.send = torch.ones(88, dtype=F64)
    lv.table, lv.m = None, None
    return lv


def song(T):
    return types.SimpleNamespace(win=types.SimpleNamespace(T=T, S=10, keyups=np.zeros(0, int)))


def rows(kt, lg, ph, on=0.1, tau=0.0, f=(220.0, 220.7), rate=(1.0, 3.0), a=(1.0, 0.5j), key=57):
    """One strike's partial: two modes under one envelope (kt, lg, ph [nk])."""
    KM = 8
    n = len(kt)
    T = lambda q, t=F64: torch.as_tensor(np.asarray(q), dtype=t)[None]
    pad = lambda q, v: np.concatenate([np.asarray(q), np.full(KM - len(q), v)])
    return L.Rows(f=T(pad(f, f[0])), rate=T(pad(rate, rate[0])), a=T(pad(a, 0), torch.complex128), kt=T(kt), lg=T(lg), ph=T(ph), nk=torch.tensor([n]), on=torch.tensor([on], dtype=F64),
                  tau=torch.tensor([tau], dtype=F64), key=torch.tensor([key]), src=torch.tensor([0]), kind=torch.tensor([0]), info=T(kt), mem=torch.tensor([0]), mode=torch.tensor([0]),
                  part=torch.tensor([0]))


def test_a_knot_on_the_line_changes_nothing(live):
    """Check 1's principle: an event inserts a knot at the current value (straight between its neighbours), and the curve continues: the samples are the same."""
    kt, lg, ph = [0.0, 0.05, 0.3, 1.2], [0.0, -0.4, -1.5, -3.0], [0.0, 0.1, 0.25, 0.4]
    e = 0.71                                                                               # an event between the knots at 0.3 and 1.2 s
    u = (e - 0.3) / 0.9
    kt2, lg2, ph2 = kt[:3] + [e] + kt[3:], lg[:3] + [lg[2] + u * (lg[3] - lg[2])] + lg[3:], ph[:3] + [ph[2] + u * (ph[3] - ph[2])] + ph[3:]
    T = int(1.5 * SR)
    a, _ = live.synth(song(T), rows(kt, lg, ph), 0, 1, end="today")
    b, _ = live.synth(song(T), rows(kt2, lg2, ph2), 0, 1, end="today")
    assert a.abs().max() > 0.1
    assert float((a - b).abs().max()) < 1e-12


def test_rise_factor_is_the_twin(live):
    """The rise (1 - exp(-t / tau)) on the envelope equals spec_gen.rise_rows' twin (amplitude -a, rate + 1 / tau) with rise = 1."""
    kt, lg, ph = [0.0, 0.004, 0.5], [0.0, 0.1, -0.8], [0.0, 0.0, 0.2]
    T = int(0.6 * SR)
    tau = 6e-4
    a, _ = live.synth(song(T), rows(kt, lg, ph, tau=tau), 0, 1, end="today")
    R = rows(kt, lg, ph)
    p = dict(are=R.a.real, aim=R.a.imag, rate=R.rate, f=R.f, kt=R.kt)
    q = sg.rise_rows(p, torch.tensor([tau], dtype=F64), 1)
    R2 = L.Rows.cat(R, rows(kt, lg, ph, rate=tuple(q["rate"][1, :2].tolist()), a=tuple(torch.complex(q["are"][1], q["aim"][1])[:2].tolist())))
    b, _ = live.synth(song(T), R2, 0, 1, end="today")
    assert float((a - b).abs().max()) < 1e-9 * float(a.abs().max())


def test_the_end_of_a_row_looks_one_knot_ahead(live):
    """The causal end: the first knot under `quiet` whose next knot is under it too (both known there); today's: the last knot over it. Same for a fall that does not come back."""
    kt = [0.0, 0.5, 1.0, 2.0, 3.0]
    lg = [0.0, -3.0, -14.0, -40.0, -60.0]                                                  # log amplitude: under -115 dB from about 1.0 s
    T = int(4.0 * SR)
    a, _ = live.synth(song(T), rows(kt, lg, [0.0] * 5, rate=(0.0, 0.0)), 0, 1, end="today")
    b, _ = live.synth(song(T), rows(kt, lg, [0.0] * 5, rate=(0.0, 0.0)), 0, 1, end="causal")
    assert float((a - b).abs().max()) == 0.0


def test_rows_after_t_leave_the_samples_before_t(live):
    """Check 4 in small: a row struck after T adds nothing before T (its whole-sample delay only puts it later)."""
    T = int(1.0 * SR)
    r1 = rows([0.0, 0.2, 0.9], [0.0, -0.5, -2.0], [0.0] * 3, on=0.05)
    r2 = rows([0.0, 0.2, 0.9], [0.0, -0.5, -2.0], [0.0] * 3, on=0.6, key=30)
    a, _ = live.synth(song(T), r1, 0, 1)
    b, _ = live.synth(song(T), L.Rows.cat(r1, r2), 0, 1)
    n = int(0.6 * SR)
    assert float((a - b)[:, :n].abs().max()) == 0.0 and float((a - b)[:, n:].abs().max()) > 0.01


def test_variances_start_at_the_event_and_ignore_later_ones():
    t = (torch.arange(int(1.0 * SR), dtype=F64) - 2400) / SR
    var = torch.rand(2, sg.NB, len(sg.NOISE_KS) - 2, dtype=F64, generator=torch.Generator().manual_seed(0))
    v_all = L.variances([(np.array([0.2, 0.55]), var, sg.NOISE_KS)], t)
    v_one = L.variances([(np.array([0.2]), var[:1], sg.NOISE_KS)], t)
    n = int(torch.searchsorted(t, 0.55))
    assert float((v_all - v_one)[:, :n].abs().max()) == 0.0
    assert float(v_one[:, t < 0.2].abs().max()) == 0.0                                    # nothing before the event (today's knots begin 4 ms before it)
    assert float(v_one[:, (t >= 0.2) & (t < 0.21)].max()) > 0


def test_band_filters_minimum_phase():
    """The noise bands as minimum-phase filters: causal by construction, the same magnitude as spec_gen.band_gains where it matters, most energy early."""
    n = 1 << 16
    H = L.band_filters(n)
    fr = np.fft.rfftfreq(n, 1 / SR)
    G = sg.band_gains(fr)
    X = np.abs(np.fft.rfft(H, n, axis=1))
    for b in range(sg.NB):
        k = G[b] > 1e-2
        assert np.abs(20 * np.log10(X[b, k] / G[b, k])).max() < 0.1, b
        far = np.abs(np.log2(np.maximum(fr, 1.0) / np.sqrt(sg.NOISE_EDGES[b] * sg.NOISE_EDGES[b + 1]))) > 2
        assert (X[b] ** 2 * far).sum() < 1e-9 * (X[b] ** 2).sum(), b                     # nothing leaks far from the band (the top octave under the soft pedal)
    e = np.cumsum(H ** 2, 1) / (H ** 2).sum(1, keepdims=True)
    assert (e[:, int(0.45 * SR)] > 0.99).all()                                            # every band 99 % of its energy within 450 ms (the 25 Hz band: 411 ms)
    assert (e[12:, int(0.03 * SR)] > 0.99).all()                                          # from 400 Hz up within 30 ms


def test_prune_stop_is_causal():
    """A source's stop is the first decision time it is under its band's level by thr and under the floor: what comes after does not move it."""
    pr = L.Prune(30.0, -70.0)
    pr.B = torch.full((sg.NB, 100), 1e-3, dtype=F64)
    P = torch.full((1, 100), 1e-6, dtype=F64) * torch.exp(-torch.arange(100, dtype=F64) / 5)
    s1 = int(pr._stop(P, torch.tensor([3])))
    P2 = P.clone()
    P2[:, s1 + 5:] = 1.0                                                                   # it would come back later: the stop stays
    assert int(pr._stop(P2, torch.tensor([3]))) == s1
    assert float(P[0, s1]) < 1e-3 * 1e-3 and float(P[0, s1]) < 1e-7


def test_flat_tails_are_even_and_keep_the_fall():
    """r1e: steady partials far more even over frequency than one random tail; each band's decay and level as the room's (stereo_play.Room.made, a small room)."""
    R = SP.Room.made(SP.SMALL, -4.0)
    h = R.tails(np.random.default_rng(1), np.random.default_rng(2), 0.5)
    e = L.flat_tails(R, h, iters=20, dev="cpu")
    assert max(L.spread_db(R, e)) < 0.5 * min(L.spread_db(R, h))
    for (c, t60, t60s, lev, levs, coh), (_, t0, *_) in zip(L.room_read(R, e), L.room_read(R, h)):
        assert abs(t60 - t0) < 0.15 * t0 and abs(lev - levs) < 1.0, c

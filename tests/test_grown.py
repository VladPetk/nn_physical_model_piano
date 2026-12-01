"""The grown synth's kernel (pianonn/grown.py, pianonn/csrc/grown.c) against its numpy definition and known answers."""

import numpy as np
import pytest

from pianonn import grown

SR = grown.SR


def _bank(rng, T, blocks, act=False, dmp=False, design_off=False, frame=8, cpl=False):
    K = len(blocks)
    f = np.sort(rng.uniform(200, 9000, K))
    for b in np.unique(blocks):                       # the modes of a block lie close together
        i = np.nonzero(np.asarray(blocks) == b)[0]
        f[i] = f[i[0]] + np.arange(len(i)) * rng.uniform(0.3, 3.0)
    rate = rng.uniform(1.0, 20.0, K)
    NF = T // frame + 1
    grp = np.arange(K) % 2 if cpl else np.asarray(blocks) % 2
    w = np.stack([grown.burst_window(NF, frame, [40 + 30 * g, 300 + 20 * g], lead_ms=0.5, len_ms=2.0) for g in range(2)])
    R = 1e-4
    kw = {}
    if act:
        a = np.ones((2, NF), np.uint8)
        a[0, :3] = 0
        a[1, NF // 2:NF // 2 + 9] = 0
        a[0, -6:] = 0
        kw["act"] = a
    if dmp:
        d = np.zeros((2, NF))
        d[0, NF // 3:] = 40.0
        d[1, NF // 4:NF // 2] = 15.0
        kw["dmp"] = d
        kw["dk"] = rng.uniform(0.5, 2.0, K)
    if design_off:
        kw["f_d"] = f + rng.normal(0, 0.5, K)
        kw["rate_d"] = rate * np.exp(rng.normal(0, 0.2, K))
    if cpl:
        c = np.zeros((2, NF), np.uint8)
        c[0, 4:14] = 1
        c[1, 8:20] = 1
        c[0, 36:50] = 1
        c[1, 40:44] = 1
        kw["cpl"] = c
    return grown.Bank(f, rate, rng.uniform(0.1, 1.0, K), grown.floor_q(3.0, rate, R), w, R, cluster=blocks, grp=grp,
                      frame=frame, **kw)


@pytest.mark.parametrize("blocks,act,dmp,cpl", [([0, 1, 2, 3], False, False, False),
                                                ([0, 1, 1, 2, 3, 3, 3], False, False, False),
                                                ([0, 1, 1, 2, 3, 3, 3], True, True, False), ([0, 0, 0, 0], False, False, False),
                                                ([0, 1, 1, 2, 3, 3, 3, 4, 5], False, False, True),
                                                ([0, 1, 1, 2, 3, 3, 3, 4, 5], True, True, True)])
def test_kernel_matches_definition(blocks, act, dmp, cpl):
    rng = np.random.default_rng(3)
    T = 700
    bank = _bank(rng, T, blocks, act, dmp, design_off=True, cpl=cpl)
    y = rng.normal(0, 0.05, T) + 0.3 * np.sin(2 * np.pi * bank.f[1] * np.arange(T) / SR) * (np.arange(T) > 60)
    e, ex = bank.run(y, want_F=True)
    e0, F0 = grown.reference_run(bank, y)
    assert np.abs(e - e0).max() < 1e-10
    assert np.abs(ex["F"] / F0 - 1).max() < 1e-9
    back = bank.run(e, freerun=True)
    assert np.abs(back - y).max() < 1e-10
    y1, _ = grown.reference_run(bank, e, freerun=True)
    assert np.abs(y1 - y).max() < 1e-10


@pytest.mark.parametrize("act,dmp,cpl", [(False, False, False), (True, True, False), (True, True, True)])
def test_gradient_matches_finite_differences(act, dmp, cpl):
    rng = np.random.default_rng(5)
    T = 2600
    blocks = [0, 1, 1, 2, 3, 3, 3]
    bank = _bank(rng, T, blocks, act, dmp, design_off=True, cpl=cpl)
    t = np.arange(T)
    y = rng.normal(0, 0.01, T)
    for k in range(bank.K):
        y += rng.uniform(0.1, 0.4) * np.exp(-bank.rate[k] * t / SR) * np.cos(
            2 * np.pi * (bank.f[k] + 0.4) * t / SR + rng.uniform(0, 6.28)) * (t > 60)

    def loss(b):
        return grown.frame_loss(b.run(y), 64)[0]

    e = bank.run(y)
    L, de, _ = grown.frame_loss(e, 64)
    gf, gr, gd = bank.grad(y, de)
    for name, g, h in (("f", gf, 1e-4), ("rate", gr, 1e-4), ("dk", gd, 1e-5)):
        if name == "dk" and not dmp:
            continue
        for k in range(bank.K):
            vals = []
            for sgn in (+1, -1):
                arr = getattr(bank, name)
                keep = arr[k]
                arr[k] = keep + sgn * h
                vals.append(loss(bank))
                arr[k] = keep
            fd = (vals[0] - vals[1]) / (2 * h)
            assert abs(fd - g[k]) <= 1e-5 * max(1.0, abs(fd)) + 1e-6 * np.abs(g).max(), (name, k, fd, g[k])


def test_innovation_returns_to_the_planted_noise():
    """A note of the bank's own class with the exact table: after the burst the innovation is the noise."""
    rng = np.random.default_rng(7)
    T, on = int(1.2 * SR), 2400
    f = 261.6 * np.arange(1, 17) * np.sqrt(1 + 4e-4 * np.arange(1, 17) ** 2)
    rate = np.full(16, 6.908 / 3.0)
    t = np.arange(T) - on
    clean = np.zeros(T)
    for i in range(16):
        clean += (t >= 0) / (1 + i) * np.exp(-rate[i] * np.maximum(t, 0) / SR) * np.cos(
            2 * np.pi * f[i] * t / SR + rng.uniform(0, 6.28))
    R = np.mean(clean[on:on + 2400] ** 2) * 1e-6
    y = clean + rng.normal(0, np.sqrt(R), T)
    frame = 8
    NF = T // frame + 1
    w = grown.burst_window(NF, frame, [on], lead_ms=0.5, len_ms=2.0)
    bank = grown.Bank(f, rate, np.full(16, 0.1), grown.floor_q(0.0, rate, R), w, R, frame=frame)
    e = bank.run(y)
    late = grown.bits_over_floor(e, R, lo=on + int(0.1 * SR))
    pre = grown.bits_over_floor(e, R, hi=on - 100)
    assert abs(pre) < 0.05 and abs(late) < 0.05, (pre, late)
    assert np.abs(bank.run(e, freerun=True) - y).max() < 1e-9


def test_band_loss_gradient_and_zero():
    rng = np.random.default_rng(9)
    R = 0.01
    e = rng.normal(0, 0.1, 5000) + 0.2 * np.sin(0.3 * np.arange(5000))
    L, de, n = grown.band_loss(e, R)
    for i in (10, 777, 2500, 4990):
        h = 1e-6
        ep, em = e.copy(), e.copy()
        ep[i] += h
        em[i] -= h
        fd = (grown.band_loss(ep, R, want_grad=False)[0] - grown.band_loss(em, R, want_grad=False)[0]) / (2 * h)
        assert abs(fd - de[i]) < 1e-5 * max(1.0, abs(fd)), (i, fd, de[i])
    w = rng.normal(0, np.sqrt(R), 400000)
    L, _, n = grown.band_loss(w, R, want_grad=False)
    assert abs(L / n) < 0.1                                    # the profiling bias: about -0.07 nats per term


def test_correlated_burst_matches_definition():
    rng = np.random.default_rng(13)
    T = 600
    blocks = [0, 1, 1, 2, 3, 3, 3]
    bank0 = _bank(rng, T, blocks, act=True, dmp=False, design_off=True)
    CX = {}
    for c in (1, 3):
        k = np.nonzero(np.asarray(blocks) == c)[0]
        A = rng.normal(size=(len(k), len(k))) + 1j * rng.normal(size=(len(k), len(k)))
        C = A @ A.conj().T
        d = np.sqrt(2 * bank0.Q[k] / np.diag(C).real)
        CX[c] = C * d[:, None] * d[None]                       # the diagonal equals 2 Q
    Rf = bank0.R * (1 + 50 * np.exp(-np.abs(np.arange(bank0.NF) - 8) / 6.0))
    bank = grown.Bank(bank0.f, bank0.rate, bank0.Q, bank0.qfl, bank0.w, bank0.R, cluster=blocks, grp=bank0.grp,
                      f_d=bank0.f_d, rate_d=bank0.rate_d, act=bank0.act, xc=np.asarray(blocks), CX=CX, Rf=Rf)
    y = rng.normal(0, 0.05, T) + 0.3 * np.sin(2 * np.pi * bank.f[1] * np.arange(T) / SR) * (np.arange(T) > 60)
    e = bank.run(y)
    e0, _ = grown.reference_run(bank, y)
    assert np.abs(e - e0).max() < 1e-10
    assert np.abs(e - bank0.run(y)).max() > 1e-6               # and it changes something
    b2 = grown.Bank(bank0.f, bank0.rate, bank0.Q, bank0.qfl, bank0.w, bank0.R, cluster=blocks, grp=bank0.grp,
                    f_d=bank0.f_d, rate_d=bank0.rate_d, act=bank0.act, xc=np.asarray(blocks), CX=CX)
    assert np.abs(e - b2.run(y)).max() > 1e-6                  # so does the noise profile
    assert np.abs(bank.run(e, freerun=True) - y).max() < 1e-9


def test_frequency_chains_match_definition():
    rng = np.random.default_rng(17)
    T = 600
    blocks = [0, 1, 2, 3, 4, 5, 6, 7]
    b0 = _bank(rng, T, blocks, act=True, dmp=True, design_off=False, cpl=True)
    f = np.array([400.0, 401.5, 402.4, 900.0, 903.5, 2000.0, 2001.0, 5000.0])
    gfl = 1e-3 * (1 + np.sin(np.arange(b0.NF) / 5.0) ** 2)
    bank = grown.Bank(f, b0.rate, b0.Q, b0.qfl, b0.w, b0.R, grp=b0.grp, act=b0.act, cpl=b0.cpl, dmp=b0.dmp, dk=b0.dk, ftol=2.0,
                      gfl=gfl)
    y = rng.normal(0, 0.05, T) + 0.3 * np.sin(2 * np.pi * 401.0 * np.arange(T) / SR) * (np.arange(T) > 60)
    e, ex = bank.run(y, want_F=True)
    e0, F0 = grown.reference_run(bank, y)
    assert np.abs(e - e0).max() < 1e-10
    plain = grown.Bank(f, b0.rate, b0.Q, b0.qfl, b0.w, b0.R, grp=b0.grp, act=b0.act, cpl=b0.cpl, dmp=b0.dmp, dk=b0.dk)
    assert np.abs(e - plain.run(y)).max() > 1e-6


def test_strike_amps_recover_planted_amplitudes():
    """A note built as a modal sum with known complex amplitudes (a single mode, and a pair 0.5 Hz apart with one
    fast and one slow member) plus noise 50 dB under it: the amplitudes come back, and the modal sum of the estimate
    follows the planted note beyond the fitted clip."""
    from pianonn import grown_fit as gf

    rng = np.random.default_rng(23)
    f = np.array([440.0, 880.3, 880.8, 1322.0])
    rate = np.array([1.5, 6.0, 0.6, 3.0])
    cluster = np.array([0, 1, 1, 2])
    m = gf.KeyModel(f, rate, cluster, {64: np.full(4, 1e-3)})
    A = np.array([0.1 * np.exp(0.3j), 0.05 * np.exp(2.0j), 0.02 * np.exp(-1.0j), 0.03 * np.exp(1.2j)])
    m.C0 = {0: np.array([[2e-2 + 0j]]), 1: np.eye(2, dtype=complex) * 1e-2, 2: np.array([[2e-3 + 0j]])}
    m.gv = {64: {0: 1.0, 1: 1.0, 2: 1.0}}
    on, T = 2400, 2400 + 3 * SR
    R = 10 ** (-70 / 10)
    clean = gf.modal_render(m, A, T, on)
    c = gf.Clip(clean + rng.normal(0, np.sqrt(R), T), on, R, 64, 0, {})
    est = gf.strike_amps(m, [c])[0]
    assert np.abs(est - A).max() < 0.03 * np.abs(A).min()
    long_true = gf.modal_render(m, A, on + 6 * SR, on)
    long_est = gf.modal_render(m, est, on + 6 * SR, on)
    late = slice(on + 3 * SR, on + 6 * SR)
    assert np.sqrt(np.mean((long_est - long_true)[late] ** 2)) < 0.05 * np.sqrt(np.mean(long_true[late] ** 2))
    damped = gf.modal_render(m, A, T, on, end=1.0, damp=10.0)
    k = on + 2 * SR
    assert abs(damped[k - 200:k + 200].std() / clean[k - 200:k + 200].std() - np.exp(-10.0)) < 0.02 * np.exp(-10.0)

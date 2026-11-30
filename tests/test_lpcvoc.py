"""The LPCNet-style piano vocoder (docs/likelihood.md 14; pianonn/lpcvoc*.py, scripts/lpcvoc_train.py):

- mu-law: every index maps back to itself;
- the forward predictor from band energies whitens a known resonance (gain near the best possible) and is stable;
- features are causal: frame f uses samples before (f + 1) HOP only;
- the training loop: the rebuilt signal is the prediction plus the scaled level used, within half a step of the clean;
- the model is causal (sample t's logits do not see later inputs; head R sees L's index at t);
- the free-running sampler, fed the loop's indices, gives the teacher-forced logits and rebuilds the loop's signal.
"""

import os
import sys

import numpy as np
import torch
from scipy.signal import lfilter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from pianonn.armodel import N_ROWS  # noqa: E402
from pianonn.lpcvoc import (HOP, ORDER, analyse, band_energies, closed_loop, lpc_from_bands, mulaw_index,  # noqa: E402
                            mulaw_value, preemph)
from pianonn.lpcvoc_model import LPCVoc, free_run  # noqa: E402


def test_mulaw_roundtrip():
    i = np.arange(256)
    assert np.array_equal(mulaw_index(mulaw_value(i)), i)
    assert mulaw_index(0.0) in (127, 128) and abs(mulaw_value(mulaw_index(0.0))) < 3e-4


def test_lpc_whitens_known_resonance():
    rng = np.random.default_rng(0)
    T, r, th = 48000, 0.995, 2 * np.pi * 1000 / 24000
    e = 1e-3 * rng.standard_normal(T)
    x = lfilter([1.0], [1.0, -2 * r * np.cos(th), r * r], e)
    s = preemph(x)
    a, err = lpc_from_bands(band_energies(s))
    sp = np.concatenate([np.zeros(ORDER), s])
    ex = np.concatenate([s[f * HOP:(f + 1) * HOP] - np.stack([sp[ORDER + f * HOP - k:ORDER + (f + 1) * HOP - k]
                                                              for k in range(1, ORDER + 1)], 1) @ a[f]
                         for f in range(len(a))])
    best = 10 * np.log10((s ** 2).mean() / (e ** 2).mean())  # s's innovation is e (both factors minimum phase)
    got = 10 * np.log10((s[:len(ex)] ** 2).mean() / (ex ** 2).mean())
    assert abs(got - best) < 0.5, (got, best)
    for af in a[::50]:
        assert np.abs(np.roots(np.concatenate([[1.0], -af]))).max() < 1


def test_features_causal():
    rng = np.random.default_rng(1)
    s = rng.standard_normal(2400)
    s2 = s.copy()
    s2[1200:] += 1.0  # from the start of frame 10 on
    E, E2 = band_energies(s), band_energies(s2)
    assert np.array_equal(E[:10], E2[:10]) and not np.allclose(E[10], E2[10])


def _crop(T=1200, seed=0):
    rng = np.random.default_rng(seed)
    x = np.stack([lfilter([1.0], [1.0, -1.9 * 0.99, 0.99 ** 2], 1e-3 * rng.standard_normal(T + 480)) for _ in range(2)], 1)
    return x


def test_closed_loop():
    x = _crop()
    s, fb, a, g, sp = analyse(x[480:], x[:480])
    for noise in (None, np.full(2, 2.0)):
        tgt, used, sidx, pidx, s_hat, p = closed_loop(s.T, a.transpose(1, 0, 2), g.T, sp[-ORDER:].T, noise=noise,
                                                      rng=np.random.default_rng(0))
        gs = np.repeat(g.T, HOP, 1)
        assert np.allclose(s_hat, p + gs * mulaw_value(used), rtol=0, atol=1e-12)
        if noise is None:  # the grid only: within half a step (at most 0.022 of the scale near |u| = 1) of the clean
            assert np.array_equal(tgt, used) and np.abs(s_hat - s.T).max() <= (0.023 * gs).max()
        else:
            assert (tgt != used).mean() > 0.2


def _small():
    torch.manual_seed(0)
    m = LPCVoc(N=32, NB=16, F=16, D=8).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(3.0)
    return m


def _inputs(T=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = torch.tensor(rng.integers(0, 256, (1, T, 7)))
    cond = torch.tensor(rng.standard_normal((1, T // HOP, 40 + 368)), dtype=torch.float32)
    ev = torch.zeros(1, T, N_ROWS)
    return idx, cond, ev


def test_model_causal():
    m = _small()
    idx, cond, ev = _inputs()
    ts = 250
    with torch.no_grad():
        L0, R0, _ = m(idx, cond, ev)
        i2 = idx.clone(); i2[0, ts:, :6] = (i2[0, ts:, :6] + 7) % 256
        L1, R1, _ = m(i2, cond, ev)
        assert torch.equal(L0[0, :ts], L1[0, :ts]) and torch.equal(R0[0, :ts], R1[0, :ts]) and not torch.equal(L0[0, ts], L1[0, ts])
        i3 = idx.clone(); i3[0, ts, 6] = (i3[0, ts, 6] + 7) % 256  # L's index at ts: head R at ts only
        L2, R2, _ = m(i3, cond, ev)
        assert torch.equal(L0, L2) and torch.equal(R0[0, :ts], R2[0, :ts]) and not torch.equal(R0[0, ts], R2[0, ts])
        c2 = cond.clone(); c2[0, ts // HOP + 1:] += 1.0
        L3, _, _ = m(idx, c2, ev)
        assert torch.equal(L0[0, :(ts // HOP + 1) * HOP], L3[0, :(ts // HOP + 1) * HOP])


def test_sampler_matches_teacher_forcing():
    from lpcvoc_train import prepare
    m = _small()
    x = _crop(T=600)
    notes = np.array([[60, 0.005, 0.02, 80]])
    ped = {f"{k}_{s}": np.zeros(0) for k in ("sustain", "sostenuto", "soft") for s in "tv"}
    idx, tgt, cond, ev, (a, g, s_init, s, s_hat, used) = prepare(x, notes, ped, 0.0, 2018, 2.0, np.random.default_rng(3))
    T = len(idx)
    E = np.zeros((T, N_ROWS), np.float32)
    for s_, r, v in ev:
        E[int(s_):min(T, (int(s_) // HOP + 1) * HOP), int(r)] += v
    with torch.no_grad():
        lL, lR, _ = m(torch.tensor(idx)[None], torch.tensor(cond)[None], torch.tensor(E)[None])
    y, lg = free_run(m, cond[None], E[None], a[None], g[None], s_init[None], teacher=used[None])
    assert torch.allclose(lg[0, :, 0], lL[0], atol=1e-4) and torch.allclose(lg[0, :, 1], lR[0], atol=1e-4)
    assert np.abs(y[0] - s_hat).max() < 1e-9


def test_continued_crops_equal_one_long_crop():
    """T3's slots: crops continued across batches (loop tail, index history, features of the whole segment) give
    exactly what one long crop prepared at once gives (clean loop)."""
    from lpcvoc_train import PAST, make_slot, prepare, slot_step
    T, L = 600, 3
    x = _crop(T=L * T - 480 + PAST, seed=4)  # [PAST + L T, 2]
    notes = np.array([[60, 0.01, 0.05, 80], [64, 0.031, 0.07, 50]])
    ped = {f"{k}_{s}": np.zeros(0) for k in ("sustain", "sostenuto", "soft") for s in "tv"}
    idx, tgt, cond, ev, _ = prepare(x, notes, ped, 0.0, 2018, 0.0, np.random.default_rng(0))
    slots = [make_slot(x, notes, ped, 0.0, 2018, L, T, 0.0), make_slot(x, notes, ped, 0.0, 2018, L, T, 0.0)]
    parts = [slot_step(slots, T, np.random.default_rng(1)) for _ in range(L)]
    for b in range(2):
        assert np.array_equal(np.concatenate([p[0][b] for p in parts]), idx)
        assert np.array_equal(np.concatenate([p[1][b] for p in parts]), tgt)
        assert np.array_equal(np.concatenate([p[2][b] for p in parts]), cond)
        evc = np.concatenate([p[3][b] + np.array([j * T, 0, 0]) for j, p in enumerate(parts)])
        assert np.array_equal(evc, ev)
    assert slots[0]["j"] == L


def test_tbptt_same_forward_blocked_gradient():
    """Truncated backpropagation: the forward is unchanged; the gradient of a late loss does not reach inputs more
    than one chunk back."""
    m = _small()
    idx, cond, ev = _inputs(T=600)
    with torch.no_grad():
        L0, R0, _ = m(idx, cond, ev)
        L1, R1, _ = m(idx, cond, ev, tbptt=120)
    assert torch.allclose(L0, L1, atol=1e-5) and torch.allclose(R0, R1, atol=1e-5)
    emb = m.embed
    grabbed = {}
    def hook(mod, inp, out):
        out.retain_grad(); grabbed["e"] = out
        return out
    h = m.emb[0].register_forward_hook(hook)
    lL, _, _ = m(idx, cond, ev, tbptt=120)
    lL[0, 599].sum().backward()
    h.remove()
    g = grabbed["e"].grad[0].abs().sum(-1)  # [T]
    assert g[480:].sum() > 0 and g[:480].sum() == 0

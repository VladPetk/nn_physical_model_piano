"""E0e (docs/likelihood.md): the likelihood model's pipeline checks.

- features: an event is seen by a frame's features iff its sample is before the frame start;
- causality: changing the audio, an event or a frame's features at sample t* leaves every output before t* unchanged;
- the output distribution sums to one over the 16-bit grid;
- parity: the C++ step (vst/tools/ar_parity) gives PyTorch's head params on the same weights and inputs.
"""

import os
import subprocess

import numpy as np
import pytest
import torch

from pianonn.armodel import (ARModel, DIN_PAD, N_ROWS, ROW_OFF, ROW_VEL, backward_lp, backward_lp_batch, base_inputs,
                             block_mask, cap_rows, discretized_mol_logp, events_dense, lp_residual_bits, performance,
                             stable_rows, write_inputs)

HOP = 120
PARITY = os.path.join(os.path.dirname(__file__), "..", "vst", "build", "Release", "ar_parity.exe")


def toy_perf(n_samples=2400, t0=10.0, sr=24000, seed=0):
    rng = np.random.default_rng(seed)
    on = np.sort(t0 - 1.0 + rng.uniform(0, 1.0 + n_samples / sr, 30))
    notes = np.stack([rng.integers(21, 109, 30), on, on + rng.uniform(0.02, 0.5, 30), rng.integers(10, 127, 30)], 1)
    pt = np.sort(t0 + rng.uniform(-1, n_samples / sr, 6))
    pedals = {f"{k}_t": pt if k == "sustain" else np.zeros(0) for k in ("sustain", "sostenuto", "soft")}
    pedals.update({f"{k}_v": rng.integers(0, 128, 6).astype(float) if k == "sustain" else np.zeros(0)
                   for k in ("sustain", "sostenuto", "soft")})
    return notes, pedals


def test_feature_timing():
    sr = 24000
    # one note at exactly the start of frame 2 (sample 240), released at sample 500
    notes = np.array([[60, 240 / sr, 500 / sr, 100]])
    ped = {f"{k}_{s}": np.zeros(0) for k in ("sustain", "sostenuto", "soft") for s in "tv"}
    feat, ev = performance(notes, ped, 0.0, 720, 2018)
    k = 60 - 21
    assert feat[2, k] == 0 and feat[3, k] == 1  # frame 2 starts at the onset sample: not yet seen; frame 3 sees it
    assert feat[4, k] == 1 and feat[5, k] == 0  # released at 500: frame 4 (480) held, frame 5 (600) released
    assert (240, k, 1.0) in ev and (500, ROW_OFF + k, 1.0) in ev and any(e[:2] == (240, ROW_VEL) for e in ev)
    E = events_dense(ev, 720, HOP)
    assert E[239, k] == 0 and E[240, k] == 1 and E[359, k] == 1 and E[360, k] == 0  # held to its frame's end


ARCH = dict(x_scale=16.0, lp_order=32, mu_scale=0.1, lp_adapt=True, bw_lp=True, bw_scale=False)  # scripts/e0de_train_check.py's


def _model(N=64, NB=32, F=32, seed=0, density=1.0, **kw):
    torch.manual_seed(seed)
    m = ARModel(N=N, NB=NB, F=F, H=64, K=10, hop=HOP, **kw)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(2.0)  # livelier than the default init, so differences propagate
        if m.bw_lp:  # the heads' mean / log-scale rows start at zero on the predictor: give them something to carry
            for lin in (m.l2, m.r2):
                lin.weight[m.K:].normal_(0, 0.3), lin.bias[m.K:2 * m.K].normal_(0, 0.5), lin.bias[2 * m.K:].normal_(-6, 0.5)
        if m.lp_adapt:  # zero-initialised: give the adaptive coefficients something to carry
            for lin in (m.lp_wl, m.lp_wr):
                lin.weight.normal_(0, 0.05), lin.bias.normal_(0, 0.05)
        if density < 1:
            m.mask_a.copy_(block_mask(3 * N, N, density, m.gru_a.weight_hh_l0))
            m.apply_mask()
    return m.eval()


def _inputs(T=1200, seed=0):
    notes, ped = toy_perf(T, seed=seed)
    feat, ev = performance(notes, ped, 10.0, T, 2018)
    x = 0.3 * np.random.default_rng(seed).standard_normal((T, 2)).clip(-3, 3) / 3
    return feat, ev, x


def _run(m, feat, ev, x):
    T = x.shape[0]
    base = None
    if m.bw_lp:
        bp, bs = base_inputs(x.astype(np.float32), gamma=m.bw_gamma, rho=m.bw_rho)
        base = (torch.tensor(bp)[None], torch.tensor(bs)[None])
    with torch.no_grad():
        pL, pR, _ = m(torch.tensor(x, dtype=torch.float32)[None], torch.tensor(feat)[None],
                      events_dense(ev, T, HOP)[None], base=base)
    return pL[0].numpy(), pR[0].numpy()


@pytest.mark.parametrize("what", ["audio", "event", "frame"])
@pytest.mark.parametrize("arch", [0, 1])
def test_causal(what, arch):
    m = _model(**(ARCH if arch else {}))
    feat, ev, x = _inputs()
    ts = 610  # inside frame 5 (600..719)
    a = _run(m, feat, ev, x)
    feat2, ev2, x2 = feat.copy(), list(ev), x.copy()
    if what == "audio":
        x2[ts:] += 0.5  # x at ts first enters at ts + 1; L at ts enters head R at ts
    elif what == "event":
        ev2 = sorted(ev2 + [(ts, 5, 1.0)])
    else:
        feat2[ts // HOP + 1:] += 1.0  # frames after ts's frame
    b = _run(m, feat2, ev2, x2)
    first = ts + 1 if what == "audio" else ts if what == "event" else (ts // HOP + 1) * HOP
    for pa, pb in zip(a, b):
        assert np.array_equal(pa[:ts], pb[:ts]) if what != "frame" else np.array_equal(pa[:first], pb[:first])
    changed = np.abs(a[1] - b[1]).max(1) > 0  # head R (sees L of the same sample)
    assert changed[first if what != "audio" else ts:].any()


def test_mol_sums_to_one():
    torch.manual_seed(0)
    grid = torch.linspace(-1, 1, 2 ** 16, dtype=torch.float64)
    logit, mu, log_s = torch.randn(10, dtype=torch.float64), 0.5 * torch.randn(10, dtype=torch.float64), \
        torch.empty(10, dtype=torch.float64).uniform_(-9, -2)
    lp = discretized_mol_logp(grid, logit.expand(len(grid), 10), mu.expand(len(grid), 10), log_s.expand(len(grid), 10))
    assert abs(lp.exp().sum().item() - 1.0) < 1e-3


def test_lp_baseline_on_known_signal():
    # white noise of known std: the residual's bits = the noise's entropy at 16 bits; two sines added cost at most
    # half a bit more (the predictor that cancels them passes some noise), far under the sines' own bits
    sr, T = 24000, 48000
    t = np.arange(T) / sr
    rng = np.random.default_rng(0)
    sigma = 1e-3
    noise = sigma * rng.standard_normal(T)
    gauss = 0.5 * np.log2(2 * np.pi * np.e * sigma ** 2) - np.log2(2 / (2 ** 16 - 1))  # differential entropy / bin
    assert abs(lp_residual_bits(noise) - gauss) < 0.05
    sines = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 331 * t)
    assert lp_residual_bits(sines + noise) < gauss + 0.5
    assert lp_residual_bits(sines + noise, order=0 + 1) > gauss + 3


ARCH2 = dict(x_scale=16.0, lp_order=0, bw_lp=True, bw_scale=False, mu_rel=True, mu_bound=3.0, x_noise=1.0)
# the predictor without the pole shrink, capped at a radius low enough that the toy signal's fits hit it
ARCH3 = dict(ARCH2, x_noise=0.0, bw_gamma=1.0, bw_rho=0.95)


@pytest.mark.skipif(not os.path.exists(PARITY), reason="vst/tools/ar_parity not built")
@pytest.mark.parametrize("int8,density,arch", [(0, 1.0, 0), (0, 0.25, 0), (1, 0.25, 0), (0, 0.25, 1), (1, 0.25, 1),
                                               (0, 0.25, 2), (1, 0.25, 2), (0, 0.25, 3), (1, 0.25, 3)])
def test_parity_cpp(tmp_path, int8, density, arch):
    m = _model(density=density, **({1: ARCH, 2: ARCH2, 3: ARCH3}.get(arch, {})))  # x2 init also moves the adaptive maps off zero
    feat, ev, x = _inputs(T=1200)
    pL, pR = _run(m, feat, ev, x)
    m.export(tmp_path / "w.bin")
    write_inputs(tmp_path / "in.bin", feat, x, ev)
    subprocess.run([PARITY, str(tmp_path / "w.bin"), str(tmp_path / "in.bin"), str(tmp_path / "out.bin"),
                    "--int8", str(int8)], check=True)
    out = np.fromfile(tmp_path / "out.bin", np.float32).reshape(len(x), 2, -1)
    ref = np.stack([pL, pR], 1)
    err = np.abs(out - ref).max() / (np.abs(ref).max() + 1e-9)
    # fp32: the rational tanh (6e-5) through the recurrences; int8: the weights' and h's 8-bit rounding
    assert err < (2e-3 if not int8 else 0.1), err


def test_backward_lp_known_answer():
    # an AR(2) resonance driven by white noise: the predictor finds its two coefficients, and
    # the residual rms tends to the noise's
    rng = np.random.default_rng(0)
    T, r, th = 48000, 0.99, 2 * np.pi * 300 / 24000
    a1, a2 = 2 * r * np.cos(th), -r * r
    e = 1e-3 * rng.standard_normal(T)
    x = np.zeros(T)
    for t in range(2, T):
        x[t] = a1 * x[t - 1] + a2 * x[t - 2] + e[t]
    pred, coef, rms = backward_lp(x, gamma=1.0)
    assert abs(coef[-1, 0] - a1) < 0.05 and abs(coef[-1, 1] - a2) < 0.05  # the other 30 taps carry estimation noise
    assert abs(rms[-1] / 1e-3 - 1) < 0.15
    # causal: changing x from sample t on leaves pred before t and the coefficients of frames starting <= t alone
    x2 = x.copy(); x2[30000:] += 0.1
    p2, c2, _ = backward_lp(x2, gamma=1.0)
    assert np.array_equal(pred[:30000], p2[:30000]) and np.array_equal(coef[:30000 // 120 + 1], c2[:30000 // 120 + 1])


def test_stability_cap_known_answer():
    # polynomials from known roots: the step-down test agrees with the roots' radius, and the cap pulls the poles to
    # just inside rho (to the search's 16^-4) only when they are outside
    rng = np.random.default_rng(0)
    A, rmax = [], []
    for _ in range(40):
        r, th = rng.uniform(0.3, 1.1, 8), rng.uniform(0, np.pi, 8)
        roots = np.concatenate([r * np.exp(1j * th), r * np.exp(-1j * th)])
        A.append(-np.real(np.poly(roots))[1:])
        rmax.append(np.abs(roots).max())
    A, rmax = np.array(A), np.array(rmax)
    assert np.array_equal(stable_rows(A, 1.0), rmax < 1.0)
    assert stable_rows(A, 1.0).any() and (~stable_rows(A, 1.0)).any()
    capped = cap_rows(A, 0.9)
    rad = np.array([np.abs(np.roots(np.concatenate([[1.0], -c]))).max() for c in capped])
    assert np.all(rad < 0.9 + 1e-9)
    inside = rmax < 0.9
    assert np.array_equal(capped[inside], A[inside]) and np.all(rad[~inside] > 0.9 * (1 - 2e-4))


def test_backward_lp_batch_matches():
    # the frame-vectorised predictor (numpy, and torch on the GPU) against the per-frame loop, a partial frame included
    rng = np.random.default_rng(1)
    T = 6000 + 77
    x = np.zeros((3, T))
    for b in range(3):  # resonances driven by noise, one near the cap
        r = (0.995, 0.9995, 0.99999)[b]
        th = 2 * np.pi * (200 + 300 * b) / 24000
        e = 1e-3 * rng.standard_normal(T)
        for t in range(2, T):
            x[b, t] = 2 * r * np.cos(th) * x[b, t - 1] - r * r * x[b, t - 2] + e[t]
    for gamma, rho in ((0.999, 0.0), (1.0, 0.9999), (1.0, 0.99)):
        outs = [backward_lp_batch(x, gamma=gamma, rho=rho)]
        if torch.cuda.is_available():
            outs.append([t.cpu().numpy() for t in backward_lp_batch(torch.tensor(x, device="cuda"), gamma=gamma, rho=rho)])
        for pt, rt in outs:
            for b in range(3):
                pn, _, rn = backward_lp(x[b], gamma=gamma, rho=rho)
                assert np.abs(pt[b] - pn).max() <= 1e-9 * np.abs(x[b]).max()
                assert np.abs(rt[b] - rn).max() <= 1e-9 * rn.max()

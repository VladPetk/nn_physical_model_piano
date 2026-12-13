"""The two-channel cost (pianonn/spec_stereo.py): known answers on a small synthetic signal (CPU)."""
import math

import numpy as np
import torch

from pianonn import spec_loss as sl, spec_stereo as SS

SR = 24000
T = int(0.8 * SR)


def _engine():
    return sl.Engine([sl.Look(n) for n in ("quarter", "erb", "coarse")], T, torch.device("cpu"))


def _signal(rho, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T) / SR
    f = np.array([220.0, 441.0, 663.0, 886.0])
    ph = rng.uniform(0, 2 * np.pi, 4)
    z = (0.05 * np.exp(-1.5 * t)[None] * np.exp(1j * (2 * np.pi * f[:, None] * t[None] + ph[:, None])))
    L, R = z.real.sum(0), (z * np.asarray(rho)[:, None]).real.sum(0)
    return np.stack([L, R]) + rng.standard_normal((2, T)) * 1e-4, z


def _model(E, z, rho, g, fl):
    EL = [E.flat(E.audio(zz.real)[li]) for zz in z for li in [0]]
    lv = [torch.cat([E.flat(E.audio(zz.real)[li]) for li in range(3)]).double() for zz in z]
    return SS.add(*[SS.source(l, complex(r), g) for l, r in zip(lv, rho)], (fl, fl, torch.zeros_like(fl, dtype=torch.complex128)))


def _setup(rho, g=0.998):
    E = _engine()
    y, z = _signal(rho)
    fl = torch.cat([E.flat(E.floor(1e-8)[li]) for li in range(3)]).double()
    M = _model(E, z, rho, g, fl)
    keep = (M[0] > 10 * fl) & (M[1] > 10 * fl) & (M[0] > 1e-12) & (M[1] > 1e-12)
    return E, y, z, M, keep, fl


def _cost(E, y, M, keep):
    AL, AR, X = SS.cells(E, y)
    return float(SS.pair_cost(AL[keep], AR[keep], X[keep], *(m[keep] for m in M)).sum())


RHO = np.array([0.7 * np.exp(0.5j), 1.4 * np.exp(-1.0j), 1.0 * np.exp(2.0j), 0.5])


def test_cells_match_mono_levels():
    E = _engine()
    y, _ = _signal(RHO)
    AL, AR, X = SS.cells(E, y)
    ref = torch.cat([E.flat(E.audio(y[0])[li]) for li in range(3)])
    assert torch.allclose(AL, ref, rtol=1e-4, atol=1e-12)
    assert torch.allclose(X.abs() ** 2, AL * AR, rtol=1e-3, atol=1e-16)


def test_coherence_zero_is_the_two_mono_costs():
    E, y, z, M, keep, fl = _setup(RHO, g=0.0)
    AL, AR, X = SS.cells(E, y)
    d = SS.pair_cost(AL[keep], AR[keep], X[keep], *(m[keep] for m in M)) - SS.mono_cost(AL[keep], M[0][keep]) - SS.mono_cost(AR[keep], M[1][keep])
    assert float(d.abs().max()) < 1e-9


def test_mono_cost_is_todays():
    a, e = torch.rand(100) + 0.1, torch.rand(100) + 0.1
    assert torch.allclose(SS.mono_cost(a, e), sl.is_div(a.double(), e.double()))


def test_patch_sums_with_coherence_zero():
    E, y, z, M, keep, fl = _setup(RHO, g=0.0)
    AL, AR, X = SS.cells(E, y)
    ix = torch.nonzero(keep)[:, 0]
    patch = torch.arange(len(ix)) // 7
    w = torch.ones(len(ix), dtype=torch.float64)
    c, W = SS.pair_patch_cost(patch, w, AL[ix], AR[ix], X[ix], *(m[ix] for m in M))
    s = lambda v: torch.zeros(int(patch.max()) + 1, dtype=torch.float64).index_add_(0, patch, v.double())
    RL, RR = s(AL[ix]) / s(M[0][ix]), s(AR[ix]) / s(M[1][ix])
    assert torch.allclose(c, W * ((RL - torch.log(RL) - 1) + (RR - torch.log(RR) - 1)), rtol=1e-9)


def test_known_changes_are_seen_and_common_ones_are_not():
    E, y, z, M, keep, fl = _setup(RHO)
    c0 = _cost(E, y, M, keep)
    t = lambda rho: _signal(rho)[0]
    assert _cost(E, t(RHO * 10 ** (3 / 20)), M, keep) - c0 > 1.0
    for s in (1, -1):
        turned = t(RHO * np.exp(s * 1j * math.radians(20)))
        Mp = _model(E, z, RHO * np.exp(s * 1j * math.radians(20)), 0.998, fl)
        Mm = _model(E, z, RHO * np.exp(-s * 1j * math.radians(20)), 0.998, fl)
        assert _cost(E, turned, Mm, keep) - _cost(E, turned, Mp, keep) > 1.0           # the sign of a turn is told apart
    assert _cost(E, np.stack([y[0], -y[1]]), M, keep) - c0 > 1.0                      # one polarity
    assert _cost(E, y[::-1].copy(), M, keep) - c0 > 1.0                                # swapped (the ratios are away from 1)
    assert abs(_cost(E, -y, M, keep) - c0) < 1e-6 * abs(c0) + 1e-6                     # both polarities
    # a common phase turn of every partial: the cross term is the same; away from the clip's ends (where the abrupt start differs) the cost too
    tc = torch.as_tensor(np.concatenate([E.cell_meta()[li][1] for li in range(3)]))
    inner = keep & (tc > 0.15) & (tc < 0.65)
    rng = np.random.default_rng(0)
    rng.uniform(0, 2 * np.pi, 4)
    zt = z * np.exp(0.6j)
    yt = np.stack([zt.real.sum(0), (zt * RHO[:, None]).real.sum(0)]) + rng.standard_normal((2, T)) * 1e-4
    assert abs(_cost(E, yt, M, inner) - _cost(E, y, M, inner)) < 5e-3 * inner.sum().item()          # 0.0016 a cell: the low filters' images at 0 Hz


def test_expected_cost_of_the_models_own_draw():
    g = torch.Generator().manual_seed(3)
    n = 200000
    EL = torch.rand(n, generator=g, dtype=torch.float64) + 0.5
    rho = (torch.rand(n, generator=g, dtype=torch.float64) + 0.3) * torch.exp(1j * 6 * torch.rand(n, generator=g, dtype=torch.float64))
    M = SS.add(SS.source(EL, rho, 0.99), (0.1 * EL, 0.2 * EL, torch.zeros(n, dtype=torch.complex128)))
    a, b, c = M
    det = a * b - c.abs() ** 2
    u = (torch.randn(2, n, generator=g, dtype=torch.float64) + 1j * torch.randn(2, n, generator=g, dtype=torch.float64)) / math.sqrt(2)
    zl = torch.sqrt(a) * u[0]
    zr = c.conj() / torch.sqrt(a) * u[0] + torch.sqrt(det / a) * u[1]
    D = SS.pair_cost(zl.abs() ** 2, zr.abs() ** 2, zl * zr.conj(), *M)
    assert abs(float(D.mean() - SS.expected_at_truth(*M).mean())) < 0.02


def test_kl_matches_its_small_error_form():
    one = torch.tensor(1.0, dtype=torch.float64)
    for c in (0.99, 0.998):
        d = math.radians(1)
        k = float(SS.kl(SS.source(one, torch.tensor(1.3 + 0j), c), SS.source(one, torch.tensor((1.3 + 0j) * complex(math.cos(d), math.sin(d))), c)))
        assert abs(k / (d * d / (1 - c * c)) - 1) < 0.05

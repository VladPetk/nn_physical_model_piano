"""The loss with the model's own error in it (pianonn.spec_loss.Tolerant) against its definition."""
import math

import numpy as np
import torch

from pianonn.spec_loss import Repeating, Tolerant, is_div, time_patches

F64 = torch.float64


def _case(seed=0, n=4000, nb=160, s=0.8):
    rng = np.random.default_rng(seed)
    p = np.sort(rng.integers(0, nb, n))
    w = rng.uniform(0.5, 1.0, n) * (rng.random(n) > 0.1)
    L, fl = 10 ** rng.uniform(-2, 2, nb)[p], np.full(n, 0.05)
    u = s * rng.standard_normal(nb)[p]
    A = (L * np.exp(u) + fl) * rng.exponential(1.0, n)
    t = lambda x: torch.as_tensor(x, dtype=torch.float32)
    return torch.as_tensor(p), t(w), t(fl), t(A), t(L + fl)


def test_no_tolerance_is_the_old_cost():
    p, w, fl, A, E = _case()
    m = Tolerant(p, w, fl)
    m.fit_s([(A, E)], s=1e-6)
    c, g = m.cost(A, E)
    old = float((w.double() * is_div(A.double(), E.double())).sum())
    assert abs(c - old) < 1e-4 * old
    assert torch.allclose(g, w * (1 - A / E) / E, rtol=1e-3, atol=1e-4)


def test_gradient():
    for stat in ("mean", "sums"):
        p, w, fl, A, E = _case(1)
        m = Tolerant(p, w, fl, stat)
        m.fit_s([(A, E)])
        _, g = m.cost(A, E)
        d = torch.as_tensor(np.random.default_rng(2).standard_normal(len(E)), dtype=F64) * E.double()
        h = 1e-5
        num = (m.cost(A.double(), E.double() + h * d, False)[0] - m.cost(A.double(), E.double() - h * d, False)[0]) / (2 * h)
        assert abs(num - float((g.double() * d).sum())) < 1e-3 * abs(num) + 1e-3


def test_against_the_integral():
    """Laplace's approximation against the integral over u, as a patch's cost by its level."""
    u = np.linspace(-12, 12, 48001)
    for W, s in ((1.0, 0.3), (1.0, 1.2), (6.0, 0.6), (40.0, 1.5)):
        R, f = np.exp(np.linspace(-3, 3, 13)), []
        for r in R:
            h = W * (r * np.exp(-u) + u) + u * u / (2 * s * s)
            f.append(h.min() - math.log(np.exp(-(h - h.min())).sum() * (u[1] - u[0]) / (s * math.sqrt(2 * math.pi))))
        m = Tolerant(torch.zeros(1, dtype=torch.int64), torch.ones(1), torch.zeros(1))
        m.W = torch.tensor([W], dtype=F64)
        c = np.array([float(m._cost(torch.tensor([r], dtype=F64), torch.tensor([s * s], dtype=F64))[0]) for r in R])
        assert np.abs((c - c[6]) - (np.array(f) - f[6])).max() < 0.1 * max(1.0, 0.1 * np.ptp(f))


def test_a_misfit_even_in_db_does_not_lift_the_level():
    """Known answer: patches off by 5 dB at random; the old cost's best level stands about s^2 / 2 too high, the tolerant one's near 0, and s comes back."""
    s = 5 * math.log(10) / 10
    p, w, fl, A, E = _case(3, 60000, 3000, s)
    at = np.arange(-3, 6.01, 0.25)
    E_ = [(E - fl) * 10 ** (x / 10) + fl for x in at]
    old = at[int(np.argmin([float((w * is_div(A, e)).sum()) for e in E_]))]
    m = Tolerant(p, w, fl)
    c = []
    for e in E_:
        m.fit_s([(A, e)])
        c.append(m.cost(A, e, False)[0])
    assert old > 1.8
    assert abs(at[int(np.argmin(c))]) < 0.6
    assert abs(m.fit_s([(A, E)]) / s - 1) < 0.1


def test_time_patches():
    assert time_patches(np.array([-1.0, 0.0, 0.019, 0.021, 0.041, 0.081, 5.0])).tolist() == [0, 1, 1, 2, 3, 4, 9]


def test_strikes_that_scatter_do_not_lower_the_level():
    """Known answer: every note differs from the mean of its kind by 4 dB a patch; the model is that mean, right by construction. Without strikes() a cost even in dB
    stands s^2 / 2 too low, with it near 0; the gradient holds too."""
    d, rng = math.log(10) / 10, np.random.default_rng(5)
    nb, per, M = 1500, 20, 8
    p = np.repeat(np.arange(nb), per)
    mem = np.exp(4 * d * rng.standard_normal((M + 4, nb)))
    t = lambda x: torch.as_tensor(x, dtype=torch.float32)
    fl, w = t(np.full(nb * per, 1e-6)), t(np.ones(nb * per))
    true = math.exp(0.5 * (4 * d) ** 2)
    A = [t(mem[M + j][p] * rng.gamma(4.0, 0.25, nb * per)) for j in range(4)]
    low = []
    for on in (False, True):
        m = Tolerant(torch.as_tensor(p), w, fl, "sums")
        E = t(np.full(nb * per, true))
        if on:
            m.strikes([t(q[p] / M) for q in mem[:M]], torch.full((M, nb), 1 / M, dtype=F64))
        at = np.arange(-4, 3.01, 0.25)
        m.fit_s([(a, E) for a in A])
        low.append(at[int(np.argmin([sum(m.cost(a, E * 10 ** (x / 10), False)[0] for a in A) for x in at]))])
    assert low[0] < -1.0 and abs(low[1]) < 0.6
    g, h = m.cost(A[0], E)[1], 1e-4
    num = (m.cost(A[0].double(), E.double() * (1 + h), False)[0] - m.cost(A[0].double(), E.double() * (1 - h), False)[0]) / (2 * h)
    assert abs(num - float((g.double() * E).sum())) < 1e-2 * abs(num) + 1e-2


def test_an_error_per_group():
    """Two kinds of patches, off by 1 and by 6 dB: each gets its own s."""
    d, rng = math.log(10) / 10, np.random.default_rng(4)
    nb, n = 2000, 40000
    p = np.repeat(np.arange(nb), n // nb)
    kind = np.arange(nb) % 2
    u = rng.standard_normal(nb) * np.where(kind == 0, 1 * d, 6 * d)
    t = lambda x: torch.as_tensor(x, dtype=torch.float32)
    m = Tolerant(torch.as_tensor(p), t(np.ones(n)), t(np.full(n, 1e-6)), "sums")
    m.fit_s([(t(np.exp(u[p]) * rng.exponential(1.0, n) + 1e-6), t(np.ones(n)))], by=torch.as_tensor(kind))
    assert abs(float(m.sb[0]) / d - 1) < 0.5 and abs(float(m.sb[1]) / d - 6) < 1.0


def _places(seed, sc, sr, nf=40, nv=6, nj=5, nt=2, per=12):
    """nt takes of nf x nv x nj places, off by a repeating error (sd sc dB) and one per strike (sr dB), with chance; f known."""
    d, rng = math.log(10) / 10, np.random.default_rng(seed)
    rep = sc * d * rng.standard_normal((nf, 1, nj)) * np.ones((1, nv, 1))
    p = np.repeat(np.arange(nf * nv * nj), per)
    t = lambda x: torch.as_tensor(x, dtype=torch.float32)
    L, fl = np.exp(rng.uniform(-1, 5, nf))[:, None, None] * np.ones((1, nv, nj)), 1.0
    z = lambda: (rng.standard_normal(len(p)) + 1j * rng.standard_normal(len(p))) * math.sqrt(0.5)
    A = [t(np.abs(np.sqrt((L * np.exp(rep + sr * d * rng.standard_normal((nf, nv, nj)))).reshape(-1)[p]) + z()) ** 2) for _ in range(nt)]
    m = Repeating(torch.as_tensor(p), t(np.ones(len(p))), t(np.full(len(p), fl)), "sums")
    u = torch.arange(nf * nv * nj)
    v, j = [x.ravel() for x in np.meshgrid(np.arange(nv), np.arange(nj), indexing="ij")]
    m.place(u // (nv * nj), u % (nv * nj), v, j, nf)
    return m, A, t(L.reshape(-1)[p] + fl), rep, L.reshape(nf, -1)[:, 0]


def test_repeating_error_is_learnt():
    m, A, E, rep, L = _places(6, 4.0, 1.5)
    s = m.fit_prior([(a, E) for a in A])
    d = math.log(10) / 10
    assert abs(s["sc"] / d - 4) < 1 and abs(s["sr"] / d - 1.5) < 0.6
    m.joint([(a, E) for a in A])
    e = ((m.f.reshape(40, 6, 5).numpy() - rep) / d)[L > 5]
    assert e.std() < 0.8
    m, A, E, _, _ = _places(7, 0.0, 0.0)
    s = m.fit_prior([(a, E) for a in A])
    assert s["sc"] / d < 0.3 and s["sv"] / d < 0.3
    m.joint([(a, E) for a in A])
    assert abs(float(m.f.mean())) / d < 0.1


def test_repeating_gradient():
    m, A, E, _, _ = _places(8, 3.0, 1.0)
    m.fit_prior([(a, E) for a in A])
    E = E.double()
    _, g = m.joint([(a.double(), E) for a in A])
    d = torch.as_tensor(np.repeat(np.random.default_rng(9).standard_normal(1200), 12), dtype=F64)
    h = 1e-4
    num = (m.joint([(a.double(), E + h * d) for a in A], False)[0] - m.joint([(a.double(), E - h * d) for a in A], False)[0]) / (2 * h)
    assert abs(num - float((sum(g).double() * d).sum())) < 1e-3 * abs(num) + 1e-2


def test_patches_of_noise_do_not_lift_the_learnt_error():
    """A filter sounds early and holds noise alone after; nothing is wrong. The lowest cost stands at the true level; with each patch's share read off that patch (the
    fault of runs/spec_notes/loud_drift) it stands too low."""
    rng = np.random.default_rng(11)
    nf, nv, nj, per = 60, 10, 6, 4
    L = np.tile(np.array([100.0, 100.0, 1e-4, 1e-4, 1e-4, 1e-4]), (nf, nv)).reshape(-1)
    p = np.repeat(np.arange(nf * nv * nj), per)
    z = lambda: (rng.standard_normal(len(p)) + 1j * rng.standard_normal(len(p))) * math.sqrt(0.5)
    t = lambda x: torch.as_tensor(x, dtype=torch.float32)
    A, S, one = [t(np.abs(np.sqrt(L[p]) + z()) ** 2) for _ in range(2)], t(L[p]), t(np.ones(len(p)))
    u = torch.arange(nf * nv * nj)
    v, j = [x.ravel() for x in np.meshgrid(np.arange(nv), np.arange(nj), indexing="ij")]
    at, low = np.arange(-1.5, 1.01, 0.1), []

    class Own(Repeating):
        share = Tolerant.share
    for kind in (Repeating, Own):
        m = kind(torch.as_tensor(p), one, one, "sums")
        m.place(u // (nv * nj), u % (nv * nj), v, j, nf)
        m.fit_prior([(a, S + 1) for a in A], p=np.log([0.25, 0.02, 1.5, 30.0, 0.05]))
        low.append(at[int(np.argmin([m.joint([(a, S * 10 ** (x / 10) + 1) for a in A], False)[0] for x in at]))])
    assert abs(low[0]) < 0.25 and low[1] < low[0] - 0.4

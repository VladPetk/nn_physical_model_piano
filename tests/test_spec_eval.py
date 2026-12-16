"""The one evaluator of expected cell levels (pianonn/spec_eval.py): known answers, the gradient against differences, the evaluator against a rendered
and filtered reference on a short synthetic window (CPU), and the fused kernel against the PyTorch definition (CUDA only)."""
import math

import numpy as np
import pytest
import scipy.special as ss
import torch

from pianonn import spec_eval as ev, spec_loss as sl

SR = ev.SR
CPU = torch.device("cpu")
LOOKS = ("quarter", "erb", "coarse")


def grid(T, dev=CPU):
    return ev.Grid([sl.Look(n) for n in LOOKS], T, dev)


def partial(strike, on, f, rate, amp, kt=(0.0,), kdb=(0.0,), krad=(0.0,), key=60):
    return dict(strike=strike, on=on, f=np.asarray(f, float), rate=np.asarray(rate, float), amp=np.asarray(amp, complex), kt=np.asarray(kt, float),
                kdb=np.asarray(kdb, float), krad=np.asarray(krad, float), key=key, pn=0)


ONSET = dict(kt=np.array([0, 1 / 3, 2 / 3, 1, 2, 5, 10, 20, 40, 80, 160, 320, 512, 600, 650, 700]) / 1e3,
             kdb=np.array([-60, -12, -2.5, 0, 0.6, -0.8, 0.4, 1.0, -0.5, 0.3, -0.2, 0.5, 0.0, -6, -20, -45.0]),
             krad=np.array([0, 0, 0, 0, 0.1, -0.2, 0.1, 0.3, 0.0, -0.1, 0.2, 0.1, 0.0, 0.2, 0.5, 0.9]))


def synthetic():
    """Three strikes (one before the window), partials with up to three modes, onsets, planted knots and a damper-like fall."""
    parts = []
    for s, (on, f1, a) in enumerate(((-0.3, 196.0, 0.03), (0.4, 261.6, 0.05), (0.9, 523.3, 0.04))):
        for h in range(1, 5):
            f = f1 * h * math.sqrt(1 + 4e-4 * h * h)
            parts.append(partial(s, on, [f, f + 0.6, f - 1.1][:1 + h % 3], [0.8 * h, 2.5 * h, 6.0 * h][:1 + h % 3],
                                 (a / h * np.exp(1j * np.array([0.3, 1.9, -2.2]) * h))[:1 + h % 3], **ONSET))
    return ev.Sources.from_list(parts, [{} for _ in range(3)])


def render(src, gr, n):
    """The reference: every strike rendered alone (float64 additive synthesis on samples 0..T-1), x / 2 filtered by spec_loss.Engine, |z|^2 summed
    over the strikes (the expectation at a uniform random common phase per strike, images left out)."""
    E = sl.Engine(gr.looks, gr.T, CPU, nfft=n)
    out = torch.zeros(gr.ntot, dtype=torch.float64)
    tt = np.arange(gr.T) / SR
    for s in np.unique(src.strike):
        x = np.zeros(gr.T, complex)
        for p in np.nonzero(src.strike == s)[0]:
            tau = tt - src.on[p]
            nk, m = src.nk[p], src.nm[p]
            g = np.exp(np.interp(tau, src.kt[p, :nk], src.kdb[p, :nk]) * ev.LN10_20 + 1j * np.interp(tau, src.kt[p, :nk], src.krad[p, :nk]))
            y = (src.amp[p, :m, None] * np.exp((-src.rate[p, :m, None] + 2j * np.pi * src.f[p, :m, None]) * tau[None])).sum(0)
            x += np.where(tau >= 0, g * y, 0)
        X = torch.fft.fft(torch.as_tensor(x / 2), n)[None, :n // 2 + 1]
        lev = {li: [E.post(E.band(X, n, li, gi), li, gi)[0] for gi in range(len(l.groups))] for li, l in enumerate(E.looks)}
        out += gr.from_engine(lev)
    return out


def kept(gr):
    wc = (sl.WIN_PER_B / (gr.sf / sl.SF_PER_B))[gr.fi]
    return torch.as_tensor((gr.t - wc >= 0.020) & (gr.t + wc <= gr.T / SR - 0.020))


def test_faddeeva_against_scipy():
    rng = np.random.default_rng(0)
    z = np.concatenate([rng.uniform(-30, 30, 20000) + 1j * rng.uniform(0, 30, 20000), rng.uniform(-3, 3, 2000) + 1j * rng.uniform(0, 3, 2000)])
    ref = ss.wofz(z)
    for N, tol in ((24, 1e-8), (12, 3e-5)):
        e = np.abs(ev.faddeeva(torch.as_tensor(z), N).numpy() - ref) / np.abs(ref)
        assert e.max() < tol, (N, e.max())
    zl = rng.uniform(-4, 4, 2000) + 1j * rng.uniform(-4, 0, 2000)
    assert np.max(np.abs(ev.faddeeva_any(torch.as_tensor(zl)).numpy() - ss.wofz(zl)) / np.abs(ss.wofz(zl))) < 1e-8


def test_exact_form_against_quadrature():
    """One partial (three modes, a fast rise, planted knots, a fall) through a near and two far filters: the closed form against the integral
    (K * x) / 2 done on a grid of SR x 16."""
    gr = grid(SR)
    src = ev.Sources.from_list([partial(0, 0.2, [440.0, 440.7, 441.9], [1.5, 8.0, 30.0], [0.05, 0.02j, -0.01], **ONSET)], [{}])
    p = ev.params(src, CPU)
    dt = 1 / (SR * 16)
    s = np.arange(0.12, 0.95, dt)
    tau = s - 0.2
    kt, kdb, krad = ONSET["kt"], ONSET["kdb"], ONSET["krad"]
    x = np.where(tau >= 0, np.exp(np.interp(tau, kt, kdb) * ev.LN10_20 + 1j * np.interp(tau, kt, krad)) *
                 (src.amp[0, :3, None] * np.exp((-src.rate[0, :3, None] + 2j * np.pi * src.f[0, :3, None]) * tau[None])).sum(0), 0)
    near = min(range(gr.nf), key=lambda i: abs(gr.fc[i] - 440) + 1e6 * (gr.li[i] != 1))
    far = [i for i in range(gr.nf) if gr.li[i] == 2 and gr.fc[i] in (125.0, 2000.0)]
    for fi in [near] + far:
        sd, fc, hop = gr.sd[fi], gr.fc[fi], gr.hop[fi]
        cs = np.arange(int(0.19 * SR / hop), int(0.8 * SR / hop))
        cs = cs[(cs * hop / SR - 6 * sd > 0.12) & (cs * hop / SR + 6 * sd < 0.95)][::max(1, len(cs) // 30)]
        zb = np.array([(np.exp(-(c * hop / SR - s) ** 2 / (2 * sd ** 2)) / (sd * math.sqrt(2 * math.pi)) * np.exp(2j * np.pi * fc * (c * hop / SR - s)) * x).sum() * dt / 2
                       for c in cs])
        ze = ev.contributions(p, gr, torch.zeros(len(cs), dtype=torch.long), torch.full((len(cs),), fi), torch.as_tensor(cs), edge_sd=6.0).numpy()
        assert np.abs(ze - zb).max() / np.abs(zb).max() < 3e-3, (fc, np.abs(ze - zb).max() / np.abs(zb).max())


def test_steady_sinusoid():
    """A steady mode of amplitude a at f (its onset long before the window): every cell reads |a|^2 / 4 G(f)^2."""
    gr = grid(SR // 2)
    a, f = 0.1 + 0.05j, 1000.3
    src = ev.Sources.from_list([partial(0, -50.0, [f], [1e-6], [a])], [{}])
    evl = ev.Evaluator(gr, gr.floor(1e-12), N=24)
    E = evl.levels(ev.params(src, CPU))
    want = torch.as_tensor(abs(a) ** 2 / 4 * np.exp(-((f - gr.fc[gr.fi]) / gr.sf[gr.fi]) ** 2) * np.exp(-2e-6 * (gr.t + 50.0)))
    m = want > 1e-6 * want.max()
    assert float(((E - want).abs() / want)[m].max()) < 1e-6


def test_partials_add_as_complex_strikes_as_levels():
    """Two partials of one strike interfere in a filter that holds both (complex sum); the same partials as two strikes add as levels."""
    gr = grid(SR // 2)
    one = ev.Sources.from_list([partial(0, -5.0, [1000.0], [0.1], [0.05]), partial(0, -5.0, [1013.0], [0.1], [0.04j])], [{}])
    two = ev.Sources.from_list([partial(0, -5.0, [1000.0], [0.1], [0.05]), partial(1, -5.0, [1013.0], [0.1], [0.04j])], [{}, {}])
    evl = ev.Evaluator(gr, gr.floor(1e-12), N=24)
    E1, E2 = evl.levels(ev.params(one, CPU)), evl.levels(ev.params(two, CPU))
    a = evl.levels(ev.params(one.sub([0]), CPU))
    b = evl.levels(ev.params(one.sub([1]), CPU))
    assert torch.allclose(E2, a + b, rtol=1e-10, atol=1e-30)
    m = (a > 1e-3 * a.max()) & (b > 1e-3 * b.max())
    assert int(m.sum()) > 100
    assert float(((E1 - (a + b)).abs() / (a + b))[m].max()) > 0.1             # they beat


def test_gradient_against_differences():
    gr = grid(SR)
    src = synthetic()
    evl = ev.Evaluator(gr, gr.floor(10 ** -7.4), N=24, edge_sd=6.0)
    p = ev.params(src, CPU, grad=True)
    pl = evl.plan(p)
    g = torch.as_tensor(np.random.default_rng(1).standard_normal(gr.ntot)) * kept(gr)
    evl.backward(p, g, pl)
    pw = np.abs(src.amp) ** 2
    p0, j0 = np.unravel_index(np.argmax(pw), pw.shape)
    for n, ix in (("are", (p0, j0)), ("aim", (p0, j0)), ("rate", (p0, j0)), ("f", (p0, j0)), ("kdb", (p0, 6)), ("krad", (p0, 7)), ("kdb", (p0, 14))):
        v0 = float(p[n].data[ix])
        h = 1e-5 if n == "f" else 1e-6 * max(abs(v0), 1.0)
        with torch.no_grad():
            p[n].data[ix] = v0 + h
            up = float((g * evl.levels(p, pl)).sum())
            p[n].data[ix] = v0 - h
            dn = float((g * evl.levels(p, pl)).sum())
            p[n].data[ix] = v0
        fd = (up - dn) / (2 * h)
        assert abs(float(p[n].grad[ix]) - fd) <= 1e-5 * abs(fd) + 1e-14, (n, float(p[n].grad[ix]), fd)


def test_against_reference():
    """A 1.5 s synthetic window: the evaluator against the rendered and filtered reference on the kept cells over the floor. The Engine keeps each
    filter's Gaussian to +-4 sf only, so its response has a flat tail about 84 dB under its peak that the evaluator (the Gaussian itself) has not: in the
    widest filters it lifts a few cells just before a loud onset over the floor, where the evaluator reads nothing (15 of 39,924 cells here)."""
    gr = grid(int(1.5 * SR))
    src = synthetic()
    fl = gr.floor(10 ** -7.4)
    R = render(src, gr, 1 << 17)
    E = ev.Evaluator(gr, fl, N=12).levels(ev.params(src, CPU))
    m = kept(gr) & (R > torch.as_tensor(fl))
    assert int((m & (E < 1e-3 * R)).sum()) < 1e-3 * int(m.sum())
    m = m & (E >= 1e-3 * R)
    d = (10 * torch.log10(E / R))[m]
    assert int(m.sum()) > 10000
    assert float(d.abs().median()) < 0.01, float(d.abs().median())
    assert abs(float(d.mean())) < 0.05, float(d.mean())


def test_surface_forms():
    """The floor (one band, one knot) against the Engine's own white-noise level, and the sparse form against the direct one for a planted surface."""
    T = SR
    gr = grid(T)
    E = sl.Engine(gr.looks, T, CPU)
    white = ev.Surface(np.array([0.0, SR / 2]), np.array([0.0]), np.array([[1e-7]]))
    fe = gr.from_engine({li: [E.floor_level(li, gi, 1e-7)[:, None].expand(-1, E.n // g["hop"]) for gi, g in enumerate(l.groups)] for li, l in enumerate(E.looks)})
    lv = ev.surface_levels(white, gr)
    r = (lv / fe.double())[kept(gr)]
    assert float((r - 1).abs().median()) < 1e-4
    rng = np.random.default_rng(3)
    edges = np.concatenate([sl.OCTAVES[:-1], [SR / 2]])
    planted = ev.Surface(edges, np.arange(0, 1.05 + 1e-9, 0.05), 10 ** (-7 + rng.standard_normal((8, 22))))
    op = ev.SurfaceOp(planted, gr)
    v = torch.as_tensor(planted.var).requires_grad_(True)
    a = op.levels(v)
    b = ev.surface_levels(planted, gr)
    assert float(((a - b).abs() / b).max()) < 1e-5
    a.sum().backward()
    assert torch.allclose(v.grad.reshape(-1), (op.AT @ torch.ones(gr.ntot, dtype=torch.float64)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernel needs CUDA")
def test_kernel_against_definition():
    dev = torch.device("cuda")
    gr = grid(int(1.5 * SR), dev)
    src = synthetic()
    evl = ev.Evaluator(gr, gr.floor(10 ** -7.4), N=12)
    p = ev.params(src, dev, grad=True)
    pl = evl.plan(p)
    E0 = evl.levels(p, pl)
    E1 = ev.fused3_levels(p, gr, pl).double()
    m = E0 > 1e-6 * E0.max()
    assert float(((E1 - E0).abs() / E0)[m].median()) < 1e-4
    g = torch.as_tensor(np.random.default_rng(0).standard_normal(gr.ntot), device=dev) * m
    evl.backward(p, g, pl)
    g0 = {n: p[n].grad.clone() for n in ev.NAMES}
    for n in ev.NAMES:
        p[n].grad = None
    (ev.fused3_levels(p, gr, pl).double() * g).sum().backward()
    real = torch.arange(p["are"].shape[1], device=dev)[None] < p["nm"][:, None]
    for n in ev.NAMES:
        a, b = (g0[n][real], p[n].grad[real]) if n in ("are", "aim", "rate", "f") else (g0[n], p[n].grad)
        assert float((a - b).norm() / a.norm()) < 2e-3, (n, float((a - b).norm() / a.norm()))

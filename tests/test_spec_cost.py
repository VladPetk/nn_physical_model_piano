"""pianonn/spec_cost.py: the cost's bias from each patch's own variance, against draws (CPU); the same from the fused kernel's buffer (GPU)."""
import math

import numpy as np
import pytest
import torch

from pianonn import spec_eval as ev, spec_loss as sl, spec_cost as m2

SR = ev.SR
CPU = torch.device("cpu")


def _sources(rng, members=True):
    """Three strikes of two partials, the second strike with three members of different levels; the first two share a partial within 0.3 Hz."""
    parts, w, parent = [], [], []
    sid = 0
    for s, (on, fs, ws) in enumerate(((0.2, (440.0, 880.5), (1.0,)), (0.35, (440.3, 1320.0), (0.5, 0.3, 0.2) if members else (1.0,)), (0.5, (700.0, 1318.0), (1.0,)))):
        for q in ws:
            g = 10 ** (rng.uniform(-4, 4) / 20) if len(ws) > 1 else 1.0
            for f in fs:
                a = 0.01 * g * math.sqrt(q) * np.exp(2j * np.pi * rng.random(2)) * np.array([1.0, 0.5])
                parts.append(dict(strike=sid, on=on, f=np.array([f, f + 0.4]), rate=np.array([2.0, 5.0]), amp=a, kt=np.array([0.0, 0.1]), kdb=np.zeros(2), krad=np.zeros(2), key=60, pn=0))
            w.append(q)
            parent.append(s)
            sid += 1
    return ev.Sources.from_list(parts, [{}] * sid), torch.tensor(w, dtype=torch.float64), torch.tensor(parent)


def _grid():
    gr = ev.Grid([sl.Look("erb")], SR, CPU)
    w = torch.as_tensor(((gr.fc > 250) & (gr.fc < 3000))[gr.fi] & (gr.t > 0.1) & (gr.t < 0.9), dtype=torch.float64)
    return gr, w


def _dense(gr, src, fl):
    """[strikes, ntot] complex: every member's filter output by the PyTorch definition."""
    evl = ev.Evaluator(gr, fl, share=1e-6, group=1)
    p = ev.params(src, CPU)
    pl = evl.plan(p)
    ns = len(src.strikes)
    Z = torch.zeros(ns, gr.ntot, dtype=torch.complex128)
    ids = torch.unique_consecutive(p["strike"][pl[0]])
    for g0, a, b in evl._groups(pl):
        Z[ids[g0]] = evl._acc(p, pl, a, b, g0, ev._mu(p))[0]
    return Z


def _flat(Z):
    s, c = torch.nonzero(Z.abs() > 0, as_tuple=True)
    return s, c, Z[s, c]


def test_patch_mean_variance_and_bias_against_draws():
    rng = np.random.default_rng(1)
    gr, w = _grid()
    src, mw, parent = _sources(rng)
    fl = np.full(gr.ntot, 0.0) + gr.floor(10 ** (-60 / 10))
    Z = _dense(gr, src, fl)
    pt = m2.Patches(gr, w, 4)
    m, V = m2.chance(pt, *_flat(Z), mw, parent, torch.as_tensor(fl))
    # draws: one member a strike by its weight at a random phase + noise with a patch's own correlation
    nd = 6000
    g = torch.Generator().manual_seed(2)
    ok = torch.nonzero(pt.ok & (torch.bincount(pt.of[pt.on], minlength=pt.n) == 4))[:, 0]
    sel = ok[torch.randperm(len(ok), generator=g)[:400]]
    cells = torch.full((pt.n, 4), -1)
    cells[pt.of, pt.slot] = torch.arange(gr.ntot)
    cells = cells[sel]
    zc = Z[:, cells]                                                                      # [members, patches, 4]
    lag = torch.arange(4)[:, None] - torch.arange(4)[None]
    R = pt.rho[:, lag.abs()]
    R = torch.where(lag[None] >= 0, R, R.conj())[pt.pf[sel]]
    Lc = torch.linalg.cholesky(R + 1e-9 * torch.eye(4))
    sig = torch.sqrt(torch.as_tensor(fl)[cells])
    S = torch.zeros(nd, len(sel), dtype=torch.float64)
    for d in range(nd):
        y = torch.zeros(len(sel), 4, dtype=torch.complex128)
        for s in range(3):
            ix = torch.nonzero(parent == s)[:, 0]
            k = ix[torch.multinomial(mw[ix], 1, generator=g)[0]]
            ph = 2 * math.pi * float(torch.rand(1, generator=g))
            y = y + zc[k] / math.sqrt(float(mw[k])) * complex(math.cos(ph), math.sin(ph))
        e = torch.randn(len(sel), 4, 2, generator=g, dtype=torch.float64) / math.sqrt(2)
        y = y + sig * torch.einsum("pab,pb->pa", Lc, torch.complex(e[..., 0], e[..., 1]))
        S[d] = (y.real ** 2 + y.imag ** 2).sum(1)
    assert float((S.mean(0) / m[sel] - 1).abs().median()) < 0.02
    vd = S.var(0) / m[sel] ** 2
    big = V[sel] > 0.02
    assert float((vd / V[sel] - 1)[big].abs().median()) < 0.06
    ld = torch.log(S / m[sel]).mean(0)
    b = m2.bias(pt, *_flat(Z), mw, parent, torch.as_tensor(fl))[sel]
    left = float((ld - b).mean())
    print("the draws' mean log %.4f, bias() %.4f, the gamma alone %.4f" % (float(ld.mean()), float(b.mean()), float(m2.log_bias(V[sel]).mean())))
    assert float(ld.mean()) < -0.1 and abs(left) < 0.2 * abs(float(ld.mean()))            # run 2026-12-15: -0.169 in the draws, -0.147 by the gamma, 0.10 dB left
    assert float(b.mean()) < -0.03                                                        # and there is a bias to find


def test_noise_mean_log_is_exact():
    """gauss_log against one exponential (psi(1)), equal ones (a gamma) and draws of a correlated patch."""
    d = lambda *v: torch.tensor([v], dtype=torch.float64)
    assert abs(float(m2.gauss_log(d(1.0, 0, 0, 0))) + 0.5772156649) < 1e-6
    assert abs(float(m2.gauss_log(d(.25, .25, .25, .25)) - m2.log_bias(torch.tensor(0.25, dtype=torch.float64)))) < 1e-6
    e = np.random.default_rng(1).exponential(size=(400000, 4)) @ np.array([.7, .2, .08, .02])
    assert abs(float(m2.gauss_log(d(.7, .2, .08, .02))) - np.log(e).mean()) < 4 * np.log(e).std() / len(e) ** .5


def test_one_strike_alone_has_no_chance():
    rng = np.random.default_rng(3)
    gr, w = _grid()
    src, mw, parent = _sources(rng, members=False)
    Z = _dense(gr, src, gr.floor(1e-6))
    Z[1:] = 0
    pt = m2.Patches(gr, w, 4)
    m, V = m2.chance(pt, *_flat(Z), mw, parent, torch.zeros(gr.ntot, dtype=torch.float64))
    live = m > 1e-12
    assert int(live.sum()) > 50 and float(V[live].abs().max()) < 1e-6


def test_chunks_agree():
    rng = np.random.default_rng(4)
    gr, w = _grid()
    src, mw, parent = _sources(rng)
    fl = torch.as_tensor(gr.floor(1e-6))
    Z = _dense(gr, src, fl.numpy())
    pt = m2.Patches(gr, w, 4)
    a = m2.chance(pt, *_flat(Z), mw, parent, fl)
    b = m2.chance(pt, *_flat(Z), mw, parent, fl, chunk=1000)
    assert all(torch.allclose(x, y, rtol=1e-9, atol=1e-30) for x, y in zip(a, b))


def test_patch_cost_gradient():
    gr, w = _grid()
    pt = m2.Patches(gr, w, 4)
    g = torch.Generator().manual_seed(5)
    A, E0 = (torch.rand(gr.ntot, generator=g, dtype=torch.float64) + 0.1 for _ in range(2))
    bias = -0.1 * torch.rand(pt.n, generator=g, dtype=torch.float64)
    x = torch.zeros((), dtype=torch.float64, requires_grad=True)
    f = lambda x: m2.patch_cost(pt, A, E0 * torch.exp(x), bias)
    f(x).backward()
    with torch.no_grad():
        d = (f(torch.tensor(1e-5, dtype=torch.float64)) - f(torch.tensor(-1e-5, dtype=torch.float64))) / 2e-5
    assert abs(float(x.grad / d) - 1) < 1e-6


def test_kernel_buffer_is_read_in_the_kernels_scale():
    """The fused kernel's buffer holds each strike's sum before the halving (its source: level += 0.25 |Z|^2). Laid out here as the kernel lays it, from the definition: read back as the definition's
    outputs; a buffer in another scale is refused."""
    import re
    src = open("pianonn/csrc/spec_eval_kernels.cu").read()
    body = src[src.index("square_groups("):]
    assert re.search(r"level\[cell\], 0\.25f \* \(zr \* zr \+ zi \* zi\)", body), "the kernel's scale has changed: from_buffer() with it"
    rng = np.random.default_rng(8)
    gr, w = _grid()
    src_, mw, parent = _sources(rng)
    fl = gr.floor(1e-6)
    evl = ev.Evaluator(gr, fl, share=1e-6, group=1)
    p = ev.params(src_, CPU)
    pl = evl.plan(p)
    u = ev.units3(pl, gr, ev.CB, runs=True)
    E, s, c, Z = m2.strikes_out(evl, p, pl, grad=False)
    dense = torch.zeros(len(mw), gr.ntot + 4096, dtype=torch.complex128)
    dense[s, c] = Z
    g, cell = m2.buffer(u)
    ids = torch.unique_consecutive(p["strike"][pl[0]])
    first = torch.searchsorted(u["pr_g"].contiguous(), torch.arange(len(u["g_n"]), dtype=u["pr_g"].dtype))
    raw = 2 * dense[ids[pl[4][first]][g], gr.base_t[u["gfi"].long()[g]] + cell]
    buf = torch.view_as_real(raw).reshape(-1).float()
    s2, c2, Z2 = m2.from_buffer(E, buf, u, pl, ids, gr)
    back = torch.zeros_like(dense)
    back[s2, c2] = Z2.to(torch.complex128)
    assert float((back - dense).abs().max()) < 1e-6 * float(dense.abs().max())
    with pytest.raises(RuntimeError):
        m2.from_buffer(E, buf / 2, u, pl, ids, gr)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_kernel_buffer_gives_the_same_chance():
    rng = np.random.default_rng(6)
    gr, w = _grid()
    src, mw, parent = _sources(rng)
    fl = gr.floor(1e-6)
    ref = m2.chance(m2.Patches(gr, w, 4), *_flat(_dense(gr, src, fl)), mw, parent, torch.as_tensor(fl))
    dev = torch.device("cuda")
    gg = ev.Grid([sl.Look("erb")], SR, dev)
    evl = ev.Evaluator(gg, fl, share=1e-6, N=12, fused=3)
    p = ev.params(src, dev)
    E, s, c, Z = m2.strikes_out(evl, p, evl.plan(p), grad=False)
    out = m2.chance(m2.Patches(gg, w.to(dev), 4), s, c, Z, mw.to(dev), parent.to(dev), torch.as_tensor(fl, device=dev))
    live = ref[0] > 1e-3 * ref[0].max()
    assert float((out[0].cpu() / ref[0] - 1)[live].abs().max()) < 1e-2
    assert float((out[1].cpu() - ref[1])[live].abs().max()) < 2e-2


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_a_strike_with_no_cell_left_keeps_the_others_numbers(dev):
    """A plan cut to a share of the tiles can lose a whole strike; the plan's numbers of the others stay (2026-12-15: the strikes were counted off what was left, so every later one had its neighbour's number)."""
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    d = torch.device(dev)
    src, w, parent = _sources(np.random.default_rng(3))
    gr = ev.Grid([sl.Look("erb")], SR, d)
    fl = gr.floor(1e-9)
    evl = ev.Evaluator(gr, fl, N=12, fused=3 if dev == "cuda" else False)
    p = ev.params(src, d)
    pl = evl.plan(p)
    key = lambda s, c: s * gr.ntot + c
    E, s, c, Z = m2.strikes_out(evl, p, pl, grad=False)
    ok = pl[4] != 1                                                                        # strike 1 has no cell in the tiles
    q = tuple(x[ok] for x in pl[:5]) + (pl[5],)
    E1, s1, c1, Z1 = m2.strikes_out(evl, p, q, grad=False)
    assert sorted(set(s1.tolist())) == [i for i in sorted(set(s.tolist())) if i != 1]
    m = s != 1
    a, b = torch.argsort(key(s[m], c[m])), torch.argsort(key(s1, c1))
    assert torch.equal(key(s[m], c[m])[a], key(s1, c1)[b]) and float((Z[m][a] - Z1[b]).abs().max()) < 1e-6 * float(Z.abs().max())

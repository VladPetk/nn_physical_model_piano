"""pianonn/spec_whole.py: every part of the sound, each at its start changing nothing; the sostenuto's latch (spec_damper.latch)."""
import os
import sys

import math

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.dirname(__file__))

from pianonn import spec_model as sm  # noqa: E402

SR = sm.SR
from test_spec_piece import few, pedalled, needs  # noqa: E402,F401


def test_latch():
    from pianonn import spec_damper as sd
    z = dict(notes=np.array([[60, 1.0, 1.5, 70], [64, 2.0, 2.2, 70]]), sustain_t=np.array([0.1]), sustain_v=np.array([0.0]), soft_t=np.zeros(0), soft_v=np.zeros(0),
             sostenuto_t=np.array([1.2, 3.0]), sostenuto_v=np.array([127.0, 0.0]))
    S = sm.Strikes.from_midi(z, 0.0, 8.0, again=True)
    ctl = sd.controls(z, 0.0, S, 8 * SR)
    end0 = S.end.copy()
    assert sd.latch(z, 0.0, S, ctl) == 1                                             # the key down at the sostenuto's press, not the one pressed after it
    i, j = int(np.nonzero(S.key == 60)[0][0]), int(np.nonzero(S.key == 64)[0][0])
    assert ctl["up"][i] == 2 * SR and S.end[i] == 2 * SR                             # its damper off until 3.0 s, the sustain up: it lands there
    assert S.end[j] == end0[j] and ctl["up"][j] == round(0.2 * SR)


def _forget(w):
    """What a window's batches keep of a Whole (its rows), so that the next test makes it anew."""
    for b in w.batches:
        for a in ("spx", "lrow", "bl", "brow", "bl_j", "bl_c", "bk"):
            b.__dict__.pop(a, None)
    w.__dict__.pop("lands", None)


def test_ramp_and_net():
    from pianonn import spec_whole as sw
    t = torch.tensor([-1.0, 0.0, sw.RAMP / 2, sw.RAMP, 5.0 * sw.RAMP], dtype=torch.float64)
    assert torch.allclose(sw.ramp(t), torch.tensor([0, 0, 0.5, 1, 1], dtype=torch.float64))
    for S in (sw.NET, sw.RNET):
        w = torch.as_tensor(np.random.default_rng(1).normal(0, 1, sw.nsize(S)))
        w[-sw.last(S):] = 0
        assert float(sw._net(w, torch.randn(5, S[0], dtype=torch.float64), S).abs().max()) == 0.0   # its last layer at 0: no change at all
    assert len(sw.NET_INPUTS) == sw.NET[0] and len(sw.RNET_INPUTS) == sw.RNET[0]
    assert sw.terms(0.0) == 1 and sw.terms(0.5) > 5
    for s in (0.05, 0.5, 2.0, 5.0):                                                  # the series is within 1e-7 of itself
        n = sw.terms(s)
        tau = np.linspace(-1, 1, 101)
        v = sum((s * tau) ** k / math.factorial(k) for k in range(n))
        assert np.abs(v / np.exp(s * tau) - 1).max() < 1e-7, s


@needs
def test_pairs(pedalled):
    from pianonn import spec_whole as sw
    J, G, dev, sd, S, tab, w = pedalled
    A, B, gap, kpi, nkp, f, key = sw.pairs(tab)
    assert len(A) and np.all(gap < sw.GAP) and np.all(key[A] != key[B])
    assert set(zip(A.tolist(), B.tolist())) == set(zip(B.tolist(), A.tolist()))      # both ways


@needs
def test_whole_at_start_and_gradient(pedalled):
    from pianonn import spec_whole as sw
    J, G, dev, sd, S, tab, w = pedalled
    z = dict(notes=np.zeros((0, 4)), soft_t=np.zeros(0), soft_v=np.zeros(0))
    fl, wk = G.floor(-74.0), G.wk
    on = wk > 0
    x0 = J.sp.zeros(tab) | sd.start(tab)
    E0 = w.levels(x0)
    w.wparts = sw.Whole(w, z, 0.0, fl, parts=sw.PARTS)
    try:
        y0 = x0 | sw.start(tab)
        E1 = w.levels(y0)
        e = ((E1 - E0).abs() / (E0 + fl))[on]
        print("every part at its start against today's:", float(e.max()))
        assert float(e.max()) < 1e-5
        r = np.random.default_rng(2)
        R = lambda v, s: torch.as_tensor(r.normal(0, s, tuple(v.shape)), dtype=torch.float64, device=dev)
        U = lambda v, s: torch.as_tensor(r.uniform(0, s, tuple(v.shape)), dtype=torch.float64, device=dev)
        ln, lr = sw.last(sw.NET), sw.last(sw.RNET)
        y = y0 | dict(own=R(y0["own"], 0.05), ham=R(y0["ham"], 0.7), noise=U(y0["noise"], 2.0), ring=U(y0["ring"], 0.05), rwid=torch.tensor([0.3], dtype=torch.float64, device=dev),
                      net=y0["net"] + torch.cat([torch.zeros(len(y0["net"]) - ln, dtype=torch.float64, device=dev), R(torch.zeros(ln), 0.1)]),
                      rnet=y0["rnet"] + torch.cat([torch.zeros(len(y0["rnet"]) - lr, dtype=torch.float64, device=dev), R(torch.zeros(lr), 0.1)]))
        A = w.levels(y0 | dict(ring=U(y0["ring"], 0.02))) + fl                     # a target the moved numbers miss

        def loss(x):
            E = (w.levels(x) + fl)[on]
            q = A[on] / E
            return float((wk[on].double() * (q - torch.log(q) - 1).double()).sum())
        E = w.levels(y) + fl
        g = w.backward(y, torch.where(on, wk * (1 - A / E) / E, torch.zeros_like(E)))
        for q in ("own", "ham", "noise", "ring", "rwid", "net", "rnet"):
            d = R(y[q], 1.0)
            d = (d.abs() if q in ("noise", "ring") else d) / d.norm() * max(float(y[q].norm()), 1.0) * 1e-3
            fd = (loss(y | {q: y[q] + d}) - loss(y | {q: y[q] - d})) / 2
            an = float((g[q] * d).sum())
            print(q, fd, an)
            assert abs(an - fd) <= 0.02 * abs(fd) + 1e-9, q
    finally:
        del w.wparts
        _forget(w)


def test_pedal_up_and_knock(pedalled):
    """The pedal-up kind and the knock's form (2026-12-12): at their start nothing changes; the knock at a = 0, p = 2 is the old key-down; the pedal's lift adds only after the first lift."""
    from pianonn import spec_whole as sw
    J, G, dev, sd, S, tab, w = pedalled
    z = dict(notes=np.zeros((0, 4)), soft_t=np.zeros(0), soft_v=np.zeros(0))
    fl, wk = G.floor(-74.0), G.wk
    on = wk > 0
    x0 = J.sp.zeros(tab) | sd.start(tab)
    E0 = w.levels(x0)
    nb, nj = len(sw.BANDS) + 1, len(sw.TBIN) - 1
    kn = (np.zeros((len(tab.keys), nb)), np.full(nb, 2.0))
    w.wparts = sw.Whole(w, z, 0.0, fl, parts=sw.PARTS, pedal_up=True, knock=kn)
    try:
        y0 = x0 | sw.start(tab)
        assert y0["noise"].shape[0] == len(sw.KINDS) == 7
        assert float(((w.levels(y0) - E0).abs() / (E0 + fl))[on].max()) < 1e-5
        r = np.random.default_rng(3)
        tb = torch.as_tensor(r.uniform(0, 2.0, (nb, nj)), dtype=torch.float64, device=dev)
        n0 = torch.zeros_like(y0["noise"])
        n0[0] = tb
        Ek = w.levels(y0 | dict(noise=n0))
        w.wparts = sw.Whole(w, z, 0.0, fl, parts=sw.PARTS, pedal_up=True)
        Eo = w.levels(y0 | dict(noise=n0))
        assert float(((Ek - Eo).abs() / (Eo + fl))[on].max()) < 1e-5                # single precision
        assert float((Ek - E0)[on].max()) > 0
        n6 = torch.zeros_like(y0["noise"])
        n6[6] = tb
        E6 = w.levels(y0 | dict(noise=n6))
        f, t = w.wparts._grid(torch.arange(w.wparts.ntot, device=dev))
        first = int(round(1.2 * 24000))                                            # the pedal's first fall under 64 (1.2 s: 127 -> 90 -> 30)
        before = on & (t < first)
        assert float(((E6 - E0).abs() / (E0 + fl))[before].max()) < 1e-6                 # rounding only
        assert float((E6 - E0)[on].max()) > 0
        w.wparts = sw.Whole(w, z, 0.0, fl, parts=sw.PARTS)                         # the switch off: the seventh kind has no events
        assert float(((w.levels(y0 | dict(noise=n6)) - E0).abs() / (E0 + fl))[on].max()) < 1e-5
        x6 = {q: (v[:6] if q == "noise" else v) for q, v in y0.items()}             # numbers from before: six kinds
        assert float(((w.levels(x6) - E0).abs() / (E0 + fl))[on].max()) < 1e-5
    finally:
        w.wparts = None


def _bandnoise(n, b, seed, level_db):
    from pianonn import spec_whole as sw
    ed = np.concatenate([[0.0], sw.BANDS, [SR / 2 + 1]])
    X = np.fft.rfft(np.random.default_rng(seed).standard_normal(n) * 10 ** (level_db / 20))
    fq = np.fft.rfftfreq(n, 1 / SR)
    X[(fq < ed[b]) | (fq >= ed[b + 1])] = 0
    return np.fft.irfft(X, n)


@needs
def test_noise_unit(pedalled):
    """The noises' unit (2026-12-12): band noise at the floor's level times the root of a table's energy reads in the cells what Whole.levels puts there, within 0.3 dB by band:
    steady, one band at a time and all at once, and a pedal-down row of random steps (the earlier unit read 3 dB low in the narrow filters, an edge cell's floor)."""
    from pianonn import spec_whole as sw
    J, G, dev, sd, S, tab, w = pedalled
    z = dict(notes=np.zeros((0, 4)), soft_t=np.zeros(0), soft_v=np.zeros(0), sustain_t=np.array([0.1, 1.0, 1.02]), sustain_v=np.array([0.0, 0.0, 127.0]))
    fl, wk = G.floor(-74.0).double(), G.wk
    on = wk > 0
    n = 8 * SR
    wh = sw.Whole(w, z, 0.0, G.floor(-74.0), parts={"noise"}, pedal_up=True)
    f, t = wh._grid(torch.arange(wh.ntot, device=dev))
    fb = wh.fband[f]
    inner = on & (t > SR // 4) & (t < n - SR // 4)
    lv = lambda x: G.levels(torch.as_tensor(x)[None])[0].double()
    S_ = lambda v, q: float((wk * v)[q].sum())
    nb = len(sw.BANDS) + 1
    for bands in [[b] for b in range(5)] + [list(range(nb))]:
        E = 3 * sum(wh.nw[f, b] for b in bands)                                    # three draws: one 8 s draw of the lowest band spreads by about 0.3 dB
        q = inner & (E > 0.05 * fl)
        R = sum(lv(sum(_bandnoise(n, b, 10 * k + b, -74.0) for b in bands)) for k in (1, 2, 3))
        for b in range(nb):
            if S_(E, q & (fb == b)) > 0.02 * S_(E, q):
                d_ = 10 * math.log10(S_(R, q & (fb == b)) / S_(E, q & (fb == b)))
                assert abs(d_) < 0.3, (bands, b, d_, int((q & (fb == b)).sum()))
    y = J.sp.zeros(tab) | sw.start(tab)
    tb = torch.as_tensor(np.random.default_rng(4).uniform(0, 3.0, (nb, len(sw.TBIN) - 1)), dtype=torch.float64, device=dev)
    tb[5:] = 0
    nz = torch.zeros_like(y["noise"])
    nz[1] = tb
    y["noise"] = nz
    E = wh.levels(y).double()
    En = torch.einsum("kbj,kjt->bt", nz, wh.N[:nz.shape[0]]).cpu().numpy()
    tq, tt = wh.ng0 + np.arange(En.shape[1]) * sw.DTN, np.arange(n)
    x = sum(_bandnoise(n, b, 20 + b, -74.0) * np.sqrt(np.interp(tt, tq, En[b])) for b in range(5))
    R = lv(x)
    q = on & (E > 0.05 * fl)
    assert abs(10 * math.log10(S_(R, q) / S_(E, q))) < 0.3
    for b in range(4):
        assert abs(10 * math.log10(S_(R, q & (fb == b)) / S_(E, q & (fb == b)))) < 0.3, b


def _row(S, c):
    """The flat places of output c's row of a network's last layer (weights, bias)."""
    from pianonn import spec_whole as sw
    n, h, o = sw.nsize(S), S[-2], S[-1]
    w0 = n - sw.last(S)
    return np.concatenate([w0 + c * h + np.arange(h), [n - o + c]])


def _kept(J, G, dev, sd, S, tab, w, x0, fl):
    """The fast step (spec_gains.Kept, every number) of w with its Whole, on 200,000 of its cells."""
    from pianonn import spec_gains as sg
    on = G.wk > 0
    cells = torch.nonzero(on)[:, 0]
    cells = cells[torch.randperm(len(cells), generator=torch.Generator().manual_seed(0))[:200000].to(dev)].sort()[0]
    E0 = w.levels(x0)
    K = sg.Kept(sg.Rows(G.E, tab, S, w.F, ctl=w.ctl), tab, w.F, G.E, G.E, cells, (E0 + fl)[cells], every=w)
    K.one_lift = True
    K.together(w, cells, (E0 + fl)[cells])
    K.rest(E0[cells], torch.zeros(len(cells), device=dev), fl[cells], x0)
    return K, cells


@needs
def test_net_known_answer(pedalled):
    """The context network (2026-12-12): phi at c everywhere is the decay's number at log c, the start's change at d the level's at d; the exact code (its free stretches' series) and the
    fast step alike. The networks on at their start against off: no change."""
    from pianonn import spec_whole as sw
    J, G, dev, sd, S, tab, w = pedalled
    z = dict(notes=np.zeros((0, 4)), soft_t=np.zeros(0), soft_v=np.zeros(0))
    fl, on = G.floor(-74.0), G.wk > 0
    x0 = J.sp.zeros(tab) | sd.start(tab) | sw.start(tab) | dict(sft=torch.zeros(len(tab.keys), dtype=torch.float64, device=dev))
    w.together = w.one_lift = True
    try:
        w.wparts = sw.Whole(w, z, 0.0, fl, parts=set(sw.PARTS) - {"net", "rnet"})
        E0 = w.levels(x0)
        K, cells = _kept(J, G, dev, sd, S, tab, w, x0, fl)
        K0 = K.levels(x0)
        w.wparts.parts = set(sw.PARTS)
        assert float(((w.levels(x0) - E0).abs() / (E0 + fl))[on].max()) < 1e-5
        assert float(((K.levels(x0) - K0).abs() / (E0 + fl)[cells]).max()) < 1e-6
        for c, d in ((1.6, 0.3), (0.4, -0.2)):
            v = x0["net"].clone()
            v[-3:] = torch.tensor([d, math.atanh(math.log(c) / sw.FMAX), 0.0], dtype=torch.float64)
            y, yd = x0 | dict(net=v), x0 | dict(dec=torch.full_like(x0["dec"], math.log(c)), lvl=torch.full_like(x0["lvl"], d))
            E1, E2 = w.levels(y), w.levels(yd)
            e = ((E1 - E2).abs() / (E2 + fl))[on]
            k = ((K.levels(y) - K.levels(yd)).abs() / (E2 + fl)[cells])
            print(f"phi {c}, start {d}: the exact code off the decay's number by {float(e.max()):.2e} of a cell at most ({float(e.mean()):.2e} mean), the fast step {float(k.max()):.2e}; "
                  f"the change itself {float(((E2 - E0).abs() / (E0 + fl))[on].mean()):.3f}")
            assert float(e.max()) < 5e-4 and float(e.mean()) < 1e-6 and float(k.max()) < 1e-4    # rounding: today's code with dec x (1 + 1e-5) moves cells by 8e-5 here
    finally:
        w.wparts, w.together, w.one_lift = None, False, False
        _forget(w)


@needs
def test_net_fast_step(pedalled):
    """The context network in the fast step: each output's move against the exact code's, its gradient against differences (checks 2 and 3 of runs/spec_music/net)."""
    from pianonn import spec_whole as sw
    J, G, dev, sd, S, tab, w = pedalled
    z = dict(notes=np.zeros((0, 4)), soft_t=np.zeros(0), soft_v=np.zeros(0))
    fl, on = G.floor(-74.0), G.wk > 0
    r = np.random.default_rng(4)
    x0 = J.sp.zeros(tab) | sd.start(tab) | sw.start(tab) | dict(sft=torch.zeros(len(tab.keys), dtype=torch.float64, device=dev))
    x0 = x0 | dict(z=torch.as_tensor(np.where(sd.KNOTS < 64, -3.0, 3.0), dtype=torch.float64, device=dev),
                   ring=torch.as_tensor(r.uniform(0, 0.05, tuple(x0["ring"].shape)), dtype=torch.float64, device=dev))
    w.together = w.one_lift = True
    try:
        w.wparts = sw.Whole(w, z, 0.0, fl, parts=sw.PARTS)
        K, cells = _kept(J, G, dev, sd, S, tab, w, x0, fl)
        f = fl[cells]
        Eb, Kb = (w.levels(x0) + fl)[cells], K.levels(x0) + f
        A = Eb * torch.exp(0.1 * torch.randn(len(cells), generator=torch.Generator().manual_seed(1)).to(dev))
        u = G.wk[cells]

        def small(which, sd_=0.05):
            y = dict(x0)
            for q, c in which:
                v = y[q].clone()
                ix = torch.as_tensor(_row(sw.NET if q == "net" else sw.RNET, c), device=dev)
                v[ix] = torch.as_tensor(r.normal(0, sd_, len(ix)), device=dev)
                y[q] = v
            return y
        outs = [("net", 0), ("net", 1), ("net", 2), ("rnet", 0), ("rnet", 1)]
        for q, c in outs:
            y = small([(q, c)])
            de, dk = 10 * torch.log10((w.levels(y) + fl)[cells] / Eb), 10 * torch.log10((K.levels(y) + f) / Kb)
            m = float((dk - de).square().mean().sqrt() / de.square().mean().sqrt())
            print(q, c, "the exact move", float(de.abs().mean()), "dB; the fast step's off it by", m, "of its rms")
            assert float(de.abs().mean()) > 1e-3 and m < 0.3, (q, c)
        L = lambda y: K.cost(y, A, f, u, grad=False)[0]
        for x in (x0, small(outs)):
            l, g = K.cost(x, A, f, u)
            for q, c in outs + [("net", "first")]:
                ix = np.arange(sw.NET[0] * sw.NET[1]) if c == "first" else _row(sw.NET if q == "net" else sw.RNET, c)
                d = torch.zeros_like(x[q])
                d[torch.as_tensor(ix, device=dev)] = torch.as_tensor(r.normal(0, 1, len(ix)), device=dev)
                d = d / d.norm() * 1e-3
                fd = (L(x | {q: x[q] + d}) - L(x | {q: x[q] - d})) / 2
                an = float((g[q] * d).sum())
                print(q, c, fd, an)
                assert abs(an - fd) <= 0.03 * abs(fd) + 1e-6 * l, (q, c)
    finally:
        w.wparts, w.together, w.one_lift = None, False, False
        _forget(w)


@needs
def test_old_net_loads(pedalled):
    """Numbers from before the context network: the 9-16-16-1 net, never trained, loads and changes nothing; one with a last layer is refused."""
    from pianonn import spec_whole as sw
    J, G, dev, sd, S, tab, w = pedalled
    z = dict(notes=np.zeros((0, 4)), soft_t=np.zeros(0), soft_v=np.zeros(0))
    fl, on = G.floor(-74.0), G.wk > 0
    x0 = J.sp.zeros(tab) | sd.start(tab) | sw.start(tab)
    try:
        w.wparts = sw.Whole(w, z, 0.0, fl, parts=sw.PARTS)
        E0 = w.levels(x0)
        old = torch.zeros(sw.nsize(sw.NET_OLD), dtype=torch.float64, device=dev)
        old[:16 * 9] = 0.3
        assert float(((w.levels(x0 | dict(net=old)) - E0).abs() / (E0 + fl))[on].max()) < 1e-5
        old[-1] = 0.5
        with pytest.raises(AssertionError):
            w.levels(x0 | dict(net=old))
    finally:
        w.wparts = None
        _forget(w)


@needs
def test_relaw(pedalled):
    """The inputs that read the law (2026-12-12): a Whole made from a law reads it (the contact input is that law's at the pedal's value), relaw(x) makes them again from any law and
    gives what a Whole made from that law has; from the hard step, as a Whole made without a law; _free's gradient by the law's z and key against differences."""
    from pianonn import spec_whole as sw
    J, G, dev, sd, S, tab, w = pedalled
    z = dict(notes=np.zeros((0, 4)), soft_t=np.zeros(0), soft_v=np.zeros(0))
    fl = G.floor(-74.0)
    soft = sd.start(tab) | dict(z=torch.as_tensor((sd.KNOTS - 60) / 8, dtype=torch.float64, device=dev))
    got = lambda h: [h.Xs.clone(), h.Xp.clone(), h.Rf.clone(), h.nf.clone()]
    try:
        a = sw.Whole(w, z, 0.0, fl, parts=sw.PARTS)
        was = got(a)
        _forget(w)
        b = sw.Whole(w, z, 0.0, fl, parts=sw.PARTS, x0=soft)
        a.relaw(soft)
        for u, v in zip(got(b), got(a)):
            assert float((u - v).abs().max()) < 1e-9
        c, pv = a.Xs[..., 8], a.Xs[..., 3] * 127
        free_ = ~a._ct_m & (pv >= 8)                                                  # the knots begin at 8
        assert float((c[free_] - 1 / (1 + torch.exp((pv[free_] - 60) / 8))).abs().max()) < 1e-9     # the law's contact at the pedal's value
        mid = free_ & (c > 0.05) & (c < 0.95)
        assert int(mid.sum()) > 0                                                     # part pedal is seen: not 0 or 1
        assert float(a.Xp[:, 0].std()) > 0
        a.relaw(sd.start(tab))
        for u, v in zip(was, got(a)):
            assert float((u - v).abs().max()) < 1e-9
        # _free's gradient
        y = {q: soft[q].clone().requires_grad_(True) for q in ("z", "key")}
        Wt = torch.rand(len(a.held), a.nt, dtype=torch.float64, device=dev, generator=torch.Generator(device=dev).manual_seed(3))
        (a._free(y) * Wt).sum().backward()
        for q in ("z", "key"):
            d = torch.randn(y[q].shape, dtype=torch.float64, device=dev, generator=torch.Generator(device=dev).manual_seed(4)) * 1e-4
            L = lambda s_: float((a._free(soft | {q: soft[q] + s_ * d}) * Wt).sum())
            fd = (L(1) - L(-1)) / 2
            an = float((y[q].grad * d).sum())
            assert abs(an - fd) < 1e-4 * abs(fd) + 1e-12, (q, an, fd)
    finally:
        w.wparts = None
        _forget(w)

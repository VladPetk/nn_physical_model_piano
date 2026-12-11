"""pianonn/spec_piece.py (every key together) against spec_fast and the reference, and the damper that leaves the string again (Strikes.again)."""
import os
import sys

import math

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from pianonn import spec_model as sm  # noqa: E402

SCAFFOLD = "runs/spec_notes/scaffold74f"
SR = sm.SR


def test_dose():
    tau = np.arange(0, 1000)
    u = sm.dose(tau, 100, (150, 400))
    assert u[100] == 0 and u[101] == 1 and u[150] == 50 and u[300] == 50 and u[400] == 50 and u[401] == 51 and u[999] == 649
    assert np.array_equal(sm.dose(tau, 100), np.maximum(tau - 100, 0))


def test_pedal_turns():
    t, v = [0.5, 2.0, 2.05, 3.0], [127, 10, 80, 0]
    assert sm.pedal_turns(t, v, 1.0, 2.0) == (2.05, 3.0)                      # held by the pedal, lifted at 2.0, caught, let go
    assert sm.pedal_turns(t, v, 2.02, 2.02) == (2.05, 3.0)                    # the key up while the pedal is up
    assert sm.pedal_turns([0.5], [127], 1.0, 11.0) == ()                      # never lifted
    assert sm.pedal_turns([], [], 1.0, 1.0) == ()


def test_pedal_held_to_the_end():
    z = dict(notes=np.array([[60, 1.0, 2.0, 80], [62, 5.0, 6.0, 80]]), sustain_t=np.array([0.5, 3.0, 4.0]), sustain_v=np.array([127, 0, 127]), soft_t=np.zeros(0), soft_v=np.zeros(0))
    S = sm.Strikes.from_midi(z, 0.0, 30.0, again=True)
    assert S.end[0] == 2 * SR and S.again[0] == (3 * SR,)                     # lifted at 3 s, caught at 4
    assert S.end[1] == 1 << 40 and S.again[1] == ()                           # never lifted: never damped
    assert sm.Strikes.from_midi(z, 0.0, 30.0).end[1] == 11 * SR               # as before without the switch: 10 s after the key-up


needs = pytest.mark.skipif(not (torch.cuda.is_available() and os.path.isdir(SCAFFOLD)), reason="needs CUDA and the scaffold")


@pytest.fixture(scope="module")
def few():
    import spec_judge as J
    was = sm.SCAFFOLD
    dur = J.M.DUR
    J.M.DUR = 8
    dev, G = J.setup()
    # low, middle and undamped keys; before the window, released early and late, with the soft pedal, struck twice
    S = sm.Strikes([30, 57, 60, 60, 72, 96, 64], [55, 80, 33, 70, 100, 64, 90], [-30000, 12000, 20000, 60001, 70011, 90000, 100003], [60000, 1500, 30000, 2000, 1 << 40, 4000, 20011],
                   [0, 0, 0.6, 0, 0, 0, 1.0])
    tab = J.sp.Tables(S.key.tolist(), J.M.kd_, dev)
    yield J, G, dev, S, tab
    J.M.DUR = dur
    sm.set_scaffold(was)


@needs
def test_levels_and_gradient(few):
    J, G, dev, S, tab = few
    x, fl = J.sp.zeros(tab), G.floor(-74.0)
    w = J.sp.Window(G.E, tab, S, tight=False)                                  # spec_fast's own frames
    E, (E0, _) = w.levels(x), J.today(G, S, dev)
    worst = lambda E: float(((E - E0).abs() / (E0 + fl))[G.wk > 0].max())
    print("largest difference over level + floor:", worst(E), "; few frame lengths:", worst(J.sp.Window(G.E, tab, S).levels(x)))
    assert worst(E) < 1e-3
    assert worst(J.sp.Window(G.E, tab, S).levels(x)) < 2e-2                     # other lengths: a filter's far ringing wraps round elsewhere
    Ge = G.wk * torch.sin(torch.arange(len(fl), device=dev) * 0.01) / (E0 + fl)
    g, (_, g0) = w.backward(x, Ge), J.today(G, S, dev, None, Ge)
    for q in J.sp.NAMES:
        v0 = torch.cat([g0[q][k].reshape(-1) for k in tab.keys])
        e = float((g[q].reshape(-1) - v0).norm() / v0.norm())
        print(q, e)
        assert e < 1e-4, q


@needs
def test_again_against_the_reference(few):
    J, G, dev, S, tab = few
    A = sm.Strikes(S.key, S.vel, S.on, S.end, S.soft, [(61000, 64000), (2100,), (33000, 33500, 34000), (), (), (5000,), (20500, 21000)])
    T = 8 * SR
    P, s = sm.repeat(sm.Params(tab.keys, dev), A)
    y0 = sm.render_gpu(P, s, T, np.random.default_rng(5), 0.0, dev)
    y = J.sp.Window(G.E, tab, A).draw(J.sp.zeros(tab), np.random.default_rng(5)).cpu().numpy()
    off = J.sp.Window(G.E, tab, S).draw(J.sp.zeros(tab), np.random.default_rng(5)).cpu().numpy()
    e = lambda a: 10 * np.log10(((a - y0) ** 2).sum() / (y0 ** 2).sum())
    assert e(y) < -100 < e(off)


@pytest.fixture(scope="module")
def pedalled(few):
    """Six notes under a moving pedal: held by it, lifted and caught, a key up while it is part of the way, a key struck again; a key without a damper."""
    from pianonn import spec_damper as sd
    J, G, dev, _, _ = few
    z = dict(notes=np.array([[45, 0.5, 0.9, 70], [60, 0.6, 0.8, 90], [64, 1.5, 1.6, 60], [72, 2.0, 3.5, 80], [60, 3.2, 3.3, 50], [96, 3.0, 3.4, 70], [60, 4.0, 5.0, 70]]),
             sustain_t=np.array([0.1, 1.2, 1.22, 1.30, 2.5, 2.52, 2.54, 3.0, 4.5, 4.52]), sustain_v=np.array([127, 90, 30, 100, 70, 50, 0, 120, 66, 0]), soft_t=np.zeros(0), soft_v=np.zeros(0))
    S = sm.Strikes.from_midi(z, 0.0, 8.0, again=True)
    tab = J.sp.Tables(S.key.tolist(), J.M.kd_, dev)
    ctl = sd.controls(z, 0.0, S, 8 * SR)
    sd.snap(S, ctl)
    return J, G, dev, sd, S, tab, sd.LawWindow(G.E, tab, S, ctl=ctl)


@needs
def test_the_law_at_its_start(pedalled):
    J, G, dev, sd, S, tab, w = pedalled
    x, fl, on = J.sp.zeros(tab), G.floor(-74.0), G.wk > 0
    E, E0 = w.levels(x | sd.start(tab)), J.sp.Window(G.E, tab, S).levels(x)
    e = ((E - E0).abs() / (E0 + fl))[on]
    print("the law at its start against the switch: largest", float(e.max()), "mean", float(e.mean()))
    assert float(e.max()) < 1e-2 and float(e.mean()) < 3e-5


@needs
def test_the_laws_gradient(pedalled):
    J, G, dev, sd, S, tab, w = pedalled
    y = sd.start(tab, 3.0)
    y["z"] += torch.linspace(-0.5, 0.5, len(y["z"]), device=dev)
    for q, v in dict(travel=0.4, again=0.3, struck=0.25).items():
        y[q] += v
    y["tilt"] += 0.1 * torch.arange(7, device=dev)
    y["delay"] += torch.tensor([0.00413, 0.00907], device=dev)                        # not a whole number of samples: the slope has two sides there
    y["rel"] += torch.tensor([0.2, 0.3, 0.1], device=dev)
    x, fl = J.sp.zeros(tab) | y, G.floor(-74.0)
    Ge = torch.where(G.wk > 0, G.wk * torch.sin(torch.arange(len(fl), device=dev) * 0.01) / (w.levels(x) + fl), 0.0).double()
    f = lambda x: float((Ge * w.levels(x).double()).sum())
    g = w.backward(x, Ge.float())
    for q in sd.LAW:
        flat = torch.nonzero(g[q].reshape(-1).abs() > 0.02 * g[q].abs().max())[:, 0].tolist()
        for i in flat[:: max(1, len(flat) // 3)]:
            h = dict(delay=1e-4, u0=1e-4).get(q, 3e-3)                                # small: the curve's kinks are felt over larger steps
            v = []
            for s in (1, -1):
                a = {k: t.clone() for k, t in x.items()}
                a[q].reshape(-1)[i] += s * h
                v.append(f(a))
            d, e = (v[0] - v[1]) / (2 * h), float(g[q].reshape(-1)[i])
            print(q, i, f"{e:.4g} by differences {d:.4g}")
            assert abs(d - e) < 0.06 * max(abs(d), float(g[q].abs().max()) * 0.2), (q, i)


@needs
def test_gains_against_the_law(pedalled):
    """spec_gains' products: the levels and the gradient at a law far from today's against LawWindow's, every cell kept; its own gradient against a finite difference."""
    from pianonn import spec_gains as sg
    J, G, dev, sd, S, tab, w = pedalled
    F, fl, P0 = w.F, G.floor(-74.0), J.sp.zeros(tab)
    y = sd.start(tab, 3.0)
    for q, v in dict(travel=0.4, again=0.3, struck=0.25).items():
        y[q] += v
    y["rel"] += torch.tensor([0.2, 0.3, 0.1], device=dev)
    cells = torch.nonzero(G.wk > 0)[:, 0]
    r = sg.Rows(G.E, tab, S, F, ctl=w.ctl)
    a, b = w.levels(P0 | sd.start(tab)), w.levels(P0 | y)
    K = sg.Kept(r, tab, F, G.E, G.E, cells, (torch.minimum(a, b) + fl)[cells]).rest(a[cells], sg.fixed(w, P0 | sd.start(tab))[cells], fl[cells])
    e = ((K.levels(y) - b[cells]) / (b + fl)[cells]).abs()
    d = G.levels((w.draw(P0 | sd.start(tab), np.random.default_rng(1)).cpu().numpy() + J.N.noise(8 * SR, -74.0, [1]))[None])[0]
    Ge = (G.wk * (1 - d / (b + fl)) / (b + fl))[cells]                             # the loss's own weight, the recording a draw of today's law
    m = torch.zeros_like(b)
    m[cells] = Ge
    g, g0 = K.backward(y, Ge), w.backward(P0 | y, m, sd.LAW)
    v, v0 = (torch.cat([q[k].reshape(-1) for k in sd.LAW]) for q in (g, g0))
    print("gains against the law: a cell off by", float(e.mean()), "the gradient by", float((v - v0).norm() / v0.norm()))
    assert float(e.mean()) < 5e-3 and float((v - v0).norm() / v0.norm()) < 0.1
    f = lambda y: float((Ge.double() * K.levels(y).double()).sum())
    for q, i, h in (("z", 12, 3e-3), ("key", 1, 3e-3), ("u0", 0, 1e-4), ("rel", 1, 3e-3)):
        o = []
        for s in (1, -1):
            c = {k: t.clone() for k, t in y.items()}
            c[q].reshape(-1)[i] += s * h
            o.append(f(c))
        d, x = (o[0] - o[1]) / (2 * h), float(g[q].reshape(-1)[i])
        assert abs(d - x) < 0.06 * max(abs(d), float(g[q].abs().max()) * 0.2), (q, i)


@needs
@pytest.mark.parametrize("one", [False, True])
def test_landings_together(few, one):
    """Six notes a pedal lets go at once, twice: LawWindow.together / one_lift against the engine on the release's sounds added by hand; the gradient by the release's gain; the draw; spec_gains the same."""
    from pianonn import spec_damper as sd, spec_gains as sg
    J, G, dev, _, _ = few
    z = dict(notes=np.array([[k, .5 + .11 * i, .75 + .11 * i, 60 + 5 * i] for i, k in enumerate((45, 48, 52, 55, 60, 64))], float), sustain_t=np.array([.1, 2., 4., 5.]), sustain_v=np.array([127, 0, 120, 0]), soft_t=np.zeros(0), soft_v=np.zeros(0))
    S = sm.Strikes.from_midi(z, 0., 8., again=True)
    tab, ctl = J.sp.Tables(S.key.tolist(), J.M.kd_, dev), sd.controls(z, 0., S, 8 * SR)
    sd.snap(S, ctl)
    w = sd.LawWindow(G.E, tab, S, ctl=ctl)
    w.together, w.one_lift = True, one
    x, fl, on = J.sp.zeros(tab) | sd.start(tab, 3.0), G.floor(-74.0), G.wk > 0
    x["rel"] = torch.tensor([.3, .4, .5], dtype=torch.float64, device=dev)
    X, a = w.landings(x), w.lands.gains(w, x).detach()
    y = np.zeros(8 * SR)
    for i in range(w.lands.m):
        t = int(w.lands.at[i])
        L = min(w.off.shape[1], 8 * SR - t)
        y[t:t + L] += w.off[w.lands.oi[i]][:L].double().cpu().numpy() * float(a[i])
    n = torch.bincount((w.lands.at == int(w.lands.at.max())).long())
    assert n.tolist() == [6, 6] and (not one or abs(float(a.sum()) - 2 * math.exp(.3)) < 1e-3)                  # two lifts, each one sound
    assert w.lands.m == 12 and float(((X - G.levels(y[None])[0]).abs() / (X + fl))[on].mean()) < 1e-5
    Ge = torch.where(on, G.wk * (1 - 2 * fl / (X + fl)) / (X + fl), 0.)
    f = lambda s: float((Ge.double() * w.landings(x | dict(rel=x["rel"] + torch.tensor([s, 0., 0.], device=dev))).double()).sum())
    d = (f(1e-2) - f(-1e-2)) / 2e-2
    assert abs(float(w.landings(x, Ge)["rel"][0]) - d) < 0.01 * abs(d)
    cells = torch.nonzero(on)[:, 0]
    b = w.levels(x)
    K = sg.Kept(sg.Rows(G.E, tab, S, w.F, ctl=ctl), tab, w.F, G.E, G.E, cells, (torch.minimum(w.levels(J.sp.zeros(tab) | sd.start(tab)), b) + fl)[cells])
    K.one_lift = one
    K.together(w, cells, (b + fl)[cells])
    e = (K._landings(x) - X[cells]).abs() / (b + fl)[cells]                         # what lies far under the level there is left out
    assert float(e.max()) < 2e-2 and float(e.mean()) < 1e-4


@needs
def test_kept_every_and_lag(few):
    """spec_gains.Kept(every=..): the keys' numbers as gains against the exact code at the scaffold's numbers and at moved ones; the damper's lag (LawWindow.lag): its gradient by differences."""
    from pianonn import spec_damper as sd, spec_gains as sg
    J, G, dev, _, _ = few
    z = dict(notes=np.array([[33, -.6, 1.2, 70], [45, .5, .75, 60], [52, .8, 1.9, 64], [60, 1.1, 1.3, 80], [60, 2.4, 3.1, 50], [64, 2.9, 4.4, 90], [96, 3.5, 3.8, 75]], float),
             sustain_t=np.array([.1, 2.0, 2.06, 4.0, 5.0]), sustain_v=np.array([127, 50, 100, 40, 0]), soft_t=np.array([2.2, 4.2]), soft_v=np.array([90, 0]))
    S = sm.Strikes.from_midi(z, 0., 8., again=True)
    tab, ctl = J.sp.Tables(S.key.tolist(), J.M.kd_, dev), sd.controls(z, 0., S, 8 * SR)
    sd.snap(S, ctl)
    w = sd.LawWindow(G.E, tab, S, ctl=ctl)
    w.together = w.one_lift = True
    fl, on = G.floor(-74.0), G.wk > 0
    cells = torch.nonzero(on)[:, 0]
    cells = cells[torch.randperm(len(cells), generator=torch.Generator().manual_seed(0))[:200000].to(dev)].sort()[0]
    x0 = sg.keys(tab) | sd.start(tab)
    E0 = w.levels(x0)
    K = sg.Kept(sg.Rows(G.E, tab, S, w.F, ctl=ctl), tab, w.F, G.E, G.E, cells, (E0 + fl)[cells], every=w)
    K.one_lift = True
    K.together(w, cells, (E0 + fl)[cells])
    K.k0, K.k1 = torch.zeros(len(cells), device=dev), torch.ones(len(cells), device=dev)
    r = np.random.default_rng(3)
    mv = x0 | {q: x0[q] + torch.as_tensor(r.normal(0, s, tuple(x0[q].shape)), device=dev) for q, s in (("lvl", .3), ("dec", .1), ("dmp", .1), ("att", .15), ("sft", .3))}
    A = G.levels((w.draw(mv, np.random.default_rng(1)).cpu().numpy() + J.N.noise(8 * SR, -74., [1]))[None])[0]
    u = G.wk[cells]
    for x, tol in ((x0, .02), (mv, .1)):
        E = w.levels(x) + fl
        e = (K.levels(x) + fl[cells]) / E[cells] - 1
        assert float(e.square().mean().sqrt()) < tol
        a = A[cells] / E[cells]
        m = torch.zeros_like(E)
        m[cells] = u * (1 - a) / E[cells]
        g0, (_, g) = w.backward(x, m), K.cost(x, A[cells], fl[cells], u)
        for q in ("lvl", "dec", "dmp", "sft"):
            assert float((g[q] - g0[q]).norm() / g0[q].norm()) < 0.1, q
    w.lag = True                                                                       # a draw with a lag of 30 ms, read at 20
    lw = lambda d: x0 | dict(z=torch.as_tensor((sd.KNOTS - 60) / 8, device=dev), delay=torch.tensor([d, 0.], dtype=torch.float64, device=dev),
                             rel=torch.tensor([2.3, .1, -.2], dtype=torch.float64, device=dev))
    A = G.levels((w.draw(lw(.03), np.random.default_rng(1)).cpu().numpy() + J.N.noise(8 * SR, -74., [1]))[None])[0]
    wk = G.wk * on
    g = w.cost(lw(.02), A, fl, wk)[1]["delay"][0]
    f = lambda d: w.cost(lw(d), A, fl, wk, False)[0]
    d = (f(.021) - f(.019)) / .002
    assert abs(float(g) - d) < .05 * abs(d) and d < 0

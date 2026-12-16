"""pianonn/spec_music2.py: a window of music from the fitted notes (CPU)."""
import math
import os
import sys

import numpy as np
import pytest
import torch

from pianonn import spec_eval as ev, spec_music2 as m2

SR = ev.SR
CPU = torch.device("cpu")


# ---------------------------------------------------------------- the window (the scaffold and the fitted notes are local files)
NUMS = "runs/spec_gen/d_r5/nums.pt"
local = pytest.mark.skipif(not (os.path.exists(NUMS) and os.path.exists("runs/spec_notes/scaffold74f")), reason="the fitted notes are not here")


@pytest.fixture(scope="module")
def notes():
    sys.path.insert(0, "scripts")
    import spec_gen as S_
    from pianonn import spec_gen as sg
    S_.setup_scaffold()
    nums, st, _ = S_.load_any(NUMS, CPU)
    with torch.no_grad():                                                                 # spec_gen applies the law's first knot or not by a rounding (2026-12-15): 0 there, both agree
        for n, q in nums.p.items():
            if n.startswith(("ldb", "lrad")):
                q[..., 0] = 0.0
    yield nums, st
    sg.set_found(None)
    sg.set_form()


def _window(st, keys, rows, ped, T):
    a = list(zip(*rows))
    return m2.Window(st, keys, *a, ped, T, CPU)


@local
@pytest.mark.parametrize("key,vel,hold", [(60, 60, 0.3), (60, 73, 1.7), (92, 100, 1.0)])
def test_a_lone_note_is_spec_gens_clip(notes, key, vel, hold):
    from pianonn import spec_gen as sg
    nums, st = notes
    pre = sg.PRE / SR
    w = _window(st, [key], [(key, vel, pre, pre + hold, pre + hold, np.inf)], ([-100.0], [0.0]), sg.SEG)
    x, pp = m2.law_start([key], CPU), m2.per_partial(st, [key], CPU)
    with torch.no_grad():
        p, _ = w.place(x, nums).build(nums, x, pp)
        q, _ = sg.Batch([sg.Clip(key, vel, hold, [])], st, nums.M).build(nums, body=False)
    assert len(p["on"]) == len(q["on"])
    for n in ("are", "aim", "rate", "f", "on", "strike", "nm"):
        assert torch.allclose(p[n].double(), q[n].double(), rtol=1e-9, atol=1e-12), n
    t = torch.arange(0, 8.0, 0.0031, dtype=torch.float64)

    def curve(p, n):                                                                      # every row's curve at the same times, straight between its knots
        return torch.as_tensor(np.stack([np.interp(t, p["kt"][i, :p["nk"][i]], p[n][i, :p["nk"][i]]) for i in range(0, len(p["on"]), 7)]))
    for n in ("kdb", "krad"):
        assert float((curve(p, n) - curve(q, n)).abs().max()) < 1e-6, n


def _pedalled(st):
    t = np.concatenate([[-100.0, 0.0], np.arange(0.5, 3.0, 0.05)])
    v = np.concatenate([[0.0, 100.0], 64 + 50 * np.cos(np.arange(50) * 0.35)])
    rows = [(60, 60, 0.2, 0.6, 0.9, 2.2), (60, 80, 2.2, 2.5, 2.6, np.inf), (45, 40, 0.3, 0.4, 0.9, np.inf), (92, 70, 0.5, 0.7, 1.0, np.inf)]
    return _window(st, [45, 60, 92], rows, (t, v), 4 * SR)


@local
def test_the_clocks_curve_is_followed_to_the_tolerance(notes):
    nums, st = notes
    w = _pedalled(st)
    x, pp = m2.law_start(w.keys, CPU), m2.per_partial(st, w.keys, CPU)
    with torch.no_grad():
        w.place(x, nums)
        k, full = w.nU.copy(), None
        p, _ = w.build(nums, x, pp)
        w.tol = 0.0
        w.place(x, nums)
        q, _ = w.build(nums, x, pp)
    P = len(w.member_w)
    t = np.arange(0, 3.5, 0.004)
    d = [np.abs(np.interp(t, p["kt"][i, :p["nk"][i]], p["kdb"][i, :p["nk"][i]]) - np.interp(t, q["kt"][i, :q["nk"][i]], q["kdb"][i, :q["nk"][i]])).max() for i in range(0, w.row.numel(), 5)]
    print("knots thinned", k, "of", w.nU, "largest miss %.2f dB, median %.3f" % (max(d), np.median(d)))
    assert (k <= w.nU).all() and k.sum() < w.nU.sum() and np.median(d) < 0.25


@local
def test_the_laws_gradient_against_differences(notes):
    nums, st = notes
    w = _pedalled(st)
    g = torch.Generator().manual_seed(1)
    x0, pp0 = m2.law_start(w.keys, CPU), m2.per_partial(st, w.keys, CPU)
    for at in ("start", "moved"):
        if at == "moved":
            x0 = {n: v + 0.5 * torch.randn(v.shape, generator=g, dtype=torch.float64) * (0.01 if n == "delay" else 1.0) for n, v in x0.items()}
            x0["delay"] = x0["delay"].abs() + 1e-3
        w.place(x0, nums)
        p, _ = w.build(nums, x0, pp0)
        wt = {n: torch.randn(p[n].shape, generator=g, dtype=torch.float64) for n in ("kdb", "krad", "are", "rate")}
        f = lambda x, pp: sum((v * w.build(nums, x, pp)[0][n]).sum() for n, v in wt.items())
        for group, names in ((x0, ("z", "tilt", "key", "delay", "ham")), (pp0, ("dec", "dmp", "shp"))):
            for n in names:
                u = torch.randn(group[n].shape, generator=g, dtype=torch.float64)
                y = {q: v.clone().requires_grad_(q == n) for q, v in group.items()}
                (f(y, pp0) if group is x0 else f(x0, y)).backward()
                a = float((y[n].grad * u).sum())
                e = 1e-5 if n == "delay" else 1e-4                                        # over the knots' rounding (1e-9 s): below it a difference sees one side of a bend
                with torch.no_grad():
                    up, dn = (dict(group, **{n: group[n] + s * e * u}) for s in (1, -1))
                    d = float(f(up, pp0) - f(dn, pp0) if group is x0 else f(x0, up) - f(x0, dn)) / (2 * e)
                assert abs(a - d) < 3e-3 * max(abs(d), 1e-3), (at, n, a, d)


@local
@pytest.mark.parametrize("key,vel,hold", [(108, 60, 0.3), (88, 100, 0.3)])
def test_a_lone_notes_levels_with_body_and_noise(notes, key, vel, hold):
    """Every cell's expected level of the whole note against spec_gen's own (the evaluator's definition; the noise by its batch)."""
    from pianonn import spec_gen as sg
    nums, st = notes
    pre = sg.PRE / sg.SR
    G = sg.Grids(CPU, m2.FLOOR_DB)
    evl = ev.Evaluator(G.g1, G.fl_filter, N=12)
    w = _window(st, [key], [(key, vel, pre, pre + hold, pre + hold, np.inf)], ([-100.0], [0.0]), sg.SEG)
    x, pp = m2.law_start([key], CPU), m2.per_partial(st, [key], CPU)
    with torch.no_grad():
        p, Q = w.place(x, nums).build(nums, x, pp)
        p, noise = w.events(nums, Q, x, None, p=p)
        b = sg.Batch([sg.Clip(key, vel, hold, [])], st, nums.M)
        q, ctx = b.build(nums)
        assert len(p["on"]) == len(q["on"]) and int(p["strike"].max()) == int(q["strike"].max()) and len(w.ev_w) == len(ctx["info"])
        assert torch.allclose(w.ev_w, torch.tensor([i[2] for i in ctx["info"]], dtype=torch.float64))
        fl = G.floor.double()
        E, R = evl.levels(p) + fl, evl.levels(q) + fl
        assert float((10 * torch.log10(E / R)).abs().max()) < 0.05
        sg._band_cells(G)
        G._bcells = [torch.arange(G.n)] * sg.NB                                           # every overlap of a band and a filter: spec_gen leaves out those under 1e-3 of the band's largest
        N, M = m2.NoiseOp(G.g1, G.fl_filter).levels(noise), sg.noise_batch(G, b, ctx, False)[0]
    assert float(M.max() / fl.min()) > 1                                                  # there is noise to compare
    assert float(((N - M).abs() / fl).max()) < 0.1 and float((10 * torch.log10((N + fl) / (M + fl))).abs().max()) < 0.2      # what the share rule (0.01) leaves out


@local
def test_which_events_fire(notes):
    nums, st = notes
    ped = (np.array([-100.0, 0.5, 1.5]), np.array([0.0, 100.0, 0.0]))
    rows = [(60, 60, 0.2, 0.4, 0.4, np.inf), (62, 60, 0.3, 1.0, 1.5, np.inf), (64, 60, 0.6, 1.8, 1.8, np.inf), (100, 60, 0.7, 0.9, np.inf, np.inf), (101, 60, 0.7, 1.9, np.inf, np.inf)]
    w = _window(st, [60, 62, 64, 100, 101], rows, ped, 3 * SR)
    x, pp = m2.law_start(w.keys, CPU), m2.per_partial(st, w.keys, CPU)
    with torch.no_grad():
        p, Q = w.place(x, nums).build(nums, x, pp)
        b, noise = w.events(nums, Q, x, m2.pedal_rows(nums, CPU))
    assert w.keyups.tolist() == [0, 2, 4]                                                  # not the one the pedal lands, not an undamped key let go under the pedal
    assert [len(n[0]) for n in noise] == [5, 3, 1, 1]
    assert abs(noise[2][0][0] - 0.502) < 1e-9 and abs(noise[3][0][0] - 1.502) < 1e-9       # down, up, behind the law's 2 ms


@local
def test_noise_gradient_and_soft_pedal(notes):
    nums, st = notes
    rows = [(60, 60, 0.2, 0.5, 0.5, np.inf), (67, 90, 0.4, 0.9, 0.9, np.inf)]
    w = m2.Window(st, [60, 67], *zip(*rows), ([-100.0], [0.0]), 2 * SR, CPU, soft=[0.0, 0.8])
    x, pp, sf = m2.law_start(w.keys, CPU), m2.per_partial(st, w.keys, CPU), m2.soft_start(st, w.keys, CPU)
    from pianonn import spec_gen as sg, spec_loss as sl_
    gr = ev.Grid([sl_.Look("erb")], 2 * SR, CPU)
    op = m2.NoiseOp(gr, gr.floor(sg.floor_var(m2.FLOOR_DB))[gr.base])
    with torch.no_grad():
        p, Q = w.place(x, nums).build(nums, x, pp, sf)
        _, ev1 = w.events(nums, Q, x, None, sf)
        w.q_t = w.q_t * 0
        q0, w.q = w.q, w.q * 0
        p0, _ = w.build(nums, x, pp, sf)
        w.q, w.q_t = q0, torch.as_tensor(q0)
    one = w.r_s[w.row] == 0
    d = (p["kdb"] - p0["kdb"])[:len(one)]
    assert float(d[one].abs().max()) == 0 and float(d[~one][:, 0].median()) < -0.5         # the strike without it unchanged, the soft one lower
    g = torch.Generator().manual_seed(3)
    wt = torch.randn(gr.ntot, generator=g, dtype=torch.float64)
    t, var, kn = ev1[0]
    var = (var * 0 + sg.floor_var(m2.FLOOR_DB) * torch.rand(var.shape, generator=g, dtype=torch.float64) * 30).requires_grad_(True)
    (op.levels([(t, var, kn)]) * wt).sum().backward()
    u = torch.randn(var.shape, generator=g, dtype=torch.float64) * var.detach()
    with torch.no_grad():
        f = lambda e: float((op.levels([(t, var + e * u, kn)]) * wt).sum())
        n = (f(1e-4) - f(-1e-4)) / 2e-4
    assert abs(float((var.grad * u).sum()) / n - 1) < 1e-3



# ---------------------------------------------------------------- the ring

def _ring(st, rows, ped, sec, keys=None):
    from pianonn import spec_loss as sl_
    ks = sorted({r[0] for r in rows})
    w = _window(st, ks, rows, ped, int(sec * SR))
    return w, m2.Ring(w, {k: st[k] for k in (keys or ks)}, ev.Grid([sl_.Look("quarter")], int(sec * SR), CPU))


@local
def test_ring_energy_against_the_equation(notes):
    """The knock's intake: the energy a strike puts in, then the free string's own decay, and the damper's under a lifted key; the pairs': against a fine numerical solution."""
    nums, st = notes
    w, R = _ring(st, [(60, 100, 0.2, 2.0, 2.0, np.inf)], ([-100.0], [0.0]), 3.0, keys=[48, 60, 72, 100])
    x, pp = m2.law_start(w.keys, CPU), m2.per_partial(st, w.keys, CPU)
    n = m2.ring_start(R.npair, R.nkp, len(R.keys), CPU)
    with torch.no_grad():
        p, Q = w.place(x, nums).build(nums, x, pp)
        E = R.energy(n, x, nums, Q, p, parts=("knock",))
        b = int(R.p0[3])                                                                   # key 100's first partial: undamped
        i0 = int(np.ceil((float(w.ont[0]) * SR - R.g0) / m2.RDT))
        D = R.knocks(nums, Q)[0]
        want = math.exp(float(n["kg"] + n["ks"] * R.oct[b])) * float(D[R.fj[b]] * (1 - R.fu[b]) + D[R.fj[b] + 1] * R.fu[b])
        assert abs(float(E[b, i0]) / want - 1) < 1e-9 and float(E[b, :i0].max()) < 1e-200
        assert abs(float(E[b, i0 + 100] / E[b, i0]) / math.exp(-2 * float(R.rate[b])) - 1) < 1e-6
        c = int(R.p0[2])                                                                   # key 72's: its damper down
        assert abs(float(E[c, i0 + 10] / E[c, i0]) / math.exp(-0.1 * float(R.release(nums)[2])) - 1) < 1e-6
        assert float(E[R.p0[1]:R.p0[2]].max()) < 1e-200                                     # the struck key's own strings take no knock
        E = R.energy(n, x, nums, Q, p, parts=("pairs",))
        S = R.powers(p)
        c = R.use
        assert len(c) > 0
        t = np.arange(R.nt)
        for b in torch.unique(R.pb[c])[:6].tolist():
            m = torch.nonzero(R.pb[c] == b)[:, 0]
            g = 1 / (1 + (R.gap[c[m]] / (R.rate[b] / (2 * math.pi))) ** 2)
            src = ((math.exp(float(n["rg"])) * 2 * R.rate[b] * g)[:, None] * S[R.src_l[m]]).sum(0).numpy()
            k = int(R.kof[b])
            d = float(R.release(nums)[k]) if R.keys[k] <= 91 and k != 1 else 2 * float(R.rate[b])
            dt, e, o = m2.RDT / SR, 0.0, []
            for q in src:
                e = e * math.exp(-d * dt) + q * dt
                o.append(e)
            o = np.array(o)
            up = int((2.0 * SR - R.g0) / m2.RDT) - 1
            assert np.allclose(E[b].numpy()[:up], o[:up], rtol=1e-6, atol=1e-30), b


@local
def test_ring_power_of_a_source_and_level_of_a_tone(notes):
    nums, st = notes
    w, R = _ring(st, [(60, 100, 0.2, 2.0, 2.0, np.inf)], ([-100.0], [0.0]), 3.0, keys=[48, 60, 72, 100])
    x, pp = m2.law_start(w.keys, CPU), m2.per_partial(st, w.keys, CPU)
    with torch.no_grad():
        p, Q = w.place(x, nums).build(nums, x, pp)
        S = R.powers(p)
        a = 0                                                                              # the first source, straight from its modes and its curve
        r = int(R.rows[torch.nonzero(R.rows_l == a)[0, 0]])
        tau = R.tg - float(w.ont[0])
        row = int(torch.nonzero(w.row == r)[0, 0])
        g = np.interp(tau, w.U[0, :w.nU[0]], p["kdb"][row, :w.nU[0]].numpy())
        ok = (tau > 0.02) & (tau < 2.6)
        want = (R.e0[r].numpy()[:, None] * np.exp(-2 * R.r0[r].numpy()[:, None] * np.clip(tau, 0, None))).sum(0) * 10 ** (g / 10)
        d = 10 * np.log10(S[a].numpy()[ok] / want[ok])
        assert np.abs(d).max() < 0.2
        # a tone of mean power 1e-6 at a partial reads in the cells as a sinusoid of amplitude sqrt(2e-6)
        E = torch.zeros(len(R.f), R.nt, dtype=torch.float64)
        b = int(R.p0[2])
        E[b] = 1e-6
        L = R.levels(E)
        f = int(np.argmin(np.abs(R.gr.fc - R.f[b])))
        G2 = math.exp(-((R.f[b] - R.gr.fc[f]) / R.gr.sf[f]) ** 2)
        assert abs(float(L[R.gr.base[f] + 3]) / (2e-6 / 4 * G2) - 1) < 1e-9


@local
def test_ring_gradient(notes):
    nums, st = notes
    ped = (np.array([-100.0, 0.1, 1.0, 1.4]), np.array([0.0, 90.0, 70.0, 10.0]))
    w, R = _ring(st, [(60, 100, 0.2, 0.5, 1.4, np.inf), (67, 70, 0.6, 0.8, 1.4, np.inf)], ped, 2.0, keys=[48, 60, 67, 72, 100])
    x, pp = m2.law_start(w.keys, CPU), m2.per_partial(st, w.keys, CPU)
    n = m2.ring_start(R.npair, R.nkp, len(R.keys), CPU, pairs_db=-20.0, knock_db=(10.0, 2.0))
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        p, Q = w.place(x, nums).build(nums, x, pp)
        wt = torch.rand(R.gr.ntot, generator=g, dtype=torch.float64)
    f = lambda n, x: (R.levels(R.energy(n, x, nums, Q, p)) * wt).sum() * 1e6
    for d0, names in ((n, list(n)), (x, ["z", "key"])):
        for q in names:
            u = torch.randn(d0[q].shape, generator=g, dtype=torch.float64)
            y = dict(d0, **{q: d0[q].clone().requires_grad_(True)})
            (f(y, x) if d0 is n else f(n, y)).backward()
            a = float((y[q].grad * u).sum())
            with torch.no_grad():
                hi, lo = (dict(d0, **{q: d0[q] + s * 1e-4 * u}) for s in (1, -1))
                d = float(f(hi, x) - f(lo, x) if d0 is n else f(n, hi) - f(n, lo)) / 2e-4
            assert abs(a) > 0 and abs(a - d) < 1e-4 * abs(d), (q, a, d)


# ---------------------------------------------------------------- a window's cost with every part

@pytest.fixture
def tables(notes):
    """The notes with the music's tables beside them on three keys; the notes as they were after."""
    nums, st = notes
    nums.st = {k: st[k] for k in (76, 88, 100)}
    yield nums
    nums.st = st
    nums.form["resid"] = False
    nums.r = torch.nn.ParameterDict()


@local
def test_the_whole_cost_and_its_gradient(tables):
    """Every number the music moves has a gradient, equal to differences with the plan and the bias held, on a short stretch with the pedal, a soft strike, the ring and the noises in."""
    from pianonn import spec_loss as sl_
    nums = tables
    T = int(0.9 * SR)
    ped = (np.array([-100.0, 0.05, 0.45, 0.5]), np.array([0.0, 90.0, 68.0, 10.0]))
    rows = [(88, 100, 0.1, 0.2, 0.5, 0.4), (88, 60, 0.4, 0.55, 0.55, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)]
    win = m2.Window(nums.st, [88, 100], *zip(*rows), ped, T, CPU, soft=[0.0, 0.6, 0.0])
    gr = ev.Grid([sl_.Look("erb")], T, CPU)
    w = torch.as_tensor((gr.t > 0.06) & (gr.t < 0.8) & (gr.fc[gr.fi] > 100), dtype=torch.float64)
    R = m2.Ring(win, nums.st, gr)
    m = m2.Numbers(nums, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU, pairs_db=0.0, knock_db=(20.0, 0.0)), CPU)
    with torch.no_grad():
        m.ped["body"][:] = -60.0
        m.ped["noise"][:] = 0.0
    g = torch.Generator().manual_seed(1)
    s = m2.Song(win, gr, torch.ones(gr.ntot, dtype=torch.float64), w, nums.st, fused=False).place(m)
    part = {}
    with torch.no_grad():
        E, *_ = s.levels(m, grad=False, parts=part)
        s.A = (E + s.fl) * torch.exp(0.5 * torch.randn(gr.ntot, generator=g, dtype=torch.float64))
    assert all(float((v / s.fl).max()) > 1 for v in part.values()) and torch.isfinite(E).all()
    c, W, b, pl = s.cost(m)
    c.backward()
    m.hold()
    none = [n for n, v in m.t.items() if v.grad is None or not torch.isfinite(v.grad).all()]
    assert none == ['r.s76', 'r.c76', 'r.k76'], none                                       # the key that is only a free string here: its notes' tables have nothing to learn from
    held = (b, pl)
    for n in ("x.z", "x.ham", "pp.dec", "pp.shp", "sf.part", "ped.body", "ped.noise", "ring.rg", "ring.kg", "r.c88", "r.s100", "net.net", "net.rnet"):
        v = m.t[n]
        u = torch.randn(v.shape, generator=g, dtype=torch.float64)
        if n == "r.s100" or n == "r.c88":
            u = u * (v.grad != 0)                                                          # the times and the late knots are held: no gradient there
        a, e, o = float((v.grad * u).sum()), 1e-4, v.detach().clone()
        with torch.no_grad():
            f = []
            for q in (1, -1):
                v.copy_(o + q * e * u)
                f.append(float(s.cost(m, grad=False, held=held)[0]))
            v.copy_(o)
        d = (f[0] - f[1]) / (2 * e)
        assert abs(a) > 0 and abs(a - d) < 5e-3 * abs(d) + 1e-5, (n, a, d)
    c1 = np.mean([float(s.cost(m, q=0.5, seed=i, grad=False)[0]) for i in range(12)])      # a share of the tiles stands for the whole
    assert abs(c1 / float(c) - 1) < 0.25


@local
def test_draws_average_to_the_expected_levels(tables):
    from pianonn import spec_loss as sl_
    nums, T = tables, int(1.2 * SR)
    rows = [(88, 100, 0.1, 0.2, 0.5, 0.4), (88, 60, 0.4, 0.55, 0.55, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)]
    win = m2.Window(nums.st, [88, 100], *zip(*rows), (np.array([-100.0, 0.05, 0.45, 0.5]), np.array([0.0, 90.0, 68.0, 10.0])), T, CPU, soft=[0.0, 0.6, 0.0])
    look = sl_.Look("erb")
    gr, E = ev.Grid([look], T, CPU), sl_.Engine([look], T, CPU)
    w = torch.as_tensor((gr.t > 0.06) & (gr.t < 1.1) & (gr.fc[gr.fi] > 150), dtype=torch.float64)
    R = m2.Ring(win, nums.st, gr)
    m = m2.Numbers(nums, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU, pairs_db=0.0, knock_db=(20.0, 0.0)), CPU)
    with torch.no_grad():
        m.ped["body"][:] = -60.0
        m.ped["noise"][:] = 10.0
    s = m2.Song(win, gr, None, w, nums.st, fused=False).place(m)
    part = {}
    s.levels(m, grad=False, parts=part)
    for only, key, n in ((("strikes", "body"), "strikes", 60), (("noise",), "noise", 60), (("ring",), "ring", 60)):
        X = part[key]
        D = sum(gr.from_engine(E.audio(s.draw(m, np.random.default_rng(i), only=only)[None]))[0].double() for i in range(n)) / n
        q = (w > 0) & (X > 1e-3 * X.max())
        r = 10 * math.log10(float((D / X)[q].mean()))
        print(only, "draws over the expectation %.2f dB (n %d cells)" % (r, int(q.sum())))
        assert abs(r) < 0.35, only


def _small(nums, rows, ped, T, soft=None):
    from pianonn import spec_loss as sl_
    ks = sorted({r[0] for r in rows})
    win = m2.Window(nums.st, ks, *zip(*rows), ped, T, CPU, soft=soft)
    gr = ev.Grid([sl_.Look("erb")], T, CPU)
    R = m2.Ring(win, nums.st, gr)
    return win, gr, R


@local
def test_networks_change_nothing_at_their_start_and_move_with_their_weights(tables):
    T = int(0.9 * SR)
    win, gr, R = _small(tables, [(88, 100, 0.1, 0.2, 0.5, 0.4), (88, 60, 0.4, 0.55, 0.55, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)], (np.array([-100.0, 0.05, 0.45, 0.5]), np.array([0.0, 90.0, 68.0, 10.0])), T)
    n = m2.ring_start(R.npair, R.nkp, 3, CPU, pairs_db=0.0, knock_db=(20.0, 0.0))
    w = torch.ones(gr.ntot, dtype=torch.float64)
    a, b = (m2.Numbers(tables, [76, 88, 100], n, CPU, net=q) for q in (False, True))
    s = m2.Song(win, gr, None, w, tables.st, fused=False)
    with torch.no_grad():
        E0 = s.place(a).levels(a, grad=False)[0]
        E1 = s.place(b).levels(b, grad=False)[0]
        assert float(((E1 - E0).abs() / (E0 + s.fl)).max()) < 1e-9
        assert all(torch.isfinite(q).all() for q in (s.ctx.Xt, s.ctx.Xl, s.ctx.Rt)) and float(s.ctx.Xt.abs().max()) < 5
        b.net["net"][-99:] = 0.2                                                           # its last layer
        assert float(((s.levels(b, grad=False)[0] - E0).abs() / (E0 + s.fl)).max()) > 0.05


@local
def test_networks_never_see_ahead(tables):
    """What happens after 0.6 s (a strike, a pedal move, a key-up) changes no input of a moment before it."""
    T = int(1.0 * SR)
    one = [(88, 100, 0.1, 0.9, 0.9, np.inf), (100, 90, 0.3, 0.95, np.inf, np.inf)]
    two = [(88, 100, 0.1, 0.65, 0.65, 0.7), (100, 90, 0.3, 0.95, np.inf, np.inf), (88, 80, 0.7, 0.8, 0.8, np.inf), (76, 110, 0.62, 0.9, 0.9, np.inf)]
    n = lambda R: m2.ring_start(R.npair, R.nkp, 3, CPU, pairs_db=0.0, knock_db=(20.0, 0.0))
    X = []
    for rows, ped in ((one, ([-100.0, 0.2, 0.4], [0.0, 90.0, 5.0])), (two, ([-100.0, 0.2, 0.4, 0.6], [0.0, 90.0, 5.0, 100.0]))):
        win, gr, R = _small(tables, rows, tuple(np.array(q) for q in ped), T)
        m = m2.Numbers(tables, [76, 88, 100], n(R), CPU)
        s = m2.Song(win, gr, None, torch.ones(gr.ntot, dtype=torch.float64), tables.st, fused=False).place(m)
        o = {}
        for r in range(win.R):
            i = int(win.rs[r])
            for k in range(win.nU[i]):
                t = float(win.ont[i]) + win.U[i, k]
                if t < 0.59:
                    o[int(win.key[i]), round(float(win.on[i]), 3), int(win.rc[r]), round(win.U[i, k], 6)] = torch.cat([s.ctx.Xl[r], s.ctx.Xt[r, k]]).numpy()
        j = int((0.59 * SR - R.g0) / m2.RDT) // m2.RSTEP
        X.append((o, s.ctx.Rt[:, :j].numpy()))
    both = set(X[0][0]) & set(X[1][0])
    assert len(both) > 50 and {q[0] for q in both} == {88, 100}
    assert max(np.abs(X[0][0][q] - X[1][0][q]).max() for q in both) < 1e-9
    assert np.abs(X[0][1] - X[1][1]).max() < 1e-6


def test_start_read_tells_parts_apart_and_leaves_the_absent_at_nothing():
    """Planted sizes over twelve windows of chance readings: two overlapping parts come back each at its own size, a part that is not there is put at nothing; with the model 5 % off in level too."""
    rng = np.random.default_rng(4)
    r = m2.StartRead.__new__(m2.StartRead)
    r.N, r.r = [], []
    n, true = 4000, np.array([2.0, 0.0, 0.5, 0.0])
    unit = np.array([1e-7, 1.0, 1e7, 1.0])                                                 # the parts' units are far apart (a body mode at 0 dB, a ring at unit strength)
    for q in range(12):
        t = rng.random(n)
        U = np.stack([np.exp(-3 * t), np.exp(-3.5 * t) * (rng.random(n) < 0.5), np.exp(-8 * t), rng.random(n) * 0.3]).astype(np.float32)
        E = 1 + 5 * rng.random(n) ** 4
        A = (E + true @ U) * rng.exponential(size=n)
        r.add(torch.as_tensor(U * unit[:, None]), torch.as_tensor(A), torch.as_tensor(E * (1 + 0.05 * rng.standard_normal())), torch.ones(n, dtype=torch.float64))
    x, sd, kept = (q * unit for q in r.solve())
    print(np.round(x, 3), np.round(sd, 3), kept)
    assert kept[1] == 0 and kept[3] == 0
    assert abs(kept[0] / 2 - 1) < 0.2 and abs(x[2] - 0.5) < 3 * sd[2] + 1e-9


@local
def test_start_columns_are_the_parts_own_levels(tables):
    """A column times its size is what the part then adds in the model (the ring by key, a pedal band at a knot, a body mode)."""
    T = int(0.9 * SR)
    win, gr, R = _small(tables, [(88, 100, 0.1, 0.2, 0.5, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)], (np.array([-100.0, 0.05, 0.45, 0.5]), np.array([0.0, 90.0, 68.0, 10.0])), T)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU, pairs_db=0.0, knock_db=(0.0, 0.0)), CPU, net=False)
    s = m2.Song(win, gr, None, torch.ones(gr.ntot, dtype=torch.float64), tables.st, fused=False).place(m)
    r = m2.StartRead([76, 88, 100], tables.M)
    cells = torch.arange(gr.ntot)
    with torch.no_grad():
        U = r.columns(s, m, cells).double()
        x, pp, sf = m.window(win)
        p, Q = win.build(tables, x, pp, sf)
        for part, c in (("pairs", 0), ("knock", 3)):
            L = R.levels(R.energy(m.ring, x, tables, Q, p, parts=(part,)))[cells]
            assert float((U[c:c + 3].sum(0) - L).abs().max()) < 1e-5 * float(L.max())
        b, j, d, M = 14, 5, 1, 9
        m.ped["noise"][d, b, j] = 0.0
        m.ped["body"][d, M] = -20.0
        rows, noise = win.events(tables, Q, x, m.ped, sf)
        c = r.names.index(("noise", d, b, j))
        L = s.noise.levels(noise[2:])[cells] if len(noise) == 4 else s.noise.levels([noise[-1]])[cells]
        assert float((U[c] - L).abs().max()) < 0.02 * float(L.max())
        c = r.names.index(("body", d, M, 0))
        q = {k: v[rows["are"].abs().sum(1) + rows["aim"].abs().sum(1) > 0.01] for k, v in rows.items()}
        hit = torch.isclose(q["f"][:, 0], tables.body()[0][M]) & (q["on"] > 0.4) & ((q["are"][:, 0] ** 2 + q["aim"][:, 0] ** 2 - 0.01).abs() < 1e-6)
        q = {k: v[hit] for k, v in q.items()}
        L = ev.Evaluator(gr, gr.floor(1e-9), N=12).levels(q)[cells]
        k = L > 0.05 * L.max()
        assert int(k.sum()) > 20 and float((10 * torch.log10(U[c][k] * 0.01 / L[k])).abs().median()) < 0.1
        assert abs(float(10 * torch.log10(U[c][k].sum() * 0.01 / L[k].sum()))) < 1.0               # (the few cells on the start itself are up to 7 dB off: the column leaves the click's spread out)


STEPS = int(os.environ.get("FIT_STEPS", 10))      # the longer fit: FIT_STEPS=60


@local
def test_the_fit_brings_planted_changes_back(tables):
    """The training loop on three short made-up windows, the target the model's own draws with key 88 3 dB louder and the contact moved at the pedal's half way: the cost falls, the level and the contact
    come towards the truth, what never sounds stays still."""
    sys.path.insert(0, "scripts")
    import spec_music2 as P
    T = int(0.9 * SR)
    W = [([(88, 100, 0.1, 0.35, 0.35, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)], (np.array([-100.0, 0.05]), np.array([0.0, 62.0]))),
         ([(88, 60, 0.12, 0.3, 0.3, np.inf), (76, 90, 0.2, 0.4, 0.4, np.inf)], (np.array([-100.0, 0.05]), np.array([0.0, 62.0]))),
         ([(88, 80, 0.08, 0.3, 0.3, np.inf), (88, 110, 0.5, 0.7, 0.7, np.inf)], (np.array([-100.0, 0.05]), np.array([0.0, 60.0])))]
    songs, R = [], None
    for rows, ped in W:
        win, gr, R = _small(tables, rows, ped, T)
        keep = (gr.t > 0.06) & (gr.t < 0.84) & (gr.fc[gr.fi] > 100)
        songs.append(m2.Song(win, gr, None, torch.as_tensor(keep, dtype=torch.float64), tables.st, fused=False))
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU), CPU)
    at = {k: v.detach().clone() for k, v in m.t.items()}
    with torch.no_grad():
        m.t["pp.dec"][:] = 0.0
        m.t["r.c88"][:, :, :-1] = 0.3                                                      # 3 dB on every partial's curve
        m.t["x.z"][m2.KNOTS >= 48] -= 1.5
        for s in songs:
            s.place(m)
            E = s.levels(m, grad=False)[0] + s.fl
            s.A = E * torch.exp(0.1 * torch.randn(len(E), generator=torch.Generator().manual_seed(3), dtype=torch.float64))
        true = {k: v.detach().clone() for k, v in m.t.items()}
        # the fit reads the mean level of a chance reading; here the target is the mean itself, so the bias is taken out of it
        for s in songs:
            pt = s.full
            _, out, _ = s.levels(m, grad=False)
            s.A = s.A * torch.exp(s.bias(pt, out))[pt.of]
        for k, v in at.items():
            m.t[k].copy_(v)
    t0 = P.heard(songs, m)
    v = torch.tensor([60.0, 62.0])
    con = lambda: m2.contact(dict(z=m.t["x.z"], tilt=m.t["x.tilt"], key=m.t["x.key"][1:2]), v.numpy(), torch.zeros(1, dtype=torch.long), torch.tensor([1000.0], dtype=torch.float64)).detach().numpy().ravel()
    c0, said = con(), []
    h = P.fit(songs, songs, m, said.append, per=3, q=None, every=STEPS // 2, steps=STEPS, freeze=("net",), sd=dict(table=1.0, step=0.5), lr=3.0)
    t1 = P.heard(songs, m)
    on = t1["key"] == 88
    d = (t1["db"] - t0["db"])[on]
    w_ = t0["w"][on]
    z = {q: x.detach().clone() for q, x in m.t.items()}
    with torch.no_grad():
        m.t["x.z"].copy_(true["x.z"])
    print("\n".join(x[:120] for x in said))
    print(f"key 88's sounding partials, 3 dB planted: {np.average(d, weights=w_):+.2f} dB on average; the contact at 60 and 62: {c0} at the start, {m2.contact(dict(z=z['x.z'], tilt=z['x.tilt'], key=z['x.key'][1:2]), v.numpy(), torch.zeros(1, dtype=torch.long), torch.tensor([1000.0], dtype=torch.float64)).numpy().ravel()}, truth {con()}")
    assert h[-1][2] < 0.6 * h[0][2] and 0.5 < np.average(d, weights=w_) < 4.0


@local
def test_the_starts_read_go_into_their_own_numbers(tables, tmp_path):
    """from_music: a size read for a part comes back as that part 10 dB under it (the columns' own units), the parts read as nothing stay silent."""
    sys.path.insert(0, "scripts")
    import spec_music2 as P
    T = int(0.9 * SR)
    win, gr, R = _small(tables, [(88, 100, 0.1, 0.2, 0.5, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)], (np.array([-100.0, 0.05, 0.45, 0.5]), np.array([0.0, 90.0, 68.0, 10.0])), T)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU, knock_db=(7.0, 0.0)), CPU, net=False)
    s = m2.Song(win, gr, None, torch.ones(gr.ntot, dtype=torch.float64), tables.st, fused=False).place(m)
    r, cells = m2.StartRead([76, 88, 100], tables.M), torch.arange(gr.ntot)
    with torch.no_grad():
        U = r.columns(s, m, cells).double()
        size = np.zeros(len(r.names))
        want = {("pairs", 88): 0.02, ("knock", 76): 3.0, ("noise", 1, 14, 5): 200.0}
        for n, v in want.items():
            size[r.names.index(n)] = v
        np.savez(tmp_path / "s.npz", on=size, names=np.array([str(n) for n in r.names]))
        kk = m.t["ring.kk"][2].clone()
        P.from_music(m, path=str(tmp_path / "s.npz"))
        assert m.t["ring.kk"][2] == kk and float(m.t["ped.body"].max()) == -300                # the undamped string keeps the single notes' number
        m.t["ring.kk"][2] = -200.0
        part = {}
        s.levels(m, grad=False, parts=part)
        sizes = np.where(size[:6] > 0, size[:6] / 10, 1e-6)                                # nothing: 60 dB under unit size
        sizes[5] = 0.0
        ring = U[:6].T @ torch.as_tensor(sizes)
        assert float((part["ring"] - ring).abs().max()) < 1e-5 * float(ring.max())
        assert float(m.t["ped.noise"][1, 14, 5]) == pytest.approx(10 * np.log10(200.0) - 10)


@local
def test_the_plan_in_slices_is_the_plan(tables):
    T = int(0.9 * SR)
    win, gr, R = _small(tables, [(88, 100, 0.1, 0.2, 0.5, 0.4), (88, 60, 0.4, 0.55, 0.55, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)], (np.array([-100.0, 0.05, 0.45, 0.5]), np.array([0.0, 90.0, 68.0, 10.0])), T)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU), CPU, net=False)
    s = m2.Song(win, gr, None, torch.ones(gr.ntot, dtype=torch.float64), tables.st, fused=False).place(m)
    with torch.no_grad():
        p = s.rows(m)[0]
        s.evl.rows = 97
        a, b = s.evl.plan(p), ev.Evaluator.plan(s.evl, p)
    assert a[5] == b[5] and all(torch.equal(x, y) for x, y in zip(a[:5], b[:5]))


@local
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_strikes_in_groups_are_the_strikes(tables, dev):
    """strikes_parts against strikes_out in one piece: the levels, every strike's outputs and the gradient by the curves."""
    from pianonn import spec_cost as sc
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    T = int(0.9 * SR)
    win, gr, R = _small(tables, [(88, 100, 0.1, 0.2, 0.5, 0.4), (88, 60, 0.4, 0.55, 0.55, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)], (np.array([-100.0, 0.05, 0.45, 0.5]), np.array([0.0, 90.0, 68.0, 10.0])), T)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU), CPU, net=False)
    s = m2.Song(win, gr, None, torch.ones(gr.ntot, dtype=torch.float64), tables.st, fused=False).place(m)
    with torch.no_grad():
        p = {k: v.detach().to(dev) for k, v in s.rows(m)[0].items()}
    g = ev.Grid(gr.looks if hasattr(gr, "looks") else [__import__("pianonn.spec_loss", fromlist=["Look"]).Look("erb")], T, torch.device(dev))
    evl = m2.WindowEvaluator(g, g.floor(1e-9), N=12, fused=3 if dev == "cuda" else False)
    pl, out = evl.plan(p), []
    if dev == "cpu":                                                                       # every strike apart is slow there: a third of the filters
        ok = pl[1] % 3 == 0
        pl = tuple(x[ok] for x in pl[:5]) + (pl[5],)
    c = torch.rand(g.ntot, generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(dev)
    for f in (sc.strikes_out, lambda *a: m2.strikes_parts(*a, limit=2e4)):
        q = dict(p, kdb=p["kdb"].clone().requires_grad_(True))
        E, a, b, Z = f(evl, q, pl, True)
        (E.double() * c).sum().backward()
        i = torch.argsort(a * g.ntot + b)
        out.append((E.detach().double(), (a * g.ntot + b)[i], Z[i], q["kdb"].grad))
    x, y = out
    assert float((x[0] - y[0]).abs().max()) < 1e-5 * float(x[0].max())
    assert torch.equal(x[1], y[1]) and float((x[2] - y[2]).abs().max()) < 1e-4 * float(x[2].abs().max())
    assert float((x[3] - y[3]).abs().max()) < 1e-3 * float(x[3].abs().max())


@local
def test_every_cell_in_shares_is_every_cell(tables):
    """Song.whole in many shares of the tiles against levels() and bias() in one piece; and a share's cost (by_tile) against the plan only cut (spec_eval.restrict)."""
    T = int(0.9 * SR)
    win, gr, R = _small(tables, [(88, 100, 0.1, 0.2, 0.5, 0.4), (88, 60, 0.4, 0.55, 0.55, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)], (np.array([-100.0, 0.05, 0.45, 0.5]), np.array([0.0, 90.0, 68.0, 10.0])), T)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU, pairs_db=0.0, knock_db=(20.0, 0.0)), CPU)
    w = torch.as_tensor((gr.fi % 4 == 0) & (gr.t > 0.06), dtype=torch.float64)
    s = m2.Song(win, gr, torch.ones(gr.ntot, dtype=torch.float64), w, tables.st, fused=False).place(m)
    with torch.no_grad():
        E, out, pl = s.levels(m, grad=False)
        b = s.bias(s.full, out)
        E1, b1 = s.whole(m, most=len(out[2]) / 3)
        assert float((E1 - E).abs().max()) < 1e-9 * float(E.max()) and float((b1 - b)[s.full.ok].abs().max()) < 1e-9
        mask, up, tiles = ev.sample_tiles(gr, 0.4, 1)
        pt, got = m2.Patches(gr, w * up), []
        p = s.rows(m)[0]
        full = s.evl.plan(p)
        for f in (ev.restrict, m2.by_tile):
            e, a, c, Z = m2.strikes_parts(s.evl, p, f(full, gr, tiles), False)
            got.append((e, s.bias(pt, (a, c, Z, out[3], out[4]))))
        assert float((got[0][0] - got[1][0]).abs().max()) < 1e-9 * float(E.max()) and float((got[0][1] - got[1][1])[pt.ok].abs().max()) < 1e-9


@local
def test_the_rings_gradient_is_finite_long_before_a_strike(tables):
    """A strike late in a long window whose curve rises fast at its start: its power before it is struck is nothing, and so is its gradient (run back along the curve it overflowed, 2026-12-15)."""
    T = 12 * SR
    win = m2.Window(tables.st, [76, 88, 100], *zip((76, 100, 0.1, 0.4, 0.4, np.inf), (88, 100, 11.0, 11.5, 11.5, np.inf), (100, 90, 11.2, 11.4, np.inf, np.inf)), (np.array([-100.0]), np.array([0.0])), T, CPU)
    gr = ev.Grid([__import__("pianonn.spec_loss", fromlist=["Look"]).Look("coarse")], T, CPU)
    R = m2.Ring(win, tables.st, gr)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU, pairs_db=0.0), CPU, net=False)
    with torch.no_grad():
        for k in (88, 100):
            m.t[f"r.c{k}"][:, :, 0] = -3.0                                                 # 30 dB up over the first ms
    x, pp, sf = m.window(win)
    win.place({q: v.detach() for q, v in x.items()}, tables)
    p, Q = win.build(tables, x, pp, sf)
    R.powers(p).sum().backward()
    assert torch.isfinite(m.t["r.c88"].grad).all() and float(m.t["r.c88"].grad.abs().max()) > 0


@local
def test_a_notes_own_time_moves_only_its_strike(notes):
    """window()'s offsets: zeros change nothing; a moved strike keeps its key-up and its landing, and the string's strike before it ends at the new time."""
    sys.path.insert(0, "scripts")
    import types
    import spec_music2 as P
    nums, st = notes
    c = types.SimpleNamespace(T=P.M.DUR * SR)
    pid, t0 = P.windows("test")[0]
    a, _ = P.window(c, st, pid, t0, CPU)
    b, _ = P.window(c, st, pid, t0, CPU, offset=lambda p, t, k, on: np.zeros(len(on)))
    d, _ = P.window(c, st, pid, t0, CPU, offset=lambda p, t, k, on: np.where(np.arange(len(on)) % 2, 0.004, -0.003))
    for q in ("on", "up", "land", "press"):
        assert np.array_equal(getattr(a, q), getattr(b, q))
    want = np.where(np.arange(a.S) % 2, 0.004, -0.003)
    free = a.up - a.on > 0.01
    assert np.allclose((d.on - a.on)[free], want[free]) and np.array_equal(a.up, d.up) and np.array_equal(a.land, d.land)
    i = np.nonzero(np.isfinite(a.press) & (a.press < P.M.DUR))[0]
    assert len(i) > 10
    for j in i[:50]:
        k = np.nonzero((a.key == a.key[j]) & (np.abs(a.on - a.press[j]) < 1e-6))[0]
        assert len(k) == 0 or abs(d.press[j] - d.on[k[0]]) < 1e-9 or d.press[j] == pytest.approx(d.on[j] + 0.005)


@local
def test_the_sweep_finds_planted_times(tables):
    """Four notes, two of them a chord, the window's strikes given up to 6 ms off: the sweep on the model's own expected level puts them back (the draw's chance is the longer check, scratch/spec_music2/bl/sweep_plant.py)."""
    if not torch.cuda.is_available():
        pytest.skip("slow on the CPU")
    T, dev = int(1.6 * SR), torch.device("cuda")
    from pianonn import spec_loss as sl_
    rows = [(88, 100, 0.20, 0.6, 0.6, np.inf), (76, 60, 0.70, 1.1, 1.1, np.inf), (100, 80, 0.70, 1.0, np.inf, np.inf), (88, 70, 1.15, 1.5, 1.5, np.inf)]
    off = np.array([0.006, -0.005, 0.003, -0.004])
    gr = ev.Grid([sl_.Look("quarter"), sl_.Look("erb")], T, CPU)
    win = [m2.Window(tables.st, [76, 88, 100], *zip(*[(r[0], r[1], r[2] + o, *r[3:]) for r, o in zip(rows, q)]), (np.array([-100.0]), np.array([0.0])), T, CPU) for q in (np.zeros(4), off)]
    R = m2.Ring(win[0], tables.st, gr)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU), CPU, net=False)
    w = torch.as_tensor((gr.t > 0.05) & (gr.t < 1.5) & (gr.fc[gr.fi] > 150), dtype=torch.float64)
    a, b = (m2.Song(q, gr, None, w, tables.st, fused=False).place(m) for q in win)
    with torch.no_grad():
        E, bi = a.whole(m)
        b.A = (E + a.fl) * torch.exp(bi)[a.full.of]                                         # what the cost takes for the model itself
    with torch.no_grad():                                                                  # a strike's level when it is moved, off the table, against the evaluator on the moved strike
        O = m2.Onsets(b, m)
        got = O.level(torch.arange(4), torch.as_tensor(-off))
        E0, E1 = (q.whole(m, bias=False)[0] for q in (a, b))
        mov = O.level(torch.arange(4), torch.zeros(4, dtype=torch.float64))
        one = torch.arange(4)[0:1]
        k = O.cin[one]
        x, y = E0[O.flat[one]][k], (E1[O.flat[one]] - mov[one] + got[one])[k]
        big = x > 1e-3 * x.max()
        print('moved off the table against made anew, dB: largest', float((10 * torch.log10(y / x))[big].abs().max()), 'median', float((10 * torch.log10(y / x))[big].abs().median()))
        assert float((10 * torch.log10(y / x))[big].abs().max()) < 0.3
    d = m2.sweep_times(b, m, sd=0.02, temper=(1, 1))
    print(np.round(1e3 * d, 2), "wanted", -1e3 * off)
    assert np.abs(d + off).max() < 0.0007


@pytest.fixture
def freed(tables):
    """The notes' network as another piano's music moves it; as it was after."""
    was = {n: q.detach().clone() for n, q in tables.named_parameters()}
    yield tables
    tables.free = None
    tables.cache, tables.kcache = {}, {}
    for n, q in tables.named_parameters():
        q.requires_grad_(False)
        if n in was:
            q.copy_(was[n])
    del tables._parameters["gain"], tables._parameters["bfl"]


@local
def test_another_piano_starts_as_it_was_and_every_number_has_its_gradient(freed, monkeypatch):
    """The free network, the gain, the damper's speeds and the tuning: at their start nothing changes; each one's gradient against differences, away from the start."""
    from pianonn import spec_loss as sl_
    nums, T = freed, int(0.9 * SR)
    monkeypatch.setattr(m2, "RING_CENTS", 60.0)
    rows = [(88, 100, 0.1, 0.2, 0.5, 0.4), (88, 60, 0.4, 0.55, 0.55, np.inf), (76, 70, 0.1, 0.22, 0.5, np.inf), (100, 90, 0.15, 0.3, np.inf, np.inf)]
    win = m2.Window(nums.st, [76, 88, 100], *zip(*rows), (np.array([-100.0, 0.05, 0.45, 0.5]), np.array([0.0, 90.0, 68.0, 10.0])), T, CPU)
    gr = ev.Grid([sl_.Look("erb")], T, CPU)
    w = torch.as_tensor((gr.t > 0.06) & (gr.t < 0.8) & (gr.fc[gr.fi] > 100), dtype=torch.float64)
    s = m2.Song(win, gr, torch.ones(gr.ntot, dtype=torch.float64), w, nums.st, fused=False)
    n = m2.ring_start(s.ring.npair, s.ring.nkp, 3, CPU, pairs_db=0.0, knock_db=(20.0, 0.0))
    a = m2.Numbers(nums, [76, 88, 100], n, CPU)
    with torch.no_grad():
        E0 = s.place(a).levels(a, grad=False)[0]
    m = m2.Numbers(nums, [76, 88, 100], n, CPU, another=True)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        E1 = s.place(m).levels(m, grad=False)[0]
        assert float(((E1 - E0).abs() / (E0 + s.fl)).max()) < 1e-9
        assert float(m.prior()) == 0.0
        for q, sd in (("n.gain", 3.0), ("n.ek", 0.02), ("n.curve_w", 0.02), ("n.strike_w", 0.005), ("x.spd", 0.5), ("x.spk", 0.5), ("x.cents", 8.0), ("x.strc", 0.2), ("ring.rdg", 0.5), ("ring.rdk", 0.3)):
            m.t[q].add_(sd * torch.randn(m.t[q].shape, generator=g, dtype=m.t[q].dtype))
        s.place(m)
        E2 = s.levels(m, grad=False)[0]
        s.A = (E2 + s.fl) * torch.exp(0.5 * torch.randn(gr.ntot, generator=g, dtype=torch.float64))
        assert float(((E2 - E0).abs() / (E0 + s.fl)).max()) > 0.1
    c, W, b, pl = s.cost(m)
    c.backward()
    m.hold()
    for q in [k for k in m.t if k.startswith("n.")] + ["x.spd", "x.spk", "x.cents", "x.strc", "ring.rdg", "ring.rdk"]:
        v = m.t[q]
        u = torch.randn(v.shape, generator=g, dtype=torch.float64)
        assert v.grad is not None and torch.isfinite(v.grad).all(), q
        a_, e, o = float((v.grad.double() * u).sum()), {"n.ek": 3e-4, "n.curve_w": 3e-4, "n.strike_w": 3e-5, "n.keyh_w": 1e-3}.get(q, 1e-4), v.detach().clone()
        with torch.no_grad():
            f = []
            for z in (1, -1):
                v.copy_(o + (z * e * u).to(v.dtype))
                f.append(float(s.cost(m, grad=False, held=(b, pl))[0]))
            v.copy_(o)
        d = (f[0] - f[1]) / (2 * e)
        print(f"{q}: gradient {a_:.5g}, differences {d:.5g}")
        assert abs(a_) > 0 and abs(a_ - d) < 2e-2 * abs(d) + 1e-3, (q, a_, d)


@local
def test_tuning_moves_every_line_and_no_damper_lets_it_ring(tables):
    ks = tables.st[76]
    n, B = m2.stretch(ks)
    T = lambda a: torch.as_tensor(a, dtype=torch.float64)
    f = ks.fbar * m2.tuned(T(50.0), T(0.0), T(n), T(B)).numpy()
    assert np.allclose(1200 * np.log2(f / ks.fbar), 50.0)
    q = 1200 * np.log2(m2.tuned(T(0.0), T(0.5), T(n), T(B)).numpy())
    assert abs(q[n == 1]).max() < 1e-9 and (np.diff(q[np.argsort(n)]) >= -1e-9).all() and q.max() > 1
    p = 1200 * np.log2(ks.fbar / (n * ks.fbar[n == 1][0] / math.sqrt(1 + B)) / np.sqrt(1 + B * n ** 2))
    print("inharmonicity", B, "partials off the law, cents: median", np.median(np.abs(p)))
    assert np.median(np.abs(p)) < 5
    w = _window(tables.st, [76], [(76, 80, 0.1, 0.3, 0.3, np.inf)], (np.array([-100.0]), np.array([0.0])), int(1.5 * SR))
    x, pp = m2.law_start([76], CPU), m2.per_partial(tables.st, [76], CPU)
    with torch.no_grad():
        o = []
        for v in (0.0, -9.0):
            x["spd"][:] = v
            r, _ = w.place(x, tables).build(tables, x, pp)
            i = 0
            o.append(np.interp(1.0, r["kt"][i, :r["nk"][i]], r["kdb"][i, :r["nk"][i]]))
    assert o[1] - o[0] > 10                                                                # 0.7 s after the key-up: damped against not


@local
def test_the_tuning_scan_finds_planted_tunings(tables):
    """Three keys sounding together, each planted off its tuning and its stretch: a key's curve alone is least where it was planted."""
    from pianonn import spec_loss as sl_
    T = int(1.6 * SR)
    rows = [(88, 100, 0.20, 0.9, 0.9, np.inf), (76, 60, 0.30, 1.1, 1.1, np.inf), (100, 80, 0.50, 1.0, np.inf, np.inf), (76, 90, 1.15, 1.5, 1.5, np.inf)]
    gr = ev.Grid([sl_.Look("quarter"), sl_.Look("erb")], T, CPU)
    win = m2.Window(tables.st, [76, 88, 100], *zip(*rows), (np.array([-100.0]), np.array([0.0])), T, CPU)
    R = m2.Ring(win, tables.st, gr)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU), CPU, net=False)
    w = torch.as_tensor((gr.t > 0.05) & (gr.t < 1.5) & (gr.fc[gr.fi] > 150), dtype=torch.float64)
    s = m2.Song(win, gr, None, w, tables.st, fused=False).place(m)
    want = torch.tensor([12.0, -8.0, 4.0], dtype=torch.float64)
    with torch.no_grad():
        m.x["cents"].copy_(want)
        E, b = s.whole(m)
        s.A = (E + s.fl) * torch.exp(b)[s.full.of]
        m.x["cents"].zero_()
        g = np.arange(-20, 21, 4.0)
        C = m2.tune_curves(s, m, [(c, 0.0) for c in g], until=9.0, width=1e9)
        C1 = m2.tune_curves(s, m, [(c, 0.0) for c in g])
        assert np.array_equal(C1.argmin(1), C.argmin(1))
        assert float(m.x["cents"].abs().max()) == 0
        print("least at", g[C.argmin(1)], "wanted", want.tolist())
        assert np.array_equal(g[C.argmin(1)], want.numpy())
        a = float(s.cost(m, grad=False)[0])                                                # one key's number is the whole cost's change (the bias held: near it)
        m.x["cents"][0] = 12.0
        d = float(m2.patch_cost(s.full, s.A, s.whole(m)[0] + s.fl, b)) - float(m2.patch_cost(s.full, s.A, (m.x["cents"].zero_(), s.whole(m)[0])[1] + s.fl, s.whole(m)[1]))
        print("key 76 moved to its place: the scan says", C[0, 8], "the whole cost", d)
        assert abs(C[0, 8] - d) < 0.03 * abs(d)


@local
def test_the_joint_scan_puts_planted_tunings_back(tables):
    """Shift and stretch together, the strikes in folds, the levels refitted: keys planted off their place go back to it, and a key that is right stays."""
    from pianonn import spec_loss as sl_
    T = int(4.0 * SR)
    rows = [(k, v, t, t + 0.8, t + 0.8, np.inf) for i, t in enumerate((0.1, 1.0, 1.9, 2.8)) for k, v in ((76, 60 + 10 * i), (88, 100 - 10 * i), (100, 80))]
    rows = [(*r[:5], r[2] + 0.9 if r[2] < 2.7 else np.inf) for r in rows]
    gr = ev.Grid([sl_.Look("quarter"), sl_.Look("erb")], T, CPU)
    win = m2.Window(tables.st, [76, 88, 100], *zip(*rows), (np.array([-100.0]), np.array([0.0])), T, CPU)
    R = m2.Ring(win, tables.st, gr)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU), CPU, net=False)
    w = torch.as_tensor((gr.t > 0.05) & (gr.t < 3.8) & (gr.fc[gr.fi] > 150), dtype=torch.float64)
    s = m2.Song(win, gr, None, w, tables.st, fused=False).place(m)
    with torch.no_grad():
        m.x["cents"].copy_(torch.tensor([13.0, -9.0, 0.0], dtype=torch.float64))
        m.x["strc"].copy_(torch.tensor([0.4, 0.0, 0.0], dtype=torch.float64))
        E, b = s.whole(m)
        s.A = (E + s.fl) * torch.exp(b)[s.full.of]
        m.x["cents"].zero_()
        m.x["strc"].zero_()
        z = np.zeros(3)
        T_ = m2.TuneScan(m, np.arange(-30, 31, 10.0), np.arange(-0.9, 0.91, 0.3).round(2)).add(s)
        o, e = (T_.read((15.0, 0.7), (z, z), refit=q) for q in (6.0, 0.0))
    say = lambda o: {k: (round(q["dc"], 1), round(q["ds"], 2), q["why"], round(q["gain"], 1), round(q["noise"], 1)) for k, q in o.items()}
    print("refitted", say(o), "as they are", say(e))
    for q in (o, e):                                                                        # key 76 is found, levels refitted or not; key 88's four strikes say little (a gain of 5, its noise 24): the right
        assert q[76]["ok"] and abs(q[76]["dc"] - 13) < 3 and abs(q[76]["ds"] - 0.4) < 0.2    # way and within 5 cents, but not clear, so it would be left; key 100, which is right, stays
        assert q[88]["dc"] < 0 and abs(q[88]["dc"] + 9) < 5 and not q[88]["ok"]
        assert abs(q[100]["dc"]) < 2


@local
def test_the_plan_on_the_tiles_is_the_plan_cut_to_them(tables):
    from pianonn import spec_loss as sl_
    T = int(1.2 * SR)
    win = m2.Window(tables.st, [76, 88], *zip((88, 100, 0.1, 0.4, 0.4, np.inf), (76, 60, 0.3, 0.9, 0.9, np.inf), (88, 70, 0.7, 1.0, 1.0, np.inf)), (np.array([-100.0]), np.array([0.0])), T, CPU)
    gr = ev.Grid([sl_.Look("quarter"), sl_.Look("erb")], T, CPU)
    R = m2.Ring(win, tables.st, gr)
    m = m2.Numbers(tables, [76, 88, 100], m2.ring_start(R.npair, R.nkp, 3, CPU), CPU, net=False)
    s = m2.Song(win, gr, None, torch.ones(gr.ntot, dtype=torch.float64), tables.st, fused=False).place(m)
    s.evl.rows = 500
    with torch.no_grad():
        p = s.rows(m)[0]
        tiles = ev.sample_tiles(gr, 0.3, 4)[2]
        a, b = m2.by_tile(s.evl.plan(p), gr, tiles), s.evl.tiled(p, tiles)
    assert a[5] == b[5] and all(torch.equal(x, y) for x, y in zip(a[:5], b[:5]))

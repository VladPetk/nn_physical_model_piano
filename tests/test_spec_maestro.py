"""pianonn/spec_maestro.py: what a recording has beside the piano (CPU)."""
import math
import os
import sys
import types

import numpy as np
import pytest
import torch

from pianonn import spec_cost as sc, spec_eval as ev, spec_gen as sg, spec_loss as sl, spec_maestro as sh, spec_music2 as m2

SR, CPU, F64 = ev.SR, torch.device("cpu"), torch.float64


@pytest.fixture(scope="module")
def grid():
    return ev.Grid([sl.Look(n) for n in ("quarter", "erb", "coarse")], 4 * SR, CPU)


def _h(**kw):
    z = dict(vel=torch.zeros(len(sh.VEL_K), dtype=F64), dec=torch.zeros(len(sh.ROOM_F), dtype=F64), lev=torch.zeros(len(sh.ROOM_F), dtype=F64), fl=torch.zeros(1, len(sh.FL_F), dtype=F64),
             ln=torch.zeros(1, 3, dtype=F64))
    return types.SimpleNamespace(h={**z, **kw}, dev=CPU)


def test_the_velocity_mapping_is_the_identity_at_nothing_and_always_rises():
    v = np.arange(1, 128)
    assert torch.allclose(sh.Numbers.mapped(_h(), v), torch.as_tensor(v, dtype=F64))
    y = sh.Numbers.mapped(_h(vel=torch.tensor([0, 30, -30, 10, 0, -20, 5], dtype=F64)), v)
    inner = (y[1:] < 127) & (y[:-1] > 1)
    assert bool((torch.diff(y)[inner] > 0).all())


def test_the_floor_read_finds_a_white_floor_and_a_line(grid):
    rng = np.random.default_rng(0)
    n, sd, a = 20 * SR, 10 ** (-74 / 20), 10 ** (-70 / 20)
    R = sh.FloorRead([rng.standard_normal(n) * sd + a * np.sin(2 * np.pi * 120.0 * np.arange(n) / SR)])
    white = np.asarray(grid.floor(sd ** 2))[grid.base]
    k = (grid.fc > 60) & (grid.fc < 9000)
    d = 10 * np.log10(R.level(grid)[k] / white[k])
    assert abs(np.median(d)) < 0.3 and np.abs(d).max() < 1.5
    near = [q for q in R.lines if abs(q[0] - 120) < 2]
    assert len(near) == 1 and abs(10 * math.log10(near[0][1] / (a ** 2 / 2))) < 0.5
    assert len(R.lines) <= 2


def test_the_floor_as_sound_has_the_floors_level(grid):
    rng = np.random.default_rng(1)
    f = np.fft.rfftfreq(24000, 1 / SR)
    R = types.SimpleNamespace(f=f, S=1e-9 / (1 + (f / 500) ** 2), lines=[(120.0, 1e-7), (600.0, 1e-9), (1200.0, 1e-9)])
    s = types.SimpleNamespace(win=types.SimpleNamespace(T=20 * SR, file=0))
    y = sh.Song.hiss(s, types.SimpleNamespace(h=_h().h, floors=[R]), rng)
    Q = sh.FloorRead([y])
    k = (f > 40) & (f < 10000)
    assert abs(np.median(10 * np.log10(Q.S[k] / R.S[k]))) < 0.3
    assert abs(10 * math.log10([q[1] for q in Q.lines if abs(q[0] - 120) < 2][0] / 1e-7)) < 0.6


def test_the_tail_as_sound_has_its_level_and_its_decay():
    m = _h(lev=torch.full((len(sh.ROOM_F),), -3.0, dtype=F64))
    e = np.mean([np.add.reduceat(sh.Song.tail(None, m, np.random.default_rng(i)) ** 2, np.arange(0, int(2.6 * SR), SR // 10)[:20]) for i in range(8)], 0)
    f = np.fft.rfftfreq(1 << 17, 1 / SR)
    P = np.mean([np.abs(np.fft.rfft(sh.Song.tail(None, m, np.random.default_rng(i)), 1 << 17)) ** 2 for i in range(8)], 0)
    for a, b in ((200, 400), (800, 1600), (3000, 6000)):                                  # |H|^2: the room over the direct sound
        assert abs(10 * math.log10(P[(f > a) & (f < b)].mean()) + 3) < 0.6
    t60 = -60 / np.polyfit(np.arange(8) * 0.1, 10 * np.log10(e[:8]), 1)[0]
    assert 0.9 < t60 < 1.5                                                                # white: mostly its top octaves (1.15 s)


def test_the_tail_over_cells_is_steady_under_a_steady_sound_and_falls_at_its_rate(grid):
    nf = grid.nf
    E = torch.ones(grid.ntot, dtype=F64)
    rate, lev = torch.full((nf,), 6 * math.log(10) / 1.0, dtype=F64), torch.full((nf,), 0.5, dtype=F64)
    Y = sh.tail_of(grid, E, rate, lev)
    i = int(np.nonzero(grid.hop == 64)[0][0])
    c = slice(int(grid.base[i]), int(grid.base[i] + grid.ncell[i]))
    assert abs(float(Y[c][-1]) - 0.5) < 1e-3
    E[c] = torch.where(torch.arange(int(grid.ncell[i])) * 64 / SR < 1.0, 1.0, 0.0).to(F64)
    y = sh.tail_of(grid, E, rate, lev)[c]
    at = lambda t: float(y[int(t * SR / 64)])
    assert abs(10 * math.log10(at(1.2) / at(1.7)) - 30) < 0.1


def _pt(grid):
    return sc.Patches(grid, torch.ones(grid.ntot, dtype=F64))


def test_a_room_with_nothing_sounding_is_noise_to_the_bias(grid):
    pt, e = _pt(grid), torch.zeros(0, dtype=torch.int64)
    z, one, zero = torch.zeros(0, dtype=torch.complex128), torch.ones(1, dtype=F64), torch.zeros(1, dtype=torch.int64)
    fl = torch.full((grid.ntot,), 1e-9, dtype=F64)
    a = sc.bias(pt, e, e, z, one, zero, 3 * fl)
    b = sc.bias(pt, e, e, z, one, zero, fl, room=(2 * fl, torch.ones_like(fl)))
    k = pt.ok
    assert torch.allclose(a[k], b[k], atol=0.15)                                          # (the gamma's known miss on noise is taken out of the noise's share only)


def test_a_rooms_tail_of_a_steady_tone_stays_where_it_is_drawn(grid):
    """One tone through a random tail: its level is one draw of an exponential for the whole patch: a mean log of -2.5 dB, where white noise of that level averages to less."""
    pt = _pt(grid)
    i = int(np.nonzero(grid.hop == 64)[0][0])
    c = torch.arange(int(grid.base[i]), int(grid.base[i] + grid.ncell[i]))
    ph = ev.TWO_PI * float(grid.fc[i]) * torch.arange(len(c), dtype=F64) * 64 / SR
    Z = torch.polar(torch.full_like(ph, 1e-4), ph)
    room = torch.zeros(grid.ntot, dtype=F64)
    room[c] = 1e-4                                                                         # far over the tone
    b = sc.bias(pt, torch.zeros(len(c), dtype=torch.int64), c, Z, torch.ones(1, dtype=F64), torch.zeros(1, dtype=torch.int64), torch.full((grid.ntot,), 1e-14, dtype=F64),
                room=(room, torch.full((grid.ntot,), 1e9, dtype=F64)))
    assert abs(float(b[pt.of[c[40]]]) * 4.343 + 2.51) < 0.1


def test_a_window_split_in_two_covers_it_once():
    sys.path.insert(0, "scripts")
    import spec_maestro as T
    w = ("p", 60.0, 1.0, 30.0)
    a, b = T.sides(w)
    assert a[2] == 1.0 and a[3] == b[2] and b[3] == 30.0
    s = types.SimpleNamespace(gr=ev.Grid([sl.Look("quarter")], 30 * SR, CPU), dev=CPU, _w={})
    s.cells = types.SimpleNamespace(w=torch.ones(s.gr.ntot, dtype=F64))
    W = [T.Session.weights(s, q[2:])[0] for q in (w, a, b)]
    assert torch.equal(W[0], W[1] + W[2]) and float((W[1] * W[2]).sum()) == 0


NOTES = "runs/spec_gen/d_r7_modes/nums.pt"
local = pytest.mark.skipif(not (os.path.exists(NOTES) and os.path.exists("runs/spec_notes/scaffold74f")), reason="the fitted notes are not here")


@pytest.fixture(scope="module")
def song():
    """Keys 48, 60 and 64 and their neighbours' strings: a short window with a held note, a let-go one and the pedal."""
    sys.path.insert(0, "scripts")
    import spec_gen as S_
    S_.setup_scaffold()
    nums, st, _ = S_.load_any(NOTES, CPU)
    st = {k: st[k] for k in (36, 48, 60, 64, 72)}
    nums.st = st
    T = 2 * SR
    gr = ev.Grid([sl.Look("erb")], T, CPU)
    w = sh.Window(st, [48, 60, 64], [48, 60, 64], [60.0, 70.0, 50.0], [0.1, 0.4, 0.9], [0.35, 1.2, 1.1], [0.35, 1.2, 1.1], [np.inf] * 3, ([-100.0], [0.0]), T, CPU, soft=np.array([0.0, 0.5, 0.0]))
    w.file, w.vel0, w.q0 = 0, np.array([60.0, 70.0, 50.0]), np.array([0.0, 0.5, 0.0])
    fl = np.asarray(gr.floor(sg.floor_var(-74.0)))
    one = torch.ones(gr.ntot, dtype=F64)
    like = dict(evl=m2.WindowEvaluator(gr, fl, N=12, fused=0), noise=m2.NoiseOp(gr, fl[gr.base]), fl0=torch.as_tensor(fl[gr.base], dtype=F64), resp=torch.zeros(gr.nf, 1, dtype=F64),
                w=lambda span: (one, sc.Patches(gr, one)))
    s = sh.Song(w, gr, None, like, (0.0, 2.0))
    R = s.ring
    m = sh.Numbers(nums, sorted(st), m2.ring_start(R.npair, R.nkp, len(R.keys), CPU, pairs_db=-20.0, knock_db=(-20.0, 0.0)), CPU, [types.SimpleNamespace(lines=[(120.0, 0.0)])])
    yield s, m.start()
    sg.set_found(None)
    sg.set_form()


@local
def test_the_free_ring_does_not_reach_a_damped_string(song):
    s, m = song
    m.net, net = {}, m.net
    try:
        s.place(m)
        with torch.no_grad():
            p, Q, noise, x = s.rows(m)
            a = s.ring.energy(m.ring, x, m.nums, Q, p)
            m.ring["kg"] += 3.0
            m.ring["rg"] += 3.0
            m.ring["rdg"] -= 1.0
            b = s.ring.energy(m.ring, x, m.nums, Q, p)
            m.ring["kg"] -= 3.0
            m.ring["rg"] -= 3.0
            m.ring["rdg"] += 1.0
        k = s.ring.kof == 0                                                                # key 36: never struck, the pedal up: damped throughout
        assert float(a[k].max()) > 0 and torch.allclose(a[k], b[k], rtol=1e-9)
        h = s.ring.kof == 2                                                                # key 60, held from 0.4 to 1.2 s while 64 is struck: free
        j = (s.ring.tg > 0.95) & (s.ring.tg < 1.15)
        assert bool((b[h][:, j] > 2 * a[h][:, j]).any())
    finally:
        m.net = net


@local
def test_the_colour_moves_a_level_by_its_dB_and_leaves_the_ring_s_source(song):
    s, m = song
    m.net, net = {}, m.net
    try:
        s.place(m)
        with torch.no_grad():
            out = []
            for g in (0.0, 6.0):
                m.h["gain"][:] = g
                p, Q, noise, x = s.rows(m)
                E = s.ring.energy(m.ring, x, m.nums, Q, p)
                out.append((s.ring.powers(p, raw=True), E, s.hall(m, p, Q, noise, E), s.noise.levels([(t, v, k) for t, v, k in noise])))
            m.h["gain"][:] = 0.0
        assert torch.allclose(out[0][0], out[1][0], rtol=1e-9) and torch.allclose(out[0][1], out[1][1], rtol=1e-9)
        k = out[0][2] > 1e-3 * out[0][2].max()
        assert torch.allclose(out[1][2][k] / out[0][2][k], torch.full_like(out[0][2][k], 10 ** 0.6), rtol=1e-6)
    finally:
        m.net = net


@local
def test_a_moved_velocity_is_what_the_notes_made_there_have(song):
    s, m = song
    m.net, net = {}, m.net
    try:
        s.place(m)
        with torch.no_grad():
            a = s.rows(m)[0]["kdb"].clone()
            m.h["vel"][:] = 2.0                                                            # two units louder everywhere: first order
            b = s.rows(m)[0]["kdb"].clone()
            m.h["vel"][:] = 0.0
        st, n = s.win.st, s.win.ncl[0]
        want = sh.member_levels(st[48])
        c = np.array([np.interp(62.0, sh.VG, want[:, i]) - np.interp(60.0, sh.VG, want[:, i]) for i in range(n)])
        m.nums.begin([(48, 60.0), (48, 62.0)])
        early = s.win.kt <= 0.25
        c += (m.nums.at(48, 62.0)["cdb"] - m.nums.at(48, 60.0)["cdb"]).detach().numpy()[:, :len(early)][:, early].mean(1)
        got = (b - a)[:n, 0].numpy()
        assert np.abs(got - c).max() < 0.5 and np.abs(got - c).mean() < 0.15               # on changes of 0.4 to 1.2 dB: the slope is a secant over 6 units, a bent curve differs
    finally:
        m.net = net


@local
def test_the_piano_s_factors_move_the_damped_strings_ring(song):
    s, m = song
    m.net, net = {}, m.net
    try:
        s.place(m)
        with torch.no_grad():
            p, Q, noise, x = s.rows(m)
            a = s.ring.energy(m.ring, x, m.nums, Q, p)
            m.h["damp"][0] = math.log(2.0)
            b = s.ring.energy(m.ring, x, m.nums, Q, p)
            m.h["damp"][0] = 0.0
            m.h["damp"][1] = math.log(2.0)
            c = s.ring.energy(m.ring, x, m.nums, Q, p)
            m.h["damp"][1] = 0.0
        k = (s.ring.kof == 0)[:, None] & (a.numpy() > 1e-6 * float(a.max()))               # key 36: damped throughout
        assert np.allclose((b / a).numpy()[k], 2.0, rtol=1e-6) and float(c[0].sum()) < float(a[0].sum())
    finally:
        m.net = net


def test_a_save_from_before_a_number_was_added_loads_its_optimizer_by_name():
    sys.path.insert(0, "scripts")
    import spec_maestro as T
    P = lambda *n: {q: torch.nn.Parameter(torch.zeros(2)) for q in n}
    old, new = P("h.gain", "h.vel"), P("h.gain", "h.damp", "h.vel")
    mk = lambda t: torch.optim.Adam([dict(params=[v], lr=0.1, name=k) for k, v in t.items()])
    a = mk(old)
    old["h.gain"].grad, old["h.vel"].grad = torch.ones(2), 3 * torch.ones(2)
    a.step()
    R = types.SimpleNamespace(m=types.SimpleNamespace(t=new, at0={}, h0={"damp": torch.zeros(2)}, sf0={}), S=types.SimpleNamespace(dev=CPU))
    R.optimizer = lambda: setattr(R, "opt", mk(new))
    z = dict(t={k: v.detach() for k, v in old.items()}, at0={}, h0={"gain": torch.zeros(2)}, sf0={}, net0=torch.zeros(1), tunable=None, off={}, law=0, law_f=0, pedal=0, vel=0, train=[], stall_ws=[], step=1, stage=1,
             spent=0, hist=[], reads=[], opt=a.state_dict())
    T.Run.load(R, z)
    assert torch.allclose(R.opt.state[new["h.vel"]]["exp_avg"], torch.full((2,), 0.3)) and new["h.damp"] not in R.opt.state and set(R.m.h0) == {"gain", "damp"}


@local
def test_the_late_cells_are_read_with_their_sign_and_their_pedal(song):
    sys.path.insert(0, "scripts")
    import spec_maestro as T
    s, m = song
    s.place(m)
    had, pv = s.A, s.win.pv
    try:
        for v in (0.0, 127.0):
            s.win.pv = np.full_like(pv, v)                                                 # (the pedal down rings more strings: the model's own level moves with it)
            with torch.no_grad():
                E, _ = s.whole(m)
            s.A = (E + s.fl) * 10 ** -0.3                                                  # the recording 3 dB under what the model expects, with no chance in it
            o, share, tot = T.late_cells(s, m)
            assert all(o[(q, v < 64)][0] == 0 and o[(q, v >= 64)][0] > 0 for q in (1, 2))
            x = o[(2, v >= 64)]
            assert abs(10 * math.log10(x[4] / x[5]) - 3) < 1e-3 and x[0] >= 1 and 0 < x[3] < tot[0]
            assert 2.0 < x[2] / x[1] < 5.5                                                 # the log's, with the bias that the missing chance does not have
    finally:
        s.A, s.win.pv = had, pv


def _cells():
    sys.path.insert(0, "scripts")
    import spec_music2 as P
    had, P.LOOKS = P.LOOKS, ("erb",)
    try:
        return P.Cells(CPU, 2 * SR)
    finally:
        P.LOOKS = had


def _heard(s, m, i):
    """The model once as sound, its floor white at -74 dB as the fixture's."""
    return s.draw(m, np.random.default_rng(i), floor=False) + np.random.default_rng([i, 1]).standard_normal(s.win.T) * math.sqrt(sg.floor_var(-74.0))


def _with_late(m):
    """The numbers with the free late part under the soft pedal (soft_late)."""
    m.sf["late"] = torch.zeros_like(m.sf["part"]).requires_grad_(True)
    m.t["sf.late"] = m.sf["late"]
    m.sf0["sf.late"] = torch.zeros_like(m.sf["part"])


@local
def test_the_soft_pedals_own_late_part_changes_nothing_at_0_and_a_planted_5_dB_comes_back(song):
    s, m = song
    net, m.net = m.net, {}
    with torch.no_grad():
        E0 = s.place(m).whole(m)[0]
    q = s.win.q0
    try:
        _with_late(m)
        with torch.no_grad():
            assert torch.equal(s.place(m).whole(m)[0], E0)                                 # to the bit
            s.win.q0 = np.array([0.0, 1.0, 0.0])                                          # key 60 at full (place() makes q_t of it)
            mine = torch.as_tensor(np.repeat([k == 60 for k in m.keys], [m.nums.st[k].ncl for k in m.keys]))
            at, L = (0.0, 2.5, 5.0, 7.5, 10.0), []
            for v in at:
                m.sf["late"][:] = v * mine
                L.append(s.place(m).whole(m))
            m.sf["late"].zero_()
        E5, b5 = L[2]                                                                      # a recording that lies in every patch where the cost expects 5 dB to lie (a draw on one note of 0.8 s is too coarse; on real
        y = (E5 + s.fl) * torch.exp(b5)[s.full.of] - 0.0                                  # windows: scripts/spec_maestro.late_plant)
        c = [float(m2.patch_cost(s.full, y, E + s.fl, b)) for E, b in L]
        assert int(np.argmin(c)) == 2 and c[2] < 1e-6 * c[0], c
        s.A = y
        m.sf["late"].grad = None
        s.place(m).cost(m)[0].backward()                                                   # (the gradient reaches it)
        assert m.sf["late"].grad is not None and float(m.sf["late"].grad[mine].abs().max()) > 0 and float(m.sf["late"].grad[~mine].abs().max()) == 0
    finally:
        s.win.q0, m.net, s.A = q, net, None
        m.sf.pop("late"), m.t.pop("sf.late"), m.sf0.pop("sf.late", None)


@local
def test_the_loss_note_by_note_finds_the_note_that_is_too_quiet(song):
    sys.path.insert(0, "scripts")
    import spec_maestro as T
    s, m = song
    net, m.net = m.net, {}
    s.S_cells = _cells()
    mine = torch.as_tensor(np.repeat([k == 48 for k in m.keys], [m.nums.st[k].ncl for k in m.keys]))
    real = s.draw
    try:
        s.draw = lambda m_, rng: _heard(types.SimpleNamespace(draw=real, win=s.win), m_, int(rng.integers(1 << 30)))
        out = []
        for d in (0.0, 12.0):                                                              # what is heard has key 48 12 dB louder than the model
            o = 0.0
            for i in range(4):
                with torch.no_grad():
                    q, s.win.q0 = s.win.q0, np.array([1.0, 0.0, 0.0])
                    m.sf["part"][:] = d * mine
                    s.place(m)
                    s.A = s.S_cells.levels(_heard(types.SimpleNamespace(draw=real, win=s.win), m, 100 + i))
                    m.sf["part"][:] = 0.0
                    s.win.q0 = q
                    s.place(m)
                o = o + T.note_cells(s, m, 2)[0]
            out.append(o)
        ex = lambda o, y, k: (o[y, k - 21, :, :, 1].sum() - o[y, k - 21, :, :, 2].sum()) / o[y, k - 21, :, :, 0].sum()
        dB = lambda o, y, k: (o[y, k - 21, :, :, 3].sum() - o[y, k - 21, :, :, 4].sum()) / o[y, k - 21, :, :, 0].sum()
        for y in (0, 1):
            assert out[0][y, 48 - 21, :, :, 5].sum() > 20
            assert ex(out[1], y, 48) > ex(out[0], y, 48) + 0.5 and dB(out[1], y, 48) < dB(out[0], y, 48) - 5, (y, [ex(o, y, 48) for o in out], [dB(o, y, 48) for o in out])
        assert abs(dB(out[0], 1, 48)) < 3
    finally:
        m.net, s.A = net, None
        del s.draw
        with torch.no_grad():
            m.sf["part"][:] = 0.0


def test_the_evened_room():
    """spec_maestro.Even: a partial of two modes 3 Hz apart, the louder one short (key 64's): over many sets of tails the direct sound and the room follow the expected power, where one tail as it falls is dB off."""
    import types
    h = {"dec": torch.zeros(len(sh.ROOM_F), dtype=torch.float64), "lev": torch.full((len(sh.ROOM_F),), -4.0, dtype=torch.float64)}
    m = types.SimpleNamespace(h=h)
    f, rate, a = np.array([332.5, 329.3]), np.array([24.0, 2.6]), np.array([0.5, 0.3 + 0.2j])
    R = {1: [], 16: []}
    for s in range(12):
        r = np.random.default_rng(s)
        T = [sh.Song.tail(None, m, r) for _ in range(16)]
        for n in R:
            e = sh.Even(m, T[:n])
            b, c = e.choose(f, rate, a, 1.0) if n > 1 else (0, 1.0)
            d, H, K = e.fields(f, rate, a, 1.0)
            R[n].append(10 * np.log10(np.abs(d + c * H[b, :10]) ** 2 / (np.abs(d) ** 2 + K[:10])))
    one, evened = np.array(R[1]), np.array(R[16])
    assert one[:, 3:].std() > 3 and evened[:, 3:].std() < 2 and evened.std() < 0.6 * one.std() and abs(evened.mean()) < 0.8


def test_the_note_times_uncertainty_spreads_a_step_as_its_gaussian_and_keeps_the_level(grid):
    """spec_maestro.jitter (2026-12-17): a step on every filter comes out as the normal cdf of sd JITTER along the filter's cells; the sum of a click is kept; sd 0 and filters with long hops
    leave it as it is; on tiles, the cells not made are not read as silent."""
    from scipy.stats import norm
    t = torch.as_tensor(grid.t, dtype=F64)
    sd = 0.002
    E = (t >= 1.0).double()
    Y = sh.jitter(grid, E, sd)
    k = torch.as_tensor(sd * SR / grid.hop[grid.fi] >= 0.25) & (t > 0.1) & (t < 3.9)
    want = torch.as_tensor(norm.cdf((grid.t - 1.0 + 0.5 * grid.hop[grid.fi] / SR) / sd))      # a cell at t holds [t - hop / 2, t + hop / 2) of the step, the sum over a sampled cdf
    assert float((Y - E)[~k & (t > 0.1) & (t < 3.9)].abs().max()) == 0.0
    fine = k & torch.as_tensor(sd * SR / grid.hop[grid.fi] >= 2.0)                             # (with fewer cells to an sd the sampled kernel is coarser than the cdf)
    assert int(fine.sum()) > 100 and float((Y[fine] - want[fine]).abs().max()) < 0.03
    click = torch.zeros_like(t)
    f = int(np.argmin(grid.hop))
    c = int(grid.base[f] + grid.ncell[f] // 2)
    click[c] = 1.0
    assert abs(float(sh.jitter(grid, click, sd).sum()) - 1.0) < 1e-9
    assert torch.equal(sh.jitter(grid, E, 0.0), E)
    have = torch.ones_like(t, dtype=torch.bool)
    have[grid.base[f]:grid.base[f] + 64] = False
    flat = torch.ones_like(t) * (have.double())
    Z = sh.jitter(grid, flat, sd, have)
    assert float((Z[have] - 1.0).abs().max()) < 1e-9


def test_the_neighbours_prior_charges_a_key_by_its_distance_from_its_neighbours():
    """spec_maestro.Numbers.neighbours (2026-12-17): its part of the prior, the old prior on the same numbers taken out: 0 for nothing moved; tables moved alike on every key cost only the pull
    to nothing (far); one key moved alone costs its distance to its neighbours' mean over sn as well; a key's partials that no neighbour has keep the old prior."""
    keys = list(range(21, 31))
    st = 0.3
    def ns(vals, c_extra=0):
        t = {}
        for k in keys:
            v = vals.get(k, 0.0)
            t[f"r.s{k}"] = torch.full((2, 3), v, dtype=F64)
            t[f"r.k{k}"] = torch.full((3,), v, dtype=F64)
            t[f"r.c{k}"] = torch.full((2 + (c_extra if k == 25 else 0), 2, 3), v, dtype=F64)
        return types.SimpleNamespace(t=t, keys=keys, dev=CPU, nums=types.SimpleNamespace(kix={k: i for i, k in enumerate(keys)}))
    S = {"table": st, "n.ek": 0.33}
    f = lambda n, sn=1.0, far=3.0: float(sh.Numbers.neighbours(n, S, sn, far))
    assert f(ns({})) == 0.0
    n_all = sum(6 + 3 + 12 for _ in keys)
    assert abs(f(ns({k: 0.5 for k in keys})) - n_all * 0.25 * (1 / 9 - 1) / st ** 2 / 2) < 1e-9          # alike: the pull to nothing only
    one = f(ns({25: 0.5}))
    nb = 0.5 / 4                                                                           # key 25's neighbours see it in their mean (a quarter); it sees them at 0
    want = 21 * ((0.5 ** 2 + 0.5 ** 2 / 9 - 0.5 ** 2) + 4 * nb ** 2) / st ** 2 / 2
    assert abs(one - want) < 1e-9
    assert abs(f(ns({}, c_extra=2)) - 0.0) < 1e-12
    n = ns({}, c_extra=2)
    n.t["r.c25"][2:] = 0.7                                                                 # partials 3-4 of key 25 alone: the old prior, nothing taken out
    assert abs(f(n)) < 1e-12


@local
def test_the_freed_damper_law_gets_the_gradient_of_a_released_key_only(song):
    """spec_maestro.FREE_LAW (2026-12-17): the damped keys' law tables are numbers of the piano (l.ldb<key>), held at their start by the prior; the expected level's gradient reaches the law of a
    key let go in the window (60, up at 1.2 s) and not of one never struck (36); off, nothing of it is there."""
    s, m = song
    assert not any(q.startswith("l.") for q in m.t)
    m.net, net = {}, m.net
    sh.FREE_LAW = True
    try:
        m.leaves()
        m.start()
        assert "l.ldb60" in m.t
        s.place(m)
        E = s.levels(m, grad=True)[0]
        E.sum().backward()
        g60, g36 = m.t["l.ldb60"].grad, m.t["l.ldb36"].grad
        assert g60 is not None and float(g60.abs().sum()) > 0
        assert g36 is None or float(g36.abs().sum()) == 0
        sd, n60 = sh.SD["l.law"], m.t["l.ldb60"].numel()
        p0 = float(m.prior())
        with torch.no_grad():
            m.t["l.ldb60"] -= 1.0
        assert abs(float(m.prior()) - p0 - n60 / sd ** 2 / 2) < 1e-6 * max(1.0, p0)
        with torch.no_grad():
            m.t["l.ldb60"] += 1.0
    finally:
        sh.FREE_LAW = False
        for q, v in m.nums.p.items():
            if q.startswith("ldb"):
                v.requires_grad_(False)
                v.grad = None
        m.leaves()
        m.start()
        m.net = net


@local
def test_the_ring_s_gap_has_the_tuning_s_gradient_and_its_finite_difference(song):
    """spec_maestro.GAP_GRAD (2026-12-17): the ring's intake with the gap at the present tuning: its gradient by a key's cents and log B equals the finite difference; at the tuning of place()
    it is the old intake; off, the tuning has no gradient through the ring."""
    s, m = song
    m.net, net = {}, m.net
    try:
        s.place(m)
        R = s.ring
        with torch.no_grad():
            p, Q, noise, x = s.rows(m)
            p = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in p.items()}
        base = s.ring.energy(m.ring, {k: (v.detach() if torch.is_tensor(v) else v) for k, v in x.items()}, m.nums, Q, p, parts=("pairs",)).sum()
        sh.GAP_GRAD = True
        same = s.ring.energy(m.ring, {k: (v.detach() if torch.is_tensor(v) else v) for k, v in x.items()}, m.nums, Q, p, parts=("pairs",)).sum()
        assert abs(float(same) / float(base) - 1) < 1e-9
        j = m.keys.index(int(R.keys[R.kof[int(R.pb[R.use[0]])]]))
        for q, h in (("cents", 0.01), ("strc", 1e-4)):
            def f(d):
                xx = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in x.items()}
                v = m.x[q].detach().clone().requires_grad_(d is None)
                if d is not None:
                    v[j] += d
                xx[q + "_all"] = v + (m.h["cents"][0].detach() if q == "cents" else 0.0)
                return s.ring.energy(m.ring, xx, m.nums, Q, p, parts=("pairs",)).sum(), v
            e, v = f(None)
            e.backward()
            fd = (float(f(h)[0]) - float(f(-h)[0])) / (2 * h)
            assert abs(float(v.grad[j]) - fd) <= 1e-4 * abs(fd) + 1e-12 and abs(fd) > 0, (q, float(v.grad[j]), fd)
    finally:
        sh.GAP_GRAD = False
        m.net = net


def test_the_ring_held_at_a_tenth_of_its_sds_charges_a_hundred_times():
    """spec_maestro.RING_HOLD: a ring number moved by d from its start costs d^2 / (f sd)^2 / 2 in all; the ones m2 gave no sd (rg) take RING_SD_MORE's."""
    t = {"ring.rk": torch.zeros(3, dtype=F64), "ring.rg": torch.zeros(1, dtype=F64)}
    n = types.SimpleNamespace(t=t, at0={k: v.clone() for k, v in t.items()})
    corr = lambda: float(sh.Numbers.ring_hold(n, 0.1))
    assert corr() == 0.0
    t["ring.rk"][1] = 0.3
    t["ring.rg"][0] = 0.6
    want = 0.09 / (0.1 * m2.RING_SD["rk"]) ** 2 / 2 - 0.09 / m2.RING_SD["rk"] ** 2 / 2 + 0.36 / (0.1 * sh.RING_SD_MORE["rg"]) ** 2 / 2
    assert abs(corr() - want) < 1e-9


def test_the_law_s_neighbours_prior_is_nothing_unmoved_and_charges_a_key_moved_alone():
    """spec_maestro.Numbers.law_neighbours: laws of unequal shapes (holds, partials) are compared by index; nothing moved costs nothing; one key moved by d (its neighbours not) costs
    d^2 (1/sn^2 + 1/far^2 - 1) / sd^2 / 2 on its entries plus its share in its neighbours' means."""
    shapes = {21: (2, 3, 4), 22: (7, 2, 4), 23: (7, 3, 4)}
    law0 = {f"l.ldb{k}": torch.zeros(*v, dtype=F64) for k, v in shapes.items()}
    t = {k: v.clone() for k, v in law0.items()}
    n = types.SimpleNamespace(t=t, law0=law0)
    S = {"l.law": 3.0}
    assert float(sh.Numbers.law_neighbours(n, S, 1.0, 3.3)) == 0.0
    t["l.ldb23"][:2, :2] = 1.5                                                             # where 21 and 22 both have the entry
    got = float(sh.Numbers.law_neighbours(n, S, 1.0, 3.3))
    d, sd = 1.5, 3.0
    own = 16 * (d ** 2 / sd ** 2 + d ** 2 / (3.3 * sd) ** 2 - d ** 2 / sd ** 2) / 2
    nbs = 2 * 16 * (d / 2) ** 2 / sd ** 2 / 2                                             # keys 21 and 22 see it in their mean of two (23 and the other)
    assert abs(got - own - nbs) < 1e-9, (got, own + nbs)


@local
def test_the_ring_s_pairs_from_the_untuned_strings_and_its_places_from_the_tuned(song):
    """spec_maestro.RING_TUNING "start" (2026-12-17): a key's cents moved leave the pairs and their gaps as the untuned strings have them and move where its partials ring (f, the filters); off,
    the gaps follow the tuning."""
    s, m = song
    R = s.ring
    k = int(R.kof[int(R.pb[0])]) if len(R.pb) else 0
    f0 = np.asarray(R.f0, float)
    moved = f0 * np.where(R.kof == k, 2 ** (3.0 / 1200), 1.0)
    try:
        sh.RING_TUNING = "start"
        R.lines(f0)
        n0, g0, H0 = len(R.pb), R.gap.clone(), R.H.clone()
        R.lines(moved)
        assert len(R.pb) == n0 and torch.equal(R.gap, g0)
        assert np.allclose(R.f[R.kof == k], moved[R.kof == k]) and not torch.allclose(R.H, H0)
        sh.RING_TUNING = None
        R.lines(moved)
        assert len(R.pb) != n0 or not torch.allclose(R.gap, g0)
    finally:
        sh.RING_TUNING = None
        R.lines(f0)


@local
def test_a_held_strings_ring_dies_at_its_own_rate(song):
    """spec_maestro.RING_DECAY "own" (2026-12-17): the free ring's numbers no longer matter, and a held key's ring (key 60, held 0.4-1.2 s; its source key 48 damped at 0.35 s, key 64 not yet
    struck) falls at its partials' own power rate 2 rb once what feeds it has gone; off, rdg moves it."""
    s, m = song
    m.net, net = {}, m.net
    try:
        s.place(m)
        R = s.ring
        with torch.no_grad():
            p, Q, noise, x = s.rows(m)
            E = lambda: R.energy(m.ring, x, m.nums, Q, p, parts=("pairs",))
            sh.RING_DECAY = "own"
            a = E()
            m.ring["rdg"][0] += 1.0
            b = E()
            m.ring["rdg"][0] -= 1.0
            assert torch.equal(a, b)
            k = R.keys.index(60)
            i = np.arange(R.p0[k], R.p0[k + 1])
            t1, t2 = np.searchsorted(R.tg, 0.75), np.searchsorted(R.tg, 0.85)
            e1, e2 = a[i, t1].numpy(), a[i, t2].numpy()
            on = e1 > 1e-6 * e1.max()
            slope = np.log(e2[on] / e1[on]) / (R.tg[t2] - R.tg[t1])
            want = -2 * R.rate[i].numpy()[on]
            assert on.sum() >= 3 and np.median(np.abs(slope / want - 1)) < 0.05, (slope[:5], want[:5])
            sh.RING_DECAY = None
            c = E()
            m.ring["rdg"][0] += 1.0
            d_ = E()
            m.ring["rdg"][0] -= 1.0
            assert not torch.equal(c, d_)
    finally:
        sh.RING_DECAY = None
        m.net = net


@local
def test_with_every_key_untuned_the_ring_s_pairs_from_the_start_change_nothing(song):
    """spec_maestro.RING_TUNING "start" against off with the tuning at 0 for every key (the designer, 2026-12-17): the same pairs, gaps, ring energy and expected level, to rounding."""
    s, m = song
    m.net, net = {}, m.net
    out = {}
    try:
        with torch.no_grad():
            c0, s0 = m.x["cents"].clone(), m.x["strc"].clone()
            m.x["cents"].zero_(); m.x["strc"].zero_()
        for rt in (None, "start"):
            sh.RING_TUNING = rt
            s.place(m)
            R = s.ring
            with torch.no_grad():
                p, Q, noise, x = s.rows(m)
                E = R.energy(m.ring, x, m.nums, Q, p)
                L = s.levels(m, grad=False)[0]
            out[rt] = (R.pb.clone(), R.gap.clone(), E, L)
        a, b = out[None], out["start"]
        assert torch.equal(a[0], b[0]) and torch.allclose(a[1], b[1], rtol=1e-9, atol=1e-12)
        assert torch.allclose(a[2], b[2], rtol=1e-9, atol=1e-300) and torch.allclose(a[3], b[3], rtol=1e-9, atol=1e-300)
    finally:
        sh.RING_TUNING = None
        with torch.no_grad():
            m.x["cents"].copy_(c0); m.x["strc"].copy_(s0)
        s.place(m)
        m.net = net


def test_the_bank_of_fades_on_the_grid_is_the_exact_tail_of_each_fade_added():
    """brief_room.txt 1: the hall's product in frequency with a bank of fades against tail_of summed over the fades, cell by cell on the ring's grid (no filter spread); the energy the room adds is the
    sum of the levels; and the bank's start from one fade keeps that fade's total within half a dB and its energy curve within 1.5 dB over its first 20 dB."""
    old = sh.ROOM_FADES
    try:
        sh.ROOM_FADES = (0.25, 0.5, 1.0, 2.0, 4.0)
        nf, nt = 4, 900
        fc = np.array([150.0, 700.0, 2500.0, 7000.0])
        rng = np.random.default_rng(3)
        bank = torch.as_tensor(rng.uniform(-14, -4, (5, len(sh.ROOM_F))), dtype=F64)
        m = types.SimpleNamespace(h=dict(bank=bank), dev=CPU)
        L = torch.as_tensor(rng.exponential(1.0, (nf, nt)) * (rng.random((nf, nt)) < 0.05), dtype=F64)
        L[:, 400:] = 0
        H = sh.Hall.__new__(sh.Hall)
        H.s = types.SimpleNamespace(gr=types.SimpleNamespace(fc=fc))
        H.g = dict(sd=torch.zeros(nf, dtype=F64))
        H.dry = lambda *a: L
        Y = H.grid(m, None, None, None)
        h = m2.RDT
        gr = types.SimpleNamespace(hop=np.full(nf, h), ncell=np.full(nf, nt), base=np.arange(nf) * nt)
        X = sh.tail_of(gr, L.reshape(-1), *sh.room_fades(m, fc)).reshape(nf, nt)
        k = X > 1e-6 * X.max()
        assert float((Y[k] / X[k] - 1).abs().max()) < 1e-6
        r, lv = sh.room_fades(m, fc)
        assert torch.allclose(H.level(m), lv.sum(0)) and r.shape == (5, nf)
        assert abs(float(X.sum(1)[0] / L.sum(1)[0]) / float(lv.sum(0)[0]) - 1) < 1e-3       # all of the tail is in: the room adds the levels' sum
        lev, dec = np.full(7, -4.0), np.array([-0.23, -0.25, -0.19, -0.09, -0.15, -0.19, 0.17])
        b = sh.bank_start(lev, dec, sh.ROOM_FADES)
        tot = 10 ** (b / 10)
        assert (b >= lev[None] - 20 - 1e-6).all()                                         # no fade under 20 dB below the band's total
        rb = 6 * math.log(10) / np.array(sh.ROOM_FADES)
        for j, f in enumerate(sh.ROOM_F):
            r0 = 6 * math.log(10) / (np.interp(np.log2(f), np.log2(sh.DECAY_F), sh.DECAY_T) * math.exp(dec[j]))
            t = np.arange(0, 20 / 4.343 / r0, 0.01)
            e0, e1 = 10 ** (lev[j] / 10) * r0 * np.exp(-r0 * t), (tot[:, j, None] * rb[:, None] * np.exp(-rb[:, None] * t[None])).sum(0)
            assert np.abs(10 * np.log10(e1 / e0)).max() < 1.5 and abs(10 * np.log10(tot[:, j].sum()) - lev[j]) < 0.5, (f, np.abs(10 * np.log10(e1 / e0)).max())
    finally:
        sh.ROOM_FADES = old

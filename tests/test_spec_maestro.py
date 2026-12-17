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

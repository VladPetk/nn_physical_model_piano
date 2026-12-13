"""Repeat between table velocities (pianonn/spec_model.BETWEEN, OWN_START; 2026-12-12): checked on a table made up here, no recordings needed."""
import numpy as np
import pytest

from pianonn import spec_model as sm


def table(level):
    """A Repeat with only what _at, power, times and _start_of read: velocities, a power per partial (two partials), hammer times (samples)."""
    r = object.__new__(sm.Repeat)
    r.vels = np.array([10.0, 20, 30, 40, 60, 70, 80, 100, 112, 127])
    r.p = np.stack([level(r.vels), 0.5 * level(r.vels)], 1)
    r.hit_ = np.array([264, 384, 418, 156, 22, 22, 17, 14, 14, 14])         # the Bluethner's key 25 (scratch/bl_hit2.py), v50 and v90 left out
    r.gap = 30
    return r


@pytest.fixture(autouse=True)
def restore():
    b, o = sm.BETWEEN, sm.OWN_START
    yield
    sm.BETWEEN, sm.OWN_START = b, o


def test_line_is_the_old_formula():
    r = table(lambda v: np.exp(v / 20))
    sm.BETWEEN = "line"
    for v in (5, 10, 15, 50, 90, 127):
        _, i, w = r._at(v)
        assert np.array_equal(r.power(v), np.exp((1 - w) * np.log(r.p[i]) + w * np.log(r.p[i + 1])))
        h = int(round(max((1 - w) * r.hit_[i] + w * r.hit_[i + 1], 0)))
        assert r.times(v) == (h, h + r.gap)


def test_cubic_keeps_the_table_and_follows_a_bend():
    """At a table velocity the cubic gives the table's value; a level that rises and then stops (as the Bluethner's towards v100) is followed closer than by the line."""
    bend = lambda v: np.exp(4 * np.tanh(np.asarray(v, float) / 60))       # rises and flattens
    r = table(bend)
    sm.BETWEEN = "line"
    line = {v: r.power(v)[0] for v in (50, 90)}
    sm.BETWEEN = "cubic"
    r._cub = {}
    for j, v in enumerate(r.vels):
        assert np.allclose(r.power(v), r.p[j], rtol=1e-12)
        assert r.times(v)[0] == r.hit_[j]
    for v in (50, 90):
        assert abs(np.log(r.power(v)[0] / bend(v))) < abs(np.log(line[v] / bend(v)))


def test_cubic_hammer_across_the_jump():
    """The hammer at v50 between v40 (156 samples) and v60 (22): the cubic in log lands nearer the takes' own (37 samples, 1.5 ms) than the line (89)."""
    r = table(lambda v: np.exp(v / 20))
    sm.BETWEEN = "line"
    h_line = r.times(50)[0]
    sm.BETWEEN = "cubic"
    r._cub = {}
    h_cub = r.times(50)[0]
    assert h_line == 89 and abs(h_cub - 37) < abs(h_line - 37)
    assert 22 <= h_cub <= 156                                                  # monotone: within its neighbours


def test_own_start():
    r = table(lambda v: np.exp(v / 20))
    sm.OWN_START = False
    assert r._start_of(2, 40.0, 3, 3) == 2
    sm.OWN_START = True
    assert r._start_of(2, 40.0, 3, 3) == 3                                     # at a table velocity: its own
    near, i, _ = r._at(50.0)                                                   # between 40 (index 3) and 60 (index 4)
    assert [r._start_of(j, 50.0, near, i) for j in (2, 3, 4, 5)] == [3, 3, 4, 4]

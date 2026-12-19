"""brief_even.txt B6: the keys' levelling (scripts/spec_maestro.py level_solve, pianonn/spec_maestro.py line_w), CPU, small."""
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "scripts"), os.path.join(os.path.dirname(__file__), "..")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


def _line_dev_ref(y):
    """scratch/keys_even/level_solve.py's line_dev, as it is there."""
    d = np.zeros_like(y)
    n = y.shape[-1]
    for i in range(n):
        j = np.array([q for q in range(i - 3, i + 4) if q != i and 0 <= q < n])
        if i < 3:
            j = np.arange(0, 7)[np.arange(0, 7) != i]
        if i > n - 4:
            j = np.arange(n - 7, n)[np.arange(n - 7, n) != i]
        A = np.stack([np.ones(len(j)), j - i], 1)
        co = np.linalg.lstsq(A, np.moveaxis(y[..., j], -1, 0).reshape(len(j), -1), rcond=None)[0]
        d[..., i] = y[..., i] - co[0].reshape(y.shape[:-1])
    return d


def test_line_w_is_the_reference_and_keeps_a_line():
    from pianonn import spec_maestro as sh
    W = sh.line_w(88)
    y = np.random.default_rng(0).normal(0, 3, (3, 3, 88))
    assert np.allclose(y - y @ W.T, _line_dev_ref(y), atol=1e-10)
    line = -20 - 0.17 * np.arange(88)
    assert np.abs(line - W @ line).max() < 1e-10                                          # a straight line over the keys, the ends too, is its own line


def test_level_solve_takes_out_a_planted_key_and_leaves_a_line():
    import spec_maestro as SM
    L = np.zeros((3, 3, 88)) - 30 - 0.2 * np.arange(88)[None, None]
    c, f0, f1 = SM.level_solve(L, sd_kd=2.0)
    assert np.abs(c).max() < 1e-6 and f0 < 1e-12                                          # even keys: nothing to move
    L2 = L.copy()
    L2[..., 40] += 3.0
    c, f0, f1 = SM.level_solve(L2, sd_kd=2.0)
    # most of the bump taken out, the place's prior keeping about a third: the key's nine terms charged once (1 / n_terms), mean 1 / s^2 about 0.52, against 1 / sd^2 = 0.25 -> c about -3 x 0.52 / 0.77
    assert -2.4 < c[40] < -1.6 and f1 < 0.5 * f0
    assert np.abs(np.delete(c, 40)).max() < 0.5                                          # its neighbours move a little (the bump in their lines: +0.33 run)


def test_level_solve_gradient_and_priors():
    import spec_maestro as SM
    rng = np.random.default_rng(3)
    L = rng.normal(-30, 2, (3, 3, 88))
    c1, _, _ = SM.level_solve(L, sd_kd=2.0)
    c2, _, _ = SM.level_solve(L, sd_kd=2.0, sd_kl=2.0)
    assert np.abs(c2).sum() < np.abs(c1).sum()                                            # a prior on the piano's number too: a smaller move
    kd = rng.normal(0, 1, 88)
    c3, _, _ = SM.level_solve(L, kd=kd, kd0=kd, sd_kd=2.0)                                # the move is charged about the place's centre, wherever h.kd is
    assert np.allclose(c3, c1, atol=1e-4)

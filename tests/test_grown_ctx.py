"""The modal piano fitted from music (pianonn/grown_ctx.py; docs/grown_synth.md 15.4): the columns against the
renderer, the closed-form Gram against direct sums, the separability's known answers, and the solver against a
brute-force time-domain solve."""
import numpy as np
import pytest

from pianonn import grown_ctx as gc, grown_fit as gf

SR = gc.SR


def toy_key(f, rate, cluster, seed=0, attack=True):
    rng = np.random.default_rng(seed)
    f, rate, cluster = np.asarray(f, float), np.asarray(rate, float), np.asarray(cluster)
    C0 = {}
    for c in np.unique(cluster):
        m = int(np.sum(cluster == c))
        X = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
        C0[int(c)] = 1e-3 * (X @ X.conj().T / m + 0.3 * np.eye(m))
    gv = {v: {int(c): (v / 64.0) ** 2 for c in C0} for v in (10, 64, 127)}
    prof = np.linspace(30.0, 0.0, len(gf.ATTACK_EDGES) - 1) if attack else None
    m = gf.KeyModel(f, rate, cluster, {64: np.full(len(f), 1e-4)}, C0=C0, gv=gv,
                    attack={10: prof, 127: prof * 2} if attack else None)
    return m


def dense_column(D, s, j):
    """An independent definition of column j (design order) of strike s over the piece."""
    d = D.kd[D.key[s]]
    L = int(D.L[D.off[s] + j])
    tau = np.arange(L, dtype=np.float64)
    lam = d["lam"][j]
    v = np.where(tau < D.te[s], np.exp(lam * tau), np.exp(lam * tau - d["dl"] * (tau - D.er[s])))
    col = np.zeros(D.T, complex)
    n = min(L, D.T - int(D.on[s]))
    col[int(D.on[s]):int(D.on[s]) + n] = v[:n]
    return col


def small_piece(prior="bank", attack=True):
    models = {60: toy_key([261.0, 261.6, 523.5, 785.0], [1.0, 3.0, 2.0, 6.0], [0, 0, 1, 2], seed=1, attack=attack),
              67: toy_key([392.0, 784.2, 785.5], [1.5, 2.5, 4.0], [0, 1, 1], seed=2, attack=attack)}
    damp = {60: 12.0, 67: 15.0}
    notes = np.array([[60, 0.05, 0.4, 70], [67, 0.05, 0.9, 50], [60, 0.6, 1.2, 90], [67, 0.62, 1.0, 30],
                      [60, 1.1, 1.3, 64], [67, 1.4, 1.45, 100]], float)
    ends = notes[:, 2].copy()
    ends[1] = 1.3                                                     # a pedal: sounds past its key-up
    T = int(1.7 * SR)
    D = gc.Design(T, notes, ends, models, damp, R=1e-5, held=[(0.9, 1.05)], attack=attack, prior=prior, ridge=0.05)
    return D, models, damp, notes, ends


def test_synth_matches_modal_render():
    D, models, damp, notes, ends = small_piece()
    rng = np.random.default_rng(3)
    for s in range(D.S):
        k = int(D.key[s])
        A = (rng.normal(size=models[k].K) + 1j * rng.normal(size=models[k].K)) * 0.1
        a = np.zeros(D.N, complex)
        a[D.off[s]:D.off[s + 1]] = A[D.kd[k]["order"]]
        y = D.synth(a)
        ref = gf.modal_render(models[k], A, D.T, int(D.on[s]), end=(ends[s] * SR - D.on[s]) / SR, damp=damp[k])
        # the columns are cut once they have fallen 80 dB: the difference is at most that of the cut tails
        assert np.max(np.abs(y - ref)) < 1e-4 * np.sum(np.abs(A)) + 1e-12


def test_analysis_is_the_adjoint():
    D = small_piece()[0]
    rng = np.random.default_rng(4)
    a = rng.normal(size=D.N) + 1j * rng.normal(size=D.N)
    g = rng.normal(size=D.T)
    lhs = float(np.dot(g, D.synth(a)))
    rhs = float(np.real(np.vdot(D.analyse(g), a)))
    assert abs(lhs - rhs) < 1e-9 * abs(lhs)


def test_pair_gram_against_direct_sums():
    D = small_piece()[0]
    cols = [dense_column(D, s, j) for s in range(D.S) for j in range(D.K[s])]
    X = np.stack(cols, 1)
    w = np.ones(D.T)
    for a, b in D.holes:
        w[a:b] = 0.0
    ref = X.conj().T @ (w[:, None] * X)
    A = {q: np.concatenate([D.cols(s)[q] for s in range(D.S)]) for q in D.cols(0)}
    G = gc.pair_gram(A, A, D.holes)
    assert np.max(np.abs(G - ref)) < 1e-9 * np.max(np.abs(ref))


def test_separability_alone_and_identical():
    m = toy_key([200.0, 200.4, 400.0], [1.0, 2.0, 1.5], [0, 0, 1])
    T = 3 * SR
    one = gc.Design(T, np.array([[60, 0.1, 2.0, 64]]), np.array([2.0]), {60: m}, {60: 10.0}, 1e-5)
    u = gc.separability(one)["u"]
    assert np.allclose(u, 1.0)
    m2 = toy_key([200.0, 200.4, 400.0], [1.0, 2.0, 1.5], [0, 0, 1])
    two = gc.Design(T, np.array([[60, 0.1, 2.0, 64], [61, 0.1, 2.0, 64]]), np.array([2.0, 2.0]), {60: m, 61: m2},
                    {60: 10.0, 61: 10.0}, 1e-5)
    assert np.allclose(gc.separability(two)["u"], 0.0, atol=1e-6)


@pytest.mark.parametrize("rate", [0.5, 2.0, 8.0])
def test_separability_struck_again(rate):
    """One mode struck twice, D samples apart, never damped: u = 1 - |z|^(2 D) for either strike."""
    m = toy_key([300.0], [rate], [0])
    Dn = SR
    T = int((1.0 + 2 * gc.CUT / rate + 2) * SR)
    D = gc.Design(T, np.array([[60, 0.0, 0.1, 64], [60, 1.0, 1.1, 64]]), np.array([np.inf, np.inf]), {60: m}, {}, 1e-5)
    u = gc.separability(D)["u"]
    z2 = np.exp(-2 * rate / SR)
    assert np.allclose(u, 1 - z2 ** Dn, rtol=1e-6, atol=1e-8)


def test_separability_struck_again_several_modes():
    """Three modes struck twice 1 s apart: the closed-form Gram (geometric series) and its Schur complement."""
    f, rate = np.array([300.0, 300.7, 301.5]), np.array([1.0, 2.5, 4.0])
    m = toy_key(f, rate, [0, 0, 0])
    Dn = SR
    T = int((1.0 + 2 * gc.CUT / rate.min() + 2) * SR)
    D = gc.Design(T, np.array([[60, 0.0, 0.1, 64], [60, 1.0, 1.1, 64]]), np.array([np.inf, np.inf]), {60: m}, {}, 1e-5)
    u = gc.separability(D)["u"]
    z = np.exp((-rate + 2j * np.pi * f) / SR)
    G11 = 1.0 / (1.0 - np.conj(z)[:, None] * z[None, :])
    G12 = (np.conj(z) ** Dn)[:, None] * G11                             # strike 2's column k against strike 1's j
    tr = np.real(np.trace(G11))
    ref1 = 1 - np.real(np.trace(G12 @ np.linalg.solve(G11, G12.conj().T))) / tr      # strike 1 against strike 2
    ref2 = 1 - np.real(np.trace(G12.conj().T @ np.linalg.solve(G11, G12))) / tr      # strike 2 against strike 1
    assert np.allclose(u, [ref1, ref2], rtol=1e-5)


@pytest.mark.parametrize("dT", [0.1, 0.3, 1.0, 2.5, 10.0])
def test_separability_two_tones(dT):
    """Two undamped tones d Hz apart over the same T s: u = 1 - (Dirichlet kernel / n)^2."""
    n = SR // 2
    d = dT / (n / SR)
    cols = {"o": np.zeros(2, np.int64), "te": np.full(2, gc.BIG, np.int64), "er": np.full(2, float(gc.BIG)),
            "dl": np.zeros(2), "L": np.full(2, n, np.int64), "lam": 2j * np.pi * np.array([500.0, 500.0 + d]) / SR}
    G = gc.pair_gram(cols, cols)
    u = gc.schur_share(G, [0])
    x = np.pi * d / SR
    k = np.sin(n * x) / (n * np.sin(x))
    assert abs(u - (1 - k ** 2)) < 1e-9


@pytest.mark.parametrize("prior", ["bank", "ridge"])
def test_solver_matches_brute_force(prior):
    D, models, damp, notes, ends = small_piece(prior=prior)
    rng = np.random.default_rng(5)
    A_true = [np.asarray(rng.normal(size=D.K[s]) + 1j * rng.normal(size=D.K[s])) * 0.05 for s in range(D.S)]
    y = D.synth(D.from_bank(A_true)) + rng.normal(0, np.sqrt(D.R), D.T)
    a, info = D.solve(y, tol=1e-12, maxiter=400)
    # brute force: the dense real design, the normal equations
    X = np.stack([dense_column(D, s, j) for s in range(D.S) for j in range(D.K[s])], 1)
    Xr = np.concatenate([X.real, -X.imag], 1)
    Hm = Xr.T @ (D.w[:, None] * Xr)
    for s in range(D.S):
        sl = np.arange(D.off[s], D.off[s + 1])
        Q = np.eye(len(sl)) * 2.0 / D.ridge if prior == "ridge" else D.pinv2(s)
        n = D.N
        Hm[np.ix_(sl, sl)] += Q.real
        Hm[np.ix_(sl, sl + n)] += -Q.imag
        Hm[np.ix_(sl + n, sl)] += Q.imag
        Hm[np.ix_(sl + n, sl + n)] += Q.real
    x = np.linalg.solve(Hm, Xr.T @ (D.w * y))
    ref = x[:D.N] + 1j * x[D.N:]
    assert np.linalg.norm(a - ref) / np.linalg.norm(ref) < 1e-6, info["iters"]


def test_solver_single_strike_close_to_strike_amps():
    """One clean strike: the time-domain posterior mean is near grown_fit.strike_amps (the per-band baseband
    solve, an approximation of the same posterior)."""
    m = toy_key([220.0, 220.5, 440.3, 661.0], [1.0, 3.0, 2.0, 4.0], [0, 0, 1, 2], seed=7, attack=False)
    on, T = int(0.2 * SR), int(3.2 * SR)
    rng = np.random.default_rng(8)
    A = (rng.normal(size=4) + 1j * rng.normal(size=4)) * 0.05
    R = 10 ** -5.4
    y = gf.modal_render(m, A, T, on) + rng.normal(0, np.sqrt(R), T)
    D = gc.Design(T, np.array([[60, on / SR, 3.0, 64]]), np.array([np.inf]), {60: m}, {}, R, attack=False)
    a, _ = D.solve(y, tol=1e-10)
    got = D.to_bank(a)[0]
    ref = gf.strike_amps(m, [gf.Clip(y, on, R, 64)], R=R)[0]
    assert np.max(np.abs(got - A)) < 0.05 * np.max(np.abs(A))
    assert np.max(np.abs(got - ref)) < 0.05 * np.max(np.abs(A))

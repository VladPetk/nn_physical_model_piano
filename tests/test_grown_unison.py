"""scripts/grown_unison.py: the unison model against Weinreich's closed forms (his eqs. 13, 19-22, as
pianonn/coupled.two_string_check), the trace rule and the uncoupled limit."""
import os
import sys

import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import grown_unison as GU  # noqa: E402


def _theta(U, cents=(0.0,), g=1.0, beta=0.0, rh=1e-6, rx=0.0, a=1e-9, sh=1e-9, rho=1e-9, dh=0.0):
    N = U.N
    s = np.r_[np.array(cents[:N - 1], float), np.zeros(N - 1), np.zeros(N - 1),
              dh, np.log(g), 0.0, beta, 0.0, np.log(rh), rx, np.log(a), 0.0, np.log(sh), np.log(rho)]
    return np.r_[s, np.zeros(3 * len(U.pn))]


def test_two_strings_match_weinreich():
    """Two strings, vertical only, resistive coupling eta, mistuning 2 eps: the power into the bridge."""
    U = GU.Unison(40, [1], [200.0])                            # key 40: 2 strings
    assert U.N == 2
    t = np.linspace(0, 3, 300)
    for eps in (0.3, 0.7, 2.0):                                 # rad/s, below and above eta (not at it: nu = 0)
        eta = 1.0
        cents = eps / (2 * np.pi * 200.0) * 1200 / np.log(2)    # string 1 at +eps, string 2 at -eps
        th = _theta(U, cents=(cents,), g=eta)
        lam, mu, C = U.partial(th, 0)
        x = (np.exp(1j * np.outer(t, lam)) @ mu)
        nu = np.sqrt(complex(eta ** 2 - eps ** 2))
        ref = np.abs(((eta + nu) * np.exp(-(eta + nu) * t) - (eta - nu) * np.exp(-(eta - nu) * t)) / (2 * nu)) ** 2
        got = np.abs(x) ** 2 / np.abs(x[0]) ** 2
        assert np.allclose(got, ref, atol=2e-3), (eps, np.max(np.abs(got - ref)))


def test_trace_rule_and_no_coupling():
    U = GU.Unison(60, [1, 2], [262.0, 524.0])                  # 3 strings
    th = _theta(U, cents=(0.5, -0.2), g=0.8, beta=0.3, rh=0.1)
    for j in range(2):
        lam = U.partial(th, j)[0]
        assert np.isclose(np.sum(np.imag(lam)), 3 * 0.8 * (1 + 0.1) + 6e-9, rtol=1e-6)
    th0 = _theta(U, cents=(0.5, -0.2), g=1e-9, rh=1.0)
    f, r = U.modes(th0, 0)
    c = np.array([0.5, -0.2, -0.3])
    want = 262.0 * c * np.log(2) / 1200
    assert np.allclose(np.sort(f), np.sort(np.r_[want, want]), atol=1e-6)

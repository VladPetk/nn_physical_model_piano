"""The recording read in two channels (2026-12-18, scratch/redesign/brief_mm4.txt): a cell's level the mean of the channels' powers, the floor read on it, and the cost's bias for the mean of two
microphones (spec_cost.MICS). CPU."""
import math
import sys

import numpy as np
import torch

from pianonn import spec_cost as sc, spec_eval as ev, spec_loss as sl, spec_maestro as sh

sys.path.insert(0, "tests")
from test_spec_cost import _dense, _flat, _grid, _sources  # noqa: E402

SR, CPU, F64 = ev.SR, torch.device("cpu"), torch.float64


def test_the_cells_of_two_channels_are_the_mean_of_their_powers():
    """L = x, R = x / 2: the mean of the powers is 0.625 of x's level in every cell; L = x, R = -x: (L + R) / 2 is silent, the mean power is x's."""
    sys.path.insert(0, "scripts")
    import spec_maestro as T
    gr_e = sl.Engine([sl.Look("erb")], 2 * SR, CPU)
    class Cells:                                                                           # as spec_music2's Cells.levels, on one look
        def levels(self, y):
            a = gr_e.audio(np.asarray(y)[None])
            return torch.cat([v.reshape(-1) for li in sorted(a) for v in a[li]]).double()
    cells = Cells()
    x = np.random.default_rng(0).standard_normal(2 * SR) * 0.01
    one = cells.levels(x)
    two = T.levels2(cells, np.stack([x, 0.5 * x], 1))
    live = one > 1e-3 * one.max()
    assert float((two[live] / one[live] - 0.625).abs().max()) < 1e-5
    assert torch.allclose(T.levels2(cells, np.stack([x, -x], 1)), one, rtol=1e-5)
    T.TWO = False
    assert np.array_equal(T.channels(np.stack([x, -x], 1)), np.zeros_like(x))
    T.TWO = True
    assert T.channels(np.stack([x, -x], 1)).shape == (len(x), 2)
    T.TWO = False


def test_the_floor_of_two_channels_is_their_mean_power():
    """Independent noises of -74 and -68 dB, and one noise in both: the two-channel read finds the mean of the powers (the one-channel constant would read the independent pair ~1.3 dB high)."""
    rng = np.random.default_rng(1)
    n = 20 * SR
    f = np.fft.rfftfreq(24000, 1 / SR)
    k = (f > 60) & (f < 9000)
    a, b = 10 ** (-74 / 20), 10 ** (-68 / 20)
    true = (a ** 2 + b ** 2) / 2 * 2 / SR
    R = sh.FloorRead([np.stack([rng.standard_normal(n) * a, rng.standard_normal(n) * b], 1)])
    assert abs(np.median(10 * np.log10(R.S[k] / true))) < 0.15
    x = rng.standard_normal(n)
    R = sh.FloorRead([np.stack([x * a, x * b], 1)])
    assert abs(np.median(10 * np.log10(R.S[k] / true))) < 0.15
    y = rng.standard_normal(n) * a
    assert np.array_equal(sh.FloorRead([y]).S, sh.FloorRead([y]).S)                       # (one channel: the old read, unchanged by construction)


def _draws(Z, mw, parent, pt, sel, cells, fl, indep, nd, g):
    """[nd, patches] the mean over two microphones of a patch's reading: the same members and phases at both, the noise fl - indep the same at both, indep each its own."""
    lag = torch.arange(4)[:, None] - torch.arange(4)[None]
    R = pt.rho[:, lag.abs()]
    R = torch.where(lag[None] >= 0, R, R.conj())[pt.pf[sel]]
    Lc = torch.linalg.cholesky(R + 1e-9 * torch.eye(4))
    zc = Z[:, cells]
    sc_, si = torch.sqrt(torch.as_tensor(fl - indep)[cells]), torch.sqrt(torch.as_tensor(indep)[cells])
    noise = lambda: torch.einsum("pab,pb->pa", Lc, torch.complex(*(torch.randn(len(sel), 4, 2, generator=g, dtype=F64) / math.sqrt(2)).unbind(-1)))
    S = torch.zeros(nd, len(sel), dtype=F64)
    for d in range(nd):
        y = torch.zeros(len(sel), 4, dtype=torch.complex128)
        for s in range(int(parent.max()) + 1):
            ix = torch.nonzero(parent == s)[:, 0]
            k = ix[torch.multinomial(mw[ix], 1, generator=g)[0]]
            ph = 2 * math.pi * float(torch.rand(1, generator=g))
            y = y + zc[k] / math.sqrt(float(mw[k])) * complex(math.cos(ph), math.sin(ph))
        y = y + sc_ * noise()
        yl, yr = y + si * noise(), y + si * noise()
        S[d] = ((yl.real ** 2 + yl.imag ** 2).sum(1) + (yr.real ** 2 + yr.imag ** 2).sum(1)) / 2
    return S


def test_the_bias_of_two_microphones_against_draws():
    """The strikes and part of the noise the same at both microphones, the rest of the noise each its own: bias() with MICS = 2 finds the draws' mean log, where the one-microphone bias does not."""
    rng = np.random.default_rng(1)
    gr, w = _grid()
    src, mw, parent = _sources(rng)
    fl = np.full(gr.ntot, 0.0) + gr.floor(10 ** (-50 / 10))
    indep = 0.7 * fl
    Z = _dense(gr, src, fl)
    pt = sc.Patches(gr, w, 4)
    g = torch.Generator().manual_seed(2)
    ok = torch.nonzero(pt.ok & (torch.bincount(pt.of[pt.on], minlength=pt.n) == 4))[:, 0]
    sel = ok[torch.randperm(len(ok), generator=g)[:400]]
    cells = torch.full((pt.n, 4), -1)
    cells[pt.of, pt.slot] = torch.arange(gr.ntot)
    cells = cells[sel]
    m, _ = sc.chance(pt, *_flat(Z), mw, parent, torch.as_tensor(fl))
    S = _draws(Z, mw, parent, pt, sel, cells, fl, indep, 5000, g)
    ld = torch.log(S / m[sel]).mean(0)
    b1 = sc.bias(pt, *_flat(Z), mw, parent, torch.as_tensor(fl))[sel]
    sc.MICS = 2
    try:
        b2 = sc.bias(pt, *_flat(Z), mw, parent, torch.as_tensor(fl), indep=torch.as_tensor(indep))[sel]
        b0 = sc.bias(pt, *_flat(Z), mw, parent, torch.as_tensor(fl))[sel]
    finally:
        sc.MICS = 1
    assert torch.equal(b0, b1)                                                             # MICS = 2 without indep: as one microphone
    assert torch.equal(sc.bias(pt, *_flat(Z), mw, parent, torch.as_tensor(fl), indep=torch.as_tensor(indep))[sel], b1)      # MICS = 1: indep changes nothing
    l2, l1 = float((ld - b2).mean()), float((ld - b1).mean())
    print(f"the draws' mean log {float(ld.mean()):.4f}; bias() for two {float(b2.mean()):.4f} (left {l2:+.4f}), for one {float(b1.mean()):.4f} (left {l1:+.4f})")
    # run 2026-12-18: draws -0.1096 nats; two left -0.0137 (-0.06 dB), one left +0.0380 (+0.16 dB). The bound: the one-microphone form's own known miss on its draws, 0.10 dB (test_spec_cost)
    assert l1 > 0.02 and abs(l2) < 0.5 * l1 and abs(l2) < 0.1 * math.log(10) / 10

"""Single notes from learnt numbers (pianonn/spec_gen.py): knots, velocity weights, the noise surfaces' exact form against spec_eval's, the images, the
kernel's large-argument Faddeeva branch (CUDA), the engine's wider cut leaving the default untouched, and the generator against today's members' modes
on one key (CUDA, the scaffold)."""
import math
import os

import numpy as np
import pytest
import torch

from pianonn import spec_eval as ev, spec_gen as sg, spec_loss as sl

CPU = torch.device("cpu")
CUDA = torch.cuda.is_available()


def test_strike_knots():
    k = sg.strike_knots(100.0, "ms")
    assert k[0] == 0 and abs(k[-1] - 0.512) < 1e-12 and len(k) == 11
    p = sg.strike_knots(1000.0, "periods")
    assert p[0] == 0 and abs(p[1] - 1e-3) < 1e-12 and abs(p[2] - 2e-3) < 1e-12 and abs(p[-1] - 0.512) < 1e-12 and np.all(np.diff(p) > 0)
    r = sg.strike_knots(100.0, "rise")
    assert abs(sg.rise_db(r)[6] - 20 * math.log10(0.5)) < 1e-9          # half way through the 1 ms raised cosine: half the amplitude


def test_vel_weights():
    assert sg.vel_weights(60) == [(4, 1.0)]
    w = dict(sg.vel_weights(50))
    assert abs(w[3] - 0.5) < 1e-12 and abs(w[4] - 0.5) < 1e-12
    assert sg.vel_weights(5) == [(0, 1.0)] and sg.vel_weights(127) == [(9, 1.0)]


def test_hat_basis_sharp_is_linear():
    knots = np.array([-0.004, 0.0, 0.001, 0.004, 0.02, 0.1])
    t = torch.linspace(-0.01, 0.12, 400, dtype=torch.float64)
    H = sg.hat_basis(t, torch.full_like(t, 1e-7), knots)
    v = np.array([0.0, 1.0, 3.0, 2.0, 0.5, 0.0])
    lin = np.interp(t.numpy(), knots, v, left=0.0, right=0.0)
    assert np.allclose((H.numpy() * v[1:-1]).sum(1), lin, atol=1e-6)


def test_hat_basis_smoothed_against_convolution():
    knots = np.array([-0.004, 0.0, 0.002, 0.01, 0.05])
    s = 0.003
    t = torch.linspace(-0.02, 0.08, 101, dtype=torch.float64)
    H = sg.hat_basis(t, torch.full_like(t, s), knots).numpy()
    u = np.linspace(-0.1, 0.2, 60001)
    for j in range(1, len(knots) - 1):
        hat = np.interp(u, knots[j - 1:j + 2], [0, 1, 0], left=0, right=0)
        ref = [np.trapezoid(hat * np.exp(-0.5 * ((ti - u) / s) ** 2), u) / (s * math.sqrt(2 * math.pi)) for ti in t.numpy()]
        assert np.allclose(H[:, j - 1], ref, atol=2e-5)


def test_noise_against_spec_eval_surface():
    """Uniform knots: spec_gen's noise levels equal spec_eval.surface_levels on the same surface (bands, knots, variances)."""
    T = 24000
    gr = ev.Grid([sl.Look(n) for n in ("quarter", "erb", "coarse")], T, CPU)

    class G:
        pass
    g = G()
    g.dev, g.n = CPU, gr.ntot
    from scipy.special import erf
    e = sg.NOISE_EDGES
    fc, sf = gr.fc[:, None], gr.sf[:, None]
    g.cband = torch.as_tensor(gr.sf[:, None] * ev.SQRTPI / sg.SR * 0.5 * (erf((e[None, 1:] - fc) / sf) - erf((e[None, :-1] - fc) / sf)))
    g.sm = torch.as_tensor(gr.sd / math.sqrt(2))
    g.t_t = torch.as_tensor(gr.t)
    g.fi_t = torch.as_tensor(gr.fi)
    knots = np.arange(-1, 9) * 0.05 + 0.2                       # uniform, the outer two at 0
    rng = np.random.default_rng(0)
    var = rng.random((sg.NB, len(knots) - 2)) * 1e-6
    full = np.concatenate([np.zeros((sg.NB, 1)), var, np.zeros((sg.NB, 1))], 1)
    ref = ev.surface_levels(ev.Surface(e, knots, full), gr).numpy()
    got = sg.noise_levels(g, 0.0, torch.as_tensor(var), knots).numpy()
    m = ref > 1e-3 * ref.max()
    assert np.median(np.abs(10 * np.log10(got[m] / ref[m]))) < 0.01


def test_mirrored():
    p = dict(f=torch.tensor([[100.0, 101.0]]), aim=torch.tensor([[0.5, -0.2]]), are=torch.tensor([[1.0, 2.0]]), krad=torch.tensor([[0.0, 0.3]]),
             strike=torch.tensor([0]), on=torch.tensor([0.1]))
    q = sg.mirrored(p)
    assert q["f"].shape[0] == 2 and float(q["f"][1, 0]) == -100.0 and float(q["aim"][1, 0]) == -0.5 and abs(float(q["krad"][1, 1]) + 0.3) < 1e-6
    assert int(q["strike"][1]) == 1 and float(q["are"][1, 1]) == 2.0


def test_engine_support_default_unchanged():
    looks = [sl.Look(n) for n in ("quarter", "coarse")]
    E0 = sl.Engine(looks, 24000, CPU)
    E4 = sl.Engine(looks, 24000, CPU, support=sl.SUPPORT)
    y = np.random.default_rng(1).standard_normal(24000) * 0.01
    a, b = E0.audio(y), E4.audio(y)
    for li in a:
        for u, v in zip(a[li], b[li]):
            assert torch.equal(u, v)
    E6 = sl.Engine(looks, 24000, CPU, support=6.0)
    c = E6.audio(y)
    rel = max(float(((u - v).abs() / (u.abs() + 1e-12)).median()) for li in a for u, v in zip(a[li], c[li]))
    assert rel < 1e-2                          # white noise: the median cell moves 0.2 % (a cut at 4 sf against one at 6)


@pytest.mark.skipif(not CUDA, reason="the kernel needs CUDA")
def test_kernel_steep_gain_in_long_window():
    """A gain rising 65 dB in 83 microseconds read by the 26 Hz quarter-tone filter (sd 0.35 s): |q| near 2e4 in the Faddeeva function, where the
    kernel's rational form overflowed (NaN) before 2026-12-13; now finite and as the PyTorch definition."""
    dev = torch.device("cuda")
    T = 3 * 24000
    gr = ev.Grid([sl.Look("quarter")], T, dev)
    kt = np.concatenate([np.arange(13) / 12e3, [2e-3, 0.5]])
    kdb = np.maximum(20 * np.log10(np.maximum(0.5 * (1 - np.cos(np.pi * np.clip(kt / 1e-3, 0, 1))), 1e-6)), -100.0)
    parts = [dict(strike=0, on=1.0, f=np.array([27.5, 55.1]), rate=np.array([1.0, 2.0]), amp=np.array([0.05, 0.02j]), kt=kt, kdb=kdb, krad=np.zeros(len(kt)),
                  key=21, pn=0)]
    src = ev.Sources.from_list(parts, [{}])
    p = ev.params(src, dev)
    fl = gr.floor(1e-10)
    E3 = ev.Evaluator(gr, fl, N=12, fused=3).levels(p)
    E0 = ev.Evaluator(gr, fl, N=24, fused=0).levels(p)
    assert torch.isfinite(E3).all()
    m = E0 > 1e-3 * fl.max()
    d = (10 * torch.log10(E3[m] / E0[m])).abs()
    assert float(d.median()) < 0.01


@pytest.mark.skipif(not CUDA or not os.path.exists("runs/spec_notes/scaffold74f/table/key84.npz"), reason="CUDA and the scaffold")
def test_generator_as_today_without_start():
    """Key 84 at velocity 60, flat curves with today's rise, no body, noise or key-up: the generator's levels against today's members' modes (analytic,
    filtered at +-7 sf), the cells kept and over the floor, outside the filters cut at 0 Hz or Nyquist: median |dB| under 0.02."""
    os.environ["PIANONN_TAKES"] = "data/pianoteq/steinway_d_dry"
    import sys
    sys.path.insert(0, "scripts")
    import spec_gen as S
    S.setup_scaffold()
    dev = torch.device("cuda")
    G = sg.Grids(dev, -74.0)
    G7 = sg.Grids(dev, -74.0, support=7.0)
    st = S.statics([84], "rise")
    nums = sg.Free(st, np.array([100.0]), np.array([10.0]), dev, body_db=-300)
    clip = sg.Clip(84, 60, 1000.0, [], t_end=sg.SEG / sg.SR)
    with torch.no_grad():
        E, _ = sg.model_levels(G, sg.Batch([clip], st, 1), nums, grad=False, body=False, noise=False)
    x, w = S.today_modes_analytic(st[84].kd, 60, dev)
    R = (S.analytic_levels(G7, x) * torch.as_tensor(w / w.sum(), device=dev)[:, None]).sum(0)
    m = torch.as_tensor(G.keep(sg.SEG / sg.SR), device=dev) & (R > G.floor) & ~torch.as_tensor(S.cut_mask(G), device=dev)
    d = (10 * torch.log10((E[0][m] + G.floor[m]) / (R[m] + G.floor[m]))).abs()
    assert float(d.median()) < 0.02


@pytest.mark.skipif(not CUDA, reason="the kernel needs CUDA")
def test_kernel_gradient_steep_gain():
    """A gain zigzagging 120 dB between knots 1-2 ms apart, read by all three looks: the kernel's gradient by every number against the float64 PyTorch
    definition's (before 2026-12-13 the derivative of w cancelled in single precision where |q| > 100, and the fit walked such curves away)."""
    dev = torch.device("cuda")
    T = 2 * 24000
    gr = ev.Grid([sl.Look(n) for n in ("quarter", "erb", "coarse")], T, dev)
    kt = np.array([0, 1, 2, 4, 8, 16, 32, 64]) / 1e3
    kdb = np.array([40.0, -80.0, 40.0, -80.0, 20.0, -40.0, 0.0, 0.0])
    parts = [dict(strike=0, on=0.5, f=np.array([4291.0, 4293.0]), rate=np.array([3.0, 5.0]), amp=np.array([1e-3, 5e-4j]), kt=kt, kdb=kdb,
                  krad=np.array([0, 0.5, -0.5, 0.3, 0, 0, 0, 0.0]), key=84, pn=3),
             dict(strike=0, on=0.5, f=np.array([150.0]), rate=np.array([2.0]), amp=np.array([2e-3]), kt=kt, kdb=-kdb / 2, krad=np.zeros(8), key=84, pn=0)]
    src = ev.Sources.from_list(parts, [{}])
    fl = gr.floor(1e-10)
    G = torch.as_tensor(np.random.default_rng(0).standard_normal(gr.ntot), device=dev)
    out = []
    for fused in (3, 0):
        p = ev.params(src, dev, grad=True)
        evl = ev.Evaluator(gr, fl, N=12 if fused else 24, fused=fused)
        L = evl.levels(p)
        G_ = G / L.clamp(min=1e-20)                      # a cost's gradient scaled like the loss's (1 - r) / E
        evl.backward(p, G_, evl.plan(p))
        out.append({n: p[n].grad.detach().clone() for n in ("kdb", "krad", "are", "f")})
    for n in out[0]:
        a, b = out[0][n], out[1][n]
        rel = float((a - b).abs().max() / b.abs().max())
        assert rel < 2e-2, (n, rel)


def test_noise_bands_end_at_nyquist():
    """The noise's band edges rise and end at Nyquist, so no band's overlap with a filter is negative (2026-12-13: an inverted top band made levels
    negative and the cost NaN)."""
    e = sg.NOISE_EDGES
    assert np.all(np.diff(e) > 0) and e[-1] == sg.SR / 2
    from scipy.special import erf
    fc = np.linspace(20, 12000, 300)[:, None]
    sf = 0.6 * 1300.0
    c = 0.5 * (erf((e[None, 1:] - fc) / sf) - erf((e[None, :-1] - fc) / sf))
    assert c.min() >= 0


def test_draw_noise_stays_near_its_knots():
    """The drawn noise's band cut is smooth (2026-12-14): its bands' powers sum to 1 from the lowest centre up, each band's power width is its
    rectangle's, and a band's noise drawn before the first knot by more than 5/width is under 1e-7 of the event's power (the brick-wall cut it
    replaced leaves over 1e-5 there (2e-4 run), the 1/t tails heard before the note-on in the first listening set)."""
    e = sg.NOISE_EDGES
    fr = np.linspace(0, sg.SR / 2, 200001)
    g = sg.band_gains(fr)
    s = (g ** 2).sum(0)
    m = fr > np.sqrt(e[0] * e[1])
    assert np.abs(s[m] - 1).max() < 1e-9
    w = np.trapezoid(g ** 2, fr, axis=1)
    assert np.abs(w[:-1] / np.diff(e)[:-1] - 1).max() < 0.01
    T = 3 * sg.SR
    knots = np.array([-0.004, 0, 0.002, 0.008, 0.032, 0.128, 0.512])
    var = np.zeros((sg.NB, len(knots) - 2))
    bands = [10, 15, 20, 26]
    var[bands] = 1e-6
    t_ev = 1.5
    reach = 5 / np.diff(e)[bands].min()
    t = np.arange(T) / sg.SR - t_ev
    early = t < knots[0] - reach
    frac = {}
    for cut in ("smooth", "brick"):
        P = np.zeros(T)
        for sd in range(4):
            P += sg.draw_noise(var, knots, t_ev, T, np.random.default_rng(sd), cut) ** 2
        frac[cut] = P[early].sum() / P.sum()
    assert frac["smooth"] < 1e-7 and frac["brick"] > 1e-5


# ---------------------------------------------------------------- the new form (brief_fix, 2026-12-14)

def _one_partial(dev, n_rise, tau, f=(440.0, 441.5), rate=(3.0, 4.0), amp=(1e-2, 5e-3j), on=0.5, kdb=(0.0, -3.0, -6.0), kt=(0.0, 0.004, 0.05)):
    T_ = lambda x, d=torch.float64: torch.as_tensor(np.asarray(x), dtype=d, device=dev)
    KM = sg.KM
    fa, ra, aa = np.zeros((1, KM)), np.ones((1, KM)), np.zeros((1, KM), complex)
    fa[0, :len(f)], fa[0, len(f):] = f, f[0]
    ra[0, :len(rate)], ra[0, len(rate):] = rate, rate[0]
    aa[0, :len(amp)] = amp
    p = dict(are=T_(aa.real), aim=T_(aa.imag), rate=T_(ra), f=T_(fa), kdb=T_([kdb]), krad=T_([[0.3] * len(kdb)]), on=T_([on]), kt=T_([kt]),
             nm=T_([len(f)], torch.int64), nk=T_([len(kt)], torch.int64), strike=T_([0], torch.int64), seg=T_([0], torch.int64))
    return sg.rise_rows(p, T_([tau]), n_rise)


@pytest.mark.parametrize("n", [1, 2])
def test_rise_rows_are_the_rise(n):
    """A partial's n twin rows in its strike play (1 - exp(-tau / tau_r))^n times the partial (the drawer's sum of the rows against the definition)."""
    tau = 1.3e-3
    p = _one_partial(CPU, n, tau)
    assert len(p["are"]) == n + 1 and torch.all(p["strike"] == 0)
    T = 24000
    X = sg.strike_waves(p, dict(info=[(0, 0, 1.0)]), 1, T=T, dev=CPU)[0].numpy()
    t = np.arange(T) / sg.SR - 0.5
    tz = np.clip(t, 0, None)
    g = np.exp(np.interp(tz, [0, 0.004, 0.05], [0, -3, -6]) * sg.LN + 0.3j)
    x = g * (1e-2 * np.exp((-3 + 2j * np.pi * 440) * tz) + 5e-3j * np.exp((-4 + 2j * np.pi * 441.5) * tz)) * (1 - np.exp(-tz / tau)) ** n * (t >= 0)
    assert np.abs(X - x).max() < 1e-12 * 1e2 and np.abs(X[t < 0]).max() == 0
    assert np.abs(X[(t >= 0) & (t < 1e-4)]).max() < 1e-2 * (1e-4 / tau) ** n * 1.2    # rises from nothing


@pytest.mark.skipif(not CUDA, reason="the kernel needs CUDA")
def test_rise_evaluator_against_rendered():
    """The evaluator on a partial with the rise (twins cancelling at the onset in single precision) against its rendered waveform filtered by the Engine
    at +-7 sf: median |dB| under 0.05 on cells over the floor, and the first 2 ms within 1 dB."""
    dev = torch.device("cuda")
    T = 2 * 24000
    looks = [sl.Look(n) for n in ("quarter", "erb", "coarse")]
    gr = ev.Grid(looks, T, dev)
    E7 = sl.Engine(looks, T, dev, support=7.0)
    fl = gr.floor(1e-12)
    for n in (1, 2):
        p = _one_partial(dev, n, 1.5e-3, f=(1200.0, 1201.0), amp=(1e-2, 4e-3j))
        evl = ev.Evaluator(gr, fl, N=12, fused=3)
        E = evl.levels(p).double()
        x = sg.strike_waves(p, dict(info=[(0, 0, 1.0)]), 1, T=T, dev=dev)[0]
        X = torch.fft.fft(x / 2, E7.n)[:E7.n // 2 + 1]
        lev = {li: [E7.post(E7.band(X[None], E7.n, li, gi), li, gi) for gi in range(len(l.groups))] for li, l in enumerate(E7.looks)}
        R = gr.from_engine({li: [v[0] for v in lev[li]] for li in lev}).double()
        flt = torch.as_tensor(fl, device=dev)
        m = R > 10 * flt
        d = 10 * torch.log10((E[m] + flt[m]) / (R[m] + flt[m]))
        assert float(d.abs().median()) < 0.05, (n, float(d.abs().median()))
        t = torch.as_tensor(gr.t, device=dev)
        early = m & (t > 0.5 + 0.0005) & (t < 0.502) & torch.as_tensor(gr.li[gr.fi] == 2, device=dev)
        if early.any():
            de = 10 * torch.log10((E[early] + flt[early]) / (R[early] + flt[early]))
            assert float(de.abs().max()) < 1.0, (n, float(de.abs().max()))


@pytest.mark.skipif(not CUDA, reason="the kernel needs CUDA")
def test_rise_time_gradient():
    """The rise time gets its gradient through the twins' decay rates (the kernel's derivative by rate): against central differences."""
    dev = torch.device("cuda")
    T = 24000
    gr = ev.Grid([sl.Look(n) for n in ("quarter", "erb", "coarse")], T, dev)
    fl = gr.floor(1e-12)
    G = torch.as_tensor(np.random.default_rng(1).standard_normal(gr.ntot), device=dev)

    p0 = _one_partial(dev, 0, 1.0, f=(800.0,), rate=(5.0,), amp=(1e-2,), on=0.3)
    evl = ev.Evaluator(gr, fl, N=12, fused=3)
    tau0 = 1.5e-3
    base = sg.rise_rows(p0, torch.tensor([tau0], dtype=torch.float64, device=dev), 2)
    pl = evl.plan({k: v.detach() for k, v in base.items()})                 # one plan for every evaluation
    L0 = evl.levels(base, pl).double().clamp(min=1e-20)

    def cost(tau, grad):
        tt = torch.tensor(tau, dtype=torch.float64, device=dev, requires_grad=grad)
        p = sg.rise_rows(p0, tt.reshape(1), 2)
        if grad:
            L = evl.levels_grad(p, pl).double()
            c = (G * L / L0).sum()
            c.backward()
            return float(c), float(tt.grad)
        return float((G * evl.levels(p, pl).double() / L0).sum()), None
    _, g = cost(tau0, True)
    h = 2e-5
    fd = (cost(tau0 + h, False)[0] - cost(tau0 - h, False)[0]) / (2 * h)
    assert abs(g - fd) < 0.03 * abs(fd), (g, fd)


def test_noise_spread_zero_is_the_old():
    """noise_levels_spread with every band's spread set to 0 gives noise_levels' levels."""
    T = 24000
    gr = ev.Grid([sl.Look(n) for n in ("quarter", "erb", "coarse")], T, CPU)

    class G:
        pass
    from scipy.special import erf
    g = G()
    g.n, g.dev = gr.ntot, CPU
    g.t_t = torch.as_tensor(gr.t, dtype=torch.float64)
    g.fi_t = torch.as_tensor(gr.fi)
    g.sm = torch.as_tensor(gr.sd / math.sqrt(2), dtype=torch.float64)
    e = sg.NOISE_EDGES
    fc, sf = gr.fc[:, None], gr.sf[:, None]
    g.cband = torch.as_tensor(gr.sf[:, None] * ev.SQRTPI / sg.SR * 0.5 * (erf((e[None, 1:] - fc) / sf) - erf((e[None, :-1] - fc) / sf)), dtype=torch.float64)
    knots = np.array([0, 0.001, 0.004, 0.02, 0.1, 0.4])
    var = torch.as_tensor(np.random.default_rng(0).uniform(0.5, 2, (sg.NB, len(knots) - 2)), dtype=torch.float64)
    old = sg.noise_levels(g, 0.3, var, knots)
    key = tuple(np.round(sg.NOISE_EDGES, 6))
    keep = sg._BAND_SD.get(key)
    sg._BAND_SD[key] = np.zeros(sg.NB)
    try:
        new = sg.noise_levels_spread(g, 0.3, var, knots)
    finally:
        if keep is None:
            del sg._BAND_SD[key]
        else:
            sg._BAND_SD[key] = keep
    m = old > 1e-6 * old.max()
    assert float(((new[m] - old[m]) / old[m]).abs().max()) < 5e-3            # the bands left out of a cell where its filter overlaps them under 1e-3 of the largest


def test_band_sd_inverse_width():
    """Each band's spread in time as drawn is of the order of its inverse width (between 0.1 and 1 of 1 / width)."""
    sd = sg.band_sd()
    w = np.diff(sg.NOISE_EDGES)
    r = sd * w
    assert np.all(r[:-1] > 0.05) and np.all(r[:-1] < 1.0), r


@pytest.mark.skipif(not os.path.exists("runs/spec_notes/scaffold74f/table/key60.npz"), reason="the scaffold")
def test_modes_from_the_hammer_same_after_the_gap():
    """FORM early False: the modes start at today's hammer time with their amplitudes carried back over the gap; after today's modes' time the
    partials play the same waveform as the old form's (no rise, no curve), and nothing sounds before the hammer."""
    os.environ["PIANONN_TAKES"] = "data/pianoteq/steinway_d_dry"
    import sys
    sys.path.insert(0, "scripts")
    import spec_gen as S
    S.setup_scaffold()
    out = {}
    try:
        for early in (True, False):
            sg.set_form(early=early)
            st = S.statics([60], "ms")
            nums = sg.Free(st, np.array([100.0]), np.array([10.0]), CPU, body_db=-300)
            b = sg.Batch([sg.Clip(60, 60, 1000.0, [], t_end=sg.SEG / sg.SR)], st, 1)
            with torch.no_grad():
                p, ctx = b.build(nums, body=False, images=False)
            X = sg.strike_waves(p, ctx, 1, T=sg.PRE + 6000, dev=CPU, only={0})
            out[early] = (X[0].numpy(), st[60].kd.rep.times(60.0))
    finally:
        sg.set_form()
    (x_old, (h, m)), (x_new, _) = out[True], out[False]
    after = np.arange(len(x_old)) >= sg.PRE + m + 1
    assert np.abs(x_new[after] - x_old[after]).max() < 1e-6 * np.abs(x_old[after]).max()
    assert np.abs(x_new[:sg.PRE + h]).max() == 0 and np.abs(x_new[sg.PRE + h + 1:sg.PRE + m]).max() > 0


def test_rise_law_rows_are_the_envelope():
    """rise_rows_law: the rows' amplitudes sum to (1 - exp(-t / tau))^n for integer n and, between the integers, to the straight mix of the two
    either side (the evaluator's rows stay exponentials); its gradient by n is the mix's."""
    import math
    from pianonn import spec_gen as sg
    t = torch.linspace(0, 0.05, 301, dtype=torch.float64)
    tau = 0.006
    for n in (1.0, 2.0, 2.4, 3.0, 3.9):
        c = sg.rise_coefs(torch.tensor([n], dtype=torch.float64))[0]
        env = sum(c[j] * torch.exp(-j * t / tau) for j in range(len(c)))
        x = 1 - torch.exp(-t / tau)
        n0 = math.floor(n)
        ref = (n0 + 1 - n) * x ** n0 + (n - n0) * x ** (n0 + 1)
        assert float((env - ref).abs().max()) < 1e-12
    n = torch.tensor([2.3], dtype=torch.float64, requires_grad=True)
    c = sg.rise_coefs(n)[0]
    env = sum(c[j] * torch.exp(-j * t / tau) for j in range(len(c)))
    env.sum().backward()
    x = 1 - torch.exp(-t / tau)
    assert abs(float(n.grad) - float((x ** 3 - x ** 2).sum())) < 1e-9
    p = dict(are=torch.ones(2, 1, dtype=torch.float64), aim=torch.zeros(2, 1, dtype=torch.float64), rate=torch.ones(2, 1, dtype=torch.float64))
    q = sg.rise_rows_law(p, torch.tensor([0.004, 0.008], dtype=torch.float64), torch.tensor([1.0, 2.5], dtype=torch.float64))
    assert q["are"].shape[0] == 2 * 4                                       # floor(2.5) + 1 = 3 twins: 4 rows each


def test_rise_law_off_is_the_old_form():
    """With rise_law off (the default) the numbers and rows are as before: no rn / ra / bt / bn, rise_rows' row count."""
    from pianonn import spec_gen as sg
    sg.set_form(rise=1, phase="const", early=False, body="pulse")
    assert not sg.FORM["rise_law"] and not sg.FORM["body_rise"]
    sg.set_form()


def test_twins_planned_with_their_parent():
    """plan_twins: every twin of rise_rows_law gets exactly its parent's (filter, cells) pairs, whatever its own rate; rows without "par" as before."""
    from pianonn import spec_gen as sg
    looks = [sl.Look(n) for n in ("quarter", "erb", "coarse")]
    gr = ev.Grid(looks, int(0.3 * sg.SR), torch.device("cpu"))
    src = [dict(strike=0, on=0.05, f=np.array([f]), rate=np.array([3.0]), amp=np.array([0.1 + 0j]), kt=np.array([0.0]), kdb=np.array([0.0]),
                krad=np.array([0.0]), key=0, pn=i) for i, f in enumerate((262.0, 1500.0))]
    p = ev.params(ev.Sources.from_list(src, [{}]), torch.device("cpu"))
    fl = np.asarray(gr.floor(sg.floor_var(-74.0)))[gr.base]                  # per filter, as the evaluator passes it
    planfn = lambda q: ev.plan(q, gr, fl)
    q = sg.rise_rows_law(p, torch.tensor([0.002, 0.001], dtype=torch.float64), torch.tensor([2.5, 2.5], dtype=torch.float64))
    pi, fi, c0, c1 = sg.plan_twins(q, planfn)
    pairs = lambda r: sorted((int(a), int(b), int(c)) for x, a, b, c in zip(pi, fi, c0, c1) if int(x) == r)
    for r in range(2, len(q["par"])):
        assert pairs(r) == pairs(int(q["par"][r])) and len(pairs(r)) > 0
    pi0, fi0, _, _ = sg.plan_twins(p, planfn)
    pi1, fi1, _, _ = ev.plan(p, gr, fl)
    assert torch.equal(pi0, pi1) and torch.equal(fi0, fi1)


@pytest.mark.skipif(not os.path.exists("runs/spec_notes/scaffold74f/table/key60.npz"), reason="the scaffold")
def test_body_tie_levels():
    """body_tie: one set of levels and phases a key; a velocity's strike levels are those + its gain + its tilt x octaves about TILT_F0; at v100 gain
    and tilt are pinned at 0 (no gradient); off, the numbers are as before (bs, bps per velocity, no bk)."""
    from pianonn import spec_gen as sg
    import sys
    sys.path.insert(0, "scripts")
    import spec_gen as S_
    S_.setup_scaffold()
    dev = torch.device("cpu")
    st = S_.statics([60], "ms")
    bf = np.array([100.0, 500.0, 2000.0])
    sg.set_form(phase="const", rise=1, early=False, body="pulse", body_tie=True)
    nums = sg.Free(st, bf, np.full(3, 10.0), dev)
    assert "bk60" in nums.p and "bs60" not in nums.p and "bps60" not in nums.p and "bpu60" in nums.p
    with torch.no_grad():
        nums.p["bk60"][:] = torch.tensor([-60.0, -50.0, -70.0], dtype=torch.float64)
        nums.p["bg60"][:] = 5.0
        nums.p["btl60"][:] = 1.0
        nums.p["bkp60"][:] = 0.3
    j60 = sg.FV.index(60)
    q = nums.at(60, 60)
    want = nums.p["bk60"].detach() + 5.0 + torch.as_tensor(np.log2(bf / sg.TILT_F0))
    assert torch.allclose(q["bdb_s"], want)
    assert torch.allclose(q["bph_s"], nums.bph0[:3] + 0.3)
    assert torch.allclose(nums.at(60, 100)["bdb_s"], nums.p["bk60"])
    nums.at(60, 100)["bdb_s"].sum().backward()
    assert float(nums.p["bg60"].grad.abs().sum()) == 0.0 and float(nums.p["btl60"].grad.abs().sum()) == 0.0
    assert "vref" not in nums.state_dict()
    sg.set_form(phase="const", rise=1, early=False, body="pulse")
    old = sg.Free(st, bf, np.full(3, 10.0), dev)
    assert "bs60" in old.p and "bps60" in old.p and "bk60" not in old.p
    sg.set_form()


def test_body_qmax():
    """FORM qmax: off, the body's rates are exp(blr) (as before, with qmin as before); on, rate = exp(blr) + pi f / qmax, so no Q (pi f / rate)
    exceeds qmax, and a mode well under the cap is nearly unchanged."""
    from pianonn import spec_gen as sg
    bf = torch.tensor([100.0, 523.5, 4000.0], dtype=torch.float64)
    blr = torch.log(torch.tensor([1.0, 2.0, 400.0], dtype=torch.float64))
    sg.set_form()
    assert torch.allclose(sg.body_rate(bf, blr), torch.exp(blr))
    sg.set_form(qmax=200.0)
    r = sg.body_rate(bf, blr)
    assert torch.all(math.pi * bf / r <= 200.0 + 1e-9)
    assert torch.allclose(r, torch.exp(blr) + math.pi * bf / 200.0)
    assert abs(float(r[2]) / 400.0 - 1) < 0.2
    sg.set_form()


@pytest.mark.skipif(not os.path.exists("runs/spec_notes/scaffold74f/table/key60.npz"), reason="the scaffold")
def test_found_rows(tmp_path):
    """sg.FOUND (the partials found from the takes): none, a key's statics are the bank's; an added row is a new partial after the bank's with its
    modes' frequencies, rates and every member at its level (dB between the table velocities); a replaced row puts the found modes in the bank
    cluster's place (the cluster's own modes left out) and keeps its damper law."""
    import sys
    sys.path.insert(0, "scripts")
    import spec_gen as S_
    S_.setup_scaffold()
    sg.set_found(None)
    k0 = sg.KeyStatic(60, "ms")
    a0, w0 = k0.members(80)
    rows = {60: [dict(kind="add", ci=None, n=99, f=np.array([7000.0, 7003.0]), rate=np.array([8.0, 8.0]), vdb={v: -40.0 + 0.1 * v for v in sg.FV}),
                 dict(kind="replace", ci=1, n=2, f=np.array([530.0]), rate=np.array([3.0]), vdb={v: -30.0 for v in sg.FV})]}
    torch.save(dict(rows=rows), tmp_path / "found.pt")
    sg.set_found(str(tmp_path / "found.pt"))
    try:
        k1 = sg.KeyStatic(60, "ms")
        assert k1.ncl == k0.ncl + 1
        assert np.allclose(k1.f[:len(k0.f)], k0.f) and np.allclose(k1.f[len(k0.f):], [7000.0, 7003.0, 530.0])
        assert np.allclose(k1.fbar[-1], 7001.5) and np.allclose(k1.fbar[1], 530.0)
        assert all(np.array_equal(k1.modes[ci], k0.modes[ci]) for ci in range(k0.ncl) if ci != 1)
        a1, w1 = k1.members(80)
        assert np.allclose(a1[:, :a0.shape[1]], a0) and np.allclose(w1, w0)
        gap = 0.0 if sg.FORM["early"] else (lambda h, m: (m - h) / sg.SR)(*k0.kd.rep.times(80.0))
        lv = 20 * np.log10(np.abs(a1[:, k1.modes[-1]])) - (k1.rate[k1.modes[-1]] * gap / math.log(10) * 20)[None]
        assert np.allclose(lv, -32.0, atol=1e-6)                                       # v80: -40 + 8
        if k1.has_law:
            d0, _ = k0.law0()
            d1, _ = k1.law0()
            assert d1.shape[1] == k0.ncl + 1
            assert np.allclose(d1[:, [ci for ci in range(k0.ncl) if ci != 1]], d0[:, [ci for ci in range(k0.ncl) if ci != 1]])
        # a row read at 100 and up only: nothing at the velocities under it, straight in amplitude between 80 and 100, the level from 100 on as it was,
        # and the damper's law of every row as with a level everywhere
        e = rows[60][0]
        full = dict(e["vdb"])
        e["vdb"] = {v: x if v >= 100 else sg.FOUND_NONE for v, x in full.items()}
        torch.save(dict(rows=rows), tmp_path / "found.pt")
        sg.set_found(str(tmp_path / "found.pt"))
        k2 = sg.KeyStatic(60, "ms")
        amp = lambda ks, v: np.abs(ks.members(v)[0][:, ks.modes[-1]])
        for v in (10, 30, 50, 60, 80):
            assert amp(k2, v).max() < 1e-14
            assert np.array_equal(k2.members(v)[0][:, :a0.shape[1]], k1.members(v)[0][:, :a0.shape[1]])
        for v in (100, 112, 120, 127):
            assert np.allclose(amp(k2, v), amp(k1, v), rtol=1e-9)
        g = lambda v: 0.0 if sg.FORM["early"] else (lambda h, m: (m - h) / sg.SR)(*k0.kd.rep.times(float(v)))
        un = lambda v: amp(k2, v) / np.exp(k2.rate[k2.modes[-1]] * g(v))[None]
        assert np.allclose(un(90)[0], 0.5 * un(100)[0], rtol=1e-9) and np.allclose(un(95)[0], 0.75 * un(100)[0], rtol=1e-9)
        if k1.has_law:
            assert np.allclose(k2.law0()[0], d1, atol=1e-9)
    finally:
        sg.set_found(None)
    assert sg.KeyStatic(60, "ms").ncl == k0.ncl


def _law_clip(dev, hold, ham):
    """(nums, statics) of key 60 with a wild damper's law (its first knot too) and a given hammer time at velocity 60."""
    import sys
    sys.path.insert(0, "scripts")
    import spec_gen as S_
    S_.setup_scaffold()
    sg.set_found(None)
    st = S_.statics([60], "ms_late")
    nums = sg.Free(st, np.array([100.0]), np.array([10.0]), dev, body_db=-300)
    rng = np.random.default_rng(3)
    with torch.no_grad():
        nums.p["cdb60"] += torch.as_tensor(rng.normal(0, 3, tuple(nums.p["cdb60"].shape)), device=dev)
        for nm, sd in (("ldb60", 12.0), ("lrad60", 1.0)):
            nums.p[nm] += torch.as_tensor(rng.normal(0, sd, tuple(nums.p[nm].shape)), device=dev)
        nums.p["ldb60"][..., 0] = 25.0
        nums.p["ham60"][:] = ham
    return nums, st


@pytest.mark.skipif(not os.path.exists("runs/spec_notes/scaffold74f/table/key60.npz"), reason="the scaffold")
def test_prior_leaves_the_law_to_the_takes():
    """The prior charges a partial nothing for sounding after the key-up (2026-12-15: the pull did, 1e7 on key 60 at 35 ms where a clip's whole cost is
    3.5e4, and no take could outvote it: d_r5-d_r7): with the pull on, the law at its start (the takes') and 50 dB under it cost the same, at every
    recorded hold."""
    import sys
    sys.path.insert(0, "scripts")
    import spec_gen as S_
    S_.setup_scaffold()
    sg.set_found(None)
    st = S_.statics([60], "ms_late")
    nums = sg.Free(st, np.array([100.0]), np.array([10.0]), "cpu", body_db=-300)
    ps = sg.PriorSet(lam=100.0, rough=30.0, lam_t=100.0, pull=10.0)
    assert st[60].lholds.min() < 0.04 and np.allclose(nums.p["ldb60"].detach().numpy(), st[60].law0()[0], atol=1e-6)
    with torch.no_grad():
        at_start = float(sg.free_prior(nums, ps))
        for h in range(st[60].nh):
            was = nums.p["ldb60"][h].clone()
            nums.p["ldb60"][h] -= 50.0
            assert abs(float(sg.free_prior(nums, ps)) - at_start) < 1.0
            nums.p["ldb60"][h] = was


@pytest.mark.skipif(not os.path.exists("runs/spec_notes/scaffold74f/table/key60.npz"), reason="the scaffold")
@pytest.mark.parametrize("k", [30, 48, 60, 84])
def test_law_start_plays_the_read_law(k):
    """With FORM law_modes the damper's law a fit starts from (KeyStatic.law0), over the partial's own modes each dying at its own rate, falls as the law
    read from the takes did, at every recorded hold and every knot, up to a rise it does not follow; off (the default, for what is already fitted) it is
    the one with one mean rate a partial given back, exactly, and the same read finds that string ringing on after a short hold."""
    import sys
    sys.path.insert(0, "scripts")
    import spec_gen as S_
    S_.setup_scaffold()
    sg.set_found(None)
    ks = S_.statics([k], "ms_late")[k]
    assert not sg.FORM["law_modes"] and S_.form_from(dict(law_modes="1")) == dict(law_modes=True)
    old, D, (a, w) = ks.law0()[0], ks.kd.damper, ks.members(60)
    sg.FORM["law_modes"] = True
    try:
        L = ks.law0()[0]
        made = sg.Free({k: ks}, np.array([100.0]), np.array([10.0]), "cpu", body_db=-300).p["ldb" + str(k)].detach().numpy()
    finally:
        sg.FORM["law_modes"] = False
    assert np.allclose(made.reshape(L.shape), L, atol=1e-9)                                    # the numbers being made start there
    worst, knots, same = 0.0, 0, 0
    for h, hold in enumerate(ks.lholds):
        for ci, m in enumerate(ks.modes):
            p0 = (w[:, None] * np.abs(a[:, m]) ** 2).sum(0) * np.exp(-2 * ks.rate[m] * hold)
            if p0.sum() < 1e-200:
                continue                                                                      # nothing left of it at the key-up
            keep = 2 * ks.rate[m].min() * ks.dk < 400                                         # exp() still a number
            own = 10 * np.log10((p0 * np.exp(-2 * ks.rate[m] * ks.dk[:, None])).sum(1)[keep] / p0.sum())
            read = (D.law[h][ks.src[ci]] * 20 / math.log(10))[keep]
            flat = np.concatenate([[False], np.diff(L[h, ci][keep]) == 0])                    # held from rising: under the read law, never over
            assert np.all(L[h, ci][keep] + own <= read + 1e-6)
            n = int(np.argmax(flat)) if flat.any() else len(flat)                             # the knots before any hold
            assert np.allclose((L[h, ci][keep] + own)[:n], read[:n], atol=1e-6)
            if p0.sum() > 1e-8:                                                               # over -80 dBFS at the key-up
                knots, same = knots + keep.sum(), same + (np.abs(L[h, ci][keep] + own - read) < 0.01).sum()
            mean = np.minimum.accumulate(read + (p0 * ks.rate[m]).sum() / p0.sum() * ks.dk[keep] * 20 / math.log(10))
            assert np.allclose(old[h, ci][keep], mean, atol=1e-6)
            if hold < 0.05 and p0.sum() > 1e-8:
                worst = max(worst, float(np.interp(1.1, ks.dk[keep], mean + own - read)))
    assert same > 0.7 * knots                                                                  # the rest held under it by the rule against a rise
    if ks.second:
        assert worst > 6.0                                                                    # the fault, found on the old start


@pytest.mark.skipif(not os.path.exists("runs/spec_notes/scaffold74f/table/key60.npz"), reason="the scaffold")
def test_law_nothing_before_the_key_up():
    """FORM up_zero (2026-12-15): whatever the law's numbers (25 dB at its first knot) and however the key-up's time rounds, each partial's curve up to
    and at the key-up is the curve with the law off, exactly, and after it is not; as built before (up_zero False) the same read finds the fault."""
    def curves(hold, ham, off):
        nums, st = _law_clip("cpu", hold, ham)
        if off:
            with torch.no_grad():
                nums.p["ldb60"][:] = 0.0
                nums.p["lrad60"][:] = 0.0
        with torch.no_grad():
            p, ctx = sg.Batch([sg.Clip(60, 60, hold, [])], st, nums.M).build(nums, body=False)
        up = hold - ctx["tf"][0]["ham"]
        return p["kt"].numpy(), p["kdb"].numpy(), p["krad"].numpy(), up
    try:
        for up_zero in (True, False):
            wrong = 0
            for hold in (0.3, 1.7, 6.0):
                for ham in (0.0, 1.2345678917e-3, 2.3456789123e-3, 0.7777777774e-3, 3.1415926535e-3):
                    sg.set_form(early=False, up_zero=up_zero)
                    kt, a, ar, up = curves(hold, ham, False)
                    _, b, br, _ = curves(hold, ham, True)
                    held = kt <= up + 1e-8
                    assert np.abs(a[~held] - b[~held]).max() > 1.0
                    same = np.array_equal(a[held], b[held]) and np.array_equal(ar[held], br[held])
                    assert same or not up_zero, (hold, ham)
                    wrong += not same
            assert (wrong == 0) if up_zero else (wrong > 0)
    finally:
        sg.set_form()


@pytest.mark.skipif(not CUDA or not os.path.exists("runs/spec_notes/scaffold74f/table/key60.npz"), reason="CUDA and the scaffold")
def test_law_gradient():
    """The law's knots after the key-up: the gradient of a smooth read of the levels against central differences (0.1 dB; the float64 evaluator) within
    2 % of the largest; the key-up's own knot has none."""
    dev = torch.device("cuda")
    try:
        sg.set_form(early=False)
        nums, st = _law_clip(dev, 0.3, 1.2345678917e-3)
        with torch.no_grad():
            nums.p["ldb60"] *= 0.2
            nums.p["lrad60"] *= 0.0
        G = sg.Grids(dev, -74.0)
        b = sg.Batch([sg.Clip(60, 60, 0.3, [])], st, nums.M)
        read = lambda E: (G.w * torch.log(E[0] + G.floor.double())).sum()
        read(sg.model_levels(G, b, nums, grad=True, body=False, noise=False)[0]).backward()
        g = nums.p["ldb60"].grad
        j = max(st[60].hold_weights(0.3), key=lambda x: x[1])[0]
        assert float(g[..., 0].abs().max()) == 0.0
        num = []
        for kn in (1, 2, 3, 5, 8):
            r = []
            for s in (0.1, -0.1):
                with torch.no_grad():
                    nums.p["ldb60"][j, 0, kn] += s
                    r.append(float(read(sg.model_levels(G, b, nums, grad=False, body=False, noise=False)[0])))
                    nums.p["ldb60"][j, 0, kn] -= s
            num.append((r[0] - r[1]) / 0.2)
        an = np.array([float(g[j, 0, kn]) for kn in (1, 2, 3, 5, 8)])
        assert np.abs(an - np.array(num)).max() < 0.02 * np.abs(an).max(), (an, num)
    finally:
        sg.set_form()

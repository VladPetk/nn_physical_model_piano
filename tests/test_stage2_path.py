"""The path prior's framing (docs/two_stage_plan.md 2, the path; the path check of 2026-12-03, which found the circular
transform's last frame wrapping the tail's first hop into the prior's smallest variance)."""
import numpy as np
import torch

from pianonn import stage2 as st2

T60 = {125: 2.65, 250: 2.3, 500: 1.91, 1000: 1.82, 2000: 1.73, 4000: 1.4, 8000: 1.2}
DRR = {c: 6.0 for c in st2.OCT}


def planted(rng, L=st2.HLEN):
    """A response of the prior's own form: a unit impulse, then from the direct part's end a tail that per octave band
    is a noise decaying 60 dB in T60 with 10^(-DRR/10) of the impulse's energy in the band (rung 6's band_noise,
    started at the tail's start)."""
    SR = st2.SR
    n = L - st2.DIRECT
    t = np.arange(n) / SR
    f = np.fft.rfftfreq(n, 1 / SR)
    W = np.fft.rfft(rng.standard_normal(n))
    h = np.zeros(n)
    for i, c in enumerate(st2.OCT):
        lo = 0.0 if i == 0 else c / np.sqrt(2)
        hi = SR / 2 + 1 if i == len(st2.OCT) - 1 else c * np.sqrt(2)
        m = (f >= lo) & (f < hi)
        band = np.fft.irfft(W * m, n) * 10 ** (-3 * t / T60[c])
        h += band * np.sqrt(10 ** (-DRR[c] / 10) * m.mean() / np.sum(band ** 2))
    out = np.zeros(L)
    out[0] = 1.0
    out[st2.DIRECT:] = h
    return out


def test_prior_fits_its_own_form_in_every_frame():
    dev = torch.device("cpu")
    rng = np.random.default_rng(0)
    h = np.stack([np.stack([planted(rng) for _ in range(2)]) for _ in range(2)])                    # [2, 2, L]
    # the closed form of the coefficient variance at the tail's start (scripts/stage2_rung6.session_log_s0, without
    # its 25 ms shift: here the tail starts at the direct part's end)
    log_s0 = np.log([10 ** (-DRR[c] / 10) * np.log(1e6) / (T60[c] * st2.SR) for c in st2.OCT])
    pp = st2.PathPrior(dev, T60, log_s0)
    C = pp.coefs(torch.as_tensor(h, dtype=torch.float64))
    q = (C ** 2 / torch.exp(pp.logvar_t + pp.log_s0[pp.bb][None, :])).mean(dim=(0, 1))          # [F, N]
    per_frame = q.mean(dim=1).numpy()
    # frame 0's window is half on the hop of zeros (about 0.4); the last two frames hold the splatter of the cut at
    # 3 s, where the low bands still ring at -68 dB while the top bands' prior variance is at -150 dB (26 and 82 here,
    # 100 dB under the direct part). Before the fix the last frame read 3e6 to 4e14 (rung 6's planted answer,
    # runs/two_stage/path_check/diag_log.txt).
    inner = per_frame[1:-2]
    assert inner.max() < 2.0 and inner.min() > 0.5, per_frame
    assert abs(np.log(inner.mean())) < np.log(1.5), inner.mean()
    assert per_frame[-2:].max() < 1e3, per_frame[-2:]


def test_prior_inverse_is_the_transpose_of_coefs():
    dev = torch.device("cpu")
    pp = st2.PathPrior(dev, T60, np.zeros(len(st2.OCT)))
    rng = np.random.default_rng(1)
    h = torch.as_tensor(rng.standard_normal((2, 3, st2.HLEN)))
    C = torch.as_tensor(rng.standard_normal((2, 3, pp.F, st2.NM)))
    lhs = float(torch.sum(pp.coefs(h) * C))
    rhs = float(torch.sum(h[..., st2.DIRECT:] * pp.inv(C, st2.HLEN - st2.DIRECT)))
    assert abs(lhs - rhs) < 1e-9 * abs(lhs)

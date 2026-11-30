"""The spectral energy score (pianonn/spectral_es.py): with a detached second draw its gradient on the model's spread
behaves as the full score's (up below the reference's spread, down above it), which coefficient 1/2 would not (it
pushes the spread down everywhere); and the reference's own distribution scores best."""
import torch

from pianonn.spectral_es import EnergyScore

T = 6000
_t = torch.arange(T) / 24000
TONE = torch.sin(2 * torch.pi * 440 * _t) + 0.3 * torch.sin(2 * torch.pi * 1320 * _t)


def _draw(sigma, gen, level=0.0):
    """A stereo tone with a random per-draw gain of SD ``sigma`` dB."""
    x = 10 ** ((level + sigma * torch.randn(1, generator=gen)) / 20) * 0.1 * TONE + 0.001 * torch.randn(T, generator=gen)
    return torch.stack([x, 0.9 * x])[None]


def _spread_grad(s0, n=150):
    es, gen = EnergyScore(), torch.Generator().manual_seed(3)
    sig, g = torch.tensor(s0, requires_grad=True), 0.0
    for _ in range(n):
        y, x1, x2 = _draw(torch.tensor(2.0), gen), _draw(sig, gen), _draw(sig, gen)
        g += torch.autograd.grad(es(x1, x2.detach(), y)[0], sig)[0]
    return float(g) / n


def test_spread_gradient_is_proper():
    assert _spread_grad(1.0) < 0  # too little spread: the descent widens it
    assert _spread_grad(4.0) > 0  # too much: it narrows it


def test_true_distribution_scores_best():
    es, gen = EnergyScore(), torch.Generator().manual_seed(2)
    s = torch.tensor(2.0)
    true, collapsed, shifted = [], [], []
    for _ in range(48):
        y, a, b = _draw(s, gen), _draw(s, gen), _draw(s, gen)
        true.append(float(es(a, b, y)[1]))
        collapsed.append(float(es(a, a, y)[1]))
        shifted.append(float(es(a * 10 ** (-2 / 20), b * 10 ** (-2 / 20), y)[1]))
    m = lambda v: sum(v) / len(v)
    assert m(true) < m(collapsed) and m(true) < m(shifted)

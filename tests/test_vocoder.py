"""The vocoder (pianonn/vocoder.py): strictly causal, and its energy score proper (the true spread scores best)."""
import torch

from pianonn.vocoder import Vocoder, energy_score


def test_causal():
    torch.manual_seed(0)
    m = Vocoder(n_bands=36, C=8, layers=4)
    for p in m.out[-1].parameters():
        torch.nn.init.normal_(p, std=0.1)
    T = 60 * 40
    v1, z = torch.randn(1, 2, T), torch.randn(1, 2, T)
    lev = torch.randn(1, 2, 36, T // 60)
    args = (torch.tensor([40]), torch.tensor([0.5]), torch.tensor([5]))
    y = m(v1, z, lev, *args)
    cut = 60 * 20 + 17  # a sample inside frame 20
    v1b, zb, levb = v1.clone(), z.clone(), lev.clone()
    v1b[..., cut:] += 1
    zb[..., cut:] += 1
    levb[..., 21:] += 5  # frames after the one holding `cut`
    yb = m(v1b, zb, levb, *args)
    assert (y[..., :cut] - yb[..., :cut]).abs().max() < 1e-6
    assert (y[..., cut:] - yb[..., cut:]).abs().max() > 1e-3


def _shaped(n, gain, g):
    """Noise through a fixed colouring, scaled by gain (the 'model' spread is gain relative to the truth's 1)."""
    x = torch.randn(n, 2, 4800, generator=g)
    k = torch.tensor([0.2, 0.5, 1.0, 0.5, 0.2])
    x = torch.nn.functional.conv1d(x.reshape(-1, 1, 4800), k[None, None], padding=2).reshape(n, 2, 4800)
    return x * gain


def test_proper():
    g = torch.Generator().manual_seed(1)
    scores = {}
    for gain in (0.5, 0.8, 1.0, 1.25, 2.0):
        s = []
        for _ in range(20):
            y = _shaped(4, 1.0, g)
            s.append(float(energy_score(_shaped(4, gain, g), _shaped(4, gain, g), y)[0]))
        scores[gain] = sum(s) / len(s)
    assert min(scores, key=scores.get) == 1.0, scores

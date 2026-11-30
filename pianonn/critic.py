"""A learned critic for the real-time player (2026-11-11, docs/pianoteq.md 8): what replaces the hand-built score.

The critic judges whether a window of audio could be the reference piano playing *these notes*: it is conditional on
the MIDI, so it can tell a treble knock that is fine at velocity 127 from the same knock at 30, and it reads the whole
band (to Nyquist).

Published blocks (their combination is mine):
- the body is UnivNet's multi-resolution spectrogram critic (Jang et al. 2021, MRD): 2-d convolutions over the
  magnitude spectrogram at several STFT resolutions, here of mid and side (the side gave renders away most easily,
  docs/generative_stage.md, branch generative-stage) and magnitudes compressed to the power 0.3 (as DeepFilterNet's
  losses): a magnitude critic is blind to inaudible phase, and the compression keeps its push from concentrating
  where the signal is quietest (the gradient of a log spectrum is 1 / |X|; generative_stage 6.3);
- the conditioning is the projection discriminator (Miyato & Koyama 2018): per frame, the inner product of the
  critic's frame features with an embedding of the MIDI state, added to an unconditional output; as GAN-TTS
  (Binkowski et al. 2019), conditional and unconditional judgements side by side (here every resolution has both: the
  per-cell patch output is unconditional, the per-frame output conditional);
- the losses are HiFi-GAN's (Kong et al. 2020): least squares, and feature matching (L1 between the critic's
  features of the reference and of the model on the same MIDI).

The MIDI state per frame: per key the velocity while it is down (88), velocity x exp(-age / 30 ms) of its latest
onset (88: the strike), and the three pedals; max-pooled over each STFT frame's span.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from .physics import LOWEST_MIDI, N_KEYS

RESOLUTIONS = ((256, 64), (1024, 256), (4096, 1024))
POWER = 0.3
FLOOR = 1e-6  # amplitude floor of the compressed magnitude (-120 dB re full scale)
FEAT_HOP = 64  # samples: the MIDI state's grid (every resolution's hop is a multiple)
STRIKE_TAU = 0.03
N_FEAT = 2 * N_KEYS + 3


def midi_state(perf, start, n_samples, cfg_hop, sr, hop=FEAT_HOP):
    """``[B, N_FEAT, n_samples // hop + 1]``: the MIDI state at samples ``start + f * hop`` of the rendered window
    (frame f at the time of sample f hop of the judged part, which begins at ``start``)."""
    pitch, onset, offset, vel, mask = perf["pitch"], perf["onset"], perf["offset"], perf["velocity"], perf["mask"]
    B = pitch.shape[0]
    n = n_samples // hop + 1
    t = (start + torch.arange(n, device=pitch.device, dtype=torch.float32) * hop) / sr
    ki = (pitch - LOWEST_MIDI).clamp(0, N_KEYS - 1)
    on = (onset[..., None] <= t) & mask[..., None]
    down = (on & (offset[..., None] > t)).float() * (vel[..., None] / 127.0)
    age = (t - onset[..., None]).clamp(min=0)
    struck = on.float() * (vel[..., None] / 127.0) * torch.exp(-age / STRIKE_TAU)
    idx = ki[..., None].expand(-1, -1, n)
    keys_down = torch.zeros(B, N_KEYS, n, device=pitch.device).scatter_reduce(1, idx, down, "amax")
    keys_struck = torch.zeros(B, N_KEYS, n, device=pitch.device).scatter_reduce(1, idx, struck, "amax")
    H = int(perf["hist_frames"].reshape(-1)[0]) if "hist_frames" in perf else 0
    peds = []
    for name in ("sustain", "soft", "sostenuto"):
        p = perf[name]
        i = (H + torch.div(start + torch.arange(n, device=p.device) * hop, cfg_hop, rounding_mode="floor"))
        peds.append(p[:, i.clamp(0, p.shape[1] - 1)])
    return torch.cat([keys_down, keys_struck, torch.stack(peds, 1)], 1)


def compressed_spec(x, n_fft, hop, window):
    """``x[B, 2, T]`` (L, R) -> ``[B, 2, F, frames]``: |STFT|^POWER of mid and side, in amplitude units (a sinusoid
    of amplitude a reads about a at its peak bin), floored at FLOOR."""
    B = x.shape[0]
    ms = torch.cat([0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])])
    X = torch.stft(ms, n_fft, hop, window=window, center=True, return_complex=True) * (2.0 / window.sum())
    s = (X.real ** 2 + X.imag ** 2 + FLOOR ** 2).pow(POWER / 2)
    return s.view(2, B, *s.shape[1:]).transpose(0, 1)


class SpecBranch(nn.Module):
    """One resolution: 2-d convolutions over (frequency, time), strided in frequency; a patch output per cell
    (unconditional) and a per-frame output with the MIDI projection (conditional)."""

    def __init__(self, n_fft, hop, ch=32, emb=128, strides=4):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        convs = [weight_norm(nn.Conv2d(2, ch, (9, 3), padding=(4, 1)))]
        convs += [weight_norm(nn.Conv2d(ch, ch, (9, 3), stride=(2, 1), padding=(4, 1))) for _ in range(strides)]
        convs += [weight_norm(nn.Conv2d(ch, ch, (3, 3), padding=(1, 1)))]
        self.convs = nn.ModuleList(convs)
        self.patch = weight_norm(nn.Conv2d(ch, 1, (3, 3), padding=(1, 1)))
        f = n_fft // 2 + 1
        for _ in range(strides):
            f = (f - 1) // 2 + 1
        self.frame = weight_norm(nn.Conv1d(ch * f, emb, 3, padding=1))
        self.frame_out = weight_norm(nn.Conv1d(emb, 1, 1))
        self.embed = nn.Sequential(nn.Conv1d(N_FEAT, emb, 1), nn.LeakyReLU(0.1), nn.Conv1d(emb, emb, 1))
        self.emb = emb

    def pool(self, state, n_frames):
        """The MIDI state (FEAT_HOP grid) max-pooled over each STFT frame's span (centred frames)."""
        k, st = max(1, self.n_fft // FEAT_HOP), self.hop // FEAT_HOP
        return F.max_pool1d(state, k, st, padding=k // 2)[..., :n_frames]

    def forward(self, x, state):
        h = compressed_spec(x, self.n_fft, self.hop, self.window)
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            feats.append(h)
        patch = self.patch(h)
        feats.append(patch)
        z = F.leaky_relu(self.frame(h.flatten(1, 2)), 0.1)  # [B, emb, frames]
        feats.append(z)
        c = self.embed(self.pool(state, z.shape[-1]))
        frame = self.frame_out(z) + (c * z).sum(1, keepdim=True) / math.sqrt(self.emb)
        return [patch.flatten(1), frame.flatten(1)], feats


class Critic(nn.Module):
    def __init__(self, resolutions=RESOLUTIONS, ch=32, emb=128):
        super().__init__()
        self.branches = nn.ModuleList(SpecBranch(n, h, ch, emb) for n, h in resolutions)

    def forward(self, x, state):
        """``x[B, 2, T]``, ``state`` from ``midi_state`` -> (outputs: list of ``[B, n]``, features: list)."""
        outs, feats = [], []
        for b in self.branches:
            o, f = b(x, state)
            outs += o
            feats += f
        return outs, feats


def score(outs):
    """Mean output per example ``[B]`` (higher: judged more like the reference)."""
    return torch.stack([o.mean(1) for o in outs]).mean(0)


def d_loss(outs_real, outs_fake):
    """Least squares (HiFi-GAN): the reference at 1, the model at 0; summed over outputs."""
    return sum(((r - 1) ** 2).mean() + (f ** 2).mean() for r, f in zip(outs_real, outs_fake))


def g_loss(outs_fake):
    return sum(((f - 1) ** 2).mean() for f in outs_fake)


def fm_loss(feats_real, feats_fake):
    """Feature matching (HiFi-GAN): mean L1 per layer, summed; the reference's features carry no gradient."""
    return sum((r.detach() - f).abs().mean() for r, f in zip(feats_real, feats_fake))

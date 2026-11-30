"""A causal sample-rate network on the engine's output: the fast, local part of what the engine misses (2026-11-11).

The engine renders every partial of every note and carries the slow, narrowband behaviour (decays, beats; the aware
residual's per-note curves act there, inside the oscillator bank). What is fast and local (attack transients, noise
texture, colour that changes within tens of ms) is left to this network, which may change the waveform freely.

Published blocks (the combination is mine): the engine's render as the excitation of a neural filter, as in neural
source-filter vocoders (Wang, Takaki & Yamagishi 2019); the filter a causal temporal convolutional network with FiLM
conditioning, as in real-time audio-effect modelling (Steinmetz & Reiss 2022: dilated causal 1-D convolutions, FiLM,
PReLU, residual blocks). The conditioning is the MIDI state one control frame (``hop``) late, so the network never
sees an event before it happens: per key whether it is down and how recently and how hard it was struck, and the three
pedals. The last layer starts at zero: switched on, the network passes the engine's output through unchanged.

Cost per sample: ``layers * (channels^2 * (kernel + 1))`` multiply-adds, ~37k for 32 channels and 9 layers (about
0.9 GMAC/s at 24 kHz); receptive field ``1 + (kernel - 1) * (2^layers - 1)`` samples (1023: 43 ms).
"""

import torch
import torch.nn.functional as F
from torch import nn

from .physics import LOWEST_MIDI, N_KEYS

STRIKE_TAU = 0.03  # s: how long the "struck" feature lasts after an onset
LEVEL_TAU = 0.05  # s: the input level's smoothing
N_FEAT = 2 * N_KEYS + 3


def midi_features(perf, n_frames, hop, sr):
    """``[B, N_FEAT, n_frames]``: per frame f (time ``f * hop / sr`` re sample 0), from the state one frame earlier:
    key down (88), velocity x exp(-age / STRIKE_TAU) of the key's latest onset (88), sustain, soft, sostenuto."""
    pitch, onset, offset, vel, mask = perf["pitch"], perf["onset"], perf["offset"], perf["velocity"], perf["mask"]
    B = pitch.shape[0]
    t = (torch.arange(n_frames, device=pitch.device, dtype=torch.float32) - 1) * hop / sr  # one frame late
    ki = (pitch - LOWEST_MIDI).clamp(0, N_KEYS - 1)
    on = onset[..., None] <= t  # [B, N, F]
    down = (on & (offset[..., None] > t) & mask[..., None]).float()
    age = (t - onset[..., None]).clamp(min=0)
    struck = on.float() * mask[..., None].float() * (vel[..., None] / 127.0) * torch.exp(-age / STRIKE_TAU)
    idx = ki[..., None].expand(-1, -1, n_frames)
    keys_down = torch.zeros(B, N_KEYS, n_frames, device=pitch.device).scatter_reduce(1, idx, down, "amax")
    keys_struck = torch.zeros(B, N_KEYS, n_frames, device=pitch.device).scatter_reduce(1, idx, struck, "amax")
    H = int(perf["hist_frames"].reshape(-1)[0]) if "hist_frames" in perf else 0
    peds = []
    for name in ("sustain", "soft", "sostenuto"):
        p = perf[name]
        i = (H + torch.arange(n_frames, device=p.device) - 1).clamp(0, p.shape[1] - 1)
        peds.append(p[:, i])
    return torch.cat([keys_down, keys_struck, torch.stack(peds, 1)], 1)


class PostNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C, L, K = cfg.postnet_channels, cfg.postnet_layers, cfg.postnet_kernel
        self.hop, self.sr, self.K, self.L = cfg.hop, cfg.sample_rate, K, L
        self.dil = [2 ** i for i in range(L)]
        self.inp = nn.Conv1d(cfg.channels, C, 1)
        self.convs = nn.ModuleList(nn.Conv1d(C, C, K, dilation=d) for d in self.dil)
        self.mix = nn.ModuleList(nn.Conv1d(C, C, 1) for _ in self.dil)
        self.acts = nn.ModuleList(nn.PReLU(C) for _ in self.dil)
        self.film = nn.Conv1d(N_FEAT, 2 * C * L, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.out = nn.Conv1d(C, cfg.channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def receptive_field(self):
        return 1 + (self.K - 1) * sum(self.dil)

    def level(self, audio):
        """Causal running RMS ``[B, 1, T]`` (detached): frame powers (``hop``) smoothed by an exponential of LEVEL_TAU,
        each sample scaled by the value up to the frame before its own."""
        B, ch, T = audio.shape
        n = -(-T // self.hop)
        x = F.pad(audio.detach().pow(2).mean(1), (0, n * self.hop - T)).view(B, n, self.hop).mean(-1)  # [B, n]
        tau = LEVEL_TAU * self.sr / self.hop
        k = torch.exp(-torch.arange(int(5 * tau), device=audio.device, dtype=x.dtype) / tau).flip(0)
        k = k / k.sum()
        sm = F.conv1d(F.pad(x[:, None], (len(k), 0)), k[None, None])[:, :, :n]  # frames up to f - 1
        return sm.clamp(min=1e-10).sqrt().repeat_interleave(self.hop, -1)[..., :T]

    def forward(self, audio, perf):
        """``audio [B, ch, T]`` -> the same plus the network's correction. The input is scaled by its causal running
        RMS (``level``) so the network sees soft and loud passages alike; the correction is scaled back."""
        B, ch, T = audio.shape
        n_frames = T // self.hop + 1
        film = self.film(midi_features(perf, n_frames, self.hop, self.sr))  # [B, 2 C L, F]
        film = film.repeat_interleave(self.hop, -1)[..., :T]
        gain = self.level(audio).clamp(min=1e-5)
        h = self.inp(audio / gain)
        C = h.shape[1]
        for i, (conv, mix, act, d) in enumerate(zip(self.convs, self.mix, self.acts, self.dil)):
            y = conv(F.pad(h, ((self.K - 1) * d, 0)))
            g, b = film[:, 2 * C * i: 2 * C * i + C], film[:, 2 * C * i + C: 2 * C * (i + 1)]
            y = act(y * (1 + g) + b)
            h = h + mix(y)
        return audio + self.out(h) * gain

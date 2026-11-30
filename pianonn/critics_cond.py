"""Conditional waveform critics (docs/pianoteq.md 17): HiFi-GAN's multi-period and multi-scale discriminators on the raw
waveform, told the MIDI.

The published critics are unconditional (pianonn/critics_pub.py): hearing a clip without knowing its key and velocity,
they cannot tell a -1 dB level or a -3 dB shelf from the playing itself (Pianoteq's level and brightness vary by far
more across velocities), which is the mel loss's job in a vocoder. Here every critic gets the MIDI state
(pianonn.critic.midi_state: keys down with their velocity, a decaying strike pulse per key, the three pedals, every 64
samples) through a small per-frame network to ``cond_ch`` channels, held over each frame, as extra input channels of
its first layer.

- ``CondMPD``: periods 2 / 3 / 5 / 7 / 11, the waveform and the conditioning folded to (T / p, p); HiFi-GAN's convs (5, 1)
  1-32-128-512-1024 stride 3, one more 1024, a (3, 1) logit conv; weight norm, LeakyReLU 0.1. Left and right as separate
  examples (each with the conditioning).
- ``CondMSD``: scales 1, 1/2, 1/4 (average pooling 4 / stride 2), stereo kept together (2 + cond channels); HiFi-GAN's
  1-D convs 128 k15, 128 k41 s2 g4, 256 k41 s2 g16, 512 k41 s4 g16, 1024 k41 s4 g16, 1024 k41 g16, 1024 k5, logit k3.

Losses: hinge, as pianonn.critics_pub (d_loss, g_loss, fm_loss).
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from .critic import FEAT_HOP, N_FEAT


class CondNet(nn.Module):
    def __init__(self, cond_ch=16):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(N_FEAT, 64, 1), nn.LeakyReLU(0.1), nn.Conv1d(64, cond_ch, 1))

    def forward(self, state, T):
        """state [B, N_FEAT, frames] -> [B, cond_ch, T] (held over each 64-sample frame)."""
        c = self.net(state).repeat_interleave(FEAT_HOP, -1)
        if c.shape[-1] < T:
            c = F.pad(c, (0, T - c.shape[-1]), "replicate")
        return c[..., :T]


class CondPeriodD(nn.Module):
    def __init__(self, period, cond_ch, slope=0.1):
        super().__init__()
        self.p, self.slope = period, slope
        chans = (1 + cond_ch, 32, 128, 512, 1024)
        convs = [weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), padding=(2, 0))) for a, b in zip(chans[:-1], chans[1:])]
        convs.append(weight_norm(nn.Conv2d(1024, 1024, (5, 1), 1, padding=(2, 0))))
        self.convs = nn.ModuleList(convs)
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):  # x [N, 1 + cond, T]
        N, c, T = x.shape
        if T % self.p:
            x = F.pad(x, (0, self.p - T % self.p), "reflect")
        h = x.view(N, c, -1, self.p)
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), self.slope)
            feats.append(h)
        return self.post(h), feats


class CondMPD(nn.Module):
    def __init__(self, cond_ch=16, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.cond = CondNet(cond_ch)
        self.subs = nn.ModuleList(CondPeriodD(p, cond_ch) for p in periods)

    def forward(self, x, state):
        B, C, T = x.shape
        c = self.cond(state, T)
        h = torch.cat([x.reshape(B * C, 1, T), c.repeat_interleave(C, 0)], 1)
        outs, feats = [], []
        for d in self.subs:
            o, f = d(h)
            outs.append(o)
            feats.append(f)
        return outs, feats


class ScaleD(nn.Module):
    def __init__(self, in_ch, slope=0.1):
        super().__init__()
        self.slope = slope
        spec = [(in_ch, 128, 15, 1, 1), (128, 128, 41, 2, 4), (128, 256, 41, 2, 16), (256, 512, 41, 4, 16),
                (512, 1024, 41, 4, 16), (1024, 1024, 41, 1, 16), (1024, 1024, 5, 1, 1)]
        self.convs = nn.ModuleList(weight_norm(nn.Conv1d(a, b, k, s, padding=k // 2, groups=g)) for a, b, k, s, g in spec)
        self.post = weight_norm(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        feats = []
        h = x
        for conv in self.convs:
            h = F.leaky_relu(conv(h), self.slope)
            feats.append(h)
        return self.post(h), feats


class CondMSD(nn.Module):
    def __init__(self, cond_ch=16, channels=2, scales=3):
        super().__init__()
        self.cond = CondNet(cond_ch)
        self.subs = nn.ModuleList(ScaleD(channels + cond_ch) for _ in range(scales))
        self.pool = nn.AvgPool1d(4, 2, padding=2)

    def forward(self, x, state):
        c = self.cond(state, x.shape[-1])
        h = torch.cat([x, c], 1)
        outs, feats = [], []
        for i, d in enumerate(self.subs):
            if i:
                h = self.pool(h)
            o, f = d(h)
            outs.append(o)
            feats.append(f)
        return outs, feats


class CondCritics(nn.Module):
    """``kinds``: any of "mpd", "msd". ``forward(x[B, 2, T], state[B, N_FEAT, frames])`` -> (logit maps, feature lists)."""

    def __init__(self, kinds=("mpd", "msd"), cond_ch=16):
        super().__init__()
        self.kinds = tuple(kinds)
        self.nets = nn.ModuleDict({k: CondMPD(cond_ch) if k == "mpd" else CondMSD(cond_ch) for k in self.kinds})

    def forward(self, x, state):
        outs, feats = [], []
        for k in self.kinds:
            o, f = self.nets[k](x, state)
            outs += o
            feats += f
        return outs, feats

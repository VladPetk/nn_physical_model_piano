"""Published critics, as their code defines them (2026-11-12, docs/pianoteq.md 10; details read from the papers and the
official code: scratch/reports/encodec_hifigan_details.md):

- ``MSSTFTD``: EnCodec's multi-scale STFT discriminator (Defossez et al. 2022, s3.4; audiocraft msstftd.py): per scale
  the complex STFT (torchaudio-normalised, not centred), real and imaginary parts of every channel stacked as input
  channels, time as the height axis and frequency as the width; conv (3, 9) without norm, three convs (3, 9) with
  time dilations 1 / 2 / 4 and frequency stride 2, a conv (3, 3), all 32 filters, weight norm, LeakyReLU 0.2; a (3, 3)
  conv to the logit map. Scales n_fft 1024 / 2048 / 512 / 256 / 128, hop a quarter (the audiocraft solver config).
  Stereo: the channels stacked, as the code does (the paper says left and right are processed separately).
- ``MPD``: HiFi-GAN's multi-period discriminator (Kong et al. 2020; jik876/hifi-gan models.py): periods 2 / 3 / 5 / 7 /
  11, the waveform folded to (T / p, p), convs (5, 1) 1-32-128-512-1024 with stride 3, one more 1024 stride 1, a (3, 1)
  conv to the logits, weight norm, LeakyReLU 0.1. Mono: left and right go through it as separate examples (the
  paper's "processed separately").

Losses as EnCodec's paper (eq. 2-4): hinge for the critic and the generator, feature matching relative to the mean
magnitude of the reference's features.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm


def _pad2d(kernel, dilation=(1, 1)):
    return ((kernel[0] - 1) * dilation[0] // 2, (kernel[1] - 1) * dilation[1] // 2)


class STFTD(nn.Module):
    def __init__(self, n_fft, hop, channels=2, filters=32, slope=0.2):
        super().__init__()
        self.n_fft, self.hop, self.slope = n_fft, hop, slope
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        k = (3, 9)
        convs = [nn.Conv2d(2 * channels, filters, k, padding=_pad2d(k))]
        for d in (1, 2, 4):
            convs.append(weight_norm(nn.Conv2d(filters, filters, k, stride=(1, 2), dilation=(d, 1), padding=_pad2d(k, (d, 1)))))
        convs.append(weight_norm(nn.Conv2d(filters, filters, (3, 3), padding=(1, 1))))
        self.convs = nn.ModuleList(convs)
        self.post = weight_norm(nn.Conv2d(filters, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        B, C, T = x.shape
        z = torch.stft(x.reshape(B * C, T), self.n_fft, self.hop, window=self.window, center=False,
                       return_complex=True) / self.window.pow(2).sum().sqrt()  # torchaudio's normalized=True
        z = z.view(B, C, *z.shape[1:])  # [B, C, F, frames]
        h = torch.cat([z.real, z.imag], 1).transpose(2, 3)  # [B, 2C, frames, F]: time the height, frequency the width
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), self.slope)
            feats.append(h)
        return self.post(h), feats


class MSSTFTD(nn.Module):
    SCALES = ((1024, 256), (2048, 512), (512, 128), (256, 64), (128, 32))

    def __init__(self, channels=2, filters=32):
        super().__init__()
        self.subs = nn.ModuleList(STFTD(n, h, channels, filters) for n, h in self.SCALES)

    def forward(self, x):
        outs, feats = [], []
        for d in self.subs:
            o, f = d(x)
            outs.append(o)
            feats.append(f)
        return outs, feats


class PeriodD(nn.Module):
    def __init__(self, period, slope=0.1):
        super().__init__()
        self.p, self.slope = period, slope
        chans = (1, 32, 128, 512, 1024)
        convs = [weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), padding=(2, 0))) for a, b in zip(chans[:-1], chans[1:])]
        convs.append(weight_norm(nn.Conv2d(1024, 1024, (5, 1), 1, padding=(2, 0))))
        self.convs = nn.ModuleList(convs)
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):  # x [N, 1, T]
        N, c, T = x.shape
        if T % self.p:
            x = F.pad(x, (0, self.p - T % self.p), "reflect")
        h = x.view(N, c, -1, self.p)
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), self.slope)
            feats.append(h)
        return self.post(h), feats


class MPD(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.subs = nn.ModuleList(PeriodD(p) for p in periods)

    def forward(self, x):
        x = x.reshape(-1, 1, x.shape[-1])  # left and right as separate examples
        outs, feats = [], []
        for d in self.subs:
            o, f = d(x)
            outs.append(o)
            feats.append(f)
        return outs, feats


class PublishedCritics(nn.Module):
    """``kinds``: any of "msstft", "mpd". ``forward(x[B, 2, T], state=None)`` -> (logit maps, feature lists); the
    MIDI state is accepted and ignored (unconditional, as published)."""

    def __init__(self, kinds=("msstft", "mpd")):
        super().__init__()
        self.kinds = tuple(kinds)
        self.nets = nn.ModuleDict({k: MSSTFTD() if k == "msstft" else MPD() for k in self.kinds})

    def forward(self, x, state=None):
        outs, feats = [], []
        for k in self.kinds:
            o, f = self.nets[k](x)
            outs += o
            feats += f
        return outs, feats


def d_loss(outs_real, outs_fake):
    """Hinge (EnCodec eq. 4), averaged over the sub-critics."""
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for r, f in zip(outs_real, outs_fake)) / len(outs_real)


def g_loss(outs_fake):
    """Hinge (EnCodec eq. 3)."""
    return sum(F.relu(1 - f).mean() for f in outs_fake) / len(outs_fake)


def fm_loss(feats_real, feats_fake):
    """Relative feature matching (EnCodec eq. 2): per sub-critic and layer, L1 / the mean |reference feature|."""
    terms = [(r.detach() - f).abs().mean() / (r.detach().abs().mean() + 1e-8)
             for fr, ff in zip(feats_real, feats_fake) for r, f in zip(fr, ff)]
    return sum(terms) / len(terms)


def score(outs):
    """Mean logit per example ``[B']`` (for the MPD, B' counts left and right separately: averaged back to B)."""
    vals = []
    for o in outs:
        v = o.flatten(1).mean(1)
        vals.append(v)
    B = min(v.shape[0] for v in vals)
    return torch.stack([v.view(B, -1).mean(1) for v in vals]).mean(0)

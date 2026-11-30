"""A strictly causal neural vocoder over the oscillator bank, and the spectral energy distance it trains on
(docs/pianoteq.md 13).

Generator: the bank's render (V1, stereo) and white noise (stereo) at the sample rate, through a stack of causal
dilated convolutions (gated, WaveNet-style but not autoregressive) conditioned per 2.5 ms frame (``hop`` samples, held
over the frame: the frame's conditioning is known when the frame starts) on: the band levels of what the bank leaves
(dB re the strike's reference level), the key (an embedding), the velocity, and the time since the note-on. Output:
V1 + a learned stereo part. Everything is scaled by the strike's reference gain ``g`` (1 / V1's peak frame RMS, known at
the note-on in the player because the bank's envelopes come from the MIDI). No lookahead anywhere: the latency is the
audio block (one frame, 2.5 ms).

Loss: the energy score with two draws (different noise) per take, d = a multi-resolution STFT distance (L1 on
magnitudes plus L1 on log magnitudes floored at the per-bin level of noise ``floor_db`` below the strike's reference
level, per channel):
ES = (d(x1, y) + d(x2, y)) / 2 - d(x1, x2) / 2 (Gritsenko et al. 2020's spectral energy distance). Every term of d is an
absolute difference of a fixed transform, so d is conditionally negative definite and the score is proper: its
expectation is lowest when the draws follow the takes' distribution."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class CausalConv(nn.Conv1d):
    def __init__(self, cin, cout, k, dilation=1):
        super().__init__(cin, cout, k, dilation=dilation)
        self.pad = (k - 1) * dilation

    def forward(self, x):
        return super().forward(F.pad(x, (self.pad, 0)))


class Vocoder(nn.Module):
    def __init__(self, n_bands, C=32, layers=10, k=3, hop=60, n_keys=88):
        super().__init__()
        self.hop = hop
        self.key_emb = nn.Embedding(n_keys, 16)
        n_cond = 2 * n_bands + 16 + 3
        self.cond = nn.Sequential(nn.Conv1d(n_cond, 128, 1), nn.GELU(), nn.Conv1d(128, 128, 1), nn.GELU())
        self.inp = CausalConv(4, C, 1)
        self.dil = nn.ModuleList([CausalConv(C, 2 * C, k, 2 ** i) for i in range(layers)])
        self.cproj = nn.ModuleList([nn.Conv1d(128, 2 * C, 1) for _ in range(layers)])
        self.res = nn.ModuleList([nn.Conv1d(C, C, 1) for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(C, C, 1) for _ in range(layers)])
        self.out = nn.Sequential(nn.GELU(), nn.Conv1d(C, C, 1), nn.GELU(), nn.Conv1d(C, 2, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.C, self.layers, self.k = C, layers, k

    def receptive_field(self):
        return 1 + (self.k - 1) * sum(2 ** i for i in range(self.layers))

    def macs_per_sample(self):
        """Multiply-adds per output sample at the sample rate (the frame-rate conditioning, /hop, added)."""
        C = self.C
        per = sum(m.weight.numel() for m in self.dil) + sum(m.weight.numel() for m in self.res) + sum(m.weight.numel() for m in self.skip)
        per += self.inp.weight.numel() + sum(m.weight.numel() for m in self.out if isinstance(m, nn.Conv1d))
        frame = sum(m.weight.numel() for m in self.cond if isinstance(m, nn.Conv1d)) + sum(m.weight.numel() for m in self.cproj)
        return per + frame / self.hop

    def forward(self, v1, noise, levels, key, vel, t0_frames):
        """v1, noise [B, 2, T] (scaled by g); levels [B, 2, n_bands, T // hop] (dB re the reference); key [B] (0-87);
        vel [B] (0-1); t0_frames [B]: the frame index of the note-on within the window (may be negative) ->
        the scaled output [B, 2, T]."""
        B, _, T = v1.shape
        nf = T // self.hop
        fi = torch.arange(nf, device=v1.device)[None] - t0_frames[:, None]  # frames since the note-on
        ts = (fi.float() * self.hop / 24000).clamp(min=0)
        tfeat = torch.stack([torch.log1p(ts / 0.01), (fi >= 0).float(), vel[:, None].expand(B, nf)], 1)
        lv = (levels.reshape(B, -1, nf).float() + 60) / 30
        c = torch.cat([lv, self.key_emb(key)[:, :, None].expand(B, 16, nf), tfeat], 1)
        c = self.cond(c)  # [B, 128, nf]
        h = self.inp(torch.cat([v1, noise], 1))
        skip = 0
        for i in range(self.layers):
            ci = self.cproj[i](c).repeat_interleave(self.hop, -1)
            a = self.dil[i](h) + ci
            z = torch.tanh(a[:, :self.C]) * torch.sigmoid(a[:, self.C:])
            skip = skip + self.skip[i](z)
            h = h + self.res[i](z)
        return v1 + self.out(skip)


RES = ((64, 16), (128, 32), (256, 64), (512, 128), (1024, 256), (2048, 512))


def _mags(x, res):
    B, C, T = x.shape
    out = []
    for n, hop in res:
        w = torch.hann_window(n, device=x.device)
        S = torch.stft(x.reshape(B * C, T), n, hop, window=w, center=False, return_complex=True) / w.sum()
        S = torch.sqrt(S.real ** 2 + S.imag ** 2 + 1e-18)  # |S| with a finite gradient at exact silence
        out.append(S.reshape(B, C, S.shape[-2], S.shape[-1]))
    return out


def distance(A, Bm, floors):
    """Per example: the mean over resolutions of mean |A - B| + mean |log10(max(A, fl)) - log10(max(B, fl))| (the log
    term in decibel-like units /20)."""
    d = 0
    for a, b, fl in zip(A, Bm, floors):
        lin = (a - b).abs().mean((1, 2, 3))
        lg = (torch.log10(a.clamp(min=fl)) - torch.log10(b.clamp(min=fl))).abs().mean((1, 2, 3))
        d = d + lin * 10 + lg
    return d / len(A)


def floors(res, floor_db, ref=1.0):
    """Per resolution, the log term's floor: the per-bin magnitude of white noise whose RMS is ``floor_db`` below
    ``ref`` (the strike's reference level, 1 after scaling by g). A floor relative to the loudest bin instead lets
    broadband hiss through: hiss spreads over every bin, so audible hiss at -50 dB sits ~75 dB below a partial's bin
    (docs/pianoteq.md 13)."""
    out = []
    for n, _ in res:
        w = torch.hann_window(n)
        out.append(ref * 10 ** (-floor_db / 20) * float(torch.sqrt((w ** 2).sum()) / w.sum()))
    return out


def energy_score(x1, x2, y, floor_db=70.0, res=RES):
    """x1, x2 [B, 2, T] two draws; y [B, 2, T] the take (all scaled by g) -> (the score's mean, parts). The log term's
    floor: noise ``floor_db`` below the reference level (see floors)."""
    X1, X2, Y = _mags(x1, res), _mags(x2, res), _mags(y, res)
    fl = floors(res, floor_db)
    d1, d2, d12 = distance(X1, Y, fl), distance(X2, Y, fl), distance(X1, X2, fl)
    es = (d1 + d2) / 2 - d12 / 2
    return es.mean(), {"d": float((d1 + d2).mean() / 2), "spread": float(d12.mean())}


# ---- the take-normalised auditory distance (docs/pianoteq.md 14) ----
# Features: ERB-band power per 2.5 ms frame (pianonn.analysis.band_power), in dB/20, floored 70 dB below the strike's
# reference level. A difference counts in units of Pianoteq's own take-to-take spread at that band and frame
# (``S``, scripts/vocoder_sigma.py; plus a floor ``s0``): what the takes vary in is what the owner could not hear. Frames
# are pooled as an RMS (Euclidean), so a short large error (an attack) counts more than under a plain mean.
# Calibrated on the owner's blind answers (scratch/norm_battery.py): two takes ~1, the v2 renders heard as different 6-10.

AUD_FLOOR = 1e-7  # power, -70 dB re the reference


def aud_features(x):
    from pianonn.analysis import band_power
    return 10 * torch.log10(band_power(x) + AUD_FLOOR) / 20


def aud_distance(La, Lb, S, s0=0.025):
    """La, Lb [B, C, nb, F]; S the takes' spread, same shape -> [B]: the Euclidean norm (RMS) of the differences in units
    of the spread. Euclidean, so the energy score stays proper (an L4 pooling over frames, tried first, is not of
    negative type: training rewarded random draws, docs/pianoteq.md 14); the square still lets a short large error (an
    attack) outweigh a long small one."""
    z = (La - Lb) / (S + s0)
    return (z.pow(2).mean((1, 2, 3)) + 1e-12).sqrt()


def aud_energy_score(x1, x2, y, S, s0=0.025):
    L1, L2, Ly = aud_features(x1), aud_features(x2), aud_features(y)
    d1, d2, d12 = aud_distance(L1, Ly, S, s0), aud_distance(L2, Ly, S, s0), aud_distance(L1, L2, S, s0)
    es = (d1 + d2) / 2 - d12 / 2
    return es.mean(), {"d": float((d1 + d2).mean() / 2), "spread": float(d12.mean())}

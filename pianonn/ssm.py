"""Piano-SSM (Dallinger et al., DAFx 2025), rebuilt from the paper (scratch/pdfs/pianossm_r.txt): a causal per-sample
MIDI-to-audio model of stacked diagonal complex state-space layers (2026-11-12, docs/pianoteq.md 11).

Layer (the paper's eq. 1-3, built on S-Edge / S5): continuous-time x' = A x + B u + b, y = Re(C x + c), A diagonal with
complex eigenvalues lambda = e^(r + j theta) in polar form, the real part forced negative (-|Re|); discretised by zero-order
hold with sampling time Ts (1 at the training rate): Lambda_d = exp(lambda Ts), B_d = (Lambda_d - 1) / lambda B (and b);
x_k = Lambda_d x_{k-1} + B_d u_k + b_d; output = Skip u + tanh(y). Initialisation as the paper: imaginary parts linear
from 0 to H/2, real parts -0.5, scaled by Delta with ln Delta uniform in [ln 0.001, ln 0.1]; B, C orthogonal with gain 1/3
(real and imaginary parts separately); biases uniform [0, 1].

Network: MIDI features (88 keys) held over each control frame (the paper's ZOH upsampling) -> SSM 88 -> 88 without skip
-> three SSM layers with skip narrowing 88 -> 20 -> a linear layer to the output channels (2 here: Pianoteq is stereo).
Size L: H = 128. Training runs the recurrence as a causal convolution with the kernel Lambda_d^k (FFT); inference can run
it sample by sample.

The paper does not state the MIDI encoding; here each key's channel is velocity / 127 while the key is down (as
DDSP-Piano's piano roll). No pedals (the first slice has none)."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _orth(rows, cols, gain):
    w = torch.empty(rows, cols)
    nn.init.orthogonal_(w, gain)
    return w


class SSMLayer(nn.Module):
    """``init``: "paper" (Piano-SSM's polar form and initialisation: every state decays within ~83 ms at 24 kHz) or
    "piano" (decay rate and frequency as separate parameters, as S4D and the LRU (Orvieto et al. 2023), initialised for
    long memory over the piano's ranges: decay times log-uniform 10 ms - 20 s, frequencies log-uniform 20 Hz - 11 kHz;
    the input gain normalised by sqrt(1 - |Lambda_d|^2) as the LRU's gamma). Either way the state starts at its bias
    equilibrium (what long silence leaves), so a window has no start-up transient."""

    def __init__(self, n_in, n_out, H, skip=True, init="paper", sr=24000):
        super().__init__()
        self.init = init
        if init == "paper":
            delta = torch.exp(torch.empty(H).uniform_(math.log(1e-3), math.log(1e-1)))
            lam = delta * torch.complex(torch.full((H,), -0.5), torch.linspace(0, H / 2, H))
            self.log_r = nn.Parameter(lam.abs().log())
            self.theta = nn.Parameter(lam.angle())
        else:
            tau = torch.exp(torch.empty(H).uniform_(math.log(0.01), math.log(20.0)))  # s
            f = torch.exp(torch.empty(H).uniform_(math.log(20.0), math.log(11000.0)))  # Hz
            self.log_decay = nn.Parameter(torch.log(1.0 / (tau * sr)))  # per sample
            self.omega = nn.Parameter(2 * math.pi * f / sr)  # rad per sample
        self.B_re = nn.Parameter(_orth(H, n_in, 1 / 3))
        self.B_im = nn.Parameter(_orth(H, n_in, 1 / 3))
        self.C_re = nn.Parameter(_orth(n_out, H, 1 / 3))
        self.C_im = nn.Parameter(_orth(n_out, H, 1 / 3))
        self.b = nn.Parameter(torch.rand(2, H))
        self.c = nn.Parameter(torch.rand(n_out))
        self.skip = nn.Parameter(torch.zeros(n_out, n_in)) if skip else None
        if skip:
            nn.init.xavier_uniform_(self.skip)

    def eigen(self):
        if self.init == "paper":
            lam = torch.polar(self.log_r.exp(), self.theta)
            return torch.complex(-lam.real.abs(), lam.imag)
        return torch.complex(-self.log_decay.exp(), self.omega)

    def forward(self, u, Ts=1.0):
        """``u[B, n_in, T]`` real -> ``[B, n_out, T]``."""
        T = u.shape[-1]
        lam = self.eigen() * Ts
        lam_d = torch.exp(lam)
        scale = (lam_d - 1) / lam  # ZOH (B and b)
        if self.init != "paper":  # the LRU's gamma: a slowly decaying state does not blow up
            scale = scale * torch.sqrt(1 - lam_d.abs() ** 2).clamp(min=1e-4)
        B = torch.complex(self.B_re, self.B_im) * scale[:, None]
        b = torch.complex(self.b[0], self.b[1]) * scale
        v = torch.einsum("hi,bit->bht", B, u.to(B.dtype)) + b[None, :, None]  # [B, H, T]
        k = torch.arange(T, device=u.device, dtype=torch.float32)
        K = torch.exp(lam[:, None] * k[None])  # [H, T]: Lambda_d^k
        n = 2 * T
        x = torch.fft.ifft(torch.fft.fft(v, n) * torch.fft.fft(K, n)[None], n)[..., :T]
        x0 = v[..., 0] / (1 - lam_d)  # the equilibrium for the window's first input held forever: long silence
        x = x + (K * lam_d[:, None])[None] * x0[..., None]
        C = torch.complex(self.C_re, self.C_im)
        y = torch.einsum("oh,bht->bot", C, x).real + self.c[None, :, None]
        out = torch.tanh(y)
        return out + torch.einsum("oi,bit->bot", self.skip, u) if self.skip is not None else out


class PianoSSM(nn.Module):
    def __init__(self, H=128, channels=2, widths=(88, 88, 64, 40, 20), init="paper"):
        super().__init__()
        self.layers = nn.ModuleList([SSMLayer(88, widths[1], H, skip=False, init=init)]
                                    + [SSMLayer(a, b, H, init=init) for a, b in zip(widths[1:-1], widths[2:])])
        self.out = nn.Linear(widths[-1], channels)

    def forward(self, roll, hop, Ts=1.0):
        """``roll[B, 88, frames]`` (velocity / 127 while down) -> audio ``[B, channels, frames * hop]``."""
        u = roll.repeat_interleave(hop, -1)  # zero-order hold to the audio rate
        for layer in self.layers:
            u = layer(u, Ts)
        return self.out(u.transpose(1, 2)).transpose(1, 2)


def smml(x, y, sr):
    """The paper's STFT-Mel-Mean loss, equal weights, per channel: (1) L1 of STFT magnitudes, window = 1 s (n_fft = sr),
    hop 100 ms; (2) mel STFT, ~46 ms window, ~5.8 ms hop, 128 mels: spectral convergence + L1 of log magnitudes
    (Steinmetz et al.'s Mel-STFT loss); (3) |E[x]^2 - E[y]^2| per example and channel."""
    B, C, T = x.shape
    xs, ys = x.reshape(B * C, T), y.reshape(B * C, T)
    w1 = torch.hann_window(sr, device=x.device)
    X1 = torch.stft(xs, sr, sr // 10, window=w1, return_complex=True).abs()
    Y1 = torch.stft(ys, sr, sr // 10, window=w1, return_complex=True).abs()
    l1 = (X1 - Y1).abs().mean()
    n2 = 1 << round(math.log2(0.046 * sr))
    w2 = torch.hann_window(n2, device=x.device)
    X2 = torch.stft(xs, n2, round(0.0058 * sr), window=w2, return_complex=True).abs()
    Y2 = torch.stft(ys, n2, round(0.0058 * sr), window=w2, return_complex=True).abs()
    mel = _mel(n2 // 2 + 1, sr, 128, x.device)
    Xm, Ym = mel @ X2, mel @ Y2
    sc = torch.linalg.norm(Ym - Xm, dim=(1, 2)) / (torch.linalg.norm(Ym, dim=(1, 2)) + 1e-7)
    lg = (torch.log(Xm + 1e-7) - torch.log(Ym + 1e-7)).abs().mean((1, 2))
    l2 = (sc + lg).mean()
    l3 = (xs.mean(1) ** 2 - ys.mean(1) ** 2).abs().mean()
    return l1 + l2 + l3, {"stft": float(l1), "mel": float(l2), "mean": float(l3)}


_MEL = {}


def _mel(n_freq, sr, n_mels, device):
    key = (n_freq, sr, n_mels, str(device))
    if key not in _MEL:  # triangular filters on the HTK mel scale (torchaudio's melscale_fbanks default), no norm
        mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
        f = torch.linspace(0, sr / 2, n_freq)
        m_pts = torch.linspace(mel(0.0), mel(sr / 2), n_mels + 2)
        f_pts = 700.0 * (10 ** (m_pts / 2595.0) - 1.0)
        lo, ce, hi = f_pts[:-2, None], f_pts[1:-1, None], f_pts[2:, None]
        fb = torch.clamp(torch.minimum((f[None] - lo) / (ce - lo), (hi - f[None]) / (hi - ce)), min=0)
        _MEL[key] = fb.to(device)  # [n_mels, n_freq]
    return _MEL[key]

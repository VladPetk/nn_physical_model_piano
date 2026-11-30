"""The analysis of a Pianoteq take into the oscillator-bank language's coordinates, on the GPU (docs/pianoteq.md 12-13).

``tonal``: the torch port of scripts/ceiling_trials.tonal (checked against it in scripts/vocoder_cache.py): per measured
partial an oscillator with its own exponential decay times a complex envelope changing no faster than ``bw`` Hz after
the note-on (mirrored there, zero before it), the partials fitted jointly by backfitting. Its render (V1) is the bank's
part of a note.

``band_levels``: the power of a signal in ERB-wide bands (1 ERB apart, 20 Hz - 11.5 kHz), averaged over 2.5 ms frames
(``hop`` samples): band filters in the frequency domain whose squared gains sum to one (raised-cosine overlaps between
neighbouring centres), so a band's power is that of the signal's own share. Returned in dB."""

import math

import numpy as np
import torch

SR, PRE = 24000, 0.05


def partials(mined, key, fmax=11500.0):
    """As scripts/ceiling_trials.partials: every partial of the stiff-string series up to fmax (B measured, or the
    nearest measured B scaled along the Rigaud curve)."""
    pk = mined["per_key"][str(key)]
    B = pk["B"] if pk.get("B") else None
    if B is None:
        from pianonn.calibration import rigaud_B
        near = min((int(k) for k, w in mined["per_key"].items() if w.get("B")), key=lambda k: abs(k - key))
        B = mined["per_key"][str(near)]["B"] * rigaud_B(key) / rigaud_B(near)
    f1 = 440.0 * 2 ** ((key - 69) / 12) * 2 ** (pk["cents"] / 1200)
    out, n = [], 1
    while True:
        f = f1 * n * math.sqrt((1 + B * n * n) / (1 + B))
        if f > fmax:
            return np.array(out)
        out.append(f)
        n += 1


def _lowpass_after_onset(e, i0, bw, sr=SR):
    """Zero-phase low-pass (bandwidth bw, raised-cosine edge) of complex envelopes e[..., T] over samples >= i0,
    mirrored at i0 so the level at the onset is kept and nothing leaks before it; zero before i0."""
    seg = e[..., i0:]
    ext = torch.cat([seg.flip(-1), seg], -1)
    L = ext.shape[-1]
    f = torch.fft.fftfreq(L, 1 / sr, device=e.device).abs()
    half, edge = bw / 2, bw / 8
    m = ((half + edge - f) / (2 * edge)).clamp(0, 1)
    m = (0.5 - 0.5 * torch.cos(math.pi * m)).to(e.real.dtype)
    sm = torch.fft.ifft(torch.fft.fft(ext, dim=-1) * m, dim=-1)[..., seg.shape[-1]:]
    out = torch.zeros_like(e)
    out[..., i0:] = sm
    return out


def _decays(x, freqs, t, sr):
    """Per partial: the exponential decay rate of its band's envelope (0.05 s until 50 dB below the peak) and the last
    time used; as scripts/ceiling_trials.tonal."""
    n = x.shape[-1]
    F = torch.fft.fft(x, dim=-1)
    f = torch.fft.fftfreq(n, 1 / sr, device=x.device).to(x.dtype)
    alphas, ends = [], []
    for i, fc in enumerate(freqs):
        sp = min([abs(fc - freqs[j]) for j in (i - 1, i + 1) if 0 <= j < len(freqs)] or [400.0])
        hw = min(0.45 * sp, 200.0)
        c = torch.fft.ifft(F * ((f > fc - hw) & (f < fc + hw)), dim=-1) * 2
        env = c.abs().mean(0)
        ok = (t >= 0.05) & (env > env.max() * 10 ** (-50 / 20))
        if int(ok.sum()) > 10:
            tt, ll = t[ok].double(), torch.log(env[ok].double() + 1e-30)
            slope = ((tt - tt.mean()) * (ll - ll.mean())).sum() / ((tt - tt.mean()) ** 2).sum()
            alphas.append(max(-float(slope), 0.0))
            ends.append(float(tt.max()))
        else:
            alphas.append(0.0)
            ends.append(float(t.max()))
    return alphas, ends


@torch.no_grad()
def tonal(x, freqs, bw=4.0, passes=4, sr=SR, pre=PRE, jacobi=0, chunk=24):
    """``x[C, n]`` (a tensor, the note-on at ``pre`` s) -> the projection [C, n] in x's dtype.

    ``jacobi=0``: the partials refitted one after another (Gauss-Seidel), as the validated numpy version. ``jacobi=k``:
    k passes in which every partial is refitted to the same residual at once (in chunks of ``chunk`` partials): far
    faster; the partials barely overlap (a few Hz of bandwidth, >= 27 Hz apart), so it converges to the same fit (the
    difference is measured in scripts/vocoder_cache.py)."""
    dev, dt = x.device, x.dtype
    n = x.shape[-1]
    t = torch.arange(n, device=dev, dtype=dt) / sr - pre
    i0 = int(round(pre * sr))
    alphas, ends = _decays(x, freqs, t, sr)
    if not jacobi:
        comps = [torch.zeros_like(x) for _ in freqs]
        r = x.clone()
        for _ in range(passes):
            for i, fc in enumerate(freqs):
                r += comps[i]
                g = torch.exp(alphas[i] * t.clamp(0, ends[i]))
                ph = torch.exp(-2j * math.pi * fc * t)
                e = _lowpass_after_onset(r * ph * g, i0, bw, sr)
                comps[i] = (2 * e * ph.conj() / g).real
                r -= comps[i]
        return x - r
    P = len(freqs)
    fc = torch.tensor(np.asarray(freqs), device=dev, dtype=dt)[:, None]
    al = torch.tensor(alphas, device=dev, dtype=dt)[:, None]
    en = torch.tensor(ends, device=dev, dtype=dt)[:, None]
    comps = torch.zeros(P, *x.shape, device=dev, dtype=dt)
    for _ in range(jacobi):
        r = x - comps.sum(0)
        for a in range(0, P, chunk):
            sl = slice(a, a + chunk)
            g = torch.exp(al[sl] * torch.minimum(t.clamp(min=0)[None], en[sl]))  # [p, n]
            ph = torch.exp(-2j * math.pi * fc[sl] * t[None])
            e = (r[None] + comps[sl]) * (ph * g)[:, None]
            e = _lowpass_after_onset(e, i0, bw, sr)
            comps[sl] = (2 * e * (ph.conj() / g)[:, None]).real
    return comps.sum(0)


def erb_bands(sr=SR, fmin=20.0, fmax=11500.0):
    """Band centres 1 ERB apart (Glasberg & Moore's ERB-number scale)."""
    e = lambda f: 21.4 * math.log10(1 + 0.00437 * f)
    inv = lambda E: (10 ** (E / 21.4) - 1) / 0.00437
    return np.array([inv(E) for E in np.arange(e(fmin), e(fmax) + 1e-9, 1.0)])


def band_filters(n, sr=SR, device="cpu"):
    """[n_bands, n // 2 + 1] amplitude gains on rfft bins; their squares sum to one between the first and last centre
    (and are one outside, in the edge bands)."""
    c = erb_bands(sr)
    f = np.fft.rfftfreq(n, 1 / sr)
    w = np.zeros((len(c), len(f)))
    for b in range(len(c)):
        lo = c[b - 1] if b > 0 else -1.0
        hi = c[b + 1] if b + 1 < len(c) else 1e9
        up = np.clip((f - lo) / (c[b] - lo), 0, 1) if b > 0 else (f <= c[b]).astype(float)
        dn = np.clip((hi - f) / (hi - c[b]), 0, 1) if b + 1 < len(c) else (f >= c[b]).astype(float)
        tri = np.where(f <= c[b], up, dn)
        if b == 0:
            tri = np.where(f <= c[b], 1.0, dn)
        if b == len(c) - 1:
            tri = np.where(f >= c[b], 1.0, up)
        w[b] = np.sin(0.5 * np.pi * tri)  # power-complementary: sin^2 + cos^2 across a crossover
    return torch.tensor(w, dtype=torch.float32, device=device)


@torch.no_grad()
def band_levels(x, hop=60, sr=SR):
    """``x[C, n]`` (n a multiple of hop) -> dB [C, n_bands, n // hop]: per band the mean power over each frame, from
    the band's analytic signal (its envelope, so a low band's level does not ripple at twice its frequency)."""
    x = x.to(torch.float32)
    C, n = x.shape
    W = band_filters(n, sr, x.device)
    X = torch.fft.rfft(x, dim=-1)  # [C, F]
    F_ = X.shape[-1]
    out = []
    for b in range(W.shape[0]):  # bands one at a time (memory)
        Z = torch.zeros(C, n, dtype=X.dtype, device=x.device)
        Z[:, :F_] = X * W[b]
        Z[:, 1:F_] *= 2
        if n % 2 == 0:
            Z[:, F_ - 1] /= 2
        z = torch.fft.ifft(Z, dim=-1)
        p = (z.abs() ** 2 / 2).reshape(C, n // hop, hop).mean(-1)
        out.append(p)
    return 10 * torch.log10(torch.stack(out, 1) + 1e-20)


_BW = {}


def band_power(x, hop=60, sr=SR):
    """Differentiable ``band_levels`` without the dB: ``x[..., T]`` -> the mean power per ``hop`` frame of each ERB band's
    analytic signal, ``[..., n_bands, T // hop]`` (T cut to a multiple of hop)."""
    T = x.shape[-1] // hop * hop
    x = x[..., :T]
    key = (T, str(x.device))
    if key not in _BW:
        _BW[key] = band_filters(T, sr, x.device)
    W = _BW[key]
    X = torch.fft.rfft(x, dim=-1)
    F_ = X.shape[-1]
    lead = x.shape[:-1]
    out = []
    for b in range(W.shape[0]):
        Z = torch.zeros(*lead, T, dtype=X.dtype, device=x.device)
        Z[..., :F_] = X * W[b]
        Z[..., 1:F_] = Z[..., 1:F_] * 2
        if T % 2 == 0:
            Z[..., F_ - 1] = Z[..., F_ - 1] / 2
        z = torch.fft.ifft(Z, dim=-1)
        out.append((z.real ** 2 + z.imag ** 2).reshape(*lead, T // hop, hop).mean(-1) / 2)
    return torch.stack(out, -2)

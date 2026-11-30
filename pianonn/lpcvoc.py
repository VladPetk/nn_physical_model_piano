"""The LPCNet-style vocoder for piano (docs/likelihood.md 14): features, forward linear prediction, the mu-law
excitation and the training-time closed loop. The model itself is pianonn/lpcvoc_model.py.

Per 5 ms frame and channel: log band energies of the pre-emphasised audio (20 bands to 12 kHz; LPCNet's 18 edges
extended), from a window that ends at the frame's end and weighs its newest samples fully (T1: a symmetric window
there under-reads attacks by 10 dB); from them an order-16 predictor (PSD -> autocorrelation -> Levinson; stable by
construction) and the expected excitation rms. The excitation e_t = s_t - p_t, divided by GAIN_K x that rms, is
coded as one of 256 mu-law levels. The predictor never sees the output: there is no loop through its coefficients.

Training targets come from a closed loop (LPCNet 1903.12087 Sec. 4 / Fig. 3): the past the network and the predictor
see is the signal rebuilt on the mu-law grid, with Laplace noise added to the excitation's index inside the loop; the
target is the clean signal's excitation relative to that past.
"""

import math

import numpy as np

SR, HOP, WIN = 24000, 120, 480
PRE = 0.85
EDGES_HZ = np.array([0, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 2000, 2400, 2800, 3200, 4000, 4800, 5600, 6800,
                     8000, 9600, 12000], np.float64)
NBANDS = len(EDGES_HZ)
ORDER = 16
GAIN_K = 8.0
MU = 255.0
LOG1P_MU = math.log1p(MU)
NOISE_FLOOR, LAG_HZ = 1e-4, 40.0


def preemph(x, axis=0):
    """y_t = x_t - PRE x_{t-1} along ``axis`` (x_{-1} = 0)."""
    x = np.asarray(x, np.float64)
    y = x.copy()
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(1, None)
    sl2 = list(sl)
    sl2[axis] = slice(None, -1)
    y[tuple(sl)] -= PRE * x[tuple(sl2)]
    return y


def deemph(y, axis=0):
    from scipy.signal import lfilter
    return lfilter([1.0], [1.0, -PRE], np.asarray(y, np.float64), axis=axis)


def feature_window():
    """Rising half-Hann over the WIN - HOP samples before the frame, flat over the frame itself."""
    return np.concatenate([np.hanning(2 * (WIN - HOP) + 2)[1:WIN - HOP + 1], np.ones(HOP)])


def _band_matrix():
    nb = WIN // 2 + 1
    hz = np.arange(nb) * SR / WIN
    W = np.zeros((NBANDS, nb))
    for i in range(NBANDS - 1):
        lo, hi = EDGES_HZ[i], EDGES_HZ[i + 1]
        m = (hz >= lo) & (hz < hi)
        fr = (hz[m] - lo) / (hi - lo)
        W[i, m] += 1 - fr
        W[i + 1, m] += fr
    W[NBANDS - 1, hz >= EDGES_HZ[-1]] = 1.0
    return W / W.sum(1, keepdims=True)


_BM = _band_matrix()
_W = feature_window()


def band_energies(s, past=None):
    """Pre-emphasised signal ``s[T]`` -> mean power per bin around each band edge ``[T // HOP, NBANDS]``; frame f's
    window covers the WIN samples ending at (f + 1) HOP. ``past``: the WIN - HOP samples before s (zeros if None)."""
    s = np.asarray(s, np.float64)
    nf = len(s) // HOP
    pre = np.zeros(WIN - HOP) if past is None else np.asarray(past, np.float64)[-(WIN - HOP):]
    pad = np.concatenate([pre, s])
    idx = (np.arange(nf) * HOP)[:, None] + np.arange(WIN)[None]  # pad index of frame f's window: f HOP .. f HOP + WIN
    X = np.fft.rfft(pad[idx] * _W[None], axis=1)
    P = (np.abs(X) ** 2) / (_W ** 2).sum()
    return P @ _BM.T


def lpc_from_bands(E):
    """Band powers ``[n, NBANDS]`` -> predictor ``a[n, ORDER]`` (s_t ~ sum_k a_k s_{t-k}) and the predicted excitation
    power ``[n]``: PSD linear between edges, its autocorrelation, a -40 dB white floor, a Gaussian lag window, Levinson
    (the autocorrelation method: minimum phase)."""
    hz = np.arange(WIN // 2 + 1) * SR / WIN
    P = np.stack([np.interp(hz, EDGES_HZ, e) for e in np.atleast_2d(E)])
    r = np.fft.irfft(P, n=WIN, axis=1)[:, :ORDER + 1]
    r[:, 0] *= 1 + NOISE_FLOOR
    r = r * np.exp(-0.5 * (2 * np.pi * LAG_HZ * np.arange(ORDER + 1) / SR) ** 2)[None]
    n = len(r)
    A = np.zeros((n, ORDER + 1))
    A[:, 0] = 1.0
    err = r[:, 0].copy()
    for i in range(1, ORDER + 1):
        acc = r[:, i] + (A[:, 1:i] * r[:, i - 1:0:-1]).sum(1)
        k = -acc / np.maximum(err, 1e-30)
        An = A.copy()
        An[:, 1:i] = A[:, 1:i] + k[:, None] * A[:, i - 1:0:-1]
        An[:, i] = k
        A = An
        err = err * (1 - k * k)
    return -A[:, 1:], np.maximum(err, 1e-30)


def mulaw_index(u):
    """u (any real) -> the nearest of the 256 mu-law levels of [-1, 1], as int 0..255."""
    u = np.clip(np.asarray(u, np.float64), -1, 1)
    y = np.sign(u) * np.log1p(MU * np.abs(u)) / LOG1P_MU
    return np.clip(np.round((y + 1) * 127.5), 0, 255).astype(np.int64)


_LEVELS = None


def mulaw_value(i):
    """Index 0..255 -> its value in [-1, 1]."""
    global _LEVELS
    if _LEVELS is None:
        yq = np.arange(256) / 127.5 - 1
        _LEVELS = np.sign(yq) * np.expm1(np.abs(yq) * LOG1P_MU) / MU
    return _LEVELS[np.asarray(i)]


def log_features(E):
    """Band powers -> the network's band features: log10, offset and scaled to O(1) for -90 .. 0 dBFS."""
    return ((np.log10(np.maximum(E, 1e-12)) + 6.0) / 3.0).astype(np.float32)


def analyse(x, past=None):
    """Audio ``x[T, C]`` (T a multiple of HOP) -> per channel: pre-emphasised ``s[T, C]``, band features
    ``[T // HOP, C, NBANDS]``, predictor ``a[T // HOP, C, ORDER]``, excitation scale ``g[T // HOP, C]``.
    ``past[WIN - HOP + ORDER.., C]``: the audio before x (its pre-emphasis and the first frames' windows)."""
    x = np.asarray(x, np.float64)
    T, C = x.shape
    if past is not None:
        full = preemph(np.concatenate([past, x], 0))
        sp, s = full[:len(past)], full[len(past):]
    else:
        sp, s = None, preemph(x)
    feats, A, G = [], [], []
    for c in range(C):
        E = band_energies(s[:, c], None if sp is None else sp[:, c])
        a, err = lpc_from_bands(E)
        feats.append(log_features(E)), A.append(a), G.append(GAIN_K * np.sqrt(err))
    return s, np.stack(feats, 1), np.stack(A, 1), np.stack(G, 1), sp


def closed_loop(s, a, g, s_init=None, noise=None, rng=None):
    """The training-time loop, vectorised over rows. ``s[R, T]`` the clean pre-emphasised signal, ``a[R, nf, ORDER]``,
    ``g[R, nf]``; ``s_init[R, ORDER]`` the samples before (oldest first; zeros if None); ``noise[R]`` the Laplace scale
    in mu-law index steps added to the excitation's index inside the loop (0: the grid only).
    Returns int64 arrays ``[R, T]``: the target index (the clean excitation re the loop's prediction), the index used
    in the loop (target + noise), the loop signal's mu-law index s^_t, the prediction's mu-law index p_t; and the loop
    signal ``s_hat[R, T]`` and prediction ``p[R, T]`` (floats). In free running the index used is the sampled one."""
    R, T = s.shape
    P = a.shape[2]
    sh = np.zeros((R, T + P))
    if s_init is not None:
        sh[:, :P] = s_init
    rng = rng or np.random.default_rng()
    tgt = np.zeros((R, T), np.int64)
    used = np.zeros((R, T), np.int64)
    pv = np.zeros((R, T))
    lv = mulaw_value(np.arange(256))
    rows = np.arange(R)
    nz = None if noise is None else np.asarray(noise, np.float64)
    for t in range(T):
        f = t // HOP
        p = np.einsum("rk,rk->r", a[:, f, ::-1], sh[:, t:t + P])  # a_1 multiplies s_{t-1}
        gf = g[:, f]
        it = mulaw_index((s[:, t] - p) / gf)
        tgt[:, t] = it
        if nz is not None:
            lap = rng.laplace(0.0, 1.0, R) * nz
            iu = np.clip(it + np.round(lap).astype(np.int64), 0, 255)
        else:
            iu = it
        used[:, t] = iu
        pv[:, t] = p
        sh[:, t + P] = p + gf * lv[iu]
    s_hat = sh[:, P:]
    return tgt, used, mulaw_index(s_hat), mulaw_index(pv), s_hat, pv


def marginal_bits(idx):
    """Entropy (bits) of the empirical distribution of indices: the baseline a model must go under."""
    c = np.bincount(np.asarray(idx).ravel(), minlength=256).astype(np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())

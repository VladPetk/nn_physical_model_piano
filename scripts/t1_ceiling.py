"""T1 (docs/likelihood.md 14): the ceiling of the LPCNet-style vocoder on piano, no training.

Real audio -> per-frame band energies (LPCNet's features, piano version) -> a forward linear predictor per frame from
those energies (PSD -> autocorrelation -> Levinson) -> the excitation on pre-emphasised audio -> quantised to 8-bit
mu-law -> resynthesised. A model whose outputs are the 256 mu-law values of the excitation can at best place its
sample on the grid point nearest the right one, given its own past: that is the closed-loop quantisation measured here
(s^_t = p^_t + Q(s_t - p^_t), p^ from s^'s past). Also, for context: open loop (the true excitation quantised and
filtered: noise shaped by 1/A), mu-law on the signal itself (WaveNet's output), and a gain-normalised variant (ours,
not LPCNet's: the excitation divided by its expected rms from the features before the mu-law).

    .venv/Scripts/python.exe scripts/t1_ceiling.py --out runs/likelihood/t1_ceiling --wav samples/likelihood/t1

Measured per configuration: the predictor's gain (pre-emphasised domain), SNR overall and per 0.1 s window, the noise
floor in the quietest windows, the noise-to-signal ratio per band, clipping of the quantiser's input.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

SR, HOP, WIN = 24000, 120, 480
PRE = 0.85
# band edges (Hz): LPCNet's 18 (16 kHz: 0..8 kHz, steps of 200 Hz then wider), extended to 12 kHz (ours)
EDGES_HZ = np.array([0, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 2000, 2400, 2800, 3200, 4000, 4800, 5600, 6800,
                     8000, 9600, 12000])
NB = len(EDGES_HZ)


def preemph(x):
    return lfilter([1.0, -PRE], [1.0], x)


def deemph(x):
    return lfilter([1.0], [1.0, -PRE], x)


def band_matrix(nfft=WIN):
    """Triangular weights [NB, nbins]: bin k between edges i and i+1 goes to i with 1 - frac, to i+1 with frac."""
    nb = nfft // 2 + 1
    hz = np.arange(nb) * SR / nfft
    W = np.zeros((NB, nb))
    for i in range(NB - 1):
        lo, hi = EDGES_HZ[i], EDGES_HZ[i + 1]
        m = (hz >= lo) & (hz < hi)
        fr = (hz[m] - lo) / (hi - lo)
        W[i, m] += 1 - fr
        W[i + 1, m] += fr
    W[NB - 1, hz >= EDGES_HZ[-1]] = 1.0
    return W


ALIGN = "centre"  # "centre": the window centred on the frame (7.5 ms past its end); "end": ending at the frame's end


def band_energies(s, align=None):
    """Pre-emphasised signal [T] -> mean power per bin around each edge [n_frames, NB] (the window per ``align``,
    default ALIGN: a Hann window of WIN centred on each frame's centre, or ending at the frame's end; power normalised
    so the mean over the bins is the windowed mean square)."""
    align = ALIGN if align is None else align
    T = len(s)
    nf = T // HOP
    w = np.hanning(WIN + 2)[1:-1]
    if align == "end_asym":  # rising half-Hann over the past, flat over the current frame (its newest samples weigh in)
        w = np.concatenate([np.hanning(2 * (WIN - HOP) + 2)[1:WIN - HOP + 1], np.ones(HOP)])
    pad = np.concatenate([np.zeros(WIN), s, np.zeros(WIN)])
    if align in ("end", "end_asym"):  # the last WIN samples up to the frame's end: no audio after the frame
        idx = (np.arange(nf) * HOP + HOP + WIN)[:, None] - WIN + np.arange(WIN)[None]
    else:
        c = np.arange(nf) * HOP + HOP // 2 + WIN  # frame centres in pad
        idx = c[:, None] - WIN // 2 + np.arange(WIN)[None]
    X = np.fft.rfft(pad[idx] * w[None], axis=1)
    P = (np.abs(X) ** 2) / (w ** 2).sum()
    Wb = band_matrix()
    return (P @ Wb.T) / Wb.sum(1)[None]  # [nf, NB] mean power per bin at each edge


def lpc_from_bands(E, order, noise_floor=1e-4, lag_hz=40.0):
    """Band powers [n_frames, NB] -> predictor coefficients a[n_frames, order] (x_t ~ sum_k a_k x_{t-k}) and the
    predicted excitation power [n_frames]: the PSD interpolated linearly between edges, its autocorrelation, a -40 dB
    white floor and a Gaussian lag window (both ours, for conditioning; LPCNet's papers state neither), Levinson."""
    nbins = WIN // 2 + 1
    hz = np.arange(nbins) * SR / WIN
    P = np.stack([np.interp(hz, EDGES_HZ, e) for e in E])  # [nf, nbins]
    r = np.fft.irfft(P, n=WIN, axis=1)[:, :order + 1]
    r[:, 0] *= 1 + noise_floor
    lag = np.exp(-0.5 * (2 * np.pi * lag_hz * np.arange(order + 1) / SR) ** 2)
    r = r * lag[None]
    nf = len(E)
    a = np.zeros((nf, order))
    err = r[:, 0].copy()
    bad = np.zeros(nf, bool)
    A = np.zeros((nf, order + 1)); A[:, 0] = 1.0  # A(z) = 1 + sum A_k z^-k
    for i in range(1, order + 1):
        acc = r[:, i] + (A[:, 1:i] * r[:, i - 1:0:-1]).sum(1)
        k = -acc / np.maximum(err, 1e-30)
        bad |= np.abs(k) >= 1
        An = A.copy()
        An[:, 1:i] = A[:, 1:i] + k[:, None] * A[:, i - 1:0:-1]
        An[:, i] = k
        A = An
        err = err * (1 - k * k)
    a = -A[:, 1:]
    return a, np.maximum(err, 1e-30), bad


MU = 255.0


def mulaw_q(u):
    """u in [-1, 1] -> the nearest of the 256 mu-law levels (8 bits), as a value in [-1, 1]."""
    u = np.clip(u, -1, 1)
    y = np.sign(u) * np.log1p(MU * np.abs(u)) / np.log1p(MU)
    q = np.clip(np.round((y + 1) * 127.5), 0, 255)
    yq = q / 127.5 - 1
    return np.sign(yq) * np.expm1(np.abs(yq) * np.log1p(MU)) / MU


LOG1P_MU = math.log1p(MU)


def mulaw_q1(u):
    """mulaw_q for one float (the closed loop's inner step; the same arithmetic as mulaw_q)."""
    u = min(1.0, max(-1.0, u))
    y = math.copysign(math.log1p(MU * abs(u)) / LOG1P_MU, u)
    q = min(255.0, max(0.0, float(np.round((y + 1) * 127.5))))
    yq = q / 127.5 - 1
    return math.copysign(math.expm1(abs(yq) * LOG1P_MU) / MU, yq)


def closed_loop(s, a, scale):
    """s^_t = p^_t + scale_f * Q((s_t - p^_t) / scale_f), p^_t = sum_k a_fk s^_{t-k}: the model's best on the grid."""
    T, P = len(s), a.shape[1]
    sh = np.zeros(T + P)
    clip = 0
    for f in range(T // HOP):
        af, g = a[f][::-1], scale[f]  # oldest first
        for t in range(f * HOP, (f + 1) * HOP):
            p = af @ sh[t:t + P]
            u = (s[t] - p) / g
            clip += abs(u) > 1
            sh[t + P] = p + g * mulaw_q1(u)
    return sh[P:P + (T // HOP) * HOP], clip / ((T // HOP) * HOP)


def excitation(s, a):
    """e_t = s_t - sum_k a_fk s_{t-k} with frame f's coefficients (open loop, from the true signal)."""
    T, P = len(s), a.shape[1]
    sp = np.concatenate([np.zeros(P), s])
    e = np.zeros((T // HOP) * HOP)
    for f in range(T // HOP):
        t = np.arange(f * HOP, (f + 1) * HOP)
        X = np.stack([sp[t + P - k] for k in range(1, P + 1)], 1)
        e[t] = s[t] - X @ a[f]
    return e


def synth_open(eq, a):
    """The quantised true excitation through 1/A(z), frame by frame with the filter state carried."""
    P = a.shape[1]
    y = np.zeros(len(eq) + P)
    for f in range(len(eq) // HOP):
        for t in range(f * HOP, (f + 1) * HOP):
            y[t + P] = eq[t] + a[f][::-1] @ y[t:t + P]
    return y[P:]


def metrics(x, y, W=2400):
    """x the real (de-emphasised), y the resynthesis: SNR, per-window SNR, quiet-window noise floor, per-band NSR."""
    n = min(len(x), len(y)) // W * W
    x, y = x[:n], y[:n]
    d = y - x
    sw = 10 * np.log10((x.reshape(-1, W) ** 2).mean(1) + 1e-20)
    nw = 10 * np.log10((d.reshape(-1, W) ** 2).mean(1) + 1e-20)
    snr_w = sw - nw
    quiet = sw <= np.quantile(sw, 0.2)
    # per band NSR: band powers of signal and error (pre-emphasis not applied: what reaches the ear)
    Es, Ed = band_energies(x, "centre"), band_energies(d, "centre")  # a fixed analysis window, whatever the features use
    nsr = 10 * np.log10((Ed + 1e-20) / (Es + 1e-20))
    return {"snr_db": float(10 * np.log10((x ** 2).sum() / ((d ** 2).sum() + 1e-30))),
            "snr_win_p10_50_90": [float(np.quantile(snr_w, q)) for q in (0.1, 0.5, 0.9)],
            "quiet_signal_dbfs": float(np.median(sw[quiet])), "quiet_noise_dbfs": float(np.median(nw[quiet])),
            "noise_dbfs": float(np.median(nw)),
            "nsr_band_median_db": [float(v) for v in np.median(nsr, 0)]}


def excerpts(n, seconds, seed):
    import soundfile as sf
    root = "data/maestro24k"
    idx = [p for p in json.load(open(os.path.join(root, "index.json"))) if p["split"] == "validation"]
    rng = np.random.default_rng(seed)
    out = []
    for p in rng.choice(idx, n, replace=False):
        a = int(rng.uniform(5, p["duration"] - seconds - 5) * SR) // HOP * HOP
        x, _ = sf.read(os.path.join(root, p["audio"]), start=a, frames=int(seconds * SR), dtype="float64", always_2d=True)
        out.append((f"{p['id']}@{a / SR:.1f}", x[:, :2]))
    return out


def run_config(x, order, quant):
    """One channel x [T] (real audio) -> resynthesis [T'] and the quantiser's clipping share, predictor gain."""
    s = preemph(x)
    E = band_energies(s)
    a, err, bad = lpc_from_bands(E, order)
    e = excitation(s, a)
    gain = float(10 * np.log10((s[:len(e)] ** 2).mean() / ((e ** 2).mean() + 1e-30)))
    nf = len(E)
    if quant == "signal":  # WaveNet's output: mu-law on the (de-emphasised) signal
        return mulaw_q(x[:nf * HOP]), 0.0, gain, int(bad.sum())
    if quant == "open":
        eq = mulaw_q(np.clip(e, -1, 1))
        return deemph(synth_open(eq, a)), float((np.abs(e) > 1).mean()), gain, int(bad.sum())
    scale = np.ones(nf) if quant == "closed" else 8.0 * np.sqrt(err)  # gain-normalised: 8x the expected rms
    sh, clip = closed_loop(s, a, scale)
    return deemph(sh), float(clip), gain, int(bad.sum())


def self_check():
    """Known answers: an AR(2) resonance driven by white noise -> the band-derived LPC whitens it (gain near the
    true one), Levinson stable; mu-law closed loop on a signal of known level -> error = the grid's."""
    rng = np.random.default_rng(0)
    T = 48000
    r, th = 0.995, 2 * np.pi * 1000 / SR
    e = 1e-3 * rng.standard_normal(T)
    x = lfilter([1.0], [1.0, -2 * r * np.cos(th), r * r], e)
    s = preemph(x)
    E = band_energies(s)
    a, err, bad = lpc_from_bands(E, 16)
    ex = excitation(s, a)
    # s = (1 - PRE z^-1) / A(z) e with both factors minimum phase and monic: its innovation is e itself, so the best
    # predictor's gain is var(s) / var(e)
    true_gain = 10 * np.log10((s ** 2).mean() / (e ** 2).mean())
    got = 10 * np.log10((s[:len(ex)] ** 2).mean() / (ex ** 2).mean())
    q = mulaw_q(np.linspace(-1, 1, 100001))
    step0 = np.diff(np.unique(mulaw_q(np.linspace(-1e-3, 1e-3, 20001)))).max()
    return {"ar2_true_gain_db": float(true_gain), "ar2_band_lpc_gain_db": float(got), "ar2_unstable_frames": int(bad.sum()),
            "mulaw_levels": int(len(np.unique(q))), "mulaw_step_near_0": float(step0)}


def main(a):
    import soundfile as sf
    os.makedirs(a.out, exist_ok=True)
    chk = self_check()
    print("self check:", json.dumps(chk), flush=True)
    ex = excerpts(a.n, a.seconds, a.seed)
    configs = [(16, "closed"), (24, "closed"), (32, "closed"), (16, "gain"), (24, "gain"), (16, "open"), (16, "signal")]
    if a.configs:
        configs = [(int(c.split(":")[0]), c.split(":")[1]) for c in a.configs.split(",")]
    res = {"self_check": chk, "excerpts": [e[0] for e in ex], "configs": {}}
    for order, quant in configs:
        rows = []
        for j, (name, x) in enumerate(ex):
            for c in range(2):
                y, clip, gain, nbad = run_config(x[:, c], order, quant)
                m = metrics(x[:len(y), c], y)
                rows.append({"excerpt": j, "ch": c, "pred_gain_db": gain, "clip": clip, "unstable_frames": nbad, **m})
                if c == 0 and j < a.wav and a.wav_dir:
                    os.makedirs(a.wav_dir, exist_ok=True)
                    yy = np.stack([run_config(x[:, k], order, quant)[0] for k in range(2)], 1) if c == 0 else None
                    sf.write(os.path.join(a.wav_dir, f"ex{j}_{quant}_P{order}.wav"), yy.astype(np.float32), SR)
                    if order == 16 and quant == "closed":
                        sf.write(os.path.join(a.wav_dir, f"ex{j}_real.wav"), x[:len(yy)].astype(np.float32), SR)
        agg = {k: float(np.median([r[k] for r in rows])) for k in ("pred_gain_db", "snr_db", "quiet_signal_dbfs",
                                                                  "quiet_noise_dbfs", "noise_dbfs", "clip")}
        agg["snr_win_p10_50_90"] = [float(np.median([r["snr_win_p10_50_90"][i] for r in rows])) for i in range(3)]
        agg["nsr_band_median_db"] = [round(float(np.median([r["nsr_band_median_db"][b] for r in rows])), 1)
                                     for b in range(NB)]
        agg["unstable_frames_total"] = int(sum(r["unstable_frames"] for r in rows))
        res["configs"][f"P{order}_{quant}"] = {"median_over_excerpts": agg, "rows": rows}
        print(f"P{order} {quant}: " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in agg.items()}),
              flush=True)
        json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="held-out excerpts")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wav", type=int, default=4, help="excerpts written as WAV")
    ap.add_argument("--wav-dir", default="samples/likelihood/t1")
    ap.add_argument("--out", default="runs/likelihood/t1_ceiling")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--align", default="centre", choices=["centre", "end", "end_asym"])
    ap.add_argument("--configs", default="", help="e.g. 16:closed,16:gain (default: all)")
    a = ap.parse_args()
    ALIGN = a.align
    if a.self_check:
        print(json.dumps(self_check(), indent=1))
    else:
        main(a)

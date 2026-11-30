"""The oscillator-bank language's ceiling on single Pianoteq notes, as blind listening trials (docs/pianoteq.md 12).

Per note (main set, velocity --vel, take 0; 50 ms before the note-on, --seconds long), three versions:
  V1 tonal: the take projected onto "a damped oscillator at every measured partial (B and tuning from
     runs/pianoteq/measure/mined.json; up to 11.5 kHz) times an envelope changing no faster than bw" (see tonal()).
  V2 V1 + noise shaped to the residual (take - V1): white noise given the residual's 1/3-octave band levels per STFT
     frame (1024 / 256), i.e. the best case of a band-envelope noise model.
  V3 V2 with the first 50 ms after the note-on replaced by the take itself (the best case of a transient generator).
Trials: "A then B", one of them the take; calibration trials: the take against take 1 of the same strike. The answer
key goes to key.json; the listener answers per trial which is Pianoteq (A / B / ?) and whether the other is good.
Reported: the energy of each part re the take.

    python scripts/ceiling_trials.py --out samples/ceiling
"""
import argparse
import json
import math
import os

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SR, PRE = 24000, 0.05


def partials(mined, key, fmax=11500.0):
    """As scripts/pianoteq_eval.partial_freqs (unmeasured keys: the nearest measured B scaled along the Rigaud curve),
    every partial up to fmax."""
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


def _lowpass_after_onset(e, i0, bw):
    """Zero-phase low-pass (bandwidth bw, raised-cosine edge) of the complex envelope e[..., T] over samples >= i0,
    mirrored at i0 so the level at the onset is kept and nothing leaks before it; zero before i0."""
    seg = e[..., i0:]
    ext = np.concatenate([seg[..., ::-1], seg], -1)
    L = ext.shape[-1]
    f = np.abs(np.fft.fftfreq(L, 1 / SR))
    half, edge = bw / 2, bw / 8
    m = np.clip((half + edge - f) / (2 * edge), 0, 1)
    m = 0.5 - 0.5 * np.cos(np.pi * m)
    sm = np.fft.ifft(np.fft.fft(ext, axis=-1) * m, axis=-1)[..., seg.shape[-1]:]
    out = np.zeros_like(e)
    out[..., i0:] = sm
    return out


def tonal(x, freqs, bw, passes=4):
    """The take projected onto the design's tonal language: per partial, an oscillator at the measured frequency
    starting at the note-on, with its own exponential decay times a complex envelope changing no faster than bw after
    the onset (its level at the onset is free: the strike). Per partial projector: demodulate, remove the decay, low-pass
    after the onset (mirrored there), restore; the partials fitted jointly by backfitting (each refitted to what the
    others leave, ``passes`` times), which converges to the least-squares fit of their sum. The decay rate is fitted
    once per partial from its band's envelope (0.05 s until 50 dB below the peak)."""
    n = x.shape[-1]
    t = np.arange(n) / SR - PRE
    i0 = int(round(PRE * SR))
    F = np.fft.fft(x, axis=-1)
    f = np.fft.fftfreq(n, 1 / SR)
    alphas, ends = [], []
    for i, fc in enumerate(freqs):
        sp = min([abs(fc - freqs[j]) for j in (i - 1, i + 1) if 0 <= j < len(freqs)] or [400.0])
        hw = min(0.45 * sp, 200.0)
        c = np.fft.ifft(F * ((f > fc - hw) & (f < fc + hw)), axis=-1) * 2
        env = np.abs(c).mean(0)
        ok = (t >= 0.05) & (env > env.max() * 10 ** (-50 / 20))
        if ok.sum() > 10:
            alphas.append(max(-np.polyfit(t[ok], np.log(env[ok] + 1e-30), 1)[0], 0.0))
            ends.append(t[ok].max())
        else:
            alphas.append(0.0)
            ends.append(t.max())
    comps = [np.zeros_like(x) for _ in freqs]
    r = x.astype(np.float64).copy()
    for _ in range(passes):
        for i, fc in enumerate(freqs):
            r += comps[i]
            g = np.exp(alphas[i] * np.clip(t, 0, ends[i]))
            e = r * np.exp(-2j * np.pi * fc * t) * g  # demodulated, decay removed
            e = _lowpass_after_onset(e, i0, bw)
            comps[i] = (2 * e * np.exp(2j * np.pi * fc * t) / g).real
            r -= comps[i]
    return x - r


def shaped_noise(r, seed):
    n, hop = 1024, 256
    w = np.hanning(n)
    def stft(y):
        y = np.pad(y, (n // 2, n // 2))
        fr = np.lib.stride_tricks.sliding_window_view(y, n)[::hop] * w
        return np.fft.rfft(fr, axis=1)
    def istft(S, length):
        fr = np.fft.irfft(S, n, axis=1) * w
        out = np.zeros(length + n)
        norm = np.zeros(length + n)
        for i, f_ in enumerate(fr):
            out[i * hop:i * hop + n] += f_
            norm[i * hop:i * hop + n] += w ** 2
        return (out / np.maximum(norm, 1e-8))[n // 2:n // 2 + length]
    f = np.fft.rfftfreq(n, 1 / SR)
    idx = np.clip(np.round(3 * np.log2(np.maximum(f, 1e-9) / 25)), 0, None).astype(int)  # every bin in a 1/3-octave band
    bands = [idx == b for b in np.unique(idx)]
    rng = np.random.default_rng(seed)
    out = []
    for ch in range(r.shape[0]):
        R = stft(r[ch])
        N = stft(rng.standard_normal(r.shape[1]))
        for m in bands:
            if m.any():
                er = (np.abs(R[:, m]) ** 2).mean(1, keepdims=True)
                en = (np.abs(N[:, m]) ** 2).mean(1, keepdims=True)
                N[:, m] *= np.sqrt(er / np.maximum(en, 1e-30))
        out.append(istft(N, r.shape[1]))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/pianoteq/steinway_d_dry")
    ap.add_argument("--keys", type=int, nargs="+", default=[21, 36, 60, 84, 108])
    ap.add_argument("--vel", type=int, default=70)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--bw", type=float, default=4.0, help="Hz: how fast the partials' amplitudes may change")
    ap.add_argument("--seed", type=int, default=1, help="the trial order (change it once a key has been seen)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    mined = json.load(open("runs/pianoteq/measure/mined.json"))
    rows = json.load(open(os.path.join(args.root, "index.json")))
    n = int(args.seconds * SR)
    rng = np.random.default_rng(args.seed)
    trials, report = [], []
    for key in args.keys:
        tk = sorted([r for r in rows if r["set"] == "main" and r["key"] == key and r["vel"] == args.vel], key=lambda r: r["take"])
        def cut(r):
            x = sf.read(os.path.join(args.root, r["file"]), dtype="float64", always_2d=True, start=r["start"], frames=r["length"])[0].T
            a = r["note_on"] - int(PRE * SR)
            y = x[:, a:a + n]
            return np.pad(y, ((0, 0), (0, n - y.shape[1])))
        x, x2 = cut(tk[0]), cut(tk[1])
        fr = partials(mined, key)
        v1 = tonal(x, fr, args.bw)
        res = x - v1
        t = np.arange(n) / SR - PRE
        noise = shaped_noise(res, key) * (t >= 0)  # note-attached: from the note-on
        v2 = v1 + noise
        w = np.clip((t - 0.045) / 0.01, 0, 1)  # the take itself until 45-55 ms after the note-on
        w = np.where(t < 0, 0.0, w)  # before the onset: the take (silence)
        v3 = (1 - w) * x + w * v2
        e = lambda y: 10 * np.log10((y ** 2).sum() / (x ** 2).sum() + 1e-30)
        rec = {"key": key, "partials": len(fr), "tonal_db": e(v1), "residual_db": e(res),
               "residual_after_50ms_db": e(res * (t > 0.05))}
        report.append(rec)
        print(f"MIDI {key}: {len(fr)} partials; tonal part {rec['tonal_db']:+.1f} dB re the take, residual "
              f"{rec['residual_db']:+.1f} dB ({rec['residual_after_50ms_db']:+.1f} after 50 ms)", flush=True)
        for name, v in (("V1 tonal", v1), ("V2 +noise", v2), ("V3 +exact attack", v3), ("calibration: take 1", x2)):
            trials.append((key, name, v, x))
    order = rng.permutation(len(trials))
    gap = np.zeros((2, int(0.8 * SR)))
    key_out = []
    for i, j in enumerate(order, 1):
        k, name, v, x = trials[j]
        a_is_ref = bool(rng.integers(2))
        a, b = (x, v) if a_is_ref else (v, x)
        y = np.concatenate([a, gap, b], 1)
        peak = np.abs(y).max()
        sf.write(os.path.join(args.out, f"trial{i:02d}.wav"), (y / max(peak, 1.0)).T.astype(np.float32), SR)
        key_out.append({"trial": i, "key": k, "version": name, "pianoteq_is": "A" if a_is_ref else "B"})
    json.dump({"bw_hz": args.bw, "vel": args.vel, "trials": key_out, "energies": report},
              open(os.path.join(args.out, "key.json"), "w"), indent=1)
    print(f"{len(key_out)} trials written to {args.out}; the key is in key.json (do not open it before answering)")


if __name__ == "__main__":
    main()

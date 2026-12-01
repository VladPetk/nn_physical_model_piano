"""Grown synth, step 4 (docs/grown_synth.md): MAESTRO against Pianoteq through the same plain bank. CPU only.

    python scripts/grown_step4.py

The instrument's 12 excerpts (4 s of context + 8 s; the same MIDI), MAESTRO's recording and Pianoteq's render, left
channel. Both go through the same filter: one mode per partial from each piano's mined table (to ``--fmax``), rough
decays, no fitted priors, a burst window wide enough for MAESTRO's onset scatter (24 ms from 12 ms before the MIDI
time), dampers at Pianoteq's measured rates, modes within ``--ftol`` Hz coupled. MAESTRO is whitened first by a
monic filter fitted to the noise before the piece's first note (its floor R is that noise's variance after the
filter); Pianoteq gets white noise at ``--noise`` dBFS. Readings per facet and floor bandwidth: the innovation and the
signal in bits over the floor, and where the innovation's excess over the floor lies (within 2 Hz of a partial of a
key in the passage, or away).
"""
import argparse
import json
import os
import pickle
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import soundfile as sf
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter, welch

from pianonn import grown, grown_fit as gf, grown_music as gm
from pianonn.bench import FACETS, HOP, effective_ends
from pianonn.music_analysis import key_partials

import grown_step3 as s3

SR = grown.SR
SOURCES = {"pianoteq": ("data/pianoteq/steinway_d_dry_music", "runs/pianoteq/measure/mined.json"),
           "maestro": ("data/maestro24k", "runs/measurements/mined_2018.json")}


def whitener(noise, order=16):
    """A monic prediction-error filter fitted to a noise segment (autocorrelation method)."""
    n = noise - noise.mean()
    r = np.correlate(n, n, "full")[len(n) - 1:len(n) + order] / len(n)
    r[0] *= 1.0001
    a = solve_toeplitz(r[:order], r[1:order + 1])
    return np.concatenate([[1.0], -a])


def plain_models(keys, P, power, lead_ms, len_ms):
    out = {}
    for k in keys:
        f = P[k]
        rate = 6.908 / np.maximum(0.3, 12.0 * (f / 50.0) ** -0.6)
        out[k] = gf.KeyModel(f, rate, np.arange(len(f)), {None: np.full(len(f), power / max(len(f), 1))}, lead_ms=lead_ms,
                             len_ms=len_ms, periods=4.0, max_cpl_ms=max(40.0, len_ms))
    return out


def where_left(e, R, freqs, near=2.0):
    """The innovation's spectrum (Welch, 1 s Hann) over the white floor: the mean excess near the partials and away,
    the share of the excess power near them, and how much of the band that 'near' covers."""
    fr, S = welch(e, SR, window="hann", nperseg=SR, noverlap=SR // 2)
    S = S / (2 * R / SR)
    band = (fr > 30) & (fr < 8000)
    nearm = np.zeros(len(fr), bool)
    fs = np.sort(freqs)
    i = np.searchsorted(fs, fr)
    d = np.minimum(np.abs(fr - fs[np.clip(i - 1, 0, len(fs) - 1)]), np.abs(fr - fs[np.clip(i, 0, len(fs) - 1)]))
    nearm = d < near
    ex = np.maximum(S - 1.0, 0.0)
    return {"near_db": float(10 * np.log10(np.mean(S[band & nearm]))), "away_db": float(10 * np.log10(np.mean(S[band & ~nearm]))),
            "share_near": float(ex[band & nearm].sum() / max(ex[band].sum(), 1e-30)), "coverage": float(np.mean(nearm[band]))}


def lines_share(x, freqs, near=2.0, k=8.0):
    """Lines or noise? One periodogram of the whole stretch (Hann), each bin over the median of its +-50 Hz
    surroundings: the share of the power in bins more than k times that median. Noise gives 2.5 % (an exponential
    distribution, k = 8); narrow lines give much more. Returned for the bins within ``near`` Hz of a partial and for
    the others (30-8000 Hz)."""
    from scipy.ndimage import median_filter

    n = len(x)
    S = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    fr = np.fft.rfftfreq(n, 1 / SR)
    w = int(round(100.0 / (fr[1] - fr[0]))) | 1
    med = median_filter(S, size=w, mode="nearest")
    band = (fr > 30) & (fr < 8000)
    fs = np.sort(freqs)
    i = np.searchsorted(fs, fr)
    d = np.minimum(np.abs(fr - fs[np.clip(i - 1, 0, len(fs) - 1)]), np.abs(fr - fs[np.clip(i, 0, len(fs) - 1)]))
    out = {}
    for name, m in (("near", band & (d < near)), ("away", band & (d >= near))):
        big = S[m] > k * med[m]
        out[name] = float(S[m][big].sum() / max(S[m].sum(), 1e-300))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--excerpts", type=int, nargs="*", default=list(range(12)))
    ap.add_argument("--sources", nargs="*", default=["pianoteq", "maestro"])
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--fmax", type=float, default=8000.0)
    ap.add_argument("--floors", type=float, nargs="*", default=[1.0, 10.0, 100.0])
    ap.add_argument("--ftol", type=float, default=3.0)
    ap.add_argument("--lead_ms", type=float, default=12.0)
    ap.add_argument("--len_ms", type=float, default=24.0)
    ap.add_argument("--out", default="runs/grown/step4")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fh = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    damp = {k: s3.damper_rate(k) for k in range(21, 109)}
    res = {}
    for src in a.sources:
        root, mined_path = SOURCES[src]
        P = key_partials(json.load(open(mined_path)), fmax=a.fmax)
        exs = s3.excerpts(a.excerpts, root=root)
        idx = {r["id"]: r for r in json.load(open(os.path.join(root, "index.json")))}
        res[src] = {}
        log(f"{src}: one mode per partial to {a.fmax:g} Hz from {mined_path}; burst window {a.len_ms:g} ms from {a.lead_ms:g} ms before the MIDI time")

        def one(e):
            x = e["x"]
            if src == "maestro":
                first = float(e["notes"][:, 1].min())
                r = idx[e["id"]]
                nz = sf.read(os.path.join(root, r["audio"]), start=int(0.1 * SR), frames=max(int((first - 0.2) * SR), 0), dtype="float64", always_2d=True)[0][:, 0]
                if len(nz) < int(0.4 * SR):
                    return e["i"], None, f"only {len(nz) / SR:.2f} s before the first note"
                A = whitener(nz)
                x = lfilter(A, [1.0], x)
                R = float(np.var(lfilter(A, [1.0], nz)[32:]))
                y = x
                note = f"noise {10 * np.log10(np.var(nz)):.1f} dBFS over {len(nz) / SR:.1f} s, {10 * np.log10(R):.1f} dBFS after the whitening"
            else:
                R = 10 ** (a.noise / 10)
                y = x + np.random.default_rng([7, e["i"]]).normal(0, np.sqrt(R), len(x))
                note = f"white noise at {a.noise:g} dBFS"
            keys = s3.keys_of([e])
            models = plain_models(keys, P, float(np.mean(y[e["pre"]:] ** 2)), a.lead_ms, a.len_ms)
            allf = np.concatenate([P[k] for k in keys])
            bs = grown.band_loss(y[e["pre"]:], R, want_grad=False)
            out = {"note": note, "keys": len(keys), "level_db": float(10 * np.log10(np.mean(y[e["pre"]:] ** 2) / R)),
                   "band_signal": bs[0] / bs[2] / np.log(2), "signal_left": where_left(y[e["pre"]:], R, allf),
                   "signal_lines": lines_share(y[e["pre"]:], allf)}
            for bw in a.floors:
                t0 = time.perf_counter()
                bank, info = gm.assemble(y, R, e["t0"], e["notes"], e["ends"], models, damp, bw, ftol=a.ftol)
                ev, ex = bank.run(y, want_F=True)
                be = grown.band_loss(ev[e["pre"]:], R, want_grad=False)
                out[f"bw{bw:g}"] = {"facets": s3.facet_table(ev, y, ex["F"], R, e["lab"], e["pre"]), "left": where_left(ev[e["pre"]:], R, allf),
                                    "modes": int(bank.K), "seconds": time.perf_counter() - t0, "band": be[0] / be[2] / np.log(2),
                                    "lines": lines_share(ev[e["pre"]:], allf)}
            return e["i"], out, note

        for i, out, note in grown.pmap(one, exs, workers=6):
            if out is None:
                log(f"   excerpt {i}: skipped ({note})")
                continue
            res[src][i] = out
            sl, sn = out["signal_left"], out["signal_lines"]
            log(f"   excerpt {i}: {out['keys']} keys, {note}; signal {out['level_db']:.1f} dB over the floor; its spectrum near the partials {sl['near_db']:+.1f} dB, "
                f"away {sl['away_db']:+.1f} dB; power in line-like bins: near {100 * sn['near']:.0f} %, away {100 * sn['away']:.0f} % (noise: 2.5 %)")
            for bw in a.floors:
                d = out[f"bw{bw:g}"]
                log(f"      floor {bw:5.1f} Hz ({d['modes']} modes, {d['seconds']:.0f} s): "
                    + " | ".join(f"{fn} {v['innov_bits']:.2f} of {v['signal_bits']:.2f}" for fn, v in d["facets"].items())
                    + f" | band-wise {d['band']:.2f} of {out['band_signal']:.2f}"
                    + f" | left: near the partials {d['left']['near_db']:+.1f} dB, away {d['left']['away_db']:+.1f} dB, share near {100 * d['left']['share_near']:.0f} % "
                      f"(near covers {100 * d['left']['coverage']:.0f} % of the band); line-like power near {100 * d['lines']['near']:.0f} %, away {100 * d['lines']['away']:.0f} %")
    pickle.dump(res, open(os.path.join(a.out, "results.pkl"), "wb"))
    log("medians over the excerpts: innovation / signal in bits over the floor; then the innovation's excess near the partials / away (dB) and the share near")
    for src in res:
        v = list(res[src].values())
        log(f"   {src:9s} the signal itself: near the partials {np.median([r['signal_left']['near_db'] for r in v]):+.1f} dB over the floor, away "
            f"{np.median([r['signal_left']['away_db'] for r in v]):+.1f} dB; line-like power near {100 * np.median([r['signal_lines']['near'] for r in v]):.0f} %, "
            f"away {100 * np.median([r['signal_lines']['away'] for r in v]):.0f} %")
        for bw in a.floors:
            row = []
            for fn in list(FACETS) + ["all"]:
                v = [(r[f"bw{bw:g}"]["facets"][fn]["innov_bits"], r[f"bw{bw:g}"]["facets"][fn]["signal_bits"]) for r in res[src].values() if fn in r[f"bw{bw:g}"]["facets"]]
                if v:
                    row.append(f"{fn} {np.median([x[0] for x in v]):.2f} / {np.median([x[1] for x in v]):.2f} (n {len(v)})")
            lf = [r[f"bw{bw:g}"]["left"] for r in res[src].values()]
            row.append(f"band-wise {np.median([r[f'bw{bw:g}']['band'] for r in res[src].values()]):.2f} / {np.median([r['band_signal'] for r in res[src].values()]):.2f}")
            row.append(f"line-like power near {100 * np.median([r[f'bw{bw:g}']['lines']['near'] for r in res[src].values()]):.0f} %, "
                       f"away {100 * np.median([r[f'bw{bw:g}']['lines']['away'] for r in res[src].values()]):.0f} %")
            log(f"   {src:9s} floor {bw:5.1f} Hz: " + " | ".join(row) + f" || near {np.median([d['near_db'] for d in lf]):+.1f}, away {np.median([d['away_db'] for d in lf]):+.1f} dB, "
                f"share near {100 * np.median([d['share_near'] for d in lf]):.0f} % (coverage {100 * np.median([d['coverage'] for d in lf]):.0f} %)")


if __name__ == "__main__":
    main()

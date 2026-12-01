"""Grown synth, the burst from the MIDI alone (docs/grown_synth.md, hard part 5). CPU only.

    python scripts/grown_burst.py --key 60 --noise -54

Can the strike's innovation be predicted from the key and the velocity? For the held-out velocities (50, 90) and one
training velocity, the first ``--burst`` ms of the innovation are replaced by the mean of other strikes' innovations
(each divided by the level its filter predicts, aligned within +-8 samples, and scaled back to the target's
predicted level), with ``--resid`` plus white noise for the part the strikes do not share; white noise at the
predicted level after.
Sources: the other two takes of the same velocity (for the training velocity), or the six takes of the two
neighbouring velocities (for the held-out ones). Readings: how much of the take's own burst the mean explains, and
how well the free run follows the take's partial envelopes, against the take's own burst and against another take.
"""
import argparse
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import soundfile as sf

from pianonn import grown, grown_fit as gf
from pianonn.music_analysis import key_partials

import grown_step2 as s2

SR = grown.SR


def unit_innovation(m, c, bw):
    e, ex = m.bank(c, bw).run(c.y, want_F=True)
    return e, np.sqrt(ex["F"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=int, default=60)
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--bw", type=float, default=1.0)
    ap.add_argument("--bursts", type=float, nargs="*", default=[20.0, 100.0, 500.0])
    ap.add_argument("--resid", action="store_true", help="add white noise for the share the strikes do not have in common")
    ap.add_argument("--out", default="runs/grown/step2")
    ap.add_argument("--samples", default="samples/grown_step2")
    a = ap.parse_args()
    src = os.path.join(a.out, f"key{a.key}_table_n{int(-a.noise)}")
    fh = open(os.path.join(src, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    m = gf.load_model(os.path.join(src, "grown.npz"))
    mined = json.load(open("runs/pianoteq/measure/mined.json"))
    train, held, clean = s2.load_key(a.key, a.noise, 3.0)
    allc = train + held
    f_tab = key_partials(mined, 10000.0)[a.key]
    peaks = s2.spectral_peaks(clean, {c.vel for c in train}, train[0].on, f_tab, half=min(0.3 * f_tab[0], 25.0))
    fcs = f_tab[:12][peaks[:12, 1] > 15][:10]
    half = min(25.0, 0.45 * f_tab[0])
    noise_env = s2.partial_env(np.random.default_rng(1).normal(0, np.sqrt(train[0].R), len(train[0].y)), train[0].on, fcs, half)
    nlev = 10 * np.log10(np.mean(10 ** (noise_env / 10), 1))
    rng = np.random.default_rng(11)
    dst = os.path.join(a.samples, f"key{a.key}_n{int(-a.noise)}_table")
    os.makedirs(dst, exist_ok=True)
    vels_all = sorted({c.vel for c in allc})
    cases = [(50, [vels_all[vels_all.index(50) - 1], vels_all[vels_all.index(50) + 1]], None),
             (90, [vels_all[vels_all.index(90) - 1], vels_all[vels_all.index(90) + 1]], None),
             (70, [70], 0), (20, [20], 0), (112, [112], 0)]
    log(f"burst from the MIDI, key {a.key}, noise {a.noise:g} dBFS, floor {a.bw:g} Hz: the mean of other strikes' unit innovations in place of the take's own")
    res = {}
    for vel, src_vels, skip_take in cases:
        c0 = [c for c in allc if c.vel == vel and c.take == 0][0]
        on = c0.on
        e0, s0 = unit_innovation(m, c0, a.bw)
        srcs = [c for c in allc if c.vel in src_vels and not (c.vel == vel and c.take == 0)]
        lead, n = 48, int(max(a.bursts) * 1e-3 * SR) + 64
        ref = c0.y[on - lead:on + 1200]
        us = []
        for c in srcs:
            cc = [np.dot(ref, c.y[on - lead + s:on + 1200 + s]) for s in range(-8, 9)]
            sh = int(np.argmax(cc)) - 8
            e, s = unit_innovation(m, c, a.bw)
            us.append((e / s)[on - lead + sh:on + n + sh])
        mu = np.mean(us, 0)
        u0 = (e0 / s0)[on - lead:on + n]
        # how much of the take's own unit burst the mean explains, by window
        wins = [(-2, 5), (5, 20), (20, 50), (50, 100), (100, 500)][:5 if max(a.bursts) >= 500 else 4]
        expl = []
        for wa, wb in wins:
            sl = slice(lead + int(wa * 1e-3 * SR), lead + int(wb * 1e-3 * SR))
            expl.append(1 - np.sum((u0[sl] - mu[sl]) ** 2) / np.sum(u0[sl] ** 2))
        env0 = s2.partial_env(c0.y, on, fcs, half)
        mask = env0 > (nlev[:, None] + 10.0)
        err = lambda x: float(np.sqrt(np.mean((s2.partial_env(x, on, fcs, half) - env0)[mask] ** 2)))
        other = float(np.mean([err(c.y) for c in allc if c.vel == vel and c.take != 0]))
        row = {"explained": expl, "another_take": other, "sources": len(srcs)}
        txt = []
        for burst in a.bursts:
            nb = int(burst * 1e-3 * SR)
            b = m.bank(c0, a.bw)
            # the mean's burst, with white noise for what the strikes do not share
            resid = np.sqrt(np.clip(1.0 - np.convolve(mu ** 2, np.ones(48) / 48, "same"), 0.05, 1.0))
            mix = rng.normal(size=len(e0)) * s0
            seg = slice(on - lead, on + nb)
            k = 48
            gwin = np.ones(nb + lead)
            gwin[-k:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
            um = mu[:nb + lead] + (resid[:nb + lead] * rng.normal(size=nb + lead) if a.resid else 0.0)
            mix[seg] = s0[seg] * (gwin * um + np.sqrt(1 - gwin ** 2) * rng.normal(size=nb + lead))
            y_mean = b.run(mix, freerun=True)
            y_own = gf.render(m, c0, a.bw, burst, rng, level="model")
            row[f"mean_{burst:g}"], row[f"own_{burst:g}"] = err(y_mean), err(y_own)
            txt.append(f"{burst:g} ms: mean burst {row[f'mean_{burst:g}']:.2f} dB, own burst {row[f'own_{burst:g}']:.2f} dB")
            sf.write(os.path.join(dst, f"v{vel:03d}_grown_floor{a.bw:g}_meanburst{burst:g}_model.wav"), np.clip(y_mean, -1, 1), SR, subtype="PCM_16")
        res[vel] = row
        lv = lambda x: 10 * np.log10(np.mean(x[on:on + int(1.0 * SR)] ** 2))
        row["level_db"] = float(lv(y_mean) - lv(c0.y))
        log(f"   velocity {vel} from {len(srcs)} strikes at {src_vels}: the mean explains " + ", ".join(f"{int(wa)}..{int(wb)} ms {100 * x:.0f} %" for (wa, wb), x in zip(wins, expl))
            + f" of the take's unit innovation; envelope error: another take {other:.2f} dB; " + "; ".join(txt)
            + f"; level of the longest over the first 1 s {row['level_db']:+.2f} dB re the take")
    json.dump({str(k): v for k, v in res.items()}, open(os.path.join(src, "burst.json"), "w"))


if __name__ == "__main__":
    main()

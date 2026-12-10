"""A blind listening set of single notes (samples/spec_notes/): per note Pianoteq's take, a note drawn from the old bank (runs/grown/step3/
bank_n54 with the model as it was before stage 1: amplitudes at random around zero, the start added) and a note drawn from the model with the
fitted numbers, in an order balanced over the notes; the key in a text file of its own.

    python scripts/spec_listen.py --run h88_n74

One gain for every file; each note is one WAV: A, B, C with 0.8 s between. The takes' own floor is digital silence (under -119 dBFS in the last
0.2 s), so no noise is added to anything. It gates nothing.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_fit as F  # noqa: E402
import spec_notes as N  # noqa: E402
from spec_notes import SR, sm  # noqa: E402

# (key, velocity, set, hold s, take): held out from the fit: velocities 50 and 90, take 2, velocity 90's releases, the soft pedal's take 1
NOTES = [(28, 90, "main", 6.0, 2), (36, 60, "main", 6.0, 2), (43, 112, "main", 6.0, 2), (50, 50, "main", 6.0, 2), (58, 90, "release", 0.3, 0), (64, 100, "main", 6.0, 2), (72, 70, "soft", 4.0, 1), (86, 90, "main", 6.0, 2)]
GAP, TAIL = 0.8, 1.2


def version(k, v, T, hold, soft, fit, dev, seed):
    """[T] a note drawn from the model: with the fitted numbers `fit`, or (None) from the old bank."""
    P = sm.Params([k], dev)
    S = sm.Strikes([k], [v], [N.PRE], [int(hold * SR)], [soft])
    if fit is not None:
        x = {q: torch.as_tensor(fit[q], device=dev) for q in ("lvl", "vb", "dec", "att", "dmp")}
        vi = N.VELS.index(v)
        r = F.FI.index(vi) if vi in F.FI else None
        row = (lambda a: a[r]) if r is not None else (lambda a: 0.5 * (a[F.FI.index(vi - 1)] + a[F.FI.index(vi + 1)]))
        P.lvl[k], P.dec[k], P.dmp[k], P.att[k] = x["lvl"] + row(x["vb"]), x["dec"], x["dmp"], row(x["att"])
        P, S = sm.repeat(P, S)
    return sm.render_gpu(P, S, T, np.random.default_rng(seed), 0.0, dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="h88_n74")
    ap.add_argument("--scaffold", default="runs/spec_notes/scaffold74e")
    a = ap.parse_args()
    dev = N.dev_()
    out = "samples/spec_notes/"
    os.makedirs(out, exist_ok=True)
    orders = [list(itertools.permutations(range(3)))[i] for i in np.random.default_rng(20261210).permutation(6)]
    orders = orders + [orders[0][::-1], orders[1][::-1]]
    names = ("Pianoteq's take", "the old bank", "the model with the fitted numbers")
    X = []
    for i, (k, v, set_, hold, take) in enumerate(NOTES):
        d = N.records()[(set_, k, v, take, hold)]
        T = N.PRE + min(int((hold + TAIL) * SR), d["length"] - d["note_on"])                # not past the take's own end
        y = N.load(set_, k, v, take, hold, T)
        fit = np.load(N.RUNS + f"{a.run}/key{k}.npz")
        sm.set_scaffold(None)
        N.key_setup(k)
        old = version(k, v, T, hold, float(set_ == "soft"), None, dev, [k, v, 3])
        sm.set_scaffold(a.scaffold)
        sm.key_data(k).use_repeat(N.FIT_T, N.HELD_V)
        w = [y, old, version(k, v, T, hold, float(set_ == "soft"), fit, dev, [k, v, 3])]
        fade = np.ones(T - N.PRE + 2400)
        fade[-4800:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(4800) / 4800)
        X.append([u[N.PRE - 2400:] * fade for u in w])
    g = 10 ** (-1.5 / 20) / max(np.abs(u).max() for w in X for u in w)
    key = [f"spec_notes listening set, run {a.run}; one gain for all files ({20 * np.log10(g):+.1f} dB); each file: A, B, C, {GAP} s apart", ""]
    level = ["levels by octave band (dB, the model's version against the take; 125 .. 8k; bands under -90 dBFS in the take left out)", ""]
    for i, ((k, v, set_, hold, take), w) in enumerate(zip(NOTES, X)):
        o = orders[i]
        gap = np.zeros(int(GAP * SR))
        z = np.concatenate([np.zeros(int(0.3 * SR))] + [q for j in o for q in (w[j] * g, gap)])
        sf.write(f"{out}note{i + 1}.wav", z.astype(np.float32), SR, subtype="PCM_24")
        what = f"key {k}, velocity {v}, held {hold:g} s{', soft pedal' if set_ == 'soft' else ''}, take {take} of set {set_}"
        key.append(f"note{i + 1}.wav: {what}: " + "; ".join(f"{'ABC'[n]} = {names[j]}" for n, j in enumerate(o)))
        assert all(np.isfinite(u).all() and np.abs(u * g).max() <= 1 for u in w)
        B = [10 * np.log10((sm.split_bands(u) ** 2).mean(-1) + 1e-15) for u in w]
        level.append(f"note{i + 1} {what}: " + "; ".join(f"{n}: " + " ".join(f"{b - a_:+.1f}" if a_ > -90 else "." for a_, b in zip(B[0], B[j])) for n, j in (("old bank", 1), ("fitted", 2))))
    # warm-up: two other takes, so that the first note is not the first sound heard
    q = [N.load("main", k, v, 0, 6.0, N.PRE + 3 * SR)[N.PRE - 2400:] for k, v in ((48, 60), (67, 80))]
    sf.write(out + "warmup.wav", (np.concatenate([np.concatenate([u * np.linspace(1, 0, len(u)), np.zeros(int(GAP * SR))]) for u in q]) * g).astype(np.float32), SR, subtype="PCM_24")
    open(out + "KEY.txt", "w", encoding="utf-8").write("\n".join(key + [""] + level) + "\n")
    print("\n".join(level))


if __name__ == "__main__":
    main()

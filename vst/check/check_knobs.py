"""Does each knob move the sound the way its name says? (docs/vst.md) One note through the engine with a knob at its
low and high setting against the default, a measure each knob should move:

- hammer hardness: spectral centroid of the first 0.2 s (Hz)
- decay rate: level drop from 0.2-0.4 s to 1.6-2.0 s (dB)
- decay tilt: the same drop above 2 kHz minus below 1 kHz (dB)
- damper strength: level 50-150 ms after the damper lands re the note before (dB)
- velocity curve: level of a velocity-40 note re the default (dB)
- tuning: the fundamental of A4 (Hz)
- unison detune: the 1-4 kHz band's level fluctuation about its trend (beats, dB rms); bridge coupling: the early drop; inharmonicity: a bass note's partial 12 re 12 x its fundamental
- sympathetic: output level with the pedal down (dB); mechanism noise: the pedal going down, before the notes (dB)

    .venv/Scripts/python.exe vst/check/check_knobs.py
"""

import os
import subprocess

import numpy as np
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXE = os.path.join(ROOT, "vst", "build", "Release", "pianorender.exe")
BUNDLE = os.path.join(ROOT, "vst", "bundle", "piano.bin")
OUT = os.path.join(ROOT, "scratch", "vst", "knobs")


def render(events, settings=(), extra=("--no-noise",), seconds=3.0):
    ev = os.path.join(OUT, "ev.txt")
    with open(ev, "w") as f:
        f.write("\n".join(events) + "\n")
    wav = os.path.join(OUT, "k.wav")
    if "--seconds" in extra:
        i = list(extra).index("--seconds")
        seconds, extra = float(extra[i + 1]), tuple(extra[:i]) + tuple(extra[i + 2:])
    args = [EXE, BUNDLE, ev, wav, "--seconds", str(seconds), "--variation", "0", "--corrector", "0", *extra]
    for s in settings:
        args += ["--set", s]
    subprocess.run(args, check=True, capture_output=True)
    x, sr = sf.read(wav)
    return x.mean(1), sr


def level(x, sr, a, b):
    s = x[int(a * sr): int(b * sr)]
    return 10 * np.log10(np.mean(s ** 2) + 1e-20)


def band_level(x, sr, a, b, lo, hi):
    s = x[int(a * sr): int(b * sr)]
    X = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    f = np.fft.rfftfreq(len(s), 1 / sr)
    return 10 * np.log10(X[(f >= lo) & (f < hi)].sum() + 1e-20)


def centroid(x, sr, a, b):
    s = x[int(a * sr): int(b * sr)]
    X = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    f = np.fft.rfftfreq(len(s), 1 / sr)
    return float((X * f).sum() / X.sum())


def f0(x, sr, a, b, near, rel=0.1):
    s = x[int(a * sr): int(b * sr)]
    n = 1 << 20
    X = np.abs(np.fft.rfft(s * np.hanning(len(s)), n))
    f = np.fft.rfftfreq(n, 1 / sr)
    m = (f > near * (1 - rel)) & (f < near * (1 + rel))
    return float(f[m][np.argmax(X[m])])


def main():
    os.makedirs(OUT, exist_ok=True)
    held = ["on 0.2 60 80", "off 2.9 60"]
    stac = ["on 0.2 60 80", "off 0.8 60"]
    soft = ["on 0.2 60 40", "off 2.9 60"]
    a4 = ["on 0.2 69 80", "off 2.9 69"]
    ped = ["cc 0.05 64 127", "on 0.2 48 90", "on 0.2 55 90", "on 0.2 64 90", "off 0.6 48", "off 0.6 55", "off 0.6 64"]
    rows = []

    def measure(name, setting, values, events, fn, extra=("--no-noise",)):
        out = []
        for v in values:
            x, sr = render(events, [f"{setting}={v}"], extra)
            out.append(fn(x, sr))
        rows.append((name, values, out))

    measure("hammer hardness: centroid 0-0.2 s (Hz)", "hardness", [-0.5, 0, 0.5], held,
            lambda x, sr: centroid(x, sr, 0.2, 0.4))
    measure("decay rate: drop 0.3 s -> 1.8 s (dB)", "decay", [-0.7, 0, 0.7], held,
            lambda x, sr: level(x, sr, 0.2, 0.4) - level(x, sr, 1.6, 2.0))
    measure("decay tilt: drop >2 kHz minus drop <1 kHz (dB)", "tilt", [-0.4, 0, 0.4], held,
            lambda x, sr: (band_level(x, sr, 0.2, 0.4, 2000, 10000) - band_level(x, sr, 1.6, 2.0, 2000, 10000))
            - (band_level(x, sr, 0.2, 0.4, 0, 1000) - band_level(x, sr, 1.6, 2.0, 0, 1000)))
    measure("damper strength: 50-150 ms after the damper re before (dB)", "damper", [0.3, 1, 2], stac,
            lambda x, sr: level(x, sr, 0.85, 0.95) - level(x, sr, 0.6, 0.79))
    measure("velocity curve: level of a velocity-40 note (dB)", "velcurve", [0.6, 1, 1.6], soft,
            lambda x, sr: level(x, sr, 0.2, 0.6))
    measure("tuning: A4 fundamental (Hz)", "tune", [-50, 0, 50], a4, lambda x, sr: f0(x, sr, 0.3, 2.5, 440))
    measure("sympathetic: level after release, pedal down (dB)", "symp", [0, 1, 10], ped,
            lambda x, sr: level(x, sr, 0.7, 2.0))
    measure("mechanism noise: the pedal going down, 0.05-0.19 s (dB)", "noise", [0.3, 1, 3], ped,
            lambda x, sr: level(x, sr, 0.05, 0.19), extra=())
    def beating(x, sr):  # level fluctuation of the 1-4 kHz band (C4's partials 4-15) over 0.3-3.8 s about its trend
        n = int(0.02 * sr)
        seg = x[int(0.3 * sr): int(3.8 * sr)]
        F = len(seg) // n
        lv = np.array([band_level(seg, sr, i * n / sr, (i + 1) * n / sr, 1000, 4000) for i in range(F)])
        tt = np.arange(F)
        return float(np.std(lv - np.polyval(np.polyfit(tt, lv, 2), tt)))

    long_held = ["on 0.2 60 80", "off 3.9 60"]
    measure("unison detune: 1-4 kHz level fluctuation, 0.3-3.8 s (dB rms)", "detune", [0, 1, 2.5], long_held,
            beating, extra=("--no-noise", "--seconds", "4.2"))
    measure("bridge coupling: level drop 0.05 s -> 0.6 s (dB)", "coupling", [0.4, 1, 2.5], held,
            lambda x, sr: level(x, sr, 0.22, 0.27) - level(x, sr, 0.75, 0.85))
    def stretch(x, sr):  # A1's partial 12 re 12 x its fundamental (cents): the inharmonic stretch
        f1 = 55.0  # nominal: the fundamental's own peak is smeared by the coupled modes
        f12 = f0(x, sr, 0.3, 2.5, 12 * f1 * 1.01, rel=0.03)
        return float(1200 * np.log2(f12 / (12 * f1)))

    a1 = ["on 0.2 33 90", "off 2.9 33"]
    measure("inharmonicity: A1 partial 12 re 12 x 55 Hz (cents)", "inharm", [0.5, 1, 2], a1, stretch)
    for name, values, out in rows:
        print(f"{name:58s} " + "   ".join(f"{v:+g}: {o:8.2f}" for v, o in zip(values, out)))


if __name__ == "__main__":
    main()

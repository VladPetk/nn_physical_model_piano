"""Robustness (docs/vst.md 4): random MIDI through the built VST3 in a host at three sample rates. Pitches 0-127 (most
outside the piano), velocities 1-127, note-offs for random keys (so many notes stay held), bursts of one key struck 8
times in 21 ms without a note-off, the three pedals at random values, all-notes-off. Passes when the output is finite and
no block takes longer than its duration (the slowest is reported).

    .venv/Scripts/python.exe vst/check/check_fuzz.py
"""

import os
import re
import subprocess

import numpy as np
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOST = os.path.join(ROOT, "vst", "build", "plugin_check_artefacts", "Release", "plugin_check.exe")
PLUGIN = os.path.join(ROOT, "vst", "build", "PianoNN_artefacts", "Release", "VST3", "PianoNN.vst3")
OUT = os.path.join(ROOT, "scratch", "vst", "fuzz")


def events(seed=7, n=3000):
    rng = np.random.default_rng(seed)
    ev, t = [], 0.1
    for _ in range(n):
        t += rng.exponential(0.004)
        r = rng.random()
        if r < 0.45:
            ev.append(f"on {t:.5f} {int(rng.integers(0, 128))} {int(rng.integers(1, 128))}")
        elif r < 0.85:
            ev.append(f"off {t:.5f} {int(rng.integers(0, 128))}")
        elif r < 0.95:
            ev.append(f"cc {t:.5f} {int(rng.choice([64, 66, 67]))} {int(rng.integers(0, 128))}")
        elif r < 0.97:
            ev.append(f"cc {t:.5f} 123 0")
        else:
            p = int(rng.integers(21, 109))
            ev += [f"on {t + k * 0.003:.5f} {p} 127" for k in range(8)]
    return ev, t


def main():
    os.makedirs(OUT, exist_ok=True)
    ev, t = events()
    path = os.path.join(OUT, "fuzz.txt")
    with open(path, "w") as f:
        f.write("\n".join(ev) + "\n")
    print(f"{len(ev)} events over {t:.1f} s")
    ok = True
    for rate in (44100, 48000, 96000):
        wav = os.path.join(OUT, f"fuzz_{rate}.wav")
        r = subprocess.run([HOST, PLUGIN, path, wav, os.path.join(OUT, "e.png"), "--rate", str(rate), "--block", "256"],
                           capture_output=True, text=True)
        slow = int(re.search(r"slowest block took (\d+) %", r.stdout).group(1))
        x, _ = sf.read(wav)
        fin = bool(np.isfinite(x).all())
        ok &= fin and slow < 100
        print(f"{rate} Hz, 256-sample blocks: finite {fin}, peak {np.abs(x).max():.2f}, slowest block {slow} % of its "
              f"duration")
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()

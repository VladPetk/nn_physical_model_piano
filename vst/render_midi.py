"""A MIDI file through the C++ engine (as the plugin plays it) to a WAV, for listening without a DAW (docs/vst.md 1).

    .venv/Scripts/python.exe vst/render_midi.py samples/demo.mid out.wav [--rate 48000] [--set hardness=0.2 ...]
        [--variation 1] [--corrector 1] [--hall 1] [--start 0 --seconds 60]

Events go to the engine 6.4 ms before they are due, as in the plugin (``pianorender --live``); the 24 kHz render is
resampled to ``--rate`` (0 keeps 24 kHz).
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vst", "check"))

from check_render import write_events  # noqa: E402
from pianonn.data import load_midi  # noqa: E402

EXE = os.path.join(ROOT, "vst", "build", "Release", "pianorender.exe")
BUNDLE = os.path.join(ROOT, "vst", "bundle", "piano.bin")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("midi")
    ap.add_argument("out")
    ap.add_argument("--rate", type=int, default=48000)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="0: to the end")
    ap.add_argument("--variation", type=float, default=1.0)
    ap.add_argument("--corrector", type=float, default=1.0)
    ap.add_argument("--hall", type=float, default=1.0)
    ap.add_argument("--set", action="append", default=[], help="name=value (pianorender --set)")
    args = ap.parse_args()
    notes, ped = load_midi(args.midi)
    end = args.start + args.seconds if args.seconds > 0 else np.inf
    notes = notes[(notes[:, 1] >= args.start) & (notes[:, 1] < end)].copy()
    lead = 0.2
    notes[:, 1:3] += lead - args.start
    for name in ("sustain", "soft", "sostenuto"):
        t, v = ped[name + "_t"], ped[name + "_v"]
        before = v[t <= args.start][-1:] if np.any(t <= args.start) else np.zeros(1)
        sel = (t > args.start) & (t < min(end, 1e9) + 5)
        ped[name + "_t"] = np.concatenate([[0.0], t[sel] - args.start + lead])
        ped[name + "_v"] = np.concatenate([before, v[sel]])
    with tempfile.TemporaryDirectory() as d:
        ev, wav = os.path.join(d, "events.txt"), os.path.join(d, "out.wav")
        write_events(ev, notes, ped)
        cmd = [EXE, BUNDLE, ev, wav, "--live", f"{121 / 24000}", "--threads", "3", "--variation", str(args.variation),
               "--corrector", str(args.corrector), "--hall", str(args.hall)]
        for s in args.set:
            cmd += ["--set", s]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout.strip(), r.stderr.strip())
        x, sr = sf.read(wav, always_2d=True)
    if args.rate and args.rate != sr:
        g = np.gcd(args.rate, sr)
        x = resample_poly(x, args.rate // g, sr // g, axis=0)
        sr = args.rate
    sf.write(args.out, x.astype(np.float32), sr)
    print(f"wrote {args.out}: {len(x) / sr:.1f} s, {len(notes)} notes, peak {20 * np.log10(np.abs(x).max() + 1e-12):.1f} dBFS")


if __name__ == "__main__":
    main()

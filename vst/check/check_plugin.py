"""The plugin check (docs/vst.md): the built VST3 loaded by a host (``plugin_check.exe``) against ``pianorender`` on the
same events: the plugin's 48 kHz output should be the engine's 24 kHz output resampled and delayed by the reported
latency (events land on the host's sample grid, so the onsets move by up to half a host sample).

    .venv/Scripts/python.exe vst/check/check_plugin.py --dir scratch/vst/render_m1
"""

import argparse
import re
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOST = os.path.join(ROOT, "vst", "build", "plugin_check_artefacts", "Release", "plugin_check.exe")
RENDER = os.path.join(ROOT, "vst", "build", "Release", "pianorender.exe")
EXTRA_CLI, EXTRA_PLUG = [], []  # --live: the plugin sees each event (153 - 32 resampler) / 24000 s before it is due
PLUGIN = os.path.join(ROOT, "vst", "build", "PianoNN_artefacts", "Release", "VST3", "PianoNN.vst3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="scratch/vst/render_m1")
    ap.add_argument("--rate", type=int, default=48000)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--no-corrector", action="store_true")
    ap.add_argument("--offline", action="store_true", help="the reference knows every event in advance")
    ap.add_argument("--low-latency", action="store_true", help="the plugin's 2.5 ms control frames (hop 60)")
    args = ap.parse_args()
    hop = 60 if args.low_latency else 120
    if args.low_latency:
        EXTRA_CLI.extend(["--hop", "60"])
        EXTRA_PLUG.extend(["--param", "latency=1"])
    if not args.offline:
        EXTRA_CLI.extend(["--live", f"{(hop + 1) / 24000:.9f}"])
    if args.no_corrector:
        EXTRA_CLI.extend(["--corrector", "0"])
        EXTRA_PLUG.extend(["--param", "corrector=0"])
    ev = os.path.join(args.dir, "events.txt")
    ref_wav, plug_wav = os.path.join(args.dir, "ref_plugcheck.wav"), os.path.join(args.dir, "plugin.wav")
    # the plugin plays each event DELAY later at the model rate (frame + the resampler's look-ahead, 153 samples): the
    # reference gets the same delay, so both engines see the events at the same place in their 5 ms control frames
    delay = (hop + 32 + 1) / 24000
    ev_shift = os.path.join(args.dir, "events_delayed.txt")
    with open(ev) as f, open(ev_shift, "w") as g:
        for line in f:
            p = line.split()
            if p:
                p[1] = f"{float(p[1]) + delay:.9f}"
                g.write(" ".join(p) + "\n")
    r = subprocess.run([RENDER, "vst/bundle/piano.bin", ev_shift, ref_wav, "--variation", "0", "--no-noise"] + EXTRA_CLI,
                       capture_output=True, text=True)
    print("pianorender:", r.stdout.strip())
    r = subprocess.run([HOST, PLUGIN, ev, plug_wav, os.path.join(args.dir, "editor.png"), "--rate", str(args.rate),
                        "--block", str(args.block), "--param", "volume=0", "--param", "variation=0", "--param",
                        "noise=0"] + EXTRA_PLUG, capture_output=True, text=True)
    print("plugin_check:", r.stdout.strip().replace("\n", "\n  "))
    lat = int(re.search(r"latency (\d+) samples", r.stdout).group(1))
    ref, sr = sf.read(ref_wav, always_2d=True)
    plug, rate = sf.read(plug_wav, always_2d=True)
    g = np.gcd(rate, sr)
    up = resample_poly(ref, rate // g, sr // g, axis=0)
    lat_s = lat
    lat = 0  # the reference carries the delay itself
    n = min(len(up), len(plug))
    a, b = up[:n], plug[:n]
    lo = int(0.05 * rate)  # the resamplers' start
    e = 10 * np.log10(np.sum((a[lo:] - b[lo:]) ** 2) / np.sum(a[lo:] ** 2))
    # the best lag near the reported one (should be 0)
    best = max(range(-8, 9), key=lambda d: float(np.sum(a[lo:n - 16, 0] * plug[lat + lo + d: lat + n - 16 + d, 0])))
    lvl = 10 * np.log10(np.sum(b ** 2) / np.sum(a ** 2))
    print(f"plugin vs engine (resampled; reported latency {lat_s} samples): error {e:.1f} dB, level {lvl:+.3f} dB, "
          f"best lag {best:+d} samples")


if __name__ == "__main__":
    main()

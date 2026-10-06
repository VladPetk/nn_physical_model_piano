"""Listening files for the VST (docs/vst.md 6): excerpts of samples/physics_revamp/eq/manifest.json (the owner knows
them), each as the recording, the Python model, and the C++ engine with its parts switched on in turn.

    .venv/Scripts/python.exe vst/check/listen.py --out samples/vst

``<i>_ab.wav``: recording | Python physics | VST physics (same settings: should sound identical) | VST + corrector |
VST + corrector + strike variation (the plugin's defaults), 0.5 s of silence between, each scaled to the recording's
energy (the plugin itself plays at the recordings' level). Every version also on its own: ``<i>_<version>.wav``. The
VST renders get their events as the plugin does (6.4 ms ahead: ``pianorender --live``).
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from check_render import EXE, excerpt, python_render, write_events  # noqa: E402
from pianonn.render import load_model  # noqa: E402

LEAD = 0.3  # check_render.excerpt starts the excerpt this far into the render
VERSIONS = [("python", None), ("vst_physics", ["--variation", "0", "--corrector", "0"]),
            ("vst_corrector", ["--variation", "0", "--corrector", "1"]), ("vst_default", ["--variation", "1", "--corrector", "1"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/physics_revamp/round2/train/best.pt")
    ap.add_argument("--data", default="data/maestro24k")
    ap.add_argument("--manifest", default="samples/physics_revamp/eq/manifest.json")
    ap.add_argument("--excerpts", default="0,2,3,6")
    ap.add_argument("--out", default="samples/vst")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.manifest) as f:
        man = json.load(f)
    with open(os.path.join(args.data, "index.json")) as f:
        meta = {p["id"]: p for p in json.load(f)}
    model = load_model(args.model, device="cpu").eval()
    model.strike_on = False
    seconds = float(man["seconds"])
    lines = ["# VST listening files", "", "Order in `<i>_ab.wav`: recording | " + " | ".join(v for v, _ in VERSIONS),
             "(0.5 s gaps, each scaled to the recording's energy).", "", "| excerpt | piece | start (s) | notes |",
             "|---|---|---|---|"]
    for i in (int(x) for x in args.excerpts.split(",")):
        e = man["excerpts"][i]
        notes, ped = excerpt(args.data, e["piece"], e["start_s"], seconds)
        d = os.path.join("scratch", "vst", "listen", str(i))
        os.makedirs(d, exist_ok=True)
        ev = os.path.join(d, "events.txt")
        write_events(ev, notes, ped)
        total = LEAD + seconds
        rec, sr = sf.read(os.path.join(args.data, meta[e["piece"]]["audio"]), start=int(e["start_s"] * 24000),
                          frames=int(seconds * 24000), always_2d=True)
        parts = {"recording": rec.T}
        for name, opts in VERSIONS:
            if name == "python":
                out = python_render(model, notes, ped, total)
                x = out["audio"][0].numpy()
            else:
                wav = os.path.join(d, name + ".wav")
                subprocess.run([EXE, "vst/bundle/piano.bin", ev, wav, "--seconds", f"{total}", "--live", f"{121 / 24000}",
                                *opts], check=True, capture_output=True)
                x, _ = sf.read(wav, always_2d=True)
                x = x.T
            parts[name] = x[:, int(LEAD * sr): int(LEAD * sr) + rec.shape[0]]
        e_rec = np.sum(parts["recording"] ** 2)
        gap = np.zeros((2, int(0.5 * sr)))
        seq = []
        for name, x in parts.items():
            y = x * np.sqrt(e_rec / max(np.sum(x ** 2), 1e-20))
            sf.write(os.path.join(args.out, f"{i}_{name}.wav"), y.T.astype(np.float32), sr)
            seq += [y, gap]
        sf.write(os.path.join(args.out, f"{i}_ab.wav"), np.concatenate(seq, 1).T.astype(np.float32), sr)
        lines.append(f"| {i} | {e['piece']} | {e['start_s']} | {len(notes)} |")
        print(f"excerpt {i}: {len(notes)} notes")
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

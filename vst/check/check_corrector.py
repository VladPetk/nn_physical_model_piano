"""The corrector check (docs/vst.md): the C++ corrector (``check_corrector.exe``: its own MIDI view, the streaming net,
the graphic equaliser) against ``error_correct.py``'s ``Net`` on ``error_predict.context``'s features and
``GraphicEQ.apply``, on a render of ``check_render.py``.

    .venv/Scripts/python.exe vst/check/check_corrector.py --dir scratch/vst/render_m1
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from error_correct import CLAMP, GraphicEQ, Net, roll_features  # noqa: E402
from error_predict import HOP, context  # noqa: E402

EXE = os.path.join(ROOT, "vst", "build", "Release", "check_corrector.exe")
WARMUP = 130


def parse_events(path):
    notes, open_ = [], {}
    ped = {64: [], 66: [], 67: []}
    for line in open(path):
        p = line.split()
        if not p:
            continue
        t = float(p[1])
        if p[0] == "on":
            open_.setdefault(int(p[2]), []).append((t, int(p[3])))
        elif p[0] == "off":
            on, v = open_[int(p[2])].pop(0)
            notes.append((int(p[2]), on, t, v))
        else:
            ped[int(p[2])].append((t, float(p[3])))
    notes = np.array(sorted(notes, key=lambda n: n[1]), np.float64)
    arr = {cc: np.array(v, np.float64).reshape(-1, 2) for cc, v in ped.items()}
    return notes, arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="scratch/vst/render_m1")
    ap.add_argument("--bundle", default="vst/bundle/piano.bin")
    ap.add_argument("--predictor", default="runs/physics_revamp/slap/predictor.pt")
    args = ap.parse_args()
    ev = os.path.join(args.dir, "events.txt")
    src, out, dbf = (os.path.join(args.dir, n) for n in ("cpp_quiet.wav", "corrected_cpp.wav", "db_cpp.txt"))
    r = subprocess.run([EXE, args.bundle, ev, src, out, dbf], capture_output=True, text=True)
    print("C++:", r.stdout.strip(), r.stderr.strip())
    db_cpp = np.loadtxt(dbf)
    audio, sr = sf.read(src, dtype="float64", always_2d=True)
    corr_cpp, _ = sf.read(out, dtype="float64", always_2d=True)

    notes, ped = parse_events(ev)
    F = len(db_cpp)
    times = np.arange(F) * HOP / sr
    st = torch.load(args.predictor, map_location="cpu", weights_only=False)
    net = Net(st["ch"], len(st["mean"]), st["width"], True, 0).eval()
    net.load_state_dict(st["state"])

    def predict(step_hold):
        # error_predict.context reads the pedals with np.interp (linear between controller events, so it sees the next
        # event); a live engine holds the last value. step_hold=True: the live reading, the C++ engine's
        import error_predict
        interp = np.interp
        if step_hold:
            def hold(t, xp, fp):
                i = np.searchsorted(xp, t, side="right") - 1
                return np.where(i >= 0, np.asarray(fp)[np.clip(i, 0, None)], np.asarray(fp)[0])
            error_predict.np.interp = hold
        try:
            h, on, snd = context(notes, ped[64][:, 0], ped[64][:, 1], ped[67][:, 0], ped[67][:, 1], times)
        finally:
            error_predict.np.interp = interp
        x = roll_features(on, snd, h)  # [F, 178]
        x = np.concatenate([np.zeros((WARMUP, x.shape[1]), np.float32), x])
        with torch.no_grad():
            return (net(torch.tensor(x).T[None])[0].T + torch.tensor(st["mean"], dtype=torch.float32)).numpy()[WARMUP:]

    dbs = {}
    for step_hold in (True, False):
        db_py = dbs[step_hold] = predict(step_hold)
        d = np.abs(db_py - db_cpp)
        rows = d.max(1)
        print(f"prediction ({'pedals held, as live' if step_hold else 'pedals interpolated, as trained'}), {F} frames x "
              f"{d.shape[1]} bands: median |diff| {np.median(d):.2e} dB, max {d.max():.3f} dB; frames off by > 0.01 dB: "
              f"{(rows > 0.01).sum()}")
    # the same net fed the C++ engine's own features cannot be read back; the equaliser is checked on Python's
    # prediction: Python's GraphicEQ on the render vs the C++ output, as corrections (output - input)
    y_py = GraphicEQ().apply(audio.T.copy(), np.clip(dbs[True], -CLAMP, CLAMP), HOP).T
    c_py, c_cpp = y_py - audio, corr_cpp - audio
    e = 10 * np.log10(np.sum((c_py - c_cpp) ** 2) / np.sum(c_py ** 2))
    tot = 10 * np.log10(np.sum((y_py - corr_cpp) ** 2) / np.sum(y_py ** 2))
    print(f"correction (output - input) C++ vs Python: error {e:.1f} dB re the correction; output error {tot:.1f} dB")
    print(f"correction's size: {10 * np.log10(np.sum(c_py ** 2) / np.sum(audio ** 2)):.1f} dB re the render")


if __name__ == "__main__":
    main()

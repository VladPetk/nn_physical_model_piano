"""The render check (docs/vst.md): the same MIDI through the model (physics, no per-strike variation, no floor) and
through the C++ engine (``pianorender``, variation 0, corrector off), compared part by part.

    .venv/Scripts/python.exe vst/check/check_render.py --out scratch/vst/render [--piece ID --start S --seconds T]

Deterministic parts are compared sample by sample (error energy re the reference's, dB): the strings' two buses per
microphone before the room, the sympathetic strings, the knock impulse, and the whole output with the noise off. The
noise (different random numbers by design) is compared by its level per band and 100 ms frame.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vst"))

from bundle_io import read_bundle  # noqa: E402
from pianonn.config import year_to_condition  # noqa: E402
from pianonn.data import _perf_from_notes  # noqa: E402
from pianonn.render import load_model  # noqa: E402

EXE = os.path.join(ROOT, "vst", "build", "Release", "pianorender.exe")


def synthetic():
    """A few seconds that touch every path: chords, a re-strike, staccato, half pedal, una corda, sostenuto."""
    notes = [(36, 0.20, 1.60, 90), (48, 0.20, 1.60, 70), (55, 0.21, 1.50, 64), (64, 0.22, 1.40, 80), (76, 0.25, 0.5, 100),
             (60, 1.00, 1.10, 40), (60, 1.30, 2.80, 110), (84, 1.80, 1.85, 60), (21, 2.00, 4.50, 120), (108, 2.10, 3.0, 90),
             (40, 2.60, 3.40, 30), (67, 3.00, 3.70, 50), (71, 3.05, 3.70, 50), (74, 3.10, 3.70, 50), (52, 4.00, 4.40, 127)]
    notes = np.array(notes, np.float64)
    ped = {"sustain_t": np.array([0.0, 0.9, 1.25, 2.4, 3.5, 3.9]), "sustain_v": np.array([0, 127, 60, 127, 30, 0.0]),
           "soft_t": np.array([0.0, 2.55, 3.8]), "soft_v": np.array([0, 127, 0.0]),
           "sostenuto_t": np.array([0.0, 0.5, 2.2]), "sostenuto_v": np.array([0, 127, 0.0])}
    return notes, ped


def excerpt(data, piece, start, seconds):
    with open(os.path.join(data, "index.json")) as f:
        meta = {p["id"]: p for p in json.load(f)}
    z = np.load(os.path.join(data, meta[piece]["midi"]))
    n = z["notes"]
    n = n[(n[:, 1] >= start) & (n[:, 1] < start + seconds)].copy()
    lead = 0.3
    n[:, 1:3] += lead - start
    ped = {}
    for name in ("sustain", "soft", "sostenuto"):
        t, v = z[name + "_t"], z[name + "_v"]
        before = v[t <= start][-1:] if np.any(t <= start) else np.zeros(1)
        sel = (t > start) & (t < start + seconds + 3)
        ped[name + "_t"] = np.concatenate([[0.0], t[sel] - start + lead])
        ped[name + "_v"] = np.concatenate([before, v[sel]])
    return n, ped


def write_events(path, notes, ped):
    ev = []
    for p, on, off, v in notes:
        ev.append((on, f"on {on:.9f} {int(p)} {int(v)}"))
        ev.append((off, f"off {off:.9f} {int(p)}"))
    for name, cc in (("sustain", 64), ("sostenuto", 66), ("soft", 67)):
        for t, v in zip(ped[name + "_t"], ped[name + "_v"]):
            ev.append((t, f"cc {t:.9f} {cc} {int(v)}"))
    ev.sort(key=lambda e: e[0])
    with open(path, "w") as f:
        f.write("\n".join(e[1] for e in ev) + "\n")


@torch.no_grad()
def python_render(model, notes, ped, seconds):
    cfg = model.cfg
    n_samples = int(seconds * cfg.sample_rate)
    perf = _perf_from_notes(notes, ped, 0.0, seconds, 0.0, model.n_frames(n_samples), cfg)
    perf = {k: v[None] for k, v in perf.items()}
    perf["mask"] = torch.ones_like(perf["pitch"], dtype=torch.bool)
    perf["condition"] = torch.tensor([year_to_condition(2018)])
    g = torch.Generator().manual_seed(0)
    return model(perf, n_samples, block_seconds=2.0, generator=g, residual=False, floor=False)


def err_db(ref, got):
    ref, got = np.asarray(ref, np.float64), np.asarray(got, np.float64)
    return 10 * np.log10(np.sum((ref - got) ** 2) / max(np.sum(ref ** 2), 1e-30) + 1e-30)


def band_frames(x, sr, frame=0.1):
    """Level (dB) per 1/3-octave band (100 Hz - 10 kHz) and frame."""
    n = int(frame * sr)
    F = len(x) // n
    X = np.abs(np.fft.rfft(x[: F * n].reshape(F, n) * np.hanning(n), axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / sr)
    edges = 100 * 2 ** (np.arange(21) / 3)
    B = np.stack([X[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in zip(edges[:-1], edges[1:])], 1)
    return 10 * np.log10(B + 1e-20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/physics_revamp/round2/train/best.pt")
    ap.add_argument("--bundle", default="vst/bundle/piano.bin")
    ap.add_argument("--data", default="data/maestro24k")
    ap.add_argument("--piece")
    ap.add_argument("--start", type=float, default=30.0)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--out", default="scratch/vst/render")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.piece:
        notes, ped = excerpt(args.data, args.piece, args.start, args.seconds)
        label = f"{args.piece} from {args.start:g} s"
    else:
        notes, ped = synthetic()
        label = "synthetic"
    seconds = float(notes[:, 2].max()) + 2.0
    ev_path = os.path.join(args.out, "events.txt")
    write_events(ev_path, notes, ped)
    print(f"{label}: {len(notes)} notes, {seconds:.1f} s")

    cpp = {}
    for tag, extra in (("all", []), ("quiet", ["--no-noise"])):
        taps = os.path.join(args.out, f"cpp_{tag}.bin")
        r = subprocess.run([EXE, args.bundle, ev_path, os.path.join(args.out, f"cpp_{tag}.wav"), "--seconds", f"{seconds}",
                            "--variation", "0", "--corrector", "0", "--taps", taps] + extra, capture_output=True, text=True)
        print(f"  C++ ({tag}): {r.stdout.strip()} {r.stderr.strip()}")
        cpp[tag] = read_bundle(taps)

    model = load_model(args.model, device="cpu").eval()
    model.strike_on = False
    ref = python_render(model, notes, ped, seconds)
    model_q = load_model(args.model, device="cpu", use_noise=False).eval()
    model_q.strike_on = False
    ref_q = python_render(model_q, notes, ped, seconds)

    c = cpp["all"]
    sb = ref["strings_bus"][0].numpy()  # [2 buses, ch, T]
    print("  strings, vertical L / R: %.1f / %.1f dB" % (err_db(sb[0, 0], c["vL"]), err_db(sb[0, 1], c["vR"])))
    print("  strings, in-plane L / R: %.1f / %.1f dB" % (err_db(sb[1, 0], c["hL"]), err_db(sb[1, 1], c["hR"])))
    print("  sympathetic strings: %.1f dB" % err_db(ref["symp"][0].numpy(), c["symp"]))
    imp = ref["impulse"][0].numpy()
    print("  knock impulse L / R: %.1f / %.1f dB" % (err_db(imp[0], c["impL"]), err_db(imp[1], c["impR"])))
    a = ref_q["audio"][0].numpy()
    q = cpp["quiet"]
    print("  output, noise off, L / R: %.1f / %.1f dB" % (err_db(a[0], q["left"]), err_db(a[1], q["right"])))
    sr = model.cfg.sample_rate
    bn_ref, bn_cpp = band_frames(ref["noise"][0].numpy(), sr), band_frames(c["noise"], sr)
    loud = bn_ref > bn_ref.max() - 60
    d = (bn_cpp - bn_ref)[loud]
    print("  noise per band and 100 ms frame (within 60 dB of its peak, n=%d): median %+.2f dB, IQR %.2f dB, "
          "long-term per band max |diff| %.2f dB" % (loud.sum(), np.median(d), np.subtract(*np.percentile(d, [75, 25])),
                                                   np.max(np.abs(10 * np.log10(np.mean(10 ** (bn_cpp / 10), 0) /
                                                                               np.mean(10 ** (bn_ref / 10), 0))))))
    full_ref, full_cpp = ref["audio"][0].numpy(), np.stack([c["left"], c["right"]])
    print("  output with noise, level re Python: %+.3f dB" % (10 * np.log10(np.sum(full_cpp ** 2) / np.sum(full_ref ** 2))))
    import soundfile as sf
    sf.write(os.path.join(args.out, "python.wav"), full_ref.T, sr)


if __name__ == "__main__":
    main()

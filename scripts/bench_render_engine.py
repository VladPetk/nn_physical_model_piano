"""Render the evaluation instrument's excerpts (pianonn/bench.py) with the physical engine fitted to Pianoteq's notes
(runs/pianoteq/fit1): each excerpt with its 4 s of MIDI context before it (MaestroSegments.item_at on the music set,
condition 15, per-strike variation on), the excerpt's 8 s written as excerptNN.wav.

    python scripts/bench_render_engine.py --ckpt runs/pianoteq/fit1/best.pt --out runs/pianoteq/fit1/bench
"""
import argparse
import os
import pickle
import sys

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.data import MaestroSegments, collate  # noqa: E402
from pianonn.metrics import render  # noqa: E402
from pianonn.render import load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--residual", action="store_true")
ap.add_argument("--bench", default="data/pianoteq/bench/bench.pkl")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.cuda.set_per_process_memory_fraction(0.6)
model = load_model(a.ckpt, device="cuda")
ex = pickle.load(open(a.bench, "rb"))
ds = MaestroSegments("data/pianoteq/steinway_d_dry_music", "test", model.cfg, segment=8.0, warmup=ex[0]["preroll"],
                     lookback=12.0, cond=15)
with torch.no_grad():
    for i, e in enumerate(ex):
        it = ds.item_at(e["id"], e["ts"] - e["preroll"])
        b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in collate([it]).items()}
        y = render(model, b, a.residual, seed=i)[0].cpu().numpy()
        sf.write(os.path.join(a.out, f"excerpt{i:02d}.wav"), y.T, 24000, subtype="FLOAT")
        print(i, e["id"][16:50], y.shape, flush=True)

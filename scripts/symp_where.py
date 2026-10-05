"""docs/physics_revamp.md 16. Where does the sympathetic bank's sound go? Its output alone (through the room) against the whole render, per
1/3-octave band, over frames with the pedal down / up, for the bank as is and +20 dB (held-out clips)."""
import sys, json, os; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np, torch
from pianonn import measures as M
from pianonn.render import load_variant
from pianonn.dsp import fft_convolve
from error_predict import band_db, BANDS, context, HOP, SR
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.6)
pieces = [p for p in json.load(open("data/maestro24k/index.json")) if p["year"] == 2018 and p["split"] != "train"]
rng = np.random.default_rng(0)
ev = [{"piece": p["id"], "onset": float(rng.uniform(5, p["duration"] - 15))} for p in rng.choice(pieces, 32, replace=True)]
for opt in ("", ":symp_gain_db=20"):
    _, model, _ = load_variant(f"m=runs/physics_revamp/round2/train/best.pt:physics{opt}", device=dev); model.strike_on = False
    got = []
    class Probe(torch.nn.Module):
        def __init__(s): super().__init__(); s.cfg = model.cfg
        def forward(s, b, n, **kw):
            out = model(b, n, **kw); ir = model.room(b["condition"])
            sy = fft_convolve(out["symp"][:, None], ir[:, :1]).sum(1)  # the bank enters the vertical bus
            got.append(sy[..., int(M.WARMUP * SR):].float().cpu().numpy()); return out
    c = M.render_clips("data/maestro24k", ev, [("m", Probe(), False)], model.cfg, dev, pre=0, post=10, batch=2)
    sy = np.concatenate(got)
    rs = {"down": [], "up": []}
    for e, x, s in zip(ev, c["m"], sy):
        bt, times = band_db(x); bs, _ = band_db(s.T)
        z = dict(np.load(os.path.join("data/maestro24k", [p for p in pieces if p["id"] == e["piece"]][0]["midi"])))
        h, _, snd = context(z["notes"], z["sustain_t"], z["sustain_v"], z["soft_t"], z["soft_v"], e["onset"] + times)
        loud = bt > bt.max(0) - 40
        d = np.where(loud, bs - bt, np.nan)
        rs["down"].append(d[h[:, -2] >= 0.5]); rs["up"].append(d[h[:, -2] < 0.5])
    print(f"bank{opt or ' as is'}: bank re the whole render (dB, median over frames), per band")
    print("band Hz   " + " ".join(f"{lo:6.0f}" for lo, _ in BANDS))
    for k in ("down", "up"):
        a = np.concatenate(rs[k])
        print(f"pedal {k:4s} " + " ".join(f"{np.nanmedian(a[:, j]):+6.1f}" for j in range(len(BANDS))) + f"  ({len(a)} frames)")
    del model; torch.cuda.empty_cache()

"""Feasibility test (docs/pianoteq.md 11): can a causal per-sample recurrence (pianonn/ssm.py, Piano-SSM as published)
sound like Pianoteq's isolated notes?

Slice: the main set, keys --keys (default C4-B4), every velocity but the held-out ones (50, 90) for training, 3 takes
each; windows from 10 control frames (50 ms) before the note-on, --seconds long (the key is held throughout). The model is
deterministic; the takes are three targets for the same input. Loss: the paper's SMML. Validation every --val-every
steps on the held-out velocities: SMML, and the distance in the energy score's view (pianonn/spectral_es.BandLevels:
left / right band levels in dB, 3 resolutions, mean |a - b|) to each take, against the takes' distance to each other (the
floor a deterministic model cannot beat). ``--overfit N``: train and validate on N fixed training strikes (capacity).

    python scripts/ssm_notes.py --out runs/ssm/octave1 --minutes 20
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.spectral_es import FLOOR_DB, BandLevels, distance  # noqa: E402
from pianonn.ssm import PianoSSM, smml  # noqa: E402

SR, HOP, PRE_FRAMES = 24000, 120, 10


def load(root, keys, vels, seconds):
    rows = json.load(open(os.path.join(root, "index.json")))
    n = int(seconds * SR)
    frames = n // HOP
    out = []
    for r in rows:
        if r["set"] != "main" or r["key"] not in keys or r["vel"] not in vels:
            continue
        x = sf.read(os.path.join(root, r["file"]), dtype="float32", always_2d=True, start=r["start"], frames=r["length"])[0].T
        a = r["note_on"] - PRE_FRAMES * HOP
        y = x[:, max(a, 0):a + n]
        if a < 0:
            y = np.pad(y, ((0, 0), (-a, 0)))
        y = np.pad(y, ((0, 0), (0, n - y.shape[1])))
        roll = np.zeros((88, frames), np.float32)
        off = PRE_FRAMES + int(round(r["hold"] * SR / HOP))
        roll[r["key"] - 21, PRE_FRAMES:off] = r["vel"] / 127
        out.append({"key": r["key"], "vel": r["vel"], "take": r["take"], "audio": torch.from_numpy(y), "roll": torch.from_numpy(roll)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/pianoteq/steinway_d_dry")
    ap.add_argument("--keys", type=int, nargs=2, default=[60, 71])
    ap.add_argument("--hold-out", type=int, nargs="*", default=[50, 90])
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--init", choices=("paper", "piano"), default="paper")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.9)
    torch.manual_seed(0)
    logf = open(os.path.join(args.out, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    keys = set(range(args.keys[0], args.keys[1] + 1))
    all_vels = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 112, 127}
    train = load(args.root, keys, all_vels - set(args.hold_out), args.seconds)
    val = load(args.root, keys, set(args.hold_out), args.seconds)
    if args.overfit:
        g = np.random.default_rng(0)
        train = [train[i] for i in g.choice(len(train), args.overfit, replace=False)]
        val = train
    model = PianoSSM(H=args.H, init=args.init).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    log(f"=== {time.ctime()} {vars(args)}\ntraining strikes {len(train)}, validation {len(val)}, model {n_par} parameters")
    lev = BandLevels(SR, view="lr").to(dev)
    A = torch.stack([s["audio"] for s in train]).to(dev)
    R = torch.stack([s["roll"] for s in train]).to(dev)
    # validation: one render per (key, velocity), against its takes
    groups = {}
    for s in val:
        groups.setdefault((s["key"], s["vel"]), []).append(s)
    floor = []
    for g_ in groups.values():
        L = [lev(s["audio"][None].to(dev)) for s in g_]
        fl = [v.amax((2, 3), keepdim=True) - FLOOR_DB for v in L[0]]
        floor += [float(distance(L[i], L[j], fl)) for i in range(len(L)) for j in range(i + 1, len(L))]
    take_floor = float(np.mean(floor)) if floor else float("nan")
    opt = torch.optim.Adam(model.parameters(), args.lr, weight_decay=1e-4)

    @torch.no_grad()
    def validate(step):
        model.eval()
        d_all, s_all = [], []
        per_vel = {}
        for (key, vel), g_ in groups.items():
            y = model(g_[0]["roll"][None].to(dev), HOP)
            ly = lev(y)
            for s in g_:
                t = s["audio"][None].to(dev)
                lt = lev(t)
                fl = [v.amax((2, 3), keepdim=True) - FLOOR_DB for v in lt]
                d = float(distance(ly, lt, fl))
                d_all.append(d)
                per_vel.setdefault(vel, []).append(d)
                s_all.append(float(smml(y, t, SR)[0]))
        model.train()
        log(f"val step {step}: distance to the takes {np.mean(d_all):.2f} dB (takes to each other {take_floor:.2f}); "
            + " ".join(f"v{v} {np.mean(d):.2f}" for v, d in sorted(per_vel.items())) + f"; SMML {np.mean(s_all):.3f}")
        return float(np.mean(d_all))

    validate(0)
    t0, step, hist = time.time(), 0, []
    total_s = args.minutes * 60
    while time.time() - t0 < total_s:
        step += 1
        frac = (time.time() - t0) / total_s
        lr = args.lr * min(1.0, step / args.warmup) * 0.5 * (1 + math.cos(math.pi * frac))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        i = torch.randint(len(A), (min(args.batch, len(A)),))
        y = model(R[i], HOP)
        loss, parts = smml(y, A[i], SR)
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e3))
        opt.step()
        hist.append((float(loss), gn))
        if step % 25 == 0:
            h = np.array(hist[-25:])
            log(f"step {step} loss {h[:, 0].mean():.4f} gnorm {h[:, 1].mean():.3g} lr {lr:.2e} "
                f"({(time.time() - t0) / step:.2f} s/step, mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G)")
        if step % args.val_every == 0:
            validate(step)
    validate(step)
    torch.save({"model": model.state_dict(), "args": vars(args), "step": step}, os.path.join(args.out, "last.pt"))
    # listening: per held-out (key, velocity) the model, then Pianoteq's first take, 8 s each
    with torch.no_grad():
        model.eval()
        lst = load(args.root, keys, set(args.hold_out) if not args.overfit else {s["vel"] for s in val}, 8.0)
        seen, seq = set(), []
        for s in lst:
            if (s["key"], s["vel"]) in seen or (args.overfit and (s["key"], s["vel"]) not in groups):
                continue
            seen.add((s["key"], s["vel"]))
            y = model(s["roll"][None].to(dev), HOP)[0].cpu().numpy()
            gap = np.zeros((2, SR // 2), np.float32)
            seq += [y, gap, s["audio"].numpy(), gap, gap]
        sf.write(os.path.join(args.out, "model_then_pianoteq.wav"), np.concatenate(seq, 1).T.clip(-1, 1), SR)
    log(f"done: {step} steps")


if __name__ == "__main__":
    main()

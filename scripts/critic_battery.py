"""The known-change battery for critics (docs/pianoteq.md 10): what can each critic learn to see?

Pianoteq's main-set strikes (every 2nd key, 3 takes; windows of 2 s from 50 ms before the note-on). For each known
change (scripts/judge_check.change) a fresh critic is trained to tell a take from another take of the same strike with
the change applied (training velocities 30 / 70 / 112), and judged on the held-out velocities 50 / 90: held-out AUC at
fixed steps. "null" is the other take unchanged: the critic must not separate takes (AUC ~0.5). Pass mark (mine): AUC
>= 0.75 at the last step for every audible-size change, ~0.5 for null.

    python scripts/critic_battery.py --critics msstft mpd --out runs/judges/critics
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_check import CHANGES, SR, change, strikes  # noqa: E402
from pianonn import critics_pub as P  # noqa: E402


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def pairs(S, dev, n=int(2.0 * SR)):
    """(real, other take) for every take of every strike, cut to the first n samples."""
    real, other = [], []
    for st in S:
        X = st["takes"][..., :n]
        for t in range(3):
            real.append(X[t])
            other.append(X[(t + 1) % 3])
    return torch.stack(real).to(dev), torch.stack(other).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--critics", nargs="+", default=["msstft", "mpd"])
    ap.add_argument("--changes", nargs="+", default=["null", *CHANGES])
    ap.add_argument("--notes", default="data/pianoteq/steinway_d_dry")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--eval-at", type=int, nargs="+", default=[100, 250, 500])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.5)
    keys = range(21, 109, 2)
    tr_real, tr_other = pairs(strikes(args.notes, keys, (30, 70, 112)), dev)
    va_real, va_other = pairs(strikes(args.notes, keys, (50, 90)), dev)
    print(f"windows: training {len(tr_real)}, held out {len(va_real)}", flush=True)
    res = {}
    for kind in args.critics:
        for ch in args.changes:
            fake_of = (lambda x: x) if ch == "null" else (lambda x, c=ch: change(c, x))
            with torch.no_grad():
                tr_fake = torch.cat([fake_of(tr_other[i:i + 16]) for i in range(0, len(tr_other), 16)])
                va_fake = torch.cat([fake_of(va_other[i:i + 16]) for i in range(0, len(va_other), 16)])
            torch.manual_seed(0)
            critic = P.PublishedCritics((kind,)).to(dev)
            opt = torch.optim.Adam(critic.parameters(), 3e-4, betas=(0.5, 0.9))  # EnCodec's
            g = torch.Generator().manual_seed(0)
            t0, r, losses = time.time(), {}, []
            for step in range(1, args.steps + 1):
                i = torch.randint(len(tr_real), (args.batch,), generator=g)
                loss = P.d_loss(critic(tr_real[i])[0], critic(tr_fake[i])[0])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
                if step in args.eval_at:
                    critic.eval()
                    with torch.no_grad():
                        sr_ = torch.cat([P.score(critic(va_real[j:j + 16])[0]) for j in range(0, len(va_real), 16)])
                        sf_ = torch.cat([P.score(critic(va_fake[j:j + 16])[0]) for j in range(0, len(va_fake), 16)])
                    critic.train()
                    r[step] = auc(sr_.cpu(), sf_.cpu())
                    r[f"loss{step}"] = float(np.mean(losses[-50:]))
            res[f"{kind}/{ch}"] = r
            print(f"{kind:7s} {ch:7s} held-out AUC " + " ".join(f"{s}: {a:.3f}" for s, a in r.items() if isinstance(s, int))
                  + " | critic loss " + " ".join(f"{r[f'loss{s}']:.3f}" for s in args.eval_at)
                  + f"  ({time.time() - t0:.0f} s)", flush=True)
            json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1)
            del critic, opt, tr_fake, va_fake
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

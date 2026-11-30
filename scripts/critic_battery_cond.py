"""The known-change battery for the conditional waveform critics (pianonn/critics_cond.py; docs/pianoteq.md 17).

As scripts/critic_battery.py (a fresh critic per known change, trained to tell a take from another take of the same
strike with the change applied; training velocities 30 / 70 / 112, held-out AUC on 50 / 90; "null": the other take
unchanged, which a critic must not separate, AUC ~0.5), but each critic is told the strike's MIDI (key, velocity,
note-on 50 ms into the window, held throughout, no pedal) and trains longer (--steps). Pass mark (mine): held-out
AUC >= 0.75 at the last step for every audible-size change, ~0.5 for null.

    python scripts/critic_battery_cond.py --out runs/judges/cond1
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from critic_battery import auc  # noqa: E402
from judge_check import CHANGES, PRE, SR, change, strikes  # noqa: E402
from pianonn import critics_pub as P  # noqa: E402
from pianonn.critic import FEAT_HOP, N_FEAT, STRIKE_TAU  # noqa: E402
from pianonn.critics_cond import CondCritics  # noqa: E402
from pianonn.physics import LOWEST_MIDI  # noqa: E402

LEN = 2.0


def iso_state(key, vel, n):
    f = n // FEAT_HOP + 1
    t = torch.arange(f) * FEAT_HOP / SR - PRE
    s = torch.zeros(N_FEAT, f)
    k = key - LOWEST_MIDI
    s[k] = (t >= 0).float() * vel / 127
    s[88 + k] = (t >= 0).float() * vel / 127 * torch.exp(-t.clamp(min=0) / STRIKE_TAU)
    return s


def pairs(S, dev, n=int(LEN * SR)):
    real, other, state = [], [], []
    for st in S:
        X = st["takes"][..., :n]
        s = iso_state(st["key"], st["vel"], n)
        for t in range(3):
            real.append(X[t])
            other.append(X[(t + 1) % 3])
            state.append(s)
    return torch.stack(real).to(dev), torch.stack(other).to(dev), torch.stack(state).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--critics", nargs="+", default=["mpd", "msd"])
    ap.add_argument("--changes", nargs="+", default=["null", "level", "shelf", "attack", "decay", "beat", "noise", "side", "level10"])
    ap.add_argument("--notes", default="data/pianoteq/steinway_d_dry")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-at", type=int, nargs="+", default=[500, 1000, 2000])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.5)
    keys = range(21, 109, 2)
    tr_real, tr_other, tr_s = pairs(strikes(args.notes, keys, (30, 70, 112)), dev)
    va_real, va_other, va_s = pairs(strikes(args.notes, keys, (50, 90)), dev)
    log = open(os.path.join(args.out, "log.txt"), "a")
    print(f"=== {time.ctime()} {vars(args)}\nwindows: training {len(tr_real)}, held out {len(va_real)}", file=log, flush=True)
    res = {}
    for kind in args.critics:
        for ch in args.changes:
            fake_of = (lambda x: x) if ch == "null" else (lambda x, c=ch: change(c, x))
            with torch.no_grad():
                tr_fake = torch.cat([fake_of(tr_other[i:i + 16]) for i in range(0, len(tr_other), 16)])
                va_fake = torch.cat([fake_of(va_other[i:i + 16]) for i in range(0, len(va_other), 16)])
            torch.manual_seed(0)
            critic = CondCritics((kind,)).to(dev)
            opt = torch.optim.Adam(critic.parameters(), 2e-4, betas=(0.8, 0.99))  # HiFi-GAN's
            g = torch.Generator().manual_seed(0)
            t0, r, losses = time.time(), {}, []
            for step in range(1, args.steps + 1):
                i = torch.randint(len(tr_real), (args.batch,), generator=g)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = P.d_loss(critic(tr_real[i], tr_s[i])[0], critic(tr_fake[i], tr_s[i])[0])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
                if not math.isfinite(losses[-1]):
                    break
                if step in args.eval_at:
                    critic.eval()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        sr_ = torch.cat([P.score(critic(va_real[j:j + 8], va_s[j:j + 8])[0]).float() for j in range(0, len(va_real), 8)])
                        sf_ = torch.cat([P.score(critic(va_fake[j:j + 8], va_s[j:j + 8])[0]).float() for j in range(0, len(va_fake), 8)])
                    critic.train()
                    r[step] = auc(sr_.cpu(), sf_.cpu())
                    r[f"loss{step}"] = float(np.mean(losses[-100:]))
            res[f"{kind}/{ch}"] = r
            line = (f"{kind:4s} {ch:8s} held-out AUC " + " ".join(f"{s}: {a:.3f}" for s, a in r.items() if isinstance(s, int))
                    + " | critic loss " + " ".join(f"{r[f'loss{s}']:.3f}" for s in args.eval_at if f"loss{s}" in r)
                    + f"  ({time.time() - t0:.0f} s)")
            print(line, flush=True)
            print(line, file=log, flush=True)
            json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1)
            del critic, opt, tr_fake, va_fake
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

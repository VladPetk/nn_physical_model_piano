"""How well can a fresh critic tell a model from the reference piano? (docs/pianoteq.md 8; a classifier two-sample test)

For each model, a critic of ``pianonn.critic`` built anew (other STFT resolutions than the training critic's, another
seed) is trained to tell the model's windows from the reference's on the same MIDI (training pieces and the note set's
training velocities), and judged on windows it never saw (validation pieces; the held-out velocities 50 and 90): the
held-out AUC and the critic's held-out loss at fixed steps, for music and notes. The faster and the more surely it
learns to tell them apart, the further the model is from the reference. Every model meets the same windows, the same
critic initialisation and the same minibatch order.

    python scripts/critic_test.py --models physics=runs/pianoteq/gan1/last.pt:physics \
        net1=runs/pianoteq/net1/last.pt:residual gan1=runs/pianoteq/gan1/last.pt:residual --out runs/pianoteq/gan1/test
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.critic import Critic, d_loss, midi_state, score  # noqa: E402
from pianonn.data import MaestroSegments, PianoteqSegments, collate  # noqa: E402
from pianonn.render import load_model  # noqa: E402

RESOLUTIONS = ((512, 128), (2048, 512))


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def knob(name, x, sr):
    """A known change to the reference's audio: a level step, a band cut at 1-2 kHz, or a high shelf (+3 dB above
    1.4 kHz, the October check's)."""
    if name.startswith("level"):
        return x * 10 ** (float(name[5:]) / 20)
    f = torch.fft.rfftfreq(x.shape[-1], 1 / sr)
    if name.startswith("band"):
        g = torch.where((f >= 1000) & (f < 2000), 10 ** (float(name[4:]) / 20), 1.0)
    else:  # shelf: raised-sine from 700 Hz to 1.4 kHz
        t = ((torch.log2(f.clamp(min=1)) - np.log2(700)) / 1.0).clamp(0, 1)
        g = 10 ** (float(name[5:]) * torch.sin(0.5 * np.pi * t) ** 2 / 20)
    return torch.fft.irfft(torch.fft.rfft(x) * g, x.shape[-1])


def windows(cfg, args):
    """``{split: [(kind, item), ...]}``: music and notes windows, fixed."""
    seg = (cfg, 2.0, 1.0, 12.0)
    out = {}
    for split, n, seed in (("train", args.n_train, 11), ("validation", args.n_val, 12)):
        m = MaestroSegments(args.music, split, *seg, length=n // 2, deterministic=True, seed=seed, cond=args.cond)
        t = PianoteqSegments(args.notes, split, *seg, length=n // 2, deterministic=True, seed=seed, cond=args.cond)
        out[split] = [("music", m[i]) for i in range(n // 2)] + [("notes", t[i]) for i in range(n // 2)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="label=checkpoint:physics|residual")
    ap.add_argument("--music", default="data/pianoteq/steinway_d_dry_music")
    ap.add_argument("--notes", default="data/pianoteq/steinway_d_dry")
    ap.add_argument("--cond", type=int, default=15)
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--n-val", type=int, default=192)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-at", type=int, nargs="+", default=[100, 300, 700, 1500])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--knobs", nargs="*", default=[],
                    help="instead of models: known changes to the reference's own audio (level-3, level-6, band-6, shelf+3)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.9)
    log = open(os.path.join(args.out, "log.txt"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"=== {time.ctime()} {vars(args)}")
    pools, results = None, {}
    for spec in args.models + [f"{k}=knob" for k in args.knobs]:
        label, rest = spec.split("=", 1)
        ckpt, mode = rest.rsplit(":", 1) if rest != "knob" else (args.models[0].split("=", 1)[1].rsplit(":", 1)[0], "knob")
        model = load_model(ckpt, device=device).to(device).eval()
        cfg, sr = model.cfg, model.cfg.sample_rate
        if pools is None:  # the windows, the reference's audio and the MIDI state, once
            t0 = time.time()
            wins = windows(cfg, args)
            pools = {}
            for split, ws in wins.items():
                batches = [collate([it for _, it in ws[i:i + 4]]) for i in range(0, len(ws), 4)]
                real, state = [], []
                for b in batches:
                    s, n = int(b["loss_start"][0]), b["audio"].shape[-1]
                    real.append(b["audio"][..., s:])
                    state.append(midi_state(b, s, n - s, cfg.hop, sr).half())
                pools[split] = {"kinds": np.array([k for k, _ in ws]), "batches": batches,
                                "real": torch.cat(real), "state": torch.cat(state)}
            say(f"windows: {', '.join(f'{k} {len(v)}' for k, v in wins.items())} ({time.time() - t0:.0f} s)")
        if label.startswith("_"):  # a model given only for its config and the windows (with --knobs)
            del model
            continue
        t0 = time.time()
        fake = {}
        if mode == "knob":
            fake = {split: knob(label, p["real"], sr) for split, p in pools.items()}
        with torch.no_grad():
            for split, p in (pools.items() if mode != "knob" else ()):
                ys = []
                for j, b in enumerate(p["batches"]):
                    b = {k: v.to(device) for k, v in b.items()}
                    s, n = int(b["loss_start"][0]), b["audio"].shape[-1]
                    g = torch.Generator(device=device).manual_seed(1000 + j)
                    ys.append(model(b, n, residual=mode == "residual", generator=g)["audio"][..., s:].float().cpu())
                fake[split] = torch.cat(ys)
        del model
        torch.cuda.empty_cache()
        say(f"{label}: rendered ({time.time() - t0:.0f} s)")

        torch.manual_seed(args.seed)
        critic = Critic(RESOLUTIONS).to(device)
        opt = torch.optim.Adam(critic.parameters(), args.lr, betas=(0.8, 0.99))
        g = torch.Generator().manual_seed(args.seed)
        tr, va = pools["train"], pools["validation"]
        res, losses, t0 = {}, [], time.time()

        @torch.no_grad()
        def held_out():
            critic.eval()
            sr_, sf_, lr_, lf_ = [], [], [], []
            for i in range(0, len(va["real"]), args.batch):
                st = va["state"][i:i + args.batch].to(device).float()
                o_r = critic(va["real"][i:i + args.batch].to(device), st)[0]
                o_f = critic(fake["validation"][i:i + args.batch].to(device), st)[0]
                sr_ += score(o_r).tolist()
                sf_ += score(o_f).tolist()
                lr_ += torch.stack([((o - 1) ** 2).mean(1) for o in o_r]).sum(0).tolist()
                lf_ += torch.stack([(o ** 2).mean(1) for o in o_f]).sum(0).tolist()
            critic.train()
            sr_, sf_, lr_, lf_ = map(np.array, (sr_, sf_, lr_, lf_))
            r = {}
            for kind in ("music", "notes", "all"):
                m = np.ones(len(sr_), bool) if kind == "all" else va["kinds"] == kind
                r[kind] = {"auc": auc(sr_[m], sf_[m]), "loss": float(np.mean(lr_[m] + lf_[m]))}
            return r

        for step in range(1, args.steps + 1):
            i = torch.randint(len(tr["real"]), (args.batch,), generator=g)
            st = tr["state"][i].to(device).float()
            loss = d_loss(critic(tr["real"][i].to(device), st)[0], critic(fake["train"][i].to(device), st)[0])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
            if step in args.eval_at:
                r = held_out()
                r["train_loss"] = float(np.mean(losses[-50:]))
                res[step] = r
                say(f"{label:10s} step {step:5d}: held-out AUC music {r['music']['auc']:.3f} notes "
                    f"{r['notes']['auc']:.3f} all {r['all']['auc']:.3f}; held-out loss music {r['music']['loss']:.3f} "
                    f"notes {r['notes']['loss']:.3f}; training loss {r['train_loss']:.3f} ({time.time() - t0:.0f} s)")
        results[label] = res
        json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=1)
        del critic, opt, fake
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

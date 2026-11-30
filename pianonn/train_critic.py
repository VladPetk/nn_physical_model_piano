"""Train the engine's networks against a learned critic (2026-11-11, docs/pianoteq.md 8).

The generator is the frozen engine plus its two networks: the aware residual inside the oscillator bank (per note,
per partial gain curves, per-note noise, onset corrections; random inputs per note) and the causal sample-rate network
after the room (``pianonn/postnet.py``). The critic (``pianonn/critic.py``) is conditional on the MIDI and judges
windows of the reference piano against the model's, at three STFT resolutions over the whole band.

The objective is HiFi-GAN's without its mel term (least squares plus feature matching, weight 2): no hand-built
distance. HiFi-GAN's mel term speeds up a generator that starts from nothing; this one starts from the engine. As in
GAN-TTS, the only judge is learned. The critic is primed first on the engine's renders (``--prime`` steps, the
networks held at the identity; an unprimed critic let a generator drift, generative_stage 7.3).

Batches mix the reference's music (``--music``, MAESTRO layout) and its isolated notes (``--notes``,
``scripts/pianoteq_notes.py``; the main set's velocities ``--hold-out`` kept for evaluation): music for what is played,
the note set for every key, velocity and pedal state, the loud strikes that music rarely has included.

    python -m pianonn.train_critic --init-from runs/pianoteq/fit1/best.pt --out runs/pianoteq/gan1 --minutes 40
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import PianoConfig
from .critic import Critic, d_loss, fm_loss, g_loss, midi_state, score
from .data import MaestroSegments, PianoteqSegments, collate
from .spectral_es import EnergyScore
from .synth import NeuralPhysicalPiano

TRAINABLE = ("context.", "noise.att", "postnet.")
OCTAVES = [0, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 12001]


def octave_power(x, sr):
    """``x[B, 2, T]`` -> ``[2, 9]`` pooled power of mid and side per octave band."""
    f = torch.fft.rfftfreq(x.shape[-1], 1 / sr, device=x.device)
    M = torch.stack([((f >= a) & (f < b)).float() for a, b in zip(OCTAVES[:-1], OCTAVES[1:])])
    ms = torch.stack([0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])])  # [2, B, T]
    return ((torch.fft.rfft(ms).abs() ** 2) @ M.T).sum(1).double()


class SpreadMonitor:
    """Held-out isolated notes (the main set's held-out velocities, every 6th key, 3 takes each): per register the
    model's draw-to-draw distance against Pianoteq's take-to-take distance, and the model's distance to the takes
    (1/3-octave band levels of mid, 11 ms frames, 0-4 s after the note-on; mean |a - b| dB, floored 80 dB below the
    strike's maximum; as scratch/pianoteq/take_floor.py). Draw spread above take spread while the distance to the
    takes stalls is the energy score buying spread instead of a fix (docs/pianoteq.md 9)."""

    REGISTERS = ((21, 48, "A0-B2"), (48, 72, "C3-B4"), (72, 109, "C5-C8"))

    def __init__(self, root, hold_out, sr, key_step=6):
        import soundfile as sf

        with open(os.path.join(root, "index.json")) as f:
            rows = json.load(f)
        self.sr = sr
        c = 25 * 2 ** (np.arange(0, 28) / 3)
        self.centers = c[c < 10000]
        self.strikes = []
        for key in range(21, 109, key_step):
            for vel in hold_out:
                takes = sorted([r for r in rows if r["set"] == "main" and r["key"] == key and r["vel"] == vel],
                               key=lambda r: r["take"])
                if len(takes) < 2:
                    continue
                reps = []
                for r in takes:
                    x = sf.read(os.path.join(root, r["file"]), dtype="float64", always_2d=True, start=r["start"],
                                frames=r["length"])[0].T
                    reps.append(self.rep(x, r["note_on"] / sr))
                self.strikes.append((takes[0], reps))

    def rep(self, x, on):
        m = 0.5 * (x[0] + x[1])
        a = int(round(on * self.sr))
        y = m[a:a + 4 * self.sr]
        y = np.pad(y, (0, 4 * self.sr - len(y)))
        n, hop = 1024, 256
        fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, (n // 2, n // 2)), n)[::hop] * np.hanning(n)
        P = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        f = np.fft.rfftfreq(n, 1 / self.sr)
        B = np.stack([P[:, (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))].sum(1) for c in self.centers], 1)
        return 10 * np.log10(B + 1e-20)

    @torch.no_grad()
    def __call__(self, model, residual, cond):
        from .render import render_notes

        model.eval()
        per = {}
        for r, takes in self.strikes:
            on = r["note_on"] / self.sr
            notes = np.array([[r["key"], on, on + 4.5, r["vel"]]])
            pedals = {k: np.array(v) for k, v in (("sustain_t", [0.0]), ("sustain_v", [0.0]), ("sostenuto_t", [0.0]),
                                                  ("sostenuto_v", [0.0]), ("soft_t", [0.0]), ("soft_v", [0.0]))}
            draws = [self.rep(render_notes(model, notes, pedals, condition=cond, tail=0.0, seed=sd, residual=residual,
                                           floor=False).astype(np.float64), on) for sd in (11, 12)]
            fl = max(t.max() for t in takes) - 80
            d = lambda a, b: float(np.abs(np.maximum(a, fl) - np.maximum(b, fl)).mean())
            tt = np.mean([d(takes[i], takes[j]) for i in range(len(takes)) for j in range(i + 1, len(takes))])
            mt = np.mean([d(m, t) for m in draws for t in takes])
            for lo, hi, name in self.REGISTERS:
                if lo <= r["key"] < hi:
                    per.setdefault(name, []).append((tt, d(draws[0], draws[1]), mt))
        model.train()
        return {name: [float(np.mean([v[i] for v in vs])) for i in range(3)] for name, vs in per.items()}


class Mixed(Dataset):
    """Batch slot ``i % len(pattern)`` comes from ``parts[pattern[slot]]`` (each part samples at random)."""

    def __init__(self, parts, pattern, length):
        self.parts, self.pattern, self.length = parts, pattern, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        return self.parts[self.pattern[i % len(self.pattern)]][i // len(self.pattern)]


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


class GradClip:
    """Scale a gradient back when its norm exceeds ``k`` times its running typical norm (as train.py, per network)."""

    def __init__(self, k=4.0):
        self.k, self.typical = k, None

    def __call__(self, params):
        ps = [p for p in params if p.grad is not None]
        norm = float(torch.stack([p.grad.norm() for p in ps]).norm()) if ps else 0.0
        if not math.isfinite(norm):
            return norm, False
        limit = self.k * self.typical if self.typical else math.inf
        if norm > limit:
            for p in ps:
                p.grad.mul_(limit / norm)
        self.typical = norm if self.typical is None else 0.98 * self.typical + 0.02 * min(norm, limit)
        return norm, True


def build_model(args, device, log):
    from .render import _parse_value, load_weights

    src = torch.load(args.init_from, map_location="cpu")
    overrides = {k: _parse_value(v) for k, v in (o.split("=", 1) for o in args.cfg)}
    cfg = PianoConfig.from_dict({**src["cfg"], **overrides})
    model = NeuralPhysicalPiano(cfg).to(device)
    sd = src["model"]
    if args.fresh_residual:
        sd = {k: v for k, v in sd.items() if not k.startswith(("context.", "postnet."))}
    load_weights(model, sd, log=log)
    model.strike_on = model.strike_on and not args.no_strike
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(TRAINABLE))
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"generator: {args.init_from}{', networks fresh' if args.fresh_residual else ''}; trainable {n} "
        f"({', '.join(TRAINABLE)}); per-strike variation {'on' if model.strike_on else 'off'}")
    return model, cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True, help="the engine (and networks, unless --fresh-residual)")
    ap.add_argument("--cfg", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--fresh-residual", action="store_true", help="the residual and the postnet from their identity start")
    ap.add_argument("--no-strike", action="store_true", help="per-strike variation off")
    ap.add_argument("--music", default="data/pianoteq/steinway_d_dry_music")
    ap.add_argument("--notes", default="data/pianoteq/steinway_d_dry")
    ap.add_argument("--hold-out", type=int, nargs="*", default=[50, 90])
    ap.add_argument("--cond", type=int, default=15)
    ap.add_argument("--pattern", default="mmnn", help="batch slots: m music, n notes")
    ap.add_argument("--segment", type=float, default=2.0)
    ap.add_argument("--warmup", type=float, default=1.0)
    ap.add_argument("--lookback", type=float, default=12.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=40.0)
    ap.add_argument("--prime", type=int, default=500, help="critic-only steps on the engine's renders first")
    ap.add_argument("--lr-g", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--fm-weight", type=float, default=2.0)
    ap.add_argument("--adv-weight", type=float, default=1.0)
    ap.add_argument("--es-weight", type=float, default=0.0,
                    help="the spectral energy score (pianonn/spectral_es.py; a second render per step)")
    ap.add_argument("--es-view", choices=("lr", "ms"), default="lr", help="the energy score's channels")
    ap.add_argument("--balance", action="store_true",
                    help="EnCodec's gradient balancer: each term's gradient on the output scaled to its weight's share "
                         "(the weights then are shares, not multipliers)")
    ap.add_argument("--critic-ch", type=int, default=32)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--stop-rules", action="store_true",
                    help="stop when, on two validations in a row, the held-out notes' distance to the takes (mean over "
                         "registers) is 0.1 dB above the start's, or the music's mid level per octave (125 Hz-4 kHz, "
                         "mean |dB| re Pianoteq) is 1 dB further off than the start's")
    ap.add_argument("--val-examples", type=int, default=24)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.9)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.jsonl")

    def log(msg, **rec):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps({"time": time.time(), "msg": msg, **rec}) + "\n")

    log(f"=== {time.ctime()} {vars(args)}")
    model, cfg = build_model(args, device, log)
    sr, hop = cfg.sample_rate, cfg.hop
    gen_params = [p for p in model.parameters() if p.requires_grad]
    critic = Critic(ch=args.critic_ch).to(device)
    log(f"critic: {sum(p.numel() for p in critic.parameters())} parameters")
    opt_g = torch.optim.AdamW(gen_params, args.lr_g, betas=(0.8, 0.99), weight_decay=0.0)
    opt_d = torch.optim.AdamW(critic.parameters(), args.lr_d, betas=(0.8, 0.99), weight_decay=0.0)

    seg = (cfg, args.segment, args.warmup, args.lookback)
    music = lambda split, **kw: MaestroSegments(args.music, split, *seg, years=None, cond=args.cond, **kw)
    notes = lambda split, **kw: PianoteqSegments(args.notes, split, *seg, cond=args.cond,
                                                 hold_out=tuple(args.hold_out), **kw)
    pattern = [{"m": 0, "n": 1}[c] for c in args.pattern]
    big = 10 ** 7
    train_set = Mixed([music("train", length=big), notes("train", length=big)], pattern, big)
    loader = DataLoader(train_set, batch_size=len(pattern), collate_fn=collate, num_workers=args.workers,
                        persistent_workers=True, pin_memory=True, prefetch_factor=4)
    half = args.val_examples // 2
    val = {"music": [music("validation", length=half, deterministic=True, seed=1)[i] for i in range(half)],
           "notes": [notes("validation", length=half, deterministic=True, seed=1)[i] for i in range(half)]}
    B = len(pattern)
    val = {k: [to_device(collate(v[i:i + B]), device) for i in range(0, len(v), B)] for k, v in val.items()}
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"model": cfg.to_dict(), "args": vars(args)}, f, indent=2)

    def save(tag, step):
        torch.save({"cfg": cfg.to_dict(), "model": model.state_dict(), "critic": critic.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "step": step, "args": vars(args)},
                   os.path.join(args.out, f"{tag}.pt"))

    @torch.no_grad()
    def validate(step):
        """The training critic on held-out windows: AUC of the reference against the model (the networks on, fixed
        draws), per kind. A reading of the game, not a measure of the model: the critic adapts to the generator."""
        model.eval()
        critic.eval()
        rec = {}
        for kind, batches in val.items():
            sr_, sf_ = [], []
            p_real = p_fake = 0.0
            for j, b in enumerate(batches):
                n, s = b["audio"].shape[-1], int(b["loss_start"][0])
                g = torch.Generator(device=device).manual_seed(j)
                y = model(b, n, residual=step > args.prime, generator=g)["audio"][..., s:].float()
                x = b["audio"][..., s:].float()
                st = midi_state(b, s, n - s, hop, sr)
                sr_ += score(critic(x, st)[0]).tolist()
                sf_ += score(critic(y, st)[0]).tolist()
                p_real, p_fake = p_real + octave_power(x, sr), p_fake + octave_power(y, sr)
            rec[f"auc_{kind}"] = auc(sr_, sf_)
            rec[f"gap_{kind}"] = float(np.mean(sr_) - np.mean(sf_))
            lv = (10 * torch.log10(p_fake / p_real)).tolist()
            rec[f"level_{kind}"] = lv
        spread = monitor(model, step > args.prime, args.cond)
        rec["spread"] = spread
        model.train()
        critic.train()
        fmt = lambda v: " ".join(f"{x:+.1f}" for x in v)
        mt = float(np.mean([v[2] for v in spread.values()]))
        dev = float(np.mean(np.abs(rec["level_music"][0][2:8])))
        rec.update(notes_dist=mt, mid_dev=dev)
        if "base" not in stop:
            stop["base"] = (mt, dev)
        bad = mt > stop["base"][0] + 0.1 or dev > stop["base"][1] + 1.0
        stop["bad"] = stop.get("bad", 0) + 1 if bad else 0
        log(f"val step {step}: notes' distance to the takes {mt:.2f} dB (start {stop['base'][0]:.2f}), music mid "
            f"off by {dev:.2f} dB (start {stop['base'][1]:.2f}){'  << worse than the start' if bad else ''}")
        log(f"val step {step}: training critic, held out: " + " ".join(f"{k} {rec[k]:.3f}" for k in
                                                                        ("auc_music", "gap_music", "auc_notes", "gap_notes"))
            + f"\n  music level re Pianoteq per octave from 0 / 63 Hz ...: mid {fmt(rec['level_music'][0])} | side "
              f"{fmt(rec['level_music'][1])}\n  held-out notes, take-take / draw-draw / model-take dB: "
            + ", ".join(f"{k} {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}" for k, v in spread.items()),
            kind="val", step=step, **rec)

    es = EnergyScore(sr, view=args.es_view).to(device) if args.es_weight > 0 else None
    ema = {}  # --balance: running norm of each term's gradient on the output
    monitor = SpreadMonitor(args.notes, args.hold_out, sr)
    log(f"objective: adversarial x{args.adv_weight}, feature matching x{args.fm_weight}, spectral energy score "
        f"x{args.es_weight}{' (shares of the balanced gradient)' if args.balance else ''}; spread monitor on "
        f"{len(monitor.strikes)} held-out strikes")
    clip_g, clip_d = GradClip(), GradClip()
    stop = {}
    use_critic = args.adv_weight > 0 or args.fm_weight > 0
    validate(0)  # the start (the networks at the identity)
    t_start, t_last = time.time(), time.time()
    step, hist = 0, {}
    it = iter(loader)
    model.train()
    while True:
        batch = to_device(next(it), device)
        step += 1
        primed = step > args.prime
        n, s = batch["audio"].shape[-1], int(batch["loss_start"][0])
        try:
            real = batch["audio"][..., s:].float()
            state = midi_state(batch, s, n - s, hop, sr)
            if primed:
                fake = model(batch, n, residual=True)["audio"][..., s:].float()
            else:
                with torch.no_grad():
                    fake = model(batch, n, residual=False)["audio"][..., s:].float()
            # the critic
            logs = {}
            if use_critic:
                outs_r, _ = critic(real, state)
                outs_f, _ = critic(fake.detach(), state)
                ld = d_loss(outs_r, outs_f)
                opt_d.zero_grad(set_to_none=True)
                ld.backward()
                dn, ok_d = clip_d(critic.parameters())
                if ok_d:
                    opt_d.step()
                logs = {"d": float(ld), "d_real": float(score(outs_r).mean()), "d_fake": float(score(outs_f).mean()),
                        "gnorm_d": dn}
                outs_r = outs_f = ld = None
            # the generator: each term's gradient on the output first, then one backward through the model
            if primed:
                fd = fake.detach().requires_grad_(True)
                terms = {}
                if use_critic:
                    with torch.no_grad():
                        _, feats_r = critic(real, state)
                    outs_f, feats_f = critic(fd, state)
                    terms = {"adv": (g_loss(outs_f), args.adv_weight), "fm": (fm_loss(feats_r, feats_f), args.fm_weight)}
                if es is not None:
                    with torch.no_grad():
                        fake2 = model(batch, n, residual=True)["audio"][..., s:].float()
                    es_g, es_v, es_parts = es(fd, fake2, real)
                    terms["es"] = (es_g, args.es_weight)
                    logs.update(es=float(es_v), **{k: float(v) for k, v in es_parts.items()})
                    fake2 = None
                total = torch.zeros_like(fd)
                wsum = sum(w for _, w in terms.values() if w > 0)
                grads = {}
                for k, (L, w) in terms.items():
                    logs[k] = float(L) if k != "es" else logs.get("es", float(L))
                    g, = torch.autograd.grad(L, fd, retain_graph=True)
                    grads[k] = g
                    norm = float(g.norm())
                    logs["gout_" + k] = norm
                    if w <= 0:  # logged only (its gradient's norm and its cosine with the others)
                        continue
                    if args.balance:
                        ema[k] = norm if k not in ema else 0.999 * ema[k] + 0.001 * norm
                        total += (w / wsum) * g / max(ema[k], 1e-12)
                    else:
                        total += w * g
                ks = sorted(grads)
                for i, a in enumerate(ks):  # do the terms push the output the same way?
                    for b in ks[i + 1:]:
                        logs[f"cos_{a}_{b}"] = float((grads[a] * grads[b]).sum()
                                                     / (grads[a].norm() * grads[b].norm() + 1e-30))
                grads = None
                opt_g.zero_grad(set_to_none=True)
                fake.backward(total)
                gn, ok_g = clip_g(gen_params)
                if ok_g:
                    opt_g.step()
                logs.update(gnorm_g=gn)
                outs_f = feats_f = feats_r = terms = total = g = fd = es_g = None
            fake = None
        except torch.OutOfMemoryError:
            fake = outs_r = outs_f = feats_r = feats_f = ld = terms = total = g = fd = fake2 = es_g = None
            opt_d.zero_grad(set_to_none=True)
            opt_g.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            log(f"step {step}: out of GPU memory ({batch['pitch'].shape[1]} notes), batch skipped", kind="warn")
            continue
        for k, v in logs.items():
            hist.setdefault(k, []).append(v)
        if step % args.log_every == 0:
            vals = {k: float(np.mean(v)) for k, v in hist.items()}
            hist = {}
            dt = (time.time() - t_last) / args.log_every
            t_last = time.time()
            mem = torch.cuda.max_memory_allocated() / 2 ** 30
            log(f"step {step}{'' if primed else ' (priming)'} " + " ".join(f"{k}={v:.4g}" for k, v in vals.items())
                + f" | {dt:.2f} s/step mem {mem:.1f}G", kind="train", step=step, **vals)
        if step % args.val_every == 0 or step == args.prime:
            validate(step)
            if args.stop_rules and stop.get("bad", 0) >= 2:
                log(f"stopped at step {step}: worse than the start on two validations in a row")
                save("last", step)
                break
        if step % args.save_every == 0:
            save("last", step)
        if time.time() - t_start >= args.minutes * 60:
            log(f"time limit after {step} steps ({(time.time() - t_start) / 60:.1f} min)")
            break
    validate(step)
    save("last", step)
    log(f"done: {step} steps")


if __name__ == "__main__":
    main()

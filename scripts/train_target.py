"""Train the physics towards its own render plus the MIDI-predictable correction (docs/physics_revamp.md 15.8).

    python scripts/train_target.py data/maestro24k --model runs/physics_revamp/eq/eq.pt \\
        --predictor runs/physics_revamp/round0/predictor.pt --out runs/physics_revamp/round1/train --minutes 30

The target, per 20 ms frame and 1/3-octave band, at the sounding keys' partials and between them (``error_predict``'s
split: a 4096-point Blackman-Harris STFT at the analysis' frame centres): the levels of the starting model's render
(a frozen copy, no per-strike variation, no residual) plus the predictor's error for that frame (``error_correct.py
fit --split``: a function of the MIDI alone). The model is trained to reach it (Huber on the dB difference, delta 3 dB,
partials and between alike). The target keeps the starting render's own fluctuations (beats, frame noise), so the
model is not pulled towards a flattened average, as it would be against the recording frame by frame; it asks only for
the note-dependent change. A frame and band count where the predictor was trained to: both the recording and the
starting render (level-matched by the piece's gain) over the recording's floor + 10 dB at the partials, + 6 dB between
them, and >= 4 bins between.

Trained: every parameter of the physics, the room, the noise bank and the sympathetic bank, at ``train.py``'s
per-unit learning rates, except the frequencies (``--freeze``, as the earlier runs) and the residual. Validation on
64 held-out excerpts (2018 validation and test pieces) every ``--val-every`` steps: the share of the predicted
correction absorbed, 1 - sum (level - target)^2 / sum (correction)^2, at the partials and between them; the best
kept (``best.pt``), early stopping after ``--patience`` validations without gain.
"""

import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from error_correct import MIN_BETWEEN_BINS, Corrector  # noqa: E402
from error_predict import BANDS, HOP, NF, NS, _blackman_harris, context, key_partial_masks  # noqa: E402


class SplitLevels(torch.nn.Module):
    """Per frame and band, the dB power at the sounding keys' partials and between them, differentiable."""

    def __init__(self, key_masks, sr, device):
        super().__init__()
        f = np.fft.rfftfreq(NS, 1 / sr)
        self.M = torch.tensor(np.stack([((f >= lo) & (f < hi)) for lo, hi in BANDS], 1), dtype=torch.float32,
                              device=device)
        self.km = torch.tensor(key_masks, dtype=torch.float32, device=device)  # [88, bins]
        self.w = torch.tensor(_blackman_harris(NS), dtype=torch.float32, device=device)

    def masks(self, snd):
        """``snd [B, F, 88]`` -> the partials' bins ``[B, F, bins]`` (bool)."""
        return (snd.float() @ self.km) > 0

    def forward(self, x, s, n_frames, pm):
        """``x [B, ch, T]``: frames centred at ``s + NF/2 + j HOP`` (``band_db``'s centres from sample ``s``).
        Returns ``(partials_db, between_db, between_bins)`` ``[B, F, bands]``."""
        xp = F.pad(x.float(), (NS // 2, NS // 2))
        c0 = s + NF // 2  # the first centre in x = the first window's start in xp
        fr = xp[..., c0: c0 + (n_frames - 1) * HOP + NS].unfold(-1, NS, HOP)  # [B, ch, F, NS]
        P = (torch.fft.rfft(fr * self.w, dim=-1).abs() ** 2).sum(1)  # [B, F, bins]
        pmf = pm.float()
        to_db = lambda a: 10 * torch.log10(a + 1e-12)
        return to_db((P * pmf) @ self.M), to_db((P * (1 - pmf)) @ self.M), (1 - pmf) @ self.M


class Target:
    """The batch's target levels, masks and the frozen model's levels."""

    def __init__(self, model0, cor, levels, pieces, sr, hop_frames):
        self.model0, self.cor, self.levels, self.pieces, self.sr = model0, cor, levels, pieces, sr
        self.n_frames = hop_frames
        self.midi = {}
        st = torch.load(cor.path, map_location="cpu", weights_only=False)
        self.floors, self.gains = st["floors"], st["gains"]  # pieces outside the predictor's data: the medians
        self.floor0 = np.median(np.stack(list(self.floors.values())), 0)
        self.gain0 = float(np.median(list(self.gains.values())))

    def snd(self, piece, t_first):
        if piece not in self.midi:
            with np.load(os.path.join(self.cor.root, self.cor.meta[piece]["midi"])) as z:
                self.midi[piece] = {k: z[k] for k in z.files}
        z = self.midi[piece]
        times = t_first + np.arange(self.n_frames) * HOP / self.sr
        _, _, snd = context(z["notes"], z["sustain_t"], z["sustain_v"], z["soft_t"], z["soft_v"], times)
        return snd

    @torch.no_grad()
    def __call__(self, b, s):
        dev = b["audio"].device
        ids = [self.pieces[int(p)] for p in b["piece"]]
        t_first = [(int(st) + s + NF // 2) / self.sr for st in b["start"]]
        snd = torch.tensor(np.stack([self.snd(p, t) for p, t in zip(ids, t_first)]), device=dev)
        pm = self.levels.masks(snd)
        n = b["audio"].shape[-1]
        y0 = self.model0(b, n, residual=False, generator=torch.Generator(device=dev).manual_seed(0))["audio"]
        p0, b0, nb = self.levels(y0, s, self.n_frames, pm)
        rp, rb, _ = self.levels(b["audio"], s, self.n_frames, pm)
        e = torch.stack([self.cor.predict(p, t, self.n_frames) for p, t in zip(ids, t_first)])  # [B, F, 2 bands]
        nb_ = len(BANDS)
        g = torch.tensor([self.gains.get(p, self.gain0) for p in ids], device=dev)[:, None, None]
        fl = torch.tensor(np.stack([self.floors.get(p, self.floor0) for p in ids]), device=dev)[:, None, :]
        vp = (rp > fl + 10) & (p0 + g > fl + 10)
        vb = (rb > fl + 6) & (b0 + g > fl + 6) & (nb >= MIN_BETWEEN_BINS)
        return {"pm": pm, "tp": p0 + e[..., :nb_], "tb": b0 + e[..., nb_:], "vp": vp, "vb": vb,
                "ep": e[..., :nb_], "eb": e[..., nb_:]}


def huber(d, delta=3.0):
    a = d.abs()
    return torch.where(a < delta, 0.5 * d ** 2, delta * (a - 0.5 * delta))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--model", required=True, help="the starting checkpoint (and the frozen copy that sets the target)")
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--freeze", nargs="*", default=["physics.raw_log_B", "physics.raw_cents", "physics.cond_cents"])
    ap.add_argument("--val-examples", type=int, default=64)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from torch.utils.data import DataLoader

    from pianonn.config import year_to_condition
    from pianonn.data import MaestroSegments, collate
    from pianonn.measures import partial_table
    from pianonn.render import load_model
    from pianonn.train import fixed_batches, lr_scale, to_device

    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train.log"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.8)
    model = load_model(args.model, device=dev)
    model.strike_on = False
    model0 = copy.deepcopy(model).eval()
    for p in model0.parameters():
        p.requires_grad_(False)
    cfg, sr = model.cfg, model.cfg.sample_rate
    cor = Corrector(args.predictor, args.data, dev)
    cor.path = args.predictor
    assert cor.split, "train_target needs a split predictor (error_correct.py fit --split)"
    levels = SplitLevels(key_partial_masks(partial_table(model0, year_to_condition(2018), dev)), sr, dev)

    groups, names = [], []
    for name, p in model.named_parameters():
        if name.startswith(("context.",)) or name.startswith(tuple(args.freeze)):
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        groups.append({"params": [p], "lr": args.lr * lr_scale(name), "name": name})
        names.append(name)
    opt = torch.optim.Adam(groups)
    log(f"{args.model} -> {args.out}: {len(names)} parameter tensors trained, lr {args.lr}; predictor {args.predictor}")

    train_ds = MaestroSegments(args.data, "train", cfg, 2.0, 1.0, 12.0, years=[2018])
    n_frames = (int(2.0 * sr) - NF) // HOP + 1
    tgt_train = Target(model0, cor, levels, [p["id"] for p in train_ds.pieces], sr, n_frames)
    loader = DataLoader(train_ds, batch_size=args.batch, collate_fn=collate, num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=True)
    val = []
    for st in ("validation", "test"):
        ds = MaestroSegments(args.data, st, cfg, 2.0, 1.0, 12.0, length=args.val_examples // 2, deterministic=True,
                             years=[2018], seed=1)
        t = Target(model0, cor, levels, [p["id"] for p in ds.pieces], sr, n_frames)
        for b in fixed_batches(ds, args.val_examples // 2, 4, dev):
            s = int(b["loss_start"][0])
            val.append((b, s, t(b, s)))

    def loss_of(y, s, T, reduce=True):
        lp, lb, _ = levels(y, s, n_frames, T["pm"])
        mp, mb = T["vp"].float(), T["vb"].float()
        if reduce:
            return ((huber(lp - T["tp"]) * mp).sum() / mp.sum().clamp(min=1)
                    + (huber(lb - T["tb"]) * mb).sum() / mb.sum().clamp(min=1))
        return [(((lp - T["tp"]) ** 2 * mp).sum(), (T["ep"] ** 2 * mp).sum()),
                (((lb - T["tb"]) ** 2 * mb).sum(), (T["eb"] ** 2 * mb).sum())]

    @torch.no_grad()
    def validate():
        model.eval()
        acc = np.zeros((2, 2))
        for b, s, T in val:
            y = model(b, b["audio"].shape[-1], residual=False, generator=torch.Generator(device=dev).manual_seed(0))["audio"]
            for i, (r, e) in enumerate(loss_of(y, s, T, reduce=False)):
                acc[i] += [float(r), float(e)]
        model.train()
        return 1 - acc[0, 0] / acc[0, 1], 1 - acc[1, 0] / acc[1, 1]

    base = torch.load(args.model, map_location="cpu", weights_only=False)

    def save(tag, step):
        """The starting checkpoint with these weights (no averaged weights, no optimiser): loads as any other."""
        st = {k: v for k, v in base.items() if k not in ("ema", "opt")}
        st["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        st["step"] = step
        torch.save(st, os.path.join(args.out, f"{tag}.pt"))

    a_p, a_b = validate()
    log(f"step 0: absorbed (held-out) partials {a_p:+.3f}, between {a_b:+.3f}")
    best, bad, step, t_start = (a_p + a_b) / 2, 0, 0, time.time()
    save("best", 0)
    model.train()
    it = iter(loader)
    while time.time() - t_start < args.minutes * 60:
        try:
            b = next(it)
        except StopIteration:  # the dataset's length is finite (random draws): start a new pass
            it = iter(loader)
            b = next(it)
        b = to_device(b, dev, non_blocking=True)
        s = int(b["loss_start"][0])
        T = tgt_train(b, s)
        y = model(b, b["audio"].shape[-1], residual=False, generator=torch.Generator(device=dev).manual_seed(0))["audio"]
        loss = loss_of(y, s, T)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 25 == 0:
            log(f"step {step}: loss {float(loss):.3f} ({(time.time() - t_start) / step:.2f} s/step)")
        if step % args.val_every == 0:
            a_p, a_b = validate()
            score = (a_p + a_b) / 2
            log(f"step {step}: absorbed (held-out) partials {a_p:+.3f}, between {a_b:+.3f}")
            if score > best + 0.002:
                best, bad = score, 0
                save("best", step)
            else:
                bad += 1
                if bad >= args.patience:
                    log("early stop")
                    break
    save("last", step)
    log(f"done: {step} steps, best absorbed share {best:+.3f}")


if __name__ == "__main__":
    main()

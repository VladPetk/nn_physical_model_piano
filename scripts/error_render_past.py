"""Does the render's past predict the physics' error beyond the MIDI, and is that information or regression to the
mean? (docs/physics_revamp.md 15.3; on ``scripts/error_predict.py``'s cached frames)

    python scripts/error_render_past.py --out runs/physics_revamp/error [--seeds 2] [--epochs 15]

The error e = recording − render (dB per 20 ms frame and band, render level matched per piece, both over the floor +
10 dB, as ``error_locate.py --mask both``). Predictors (convolutional, fitted on the training pieces, judged on the
held-out ones, on frames at least ``PAST`` + ``GAP`` frames into a clip so every past window is complete):
- ``midi``: the piano roll and pedals, a window of about +-0.6 s around the frame (``error_locate.py``'s CNN);
- ``midi + midi past``: plus a causal branch on the roll over the last ~2.5 s (does a longer MIDI context alone help?);
- ``midi + render past``: plus a causal branch on the render's band levels over ~2.5 s ending ``GAP`` frames (100 ms)
  before the frame: what a correction could use while playing, the render's present frame unseen;
- ``midi + render``: the render's band levels +-0.6 s around the frame (``error_predict.py``'s "CNN midi+render").

Since e = rec − ren, a predictor that sees the render can lower the error by cancelling the render's own fluctuations
(the render pulled towards its average), which no real mechanism needs. That shows in the corrected output
o = ren + prediction: its variation shrinks below the recording's. So for each predictor, besides the held-out share
of the error's variance explained, the corrected output's spread against the recording's, within clips, per band group,
at two time scales: slow (0.5 s moving average of the level) and fast (the level minus that average: beats, frame
noise). A real correction keeps the ratio sd(output) / sd(recording) where the render's is (near 1); one that gains by
cancelling the render's fluctuations lowers it.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from error_predict import BANDS, load  # noqa: E402

PAST, GAP = 127, 5  # causal branch: kernel 3, dilations 1..32 -> 127 frames (2.54 s); ending 5 frames (100 ms) early
GROUPS = [("30-504 Hz", 0, 8), ("504-3200 Hz", 8, 16), ("3200-10159 Hz", 16, 21)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    from torch import nn
    from torch.nn import functional as F

    D = load(args.out)
    C, Fr, B = D["rec"].shape
    ren = D["ren"] + D["gain"][:, None, None]
    fl = {pid: np.percentile(D["rec"][D["piece"] == pid].reshape(-1, B), 2, axis=0) for pid in np.unique(D["piece"])}
    fl = np.stack([fl[p] for p in D["piece"]])[:, None, :]
    valid = (D["rec"] > fl + 10) & (ren > fl + 10)
    valid[:, : PAST + GAP] = False
    y = np.where(valid, D["rec"] - ren, np.nan).astype(np.float32)  # [C, Fr, B]
    train = D["split"] == "train"
    held = ~train
    roll = np.concatenate([D["on"].astype(np.float32) / 127, D["snd"].astype(np.float32) / 127, D["H"][..., -2:]], -1)
    rn = ((ren - ren[train].mean()) / 20).astype(np.float32)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)

    class Causal(nn.Module):
        """Dilated causal convolutions over the input shifted by ``gap`` frames (sees frames t - gap - 126 ... t - gap)."""

        def __init__(self, ch, gap):
            super().__init__()
            self.gap = gap
            self.convs = nn.ModuleList([nn.Conv1d(ch if i == 0 else 128, 128, 3, dilation=2 ** i) for i in range(6)])
            self.out = nn.Conv1d(128, B, 1)

        def forward(self, x):
            h = F.pad(x, (self.gap, 0))[..., : x.shape[-1]]
            for i, c in enumerate(self.convs):
                h = F.gelu(c(F.pad(h, (2 * 2 ** i, 0))))
            return self.out(h)

    class Net(nn.Module):
        def __init__(self, ch_a, ch_b=0, gap=0):
            super().__init__()
            self.a = nn.Sequential(nn.Conv1d(ch_a, 128, 5, padding=2), nn.GELU(),
                                   nn.Conv1d(128, 128, 5, padding=4, dilation=2), nn.GELU(),
                                   nn.Conv1d(128, 128, 5, padding=8, dilation=4), nn.GELU(),
                                   nn.Conv1d(128, 128, 5, padding=16, dilation=8), nn.GELU(),
                                   nn.Conv1d(128, B, 1))
            self.b = Causal(ch_b, gap) if ch_b else None

        def forward(self, xa, xb=None):
            return self.a(xa) + (self.b(xb) if self.b is not None else 0)

    variants = {"midi": (roll, None, 0), "midi + midi past": (roll, roll, 0), "midi + render past": (roll, rn, GAP),
                "midi + render": (np.concatenate([roll, rn], -1), None, 0)}
    Y = torch.tensor(np.nan_to_num(y, nan=0.0)).transpose(1, 2)
    Mk = torch.tensor(np.isfinite(y), dtype=torch.float32).transpose(1, 2)
    mean = torch.tensor(np.nanmean(y[train].reshape(-1, B), 0))[None, :, None].to(dev)
    idx_tr = torch.tensor(np.nonzero(train)[0])

    def fit(xa, xb, gap, seed):
        torch.manual_seed(seed)
        XA = torch.tensor(xa).transpose(1, 2)
        XB = torch.tensor(xb).transpose(1, 2) if xb is not None else None
        net = Net(XA.shape[1], XB.shape[1] if XB is not None else 0, gap).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for _ in range(args.epochs):
            perm = idx_tr[torch.randperm(len(idx_tr))]
            for s in range(0, len(perm), 16):
                i = perm[s: s + 16]
                out = net(XA[i].to(dev), XB[i].to(dev) if XB is not None else None) + mean
                m, t = Mk[i].to(dev), Y[i].to(dev)
                loss = ((out - t) ** 2 * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            P = torch.cat([(net(XA[s: s + 16].to(dev), XB[s: s + 16].to(dev) if XB is not None else None) + mean).cpu()
                           for s in range(0, C, 16)])
        return P.transpose(1, 2).numpy()  # [C, Fr, B]

    ok = held[:, None, None] & np.isfinite(y)
    mu = np.nanmean(y[train].reshape(-1, B), 0)
    base_b = np.array([np.sum((y[..., b][ok[..., b]] - mu[b]) ** 2) for b in range(B)])

    def explained(P):
        r = np.array([np.sum((y[..., b][ok[..., b]] - P[..., b][ok[..., b]]) ** 2) for b in range(B)])
        return 1 - r / base_b, 1 - r.sum() / base_b.sum()

    k = 25
    ker = np.ones(k) / k

    def scales(L):
        """Within-clip sd of the slow (0.5 s) and fast parts of levels ``[C, Fr, B]`` over held-out valid frames, per band."""
        slow = np.stack([np.stack([np.convolve(np.pad(L[c, :, b], k // 2, mode="edge"), ker, "valid")[:Fr]
                                   for b in range(B)], -1) for c in range(C)])
        out = []
        for part in (slow, L - slow):
            s = np.zeros(B)
            for b in range(B):
                v = np.where(ok[..., b], part[..., b], np.nan)
                v = v - np.nanmean(v, 1, keepdims=True)
                s[b] = np.sqrt(np.nanmean(v ** 2))
            out.append(s)
        return out  # slow, fast

    rec_s = scales(D["rec"].astype(np.float64))
    ren_s = scales(ren)
    res = {}
    for name, (xa, xb, gap) in variants.items():
        Ps = [fit(xa, xb, gap, sd) for sd in range(args.seeds)]
        ex = [explained(P) for P in Ps]
        o_s = [scales(ren + P) for P in Ps]
        res[name] = (np.mean([e[0] for e in ex], 0), [e[1] for e in ex], np.mean([o[0] for o in o_s], 0),
                     np.mean([o[1] for o in o_s], 0))
        print(name, " ".join(f"{e[1]:.3f}" for e in ex), flush=True)

    L = [f"# The render's past as a predictor of the physics' error ({C} clips; {train.sum()} training, {held.sum()} "
         f"held-out; frames >= {(PAST + GAP) * 0.02:.2f} s into a clip, both over the floor + 10 dB: "
         f"{100 * ok.sum() / (held.sum() * Fr * B):.0f} % of held-out band-frames)", "",
         f"## Held-out share of the error's variance explained ({args.seeds} seeds: mean [each])", "",
         "| predictor | all bands | " + " | ".join(g[0] for g in GROUPS) + " |", "|---|---|---|---|---|"]
    for name, (eb, tot, _, _) in res.items():
        grp = [1 - np.sum((1 - eb[lo:hi]) * base_b[lo:hi]) / base_b[lo:hi].sum() for _, lo, hi in GROUPS]
        L.append(f"| {name} | {np.mean(tot):.3f} [{', '.join(f'{t:.3f}' for t in tot)}] | "
                 + " | ".join(f"{g:.3f}" for g in grp) + " |")
    L += ["", "## Per band", "", "| predictor | " + " | ".join(f"{lo:.0f}" for lo, _ in BANDS) + " |",
          "|---|" + "---|" * B]
    for name, (eb, _, _, _) in res.items():
        L.append(f"| {name} | " + " | ".join(f"{e:.2f}" for e in eb) + " |")
    L += ["", "## The corrected output's spread: sd(output) / sd(recording), within clips (held-out; mean over bands in "
          "each group)", "",
          "| output | " + " | ".join(f"slow {g[0]}" for g in GROUPS) + " | " + " | ".join(f"fast {g[0]}" for g in GROUPS)
          + " |", "|---|" + "---|" * 6]

    def row(lab, s, f):
        return (f"| {lab} | " + " | ".join(f"{np.mean(s[lo:hi] / rec_s[0][lo:hi]):.3f}" for _, lo, hi in GROUPS) + " | "
                + " | ".join(f"{np.mean(f[lo:hi] / rec_s[1][lo:hi]):.3f}" for _, lo, hi in GROUPS) + " |")

    L.append(row("render", *ren_s))
    for name, (_, _, s, f) in res.items():
        L.append(row(f"render + {name}", s, f))
    L.append("")
    L.append(f"Recording's own sd (dB), slow / fast, per group: " + "; ".join(
        f"{g[0]} {np.mean(rec_s[0][lo:hi]):.2f} / {np.mean(rec_s[1][lo:hi]):.2f}" for g, (_, lo, hi) in
        zip(GROUPS, GROUPS)))
    with open(os.path.join(args.out, "render_past.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

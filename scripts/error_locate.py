"""Follow-ups to ``scripts/error_predict.py`` on its cached frames (docs/physics_revamp.md 15.1).

    python scripts/error_locate.py --out runs/physics_revamp/error [--seeds 3] [--epochs 15]

1. Positive controls, measured by the explained variance each predictor adds: for the error and the error plus each
   control, the held-out mean squared error of the predictor against that of the training mean; the control's
   recovered share = (gain on the controlled target - gain on the clean one) / the control's own variance in the
   error. Whole-set sums, averaged over ``--seeds`` fits each (the earlier frame-by-frame difference of two networks
   was swamped by their fit-to-fit differences). P1 (main effects) and the MIDI-only CNN.
2. Where the MIDI-predictable part sits: the MIDI-only CNN (seed 0) on the error; on held-out pieces, its prediction
   and the actual error averaged per cell of (time since the latest onset), (velocity of the latest onset) and
   (pitch of the latest onset, for frames 0.05-0.5 s after it with at most three notes sounding), per band; the
   cells' agreement (correlation of predicted and actual cell means, weighted by frames) and the largest cells.
3. Dynamic range: per band, within each piece, the 0.5 s moving average of the recording's and the render's level;
   their spread ratio (sd recording / sd render, pooled within pieces) and correlation. A ratio under 1 with a high
   correlation: the render's level moves more than the recording's (its dynamic range too wide in that band).
Writes ``locate_<mask>.md`` and ``locate_pitch_<mask>.png``.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from error_predict import BANDS, CONTROLS, load, p1_design  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--mask", choices=("recording", "both"), default="both",
                    help="band-frames kept: the recording over its floor + 10 dB (error_predict.py's first runs), or both "
                         "the recording and the render over it (symmetric: the first biases the error up where the "
                         "recording is near its floor)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    from torch import nn

    D = load(args.out)
    C, Fr, B = D["rec"].shape
    ren = D["ren"] + D["gain"][:, None, None]
    fl = {pid: np.percentile(D["rec"][D["piece"] == pid].reshape(-1, B), 2, axis=0) for pid in np.unique(D["piece"])}
    fl = np.stack([fl[p] for p in D["piece"]])[:, None, :]
    valid = D["rec"] > fl + 10
    if args.mask == "both":
        valid &= ren > fl + 10
    targets = {"error": np.where(valid, D["rec"] - ren, np.nan)}
    for j, lv in enumerate(CONTROLS):
        targets[f"control {lv:g} dB"] = np.where(valid, D["ctl"][:, j] - ren, np.nan)
    train = D["split"] == "train"
    fr_train, fr_held = np.repeat(train, Fr), np.repeat(~train, Fr)
    H = D["H"].reshape(C * Fr, -1)
    snd = D["snd"].reshape(C * Fr, 88)
    X1 = p1_design(H, snd)
    roll = np.concatenate([D["on"].astype(np.float32) / 127, D["snd"].astype(np.float32) / 127, D["H"][..., -2:]],
                          -1).astype(np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xc = torch.tensor(roll).transpose(1, 2)
    idx_tr = torch.tensor(np.nonzero(train)[0])

    def p1(y):
        pred = np.zeros_like(y)
        for b in range(B):
            ok = fr_train & np.isfinite(y[:, b])
            w, *_ = np.linalg.lstsq(X1[ok], y[ok, b], rcond=None)
            pred[:, b] = X1 @ w
        return pred

    def cnn(y, seed):
        Y = torch.tensor(np.nan_to_num(y.reshape(C, Fr, B), nan=0.0), dtype=torch.float32)
        Mk = torch.tensor(np.isfinite(y.reshape(C, Fr, B)), dtype=torch.float32)
        mean = torch.tensor(np.nanmean(y[fr_train], 0), dtype=torch.float32).to(dev)
        torch.manual_seed(seed)
        ch = roll.shape[-1]
        net = nn.Sequential(nn.Conv1d(ch, 128, 5, padding=2), nn.GELU(),
                            nn.Conv1d(128, 128, 5, padding=4, dilation=2), nn.GELU(),
                            nn.Conv1d(128, 128, 5, padding=8, dilation=4), nn.GELU(),
                            nn.Conv1d(128, 128, 5, padding=16, dilation=8), nn.GELU(),
                            nn.Conv1d(128, B, 1)).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for _ in range(args.epochs):
            perm = idx_tr[torch.randperm(len(idx_tr))]
            for s in range(0, len(perm), 16):
                i = perm[s: s + 16]
                out = net(Xc[i].to(dev)).transpose(1, 2) + mean
                m, t = Mk[i].to(dev), Y[i].to(dev)
                loss = ((out - t) ** 2 * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            P = torch.cat([(net(Xc[s: s + 16].to(dev)).transpose(1, 2) + mean).cpu() for s in range(0, C, 16)])
        return P.numpy().reshape(C * Fr, B)

    def gain(y, pred):
        """Held-out sum of squares removed by the predictor, against the training mean (over valid entries)."""
        mean = np.nanmean(y[fr_train], 0)
        yy, pp = y[fr_held], pred[fr_held]
        ok = np.isfinite(yy)
        base = np.sum(np.where(ok, (yy - mean) ** 2, 0))
        return base - np.sum(np.where(ok, (yy - pp) ** 2, 0)), base

    L = [f"# Locating the predictable error ({C} clips; {train.sum()} training, {(~train).sum()} held-out; "
         f"band-frames kept: {args.mask} over the recording's floor + 10 dB, {100 * valid.mean():.0f} %)", "",
         "## 1. Positive controls by added explained variance", "",
         f"Recovered share of each control's variance in the error (held-out), P1 and the MIDI-only CNN; CNN over "
         f"{args.seeds} seeds (mean, and the range). The error itself: share of its variance explained.", "",
         "| target | control's rms in the error (dB) | P1 | CNN (MIDI) mean [min, max] |", "|---|---|---|---|"]
    y0 = targets["error"].reshape(C * Fr, B)
    g0_p1, base0 = gain(y0, p1(y0))
    cnn0 = []
    for sd in range(args.seeds):
        P = cnn(y0, sd)
        cnn0.append(gain(y0, P)[0])
        if sd == 0:
            pred0 = P
    L.append(f"| error | — | {g0_p1 / base0:.3f} | {np.mean(cnn0) / base0:.3f} [{min(cnn0) / base0:.3f}, {max(cnn0) / base0:.3f}] |")
    print(L[-1], flush=True)
    for j, lv in enumerate(CONTROLS):
        name = f"control {lv:g} dB"
        y = targets[name].reshape(C * Fr, B)
        d = y - y0
        okd = fr_held[:, None] & np.isfinite(d)
        var_d = np.sum(np.where(okd, (d - np.nanmean(d[fr_train], 0)) ** 2, 0))
        g_p1, _ = gain(y, p1(y))
        gs = [gain(y, cnn(y, sd))[0] - cnn0[sd] for sd in range(args.seeds)]
        L.append(f"| {name} | {np.sqrt(np.mean(d[okd] ** 2)):.3f} | {(g_p1 - g0_p1) / var_d:.3f} | "
                 f"{np.mean(gs) / var_d:.3f} [{min(gs) / var_d:.3f}, {max(gs) / var_d:.3f}] |")
        print(L[-1], flush=True)

    # 2. where the predictable part sits (held-out; CNN seed 0 on the error)
    ok = fr_held[:, None] & np.isfinite(y0)
    dt, vel, pitch = H[:, 0], H[:, 2] * 127, np.round(H[:, 1] * 24 + 60)
    nsnd = (snd > 0).sum(-1)

    def table(name, key, edges, labels, sel=None):
        sel = np.ones(len(key), bool) if sel is None else sel
        cell = np.digitize(key, edges)
        L.extend(["", f"### {name}: actual / predicted held-out error per cell (dB, re the band's held-out mean)", "",
                  "| cell | frames | " + " | ".join(f"{lo:.0f}" for lo, _ in BANDS) + " |", "|---|---|" + "---|" * B])
        mA, mP, w = [], [], []
        bm = np.array([np.mean(y0[ok[:, b], b]) for b in range(B)])
        for c, lab in enumerate(labels):
            m = sel & (cell == c) & fr_held
            if m.sum() < 500:
                continue
            a = np.array([np.mean(y0[m & ok[:, b], b]) - bm[b] if np.sum(m & ok[:, b]) > 100 else np.nan for b in range(B)])
            p = np.array([np.mean(pred0[m & ok[:, b], b]) - bm[b] if np.sum(m & ok[:, b]) > 100 else np.nan for b in range(B)])
            mA.append(a), mP.append(p), w.append(m.sum())
            L.append(f"| {lab} | {m.sum()} | " + " | ".join("" if not np.isfinite(x) else f"{x:+.1f}/{q:+.1f}" for x, q in zip(a, p)) + " |")
        A, P_, W = np.array(mA), np.array(mP), np.repeat(np.array(w)[:, None], B, 1)
        f = np.isfinite(A) & np.isfinite(P_)
        r = np.corrcoef(A[f], P_[f])[0, 1]
        L.append(f"\nAgreement of predicted and actual cell means over cells and bands: r = {r:.2f}; actual cell means' "
                 f"weighted sd {np.sqrt(np.average(A[f] ** 2, weights=W[f])):.2f} dB, predicted {np.sqrt(np.average(P_[f] ** 2, weights=W[f])):.2f} dB.")
        return A, P_

    table("Time since the latest onset (s)", dt, [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
          ["<0.02", "0.02-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5", "0.5-1", "1-2", ">2"])
    table("Velocity of the latest onset (0.05-0.5 s after it)", vel, [30, 45, 60, 75, 90],
          ["<30", "30-45", "45-60", "60-75", "75-90", ">=90"], sel=(dt > 0.05) & (dt < 0.5))
    reg = [36, 48, 60, 72, 84]
    A, P_ = table("Pitch of the latest onset (MIDI; 0.05-0.5 s after it, <= 3 notes sounding)", pitch, reg,
                  ["<36", "36-47", "48-59", "60-71", "72-83", ">=84"], sel=(dt > 0.05) & (dt < 0.5) & (nsnd <= 3))

    # per-key heat map (held-out), actual and predicted
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = (dt > 0.05) & (dt < 0.5) & (nsnd <= 3) & fr_held
    keys = np.arange(21, 109)
    HA, HP = np.full((88, B), np.nan), np.full((88, B), np.nan)
    bm = np.array([np.mean(y0[ok[:, b], b]) for b in range(B)])
    for i, k in enumerate(keys):
        m = sel & (pitch == k)
        for b in range(B):
            mm = m & ok[:, b]
            if mm.sum() >= 50:
                HA[i, b], HP[i, b] = np.mean(y0[mm, b]) - bm[b], np.mean(pred0[mm, b]) - bm[b]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for a, M_, t in zip(ax, (HA, HP), ("actual (held-out)", "CNN prediction (MIDI only)")):
        im = a.imshow(M_.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-6, vmax=6,
                      extent=(20.5, 108.5, -0.5, B - 0.5))
        a.set_title(f"error re band mean, {t}")
        a.set_xlabel("MIDI pitch of the latest onset")
    ax[0].set_yticks(range(B))
    ax[0].set_yticklabels([f"{lo:.0f}" for lo, _ in BANDS], fontsize=7)
    fig.colorbar(im, ax=ax, label="dB")
    fig.savefig(os.path.join(args.out, f"locate_pitch_{args.mask}.png"), dpi=90)
    f = np.isfinite(HA) & np.isfinite(HP)
    L.append(f"\nPer key (frames 0.05-0.5 s after an onset, <= 3 sounding; cells with >= 50 frames): predicted vs actual "
             f"r = {np.corrcoef(HA[f], HP[f])[0, 1]:.2f} over {f.sum()} key-band cells (`locate_pitch.png`).")

    # 3. dynamic range: within-piece spread of the 0.5 s level, recording against render
    k = 25
    ker = np.ones(k) / k

    def smooth(x):
        return np.stack([np.stack([np.convolve(np.pad(x[c, :, b], k // 2, mode="edge"), ker, "valid")[:Fr]
                                   for b in range(B)], -1) for c in range(C)])

    rs, ms = smooth(D["rec"]), smooth(ren)
    L += ["", "## 3. Dynamic range per band (0.5 s levels, within pieces, frames over the floor)", "",
          "| band (Hz) | sd recording (dB) | sd render (dB) | ratio rec / render | r |", "|---|---|---|---|---|"]
    for b in range(B):
        xa, xb = [], []
        for pid in np.unique(D["piece"]):
            m = (D["piece"] == pid)[:, None] & valid[..., b]
            a, c = rs[..., b][m], ms[..., b][m]
            if len(a) > 200:
                xa.append(a - a.mean()), xb.append(c - c.mean())
        a, c = np.concatenate(xa), np.concatenate(xb)
        L.append(f"| {BANDS[b][0]:.0f}-{BANDS[b][1]:.0f} | {a.std():.2f} | {c.std():.2f} | {a.std() / c.std():.3f} | "
                 f"{np.corrcoef(a, c)[0, 1]:.3f} |")
    with open(os.path.join(args.out, f"locate_{args.mask}.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

"""How much of the physics' error is predictable from the MIDI, corrected for the predictor's own efficiency
(docs/physics_revamp.md 15.5; on ``scripts/error_predict.py``'s cached frames).

    python scripts/error_bound.py --out runs/physics_revamp/error [--seeds 2]

The predictor: ``error_render_past.py``'s "midi + midi past" CNN (the roll +-0.6 s and a causal branch over 2.5 s),
fitted on training pieces with early stopping on a tenth of them (by piece), judged on the held-out pieces, on frames
>= 2.64 s into a clip, both levels over the floor + 10 dB.

1. **Efficiency** (render-side controls): the 15 positive controls were added to the recording, so their change in dB
   depends on the recording's own level, which no MIDI predictor can know, and a perfect one recovers less than all.
   Here each control (a sine at 2.5 f0 per onset in the roll, tau 0.25 s, amplitude 10^(L/20) x the render's rms x
   v / 64) is added to the *render*'s band power (powers of unrelated signals add; the sine's band power calibrated
   on a stationary sine through ``band_db``): its change in the error is a function of the MIDI (and the render, itself
   one), so a perfect predictor recovers it all. Recovery = (explained on the controlled target - on the clean one) /
   the control's variance in the error, per seed.
2. **Learning curve**: the share explained with a quarter, half and all of the training clips (the same early-stopping
   pieces), and with all of them by a wider network (256 channels): data- or capacity-limited?
3. The share explained over the efficiency at a matching size: a rough estimate of the MIDI-predictable share.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from error_predict import BANDS, CLIP, HOP, NF, SR, band_db, load  # noqa: E402

PAST, GAP = 127, 0
LEVELS = (-15.0, -25.0, -35.0)


def sine_band_power():
    """``[bands, F]`` band power per unit-amplitude sine at FFT-bin frequencies (one channel), by ``band_db``."""
    f = np.fft.rfftfreq(NF, 1 / SR)
    t = np.arange(NF + HOP * 2) / SR
    P = np.zeros((len(BANDS), len(f)))
    for j, fj in enumerate(f):
        if fj < 25 or fj > 0.45 * SR:
            continue
        x = np.sin(2 * np.pi * fj * t)[:, None]
        P[:, j] = 10 ** (band_db(x)[0][0] / 10)
    return f, P


def control_power(on, rms, level_db, f_bins, P_unit, ch=2):
    """``[C, Fr, B]`` the control's band power from the onset roll ``on [C, Fr, 88]`` (velocity at the onset frame)."""
    C, Fr, _ = on.shape
    hop = HOP / SR
    out = np.zeros((C, Fr, len(BANDS)))
    k = np.arange(88)
    fk = 2.5 * 440.0 * 2 ** ((k + 21 - 69) / 12)
    Pk = np.stack([P_unit[:, np.argmin(np.abs(f_bins - x))] if x < 0.45 * SR else np.zeros(len(BANDS)) for x in fk])
    lags = np.arange(Fr) * hop
    for c in range(C):
        fr, key = np.nonzero(on[c])
        for j, kk in zip(fr, key):
            a = 10 ** (level_db / 20) * rms[c] * (on[c, j, kk] / 64) * np.exp(-lags[: Fr - j] / 0.25)
            out[c, j:] += (a ** 2)[:, None] * Pk[kk][None] * ch
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=4)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    from torch import nn
    from torch.nn import functional as F

    t_start = time.time()
    D = load(args.out)
    C, Fr, B = D["rec"].shape
    ren = D["ren"] + D["gain"][:, None, None]
    fl = {pid: np.percentile(D["rec"][D["piece"] == pid].reshape(-1, B), 2, axis=0) for pid in np.unique(D["piece"])}
    fl = np.stack([fl[p] for p in D["piece"]])[:, None, :]
    valid = (D["rec"] > fl + 10) & (ren > fl + 10)
    valid[:, : PAST + GAP] = False
    train = D["split"] == "train"
    held = ~train
    rng = np.random.default_rng(0)
    tp = np.unique(D["piece"][train])
    es_pieces = rng.choice(tp, max(1, len(tp) // 10), replace=False)
    es = train & np.isin(D["piece"], es_pieces)
    fit_pool = np.nonzero(train & ~es)[0]

    targets = {"error": np.where(valid, D["rec"] - ren, np.nan).astype(np.float32)}
    f_bins, P_unit = sine_band_power()
    rms = np.sqrt(D["e_ren"] / (CLIP * SR * 2)) * 10 ** (D["gain"] / 20)
    pc0 = control_power(D["on"], rms, 0.0, f_bins, P_unit)
    for L in LEVELS:
        pc = pc0 * 10 ** (L / 10)
        ren_c = 10 * np.log10(10 ** (ren / 10) + pc)
        targets[f"control {L:g} dB"] = np.where(valid, D["rec"] - ren_c, np.nan).astype(np.float32)
    print(f"targets ready ({time.time() - t_start:.0f} s)", flush=True)

    roll = np.concatenate([D["on"].astype(np.float32) / 127, D["snd"].astype(np.float32) / 127, D["H"][..., -2:]], -1)
    XA = torch.tensor(roll).transpose(1, 2)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)

    class Net(nn.Module):
        def __init__(self, ch, w):
            super().__init__()
            self.a = nn.Sequential(nn.Conv1d(ch, w, 5, padding=2), nn.GELU(),
                                   nn.Conv1d(w, w, 5, padding=4, dilation=2), nn.GELU(),
                                   nn.Conv1d(w, w, 5, padding=8, dilation=4), nn.GELU(),
                                   nn.Conv1d(w, w, 5, padding=16, dilation=8), nn.GELU(),
                                   nn.Conv1d(w, B, 1))
            self.convs = nn.ModuleList([nn.Conv1d(ch if i == 0 else w, w, 3, dilation=2 ** i) for i in range(6)])
            self.b_out = nn.Conv1d(w, B, 1)

        def forward(self, x):
            h = x
            for i, c in enumerate(self.convs):
                h = F.gelu(c(F.pad(h, (2 * 2 ** i, 0))))
            return self.a(x) + self.b_out(h)

    ok_held = held[:, None, None]

    def fit(y, idx, seed, width=128):
        """Held-out predictions ``[C, Fr, B]`` of a net fitted on clips ``idx``, early-stopped on the ``es`` clips."""
        Y = torch.tensor(np.nan_to_num(y, nan=0.0)).transpose(1, 2)
        Mk = torch.tensor(np.isfinite(y), dtype=torch.float32).transpose(1, 2)
        mean = torch.tensor(np.nanmean(y[idx].reshape(-1, B), 0))[None, :, None].to(dev)
        torch.manual_seed(seed)
        net = Net(XA.shape[1], width).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        ix = torch.tensor(idx)
        es_ix = np.nonzero(es)[0]

        def predict(sel):
            with torch.no_grad():
                return torch.cat([(net(XA[sel[s: s + 32]].to(dev)) + mean).cpu() for s in range(0, len(sel), 32)])

        def es_loss():
            P = predict(es_ix)
            m, t = Mk[es_ix], Y[es_ix]
            return float(((P - t) ** 2 * m).sum() / m.sum())

        best, best_state, bad = np.inf, None, 0
        for ep in range(args.max_epochs):
            perm = ix[torch.randperm(len(ix))]
            for s in range(0, len(perm), 16):
                i = perm[s: s + 16]
                out = net(XA[i].to(dev)) + mean
                m, t = Mk[i].to(dev), Y[i].to(dev)
                loss = ((out - t) ** 2 * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
            v = es_loss()
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
        net.load_state_dict(best_state)
        return predict(np.arange(C)).transpose(1, 2).numpy(), ep + 1

    def gain(y, P):
        ok = ok_held & np.isfinite(y)
        mu = np.nanmean(y[train & ~es].reshape(-1, B), 0)
        base = np.sum(np.where(ok, (y - mu) ** 2, 0))
        return base - np.sum(np.where(ok, (y - P) ** 2, 0)), base

    L = [f"# The MIDI-predictable share, corrected for the predictor ({C} clips; {len(fit_pool)} for fitting, {es.sum()} "
         f"for early stopping ({len(es_pieces)} training pieces), {held.sum()} held-out)", ""]

    # 1. efficiency on render-side controls, and the error itself
    y0 = targets["error"]
    g0, base0 = [], None
    res = {}
    for sd in range(args.seeds):
        P, ep = fit(y0, fit_pool, sd)
        g, base0 = gain(y0, P)
        g0.append(g)
        print(f"error seed {sd}: {g / base0:.3f} ({ep} epochs)", flush=True)
    L += ["## 1. Efficiency: render-side controls (a perfect predictor recovers 1)", "",
          "| target | control's rms in the error (dB) | recovered, per seed | mean |", "|---|---|---|---|",
          f"| error | — | {', '.join(f'{g / base0:.3f}' for g in g0)} (share explained) | {np.mean(g0) / base0:.3f} |"]
    for Lv in LEVELS:
        name = f"control {Lv:g} dB"
        y = targets[name]
        d = y - y0
        okd = ok_held & np.isfinite(d)
        var_d = np.sum(np.where(okd, (d - np.nanmean(d[train & ~es].reshape(-1, B), 0)) ** 2, 0))
        size = float(np.sqrt(np.mean(d[okd] ** 2)))
        rec = []
        for sd in range(args.seeds):
            P, _ = fit(y, fit_pool, sd)
            rec.append((gain(y, P)[0] - g0[sd]) / var_d)
        res[name] = (size, rec)
        L.append(f"| {name} | {size:.2f} | {', '.join(f'{r:.3f}' for r in rec)} | {np.mean(rec):.3f} |")
        print(L[-1], flush=True)

    # 2. learning curve, and a wider net
    L += ["", "## 2. Learning curve (share of the held-out error explained)", "",
          "| training clips | per seed | mean | epochs |", "|---|---|---|---|"]
    curve = {}
    for frac in (0.25, 0.5, 1.0):
        idx = np.sort(np.random.default_rng(1).permutation(fit_pool)[: int(round(frac * len(fit_pool)))])
        sh, eps = [], []
        for sd in range(args.seeds):
            if frac == 1.0:
                sh.append(g0[sd] / base0)
                eps.append(0)
                continue
            P, ep = fit(y0, idx, sd)
            sh.append(gain(y0, P)[0] / base0)
            eps.append(ep)
        curve[frac] = np.mean(sh)
        L.append(f"| {len(idx)} ({frac:g}) | {', '.join(f'{s:.3f}' for s in sh)} | {np.mean(sh):.3f} | "
                 f"{'' if frac == 1.0 else ', '.join(map(str, eps))} |")
        print(L[-1], flush=True)
    sh = []
    for sd in range(args.seeds):
        P, ep = fit(y0, fit_pool, sd, width=256)
        sh.append(gain(y0, P)[0] / base0)
    L.append(f"| {len(fit_pool)}, 256 channels | {', '.join(f'{s:.3f}' for s in sh)} | {np.mean(sh):.3f} | |")
    print(L[-1], flush=True)

    # 3. corrected estimate
    sizes = np.array([res[f"control {Lv:g} dB"][0] for Lv in LEVELS])
    effs = np.array([np.mean(res[f"control {Lv:g} dB"][1]) for Lv in LEVELS])
    share = max(np.mean(g0) / base0, np.mean(sh))
    L += ["", "## 3. Corrected estimate", "",
          f"Share explained {share:.3f} (the better of the two widths); the error's held-out sd "
          f"{np.sqrt(base0 / np.sum(ok_held & np.isfinite(y0))):.2f} dB, so the predicted part is "
          f"{np.sqrt(share * base0 / np.sum(ok_held & np.isfinite(y0))):.2f} dB rms. Efficiency at the controls' sizes "
          + ", ".join(f"{s:.2f} dB: {e:.2f}" for s, e in zip(sizes, effs))
          + f". Share / efficiency: " + ", ".join(f"{share / e:.3f}" if e > 0.05 else "n/a" for e in effs) + ".",
          f"\n({time.time() - t_start:.0f} s)"]
    with open(os.path.join(args.out, "bound.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

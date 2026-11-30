"""The vocoder test (docs/pianoteq.md 13): can a strictly causal learned stage over the oscillator bank reproduce
Pianoteq's takes from their own analysed coordinates (a known-answer test of route 2's second half)?

Data: data/pianoteq/vocoder_cache (scripts/vocoder_cache.py): per main-set take its V1 (the bank's part), the band
levels of what V1 leaves (2.5 ms frames, ERB bands) and the take. Velocities --hold-out are held out. Training crops
of --crop s (half of them holding the note-on) after a warm-up of the receptive field (no loss there). Loss: the energy
score of pianonn/vocoder.py with two draws per take.

Validation every --val-every steps on take 0 of every held-out (key, velocity): an onset crop and a body crop (1.5 s
after the note-on); the score, the distance d and the draws' spread, per register; against two fixed baselines on the
same crops: V1 alone, and V1 + white noise given the leftover's band levels per frame (the non-learned version).
Stop rules: the score above V1's on two validations in a row, no new best for --patience validations (a plateau), or not
finite. The best model so far is saved at every validation (best.pt) and used for the listening trials.

Listening at the end: blind A/B trials (the model against the take) on keys --listen-keys at the held-out velocities,
plus a take-against-take calibration per key; key in key.json.

    python scripts/vocoder_train.py --out runs/vocoder/v1 --minutes 25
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
from pianonn.analysis import band_filters  # noqa: E402
from pianonn.vocoder import Vocoder, aud_energy_score, energy_score  # noqa: E402

SR, HOP = 24000, 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/pianoteq/vocoder_cache")
    ap.add_argument("--hold-out", type=int, nargs="*", default=[50, 90])
    ap.add_argument("--crop", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--C", type=int, default=32)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--listen-keys", type=int, nargs="*", default=[21, 36, 60, 84, 108])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=5, help="stop after this many validations without a new best")
    ap.add_argument("--overfit", nargs="*", default=None, metavar="KEY:VEL",
                    help="capacity test: train and validate on take 0 of these strikes only; the gaps measured per take")
    ap.add_argument("--loss", choices=("mrstft", "aud"), default="mrstft",
                    help="mrstft: multi-resolution STFT distance; aud: ERB band dB in units of the takes' spread, "
                         "Minkowski-pooled over time (docs/pianoteq.md 14)")
    ap.add_argument("--render-only", action="store_true", help="no training: write the trials from --out/best.pt")
    ap.add_argument("--trial-seed", type=int, default=None, help="the trials' order (a new one once a key has been seen)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.manual_seed(args.seed)
    logf = open(os.path.join(args.out, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    meta = json.load(open(os.path.join(args.cache, "meta.json")))
    rows = meta["rows"]
    TAKE = np.load(os.path.join(args.cache, "take.npy"), mmap_mode="r")
    V1 = np.load(os.path.join(args.cache, "v1.npy"), mmap_mode="r")
    LEV = np.load(os.path.join(args.cache, "res_levels.npy"), mmap_mode="r")
    SIG = np.load(os.path.join(args.cache, "sigma.npy"), mmap_mode="r") if args.loss == "aud" else None
    SIG_I = json.load(open(os.path.join(args.cache, "sigma_index.json"))) if args.loss == "aud" else None
    n, nb = TAKE.shape[-1], LEV.shape[2]
    nfr = n // HOP
    on_fr = int(round(meta["pre"] * SR)) // HOP  # the note-on's frame
    # the reference gain per take: 1 / V1's peak frame RMS (from the bank's envelopes: known at the note-on)
    gains = np.zeros(len(rows), np.float32)
    for a in range(0, len(rows), 64):
        v = np.asarray(V1[a:a + 64], np.float32).reshape(-1, 2, nfr, HOP)
        gains[a:a + 64] = 1.0 / np.maximum(np.sqrt((v ** 2).mean((1, 3))).max(1), 1e-6)
    train = [r["i"] for r in rows if r["vel"] not in args.hold_out]
    val = [r["i"] for r in rows if r["vel"] in args.hold_out and r["take"] == 0]
    if args.overfit:
        want = [tuple(int(v) for v in kv.split(":")) for kv in args.overfit]
        train = [next(r["i"] for r in rows if (r["key"], r["vel"]) == kv and r["take"] == 0) for kv in want]
        val = list(train)
    model = Vocoder(nb, C=args.C, layers=args.layers).to(dev)
    rf_fr = math.ceil(model.receptive_field() / HOP)
    cfr = int(round(args.crop * SR / HOP))
    log(f"=== {time.ctime()} {vars(args)}\ntrain takes {len(train)}, validation takes {len(val)}; "
        f"{sum(p.numel() for p in model.parameters())} parameters, {model.macs_per_sample():.0f} MAC per sample "
        f"({model.macs_per_sample() * SR / 1e9:.2f} GMAC/s at 24 kHz); receptive field {model.receptive_field()} samples; "
        f"latency one frame ({HOP} samples, {HOP / SR * 1e3:.1f} ms)")

    def fetch(idx, starts, nf):
        """Crops of nf frames starting at frame `starts` (may be < 0: silence before) -> tensors on the GPU."""
        B = len(idx)
        v1 = np.zeros((B, 2, nf * HOP), np.float32)
        tk = np.zeros_like(v1)
        lv = np.full((B, 2, nb, nf), -200.0, np.float32)
        for j, (i, s) in enumerate(zip(idx, starts)):
            a, b = max(s, 0), min(s + nf, nfr)
            o = a - s
            v1[j, :, o * HOP:(o + b - a) * HOP] = V1[i, :, a * HOP:b * HOP]
            tk[j, :, o * HOP:(o + b - a) * HOP] = TAKE[i, :, a * HOP:b * HOP]
            lv[j, :, :, o:o + b - a] = LEV[i, :, :, a:b]
        g = torch.from_numpy(gains[idx]).to(dev)
        lv_t = torch.from_numpy(lv).to(dev) + 20 * torch.log10(g)[:, None, None, None]
        key = torch.tensor([rows[i]["key"] - 21 for i in idx], device=dev)
        vel = torch.tensor([rows[i]["vel"] / 127 for i in idx], device=dev, dtype=torch.float32)
        t0 = torch.tensor([on_fr - s for s in starts], device=dev)
        return (torch.from_numpy(v1).to(dev) * g[:, None, None], torch.from_numpy(tk).to(dev) * g[:, None, None],
                lv_t, key, vel, t0)

    def fetch_S(idx, starts, nf):
        """The takes' spread (dB/20) per band and frame for the crops; 0 outside the window (the floor s0 applies)."""
        S = np.zeros((len(idx), 2, nb, nf), np.float32)
        for j, (i, s_) in enumerate(zip(idx, starts)):
            a, b = max(s_, 0), min(s_ + nf, nfr)
            o = a - s_
            S[j, :, :, o:o + b - a] = SIG[SIG_I[f"{rows[i]['key']}:{rows[i]['vel']}"], :, :, a:b]
        return torch.from_numpy(S).to(dev)

    def score(x1, x2, y, S):
        """The training score on the crops after the warm-up (``S`` covers the whole crop, warm-up included)."""
        if args.loss == "aud":
            nf_ = y.shape[-1] // HOP
            return aud_energy_score(x1, x2, y, S[..., S.shape[-1] - nf_:])
        return energy_score(x1, x2, y)

    def render(i):
        """The whole take window from its own coordinates, after a receptive field of silence (as the trials)."""
        w0 = rf_fr + 10
        v1, tk, lv, key, vel_t, t0 = fetch([i], [-w0], nfr + w0)
        return run(v1, lv, key, vel_t, t0, draws=1)[0, 0, :, w0 * HOP:].cpu().numpy() / float(gains[i])

    def gaps(y, x):
        """dB, model re take: before the onset (re the take's loudest 50 ms), the first 50 ms, and over 0.05-1 s the
        bands < 0.5, 0.5-2, 2-6, > 6 kHz."""
        pre = on_fr * HOP
        L = lambda z, a, b: 10 * np.log10((z[:, a:b] ** 2).mean() + 1e-30)
        pk = max(L(x, j, j + 1200) for j in range(pre, x.shape[1] - 1200, 600))
        def bands(z):
            Z = np.abs(np.fft.rfft(z, axis=-1)) ** 2
            f = np.fft.rfftfreq(z.shape[-1], 1 / SR)
            return [Z[:, (f >= a) & (f < b)].sum() for a, b in ((0, 500), (500, 2000), (2000, 6000), (6000, 12000))]
        db = lambda a, b: 10 * np.log10((a + 1e-30) / (b + 1e-30))
        e = lambda z: (z ** 2).sum()
        seg = slice(pre + 1200, pre + 24000)
        return ([L(y, 0, pre) - pk, db(e(y[:, pre:pre + 1200]), e(x[:, pre:pre + 1200]))]
                + [db(a, b) for a, b in zip(bands(y[:, seg]), bands(x[:, seg]))])

    @torch.no_grad()
    def log_gaps(step):
        model.eval()
        lines = []
        for i in val:
            g = gaps(render(i), np.asarray(TAKE[i]))
            lines.append(f"  {rows[i]['key']}:{rows[i]['vel']} pre-onset {g[0]:.0f} dB, first 50 ms {g[1]:+.1f}, "
                         f"bands {' '.join(f'{v:+.1f}' for v in g[2:])}")
        model.train()
        nl = chr(10)
        log(f"gaps at step {step} (model re take; bands <0.5k 0.5-2k 2-6k >6k over 0.05-1 s):" + "".join(nl + l for l in lines))

    def run(v1, lv, key, vel, t0, draws=2):
        B = v1.shape[0]
        z = torch.randn(draws * B, *v1.shape[1:], device=dev)
        rep = lambda a: a.repeat(draws, *([1] * (a.dim() - 1)))
        y = model(rep(v1), z, rep(lv), rep(key), rep(vel), rep(t0))
        return y.reshape(draws, B, *v1.shape[1:])

    if args.render_only:
        model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"))["model"])
        rng = np.random.default_rng(args.trial_seed)
        if args.overfit:
            log_gaps("best")
    else:
        W = band_filters(cfr * HOP + rf_fr * HOP, SR, dev)

        def shaped(lv, T):
            """The non-learned baseline's noise: white noise per ERB band, given the band's level per frame."""
            B = lv.shape[0]
            z = torch.randn(B, 2, T, device=dev)
            Z = torch.fft.rfft(z, dim=-1)
            out = 0
            for b in range(nb):
                zb = torch.fft.irfft(Z * W[b], T, dim=-1)
                zb = zb / zb.std(-1, keepdim=True).clamp(min=1e-12)
                out = out + zb * torch.sqrt(10 ** (lv[:, :, b] / 10)).repeat_interleave(HOP, -1)
            return out

        # validation set: fixed crops; baselines once
        vstarts = {"onset": on_fr - rf_fr, "body": on_fr + int(1.5 * SR / HOP) - rf_fr}
        vbatches = []
        for name, s in vstarts.items():
            for a in range(0, len(val), 16):
                idx = val[a:a + 16]
                vbatches.append((name, idx, fetch(idx, [s] * len(idx), cfr + rf_fr),
                                 fetch_S(idx, [s] * len(idx), cfr + rf_fr) if args.loss == "aud" else None))
        W = band_filters(cfr * HOP + rf_fr * HOP, SR, dev)
        reg = lambda k: "bass" if k < 48 else ("mid" if k < 72 else "treble")
        ws = rf_fr * HOP

        @torch.no_grad()
        def validate(step, baselines=False):
            model.eval()
            acc = {}
            for name, idx, (v1, tk, lv, key, vel, t0), Sv in vbatches:
                if baselines:
                    torch.manual_seed(1)
                    cands = {"V1": (v1, v1), "V1+band noise": (v1 + shaped(lv, v1.shape[-1]), v1 + shaped(lv, v1.shape[-1]))}
                else:
                    y = run(v1, lv, key, vel, t0)
                    cands = {"model": (y[0], y[1])}
                for cn, (x1, x2) in cands.items():
                    for j, i in enumerate(idx):
                        es, parts = score(x1[j:j + 1, :, ws:], x2[j:j + 1, :, ws:], tk[j:j + 1, :, ws:],
                                          Sv[j:j + 1] if Sv is not None else None)
                        for k_ in ((cn, name, "all"), (cn, name, reg(rows[i]["key"]))):
                            acc.setdefault(k_, []).append((float(es), parts["d"], parts["spread"]))
            model.train()
            out = {}
            for k_, v in sorted(acc.items()):
                a = np.array(v).mean(0)
                out[k_] = a
            lines = []
            for cn in sorted({k_[0] for k_ in out}):
                lines.append(f"  {cn}: " + "; ".join(f"{nm} {rg} ES {out[(cn, nm, rg)][0]:.4f} (d {out[(cn, nm, rg)][1]:.4f}, spread {out[(cn, nm, rg)][2]:.4f})"
                                                    for nm in vstarts for rg in ("all", "bass", "mid", "treble") if (cn, nm, rg) in out))
            log(f"val step {step}:\n" + "\n".join(lines))
            return float(np.mean([out[k_][0] for k_ in out if k_[2] == "all"]))

        base = validate(0, baselines=True)
        v0 = validate(0)
        if args.overfit:
            log_gaps(0)
        opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=0.0)
        t_start, step, hist, bad, last = time.time(), 0, [], 0, v0
        best, since_best = v0, 0
        total = args.minutes * 60
        rng = np.random.default_rng(args.seed)
        stopped = ""
        while time.time() - t_start < total:
            step += 1
            frac = (time.time() - t_start) / total
            lr = args.lr * min(1.0, step / 200) * 0.5 * (1 + math.cos(math.pi * frac))
            for g_ in opt.param_groups:
                g_["lr"] = lr
            idx = list(rng.choice(train, args.batch))
            starts = []
            for _ in idx:
                if rng.random() < 0.5:  # a crop holding the note-on
                    starts.append(int(on_fr - rf_fr - rng.integers(0, cfr // 2)))
                else:
                    starts.append(int(rng.integers(on_fr, nfr - cfr)) - rf_fr)
            v1, tk, lv, key, vel, t0 = fetch(idx, starts, cfr + rf_fr)
            S = fetch_S(idx, starts, cfr + rf_fr) if args.loss == "aud" else None
            y = run(v1, lv, key, vel, t0)
            loss, parts = score(y[0][..., ws:], y[1][..., ws:], tk[..., ws:], S)
            opt.zero_grad()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            hist.append((float(loss), parts["d"], parts["spread"], gn))
            if not math.isfinite(float(loss)):
                stopped = "loss not finite"
                break
            if step % 25 == 0:
                h = np.array(hist[-25:])
                log(f"step {step} ES {h[:, 0].mean():.4f} d {h[:, 1].mean():.4f} spread {h[:, 2].mean():.4f} gnorm {h[:, 3].mean():.3g} "
                    f"lr {lr:.2e} ({(time.time() - t_start) / step:.2f} s/step)")
            if step % args.val_every == 0:
                v = validate(step)
                if args.overfit and step % (5 * args.val_every) == 0:
                    log_gaps(step)
                bad = bad + 1 if v > v0 else 0
                last = v
                if v < best:
                    best, since_best = v, 0
                    torch.save({"model": model.state_dict(), "args": vars(args), "step": step, "val": v}, os.path.join(args.out, "best.pt"))
                else:
                    since_best += 1
                if bad >= 2:
                    stopped = f"stop rule: validation score {v:.4f} above V1's {v0:.4f} twice"
                    break
                if since_best >= args.patience:
                    stopped = f"plateau: no new best ({best:.4f}) in {args.patience} validations"
                    break
        log(f"end at step {step}: {stopped or 'time'}; last validation {last:.4f}, best {best:.4f} (V1 {v0:.4f})")
        torch.save({"model": model.state_dict(), "args": vars(args), "step": step}, os.path.join(args.out, "last.pt"))
        if os.path.exists(os.path.join(args.out, "best.pt")):
            model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"))["model"])

    # blind listening trials on the held-out velocities. Each render starts with the receptive field's worth of silence
    # (as every training crop: the network never starts cold in the player), cut before writing; 32-bit float files (16-bit
    # PCM put the floor of a quiet note only ~60 dB below its peak)
    if args.trial_seed is not None:
        rng = np.random.default_rng(args.trial_seed)
    model.eval()
    lst = os.path.join(args.out, "trials")
    os.makedirs(lst, exist_ok=True)
    trials = []
    with torch.no_grad():
        for k in args.listen_keys:
            for vel in args.hold_out:
                i = next(r["i"] for r in rows if r["key"] == k and r["vel"] == vel and r["take"] == 0)
                w0 = rf_fr + 10
                v1, tk, lv, key, vel_t, t0 = fetch([i], [-w0], nfr + w0)
                y = run(v1, lv, key, vel_t, t0, draws=1)[0, 0, :, w0 * HOP:] / float(gains[i])
                trials.append((k, vel, "model", y.cpu().numpy(), np.asarray(TAKE[i])))
            j = next(r["i"] for r in rows if r["key"] == k and r["vel"] == args.hold_out[-1] and r["take"] == 1)
            i = next(r["i"] for r in rows if r["key"] == k and r["vel"] == args.hold_out[-1] and r["take"] == 0)
            trials.append((k, args.hold_out[-1], "calibration: take 1", np.asarray(TAKE[j]), np.asarray(TAKE[i])))
    order = rng.permutation(len(trials))
    gap = np.zeros((2, int(0.8 * SR)), np.float32)
    key_out = []
    for t_, j in enumerate(order, 1):
        k, vel, name, v, x = trials[j]
        a_ref = bool(rng.integers(2))
        a, b = (x, v) if a_ref else (v, x)
        yy = np.concatenate([a, gap, b], 1)
        sf.write(os.path.join(lst, f"trial{t_:02d}.wav"), (yy / max(np.abs(yy).max(), 1.0)).T.astype(np.float32), SR, subtype="FLOAT")
        key_out.append({"trial": t_, "key": k, "vel": vel, "version": name, "pianoteq_is": "A" if a_ref else "B"})
    json.dump({"trials": key_out}, open(os.path.join(lst, "key.json"), "w"), indent=1)
    log(f"{len(key_out)} trials written to {lst} (key in key.json)")


if __name__ == "__main__":
    main()

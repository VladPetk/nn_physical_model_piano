"""The known-change battery for a judge (a training term), and its first push on the model, before any training
(docs/pianoteq.md 10).

1. Known changes: Pianoteq's main-set strikes (every 4th key, velocities 30 / 70 / 112, 3 takes; windows from 50 ms
   before the note-on, 4 s), one take the target and the other two the draws, a known change applied to both draws.
   The term must score the changed draws worse than the true ones. Reported: the mean rise, the share of strikes in
   which it rises, and the rise in units of the strikes' sd. Changes, each at about an audible size:
     level -1 dB; shelf +1 dB above 1.4 kHz; side -3 dB; attack +6 dB on 2-8 kHz in the 40 ms after the note-on;
     decay 3 dB/s faster after the note-on; beat +1 dB amplitude modulation at 1 Hz on 200 Hz - 2 kHz; noise white
     at -50 dB re the window's RMS.
2. The first push: on the engine's render (the run's start), the gradient of the term's training form on gains of
   mid and side per octave, against the actual gap to Pianoteq (pooled power per octave), on held-out music windows
   and on the strikes above: cosine, the sign right in how many bands, and how the push splits between mid and side.

    python scripts/judge_check.py --term es:lr es:ms --model runs/pianoteq/es_only/last.pt --out runs/judges/es
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.data import MaestroSegments, collate  # noqa: E402
from pianonn.render import load_model, render_notes  # noqa: E402
from pianonn.spectral_es import EnergyScore  # noqa: E402

SR = 24000
PRE, LEN = 0.05, 4.0
OCT = [0, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 12001]
NO_PED = {k: np.array(v) for k, v in (("sustain_t", [0.0]), ("sustain_v", [0.0]), ("sostenuto_t", [0.0]),
                                      ("sostenuto_v", [0.0]), ("soft_t", [0.0]), ("soft_v", [0.0]))}


def fft_filter(x, gain_of_f):
    f = torch.fft.rfftfreq(x.shape[-1], 1 / SR, device=x.device)
    return torch.fft.irfft(torch.fft.rfft(x) * gain_of_f(f), x.shape[-1])


def ms(x):
    return 0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])


def from_ms(m, s):
    return torch.stack([m + s, m - s], 1)


def change(name, x):
    """A known change to ``x[B, 2, T]`` whose note-on is at PRE s."""
    t = torch.arange(x.shape[-1], device=x.device) / SR - PRE
    after = (t >= 0).float()
    if name == "level":
        return x * 10 ** (-1 / 20)
    if name == "level10":  # sanity sizes: a critic that cannot see these is not learning
        return x * 10 ** (-10 / 20)
    if name == "noise20":
        rms = x.pow(2).mean((1, 2), keepdim=True).sqrt()
        g = torch.Generator(device=x.device).manual_seed(0)
        return x + rms * 10 ** (-20 / 20) * torch.randn(x.shape, generator=g, device=x.device)
    if name == "shelf":
        return fft_filter(x, lambda f: 10 ** (1.0 * torch.sin(0.5 * math.pi * ((torch.log2(f.clamp(min=1)) - math.log2(700)).clamp(0, 1))) ** 2 / 20))
    if name == "side":
        m, s = ms(x)
        return from_ms(m, s * 10 ** (-3 / 20))
    if name == "attack":
        hb = fft_filter(x, lambda f: ((f >= 2000) & (f < 8000)).float())
        return x + (10 ** (6 / 20) - 1) * hb * ((t >= 0) & (t < 0.04)).float()
    if name == "decay":
        return x * 10 ** (-3 * t.clamp(min=0) / 20)
    if name == "beat":
        b = fft_filter(x, lambda f: ((f >= 200) & (f < 2000)).float())
        return x + b * (10 ** (1.0 * torch.sin(2 * math.pi * t) * after / 20) - 1)
    if name == "noise":
        rms = x.pow(2).mean((1, 2), keepdim=True).sqrt()
        g = torch.Generator(device=x.device).manual_seed(0)
        return x + rms * 10 ** (-50 / 20) * torch.randn(x.shape, generator=g, device=x.device)
    raise ValueError(name)


CHANGES = ("level", "shelf", "side", "attack", "decay", "beat", "noise")


def strikes(root, keys, vels):
    rows = json.load(open(os.path.join(root, "index.json")))
    out = []
    for key in keys:
        for vel in vels:
            tk = sorted([r for r in rows if r["set"] == "main" and r["key"] == key and r["vel"] == vel], key=lambda r: r["take"])
            X = []
            for r in tk:
                x = sf.read(os.path.join(root, r["file"]), dtype="float32", always_2d=True, start=r["start"], frames=r["length"])[0].T
                a = int(round((r["note_on"] / SR - PRE) * SR))
                y = x[:, a:a + int(LEN * SR)]
                X.append(np.pad(y, ((0, 0), (0, int(LEN * SR) - y.shape[1]))))
            out.append({"key": key, "vel": vel, "row": tk[0], "takes": torch.from_numpy(np.stack(X))})
    return out


def term_fn(spec, device):
    """es:<lr|ms>[:floor<dB>|:pow<p>]"""
    kind, view, *opt = spec.split(":")
    assert kind == "es"
    kw = {}
    for o in opt:
        if o.startswith("floor"):
            kw["floor_db"] = float(o[5:])
        elif o.startswith("pow"):
            kw["power"] = float(o[3:])
    es = EnergyScore(SR, view=view, **kw).to(device)
    return lambda x, x2, y: es(x, x2, y)  # (grad_term, value, parts)


def octave_power(xs):
    P = torch.zeros(2, 9, dtype=torch.float64)
    for x in xs:
        f = torch.fft.rfftfreq(x.shape[-1], 1 / SR, device=x.device)
        M = torch.stack([((f >= a) & (f < b)).float() for a, b in zip(OCT[:-1], OCT[1:])])
        for c, y in enumerate(ms(x)):
            P[c] += ((torch.fft.rfft(y).abs() ** 2) @ M.T).sum(0).double().cpu()
    return P


def band_gain(x, th):
    f = torch.fft.rfftfreq(x.shape[-1], 1 / SR, device=x.device)
    M = torch.stack([((f >= a) & (f < b)).float() for a, b in zip(OCT[:-1], OCT[1:])])
    ys = [torch.fft.irfft(torch.fft.rfft(y) * 10 ** ((th[c] @ M) / 20), x.shape[-1]) for c, y in enumerate(ms(x))]
    return from_ms(*ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--term", nargs="+", required=True, help="es:lr, es:ms")
    ap.add_argument("--model", required=True, help="checkpoint whose engine render (networks off) is the start")
    ap.add_argument("--notes", default="data/pianoteq/steinway_d_dry")
    ap.add_argument("--music", default="data/pianoteq/steinway_d_dry_music")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    S = strikes(args.notes, range(21, 109, 4), (30, 70, 112))
    model = load_model(args.model, device=dev).to(dev).eval()
    model.strike_on = True
    for st in S:  # two engine draws per strike, aligned like the takes
        r, on = st["row"], st["row"]["note_on"] / SR
        notes = np.array([[st["key"], on, on + LEN, st["vel"]]])
        ds = []
        for sd in (31, 32):
            with torch.no_grad():
                x = render_notes(model, notes, NO_PED, condition=15, tail=0.0, seed=sd, residual=False, floor=False)
            a = int(round((on - PRE) * SR))
            y = x[:, a:a + int(LEN * SR)]
            ds.append(np.pad(y, ((0, 0), (0, int(LEN * SR) - y.shape[1]))))
        st["draws"] = torch.from_numpy(np.stack(ds).astype(np.float32))
    seg = (model.cfg, 2.0, 1.0, 12.0)
    mset = MaestroSegments(args.music, "validation", *seg, length=32, deterministic=True, seed=1, cond=15)
    music = []
    for j in range(0, 32, 4):
        b = {k: v.to(dev) for k, v in collate([mset[i] for i in range(j, j + 4)]).items()}
        s, n = int(b["loss_start"][0]), b["audio"].shape[-1]
        with torch.no_grad():
            d = [model(b, n, residual=False, generator=torch.Generator(device=dev).manual_seed(40 + j + k))["audio"][..., s:].float()
                 for k in range(2)]
        music.append((b["audio"][..., s:].float(), d[0], d[1]))
    report = {}
    for spec in args.term:
        term = term_fn(spec, dev)
        rec = {"changes": {}, "push": {}}
        # 1. known changes on the takes
        base, ch = [], {c: [] for c in CHANGES}
        for st in S:
            X = st["takes"].to(dev)
            for t in range(3):
                b_, c_ = [X[i:i + 1] for i in range(3) if i != t]
                y = X[t:t + 1]
                with torch.no_grad():
                    base.append(float(term(b_, c_, y)[1]))
                    for c in CHANGES:
                        ch[c].append(float(term(change(c, b_), change(c, c_), y)[1]))
        base = np.array(base).reshape(len(S), 3).mean(1)
        sd = base.std()
        print(f"\n{spec}: known changes on Pianoteq's takes ({len(S)} strikes, score sd {sd:.3f})")
        for c in CHANGES:
            v = np.array(ch[c]).reshape(len(S), 3).mean(1) - base
            rec["changes"][c] = {"rise": float(v.mean()), "share_up": float((v > 0).mean()), "z_sd": float(v.mean() / sd)}
            print(f"  {c:7s} rise {v.mean():+.3f}, up in {100 * (v > 0).mean():.0f}% of strikes, {v.mean() / sd:+.2f} sd")
        # 2. the first push on the engine
        for kind in ("music", "notes"):
            pairs = music if kind == "music" else [(st["takes"][0:1].to(dev), st["draws"][0:1].to(dev), st["draws"][1:2].to(dev)) for st in S]
            th = torch.zeros(2, 9, device=dev, requires_grad=True)
            g = torch.zeros(2, 9, device=dev)
            for y, d1, d2 in pairs:
                g += torch.autograd.grad(term(band_gain(d1, th), d2, y)[0], th)[0]
            push = (-g / len(pairs)).cpu()
            gap = (10 * torch.log10(octave_power([p[0] for p in pairs]) / octave_power([p[1] for p in pairs]))).float()
            cos = float((push * gap).sum() / (push.norm() * gap.norm() + 1e-30))
            share_side = float(push[1].norm() ** 2 / (push.norm() ** 2 + 1e-30))
            sign = float(((push * gap) > 0).float().mean())
            cm, cs = (float((push[c] * gap[c]).sum() / (push[c].norm() * gap[c].norm() + 1e-30)) for c in (0, 1))
            rec["push"][kind] = {"gap": gap.tolist(), "push": push.tolist(), "cos": cos, "cos_mid": cm, "cos_side": cs,
                                 "sign": sign, "side_share": share_side}
            print(f"  first push on the engine, {kind}: cosine with the gap: mid {cm:+.2f}, side {cs:+.2f}; sign right in "
                  f"{100 * sign:.0f}% of 18 bands, side's share of the push {100 * share_side:.0f}%")
            for c, nm in enumerate(("mid", "side")):
                print(f"    {nm:4s} gap  " + " ".join(f"{v:+6.1f}" for v in gap[c].tolist()))
                print(f"    {nm:4s} push " + " ".join(f"{v / (push.abs().max() + 1e-30):+6.2f}" for v in push[c].tolist()))
        report[spec] = rec
    json.dump(report, open(os.path.join(args.out, "report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

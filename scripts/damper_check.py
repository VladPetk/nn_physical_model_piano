"""The sound of the dampers: what the recording does around pedal changes and key releases, and what the model does
(docs/physics_revamp.md 15.6).

    python scripts/damper_check.py data/maestro24k --model runs/physics_revamp/eq/eq.pt --out runs/physics_revamp/damper

Events on the 2018 validation and test pieces, each with no onset and no other event within ``--clear`` s: the sustain
pedal pressed (CC crossing 64 upwards: the dampers lift), released (downwards: they fall on every undamped string), and
keys released with the pedal up (one damper falls). Around each, the recording and the model (residual on, no per-strike
variation) in variants: as trained; the pedal-mechanism noise back at its initial levels and decay; the pedal noise
off. Per event and band (both channels' power summed): the level in the ``--win`` s after the event less the level in
the ``--win`` s before (dB), and the model's level after re the recording's level after (dB, the render matched to the
recording over the whole 2 s clip). Medians and quartiles over events.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

GROUPS = [(30, 80), (80, 200), (200, 500), (500, 2000), (2000, 6000), (6000, 11000)]


def events(z, clear, t_lo, t_hi):
    """``{kind: [times]}`` of pedal presses, pedal releases and key releases with the pedal up."""
    on = np.sort(z["notes"][:, 1])
    st, sv = z["sustain_t"], z["sustain_v"]
    down = (sv >= 64).astype(int)
    ch = np.nonzero(np.diff(down))[0] + 1
    press = st[ch][down[ch] == 1] if len(ch) else np.zeros(0)
    lift = st[ch][down[ch] == 0] if len(ch) else np.zeros(0)
    ped = np.sort(np.r_[press, lift])
    offs = z["notes"][:, 2]
    up_at = (np.interp(offs, st, sv) < 64) if len(st) else np.ones(len(offs), bool)
    krel = np.sort(offs[up_at])
    out = {}
    for kind, ts in (("pedal press", press), ("pedal release", lift), ("key release", krel)):
        keep = []
        for t in ts:
            if not t_lo < t < t_hi:
                continue
            if np.any(np.abs(on - t) < clear):
                continue
            others = np.r_[ped[np.abs(ped - t) > 1e-6], krel[np.abs(krel - t) > 1e-6]]
            if np.any(np.abs(others - t) < clear):
                continue
            keep.append(float(t))
        out[kind] = keep
    return out


def band_levels(x, sr, t0, win):
    """Per group: power in [t0, t0 + win) (s, clip time), both channels summed; ``[groups]`` linear."""
    a, b = int(round(t0 * sr)), int(round((t0 + win) * sr))
    seg = x[a:b] * np.hanning(b - a)[:, None]
    P = (np.abs(np.fft.rfft(seg, axis=0)) ** 2).sum(-1)
    f = np.fft.rfftfreq(b - a, 1 / sr)
    return np.array([P[(f >= lo) & (f < hi)].sum() for lo, hi in GROUPS]) + 1e-20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clear", type=float, default=0.3)
    ap.add_argument("--win", type=float, default=0.15)
    ap.add_argument("--max-events", type=int, default=120)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import torch

    from pianonn import measures as M
    from pianonn.dsp import bounded  # noqa: F401
    from pianonn.render import load_variant
    from pianonn.synth import _dark_bands

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    lab, model, res = load_variant(f"eq={args.model}:residual", device=dev)
    model.strike_on = False
    nb = model.noise
    trained = (nb.pedal.detach().clone(), nb.raw_pedal_tau.detach().clone())
    variants = {"trained": trained,
                "pedal noise at init": (_dark_bands(nb.centers, 800.0, -9.09).to(dev), torch.zeros_like(trained[1])),
                "pedal noise off": (torch.full_like(trained[0], -30.0), trained[1])}
    with open(os.path.join(args.data, "index.json")) as f:
        pieces = [p for p in json.load(f) if p["year"] == 2018 and p["split"] in ("validation", "test")]
    rng = np.random.default_rng(0)
    ev = {"pedal press": [], "pedal release": [], "key release": []}
    for p in rng.permutation(pieces):
        with np.load(os.path.join(args.data, p["midi"])) as z:
            e = events({k: z[k] for k in z.files}, args.clear, M.WARMUP + 2.0, p["duration"] - 2.0)
        for k, ts in e.items():
            ev[k] += [{"piece": p["id"], "onset": t} for t in ts]
    for k in ev:
        ev[k] = [ev[k][i] for i in rng.permutation(len(ev[k]))[: args.max_events]]
        print(f"{k}: {len(ev[k])} events", flush=True)

    sr = model.cfg.sample_rate
    pre = post = 1.0
    L = [f"# The dampers' sound: recording and model around isolated events (2018 validation + test; no onset or other "
         f"event within {args.clear:g} s; windows {args.win:g} s before and after)", "",
         f"Model `{args.model}` (residual on, no per-strike variation). Pedal noise as trained: "
         + ", ".join(f"{float(nb.centers[i]):.0f} Hz {20 / np.log(10) * float(trained[0][i]):+.1f}" for i in
                     (0, len(nb.centers) // 4, len(nb.centers) // 2))
         + f" (log-amplitude dB; initial {20 / np.log(10) * float(variants['pedal noise at init'][0][0]):+.1f} at the "
           f"lowest band), decay {1000 * float(nb.taus(torch.zeros(1, dtype=torch.long, device=dev))['pedal']):.0f} ms "
           f"(initial 30 ms).", ""]
    for kind, evs in ev.items():
        if not evs:
            continue
        clips = {}
        for vname, (ped, tau) in variants.items():
            with torch.no_grad():
                nb.pedal.copy_(ped)
                nb.raw_pedal_tau.copy_(tau)
            c = M.render_clips(args.data, evs, [(vname, model, res)], model.cfg, dev, pre=pre, post=post, batch=4)
            clips[vname] = c[vname]
            clips["recording"] = c["recording"]
        step, rel = {}, {}
        for name, xs in clips.items():
            s, a = [], []
            for i, x in enumerate(xs):
                before = band_levels(x, sr, pre - args.win, args.win)
                after = band_levels(x, sr, pre, args.win)
                if name != "recording":
                    r = clips["recording"][i]
                    g = np.sum(r ** 2) / max(np.sum(x ** 2), 1e-20)
                    a.append(10 * np.log10(after * g / band_levels(r, sr, pre, args.win)))
                s.append(10 * np.log10(after / before))
            step[name] = np.array(s)
            if a:
                rel[name] = np.array(a)
        L += [f"## {kind} ({len(evs)} events)", "", "Level after less level before (dB): median [quartiles].", "",
              "| | " + " | ".join(f"{lo}-{hi} Hz" for lo, hi in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
        for name, s in step.items():
            q = np.percentile(s, [25, 50, 75], axis=0)
            L.append(f"| {name} | " + " | ".join(f"{q[1, g]:+.1f} [{q[0, g]:+.1f}, {q[2, g]:+.1f}]" for g in
                                                range(len(GROUPS))) + " |")
        L += ["", "The model's level after the event re the recording's (dB; whole clip matched): median [quartiles].", "",
              "| | " + " | ".join(f"{lo}-{hi} Hz" for lo, hi in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
        for name, a in rel.items():
            q = np.percentile(a, [25, 50, 75], axis=0)
            L.append(f"| {name} | " + " | ".join(f"{q[1, g]:+.1f} [{q[0, g]:+.1f}, {q[2, g]:+.1f}]" for g in
                                                range(len(GROUPS))) + " |")
        L.append("")
        print("\n".join(L[-2 * len(step) - 10:]), flush=True)
    with torch.no_grad():
        nb.pedal.copy_(trained[0])
        nb.raw_pedal_tau.copy_(trained[1])
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

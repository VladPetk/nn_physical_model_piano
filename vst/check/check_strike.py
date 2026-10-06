"""The per-strike check (docs/vst.md): random strikes through the model's own ``modes`` and the forward's post-processing
(ring-up, pruning, the image per microphone), written with their inputs to a bundle that ``check_strike.exe`` reads,
recomputes in C++ and compares.

    .venv/Scripts/python.exe vst/check/check_strike.py --out scratch/vst/strikes.bin
    vst/build/Release/check_strike.exe vst/bundle/piano.bin scratch/vst/strikes.bin
"""

import argparse
import math
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vst"))

from bundle_io import write_bundle  # noqa: E402
from pianonn.config import year_to_condition  # noqa: E402
from pianonn.physics import N_KEYS  # noqa: E402
from pianonn.render import load_model  # noqa: E402
from pianonn.synth import STRIKE_DIMS  # noqa: E402


@torch.no_grad()
def strike_sets(model, cond, ki, u, soft, lift, var):
    """The oscillator sets the forward renders for strikes ``ki, u, soft, lift [1, N]`` with variation ``var``."""
    zero = torch.zeros_like(u)
    ctx = model.with_strike({}, var, zero) if var is not None else {}
    ctx = {**ctx, "lift_on": lift}
    ph = model.physics
    with ph.shared_core(cond):
        modes = ph.modes(ki, u, soft, cond, ctx, phantoms=True)
        r = model.room.ring_gain(modes["partial_freq"]).rsqrt()
        modes["amp"] = modes["amp"] * r[..., None]
        ba = modes["bus_amp"]
        modes["bus_amp"] = torch.cat([ba[..., :2, :] * r[..., None, None, None], ba[..., 2:, :]], -2)
        sets = model._coupled_sets(modes, ki, cond)
    return modes, sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/physics_revamp/round2/train/best.pt")
    ap.add_argument("--out", default="scratch/vst/strikes.bin")
    ap.add_argument("-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--detune", type=float, default=1.0, help="every unison's string offsets x this (the voicing knob)")
    ap.add_argument("--coupling", type=float, default=1.0, help="one string's bridge loss x this (the voicing knob)")
    ap.add_argument("--no-prune", action="store_true", help="keep every mode (an order-free check of the modes)")
    ap.add_argument("--inharm", type=float, default=1.0, help="every key's inharmonicity B x this (the voicing knob)")
    args = ap.parse_args()
    model = load_model(args.model, device="cpu").eval()
    if args.no_prune:
        model.cfg.prune_db = 1000.0
    with torch.no_grad():  # the voicing knobs, set in the model itself (vst/core/Voicing.cpp redoes the decomposition)
        cp = model.physics.coupled
        if args.detune != 1.0:
            c = cp.string_cents() * args.detune
            assert c.abs().max() < 4.99
            cp.raw_cents.copy_(5.0 * torch.atanh(c / 5.0))
        if args.inharm != 1.0:
            model.physics.prior_log_B.add_(math.log(args.inharm))
        if args.coupling != 1.0:
            ph = model.physics
            ph.prior_prompt_ratio.copy_(1 + args.coupling * (ph.prior_prompt_ratio - 1))
    cond = torch.tensor([year_to_condition(2018)])
    g = torch.Generator().manual_seed(args.seed)
    N = args.n
    ki = torch.randint(0, N_KEYS, (1, N), generator=g)
    ki[0, :8] = torch.tensor([0, 7, 8, 25, 26, 39, 64, 87])  # each string count and the ends
    u = torch.rand(1, N, generator=g) * 0.95 + 0.04
    soft = (torch.rand(1, N, generator=g) < 0.3).float() * torch.rand(1, N, generator=g)
    lift = torch.rand(1, N, generator=g) * (torch.rand(1, N, generator=g) < 0.5)
    var = model.strike_offsets(ki, g)
    var["after"] = torch.ones_like(var["after"])  # unused by the coupled strings
    half = N // 2  # the first half without variation (what the engine plays at variation 0)
    for v in var.values():
        v[:, :half] = 0
    modes, sets = strike_sets(model, cond, ki, u, soft, lift, var)
    (f0, a0, t0, d0), (f1, a1, t1, d1) = sets
    long = modes["long"]
    arrays = {"ki": ki[0], "u": u[0], "soft": soft[0], "lift": lift[0],
              "var": torch.stack([var[d][0] for d in STRIKE_DIMS], -1), "var_even": var["even"][0],
              "var_partial_decay": var["partial_decay"][0],
              "freq": f0[0].double(), "alpha": a0[0].double(), "coef": t0[0].double(), "adamp": d0[0].double(),
              "kfreq": f1[0].double(), "kalpha": a1[0].double(), "kcoef": t1[0].double(),
              "tc": modes["tc"][0].double(), "restrike": modes["restrike"][0].double(),
              "impulse": modes["impulse"][0].double(), "glide_e": modes["glide"][0][0].double(),
              "glide_beta": modes["glide"][1][0].double(), "long_scale": long["scale"][0].double(),
              "lm_f": long["lm_f"][0].double(), "lm_alpha": long["lm_alpha"][0].double(),
              "lm_gain": long["lm_gain"][0].double()}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_bundle(args.out, arrays)
    print(f"wrote {args.out}: {N} strikes, coef {tuple(t0.shape)}")


if __name__ == "__main__":
    main()

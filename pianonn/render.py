"""Render a MIDI file with a trained (or untrained, physics-prior-only) model."""

import argparse
import math

import numpy as np
import torch

from .config import PianoConfig, year_to_condition
from .data import _perf_from_notes, load_midi
from .synth import NeuralPhysicalPiano


def load_weights(model, state_dict, log=print):
    """Load a checkpoint, tolerating parameters added since it was written (they keep their defaults) and parameters
    whose shape the config has changed (the aware residual's wider outputs; they keep their initialisation too)."""
    own = model.state_dict()
    reshaped = [k for k, v in state_dict.items() if k in own and own[k].shape != v.shape]
    if reshaped:
        state_dict = {k: v for k, v in state_dict.items() if k not in reshaped}
        log(f"checkpoint: {len(reshaped)} parameter(s) of another shape left at their initialisation {reshaped[:6]}")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        log(f"checkpoint: {len(missing)} new parameter(s) at their defaults {missing[:6]}, "
            f"{len(unexpected)} unknown ignored {unexpected[:6]}")
    if any(k.startswith(("physics.coupled.", "room.body_h", "room.raw_pan_bus")) for k in missing):
        model.init_coupled()  # a mode model's weights: the coupled strings start from them (docs/physics_revamp.md)
        log("checkpoint: a mode model; the coupled strings and their room start from its parameters")
    return model


def load_model(ckpt=None, device="cpu", ema=True, **overrides):
    """A model from a checkpoint; with ``ema`` (default) its averaged weights where it has them (train.py --ema)."""
    if ckpt:
        state = torch.load(ckpt, map_location=device)
        model = NeuralPhysicalPiano(PianoConfig.from_dict({**state["cfg"], **overrides}))
        load_weights(model, state["ema"]["weights"] if ema and "ema" in state else state["model"])
    else:
        model = NeuralPhysicalPiano(PianoConfig(**overrides))
    return model.to(device).eval()


def _parse_value(v):
    if v.lower() in ("1", "true", "yes", "on"):
        return True
    if v.lower() in ("0", "false", "no", "off"):
        return False
    for kind in (int, float):
        try:
            return kind(v)
        except ValueError:
            pass
    return v


def load_variant(spec, device="cpu", log=print):
    """A model from ``label=checkpoint:physics|residual[:option,option,...]``; returns ``(label, model, residual)``.

    Options change the checkpoint's model without training it: ``key=value`` overrides a config field (e.g.
    ``bridge_end_comb=1``); ``mined=<file>`` re-applies per-key B from a ``scripts/mine_notes.py`` file (the tuning
    is left as it is); ``pedal_theta=<CC>`` moves the sustain value at which the dampers lift half-way (0-127,
    within the parameter's range, about 15-91); ``table=<file>`` applies a per-key partial table
    (``scripts/partial_table.py``, ``apply_partial_table``); ``symp_gain_db=<dB>`` raises the sympathetic bank's
    gain on every key."""
    label, rest = spec.split("=", 1)
    parts = rest.split(":")
    i = max(j for j, p in enumerate(parts) if p in ("physics", "residual"))
    ckpt, mode = ":".join(parts[:i]), parts[i]
    overrides, mined, theta, table, symp_db = {}, None, None, None, 0.0
    for opt in filter(None, ":".join(parts[i + 1:]).split(",")):
        k, v = opt.split("=", 1)
        if k == "mined":
            mined = v
        elif k == "pedal_theta":
            theta = float(v)
        elif k == "table":
            table = v
        elif k == "symp_gain_db":
            symp_db = float(v)
        else:
            overrides[k] = _parse_value(v)
    model = load_model(ckpt, device=device, **overrides)
    if theta is not None:  # theta = 0.42 + 0.3 tanh(raw / 0.3) (physics.pedal_lift)
        with torch.no_grad():
            model.physics.raw_pedal_theta.fill_(0.3 * math.atanh(max(-0.999, min(0.999, (theta / 127 - 0.42) / 0.3))))
    if mined:
        import json

        from .fit_init import apply_mined_priors
        with open(mined) as f:
            apply_mined_priors(model, json.load(f), log=log, set_cents=False)
    if table:
        apply_partial_table(model, table)
    if symp_db and hasattr(model, "symp"):
        with torch.no_grad():
            model.symp.log_gain.add_(symp_db * math.log(10) / 20)
    return label, model, mode == "residual"


def apply_partial_table(model, path):
    """Each note's first ``NP`` partials scaled by the table's level and their decay changed by its slope (dB, dB/s,
    linear in x = (velocity - 64) / 64; ``scripts/partial_table.py``): the amplitudes (``amp``, and ``bus_amp`` that
    the coupled strings render) and the decay rates ``alpha`` of every mode of the partial, at the strike. The
    sympathetic bank's strings (``phantoms=False``) are left as they are."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    dev = next(model.parameters()).device
    T = {k: st[k].to(dev) for k in ("a0", "a1", "b0", "b1")}
    NP = T["a0"].shape[1]
    cap_db, cap_dbs = st.get("cap_db", 12.0), st.get("cap_dbs", 12.0)
    modes0 = model.physics.modes

    def modes(ki, u, *a, **k):
        out = modes0(ki, u, *a, **k)
        if not k.get("phantoms", True):
            return out
        out = dict(out)
        x = (127.0 * u - 64.0) / 64.0  # [B, N]
        lvl = (T["a0"][ki] + T["a1"][ki] * x[..., None]).clamp(-cap_db, cap_db)  # [B, N, NP]
        slope = (T["b0"][ki] + T["b1"][ki] * x[..., None]).clamp(-cap_dbs, cap_dbs)
        P = out["freq"].shape[2]
        g = torch.ones(*ki.shape, P, device=dev, dtype=out["amp"].dtype)
        g[..., :NP] = 10 ** (lvl / 20)
        da = torch.zeros_like(g)
        da[..., :NP] = -slope * math.log(10) / 20  # amplitude rate (1/s): a negative slope decays faster
        g = g[..., None]  # [B, N, P, 1]
        out["amp"] = out["amp"] * g
        if "bus_amp" in out:
            out["bus_amp"] = out["bus_amp"] * torch.broadcast_to(g, out["freq"].shape)[..., None, None]
        out["alpha"] = (out["alpha"] + da[..., None]).clamp(min=1e-3)
        return out

    model.physics.modes = modes


@torch.no_grad()
def render_notes(model, notes, pedals, condition=0, tail=3.0, block_seconds=2.0, seed=0, residual=True, floor=False):
    """``notes[N, 4]`` = (pitch, onset, offset, velocity) in seconds; returns float32 audio ``[channels, T]``.

    ``residual``: include the learned residual (context net); ``floor``: add the recording's noise floor."""
    cfg = model.cfg
    device = next(model.parameters()).device
    duration = float(notes[:, 2].max()) + tail if len(notes) else tail
    n_samples = int(duration * cfg.sample_rate)
    perf = _perf_from_notes(notes, pedals, 0.0, duration, 0.0, model.n_frames(n_samples), cfg)
    perf = {k: v[None].to(device) for k, v in perf.items()}
    perf["mask"] = torch.ones_like(perf["pitch"], dtype=torch.bool)
    perf["condition"] = torch.tensor([condition], device=device)
    # the noise generator must live on the model's device (a CPU generator with CUDA tensors raises)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = model(perf, n_samples, block_seconds=block_seconds, generator=gen, residual=residual, floor=floor)
    return out["audio"][0].cpu().numpy()


def main(argv=None):
    import soundfile as sf

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("midi")
    ap.add_argument("out")
    ap.add_argument("--ckpt")
    ap.add_argument("--year", type=int, default=2018, help="MAESTRO year = piano/hall/mic condition")
    ap.add_argument("--sr", type=int, help="override sample rate (untrained model only)")
    ap.add_argument("--normalize", action="store_true", help="scale the output to a -1 dBFS peak")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--physics-only", action="store_true", help="switch the learned residual off")
    ap.add_argument("--floor", action="store_true", help="add the recording's noise floor")
    args = ap.parse_args(argv)

    model = load_model(args.ckpt, device=args.device, **({"sample_rate": args.sr} if args.sr else {}))
    notes, pedals = load_midi(args.midi)
    audio = render_notes(model, notes, pedals, year_to_condition(args.year), residual=not args.physics_only, floor=args.floor)
    peak = np.abs(audio).max()
    if peak > 0.99 or args.normalize:
        audio = audio * (0.89 / peak)
    sf.write(args.out, audio.T, model.cfg.sample_rate)
    print(f"wrote {args.out}: {audio.shape[-1] / model.cfg.sample_rate:.1f}s, {audio.shape[0]} channels, peak {peak:.3f}")


if __name__ == "__main__":
    main()

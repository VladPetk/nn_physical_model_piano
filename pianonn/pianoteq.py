"""Pianoteq as a reference piano (2026-11-11): set a model up to be fitted to its isolated notes.

The notes are rendered by ``scripts/pianoteq_notes.py`` (dry: no hall, no noise) and served to the trainer by
``data.PianoteqSegments`` (``train.py --pianoteq``). Pianoteq gets a recording condition of its own (a spare one, 15 by
default), started as a copy of a MAESTRO year's; its hall and noise floor are switched off (the set is dry and
noise-free) and frozen. Frequencies are measured, not fitted (spectral gradients cannot find them,
``fit_init.apply_mined_priors``): per key, B and the sounding fundamental's cents from ``scripts/pianoteq_measure.py``.
"""

import math

import numpy as np
import torch

from .dsp import bounded

HALL_OFF = -30.0     # room.log_gain (nats): the hall 260 dB down
FLOOR_OFF_DB = -200.0
# frozen in a Pianoteq fit: the measured frequencies and the switched-off hall and floor
FROZEN = ("physics.raw_log_B", "physics.raw_cents", "physics.cond_cents", "room.log_gain", "room.raw_log_t60",
          "room.band_log_gain", "room.raw_floor", "room.raw_hum")


@torch.no_grad()
def prepare(model, mined, cond=15, from_cond=None, log=print):
    """Give ``cond`` a copy of ``from_cond``'s per-condition parameters (None: keep them), switch its hall and floor
    off, and set every key's B and tuning from ``mined`` (the ``pianoteq_measure.py`` output). Returns a summary."""
    C = model.cfg.n_conditions
    copied = []
    if from_cond is not None and from_cond != cond:
        for name, t in list(model.named_parameters()) + list(model.named_buffers()):
            if name.startswith("context.") or not t.dim() or t.shape[0] != C:
                continue
            t[cond] = t[from_cond]
            copied.append(name)
    room = model.room
    room.log_gain[cond] = HALL_OFF
    room.floor_ref_db[cond] = FLOOR_OFF_DB
    room.hum_ref_db[cond] = FLOOR_OFF_DB

    ph = model.physics
    per_key = mined["per_key"]
    keys = np.arange(88)
    cents = np.array([per_key.get(str(k + 21), {}).get("cents", np.nan) for k in keys], dtype=np.float64)
    B = np.array([per_key.get(str(k + 21), {}).get("B") or np.nan for k in keys], dtype=np.float64)
    ok_c, ok_b = np.isfinite(cents), np.isfinite(B)
    cents = np.interp(keys, keys[ok_c], cents[ok_c])
    prior_B = torch.exp(ph.prior_log_B).cpu().numpy().astype(np.float64)
    # the ratio to the prior, interpolated between measured keys and held beyond them (the prior's shape continues)
    log_ratio = np.interp(keys, keys[ok_b], np.log(B[ok_b] / prior_B[ok_b]))
    ph.raw_log_B.copy_(1.5 * torch.atanh(torch.tensor(log_ratio, dtype=torch.float32).clamp(-1.4, 1.4) / 1.5))
    ph.cond_cents[cond] = 0.0
    off = torch.tensor(cents, dtype=torch.float32, device=ph.raw_cents.device) - ph.prior_cents
    ph.raw_cents.copy_(30.0 * torch.atanh((off / 30.0).clamp(-0.99, 0.99)))
    # check: the model's sounding fundamental and B against the measurement
    ki = torch.arange(88, device=ph.raw_cents.device)[None]
    f1, Bm, _ = ph.partial_freqs(ki, torch.tensor([cond], device=ki.device))
    f_nom = 440.0 * 2 ** ((keys + 21 - 69) / 12)
    cents_err = np.abs(1200 * np.log2(f1[0].cpu().numpy() / f_nom) - cents).max()
    b_err = np.abs(np.log(Bm[0].cpu().numpy()) - (np.log(prior_B) + log_ratio)).max()
    summary = {"copied": len(copied), "B_measured_keys": int(ok_b.sum()), "cents_range": [float(cents.min()), float(cents.max())],
               "log_B_ratio_range": [float(log_ratio.min()), float(log_ratio.max())],
               "cents_error_max": float(cents_err), "log_B_error_max": float(b_err)}
    log(f"pianoteq condition {cond}: {len(copied)} per-condition tensors copied from {from_cond}; hall and floor off; "
        f"B from {int(ok_b.sum())} keys (x prior {math.exp(log_ratio.min()):.2f}..{math.exp(log_ratio.max()):.2f}), "
        f"cents {cents.min():+.1f}..{cents.max():+.1f}; set to within {cents_err:.3f} cents, log B {b_err:.4f}")
    return summary

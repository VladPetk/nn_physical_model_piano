"""Export a trained model (physics mode) and the causal corrector into the bundle the C++ engine reads (docs/vst.md).

    .venv/Scripts/python.exe vst/export_model.py --model runs/physics_revamp/round2/train/best.pt \\
        --predictor runs/physics_revamp/slap/predictor.pt --out vst/bundle/piano.bin

Only what does not depend on a strike is computed here, per key at the model's condition: the coupled strings'
normal-mode decomposition projected onto each string's blow, the resolved per-key parameters, the interaction
tables, the noise bank's spectra and envelopes, the sympathetic strings, the room's impulse responses, the noise
floor and the corrector's weights. The per-strike mathematics (``PianoPhysics.modes`` / ``_coupled`` and the
forward's post-processing) is ported to C++ (``vst/core/Physics.cpp``) and checked against the model with
``vst/check/check_strike.py``.
"""

import argparse
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(__file__))

from bundle_io import write_bundle  # noqa: E402
from pianonn.config import year_to_condition  # noqa: E402
from pianonn.dsp import bounded  # noqa: E402
from pianonn.interactions import TABLES, hat_weights  # noqa: E402
from pianonn.physics import HAMMER_ORDER_VEL, HAMMER_Q2, HAMMER_X2, LOWEST_MIDI, N_KEYS, _register_weights  # noqa: E402
from pianonn.render import load_model  # noqa: E402
from pianonn.synth import ATTACK_KNOTS, STRIKE_CLIP, STRIKE_DIMS  # noqa: E402

NOISE_LOOP = 1 << 17  # samples of each band's noise loop (5.5 s at 24 kHz)
FLOOR_SECONDS = 5  # the floor's loop: a whole number of mains cycles


@torch.no_grad()
def export_physics(model, c):
    cfg, ph, cp, room = model.cfg, model.physics, model.physics.coupled, model.room
    assert cfg.string_model == "coupled" and cp is not None, "the engine ports the coupled strings only"
    assert cfg.bridge_end_comb and cfg.interactions and cfg.attack_model == "parts"
    sr, P, S = cfg.sample_rate, cfg.n_partials, 2 * 3
    out = {}
    cond = torch.tensor([c])
    k = torch.arange(N_KEYS)
    n = ph.harmonic
    out["sr"] = np.array([sr], np.int32)
    out["hop"] = np.array([cfg.hop], np.int32)
    out["dims"] = np.array([N_KEYS, P, S, cfg.channels], np.int32)
    out["activity_db"] = np.array([cfg.activity_db])
    out["prune_db"] = np.array([cfg.prune_db])

    with ph.shared_core(cond):
        _, B_all, fn_all, y_all, ys_all, kappa, lam, s_v, s_h, rinv = ph._coupled_core(cond)
    fn, lam, s_v, s_h, rinv, y, ys = fn_all[0], lam[0], s_v[0], s_h[0], rinv[0], y_all[0], ys_all[0]
    f1, _, fn2 = ph.partial_freqs(k[None], cond)
    assert torch.allclose(fn2[0], fn)
    out["fn"] = fn.double()
    out["f1"] = f1[0]
    # the normal modes: frequency offsets and bridge decay (the internal losses added per strike)
    out["mode_freq"] = (fn.double()[..., None] + lam.real / (2 * math.pi))  # [88, P, S]
    out["mode_lam_im"] = lam.imag
    # each string's blow (unit, both polarisations) projected on the modes and onto the two buses
    x0 = ph.prior_strike[k] * torch.exp(bounded(ph.raw_strike[k], 0.5))
    xs = x0[:, None] * (1 + cp.string_xoff()[k])  # [88, 3]
    comb = torch.sin(math.pi * n[None, :, None] * xs[:, None, :]).double()  # [88, P, 3]
    hsh = cp.h_share()[k].double()
    ns = cp.n_strings[k].double()
    AVj = torch.zeros(N_KEYS, P, 3, S, dtype=torch.complex128)
    AHj = torch.zeros_like(AVj)
    for j in range(3):
        eV = torch.zeros(N_KEYS, P, 3, dtype=torch.float64)
        eV[..., j] = comb[..., j] / ns[:, None]
        e = torch.cat([eV, hsh[:, None, None] * eV, torch.zeros(N_KEYS, P, 1, dtype=torch.float64)], -1)
        x = e.gather(-1, cp.slots[k][:, None, :].expand(N_KEYS, P, S))
        cj = (rinv @ (-1j * x.to(torch.complex128))[..., None])[..., 0]
        AVj[..., j, :], AHj[..., j, :] = s_v * cj, s_h * cj
    out["AVj"], out["AHj"] = AVj, AHj
    # what the voicing knobs need to redo the decomposition live (vst/core/Voicing.cpp: coupled.CoupledStrings.modes)
    out["core_y"] = y  # [88, P] complex admittance
    out["core_kappa"] = kappa.double()  # one string's bridge loss at y = 1
    out["core_B"] = B_all[0].double()
    out["string_cents"] = cp.string_cents()[k].double()
    out["string_boff"] = cp.string_boff()[k].double()
    out["dh_cents"] = bounded(cp.raw_dh, 1.0)[k].double()
    out["h_ratio"], out["x_ratio"] = cp.h_ratio()[k].double(), cp.x_ratio()[k].double()
    out["string_x"] = xs.double()  # [88, 3] each string's strike point
    out["h_share"] = hsh
    out["core_valid"] = (fn < 0.48 * cfg.sample_rate).float()
    out["radfac"] = (y.abs() / ys.abs().clamp(min=1e-12)) ** cp.gamma().double()
    out["x0"] = x0
    out["live"] = cp.live[k]
    out["string_even"] = cp.string_even()[k]
    out["una_corda"] = cp.una_corda()[k]
    out["n_strings"] = cp.n_strings[k]
    out["parity"] = 1.0 - 2.0 * (n.remainder(2) == 0).float()
    # the checkpoint's float32 partial numbers (``physics.harmonic``) have drifted by up to 1e-4, and the model's parity
    # and longitudinal odd/even split test them with ``remainder(2) == 0 / 1``: kept exactly as trained (docs/vst.md)
    out["harmonic"] = n
    out["n_odd"] = (n.remainder(2) == 1).float()
    out["wl_sign"] = torch.where(n.remainder(2) == 0, 1.0, -1.0)
    # decays: aftersound (internal + air) and the prompt mode's bridge part, before the per-strike decay scale
    b1 = torch.exp(ph.prior_log_b1[k] + bounded(ph.raw_log_b1[k], 1.5))
    b3 = torch.exp(ph.prior_log_b3[k] + bounded(ph.raw_log_b3[k], 1.5))
    p = 1.092 * torch.exp(bounded(ph.raw_decay_p, 0.25))
    alpha_after0 = b1[:, None] + b3[:, None] * 1e6 * (fn / 1000.0) ** p
    bridge = (ph.prior_prompt_ratio[k] - 1) * b1 * torch.exp(bounded(ph.raw_prompt[k], 1.5))
    out["alpha_after0"] = alpha_after0
    out["bridgeG"] = bridge[:, None] * ph.bridge_conductance(fn[None], cond)[0]
    # what the inharmonicity knob needs: every table read at the partials' frequencies, as its knots (Voicing.cpp)
    out["b1"], out["b3"] = b1.double(), b3.double()
    out["decay_p"] = (1.092 * torch.exp(bounded(ph.raw_decay_p, 0.25))).reshape(1).double()
    out["bridge_scale"] = ((ph.prior_prompt_ratio[k] - 1) * b1 * torch.exp(bounded(ph.raw_prompt[k], 1.5))).double()
    out["bridge_knots"] = (ph.prior_log_bridge_g + bounded(ph.raw_bridge_g[c], 1.0)).double()  # log g, 6 per octave
    out["react_knots"] = bounded(cp.raw_react[c], 2.0).double()  # one per octave from 27.5 Hz
    out["adm_f"] = torch.exp(cp.adm_log_f[c]).double()
    out["adm_q"] = (30.0 * torch.exp(bounded(cp.adm_raw_q[c], 1.5))).double()
    out["adm_shape"] = torch.exp(cp.adm_raw_shape[c]).double()  # [16 modes, 23 key knots]
    out["gamma"] = cp.gamma().reshape(1).double()
    out["color_table"] = bounded(ph.color[c], 0.92).double()  # [23 key knots, 36 log-f knots]
    out["partial_gain"] = bounded(ph.partial_gain[k], 0.92).double()  # [88, P]
    if room.ring_on:
        out["ring_power"] = room.ring_power
        out["ring_df"] = np.array([room.ring_df])
    # hammer
    out["log_tc0"] = ph.prior_log_tc[k] + bounded(ph.raw_log_tc[k], 1.0) + bounded(ph.cond_log_tc[c], 0.5)
    out["tc_q"] = 0.2 * torch.exp(bounded(ph.raw_tc_vel[k], 0.7))
    out["soft_log_tc"] = ph.soft_log_tc.reshape(1)
    out["order0"] = torch.exp(ph.prior_log_order[k] + bounded(ph.raw_order[k], 0.9))
    out["order_vel"] = HAMMER_ORDER_VEL * torch.exp(bounded(ph.raw_order_vel[k], 0.7))
    out["hammer_x2"] = (HAMMER_X2 * torch.exp(bounded(ph.raw_hammer_x2, 0.7))).reshape(1)
    out["hammer_q2"] = np.array([HAMMER_Q2])
    slope = 0.023 * 16 * torch.exp(bounded(ph.cond_vel_map[c], 1.0))
    mid = len(slope) // 2
    up, down = torch.cumsum(slope[mid:], 0), -torch.cumsum(slope[:mid].flip(0), 0).flip(0)
    out["speed_knots"] = math.log(2.8) + torch.cat([down, torch.zeros(1), up])  # log m/s at 0, 16, ..., 128
    # level
    out["level0"] = ph.gain_db[k] + bounded(ph.cond_gain_db[c], 12.0)
    out["level_slope"] = 40.0 * torch.exp(bounded(ph.raw_vel_slope[k], 0.7)) + bounded(ph.cond_vel_slope[c], 10.0)
    out["vel_curve"] = bounded(ph.cond_vel_curve[c], 12.0)
    out["log_shape0"] = bounded(ph.partial_gain[k], 0.92) + ph.coloration(k[None], fn[None], cond)[0]
    zero = torch.zeros(1, N_KEYS)
    out["ref_db"] = ph.level_db(k[None], torch.full((1, N_KEYS), 64 / 127), zero, cond)[0]
    # dampers, re-strike, knock impulse
    out["damp0"] = ph.damper_strength[k] * torch.exp(ph.prior_log_damp[k] + bounded(ph.raw_log_damp[k], 1.0))
    out["damp_tilt"] = 0.6 + bounded(ph.raw_damp_tilt[k], 0.4)
    out["damper_strength"] = ph.damper_strength[k]
    out["restrike0"] = ph.prior_restrike[k] * torch.exp(bounded(ph.raw_restrike[k], 1.0))
    out["impulse0"] = ph.prior_impulse_db[k] + bounded(ph.raw_impulse_db[k], 20.0)
    out["impulse_vel"] = bounded(ph.raw_impulse_vel, 20.0).reshape(1)
    # longitudinal path, knock resonances, glide
    regw = _register_weights(k)
    out["long_db"] = (ph.prior_phantom_db[k] + bounded(ph.raw_phantom_db[k], 20.0) + bounded(cp.raw_long_db[k], 20.0)
                      + cp.long_cal_db[k] - out["ref_db"] - 20 * math.log10(42.0))
    out["lm1"] = f1[0] * 15.0 * torch.exp(bounded(ph.raw_long_ratio[k], 0.3) + bounded(cp.raw_lm1[k], 0.3))
    out["lm_alpha"] = 1.0 / (0.15 * torch.exp(bounded(cp.raw_lm_tau[k], 1.0)))
    out["lm_gain"] = torch.pow(10.0, (regw @ cp.lm_gain_db) / 20)
    out["v_share"] = (10 ** ((-30.0 + bounded(cp.raw_long_v, 20.0)) / 20)).reshape(1)
    out["kres_f"] = cp.kr_f0 * torch.exp(regw @ bounded(cp.kr_raw_f, 0.5))
    out["kres_alpha"] = 1.0 / (cp.kr_tau0 * torch.exp(regw @ bounded(cp.kr_raw_tau, 1.0)))
    out["kres_db"] = regw @ cp.kr_db
    out["glide0"] = 1e-3 * torch.tanh(cp.raw_glide[k])
    # interaction tables [8 key knots, 5 factor knots, columns] and the partials' knot weights
    for name in TABLES:
        out["inter_" + name] = ph.inter.table(name)
    out["inter_wn"] = hat_weights(torch.log2(n), 7, 0.0, 6.0)  # [P, 7]
    # the board's ring-up, divided out at each partial (the room's kernel adds it back)
    out["ring"] = (room.ring_gain(fn).rsqrt() if room.ring_on else torch.ones_like(fn))
    # the image per key: gains and delays per bus (vertical, in-plane) and microphone
    g, d = room.bus_image(k[None], cond)
    out["bus_gain"], out["bus_delay"] = g[0], d[0]  # [88, 2, ch]
    # per-strike variation
    out["strike_sd"] = model.strike_sd  # [6, 88]: level_db, log_fc, knock_db, log_decay, decay_tilt, onset_ms
    out["strike_even_sd"] = model.strike_even_sd
    out["strike_partial_sd"] = model.strike_partial_sd  # [2, 88]: partial_decay, after (unused by coupled strings)
    out["strike_clip"] = np.array([STRIKE_CLIP])
    assert STRIKE_DIMS == ("level_db", "log_fc", "knock_db", "log_decay", "decay_tilt", "onset_ms")
    # pedals and dampers
    out["pedal"] = np.array([0.42 + float(bounded(ph.raw_pedal_theta, 0.3)), 0.06 * float(torch.exp(bounded(ph.raw_pedal_width, 1.0))),
                             2.5 * float(torch.exp(bounded(ph.raw_pedal_power, 0.47))), float(ph.damper_delay(cond)[0])])
    return out


@torch.no_grad()
def export_symp(model, c):
    cfg, ph, sy = model.cfg, model.physics, model.symp
    cond = torch.tensor([c])
    allk = torch.arange(N_KEYS)[None]
    with ph.shared_core(cond):
        km = ph.modes(allk, torch.full((1, N_KEYS), 0.6), torch.zeros(1, N_KEYS), cond, phantoms=False)
    keys, S, D = sy.keys, cfg.symp_partials, cfg.symp_decimate
    sr = cfg.sample_rate / D
    freq = km["partial_freq"][0, keys, :S]
    alpha = km["single_alpha"][0, keys, :S]
    kappa = km["single_kappa"][0, keys, :S].clamp(min=0)
    top = min(cfg.symp_max_hz, 0.45 * sr) if cfg.symp_max_hz > 0 else 0.45 * sr
    valid = (freq < top).float()
    return {"symp_keys": keys, "symp_freq": freq, "symp_alpha": alpha, "symp_alpha_damp": km["alpha_damp"][0, keys, :S],
            "symp_gin": sy.log_gain.exp()[keys][:, None] * kappa / sr * valid, "symp_D": np.array([D], np.int32),
            "symp_lowpass": sy.lowpass}


@torch.no_grad()
def export_noise(model):
    cfg, nb = model.cfg, model.noise
    k = torch.arange(N_KEYS)
    out = {"noise_centers": nb.centers}
    out["knock_spec"] = nb._cap(nb.knock[k], cfg.knock_max_hz)
    out["knock_vel"] = nb.knock_vel
    out["thump_spec"] = nb._cap(nb.thump_spec, cfg.thump_max_hz)
    out["thump_reg"], out["thump_vel"] = nb.thump_reg, nb.thump_vel.reshape(1)
    out["prec_spec"] = nb._cap(nb.prec_spec, cfg.precursor_max_hz)
    out["prec_reg"], out["prec_vel"] = nb.prec_reg, nb.prec_vel.reshape(1)
    out["knot_w"] = nb.knot_w  # [88, 3]
    for name, max_hz in (("knock", cfg.knock_max_hz), ("thump", cfg.thump_max_hz), ("precursor", cfg.precursor_max_hz)):
        kb = int((nb.centers <= 2 * max_hz).sum())
        out["kern_" + name] = nb.part_kernels(name)[:, :kb]  # [R or 1, kb, Lk] power envelopes
    taus = nb.taus(k)
    out["release_spec"], out["release_tau"] = nb.release[k], taus["release"]
    out["pedal_spec"], out["pedal_tau"] = nb.pedal, taus["pedal"].reshape(1)[:1]
    # each band's noise as a seamless loop: white noise through the band split's masks, circularly
    g = torch.Generator().manual_seed(77)
    white = torch.randn(NOISE_LOOP, generator=g, dtype=torch.float64)
    masks = nb.band_masks(NOISE_LOOP).double()
    out["noise_loops"] = torch.fft.irfft(torch.fft.rfft(white)[None] * masks, NOISE_LOOP).float()  # [bands, N]
    return out


@torch.no_grad()
def export_room(model, c):
    room = model.room
    cond = torch.tensor([c])
    ir = room(cond)[0]  # [2 buses, ch, L]
    direct = torch.stack([room.direct(room.body[cond], cond, 0), room.direct(room.body_h[cond], cond, 1)], 1)[0]
    floor = room.floor_noise(cond, model.cfg.sample_rate * FLOOR_SECONDS, torch.Generator().manual_seed(5))[0]
    return {"ir": ir, "ir_direct": direct, "floor_loop": floor}


def export_corrector(path):
    from error_correct import GraphicEQ, Net
    from error_predict import BANDS, HOP

    st = torch.load(path, map_location="cpu", weights_only=False)
    assert st.get("causal") and not st.get("lookahead") and not st.get("split"), "the engine runs a causal predictor"
    net = Net(st["ch"], len(st["mean"]), st["width"], True, 0)
    net.load_state_dict(st["state"])
    out = {"corr_mean": np.asarray(st["mean"], np.float32), "corr_hop": np.array([HOP], np.int32),
           "corr_bands": np.array(BANDS, np.float64)}
    for name, t in net.state_dict().items():
        out["corr." + name] = t
    eq = GraphicEQ()
    out["geq_fc"], out["geq_q"], out["geq_binv"] = eq.fc, eq.q, eq.Binv
    out["geq_f"], out["geq_band_of"] = eq.f, eq.band_of.astype(np.int32)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs/physics_revamp/round2/train/best.pt")
    ap.add_argument("--predictor", default="runs/physics_revamp/slap/predictor.pt")
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--out", default="vst/bundle/piano.bin")
    args = ap.parse_args()
    model = load_model(args.model, device="cpu").eval()
    c = year_to_condition(args.year)
    arrays = {"condition": np.array([c], np.int32), "lowest_midi": np.array([LOWEST_MIDI], np.int32),
              "attack_knots": np.array(ATTACK_KNOTS, np.int32)}
    arrays.update(export_physics(model, c))
    arrays.update(export_symp(model, c))
    arrays.update(export_noise(model))
    arrays.update(export_room(model, c))
    if args.predictor:
        arrays.update(export_corrector(args.predictor))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_bundle(args.out, arrays)
    size = os.path.getsize(args.out) / 1e6
    print(f"wrote {args.out}: {len(arrays)} arrays, {size:.1f} MB")


if __name__ == "__main__":
    main()

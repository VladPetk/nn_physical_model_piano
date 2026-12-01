"""The grown synth on music (docs/grown_synth.md, step 3): one filter over a passage from per-key banks and the MIDI.

Each key keeps its own modes (a ``grown_fit.KeyModel``, fitted on that key's isolated strikes). The schedule comes
from the MIDI alone: a burst and a coupled phase at every note-on of the key (scaled by the velocity), activity from
the first note-on to the end of the sound, a damper (an added decay rate) once the key is up and the pedal with it,
and the attack's noise profile of every strike added to the measurement noise. Modes of different keys that lie close
in frequency share a covariance block while both sound (``ftol``).
"""

import numpy as np

from . import grown
from .grown_fit import ATTACK_EDGES, FRAME

SR = grown.SR


def velocity_scale(model, vel, ref=64):
    """The strike's prior power at velocity vel over that at ref (all clusters, weighted by their power)."""
    if model.C0 is None:
        return (vel / ref) ** 2
    tr = {c: float(np.trace(C).real) for c, C in model.C0.items()}
    ga, gb = model._g(vel), model._g(ref)
    return sum(tr[c] * ga[c] for c in tr) / max(sum(tr[c] * gb[c] for c in tr), 1e-300)


def assemble(y, R, t0, notes, ends, models, damp, bw, ftol=3.0, tail=0.6, ref_vel=64, f_scale=None, use_prior=True,
             use_attack=True, sr=SR, gain_cap=0.25):
    """The passage's filter. y: the audio from t0 s of the piece; notes [N, 4] (pitch, onset s, offset s, velocity)
    and ends [N] (when each stops sounding, pedal included) for the whole piece; models {key: KeyModel with priors};
    damp {key: added decay rate 1/s once the key is damped}; bw: the floor bandwidth, lowered where the active modes'
    floor gains would sum to more than gain_cap (many modes tracking widely make the filter diverge: bw at most
    gain_cap * sr / (2 pi modes), i.e. 955 Hz / modes). f_scale {key: factor on the key's frequencies}. Returns (Bank, info): info has the keys, each mode's key, and the notes used."""
    T = len(y)
    NF = T // FRAME + 1
    t1 = t0 + T / sr
    sel = [i for i, ((p, a, b, v), e) in enumerate(zip(notes, ends)) if int(p) in models and a < t1 and e + tail > t0]
    keys = sorted({int(notes[i][0]) for i in sel})
    gi = {k: n for n, k in enumerate(keys)}
    NG = len(keys)
    w = np.zeros((NG, NF))
    cpl = np.zeros((NG, NF), np.uint8)
    act = np.zeros((NG, NF), np.uint8)
    held = np.zeros((NG, NF), np.uint8)
    Rf = np.full(NF, float(R))
    tfr = (np.arange(NF) + 0.5) * FRAME                       # frame centres, samples
    for i in sel:
        p, a, b, v = notes[i]
        key, vel = int(p), int(round(v))
        m = models[key]
        g = gi[key]
        on_s = (a - t0) * sr
        struck = on_s > -0.002 * sr                            # else it sounds into the window: locked at its start
        on_c = max(on_s, 0.0)
        sc = velocity_scale(m, vel, ref_vel)
        w[g] += grown.burst_window(NF, FRAME, [on_c], m.lead_ms, m.len_ms, gains=[sc])
        cpl[g] |= grown.strike_coupling(NF, FRAME, [on_c], float(np.min(m.f)), m.periods, m.lead_ms, m.len_ms,
                                        max_ms=max(m.max_cpl_ms, m.len_ms))
        e_s = (ends[i] - t0) * sr
        a_s = on_c - (m.lead_ms + 1.5) * 1e-3 * sr
        act[g, (tfr >= a_s) & (tfr < e_s + tail * sr)] = 1
        held[g, (tfr >= a_s) & (tfr < e_s)] = 1
        if struck and use_attack and m.attack is not None:
            prof = m.attack_for(vel)
            tm = (tfr - on_s) / sr * 1e3 + 1.0
            j = np.searchsorted(ATTACK_EDGES, tm, side="right") - 1
            ok = (tm >= 0) & (j < len(prof))
            Rf += R * np.where(ok, prof[np.clip(j, 0, len(prof) - 1)], 0.0)
    dmp = (act & (1 - held)).astype(np.float64)
    f, rate, Q, grp, xc, dk, CX = [], [], [], [], [], [], {}
    off = 0
    for key in keys:
        m = models[key]
        s = 1.0 if f_scale is None else float(f_scale.get(key, 1.0))
        f.append(m.f * s)
        rate.append(m.rate)
        Q.append(m.q_for(ref_vel))
        grp.append(np.full(m.K, gi[key]))
        ids = np.unique(m.cluster, return_inverse=True)[1] + off
        xc.append(ids)
        dk.append(np.full(m.K, float(damp.get(key, 0.0))))
        if use_prior and m.C0 is not None:
            cx = m.cx_for(ref_vel)
            for c_local, c_glob in zip(np.unique(m.cluster), np.unique(ids)):
                CX[int(c_glob)] = cx[c_local]
        off = int(ids.max()) + 1
    f, rate, Q, grp, xc, dk = (np.concatenate(v) for v in (f, rate, Q, grp, xc, dk))
    n_act = act.astype(np.float64).T @ np.bincount(grp, minlength=NG).astype(np.float64)       # active modes per frame
    gfl = np.minimum(2 * np.pi * bw / sr, gain_cap / np.maximum(n_act, 1.0))
    bank = grown.Bank(f, rate, Q, grown.floor_q(bw, rate, R), w, R, cluster=xc, grp=grp, dk=dk, dmp=dmp, act=act, cpl=cpl,
                      xc=xc if CX else None, CX=CX if CX else None, Rf=Rf, ftol=ftol, frame=FRAME, gfl=gfl)
    return bank, {"keys": keys, "mode_key": np.array(keys)[grp], "notes": sel, "struck": int(sum(1 for i in sel if (notes[i][1] - t0) > -0.002)),
                  "active_modes": n_act, "floor_hz": gfl * sr / (2 * np.pi)}

"""mm4 in the live form (pianonn/live.py; the brief: scratch/redesign/brief_live.txt): renders, its checks, the listening set samples/live1 and the dump for the C++ engine (vst2/).

    python scripts/live.py render excerpt=2 room=r16 out=x.wav                 # one of the five unseen windows, the MIDI's own note times; room r16 | r1 | r1e | fdn | none
    python scripts/live.py render excerpt=5 prune=30,-70 out=x.wav             # with pruning (thr dB under its band, floor dB)
    python scripts/live.py dump excerpt=2                                      # scratch/live/dump_e2.npz: the events, every row's numbers, the ring, the noises, the room, the outputs
    python scripts/live.py check1 | check4 | checks | prune                    # the brief's checks (their code and outputs in scratch/live/)
    CUDA_VISIBLE_DEVICES=-1 python scratch/live/make_set.py                    # samples/live1 from the renders the checks keep

Arguments: run=mm4/best; seed=0 (the room's tails); times=midi | found (the note times: the MIDI's own, or today's found against the recording)."""
import json
import math
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import spec_maestro as SM  # noqa: E402
import stereo_play as SPS  # noqa: E402
from pianonn import live as L, spec_gen as sg, stereo_play as SP  # noqa: E402

SR = SM.SR
OUT = "scratch/live/"


def excerpt(i):
    return list(SM.excerpts().values())[i - 1][0]


def song(S, m, i, times="midi", **kw):
    w = excerpt(i)
    if times == "found":
        SPS.times(S, m, [w], "mm3/best", lambda *a: None)
    return L.song(S, m, w, off=None if times == "midi" else "found", **kw)


def render(S, m, o, log=print):
    room = o.get("room", "r16")
    lv = L.Live(S, m, room=None if room == "none" else room, seed=int(o.get("seed", 0)), log=log)
    pr = None
    if "prune" in o:
        a, b = (float(v) for v in o["prune"].split(","))
        pr = L.Prune(a, b)
    s = song(S, m, int(o["excerpt"]), o.get("times", "midi"))
    t = time.time()
    y = lv.play(s, np.random.default_rng([0, 17]), prune=pr)
    SPS.done(s, m)
    log(f"   rendered in {time.time() - t:.0f} s; peak {20 * np.log10(np.abs(y).max()):+.1f} dBFS")
    sf.write(o.get("out", "live.wav"), y.T, SR, subtype="PCM_24")


# ---------------------------------------------------------------- the dump for the C++ engine

def dump(S, m, i=2, log=print, path=None):
    """scratch/live/dump_e<i>.npz: excerpt i (the MIDI's own times) as the live form renders it (r16, no pruning), and what an engine needs to be checked against it, every time in s on
    the excerpt's own time line (0 = its start; strikes before it are in, negative), samples at grid.SR:
      ev_*        the events in time order: time, kind (0 note-on, 1 key-up, 2 the damper's landing, 3 pedal message (value), 4 soft pedal at a strike), key, value (velocity / pedal value)
      st_*        each strike: key, MIDI velocity, the mapped velocity its notes are made at, on (MIDI), ham (the model's hammer delay; the strike sounds from on + ham), up, land, press,
                  the soft pedal, the drawn member, its knots: st_kt (flat, s after on + ham), st_info (when each knot's value is fixed), st_k0 [S + 1] each strike's first knot
      row_*       each sounding row (a strike's partial or a body mode): kind, src (strike or S + event), key, mem, mode (partial / body mode), f, rate, a (re, im) [n, 8], tau (the rise's
                  1 - exp(-t / tau) on the envelope; 0: none), on (s), G (re, im) [n, 2] the microphones' gains, dl [n, 2] samples, bus, turn (re, im) [n, 2] the room's path a
                  microphone, kw (power into the room), n0, e0, e1 (first sample, the last of the direct sound and of the room's feed), and its knots: row_lg, row_ph flat (log amplitude, turn
                  of phase at the knots of its strike: st_kt; a body mode: row_kt its own), row_k0 [n + 1]
      ring_*      every ringing string partial heard: f, key, amp [P, nt] (already a grid point late: the amplitude at sample n is straight between grid points floor((n - g0) / 240) and
                  the next), g0, phase (cycles), G (re, im) [P, 2], send_root, bus [2, P], phase_room [2, P]
      noise_*     per key (the pedal's events: -60): var [keys, NB, n10] (the summed variance on a 10 ms grid from the excerpt's start), band gains [keys, 2, NB], delay [keys, 2], feed
                  weight; noise_h [NB, L] the minimum-phase band filters
      room_h      [16, 2, L] the tails (float32); out_*: the parts at the microphones (strikes+body direct, noise, ring, room) and out_y [2, T] the whole times the fixed gain."""
    lv = L.Live(S, m, room="r16", log=log)
    s = song(S, m, i)
    w = s.win
    keep = {}
    t = time.time()
    P = lv.play(s, np.random.default_rng([0, 17]), parts=True, keep=keep)
    log(f"   rendered in {time.time() - t:.0f} s")
    o = {}
    key, vel, on, up, land, soft = w.key, w.vel0, w.on, w.up, w.land, w.q0
    ev = [(float(a), 0, int(k), float(v)) for a, k, v in zip(on, key, vel)] + [(float(a), 1, int(k), 0.0) for a, k in zip(up, key) if np.isfinite(a)]
    ev += [(float(a), 2, int(k), 0.0) for a, k in zip(land, key) if np.isfinite(a)] + [(float(a), 3, -1, float(v)) for a, v in zip(w.pt, w.pv) if a > -100]
    ev += [(float(a), 4, int(k), float(q)) for a, k, q in zip(on, key, soft) if q > 0]
    ev.sort(key=lambda q: (q[0], q[1]))
    E = np.array(ev)
    o.update(ev_t=E[:, 0], ev_kind=E[:, 1].astype(int), ev_key=E[:, 2].astype(int), ev_value=E[:, 3])
    nU = w.nU
    U, info = w.Ut.cpu().numpy(), w.info.cpu().numpy()
    o.update(st_key=w.key, st_vel=w.vel0, st_vmapped=w.vel, st_on=w.on, st_ham=w.ham_s, st_up=w.up, st_land=w.land, st_press=w.press, st_soft=w.q_t.cpu().numpy(),
             st_kt=np.concatenate([U[q, :nU[q]] for q in range(w.S)]), st_info=np.concatenate([info[q, :nU[q]] for q in range(w.S)]),
             st_k0=np.concatenate([[0], np.cumsum(nU)]))
    R = keep["rows"]
    r = R["R"]
    nk = r["nk"]
    o.update({f"row_{k}": r[k] for k in ("kind", "src", "key", "mem", "mode", "f", "rate", "tau", "on")})
    o.update(row_a_re=r["a"].real, row_a_im=r["a"].imag, row_G_re=R["G"].T.real, row_G_im=R["G"].T.imag, row_dl=R["dl"].T, row_bus=np.stack(R["bus"], 1), row_turn_re=np.stack(R["turn"], 1).real,
             row_turn_im=np.stack(R["turn"], 1).imag, row_kw=R["kw"], row_n0=R["n0"], row_e0=R["e0"], row_e1=R["e1"],
             row_lg=np.concatenate([r["lg"][q, :nk[q]] for q in range(len(nk))]), row_ph=np.concatenate([r["ph"][q, :nk[q]] for q in range(len(nk))]),
             row_kt=np.concatenate([r["kt"][q, :nk[q]] for q in range(len(nk))]), row_info=np.concatenate([r["info"][q, :nk[q]] for q in range(len(nk))]), row_k0=np.concatenate([[0], np.cumsum(nk)]))
    g = keep["ring"]
    o.update(ring_f=g["f"], ring_key=g["key"], ring_amp=g["amp"].astype(np.float32), ring_g0=g["g0"], ring_phase=g["phase"], ring_G_re=g["G"].T.real, ring_G_im=g["G"].T.imag,
             ring_send_root=g["send_root"], ring_bus=np.stack(g["bus"]), ring_phase_room=np.stack(g["phase_room"]))
    nz = keep["noise"]["var_10ms"]
    ks = sorted(nz)
    A = lv.mics
    o.update(noise_key=np.array(ks), noise_var=np.stack([nz[k] for k in ks]).astype(np.float32), noise_gain=np.stack([A.band_gains(abs(k)) for k in ks]),
             noise_delay=np.stack([A.delay[:, int(np.clip(abs(k), 21, 108)) - 21] for k in ks]),
             noise_feed=np.array([math.sqrt(float(lv.send[lv.keys.index(k)]) if k in lv.keys else 1.0) for k in ks]), noise_h=lv.Hn.cpu().numpy().astype(np.float32))
    o.update(room_h=lv.H.astype(np.float32), seed=keep["seed"], room_seed=lv.seed, gain=lv.gain, block=L.BLOCK, sr=SR)
    for k, v in P.items():
        o[f"out_{k}"] = v.astype(np.float32)
    o["out_y"] = (lv.gain * (P["strikes"] + P["noise"] + P["ring"] + P["room"])).astype(np.float32)
    SPS.done(s, m)
    path = path or OUT + f"dump_e{i}.npz"
    np.savez_compressed(path, **o)
    log(f"   {path}: {os.path.getsize(path) / 1e6:.0f} MB; {w.S} strikes, {len(nk)} rows, {len(g['f'])} ring partials, {len(ks)} noise keys")
    return path


if __name__ == "__main__":
    cmd, o = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    S, m, z = SPS.load(o.get("run", "mm4/best"))
    if cmd == "render":
        render(S, m, o)
    elif cmd == "dump":
        dump(S, m, int(o.get("excerpt", 2)))
    elif cmd in ("check1", "check4", "checks", "prune"):                                    # the checks' code is kept with their outputs in scratch/live/ (scratch work, the brief's)
        sys.path.insert(0, OUT)
        if cmd == "check1":
            ONLY, TAG = tuple(int(q) - 1 for q in o.get("excerpts", "1,2,3,4,5").split(",")), o.get("tag", "all")
            exec(open(OUT + "check1_job.py").read())
        elif cmd == "check4":
            import check4
            lv = L.Live(S, m, room="r16")
            json.dump(check4.run(S, m, lv, int(o.get("excerpt", 2)) - 1, tuple(float(q) for q in o.get("cuts", "8,15").split(","))), open(OUT + "check4.json", "w"), indent=1)
        elif cmd == "checks":
            import check23
            for i in (int(q) for q in o.get("excerpts", "1,2,3,4,5").split(",")):
                check23.run(S, m, SPS, i)
        else:
            import prune_run
            for i in (int(q) for q in o.get("excerpts", "5,2").split(",")):
                prune_run.run(S, m, i)
    else:
        raise SystemExit(__doc__)

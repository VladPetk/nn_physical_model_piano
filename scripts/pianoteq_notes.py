"""Render isolated Pianoteq notes as a clean reference set for fitting the engine (2026-11-11).

    python scripts/pianoteq_notes.py --out data/pianoteq/steinway_d_dry --workers 8

Hosts the Pianoteq VST2 plugin in DawDreamer, sets a dry recording (the preset's two microphones, reverb, effects,
equaliser and limiter off), and renders every strike of the sets below one at a time. Between strikes the pedals are
lifted and silence is rendered until the output is below ``FLUSH_DB``, so no strike hears the one before (above the last
damper, G6 on the Steinway D, a released string rings on). Pianoteq varies each strike (level within about 1 dB,
onset within ~0.2 ms, the unison's beat phase), so conditions get several takes: the set describes a distribution,
not one waveform.

Rendered at 48 kHz, resampled to 24 kHz (the engine's rate), scaled by ``GAIN`` and written as 24-bit stereo FLAC: one
file per (set, key) with its strikes end to end. ``index.json`` lists every strike (set, key, velocity, take, hold,
pedals, file, start and length in samples, the note-on sample within the strike); ``config.json`` the plugin, its
parameters as rendered and the sets; ``state.bin`` the plugin state (load it with ``--state`` to render the same
preset again). Jobs whose files exist are skipped, so a stopped run resumes.

Sets (hold = key down, tail = recorded after the key is released):
- ``main``: every key at 12 velocities, 3 takes, hold 6 s, tail 2 s.
- ``long``: MIDI 21-72 at 3 velocities, hold 25 s, tail 1 s (the slow decays of bass and tenor).
- ``pedal``: sustain pedal down, every key at 3 velocities, 2 takes, key up after 1 s, 10 s with the pedal down.
- ``soft``: una corda, every key at 3 velocities, 2 takes, hold 4 s, tail 1 s.
- ``release``: every key at 2 velocities, holds of 0.1, 0.3 and 1 s, tail 2 s (the dampers at different stages).
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

PLUGIN = r"C:\Program Files\VSTPlugins\Pianoteq 6 (64-bit).dll"
SR_RENDER, SR_OUT, BLOCK = 48000, 24000, 128
GAIN = 0.5            # -6 dB: single notes peak at -2.5 dBFS at most before it (limiter off)
PRE = 0.1             # s of silence before the note-on
FLUSH_DB = -120.0     # dBFS: silence is rendered between strikes until the output is below this
FLUSH_MAX = 60.0      # s
# parameter indices (Pianoteq 6.7 VST2, as listed by DawDreamer)
P_SUSTAIN, P_SOFT = 6, 7
DRY = {56: 0.0, 65: 0.0, 74: 0.0,  # Eff 1-3 off (delay, two EQs)
       83: 0.0,                     # reverb off
       92: 0.0,                     # limiter off
       195: 0.0}                    # output equaliser off

ALL_KEYS = list(range(21, 109))
SETS = {
    "main": dict(keys=ALL_KEYS, vels=[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 112, 127], takes=3, holds=[6.0], tail=2.0),
    "long": dict(keys=list(range(21, 73)), vels=[30, 70, 112], takes=1, holds=[25.0], tail=1.0),
    "pedal": dict(keys=ALL_KEYS, vels=[30, 70, 112], takes=2, holds=[1.0], tail=10.0, sustain=1.0),
    "soft": dict(keys=ALL_KEYS, vels=[30, 70, 112], takes=2, holds=[4.0], tail=1.0, soft=1.0),
    "release": dict(keys=ALL_KEYS, vels=[40, 90], takes=1, holds=[0.1, 0.3, 1.0], tail=2.0),
}


def make_plugin(state=None):
    import dawdreamer as daw

    eng = daw.RenderEngine(SR_RENDER, BLOCK)
    pt = eng.make_plugin_processor("pt", PLUGIN)
    if state:
        pt.load_state(state)
    for i, v in DRY.items():
        pt.set_parameter(i, v)
    eng.load_graph([(pt, [])])
    return eng, pt


def flush(eng, pt):
    """Lift the pedals and render silence until the output is below FLUSH_DB; returns the seconds rendered."""
    pt.set_parameter(P_SUSTAIN, 0.0)
    pt.set_parameter(P_SOFT, 0.0)
    pt.clear_midi()
    done = 0.0
    while done < FLUSH_MAX:
        eng.render(1.0)
        done += 1.0
        if 20 * np.log10(np.abs(eng.get_audio()[:2]).max() + 1e-30) < FLUSH_DB:
            break
    return done


def strike(eng, pt, key, vel, hold, tail, sustain=0.0, soft=0.0):
    pt.set_parameter(P_SUSTAIN, sustain)
    pt.set_parameter(P_SOFT, soft)
    pt.clear_midi()
    pt.add_midi_note(key, vel, PRE, hold)
    eng.render(PRE + hold + tail)
    x = eng.get_audio()[:2].astype(np.float64)
    y = resample_poly(x, 1, SR_RENDER // SR_OUT, axis=1) * GAIN
    return y.astype(np.float32)


def job_name(name, key):
    return f"{name}_{key:03d}"


def run_job(args):
    out, name, key, state = args
    path = os.path.join(out, "audio", job_name(name, key) + ".flac")
    side = os.path.join(out, "audio", job_name(name, key) + ".json")
    if os.path.exists(path) and os.path.exists(side):
        return name, key, 0.0, "skipped"
    s = SETS[name]
    eng, pt = make_plugin(state)
    flush(eng, pt)
    t0 = time.time()
    rows, chunks, pos, flushes = [], [], 0, []
    for hold in s["holds"]:
        for vel in s["vels"]:
            for take in range(s["takes"]):
                y = strike(eng, pt, key, vel, hold, s["tail"], s.get("sustain", 0.0), s.get("soft", 0.0))
                flushes.append(flush(eng, pt))
                peak = float(20 * np.log10(np.abs(y).max() + 1e-30))
                rows.append(dict(set=name, key=key, vel=vel, take=take, hold=hold, tail=s["tail"],
                                 sustain=s.get("sustain", 0.0), soft=s.get("soft", 0.0),
                                 file="audio/" + job_name(name, key) + ".flac", start=pos, length=y.shape[1],
                                 note_on=int(round(PRE * SR_OUT)), peak_dbfs=round(peak, 2)))
                chunks.append(y)
                pos += y.shape[1]
    audio = np.concatenate(chunks, axis=1).T
    if np.abs(audio).max() >= 1.0:
        raise RuntimeError(f"{name} key {key}: clipped (peak {np.abs(audio).max():.3f})")
    sf.write(path + ".part", audio, SR_OUT, subtype="PCM_24", format="FLAC")
    os.replace(path + ".part", path)
    with open(side, "w") as f:
        json.dump(dict(rows=rows, flush_s=flushes), f)
    return name, key, time.time() - t0, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--keys", nargs="*", type=int, default=None, help="restrict to these keys (a quick check)")
    ap.add_argument("--state", default=None, help="a plugin state saved by DawDreamer (default: the plugin's default preset)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "audio"), exist_ok=True)
    eng, pt = make_plugin(a.state)
    state = os.path.abspath(os.path.join(a.out, "state.bin"))
    pt.save_state(state)
    params = [dict(index=p["index"], name=p["name"], value=pt.get_parameter(p["index"]),
                   text=pt.get_parameter_text(p["index"])) for p in pt.get_parameters_description()]
    raw = open(state, "rb").read().decode("latin-1")
    preset = next((s for s in ("Steinway D Prelude",) if s in raw), None)
    cfg = dict(plugin=PLUGIN, preset_found=preset, sr_render=SR_RENDER, sr=SR_OUT, block=BLOCK, gain=GAIN, pre=PRE,
               flush_db=FLUSH_DB, dry=DRY, sets={k: SETS[k] for k in a.sets}, params=params,
               note="Pianoteq varies every strike; takes of one condition differ (level ~1 dB, onset ~0.2 ms, beat phase)")
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    del eng, pt

    jobs = [(a.out, name, key, state) for name in a.sets for key in SETS[name]["keys"] if a.keys is None or key in a.keys]
    jobs.sort(key=lambda j: -(len(SETS[j[1]]["vels"]) * SETS[j[1]]["takes"] * sum(h + SETS[j[1]]["tail"] for h in SETS[j[1]]["holds"])))
    print(f"{len(jobs)} jobs on {a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for k, (name, key, dt, status) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{k}/{len(jobs)}] {name} key {key}: {status} {dt:.0f} s (elapsed {time.time() - t0:.0f} s)", flush=True)

    rows, flushes = [], []
    for _, name, key, _ in jobs:
        with open(os.path.join(a.out, "audio", job_name(name, key) + ".json")) as f:
            d = json.load(f)
        rows += d["rows"]
        flushes += d["flush_s"]
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(rows, f)
    secs = sum(r["length"] for r in rows) / SR_OUT
    print(f"{len(rows)} strikes, {secs / 3600:.2f} h of audio; flush median {np.median(flushes):.0f} s, max {max(flushes):.0f} s; "
          f"peak {max(r['peak_dbfs'] for r in rows):.1f} dBFS; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())

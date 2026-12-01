"""Grown synth, step 4c (docs/grown_synth.md 11): is a real note a few decaying modes per partial? CPU only.

    python scripts/grown_step4c.py

MAESTRO 2018's mined notes that are truly alone (no other note held at the note-on, the last sound damped at least
``--quiet`` s before, no new strike for ``--dur`` s), left channel, each whitened by a monic filter fitted to its
piece's noise before the first note. Per note and per partial of the key's mined table (to ``--fmax``): the band's
complex baseband from 60 ms after the note-on, and damped modes fitted to that one strike (ESPRIT, 1 to
``--max_modes``; one more mode has to lower the residual by 1 dB). This is an oracle: the modes are the note's own,
found with hindsight, and the fit is scored on the data it was fitted to. Readings per note: how much of the note's
power lies within 12 Hz of a table partial; and inside the partials' bands, what the modes leave, against the
band's noise. The same procedure runs on Pianoteq's notes of the same keys at the nearest velocities, cut to the
same length, with white noise set so that each note stands as far over its floor as its MAESTRO twin does.
``--reverb RT60 DRR`` puts those twins through a stand-in room first (a known change pushed through the reading).
"""
import argparse
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import soundfile as sf
from scipy.signal import lfilter

from pianonn import grown, grown_fit as gf
from pianonn.bench import effective_ends
from pianonn.music_analysis import key_partials

import grown_step2 as s2
import grown_step4 as s4

SR = grown.SR
ROOT = "data/maestro24k"
PRE = 0.15


def maestro_notes(dur, quiet, stereo=False):
    """stereo: the right channel too, whitened by its own filter (y2, R2)."""
    m = json.load(open("runs/measurements/mined_2018.json"))
    idx = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "index.json")))}
    cache, out = {}, []
    for d in m["notes"]:
        p = d["piece"]
        if p not in cache:
            z = np.load(os.path.join(ROOT, idx[p]["midi"]))
            notes = z["notes"]
            first = float(notes[:, 1].min())
            nz = sf.read(os.path.join(ROOT, idx[p]["audio"]), start=int(0.1 * SR), frames=max(int((first - 0.2) * SR), 0), dtype="float64", always_2d=True)[0]
            nz, nz2 = nz[:, 0], nz[:, 1]
            A = s4.whitener(nz) if len(nz) >= int(0.4 * SR) else None
            A2 = s4.whitener(nz2) if stereo and A is not None else None
            cache[p] = (notes, effective_ends(notes, z["sustain_t"], z["sustain_v"]), A, None if A is None else float(np.var(lfilter(A, [1.0], nz)[32:])),
                        z["sustain_t"], z["sustain_v"], A2, None if A2 is None else float(np.var(lfilter(A2, [1.0], nz2)[32:])))
        notes, ends, A, R, st, sv, A2, R2 = cache[p]
        if A is None:
            continue
        on = notes[:, 1]
        i = int(np.argmin(np.abs(on - d["onset"]) + 1e3 * (notes[:, 0] != d["pitch"])))
        nxt = np.min(on[on > d["onset"] + 1e-6]) - d["onset"] if np.any(on > d["onset"] + 1e-6) else 99.0
        before = on < d["onset"] - 1e-6
        held = int(np.sum(before & (ends > d["onset"])))
        gap = d["onset"] - (float(np.max(ends[before])) if before.any() else -99.0)
        if held or gap < quiet or min(ends[i] - on[i], nxt) < dur:
            continue
        x = sf.read(os.path.join(ROOT, idx[p]["audio"]), start=int((d["onset"] - PRE) * SR), frames=int((PRE + dur) * SR), dtype="float64", always_2d=True)[0]
        x, x2 = x[:, 0], x[:, 1]
        k0 = int(np.searchsorted(st, d["onset"], side="right")) - 1
        in_win = (st > d["onset"]) & (st < d["onset"] + dur)
        ped = max(float(sv[k0]) if k0 >= 0 else 0.0, float(sv[in_win].max()) if in_win.any() else 0.0)     # the pedal's highest value while it sounds
        out.append({"key": int(d["pitch"]), "vel": int(notes[i, 3]), "y": lfilter(A, [1.0], x), "R": R, "piece": p, "pedal": ped, "A": A,
                    "onset": float(d["onset"])})
        if stereo:
            out[-1].update({"y2": lfilter(A2, [1.0], x2), "R2": R2})
    return out


def room(rt60, drr_db, seed=0):
    """A stand-in room: the direct sound plus decaying white noise from 5 ms on (RT60 rt60 s), the two at the energy
    ratio drr_db."""
    n = int(1.5 * rt60 * SR)
    h = np.random.default_rng(seed).normal(size=n) * np.exp(-6.908 * np.arange(n) / (rt60 * SR))
    h[:int(0.005 * SR)] = 0.0
    h *= 10 ** (-drr_db / 20) / np.sqrt(np.sum(h ** 2))
    h[0] = 1.0
    return h


def pianoteq_twin(note, dur, reverb=None, take=0, change=None, stereo=False):
    """Pianoteq's note of the same key at the nearest velocity, as far over a white floor as the MAESTRO note is over
    its own. change: a known change put on the clean note first (step 4d). stereo: the second microphone too (y2, R2),
    through a room of its own (the same direct sound, another tail)."""
    idx = [d for d in json.load(open(os.path.join(s2.ROOT, "index.json"))) if d["key"] == note["key"] and d["set"] == "main" and d["take"] == take]
    d = min(idx, key=lambda d: abs(d["vel"] - note["vel"]))
    s0 = d["start"] + d["note_on"] - int(PRE * SR)                       # a lead longer than the file has is filled with silence
    xs = sf.read(os.path.join(s2.ROOT, d["file"]), start=max(s0, 0), frames=int((PRE + dur) * SR) + min(s0, 0), dtype="float64", always_2d=True)[0]
    x, x2 = (np.concatenate([np.zeros(-min(s0, 0)), xs[:, c]]) for c in (0, 1))
    if change is not None:
        x, x2 = change(x), change(x2)
    if reverb is not None:
        from scipy.signal import fftconvolve
        x = fftconvolve(x, room(*reverb), mode="full")[:len(x)]
        x2 = fftconvolve(x2, room(*reverb, seed=1), mode="full")[:len(x2)]
    on = int(PRE * SR)
    lvl = lambda v: np.mean(v[on + int(0.1 * SR):] ** 2)
    R = lvl(x) / max(lvl(note["y"]) / note["R"] - 1.0, 1e-3)              # the same level over the floor
    seed = [9, note["key"], d["vel"]] + ([take] if take else [])
    out = {"key": note["key"], "vel": d["vel"], "take": take, "y": x + np.random.default_rng(seed).normal(0, np.sqrt(R), len(x)), "R": R}
    if stereo:
        R2 = lvl(x2) / max(lvl(note["y2"]) / note["R2"] - 1.0, 1e-3)
        out.update({"y2": x2 + np.random.default_rng(seed + [77]).normal(0, np.sqrt(R2), len(x2)), "R2": R2})
    return out


def analyse(note, P, fmax, max_modes, t0=0.06):
    y, R = note["y"], note["R"]
    n, on = len(y), int(PRE * SR)
    f_tab = P[note["key"]]
    f_tab = f_tab[f_tab < fmax]
    X = np.fft.fft(y)
    # (a) the share of the power after 0.1 s within 12 Hz of a table partial, and the note's level over the floor
    seg = y[on + int(0.1 * SR):]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    fr = np.fft.rfftfreq(len(seg), 1 / SR)
    near = np.min(np.abs(fr[:, None] - f_tab[None, :]), 1) < 12.0
    ex = np.maximum(S - R * np.sum(np.hanning(len(seg)) ** 2), 0.0)       # over the floor's expectation
    out = {"level_db": float(10 * np.log10(np.mean(seg ** 2) / R)), "share_near": float(ex[near].sum() / max(ex.sum(), 1e-30)),
           "cover": float(near.mean())}
    # (b) inside each partial's band: what 1..max_modes modes of the note's own leave
    tot, noise, res = 0.0, 0.0, np.zeros(max_modes)
    used = 0
    for i, fc in enumerate(f_tab):
        gap = np.min(np.abs(np.delete(f_tab, i) - fc)) if len(f_tab) > 1 else 100.0
        half = min(25.0, 0.45 * gap)
        z, fs, f_c = gf._baseband(X, n, fc, half, on / SR + t0, n / SR - 0.02)
        N = len(z)
        pw = float(np.sum(np.abs(z) ** 2))
        df = SR / n
        kk = np.arange(-int(round(half / df)), int(round(half / df)))
        npw = 4.0 * R * np.sum(np.exp(-0.5 * (kk * df / (half * 0.25)) ** 2) ** 2) / n * N       # the band's noise, summed like pw
        if pw < 10.0 * npw:                                               # the partial has to stand 10 dB over its band's noise
            continue
        used += 1
        L = N // 3
        H = np.lib.stride_tricks.sliding_window_view(z, L)
        w, U = np.linalg.eigh(H @ H.conj().T)
        U = U[:, ::-1]
        best = pw
        for M in range(1, max_modes + 1):
            lam = np.linalg.eigvals(np.linalg.lstsq(U[:-1, :M], U[1:, :M], rcond=None)[0])
            off = np.angle(lam) * fs / (2 * np.pi)
            rate = np.clip(-np.log(np.abs(lam) + 1e-300) * fs, 0.05, 80.0)
            V = np.exp(np.outer(np.arange(N), (-rate + 2j * np.pi * off) / fs))
            r = float(np.sum(np.abs(z - V @ np.linalg.lstsq(V, z, rcond=None)[0]) ** 2))
            best = min(best, r)                                           # more modes never count as worse
            res[M - 1] += best
        tot += pw
        noise += npw
    if used == 0:
        return None
    out.update({"partials": used, "res_db": (10 * np.log10(res / tot)).tolist(), "noise_db": float(10 * np.log10(noise / tot))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=float, default=1.0)
    ap.add_argument("--quiet", type=float, default=0.5)
    ap.add_argument("--fmax", type=float, default=8000.0)
    ap.add_argument("--max_modes", type=int, default=4)
    ap.add_argument("--reverb", type=float, nargs=2, default=None, metavar=("RT60", "DRR_DB"),
                    help="put Pianoteq's twins through a stand-in room: decaying noise of this RT60 (s) at this direct-to-reverberant ratio (dB)")
    ap.add_argument("--out", default="runs/grown/step4c")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = f"dur{a.dur:g}" + ("" if a.reverb is None else f"_rt{a.reverb[0]:g}_drr{a.reverb[1]:g}")
    fh = open(os.path.join(a.out, f"log_{tag}.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    Pm = key_partials(json.load(open("runs/measurements/mined_2018.json")), fmax=a.fmax)
    Pp = key_partials(json.load(open("runs/pianoteq/measure/mined.json")), fmax=a.fmax)
    notes = [n for n in maestro_notes(a.dur, a.quiet) if n["key"] in Pm and n["key"] in Pp]
    if a.reverb is not None:
        log(f"Pianoteq's twins through a stand-in room: RT60 {a.reverb[0]:g} s, direct-to-reverberant {a.reverb[1]:g} dB")
    log(f"MAESTRO 2018: {len(notes)} notes alone for {a.dur:g} s (nothing held, {a.quiet:g} s of quiet before) on {len({n['key'] for n in notes})} keys, "
        f"{len({n['piece'] for n in notes})} pieces; modes of each note's own, 1 to {a.max_modes} per partial, from 60 ms after the note-on")
    rows = {"maestro": [], "pianoteq": []}
    for nt in notes:
        rm = analyse(nt, Pm, a.fmax, a.max_modes)
        rp = analyse(pianoteq_twin(nt, a.dur, a.reverb), Pp, a.fmax, a.max_modes)
        if rm is None or rp is None:
            continue
        rm["pedal"] = rp["pedal"] = nt["pedal"]
        rows["maestro"].append(rm)
        rows["pianoteq"].append(rp)
        log(f"   key {nt['key']:3d} vel {nt['vel']:3d}: " + " | ".join(
            f"{name} {r['level_db']:5.1f} dB over the floor, {100 * r['share_near']:3.0f} % of the excess within 12 Hz of a partial, {r['partials']:2d} partials: "
            f"left by 1-{a.max_modes} modes " + " ".join(f"{x:6.1f}" for x in r["res_db"]) + f" dB (noise {r['noise_db']:6.1f})" for name, r in (("MAESTRO", rm), ("Pianoteq", rp))))
    for name, rs in rows.items():
        log(f"{name:8s} medians over {len(rs)} notes: level {np.median([r['level_db'] for r in rs]):.1f} dB over the floor; within 12 Hz of a partial "
            f"{100 * np.median([r['share_near'] for r in rs]):.0f} % of the excess (those bins are {100 * np.median([r['cover'] for r in rs]):.0f} % of the band); "
            f"inside the partials' bands, left by 1-{a.max_modes} modes: " + " ".join(f"{np.median([r['res_db'][k] for r in rs]):.1f}" for k in range(a.max_modes))
            + f" dB re the bands' power; the bands' noise {np.median([r['noise_db'] for r in rs]):.1f} dB; left over the noise with {a.max_modes} modes: "
            f"{np.median([r['res_db'][-1] - r['noise_db'] for r in rs]):+.1f} dB")
    for lab, sel in (("the pedal up throughout (under 20)", lambda r: r["pedal"] < 20), ("the pedal down at some point (64 or more)", lambda r: r["pedal"] >= 64)):
        for name, rs in rows.items():
            rs = [r for r in rs if sel(r)]
            if rs:
                log(f"{name:8s} {lab}, {len(rs)} notes: left by 1-{a.max_modes} modes " + " ".join(f"{np.median([r['res_db'][k] for r in rs]):.1f}" for k in range(a.max_modes))
                    + f" dB; the bands' noise {np.median([r['noise_db'] for r in rs]):.1f} dB")
    json.dump(rows, open(os.path.join(a.out, f"results_{tag}.json"), "w"))


if __name__ == "__main__":
    main()

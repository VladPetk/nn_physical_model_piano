"""Item 1 of the fix-up (2026-12-09, the reviewer's task): a test set where the model is exactly true.

Audio drawn from the model itself (pianonn/spec_model.py render_gpu): 30 single notes x 3 draws (keys 21-108 step 9,
velocities 30/70/112, as stage 1's subsets) and one 20 s passage of real MIDI (Pianoteq's 2018 render's MIDI,
Chamber2 AUDIO_09 --1 at 30-50 s, stage 1's pinning passage) x 3 draws through rung D's response (left, its first
30 ms at unit energy, as stage 1's passage check). Each strike's time in a draw is moved by N(0, 5 ms); the expected
level is at the MIDI's times, smeared by 5 ms (the coarse look's windows at least the smear's FWHM). The floor, white
noise at -54 or -90 dBFS, is part of the draw and of the model. Set B's looks (quarter-tone + ERB + coarse).

    python scripts/spec_f1.py build      # draws the set: runs/spec_loss/f1_testset/set.npz
    python scripts/spec_f1.py check      # recording / expected level by region and octave
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.signal import oaconvolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402

OUT = "runs/spec_loss/f1_testset"
PRE = 2400
T_NOTE = PRE + 3 * SR
T_PASS = 20 * SR
SD = 0.005
FLOORS = (-54.0, -90.0)
NOTES = [(k, v) for k in range(21, 109, 9) for v in (30, 70, 112)]
PIECE = "MIDI-Unprocessed_Chamber2_MID--AUDIO_09_R3_2018_wav--1"
P_T0 = 30.0
LOOKS = ("quarter", "erb", "coarse")
REGIONS = ("0-40 ms", "40-600 ms", ">600 ms", "before the first strike", "floor only")


def dev_():
    d = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    return d


def path():
    h = np.load("runs/two_stage/rungD/response.npy").astype(np.float64)[0]
    return h / math.sqrt(np.sum(h[:int(0.030 * SR)] ** 2))


def passage_strikes():
    z = dict(np.load(os.path.join("data/pianoteq/steinway_d_dry_music/midi", PIECE + ".npz")))
    S = sm.Strikes.from_midi(z, P_T0, P_T0 + 20.0)
    keep = S.on >= 0
    return sm.Strikes(S.key[keep], S.vel[keep], S.on[keep], S.end[keep], S.soft[keep])


def moved(S, rng):
    """Every strike moved by N(0, SD^2) as one piece: its onset, its key-up and its 90 dB cut together (end counts from
    the onset), the clip's ends fixed (the reviewer's definition of 2026-12-09; before it the key-up stayed fixed)."""
    x = rng.standard_normal(len(S))
    while np.any(np.abs(x) > 4):                       # the scatter is a Gaussian cut off at 4 sd: a move beyond is drawn again
        bad = np.abs(x) > 4
        x[bad] = rng.standard_normal(int(bad.sum()))
    d = np.round(x * SD * SR).astype(np.int64)
    return sm.Strikes(S.key, S.vel, S.on + d, S.end, S.soft), d


def cmd_build(a):
    dev = dev_()
    os.makedirs(OUT, exist_ok=True)
    log = C.logger(os.path.join(OUT, "log.txt"))
    log(f"== item 1, build ({time.strftime('%Y-%m-%d %H:%M')}): {len(NOTES)} notes x 3 draws ({T_NOTE / SR:.1f} s each, the note-on at "
        f"{PRE / SR:.1f} s), the passage {PIECE[-30:]} {P_T0:.0f}-{P_T0 + 20:.0f} s x 3 draws through rung D's response; every strike's "
        f"time moved by N(0, {SD * 1e3:.0f} ms) cut at 4 sd per draw, the whole strike as one piece (onset, key-up, 90 dB cut; redrawn 2026-12-09, the old set kept as set_v1_keyup_fixed.npz); floors {FLOORS} dBFS (the same draw, its own noise per floor) ==")
    notes_y, notes_d = [], []
    for ni, (k, v) in enumerate(NOTES):
        P = sm.Params([k], dev)
        S0 = sm.Strikes([k], [v], [PRE])
        for r in range(3):
            rng = np.random.default_rng([k, v, r, 2026])
            S, d = moved(S0, rng)
            y = sm.render_gpu(P, S, T_NOTE, rng, 0.0, dev)
            notes_y.append([C.add_floor(y, f, [k, v, r, int(-f)]).astype(np.float32) for f in FLOORS])
            notes_d.append(int(d[0]))
    S0 = passage_strikes()
    P = sm.Params(sorted(set(S0.key.tolist())), dev)
    h = path()
    pass_y, pass_d = [], []
    for r in range(3):
        rng = np.random.default_rng([r, 2027])
        S, d = moved(S0, rng)
        y = oaconvolve(sm.render_gpu(P, S, T_PASS, rng, 0.0, dev), h)[:T_PASS]
        pass_y.append([C.add_floor(y, f, [r, 77, int(-f)]).astype(np.float32) for f in FLOORS])
        pass_d.append(d)
    np.savez(os.path.join(OUT, "set.npz"), notes=np.array(NOTES), notes_y=np.array(notes_y), notes_delta=np.array(notes_d),
             notes_on=np.full(len(NOTES), PRE), notes_end=np.full(len(NOTES), 1 << 40), notes_soft=np.zeros(len(NOTES)),
             pass_y=np.array(pass_y), pass_delta=np.array(pass_d), pass_key=S0.key, pass_vel=S0.vel, pass_on=S0.on, pass_end=S0.end,
             pass_soft=S0.soft, floors=np.array(FLOORS), sd=SD, pre=PRE)
    nd = np.array(notes_d) / SR * 1e3
    log(f"   saved {OUT}/set.npz: notes {len(NOTES) * 3} clips, time moves mean {nd.mean():+.2f} ms sd {nd.std():.2f}; the passage "
        f"{len(S0)} strikes, {len(set(S0.key.tolist()))} keys; onsets within 10 ms of another: {int(np.sum(np.diff(np.sort(S0.on)) < 0.010 * SR))}")


def inner(E, li, T):
    """Per cell (cell_meta's order): True when the cell's centre is at least one full window of its filter plus 4 sd of the
    smear (20 ms) from both ends of the clip (the reviewer's decision of 2026-12-09, second: a fixed cut spreads over a
    filter's whole window; the first was half a window plus 3 sd)."""
    l = E.looks[li]
    out = []
    for g in l.groups:
        nc = E.n // g["hop"]
        t = np.arange(nc) * g["hop"] / SR
        for w in l.win[g["ix"]]:
            out.append((t - w >= 4 * SD) & (t + w <= T / SR - 4 * SD))
    return np.concatenate(out)


def l_name(looks, li):
    return looks[li].name


def regions(sc, li, onsets_s, Enf, fl):
    """Per cell: index into REGIONS."""
    t = sc.meta[li][1]
    on = np.sort(np.asarray(onsets_s, float))
    j = np.searchsorted(on, t, side="right") - 1
    dt = np.where(j >= 0, t - on[np.clip(j, 0, None)], -1.0)
    r = np.where(j < 0, 3, np.where(dt < 0.040, 0, np.where(dt < 0.600, 1, 2)))
    return np.where(Enf < 0.01 * fl, 4, r)


def cmd_check(a):
    dev = dev_()
    log = C.logger(os.path.join(OUT, "log.txt"))
    z = np.load(os.path.join(OUT, "set.npz"))
    looks = [sl.Look(n, smear_sd=SD) for n in LOOKS]
    log(f"== item 1, check ({time.strftime('%Y-%m-%d %H:%M')}): per region and octave, the mean over cells of recording / expected level; "
        f"its standard error from independent units (notes: the 90 clips; the passage: 3 draws x 10 blocks of 2 s); z = (mean - 1) / se; "
        f"pass: no |z| over 3 ==")
    log("   expectation (written before the run; the set redrawn with the whole strike moved and the scatter cut at 4 sd; the expected "
        "level with the smear per strike as a sum in time, the clip's cut fixed, every frame's margin the longest filter reach; cells within "
        "a window + 4 sd of the clip's ends left out): every judged bin within 3 se of 1 at both floors, the passage included; the bins "
        "'before the first strike' reported, not judged; 'later than 600 ms' on the passage with under 10 units not testable")
    Enf_pass = None
    for fi, fl_db in enumerate(FLOORS):
        s2 = 10 ** (fl_db / 10)
        # the notes: one unit per clip
        E = sl.Engine(looks, T_NOTE, dev)
        sc = C.Scorer(E)
        flv = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(s2)).items()}
        inn = {li: inner(E, li, T_NOTE) for li in range(len(looks))}
        if fi == 0:
            log("   cells kept on the 3.1 s clips (the ends' rule): " + ", ".join(f"{l.name} {int((inn[li] & sc.meta[li][3]).sum())} of "
                f"{int(sc.meta[li][3].sum())} ({100 * (1 - (inn[li] & sc.meta[li][3]).sum() / sc.meta[li][3].sum()):.1f} % removed)" for li, l in enumerate(looks)))
        acc = {}
        before = []           # (li, region, octave) -> list of per-unit (sum ratio, n)
        for ni, (k, v) in enumerate(z["notes"]):
            P = sm.Params([int(k)], dev)
            with torch.no_grad():
                Sn = sm.Strikes([int(k)], [int(v)], [int(z["notes_on"][ni])], [int(z["notes_end"][ni])], [float(z["notes_soft"][ni])])
                Enf = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, Sn, None, smear=SD)).items()}
            for r in range(3):
                A = {li: x.cpu().numpy() for li, x in sc.flat(E.audio(z["notes_y"][ni * 3 + r, fi].astype(np.float64))).items()}
                for li in A:
                    vld = sc.meta[li][3] & inn[li]
                    rg = regions(sc, li, [PRE / SR], Enf[li], flv[li])
                    mb = vld & (rg == 3)
                    if mb.sum():
                        before.append((float((A[li][mb] / (Enf[li][mb] + flv[li][mb])).mean()), l_name(looks, li), int(k), int(v), r,
                                       int(z["notes_delta"][ni * 3 + r])))
                    ratio = A[li] / (Enf[li] + flv[li])
                    for g in range(len(REGIONS)):
                        for o in range(8):
                            m = vld & (rg == g) & (sc.oct[li] == o)
                            if m.sum():
                                acc.setdefault(("notes", li, g, o), []).append((ratio[m].sum(), m.sum()))
        # the passage: units = draw x 2 s block
        E = sl.Engine(looks, T_PASS, dev)
        sc = C.Scorer(E)
        flv = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(s2)).items()}
        innp = {li: inner(E, li, T_PASS) for li in range(len(looks))}
        if fi == 0:
            log("   cells kept on the 20 s passage: " + ", ".join(f"{l.name} {100 * (1 - (innp[li] & sc.meta[li][3]).sum() / sc.meta[li][3].sum()):.1f} % removed" for li, l in enumerate(looks)))
        S0 = sm.Strikes(z["pass_key"], z["pass_vel"], z["pass_on"], z["pass_end"], z["pass_soft"])
        P = sm.Params(sorted(set(S0.key.tolist())), dev)
        if Enf_pass is None:          # the same for both floors (the floor is added below)
            t_ = time.perf_counter()
            with torch.no_grad():
                Enf_pass = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S0, None, smear=SD, path=torch.as_tensor(path(), device=dev))).items()}
            log(f"   the passage's expected level through the path: {time.perf_counter() - t_:.0f} s; negative cells: "
                f"{sum(int((v < 0).sum()) for v in Enf_pass.values())}")
        Enf = Enf_pass
        for r in range(3):
            A = {li: x.cpu().numpy() for li, x in sc.flat(E.audio(z["pass_y"][r, fi].astype(np.float64))).items()}
            for li in A:
                vld = sc.meta[li][3] & innp[li]
                rg = regions(sc, li, S0.on / SR, Enf[li], flv[li])
                blk = np.clip((sc.meta[li][1] // 2.0).astype(int), 0, 9)
                ratio = A[li] / (Enf[li] + flv[li])
                for g in range(len(REGIONS)):
                    for o in range(8):
                        for b in range(10):
                            m = vld & (rg == g) & (sc.oct[li] == o) & (blk == b)
                            if m.sum():
                                acc.setdefault(("passage", li, g, o), []).append((ratio[m].sum(), m.sum()))
        log(f"   ---- floor {fl_db:g} dBFS ----")
        worst = []
        for what in ("notes", "passage"):
            for li, l in enumerate(looks):
                for g, gn in enumerate(REGIONS):
                    row = []
                    for o in range(8):
                        u = acc.get((what, li, g, o))
                        if not u or len(u) < 3:
                            row.append(f"{sl.OCT_NAMES[o]}:-")
                            continue
                        s_, n_ = np.array(u, float).T
                        mean = s_.sum() / n_.sum()
                        per = s_ / n_
                        w = n_ / n_.sum()
                        se = math.sqrt(np.sum(w ** 2 * (per - mean) ** 2) * len(u) / max(len(u) - 1, 1))
                        zz = (mean - 1) / se if se > 0 else 0.0
                        worst.append((abs(zz), what, l.name, gn, sl.OCT_NAMES[o], mean, se, len(u), int(n_.sum())))
                        row.append(f"{sl.OCT_NAMES[o]}:{mean:.3f}({zz:+.1f})")
                    log(f"      {what:7s} {l.name:7s} {gn:<24s} " + " ".join(row))
        before.sort(reverse=True)
        log("   the notes' 'before the first strike' cells, the clips with the highest mean ratio there (ratio, look, key, velocity, draw, "
            "the draw's time move in samples at 24 kHz): " + "; ".join(f"{b[0]:.1f} {b[1]} k{b[2]} v{b[3]} d{b[4]} {b[5]:+d}" for b in before[:4]))
        worst.sort(reverse=True)
        fmt = lambda w: f"{w[1]} {w[2]} {w[3]} {w[4]} ratio {w[5]:.3f} se {w[6]:.3f} z {w[0]:.1f} ({w[7]} units, {w[8]} cells)"
        unjudged = [w for w in worst if w[3] == "before the first strike"]
        untest = [w for w in worst if w[1] == "passage" and w[3] == ">600 ms" and w[7] < 10]
        judged = [w for w in worst if w not in unjudged and w not in untest]
        nbad = sum(1 for w in judged if w[0] > 3)
        log(f"   floor {fl_db:g}: {len(judged)} judged region-octave bins, |z| over 3 in {nbad}; the largest: " + "; ".join(fmt(w) for w in judged[:6]))
        log(f"   floor {fl_db:g}, not judged ('before the first strike', {len(unjudged)} bins), the largest: " + "; ".join(fmt(w) for w in unjudged[:3]))
        log(f"   floor {fl_db:g}, not testable (the passage later than 600 ms with under 10 units): {len(untest)} bins" +
            (": " + "; ".join(fmt(w) for w in untest) if untest else ""))


def cmd_addfields(a):
    """Adds to set.npz the strike fields the first build left out (the soft values; the notes' times, ends, soft), from the
    same strike list the draws were rendered from (passage_strikes() is deterministic); the draws are not re-rendered."""
    log = C.logger(os.path.join(OUT, "log.txt"))
    z = dict(np.load(os.path.join(OUT, "set.npz")))
    S0 = passage_strikes()
    same = all(np.array_equal(z[f"pass_{n}"], getattr(S0, n)) for n in ("key", "vel", "on", "end"))
    assert same
    z["pass_soft"] = S0.soft
    z["notes_on"] = np.full(len(NOTES), PRE)
    z["notes_end"] = np.full(len(NOTES), 1 << 40)
    z["notes_soft"] = np.zeros(len(NOTES))
    np.savez(os.path.join(OUT, "set.npz"), **z)
    log(f"== item 1, fix 1 ({time.strftime('%Y-%m-%d %H:%M')}): set.npz gains every strike field (the passage's soft values: mean "
        f"{S0.soft.mean():.2f}, down on {int((S0.soft > 0).sum())} of {len(S0)} strikes; the notes' times, ends, soft 0), taken from the "
        f"same strike list the draws were rendered from (key, velocity, time and end checked identical); the draws were NOT re-rendered; "
        f"the check now builds its strikes only from set.npz ==")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    a = ap.parse_args()
    {"build": cmd_build, "check": cmd_check, "addfields": cmd_addfields}[a.cmd](a)


if __name__ == "__main__":
    main()

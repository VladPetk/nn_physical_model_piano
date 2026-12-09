"""Stage 3 of the spectral-loss brief (2026-12-09): the owner's verdicts, run once. Runs in runs/spec_loss/s3_<step>/.

Scoring one audio file against another (the brief's item 8): the recording plays the recording's role, the other file
the model's; the other file's level is one draw, so it is first averaged over neighbouring cells in time (a Gaussian of
sd `avg` cells along each filter's row). `calibrate` picks the least averaging at which this form agrees with the model
form on a from-MIDI player (Pianoteq's pieces, scripts/spec_s2.py's windows): the take scored against a draw of the
model, smoothed, against the take scored against the model's expected level. Both channels are scored and summed;
a level of -130 dBFS white noise is added to both sides so no cell is exactly zero (decision).

    python scripts/spec_s3.py calibrate --set "..."
    python scripts/spec_s3.py verdicts --set "..." --avg N
"""
import argparse
import math
import os
import re
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402
import spec_s2 as S2  # noqa: E402

OUT = "runs/spec_loss"
EPS_DB = -130.0
LADDER = (0, 1, 2, 3, 4, 6, 8, 12, 16)


def smooth_levels(E, lv, sd):
    """Per group levels [.., nf, ncell] smoothed along time by sd cells; flat."""
    out = {}
    for li, groups in lv.items():
        out[li] = sl.Engine.flat([sl.gauss_smooth(g, sd) if sd >= 0.25 else g for g in groups])
    return out


def file_levels(E, y):
    """{li: [groups]} per channel for a [T, C] array."""
    return [E.audio(y[:, c]) for c in range(y.shape[1])]


def score_pair(E, sc, rec, oth, sd, eps):
    """Sum over channels and looks: IS(recording | the other file smoothed); and per cell (channel 0 + 1) per look."""
    tot = 0.0
    cells = None
    for c in range(len(rec)):
        Y = {li: v + eps[li] for li, v in sc.flat(rec[c]).items()}
        M = {li: v + eps[li] for li, v in smooth_levels(E, oth[c], sd).items()}
        d = sc.cells(Y, M)
        tot += sum(float(x.sum()) for x in d.values())
        cells = d if cells is None else {li: cells[li] + d[li] for li in d}
    return tot, cells


def cmd_calibrate(a):
    dev = S2.dev_()
    out = os.path.join(OUT, a.tag or "s3_calibrate")
    log = C.logger(os.path.join(out, "log.txt"))
    names = C.SETS[a.set]
    looks = [sl.Look(n) for n in names]
    wins = S2.pick_windows(a.nwin, a.dur, a.seed)
    log(f"== item 8: the averaging that makes file-against-file agree with the model form ({time.strftime('%Y-%m-%d %H:%M')}); set {a.set}; "
        f"floor {a.floor:g}; {len(wins)} Pianoteq windows of {a.dur:.0f} s; per window: the take against the model's expected level, and the "
        f"take against a draw of the model (the from-MIDI player, its floor added) averaged over sd cells in time; also the difference the start "
        f"-6 dB makes in each form ==")
    rows = []
    for (pid, t0) in wins:
        W = S2.Window(pid, t0, a.dur, looks, dev, a.floor)
        keys = sorted(set(W.S.key.tolist()))
        P = sm.Params(keys, dev)
        Q = P.copy()
        for k in keys:
            Q.att[k][:] = math.log(0.5)
        Em, Eq = W.model(P), W.model(Q)
        s_model = sum(W.score(Em).values())
        d_model = sum(W.score(Eq).values()) - s_model
        r = []
        for seed in range(a.draws):
            rng = np.random.default_rng([seed, int(t0)])
            yd = sm.render_gpu(P, W.S, W.T, rng, 0.0, dev)
            yq = sm.render_gpu(Q, W.S, W.T, np.random.default_rng([seed, int(t0)]), 0.0, dev)
            yd = C.add_floor(yd, a.floor, [seed, int(t0), 9])
            yq = C.add_floor(yq, a.floor, [seed, int(t0), 9])
            Ld, Lq = W.E.audio(yd), W.E.audio(yq)
            eps = {li: torch.full_like(v, 10 ** (EPS_DB / 10)) for li, v in W.fl.items()}
            for sd in LADDER:
                sd_ = smooth_levels(W.E, Ld, sd)
                sq_ = smooth_levels(W.E, Lq, sd)
                s_file = sum(W.sc.score({li: W.A[li] + eps[li] for li in eps}, {li: sd_[li] + eps[li] for li in eps}).values())
                s_fq = sum(W.sc.score({li: W.A[li] + eps[li] for li in eps}, {li: sq_[li] + eps[li] for li in eps}).values())
                r.append((seed, sd, s_file, s_fq - s_file))
        rows.append((pid, t0, s_model, d_model, r))
        log(f"   {pid[-28:]} {t0:.0f} s: model form {s_model:.0f}, start -6 dB costs {d_model:+.0f}")
        for sd in LADDER:
            v = [(x[2], x[3]) for x in r if x[1] == sd]
            sf_, df_ = np.mean([x[0] for x in v]), np.mean([x[1] for x in v])
            log(f"      sd {sd:2d} cells: file form {sf_:.0f} ({100 * (sf_ / s_model - 1):+.1f} %), start -6 dB costs {df_:+.0f} ({df_ / d_model if d_model else float('nan'):.2f} x the model form's)")
    np.save(os.path.join(out, "rows.npy"), np.array(rows, dtype=object), allow_pickle=True)


def parse_key(path):
    """{passage: (piece id, t0, {file: role})}."""
    txt = open(path, encoding="utf-8").read().splitlines()
    out = {}
    head = txt[0]
    m2 = re.search(r"(MIDI-Unprocessed[^,]+), three 20 s passages at \(([^)]*)\) s", head)
    for line in txt:
        m = re.match(r"(maestro\d|passage\d): MAESTRO (MIDI-\S+), ([\d.]+)-([\d.]+) s", line)
        if m:
            out[m.group(1)] = [m.group(2), float(m.group(3)), {}]
        m = re.match(r"\s*((maestro\d|passage\d)_[A-D]\.wav): ([^;(]+)", line)
        if m:
            p = m.group(2)
            if p not in out and m2:
                ts = [float(x) for x in m2.group(2).split(",")]
                out[p] = [m2.group(1), ts[int(p[-1]) - 1], {}]
            out[p][2][m.group(1)] = m.group(3).strip()
    return out


SETS3 = [("attack_start", None), ("attack_start3", ["maestro3"]), ("attack_start2", ["maestro3"]), ("attack_split", ["maestro3"]),
         ("night2_stage2", None)]


def cmd_verdicts(a):
    dev = S2.dev_()
    out = os.path.join(OUT, a.tag or "s3_verdicts")
    log = C.logger(os.path.join(out, "log.txt"))
    names = C.SETS[a.set]
    looks = [sl.Look(n) for n in names]
    T = 20 * SR
    E = sl.Engine(looks, T, dev)
    sc = C.Scorer(E)
    eps = {li: torch.full((len(sc.meta[li][0]),), 10 ** (EPS_DB / 10), device=dev) for li in sc.meta}
    log(f"== stage 3: the owner's verdicts, run once ({time.strftime('%Y-%m-%d %H:%M')}); set {a.set}; each file scored as the model "
        f"against the passage's recording, averaged over {a.avg} cells in time (calibrated on Pianoteq, s3_calibrate); both channels; "
        f"files as written; only passages with a verdict; roles only (no letters) ==")
    for setname, only in SETS3:
        key = parse_key(os.path.join("samples", setname, "key.txt"))
        for p, (pid, t0, files) in sorted(key.items()):
            if only is not None and p not in only:
                continue
            roles = {r: f for f, r in files.items()}
            rec = sf.read(os.path.join("samples", setname, roles["recording"]), dtype="float64", always_2d=True)[0][:T]
            R = file_levels(E, rec)
            z = dict(np.load(os.path.join("data/maestro24k/midi", pid + ".npz")))
            on = np.asarray(z["notes"])[:, 1]
            on = on[(on >= t0) & (on < t0 + 20)] - t0
            tb = {li: sc.tbin(li, on) for li in sc.meta}
            res = {}
            for role, f in sorted(roles.items()):
                y = sf.read(os.path.join("samples", setname, f), dtype="float64", always_2d=True)[0][:T]
                res[role] = score_pair(E, sc, R, file_levels(E, y), a.avg, eps)
            for db in (1.0, 3.0):
                res[f"recording {db:.0f} dB quieter"] = score_pair(E, sc, R, file_levels(E, rec * 10 ** (-db / 20)), a.avg, eps)
            log(f"   {setname} {p} ({pid[-30:]} {t0:.1f} s, {len(on)} onsets): " + ", ".join(f"{r}: {v[0]:.0f}" for r, v in res.items()))
            # the differences that matter, and where they sit
            pairs = {"attack_start": [("resynthesis + starts", "resynthesis")], "attack_start3": [("resynthesis + starts", "resynthesis")],
                     "attack_start2": [("resynthesis + starts", "resynthesis")],
                     "attack_split": [("the model under 3 kHz, the recording over it", "the recording under 3 kHz, the model over it"),
                                      ("resynthesis + starts", "the model under 3 kHz, the recording over it")],
                     "night2_stage2": [("rung E", "scaffold"), ("rung G", "scaffold"), ("rung G", "rung E")]}[setname]
            for r1, r2 in pairs:
                if r1 not in res or r2 not in res:
                    continue
                d = {li: (res[r1][1][li] - res[r2][1][li]).cpu().numpy() for li in sc.meta}
                tot = sum(x[sc.meta[li][3]].sum() for li, x in d.items())
                log(f"      {r1} minus {r2}: {tot:+.0f} (lower is preferred; 1 dB quieter recording scores {res['recording 1 dB quieter'][0]:.0f}, "
                    f"3 dB {res['recording 3 dB quieter'][0]:.0f})")
                for li, l in enumerate(looks):
                    v = sc.meta[li][3]
                    oc = " ".join(f"{n}:{d[li][v & (sc.oct[li] == o)].sum():+.0f}" for o, n in enumerate(sl.OCT_NAMES))
                    tt = " ".join(f"{n}:{d[li][v & (tb[li] == b)].sum():+.0f}" for b, n in enumerate(sl.TBIN_NAMES))
                    log(f"         {l.name:7s} by octave {oc} | by time {tt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--set", default="A semi+erb+coarse")
    ap.add_argument("--tag", default="")
    ap.add_argument("--floor", type=float, default=-90.0)
    ap.add_argument("--nwin", type=int, default=3)
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--avg", type=float, default=2.0)
    a = ap.parse_args()
    {"calibrate": cmd_calibrate, "verdicts": cmd_verdicts}[a.cmd](a)


if __name__ == "__main__":
    main()

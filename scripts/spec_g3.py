"""Step 3 of the speed task (2026-12-09, the reviewer's brief): the delay by velocity on Pianoteq's takes.

    python scripts/spec_g3.py e                      # the start's best gain per velocity on the bass takes (check e as written)
    python scripts/spec_g3.py d --keys 48 57 66 75   # the whole strike's best shift by velocity, other key ranges
    python scripts/spec_g3.py direct                 # the takes' own onset time in the coarse look, no model fit

Every job times one evaluation first and writes its estimate in the log next to the expectation (the reviewer's rule).
As stage 1 and item 2's checks b and d: the takes' left channel, 3.1 s from 0.1 s before the note-on, -54 dBFS added
(the same seeds), no smear, every valid cell, set B (quarter-tone + ERB + coarse at their own windows).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_f1 as F  # noqa: E402
import spec_s1 as S1  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402

OUT = "runs/spec_loss/g3_delay"
FLOOR = -54.0
KEYS9 = list(range(21, 109, 9))


def setup(dev):
    looks = [sl.Look(n) for n in F.LOOKS]
    E = sl.Engine(looks, S1.T1, dev)
    sc = C.Scorer(E)
    fl = sc.flat(E.floor(10 ** (FLOOR / 10)))
    return looks, E, sc, fl


def takes_audio(E, sc, k, v):
    return [sc.flat(E.audio(C.add_floor(y, FLOOR, [k, v, i, 1]))) for i, y in enumerate(C.load_takes(k, v, S1.T1, S1.PRE))]


def time_one(E, P, S, parts=("modes", "start")):
    with torch.no_grad():
        sm.expected(E, P, S, None, parts=parts)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        sm.expected(E, P, S, None, parts=parts)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def cmd_e(a, log, dev):
    looks, E, sc, fl = setup(dev)
    keys = [k for k in S1.KEYS_S1 if k <= S1.BASS_MAX]
    notes = [(k, v) for k in keys for v in S1.VELS_S1]
    gains = np.arange(-12.0, 6.001, 1.0)
    t1 = time_one(E, sm.Params([keys[0]], dev), sm.Strikes([keys[0]], [70], [S1.PRE]))
    log(f"== step 3, e ({time.strftime('%Y-%m-%d %H:%M')}): one gain on the whole start (every octave band), {gains[0]:+.0f}..{gains[-1]:+.0f} dB by 1 dB, "
        f"against Pianoteq's bass takes (keys {keys} x velocities {S1.VELS_S1} x 3 takes), set B; the best gain per velocity, the eight keys pooled; "
        f"the bank not changed ==")
    log(f"   time estimate: one evaluation {t1:.2f} s; 2 per note (the modes, the start; the gain scales the start's level as its square) x "
        f"{len(notes)} notes = {2 * len(notes)} evaluations, about {2 * len(notes) * t1 / 60:.1f} min plus the takes' scoring")
    log("   expectation (written before the run): the best gain well under 0 dB (about -6 dB or lower) at velocities up to 70 and near 0 dB at "
        "90-112, which would explain check b's split (the takes preferring a later start at low velocities): the bank's start louder than the "
        "takes' there")
    D = np.zeros((len(notes), len(gains), 3, len(looks)))
    t_ = time.perf_counter()
    for ni, (k, v) in enumerate(notes):
        P = sm.Params([k], dev)
        S = sm.Strikes([k], [v], [S1.PRE])
        As = takes_audio(E, sc, k, v)
        with torch.no_grad():
            Em = sc.flat(sm.expected(E, P, S, None, parts=("modes",)))
            St = sc.flat(sm.expected(E, P, S, None, parts=("start",)))
        for j, gdb in enumerate(gains):
            Et = {li: Em[li] + 10 ** (gdb / 10) * St[li] + fl[li] for li in fl}
            for i, A in enumerate(As):
                D[ni, j, i] = [sc.score(A, Et)[li] for li in range(len(looks))]
    np.save(os.path.join(OUT, "e_D.npy"), D)
    j0 = int(np.argmin(np.abs(gains)))
    d = D.sum(-1) - D[:, j0:j0 + 1].sum(-1)
    log(f"   ({time.perf_counter() - t_:.0f} s) the best gain per velocity (set B, 8 keys x 3 takes) and its cost curve re 0 dB:")
    for v in S1.VELS_S1:
        ix = [i for i, (_, vv) in enumerate(notes) if vv == v]
        c = d[ix].sum((0, 2))
        bk = [gains[int(np.argmin(d[[i for i in ix if notes[i][0] == k]].sum((0, 2))))] for k in keys]
        log(f"      v{v}: best {gains[int(np.argmin(c))]:+.0f} dB (per key {', '.join(f'{b:+.0f}' for b in bk)}); "
            + " ".join(f"{x:+.0f}:{c[j]:+.0f}" for j, x in enumerate(gains) if j % 3 == 0))


def cmd_d(a, log, dev):
    looks, E, sc, fl = setup(dev)
    keys = a.keys
    notes = [(k, v) for k in keys for v in S1.VELS_S1]
    sh = np.arange(-5.0, a.hi + 0.001, a.step)
    gain = {10: -5, 30: -4, 50: -4, 70: -3, 90: -1, 112: 0} if a.gain_by_vel else None     # e's best start gain per velocity (dB)
    t1 = time_one(E, sm.Params([keys[0]], dev), sm.Strikes([keys[0]], [70], [S1.PRE]))
    log(f"== step 3, d ({time.strftime('%Y-%m-%d %H:%M')}): the whole strike moved {sh[0]:+.0f}..{sh[-1]:+.0f} ms by 0.5 ms against Pianoteq's takes, "
        f"keys {keys} x velocities {S1.VELS_S1} x 3 takes, as item 2's check d (3.1 s, {FLOOR:g} dBFS, no smear, every valid cell, set B)"
        + (f"; the start at e's best gain per velocity {gain} dB" if gain else "") + " ==")
    log(f"   time estimate: one evaluation {t1:.2f} s x {len(notes) * len(sh)} evaluations = about {len(notes) * len(sh) * t1 / 60:.1f} min")
    log("   expectation (written before the run): the best shift falls with velocity as on the bass keys (about +4 to +5 ms at velocity 10, "
        "0 at 112), perhaps smaller in the treble where the start is shorter; per key the same order")
    D = np.zeros((len(notes), len(sh), 3, len(looks)))
    t_ = time.perf_counter()
    for ni, (k, v) in enumerate(notes):
        P = sm.Params([k], dev)
        if gain:
            P.att[k][:] = gain[v] / 20 * math.log(10)
        As = takes_audio(E, sc, k, v)
        for j, s_ in enumerate(sh):
            with torch.no_grad():
                Em = sc.flat(sm.expected(E, P, sm.Strikes([k], [v], [S1.PRE + int(round(s_ * 1e-3 * SR))]), None))
            Em = {li: Em[li] + fl[li] for li in fl}
            for i, A in enumerate(As):
                D[ni, j, i] = [sc.score(A, Em)[li] for li in range(len(looks))]
    np.save(os.path.join(OUT, f"d_D_{keys[0]}_{keys[-1]}{'_gain' if gain else ''}_hi{int(a.hi)}.npy"), D)
    j0 = int(np.argmin(np.abs(sh)))
    d = D.sum(-1) - D[:, j0:j0 + 1].sum(-1)
    log(f"   ({time.perf_counter() - t_:.0f} s) best shift (set B) per key x velocity (ms; the 3 takes summed):")
    for k in keys:
        log(f"      key {k}: " + ", ".join(f"v{v} {sh[int(np.argmin(d[notes.index((k, v))].sum(1)))]:+.1f}" for v in S1.VELS_S1)
            + f"; pooled {sh[int(np.argmin(d[[i for i, (kk, _) in enumerate(notes) if kk == k]].sum((0, 2))))]:+.1f}")
    log("      per velocity, the keys pooled: " + ", ".join(
        f"v{v} {sh[int(np.argmin(d[[i for i, (_, vv) in enumerate(notes) if vv == v]].sum((0, 2))))]:+.1f}" for v in S1.VELS_S1))


def fine_level(y, fc, B):
    """|z|^2 at every sample of the Gaussian band filter (spec_loss's definition) at fc, width B."""
    n = 1 << int(math.ceil(math.log2(len(y) + SR)))
    f = np.fft.fftfreq(n, 1 / SR)
    sf = sl.SF_PER_B * B
    G = np.where(f > 0, np.exp(-(f - fc) ** 2 / (2 * sf ** 2)), 0.0)
    z = np.fft.ifft(np.fft.fft(y, n) * G)[:len(y)]
    return np.abs(z) ** 2


def crossings(lv, pre, on):
    """(a) the first time after on - 10 ms that the level is 10 dB over its mean in the 50 ms before on - 10 ms; (b) the first time
    the level reaches 10 dB under its maximum in the 200 ms after the note-on; both in ms re the note-on, linearly interpolated."""
    base = lv[on - pre - int(0.010 * SR):on - int(0.010 * SR)].mean()
    a0 = on - int(0.010 * SR)
    pk = lv[on:on + int(0.200 * SR)].max()

    def first(th):
        idx = np.nonzero(lv[a0:on + int(0.200 * SR)] >= th)[0]
        if not len(idx):
            return np.nan
        i = a0 + idx[0]
        x0, x1 = lv[i - 1], lv[i]
        return (i - 1 + (th - x0) / max(x1 - x0, 1e-300) - on) / SR * 1e3
    return first(10 * base), first(0.1 * pk)


def cmd_direct(a, log, dev):
    co = sl.Look("coarse")
    keys = KEYS9
    log(f"== step 3, the direct look ({time.strftime('%Y-%m-%d %H:%M')}): on the takes themselves (keys {keys} x velocities {S1.VELS_S1} x 3 takes, "
        f"left channel, {FLOOR:g} dBFS added as in the checks), the coarse look's filter at the key's own octave (the one nearest its fundamental), "
        f"its level at every sample; (a) the first time it stands 10 dB over its level just before the note-on (the 50 ms before -10 ms); (b) the "
        f"first time it reaches 10 dB under its peak in the first 200 ms; the same on 3 draws of the model per note as a reference (zero lag by "
        f"construction): the lag = takes minus draws ==")
    t0 = time.perf_counter()
    P = sm.Params([60], dev)
    sm.render_gpu(P, sm.Strikes([60], [70], [S1.PRE]), S1.T1, np.random.default_rng(1), 0.0, dev)
    t1 = time.perf_counter() - t0
    log(f"   time estimate: one model draw {t1:.2f} s x {len(keys) * len(S1.VELS_S1) * 3} draws, the filters in numpy: about "
        f"{len(keys) * len(S1.VELS_S1) * 3 * (t1 + 0.1) / 60:.1f} min")
    log("   expectation (written before the run): measure (a) depends on loudness as well as time (a loud note crosses 10 dB over the floor "
        "earlier on the filter's own spread), so the takes' (a) falls with velocity whatever the lag; the lag against the model's draws "
        "(the same filter, the same loudness) removes that: it falls with velocity as item 2's check d found (about +4 ms at velocity 10 "
        "to 0 at 112) if the lag is in the takes; (b), relative to the note's own peak, shows the same without the floor")
    rows = {}
    for k in keys:
        f0 = 440.0 * 2 ** ((k - 69) / 12)
        j = int(np.argmin(np.abs(np.log(co.fc / f0))))
        fc, B = co.fc[j], co.B[j]
        P = sm.Params([k], dev)
        for v in S1.VELS_S1:
            tk = [crossings(fine_level(C.add_floor(y, FLOOR, [k, v, i, 1]), fc, B), int(0.050 * SR), S1.PRE)
                  for i, y in enumerate(C.load_takes(k, v, S1.T1, S1.PRE))]
            dr = []
            for r in range(3):
                rng = np.random.default_rng([k, v, r, 3030])
                y = C.add_floor(sm.render_gpu(P, sm.Strikes([k], [v], [S1.PRE]), S1.T1, rng, 0.0, dev), FLOOR, [k, v, r, 3031])
                dr.append(crossings(fine_level(y, fc, B), int(0.050 * SR), S1.PRE))
            rows[(k, v)] = (np.nanmean(np.array(tk), 0), np.nanmean(np.array(dr), 0), fc)
    log(f"   ({time.perf_counter() - t0:.0f} s) per key (the coarse filter's centre) and velocity: (a) takes / draws / lag; (b) takes / draws / lag, in ms:")
    for k in keys:
        log(f"      key {k} ({rows[(k, S1.VELS_S1[0])][2]:.0f} Hz): " + "; ".join(
            f"v{v} a {rows[(k, v)][0][0]:+.1f}/{rows[(k, v)][1][0]:+.1f}/{rows[(k, v)][0][0] - rows[(k, v)][1][0]:+.1f} b "
            f"{rows[(k, v)][0][1]:+.1f}/{rows[(k, v)][1][1]:+.1f}/{rows[(k, v)][0][1] - rows[(k, v)][1][1]:+.1f}" for v in S1.VELS_S1))
    for nm, ks in (("keys 21-39", [21, 30, 39]), ("keys 48-75", [48, 57, 66, 75]), ("keys 84-102", [84, 93, 102])):
        log(f"   {nm}, the lag by velocity (median over keys; a / b): " + ", ".join(
            f"v{v} {np.nanmedian([rows[(k, v)][0][0] - rows[(k, v)][1][0] for k in ks]):+.1f} / "
            f"{np.nanmedian([rows[(k, v)][0][1] - rows[(k, v)][1][1] for k in ks]):+.1f}" for v in S1.VELS_S1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--keys", type=int, nargs="*", default=[48, 57, 66, 75])
    ap.add_argument("--hi", type=float, default=5.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--gain_by_vel", action="store_true")
    a = ap.parse_args()
    dev = F.dev_()
    os.makedirs(OUT, exist_ok=True)
    log = C.logger(os.path.join(OUT, "log.txt"))
    {"e": cmd_e, "d": cmd_d, "direct": cmd_direct}[a.cmd](a, log, dev)


if __name__ == "__main__":
    main()

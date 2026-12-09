"""Item 1, the passage's excess named (the reviewer's step of 2026-12-09): the same 20 s passage as scripts/spec_f1.py,
fresh draws (3 per variant, -90 dBFS), with one thing the passage has and the single notes have not switched off at a
time; per variant the failing bins' recording / expected level, per draw.

    python scripts/spec_f1b.py
"""
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.signal import oaconvolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_f1 as F  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402

OUT = "runs/spec_loss/f1b_switches"
FL = -90.0
BINS = [("quarter", 0, "40-600 ms", 3), ("quarter", 0, ">600 ms", 3), ("erb", 1, "40-600 ms", 0), ("erb", 1, ">600 ms", 0),
        ("coarse", 2, "40-600 ms", 0), ("coarse", 2, ">600 ms", 0)]


def no_restrike(S):
    keep = []
    last = {}
    for i in np.argsort(S.on, kind="stable"):
        k = int(S.key[i])
        j = last.get(k)
        if j is not None and S.on[j] <= S.on[i] < S.on[j] + S.end[j]:
            continue
        keep.append(i)
        last[k] = i
    keep = np.sort(np.array(keep))
    return sm.Strikes(S.key[keep], S.vel[keep], S.on[keep], S.end[keep], S.soft[keep])


def main():
    dev = F.dev_()
    os.makedirs(OUT, exist_ok=True)
    log = C.logger(os.path.join(OUT, "log.txt"))
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    E = sl.Engine(looks, F.T_PASS, dev)
    sc = C.Scorer(E)
    fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(10 ** (FL / 10))).items()}
    inn = {li: F.inner(E, li, F.T_PASS) for li in range(len(looks))}
    base = F.passage_strikes()
    h = F.path()
    rest = no_restrike(base)
    log(f"== item 1, the passage's excess: one thing switched off at a time ({time.strftime('%Y-%m-%d %H:%M')}); fresh draws, 3 per "
        f"variant, floor {FL:g}; the passage {len(base)} strikes; ends inside the passage: {int(np.sum(base.on + base.end < F.T_PASS))} of "
        f"{len(base)}; strikes on a key still sounding: {len(base) - len(rest)}; the 30 single notes have no end (held to the clip's end "
        f"and beyond: none ends inside its 3.1 s clip) ==")
    log("   expectation (written before the run): (c) removes it: the single notes never test a release, and the excess grows later "
        "than 600 ms, where released notes are being damped; the damper is the one part of the strike the single notes have not checked")
    variants = [("base", base, True, True, True),
                ("a: no path", base, False, True, True),
                ("b: soft pedal 0", sm.Strikes(base.key, base.vel, base.on, base.end, np.zeros(len(base))), True, True, True),
                ("c: no ends", sm.Strikes(base.key, base.vel, base.on, np.full(len(base), 1 << 40), base.soft), True, True, True),
                ("d: no scatter, no smear", base, True, False, True),
                ("e: no re-strike on a sounding key", rest, True, True, True)]
    for name, S0, use_path, scatter, _ in variants:
        t_ = time.perf_counter()
        P = sm.Params(sorted(set(S0.key.tolist())), dev)
        smear = F.SD if scatter else 0.0
        with torch.no_grad():
            Enf = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S0, None, smear=smear,
                                                                       path=torch.as_tensor(h, device=dev) if use_path else None)).items()}
        per = {b: [] for b in BINS}
        for r in range(3):
            rng = np.random.default_rng([r, 3031])
            if scatter:
                S, _d = F.moved(S0, rng)
            else:
                S = S0
            y = sm.render_gpu(P, S, F.T_PASS, rng, 0.0, dev)
            if use_path:
                y = oaconvolve(y, h)[:F.T_PASS]
            y = C.add_floor(y, FL, [r, 3032])
            A = {li: x.cpu().numpy() for li, x in sc.flat(E.audio(y)).items()}
            for b in BINS:
                _, li, reg, o = b
                rg = F.regions(sc, li, S0.on / SR, Enf[li], fl[li])
                m = sc.meta[li][3] & inn[li] & (rg == F.REGIONS.index(reg)) & (sc.oct[li] == o)
                per[b].append(float((A[li][m] / (Enf[li][m] + fl[li][m])).mean()) if m.sum() else float("nan"))
        log(f"   {name:<36} ({len(S0)} strikes, {time.perf_counter() - t_:.0f} s): " + "; ".join(
            f"{b[0]} {b[2]} {sl.OCT_NAMES[b[3]]} " + "/".join(f"{x:.2f}" for x in per[b]) for b in BINS))


if __name__ == "__main__":
    main()

"""Item 1, the reviewer's explanation tested (2026-12-09): on the saved passage draws (runs/spec_loss/f1_testset/set.npz),
the 40-600 ms and later-than-600 ms regions split into (i) cells within three hops before the next strike of any key and
(ii) the rest; recording / expected level per part, se over units (3 draws x 10 blocks of 2 s).

    python scripts/spec_f1c.py [--fixed]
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
from spec_common import sl, sm, SR  # noqa: E402

OUT = "runs/spec_loss/f1c_before_strike"
BINS = [("quarter", 0, 3), ("erb", 1, 0), ("coarse", 2, 0)]


def hops_cell(E, li):
    l = E.looks[li]
    return np.concatenate([np.full(len(g["ix"]) * (E.n // g["hop"]), g["hop"] / SR) for g in l.groups])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", action="store_true")
    a = ap.parse_args()
    dev = F.dev_()
    os.makedirs(OUT, exist_ok=True)
    log = C.logger(os.path.join(OUT, "log.txt"))
    z = np.load(os.path.join(F.OUT, "set.npz"))
    looks = [sl.Look(n, smear_sd=F.SD) for n in F.LOOKS]
    E = sl.Engine(looks, F.T_PASS, dev)
    sc = C.Scorer(E)
    S0 = sm.Strikes(z["pass_key"], z["pass_vel"], z["pass_on"], z["pass_end"], z["pass_soft"])
    P = sm.Params(sorted(set(S0.key.tolist())), dev)
    log(f"== item 1, test 1 of the reviewer's explanation ({time.strftime('%Y-%m-%d %H:%M')}{', after the fix' if a.fixed else ''}): the saved "
        f"passage draws; the 40-600 ms and >600 ms regions split into (i) cells within three hops before the next strike and (ii) the rest ==")
    if not a.fixed:
        log("   expectation (written before the run): if the explanation holds, (i) reads far over 1 (several times) and (ii) within 3 se of 1 "
            "in the bins that failed (quarter-tone 0.5-1 kHz, ERB and coarse under 125 Hz); if (ii) still reads 1.05-1.10, it does not")
    with torch.no_grad():
        Enf = {li: x.cpu().numpy() for li, x in sc.flat(sm.expected(E, P, S0, None, smear=F.SD, path=torch.as_tensor(F.path(), device=dev))).items()}
    on = np.sort(S0.on / SR)
    for fi, fl_db in enumerate(F.FLOORS):
        fl = {li: v.cpu().numpy() for li, v in sc.flat(E.floor(10 ** (fl_db / 10))).items()}
        A = [{li: x.cpu().numpy() for li, x in sc.flat(E.audio(z["pass_y"][r, fi].astype(np.float64))).items()} for r in range(3)]
        for name, li, o in BINS:
            t = sc.meta[li][1]
            j = np.searchsorted(on, t, side="right")
            nxt = np.where(j < len(on), on[np.clip(j, 0, len(on) - 1)], np.inf)
            pre = (nxt - t) < 3 * hops_cell(E, li)
            rg = F.regions(sc, li, S0.on / SR, Enf[li], fl[li])
            vld = sc.meta[li][3] & F.inner(E, li, F.T_PASS) & (sc.oct[li] == o)
            blk = np.clip((t // 2.0).astype(int), 0, 9)
            for reg in ("40-600 ms", ">600 ms"):
                g = F.REGIONS.index(reg)
                for part, pm in (("(i) within 3 hops before a strike", pre), ("(ii) the rest", ~pre)):
                    m0 = vld & (rg == g) & pm
                    units = []
                    for r in range(3):
                        ratio = A[r][li] / (Enf[li] + fl[li])
                        for b in range(10):
                            m = m0 & (blk == b)
                            if m.sum():
                                units.append((ratio[m].sum(), m.sum()))
                    if len(units) < 2:
                        log(f"   floor {fl_db:g} {name} {sl.OCT_NAMES[o]} {reg} {part}: {len(units)} units")
                        continue
                    s_, n_ = np.array(units, float).T
                    mean = s_.sum() / n_.sum()
                    per = s_ / n_
                    w = n_ / n_.sum()
                    se = math.sqrt(np.sum(w ** 2 * (per - mean) ** 2) * len(units) / (len(units) - 1))
                    log(f"   floor {fl_db:g} {name:7s} {sl.OCT_NAMES[o]:7s} {reg:9s} {part:<34s}: ratio {mean:.3f} se {se:.3f} z {(mean - 1) / se:+.1f} "
                        f"({len(units)} units, {int(n_.sum())} cells)")


if __name__ == "__main__":
    main()

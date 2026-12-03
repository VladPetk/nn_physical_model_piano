"""Rung 3, after the fix of the search's form (the shift as a rotation of each mode's amplitude): strike 28's
coordinate-wise profile from +9 ms off again, beside the exact profile of stage2_rung3_diag.py."""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np, torch
from pianonn import stage2 as st2
import stage2_rung3 as r3
log = r3.logger()
log("== rung 3 diagnostic 2: strike 28's coordinate-wise profile with the rotation ==")
dev = torch.device("cuda")
ka = r3.known_answer(dev)
s0, SR = 28, st2.SR
for off in (9, -9, 4):
    on = ka["on_true"].copy()
    on[s0] = ka["on_true"][s0] + int(round(off * SR / 1000))
    D = r3.design(ka["notes"], ka["ends"], on, ka["T"], ka["models"], ka["damp"])
    P = st2.Piece(D, ka["y"], ka["h"], ka["lw"], dev, torch.float64)
    P.build_blocks()
    a, info = P.solve(tol=1e-10, maxiter=3000)
    for rot in (False, True):
        P.onset_rotate = rot
        d, prof = P.onset_search(a, ka["maxlag"], strikes=[s0])[s0]
        log(f"   from {off:+d} ms off, rotation {rot}: best move {d / SR * 1e3:+.2f} ms -> {off + d / SR * 1e3:+.2f} ms off the truth")

"""Rung 3, the one strike over 20 dB that missed (strike 28: key 45 at velocity 15, a re-strike of the same key
ringing from strike 12 under the pedal, 0.24 s before the window's end): the exact profile (every amplitude solved
again at each offset of strike 28, the others at their true onsets) against the search's coordinate-wise profile (the
other strikes' amplitudes fixed), both on the same known answer."""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np, torch
from pianonn import stage2 as st2
import stage2_rung3 as r3
log = r3.logger()
log("== rung 3 diagnostic: strike 28's exact profile against the coordinate-wise one ==")
dev = torch.device("cuda")
ka = r3.known_answer(dev)
s0 = 28
on = ka["on_true"].copy()
SR = st2.SR
res = []
for dms in range(-15, 16):
    on[s0] = ka["on_true"][s0] + int(round(dms * SR / 1000))
    D = r3.design(ka["notes"], ka["ends"], on, ka["T"], ka["models"], ka["damp"])
    P = st2.Piece(D, ka["y"], ka["h"], ka["lw"], dev, torch.float64)
    P.build_blocks()
    a, info = P.solve(tol=1e-10, maxiter=3000)
    with torch.no_grad():
        dat, pr = P.J(a)
        occ = float(P.occam())
    res.append((dms, -dat - pr, -dat - pr + occ))
    if dms == 9:
        # the coordinate-wise profile from here (strike 28 at +9 ms off the truth, the others at their truth)
        srch = P.onset_search(a, ka["maxlag"], strikes=[s0])
        prof = srch[s0][1]
r = np.array(res)
b1, b2 = int(np.argmax(r[:, 1])), int(np.argmax(r[:, 2]))
log(f"   exact profile (all amplitudes solved again): -J peaks at {r[b1, 0]:+.0f} ms off the truth, -J + Occam blocks at {r[b2, 0]:+.0f} ms")
log("   offset (ms re truth): -J (nats, re its value at the truth) / with the Occam blocks")
for dms, a1, a2 in r:
    log(f"      {dms:+4.0f}: {a1 - r[15, 1]:+10.1f}  {a2 - r[15, 2]:+10.1f}")
lag = np.arange(-ka["maxlag"], ka["maxlag"] + 1)
best = lag[np.argmax(prof)] / SR * 1e3
log(f"   the coordinate-wise profile from +9 ms off: its best move {best:+.2f} ms (to {9 + best:+.2f} ms off the truth); "
    f"profile at the move that returns to the truth (-9 ms) re its peak: {prof[np.argmin(np.abs(lag + int(round(9 * SR / 1000))))] - prof.max():+.1f} nats")

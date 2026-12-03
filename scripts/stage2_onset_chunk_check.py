"""The onset searches and the probe streamed in chunks of frames (stage2.onset_search_chunked,
onset_search_exact_chunked, _strike_chunks on the whole circle) against the unchunked ones, on rung 1's small case
(4 s, every strike spans the whole circle) and on strikes of the 142 s piece (float64)."""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np, torch
from pianonn import grown_ctx as gc, stage2 as st2
import stage2_rung1 as r1
log = r1.logger("log.txt")
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.3)
models, damp = r1.load_bank()
for name, (t0, dur) in (("small case (73 s + 4 s)", (73.0, 4.0)), ("142 s piece", (0.0, None))):
    notes, ends, y, T = r1.load_piece(r1.P142, t0, dur)
    D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
    P = st2.Piece(D, y, r1.planted(), np.ones((1, 1)), dev, torch.float64)
    P.set_weights(r1.band_weights(P))
    a, _ = P.solve(tol=1e-8, maxiter=2000)
    ss = list(range(0, D.S, max(1, D.S // 6)))[:6 if dur else 3]
    eg = max(float(torch.linalg.norm(P.strike_gram_whole(s) - P.strike_gram(s)) / torch.linalg.norm(P.strike_gram_whole(s))) for s in ss)
    P.build_blocks()
    w = P.onset_search_whole(a, 120, strikes=ss)
    c = P.onset_search(a, 120, strikes=ss)
    ep = max(float(np.max(np.abs(w[s][1] - c[s][1])) / np.max(np.abs(w[s][1]))) for s in ss)
    same = all(w[s][0] == c[s][0] for s in ss)
    s2 = ss[:2 if dur else 1]
    we = P.onset_search_exact_whole(a, 120, strikes=s2, coarse=48)
    ce = P.onset_search_exact(a, 120, strikes=s2, coarse=48)
    ee = max(abs(we[s][1][d] - ce[s][1][d]) / max(abs(we[s][1][d]), 1e-300) for s in s2 for d in we[s][1])
    same_e = all(we[s][0] == ce[s][0] for s in s2)
    log(f"== the chunked onset searches against the unchunked ({name}, float64, {len(ss)} strikes): Gram {eg:.1e}; cheap "
        f"profile {ep:.1e}, the same best offsets: {same}; exact profile ({len(s2)} strikes) {ee:.1e}, the same best: {same_e} "
        f"-> {'pass' if max(eg, ep, ee) < 1e-10 and same and same_e else 'MISS'}")
    del P
    torch.cuda.empty_cache()

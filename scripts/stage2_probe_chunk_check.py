"""The chunked probe (stage2._strike_chunks) against the unchunked one, on strikes of the 142 s piece (float64),
including the longest: the Gram's relative difference, with the one-shot convolution and with the long strikes'
overlap-save path forced on every strike."""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np, torch
from pianonn import grown_ctx as gc, stage2 as st2
import stage2_rung1 as r1
log = r1.logger("log.txt")
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.6)
models, damp = r1.load_bank()
notes, ends, y, T = r1.load_piece(r1.P142)
D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
P = st2.Piece(D, y, r1.planted(), np.ones((1, 1)), dev, torch.float64)
P.set_weights(r1.band_weights(P))
Lm = np.array([int(D.L[D.off[s]:D.off[s + 1]].max()) for s in range(D.S)])
ss = list(np.argsort(-Lm)[:5]) + list(range(0, D.S, 97))
for thr, name in ((6e8, "one-shot convolution"), (0.0, "overlap-save per chunk (forced)")):
    st2.PROBE_ONESHOT_BYTES = thr
    err = []
    for s in ss:
        a, b = P.strike_gram_whole(int(s)), P.strike_gram(int(s))
        err.append(float(torch.linalg.norm(a - b) / torch.linalg.norm(a)))
    log(f"== the chunked probe ({name}) against the unchunked one: {len(ss)} strikes of the 142 s piece (the 5 longest, "
        f"{Lm.max() / 24000:.1f} s, and every 97th), float64: largest relative difference of the Gram {max(err):.1e} -> "
        f"{'pass' if max(err) < 1e-10 else 'MISS'}")

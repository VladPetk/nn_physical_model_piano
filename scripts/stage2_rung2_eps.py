"""Rung 2, the two misses of the first check (inharm (0,), (4,); tune (4,)'s Occam blocks): the central differences
against the envelope gradient as the step falls. A gradient that is right shows differences that converge to it."""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np, torch
from pianonn import grown_ctx as gc, stage2 as st2
import stage2_rung1 as r1, stage2_rung2 as r2
log = r2.logger()
log("== rung 2: the misses' differences against the step ==")
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.6)
models, damp = r1.load_bank()
notes, ends, y, T = r1.load_piece(r1.P142, 73.0, 4.0)
D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
h = r1.planted()
P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64)
th, var, pp, a0 = r2.setup(P, h, dev, log)
g, go, _ = r2.grads(P, a0, th, var, pp, occam=True)
for kind, ix in (("inharm", (0,)), ("inharm", (4,)), ("tune", (4,))):
    k = th.keys[ix[0]]
    n2max = float(th.mode_n2[k].max())
    log(f"   {kind} {ix} (key {k}, highest partial number {np.sqrt(n2max):.0f}): envelope {float(g[kind][ix]):+.8e}, Occam blocks {float(go[kind][ix]):+.8e}")
    for eps in (1e-3, 1e-4, 1e-5, 1e-6):
        v, o = [], []
        for sgn in (1, -1):
            t2 = th.copy(); getattr(t2, kind)[ix] += sgn * eps
            v.append(r2.L_value(P, t2, var, pp, a0)[0]); o.append(r2.occam_value(P, t2, var))
        fd, fdo = (v[0] - v[1]) / (2 * eps), (o[0] - o[1]) / (2 * eps)
        log(f"      step {eps:.0e}: differences {fd:+.8e} (rel {abs(fd - float(g[kind][ix])) / abs(fd):.1e}); Occam {fdo:+.8e} (rel {abs(fdo - float(go[kind][ix])) / abs(fdo):.1e})")

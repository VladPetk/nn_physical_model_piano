"""Rung 5: the events' log variance, whose gradient is 1e-5 to 1e-2 nats (the noise bursts' gains are near zero), against
central differences at larger steps, where the objective's float64 rounding (about 6e5 nats x 1e-16) no longer swamps
the difference: steps 1e-3, 1e-2, 1e-1."""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np, torch
from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc
import stage2_rung1 as r1, stage2_rung2 as r2, stage2_rung5_dampers as r5
log = r5.logger()
log("== rung 5: the events' log variance at larger steps ==")
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.25)
models, damp = r1.load_bank(); h = r1.planted()
notes, y, T, ctl = r5.load_window(r1.P142, 73.0, 4.0)
D = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
st = sc.CtxStrikes(D, notes, ctl, dev, torch.float64, damp=damp, delay=np.full(st2.NREG, 0.0103))
kind, reg, tt = sc.noise_events(notes, ctl, T)
P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64, st=st); P.ev = sc.Events(kind, reg, tt, T, dev, torch.float64)
def mk(**kw):
    t = sc.CtxTheta(P.st, h, dev, damp0=damp, **kw); t.attach(D, ctl); return t
th, var, pp, a0 = r2.setup(P, h, dev, None, make_theta=mk)
with torch.no_grad():
    P.event_setup(); a0, _ = P.solve(x0=a0, tol=1e-13, maxiter=4000)
g, _, _ = r2.grads(P, a0, th, var, pp, occam=False)
for ix in ((1, int(reg[kind == 1][0])), (0, 0)):
    an = float(g["ev_logvar"][ix])
    cells = []
    for e in (1e-3, 1e-2, 1e-1):
        v = []
        for sg in (1, -1):
            t2 = th.copy(); t2.ev_logvar[ix] += sg * e
            v.append(r2.L_value(P, t2, var, pp, a0)[0])
        fd = (v[0] - v[1]) / (2 * e)
        cells.append(f"step {e:.0e}: {fd:+.6e} (rel {abs(fd - an) / abs(an):.1e})")
    log(f"   ev_logvar {ix}: envelope {an:+.6e}; " + "; ".join(cells))

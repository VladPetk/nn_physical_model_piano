"""The attack residual (pianonn/stage2_ctx.py AttackWaves, the plan's 2: per key a gain per band on piano A's
waveform) and the attack profile in the predicted variance (stage2.attack_profile), on rung 1's small case (float64):
  (1) the registers' attack signal against a numpy build (each strike's band waveforms summed with gain 1, placed
      48 samples before its onset);
  (2) the envelope gradients of the band gains (att_logg) against central differences (criterion 1e-4), with the
      attack profile in the variance on;
  (3) the attack profile against noise drawn with that variance through the transform (scratch check, 400 draws:
      0.8 %; scratch/stage2/att_check.py).
"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np, torch
from pianonn import grown_ctx as gc, stage2 as st2, stage2_ctx as sc
import stage2_rung1 as r1
import stage2_rung2 as r2
import stage2_rung5_dampers as r5
log = r5.logger()
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.25)
log("== rung 5, the attack residual and the attack profile (small case, float64) ==")
models, damp = r1.load_bank()
h = r1.planted()
notes, y, T, ctl = r5.load_window(r1.P142, 73.0, 4.0)
D = gc.Design(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
st = sc.CtxStrikes(D, notes, ctl, dev, torch.float64, damp=damp, delay=np.full(st2.NREG, 0.0103))
P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64, st=st)
P.att = sc.AttackWaves(D, dev, torch.float64)
mk0 = sc.CtxTheta(P.st, h, dev, damp0=damp)
x = P.att.synth(mk0.att_logg, mk0.kidx).cpu().numpy()
ref = np.zeros((st2.NREG, T))
W = P.att.W.cpu().numpy().sum(1)
for s in range(D.S):
    w = W[int(P.att.u[s])]
    i0 = int(D.on[s]) - sc.ATT_LEAD
    a0, b0 = max(i0, 0), min(i0 + len(w), T)
    ref[st2.reg_of(int(D.key[s])), a0:b0] += w[a0 - i0:b0 - i0]
e1 = np.max(np.abs(x - ref)) / np.max(np.abs(ref))
log(f"   (1) the registers' attack signal against a numpy build: {e1:.1e} -> {'pass' if e1 < 1e-12 else 'MISS'}")


def mk(**kw):
    t = sc.CtxTheta(P.st, h, dev, damp0=damp, **kw)
    t.att_logg += torch.as_tensor(np.random.default_rng(4).normal(0, 0.2, t.att_logg.shape), device=dev)
    return t


var0 = st2.Variance(P)
var0.use_attack = True
th, var, pp, a0 = r2.setup(P, h, dev, log, make_theta=mk, var=var0)
g, _, _ = r2.grads(P, a0, th, var, pp, occam=False)
ga = g["att_logg"].abs().cpu().numpy()
sel = [tuple(int(v) for v in np.unravel_index(i, ga.shape)) for i in np.argsort(-ga.ravel())[:4]]
worst = 0.0
for ix in sel:
    vals = []
    for sgn in (1, -1):
        t2 = th.copy()
        t2.att_logg[ix] += sgn * 1e-5
        vals.append(r2.L_value(P, t2, var, pp, a0)[0])
    fd = (vals[0] - vals[1]) / 2e-5
    an = float(g["att_logg"][ix])
    rel = abs(fd - an) / max(abs(fd), abs(an), 1e-300)
    worst = max(worst, rel)
    log(f"   att_logg (key {th.keys[ix[0]]}, band {st2.OCT[ix[1]]} Hz) step 1e-05: envelope {an:+.6e}  differences {fd:+.6e}  rel {rel:.1e}")
log(f"   (2) att_logg: largest relative error {worst:.1e} -> {'pass' if worst < 1e-4 else 'MISS'} (criterion 1e-4)")

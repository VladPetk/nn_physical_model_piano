"""Step 0's consequence before rung 6 trains: why conjugate gradients converge slowly under the predicted variance.
On rung 1's small case (float64, the dense build of check b): the spectrum of H preconditioned by the per-strike blocks
(H_ss), under (a) rung 1's band weights and (b) the predicted variance of rung 2's setup (noise -40 dB of the band's
mean, kappa -20 dB, the Student-t weights); its condition number, and which strikes the slowest directions involve."""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np, torch
from scipy.signal import fftconvolve
from pianonn import grown_ctx as gc, stage2 as st2
import stage2_rung1 as r1, stage2_rung2 as r2
log = r1.logger("log.txt")
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.5)
models, damp = r1.load_bank()
notes, ends, y, T = r1.load_piece(r1.P142, 73.0, 4.0)
D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
h = r1.planted()
P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64)
X = r1.dense_columns(D)
Xr = np.concatenate([X.real, -X.imag], 1); del X
Tp, F, N = P.Tp, P.F, st2.NM
B = r1.dense_mdct_basis()
reg = np.array([st2.reg_of(k) for k in D.key])
colreg = np.concatenate([np.full(D.K[s], reg[s]) for s in range(D.S)]); colreg = np.concatenate([colreg, colreg])
Psi = np.zeros((2, F, N, 2 * D.N))
for c in range(2):
    Z = np.zeros((Tp, 2 * D.N))
    for r in np.unique(colreg):
        m = np.nonzero(colreg == r)[0]
        Z[:T, m] = fftconvolve(Xr[:, m], h[c, r][:, None], axes=0)[:T]
    for j0 in range(0, 2 * D.N, 256):
        Psi[c, :, :, j0:j0 + 256] = np.moveaxis(r1.dense_mdct(Z[:, j0:j0 + 256].T, B), 0, -1)
Psi = Psi.reshape(2, F * N, 2 * D.N)
Nn = D.N
Qd = np.zeros((2 * Nn, 2 * Nn))
for s in range(D.S):
    sl = np.arange(D.off[s], D.off[s + 1]); Q = D.pinv2(s)
    Qd[np.ix_(sl, sl)] += Q.real; Qd[np.ix_(sl, sl + Nn)] += -Q.imag; Qd[np.ix_(sl + Nn, sl)] += Q.imag; Qd[np.ix_(sl + Nn, sl + Nn)] += Q.real
idx_s = [np.concatenate([np.arange(D.off[s], D.off[s + 1]), Nn + np.arange(D.off[s], D.off[s + 1])]) for s in range(D.S)]
weights = {"band weights (rung 1)": r1.band_weights(P).cpu().numpy()}
th, var, pp, a0 = r2.setup(P, h, dev, None)
lw = P.lw.cpu().numpy()                       # [3, F, N]
weights["predicted variance (rung 2's setup, Student-t)"] = lw
var.u = torch.ones_like(var.u)
P.apply(th, var)
weights["predicted variance, u = 1"] = P.lw.cpu().numpy()
for name, w in weights.items():
    if w.ndim == 2:
        ll = rr = w.reshape(-1); lr = np.zeros_like(ll)
    else:
        ll, lr, rr = (w[i].reshape(-1) for i in range(3))
    H = Psi[0].T @ (ll[:, None] * Psi[0]) + Psi[0].T @ (lr[:, None] * Psi[1]) + Psi[1].T @ (lr[:, None] * Psi[0]) + Psi[1].T @ (rr[:, None] * Psi[1]) + Qd
    H = (H + H.T) / 2
    Lb = np.zeros_like(H)
    for sl in idx_s:
        Lb[np.ix_(sl, sl)] = np.linalg.cholesky(H[np.ix_(sl, sl)])
    Li = np.linalg.inv(Lb)
    M = Li @ H @ Li.T
    ev, V = np.linalg.eigh((M + M.T) / 2)
    cond = ev[-1] / ev[0]
    # which strikes the extreme directions live on
    def where(v):
        e = np.array([np.sum(v[sl] ** 2) for sl in idx_s]); e /= e.sum()
        o = np.argsort(-e)[:3]
        return ", ".join(f"strike {s} (key {int(D.key[s])}, {D.on[s] / 24000:.2f} s, {e[s] * 100:.0f} %)" for s in o)
    log(f"   {name}: H's condition {np.linalg.cond(H):.1e}; preconditioned by the strikes' blocks: eigenvalues {ev[0]:.2e}..{ev[-1]:.2e}, "
        f"condition {cond:.1e} (CG needs about sqrt(cond) ~ {np.sqrt(cond):.0f} iterations per decade); smallest on {where(V[:, 0])}; "
        f"largest on {where(V[:, -1])}")

"""docs/physics_revamp.md 15.10: does the per-key error table repeat over two halves of the pieces, and do partials of
different keys at the same frequency (the room) or neighbouring keys share it? Run from the repo root."""
import sys; sys.path.insert(0, "scripts")
import numpy as np
from error_fine import load, _split_rows, NP
D = load("runs/physics_revamp/fine")
freqs = np.load("runs/physics_revamp/fine/freqs.npy")[:, :NP]
idx, es, held = _split_rows(D)
g = D["gain"][D["o_row"]][:, None, None]
rec, ren, fl = (D[k].astype(np.float32) for k in ("o_rec", "o_ren", "o_fl"))
y = np.where(np.isfinite(rec) & (rec > fl + 10) & (ren + g > fl + 10), rec - ren - g, np.nan)[:, :3].mean(1)  # first 3 knots
key = D["ons"][:, 0].astype(int)
pieces = np.unique(D["piece"])
rng = np.random.default_rng(0)
half = np.isin(D["piece"][D["o_row"]], rng.choice(pieces, len(pieces) // 2, replace=False))
def tab(sel):
    s = np.zeros((88, NP)); n = np.zeros((88, NP)); ok = np.isfinite(y) & sel[:, None]
    kk = np.broadcast_to(key[:, None], y.shape)
    pp = np.broadcast_to(np.arange(NP)[None], y.shape)
    np.add.at(s, (kk[ok], pp[ok]), y[ok]); np.add.at(n, (kk[ok], pp[ok]), 1)
    return np.where(n >= 20, s / np.maximum(n, 1), np.nan)
A, B, T = tab(half), tab(~half), tab(np.ones(len(y), bool))
ok = np.isfinite(A) & np.isfinite(B)
print(f"the table's repeatability (two halves of the pieces, same cell): r = {np.corrcoef(A[ok], B[ok])[0, 1]:.2f} over {ok.sum()} cells")
# pairs of cells on different keys within 5 cents: half A of one with half B of the other
lf = 1200 * np.log2(freqs)
ks, ps = np.nonzero(np.isfinite(A) & np.isfinite(B))
xa, xb, cents = [], [], []
for i in range(len(ks)):
    d = np.abs(lf[ks, ps] - lf[ks[i], ps[i]])
    j = np.nonzero((d < 5) & (ks != ks[i]))[0]
    for jj in j:
        xa.append(A[ks[i], ps[i]]); xb.append(B[ks[jj], ps[jj]])
print(f"different keys, same frequency (within 5 cents): r = {np.corrcoef(xa, xb)[0, 1]:.2f} over {len(xa)} pairs")
# neighbouring keys, same partial number (smooth along the keyboard?)
m = np.isfinite(A[:-1]) & np.isfinite(B[1:])
print(f"neighbouring keys, same partial number: r = {np.corrcoef(A[:-1][m], B[1:][m])[0, 1]:.2f} over {m.sum()} pairs")
m = np.isfinite(A[:, :-1]) & np.isfinite(B[:, 1:])
print(f"same key, neighbouring partials: r = {np.corrcoef(A[:, :-1][m], B[:, 1:][m])[0, 1]:.2f} over {m.sum()} pairs")
np.save("runs/physics_revamp/fine/key_partial_table.npy", T)

"""docs/physics_revamp.md 15.10 (scratch-made, kept for the numbers there). Is the fixed per-partial error a function of frequency alone (room / microphones) or of the key (strings, hammer)?"""
import sys; sys.path.insert(0, "scripts")
import numpy as np
from error_fine import load, _split_rows, NP, KNOTS
D = load("runs/physics_revamp/fine")
freqs = np.load("runs/physics_revamp/fine/freqs.npy")[:, :NP]
idx, es, held = _split_rows(D)
g = D["gain"][D["o_row"]][:, None, None]
rec, ren, fl = (D[k].astype(np.float32) for k in ("o_rec", "o_ren", "o_fl"))
y = np.where(np.isfinite(rec) & (rec > fl + 10) & (ren + g > fl + 10), rec - ren - g, np.nan)
key = D["ons"][:, 0].astype(int); vel = D["ons"][:, 2]; vt = np.digitize(vel, [50, 75])
tr = np.isin(D["o_row"], np.r_[idx, es]); ho = np.isin(D["o_row"], held)
K = len(KNOTS)
mu = np.nanmean(y[tr], 0)
def share(pred):
    yh = y[ho]; ok = np.isfinite(yh) & np.isfinite(pred)
    return 1 - np.sum((yh - pred)[ok] ** 2) / np.sum((yh - np.broadcast_to(mu, yh.shape))[ok] ** 2)
def table(cell, shrink=5):
    """cell: [N, NP] int ids per reading's partial (same for every knot); mean per (cell, knot), shrunk to the mean."""
    C = cell.max() + 1
    s = np.zeros((C, K)); n = np.zeros((C, K))
    yt = y[tr]; ok = np.isfinite(yt)
    ct = np.broadcast_to(cell[tr][:, None, :], yt.shape)
    kk = np.broadcast_to(np.arange(K)[None, :, None], yt.shape)
    np.add.at(s, (ct[ok], kk[ok]), yt[ok]); np.add.at(n, (ct[ok], kk[ok]), 1)
    mk = np.broadcast_to(mu, yt.shape)
    m0 = np.zeros((C, K)); np.add.at(m0, (ct[ok], kk[ok]), mk[ok])
    tab = (s + shrink * m0 / np.maximum(n, 1)) / (n + shrink)
    ch = cell[ho]
    return tab[ch[:, None, :], np.arange(K)[None, :, None]]
fpart = freqs[key]  # [N, NP] Hz
pidx = np.broadcast_to(np.arange(NP)[None], fpart.shape)
for res in (12, 24, 48, 96):
    fb = np.round(res * np.log2(np.maximum(fpart, 20) / 20)).astype(int)
    print(f"frequency alone, 1/{res} octave bins: {share(table(fb)):.3f};  x velocity tercile: {share(table(fb * 3 + vt[:, None])):.3f}")
print(f"key and partial: {share(table(key[:, None] * NP + pidx)):.3f};  x velocity tercile: {share(table((key[:, None] * NP + pidx) * 3 + vt[:, None])):.3f}")
print(f"partial number alone: {share(table(pidx)):.3f};  x velocity tercile: {share(table(pidx * 3 + vt[:, None])):.3f}")
# both: frequency (1/48 oct) table first, then key-partial table on what is left
fb = np.round(48 * np.log2(np.maximum(fpart, 20) / 20)).astype(int)

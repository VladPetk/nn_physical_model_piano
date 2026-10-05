"""docs/physics_revamp.md 16. How the sympathetic bank's changes move the pedal contrast of the per-note levels (held-out clips): per register,
partial group and knot, the pedal down − up difference of (variant − as is) render levels (each level-matched per
piece), next to the recording − model contrast (as is)."""
import sys; sys.path.insert(0, "scripts")
import numpy as np
from error_fine import load, NP, KNOTS, KT, EXT, HOP, _split_rows
from error_predict import SR, NF
A = load("runs/physics_revamp/fine")
_, _, held = _split_rows(A)
def strike_keys(D):
    return {(D["piece"][r], round(float(D["t0"][r]), 3), round(float(t), 4), int(k)): i
            for i, (r, k, t) in enumerate(zip(D["o_row"], D["ons"][:, 0], D["ons"][:, 1]))}
def pedal(D):
    ons = D["ons"]; T20 = D["on20"].shape[1]; f0 = NF / 2 / SR
    j_on = np.clip(EXT + np.round((ons[:, 1] - f0) / (HOP / SR)), 0, T20 - 1).astype(int)
    j_kn = np.clip(EXT + np.round((ons[:, 1:2] + KT[None] - f0) / (HOP / SR)), 0, T20 - 1).astype(int)
    ped = D["ped20"][:, :, 0].astype(np.float32); row = D["o_row"]
    p_on = ped[row, j_on] >= 0.5; p_kn = ped[row[:, None], j_kn] >= 0.5
    return p_on[:, None] & p_kn, (~p_on)[:, None] & ~p_kn
def levels(D):
    g = D["gain"][D["o_row"]][:, None, None]
    rec, ren, fl = (D[k].astype(np.float32) for k in ("o_rec", "o_ren", "o_fl"))
    ok = np.isfinite(rec) & (rec > fl + 10) & (ren + g > fl + 10)
    return np.where(ok, rec, np.nan), np.where(ok, ren + g, np.nan)
ka = strike_keys(A)
hmask = np.isin(A["o_row"], held)
rA, mA = levels(A); dnA, upA = pedal(A)
regs = {"C2-B3": (15, 39), "C4-B5": (39, 63)}
groups = {"p1": slice(0, 1), "p2-4": slice(1, 4), "p5-10": slice(4, 10), "p11-48": slice(10, 48)}
def contrast(x, idx, dn, up, key, a, b, gs, j):
    sel = np.zeros(x.shape, bool); sel[:, j, gs] = True
    sel &= np.isfinite(x) & ((key >= a) & (key < b))[:, None, None]
    d, u = sel & dn[:, :, None], sel & up[:, :, None]
    return (x[d].mean() - x[u].mean(), d.sum(), u.sum()) if d.sum() > 100 and u.sum() > 100 else (np.nan, 0, 0)
keyA = A["ons"][:, 0].astype(int)
res = {}
for name in ("off", "p10", "p20"):
    try:
        B = load(f"runs/physics_revamp/symp/{name}")
    except Exception as e:
        print(name, "not ready", e); continue
    kb = strike_keys(B)
    pairs = np.array([(ka[k], j) for k, j in kb.items() if k in ka])
    _, mB = levels(B)
    res[name] = (pairs, mB)
print("pedal down − up (dB): recording − model as is | variant − as is for off / +10 / +20 dB  (n down/up)")
for rn, (a, b) in regs.items():
    for gn, gs in groups.items():
        cells = []
        for j in range(len(KNOTS)):
            ia = np.nonzero(hmask)[0]
            c0 = contrast((rA - mA)[ia], None, dnA[ia], upA[ia], keyA[ia], a, b, gs, j)
            parts = [f"{c0[0]:+.2f}"]
            for name in ("off", "p10", "p20"):
                if name not in res: parts.append("?"); continue
                pairs, mB = res[name]
                dlt = mB[pairs[:, 1]] - mA[pairs[:, 0]]
                c = contrast(dlt, None, dnA[pairs[:, 0]], upA[pairs[:, 0]], keyA[pairs[:, 0]], a, b, gs, j)
                parts.append(f"{c[0]:+.2f}")
            cells.append("/".join(parts) + f" ({c0[1] // 100}/{c0[2] // 100})")
        print(f"{rn} {gn} | " + " | ".join(cells[:5]))

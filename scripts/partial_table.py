"""Each key's own partial levels and decays: a fixed table fitted to the physics' per-note error (docs/physics_revamp.md
15.11).

    python scripts/partial_table.py fit --data runs/physics_revamp/fine --save runs/physics_revamp/fine/table.pt
    python scripts/partial_table.py compare --before runs/physics_revamp/fine --after runs/physics_revamp/fine_table

``fit``: ``error_fine.py``'s per-note targets (recording − render, dB, per strike, knot and partial; owned readings
over the floor + 10 dB) as a line in time whose level and slope are linear in the velocity, per key and partial:
e = a0 + a1 x + (b0 + b1 x) t, x = (velocity − 64) / 64, t the knot's effective time (the frames' mean time times
``SMEAR``: the long window weights a decaying partial's earlier part, measured on isolated notes, 15.10). Fitted on
the training pieces by ridge regression per cell, then centred (its mean correction per 1/3-octave band, over
the readings, removed: the balance stays the EQ's) (``--ridge``: readings' worth of pull towards no correction, chosen
on a tenth of the training pieces), judged on the validation and test pieces: the share of the error's variance around
the training mean per (knot, partial) that the table explains. Saved as ``{"a0", "a1", "b0", "b1"}`` ``[88, NP]``
(dB, dB/s); ``pianonn.render.load_variant``'s ``table=<file>`` option applies it to a model's partials (amplitude
and decay per note at the strike).

``compare``: the per-note error of the same held-out readings before and after (``error_fine.py render`` of the model
with the table): its spread around the training mean, and the share removed.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from error_fine import KNOTS, NP, _split_rows, load  # noqa: E402
from error_predict import BANDS  # noqa: E402

SMEAR = 0.85
TK = SMEAR * np.array([(a + b) / 2 for a, b in KNOTS])
CAP_DB, CAP_DBS = 12.0, 12.0


def targets(D):
    g = D["gain"][D["o_row"]][:, None, None]
    rec, ren, fl = (D[k].astype(np.float32) for k in ("o_rec", "o_ren", "o_fl"))
    return np.where(np.isfinite(rec) & (rec > fl + 10) & (ren + g > fl + 10), rec - ren - g, np.nan)


def fit_cells(y, key, vel, sel, ridge):
    """Ridge fit per (key, partial) of ``y [N, K, NP]`` on [1, x, t, x t] over the readings in ``sel``."""
    x = (vel - 64.0) / 64.0
    K = len(KNOTS)
    X = np.stack(np.broadcast_arrays(np.ones((len(x), K)), x[:, None] + 0 * TK[None], 0 * x[:, None] + TK[None],
                                     x[:, None] * TK[None]), -1)  # [N, K, 4]
    XtX = np.zeros((88, NP, 4, 4))
    Xty = np.zeros((88, NP, 4))
    for p in range(NP):
        yy = y[sel][:, :, p]
        ok = np.isfinite(yy)
        Xs = X[sel]
        kk = np.broadcast_to(key[sel][:, None], ok.shape)[ok]
        Xo = Xs[ok]  # [n, 4]
        np.add.at(XtX[:, p], kk, Xo[:, :, None] * Xo[:, None, :])
        np.add.at(Xty[:, p], kk, Xo * yy[ok][:, None])
    coef = np.linalg.solve(XtX + ridge * np.eye(4), Xty[..., None])[..., 0]  # [88, NP, 4]
    return {"a0": coef[..., 0], "a1": coef[..., 1], "b0": coef[..., 2], "b1": coef[..., 3]}


def predict(T, key, vel):
    x = ((vel - 64.0) / 64.0)[:, None, None]
    a = np.clip(T["a0"][key] + T["a1"][key] * x[:, 0], -CAP_DB, CAP_DB)[:, None]  # [N, 1, NP]
    b = np.clip(T["b0"][key] + T["b1"][key] * x[:, 0], -CAP_DBS, CAP_DBS)[:, None]
    return a + b * TK[None, :, None]


def centre(T, y, key, vel, sel, freqs, ren):
    """Remove the table's mean correction per 1/3-octave band of the partials' frequencies, as a power gain (the
    render's partial powers ``ren`` (dB) as weights, over the readings in ``sel``, as they occur; a mean in dB would
    leave the band louder, the raised partials adding more power than the lowered ones take away, 15.12): the spectral
    balance stays the EQ's (15.4), the table keeps each key's own deviations from it (and its velocity and decay
    slopes). Returns the band gains removed (dB)."""
    pred = predict(T, key[sel], vel[sel])
    ok = np.isfinite(y[sel]) & np.isfinite(ren[sel])
    w = 10 ** ((ren[sel] - np.nanmax(ren[sel])) / 10)
    edges = np.array([lo for lo, _ in BANDS] + [BANDS[-1][1]])
    band = np.clip(np.searchsorted(edges, freqs[:, :NP], side="right") - 1, 0, len(BANDS) - 1)  # [88, NP]
    rb = np.broadcast_to(band[key[sel]][:, None, :], ok.shape)
    s = np.bincount(rb[ok], w[ok] * 10 ** (pred[ok] / 10), len(BANDS))
    n = np.bincount(rb[ok], w[ok], len(BANDS))
    m = 10 * np.log10(np.where(n > 0, s / np.maximum(n, 1e-30), 1.0))
    T["a0"] = T["a0"] - m[band]
    return m


def share(y, pred, mu):
    ok = np.isfinite(y) & np.isfinite(pred)
    return 1 - np.sum((y - pred)[ok] ** 2) / np.sum((y - np.broadcast_to(mu, y.shape))[ok] ** 2)


def fit(args):
    import torch

    D = load(args.data)
    y = targets(D)
    key, vel = D["ons"][:, 0].astype(int), D["ons"][:, 2]
    idx, es, held = _split_rows(D)
    tr, ev, ho = (np.isin(D["o_row"], r) for r in (idx, es, held))
    mu = np.nanmean(y[tr | ev], 0)
    best = None
    for r in args.ridge:
        T = fit_cells(y, key, vel, tr, r)
        s = share(y[ev], predict(T, key[ev], vel[ev]), mu)
        print(f"ridge {r:g}: early-stopping share {s:.3f}", flush=True)
        if best is None or s > best[1]:
            best = (r, s)
    T = fit_cells(y, key, vel, tr | ev, best[0])
    s = share(y[ho], predict(T, key[ho], vel[ho]), mu)
    print(f"ridge {best[0]:g}: held-out share {s:.3f} ({int(np.isfinite(y[ho]).sum())} readings)")
    if not args.no_centre:
        ren = D["o_ren"].astype(np.float32) + D["gain"][D["o_row"]][:, None, None]
        m = centre(T, y, key, vel, tr | ev, np.load(os.path.join(args.data, "freqs.npy")), ren)
        print("band means removed (dB): " + " ".join(f"{x:+.1f}" for x in m))
        s = share(y[ho], predict(T, key[ho], vel[ho]), mu)
        print(f"centred: held-out share {s:.3f}")
    for k in ("a0", "b0", "a1"):
        v = T[k]
        print(f"{k}: rms {np.sqrt(np.mean(v ** 2)):.2f}, 99th pct |.| {np.percentile(np.abs(v), 99):.2f}")
    torch.save({k: torch.tensor(v, dtype=torch.float32) for k, v in T.items()} | {
        "ridge": best[0], "held_share": float(s), "centred": not args.no_centre, "data": args.data, "smear": SMEAR, "cap_db": CAP_DB,
        "cap_dbs": CAP_DBS}, args.save)
    print("saved", args.save)


def compare(args):
    A, B = load(args.before), load(args.after)
    ya, yb = targets(A), targets(B)
    _, _, held_a = _split_rows(A)
    idx, es, _ = _split_rows(A)
    mu = np.nanmean(ya[np.isin(A["o_row"], np.r_[idx, es])], 0)
    # the same strikes: (piece, clip start, strike time, key)
    ka = {(A["piece"][r], round(float(A["t0"][r]), 3), round(float(t), 4), int(k)): i
          for i, (r, k, t) in enumerate(zip(A["o_row"], A["ons"][:, 0], A["ons"][:, 1]))}
    pairs = [(ka.get((B["piece"][r], round(float(B["t0"][r]), 3), round(float(t), 4), int(k))), j)
             for j, (r, k, t) in enumerate(zip(B["o_row"], B["ons"][:, 0], B["ons"][:, 1]))]
    pairs = np.array([(i, j) for i, j in pairs if i is not None and A["split"][A["o_row"][i]] != "train"])
    a, b = ya[pairs[:, 0]], yb[pairs[:, 1]]
    ok = np.isfinite(a) & np.isfinite(b)
    va, vb = np.mean((a - mu)[ok] ** 2), np.mean((b - mu)[ok] ** 2)
    print(f"{len(pairs)} held-out strikes in both, {ok.sum()} readings: spread around the training mean "
          f"{np.sqrt(va):.2f} -> {np.sqrt(vb):.2f} dB rms; share removed {1 - vb / va:.3f}")
    for j, (lo, hi) in enumerate(KNOTS):
        o = ok[:, j]
        print(f"  {lo:g}-{hi:g} s: {np.sqrt(np.mean((a[:, j] - mu[j])[o] ** 2)):.2f} -> "
              f"{np.sqrt(np.mean((b[:, j] - mu[j])[o] ** 2)):.2f} dB rms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fit", "compare"))
    ap.add_argument("--data")
    ap.add_argument("--save")
    ap.add_argument("--ridge", type=float, nargs="+", default=[3.0, 10.0, 30.0, 100.0])
    ap.add_argument("--no-centre", action="store_true", help="fit: keep the table's mean per band (it then also "
                    "changes the spectral balance)")
    ap.add_argument("--before")
    ap.add_argument("--after")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    fit(args) if args.stage == "fit" else compare(args)


if __name__ == "__main__":
    main()

"""docs/physics_revamp.md 15.10 (scratch-made, kept for the numbers there). Do the recording's partials sit where the model's partial table says? Per (key, partial): the recording's peak
offset (cents) from the table and the share of the power near it that falls in the measure's region; against the
fixed per-key error table (first two knots)."""
import sys, json, os; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np, soundfile as sf
from error_fine import load, _split_rows, NP, long_power, partial_regions, presence, strikes, KNOTS
from error_predict import SR, NS, CLIP, key_partial_masks
D = load("runs/physics_revamp/fine")
freqs = np.load("runs/physics_revamp/fine/freqs.npy")
lo, hi = partial_regions(freqs)
km = key_partial_masks(freqs).astype(np.float32)
meta = {p["id"]: p for p in json.load(open("data/maestro24k/index.json"))}
rng = np.random.default_rng(0)
pick = rng.choice(len(D["clip"]), 300, replace=False)
df = SR / NS
off_s = np.zeros((88, NP)); in_s = np.zeros((88, NP)); n = np.zeros((88, NP))
for r in pick:
    p = meta[D["piece"][r]]; t0 = float(D["t0"][r])
    x, _ = sf.read(os.path.join("data/maestro24k", p["audio"]), start=int(round(t0 * SR)), frames=int(CLIP * SR), always_2d=True)
    P, ft = long_power(x)
    z = dict(np.load(os.path.join("data/maestro24k", p["midi"])))
    pres = presence(z["notes"], z["sustain_t"], z["sustain_v"], t0 + ft)
    for k, ton, v, nxt in strikes(z["notes"], t0):
        k = int(k)
        if freqs[k, 0] < 120: continue
        fs = np.nonzero((ft - ton >= 0.085) & (ft - ton < 0.35) & (ft + NS / 2 / SR <= nxt))[0]
        if not len(fs): continue
        others = pres[fs].copy(); others[:, k] = False
        busy = (others.astype(np.float32) @ km) > 0  # [f, bins] bins in another present key's partial regions
        for j in range(NP):
            if lo[k, j] < 0: continue
            c = freqs[k, j] / df
            w = max(8, int(c * (2 ** (25 / 1200) - 1)))  # +-25 cents or 8 bins
            a, b = int(c) - w, int(c) + w + 1
            if b >= P.shape[1] or freqs[k, 0] / df < 2 * w + 2: continue
            free = ~busy[:, a:b].any(1)
            if not free.any(): continue
            seg = P[fs[free], a:b].sum(0)
            m = int(np.argmax(seg))
            if 0 < m < len(seg) - 1:
                y0, y1, y2 = np.log(seg[m - 1:m + 2] + 1e-30); d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
            else: d = 0
            peak = (a + m + d) * df
            off_s[k, j] += 1200 * np.log2(peak / freqs[k, j])
            in_s[k, j] += seg[lo[k, j] - a:hi[k, j] + 1 - a].sum() / seg.sum()
            n[k, j] += 1
ok = n >= 3
off = np.where(ok, off_s / np.maximum(n, 1), np.nan); inside = np.where(ok, in_s / np.maximum(n, 1), np.nan)
# the fixed error table (first two knots, all training strikes)
idx, es, held = _split_rows(D)
g = D["gain"][D["o_row"]][:, None, None]
rec, ren, fl = (D[k].astype(np.float32) for k in ("o_rec", "o_ren", "o_fl"))
y = np.where(np.isfinite(rec) & (rec > fl + 10) & (ren + g > fl + 10), rec - ren - g, np.nan)[:, :2].mean(1)
key = D["ons"][:, 0].astype(int)
s = np.zeros((88, NP)); c = np.zeros((88, NP)); okk = np.isfinite(y)
np.add.at(s, key, np.where(okk, y, 0)); np.add.at(c, key, okk)
tab = np.where(c > 30, s / np.maximum(c, 1), np.nan)
both = ok & np.isfinite(tab)
print(f"cells: {both.sum()} (key, partial) with peaks and errors")
print(f"peak offset from the table: median |offset| {np.nanmedian(np.abs(off[both])):.1f} cents, 90th pct {np.nanpercentile(np.abs(off[both]), 90):.1f}")
print(f"share of the nearby power inside the region: median {np.nanmedian(inside[both]):.2f}, 10th pct {np.nanpercentile(inside[both], 10):.2f}")
print(f"correlation of the error with the inside share: {np.corrcoef(tab[both], inside[both])[0, 1]:.2f}; with |offset|: {np.corrcoef(tab[both], np.abs(off[both]))[0, 1]:.2f}")
for lo_, hi_, nm in ((0, 4, "p1-4"), (4, 10, "p5-10"), (10, 20, "p11-20"), (20, 48, "p21-48")):
    sel = both.copy(); sel[:, :lo_] = False; sel[:, hi_:] = False
    print(f"{nm}: |offset| median {np.nanmedian(np.abs(off[sel])):.1f} cents, inside median {np.nanmedian(inside[sel]):.2f}, error sd {np.nanstd(tab[sel]):.2f} dB, error sd where inside > 0.8: {np.nanstd(tab[sel & (inside > 0.8)]):.2f} dB (n {int((sel & (inside > 0.8)).sum())} of {int(sel.sum())})")

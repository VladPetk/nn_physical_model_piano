"""The partials' frequencies started close (the owner's go, 2026-12-04; runs/two_stage/rungH/freq).

The spectral search of the plan's D8 (runs/plan_checks/u8_tuning/u8_tuning.py: partials 1-8 below 5 kHz, a key's
offset from its first four) extended to every partial (cluster) of the bank below --fmax, against a fit's own
frequencies (rung G's: tune, inharm, shifts). Per piece and key: every strike's power spectrum over 0.05-0.8 s after
its MIDI onset (Hann, both channels in power, zero-padded to 2^17: bins of 0.18 Hz), at most 40 strikes per key (a
seeded random subset, no condition on what else sounds), the bin-wise median over the strikes in log power. Per
partial: the peak within +-W cents of the fit's frequency, W = min(40, 0.4 of the distance to the key's neighbouring
partial), kept if it is inside the window and stands 10 dB over the window's median. The deviation in cents, less the
piece's own pitch (the median of its kept deviations at partials 1-4 less the session's: decision), then the median
over the pieces where it is kept (--minp pieces or more).

    python scripts/stage2_freq.py search            # round 1's pieces of 2018 -> freq/search.npy, the table by partial
    python scripts/stage2_freq.py pianoteq          # the measure on Pianoteq's renders against the scaffold (its bias)
"""
import os, sys, json, time, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import soundfile as sf
import torch

from pianonn import stage2 as st2
import stage2_rung1 as r1
import stage2_loop as L
import stage2_reads as R
from pianonn import stage2_rows as rw

SR = st2.SR
NFFT = 1 << 17
W0, W1 = int(0.05 * SR), int(0.8 * SR)
NMAX = 40
OUT = "runs/two_stage/rungH/freq"
fb = np.arange(NFFT // 2 + 1) * SR / NFFT


def fit_partials(fit, dev):
    """{key: (f [C] Hz the clusters' mean frequency under the fit, n [C] partial numbers, kc [C] theta's index)}."""
    models, damp = r1.load_bank()
    th = L.init_theta_1c(models, damp, dev)
    if fit:
        R.load_state(fit, th, rw.RowParams(dev), [], dev)
    th.pitch = torch.zeros((), dtype=torch.float64, device=dev)
    lam = th.lam()
    out = {}
    for k in th.keys:
        f = (lam[k].imag * SR / (2 * np.pi)).cpu().numpy()
        mk = th.mode_kc[k].cpu().numpy()
        n2 = th.mode_n2[k].cpu().numpy()
        kcs = np.unique(mk)
        fc = np.array([f[mk == c].mean() for c in kcs])
        nn = np.array([np.sqrt(n2[mk == c][0]) for c in kcs])
        o = np.argsort(fc)
        out[k] = (fc[o], nn[o], kcs[o])
    return out, th


def peaks(logS, f, fmax):
    """[C] deviations in cents (nan where not kept) of one median log spectrum's peaks from the frequencies f (sorted)."""
    dv = np.full(len(f), np.nan)
    for i, fi in enumerate(f):
        if not (40.0 <= fi <= fmax):
            continue
        gap = min(fi - f[i - 1] if i > 0 else fi, f[i + 1] - fi if i + 1 < len(f) else fi)
        w = min(40.0, 0.4 * 1200 * np.log2(1 + gap / fi))
        lo, hi = np.searchsorted(fb, [fi * 2 ** (-w / 1200), fi * 2 ** (w / 1200)])
        seg = logS[lo:hi]
        if len(seg) < 7:
            continue
        j = int(np.argmax(seg))
        if j == 0 or j == len(seg) - 1 or seg[j] - np.median(seg) < np.log(10.0):
            continue
        a, b, c = seg[j - 1], seg[j], seg[j + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c)
        dv[i] = 1200 * np.log2((fb[lo + j] + d * SR / NFFT) / fi)
    return dv


def piece_devs(y, notes, PF, seed, fmax, dev, win):
    rng = np.random.default_rng(seed)
    Y = torch.as_tensor(y.T.copy(), device=dev)
    res = {}
    for key in sorted(PF):
        on = notes[notes[:, 0] == key, 1]
        st = (np.round(on * SR) + W0).astype(np.int64)
        st = st[st + (W1 - W0) <= y.shape[0]]
        if len(st) < 8:
            continue
        st = rng.permutation(st)[:NMAX]
        idx = torch.as_tensor(st, device=dev)[:, None] + torch.arange(W1 - W0, device=dev)[None, :]
        S = (torch.fft.rfft(Y[:, idx] * win, NFFT).abs() ** 2).sum(0)
        Lm = torch.log(S + 1e-30).median(0).values.cpu().numpy()
        res[key] = (peaks(Lm, PF[key][0], fmax), len(st))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--fit", default="runs/two_stage/rungG/fit.pt")
    ap.add_argument("--fmax", type=float, default=10000.0)
    ap.add_argument("--minp", type=int, default=3)
    ap.add_argument("--maxpieces", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log = L.logger(os.path.join(OUT, "log.txt"))
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    win = torch.hann_window(W1 - W0, device=dev, dtype=torch.float64)
    t0 = time.perf_counter()
    if a.cmd == "search":
        PF, th = fit_partials(a.fit, dev)
        d = [x for x in json.load(open("data/maestro24k/index.json")) if x["year"] == 2018 and "_R1_" in x["id"]]
        items = [(x["id"], "data/maestro24k/" + x["audio"], "data/maestro24k/" + x["midi"]) for x in d]
        label, name = f"round 1 of 2018 against {a.fit}", "search.npy"
    elif a.cmd == "pianoteq":
        PF, th = fit_partials("", dev)
        d = json.load(open("data/pianoteq/steinway_d_dry_music/index.json"))
        d = sorted(d, key=lambda x: x["id"])[::8][:12]
        items = [(x["id"], "data/pianoteq/steinway_d_dry_music/" + x["audio"], "data/pianoteq/steinway_d_dry_music/" + x["midi"]) for x in d]
        label, name = "Pianoteq's renders against the scaffold (the measure's own bias)", "pianoteq.npy"
    else:
        raise SystemExit(a.cmd)
    if a.maxpieces:
        items = items[:a.maxpieces]
    log(f"== the partials' frequencies by the spectral search: {label}; {len(items)} pieces, partials below {a.fmax:.0f} Hz ==")
    rows = {}
    for j, (pid, apath, mpath) in enumerate(items):
        y, sr = sf.read(apath, dtype="float64")
        assert sr == SR
        notes = np.load(mpath)["notes"].astype(np.float64)
        rows[pid] = piece_devs(y, notes, PF, j, a.fmax, dev, win)
        if j == 0 or (j + 1) % 10 == 0:
            log(f"   {j + 1}/{len(items)} {pid[-24:]}: {len(rows[pid])} keys; {time.perf_counter() - t0:.0f} s")
    # each piece's pitch: the median of its deviations at partials 1-4 over its keys, less the same over all pieces
    pp = {}
    for pid, r in rows.items():
        v = np.concatenate([dv[PF[k][1] <= 4.5] for k, (dv, n) in r.items()]) if r else np.zeros(0)
        v = v[np.isfinite(v)]
        pp[pid] = float(np.median(v)) if len(v) >= 20 else np.nan
    sess = float(np.nanmedian(list(pp.values())))
    log(f"   the pieces' pitch (the median deviation at partials 1-4): session {sess:+.2f} c; pieces less the session: median |.| "
        f"{np.nanmedian(np.abs(np.array(list(pp.values())) - sess)):.2f} c, range {np.nanmin(list(pp.values())) - sess:+.2f} to {np.nanmax(list(pp.values())) - sess:+.2f}")
    res = {}
    for k in sorted(PF):
        f, nn, kcs = PF[k]
        M = np.array([rows[pid][k][0] - (pp[pid] - sess) for pid in rows if k in rows[pid] and np.isfinite(pp[pid])])
        if len(M) == 0:
            continue
        cnt = np.isfinite(M).sum(0)
        med = np.full(len(f), np.nan)
        mad = np.full(len(f), np.nan)
        for c in range(len(f)):
            if cnt[c] >= a.minp:
                v = M[np.isfinite(M[:, c]), c]
                med[c] = np.median(v)
                mad[c] = np.median(np.abs(v - med[c]))
        res[k] = {"f": f, "n": nn, "kc": kcs, "dev": med, "mad": mad, "pieces": cnt, "npieces": len(M)}
    np.save(os.path.join(OUT, name), {"res": res, "pitch": pp, "session": sess, "fit": a.fit}, allow_pickle=True)
    # the table: by key range and partial number
    log("   the deviation from the fit by key range and partial number: median over (key, partial) of the deviation (c), of its "
        "magnitude, 90 % of the magnitude | the pieces' scatter (median MAD, c) | kept partials of those below the limit")
    for lo, hi in ((21, 36), (36, 48), (48, 60), (60, 72), (72, 84), (84, 109)):
        for n0, n1 in ((1, 4), (5, 8), (9, 16), (17, 32), (33, 400)):
            dv, md, tot = [], [], 0
            for k in res:
                if lo <= k < hi:
                    m = (res[k]["n"] >= n0) & (res[k]["n"] <= n1) & (res[k]["f"] <= a.fmax)
                    tot += int(m.sum())
                    ok = m & np.isfinite(res[k]["dev"])
                    dv += res[k]["dev"][ok].tolist()
                    md += res[k]["mad"][ok].tolist()
            if len(dv) >= 5:
                dv = np.array(dv)
                log(f"      keys {lo}-{hi - 1}, partials {n0}-{n1}: {np.median(dv):+.2f}, {np.median(np.abs(dv)):.2f}, {np.percentile(np.abs(dv), 90):.2f} | "
                    f"{np.median(md):.2f} | {len(dv)} of {tot}")
    log(f"   ({a.cmd}: {time.perf_counter() - t0:.0f} s) -> {os.path.join(OUT, name)}")


if __name__ == "__main__":
    main()

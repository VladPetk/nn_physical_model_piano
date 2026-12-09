"""The night's step 5, part 1 (docs/night_spec.md 1, 2; built 2026-12-07): the tables from the store, on the CPU.

    CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe scripts/night1_tables.py tables [--run runs/player/night1]
        [--store store] [--first auto|with|without]

From what scripts/night1.py stored per strike (its solved amplitudes at the MIDI's time, the EM's power statistic per
partial, its key, velocity and piece):
1. each strike's time: per key below 84 the strikes lined up on their partials' phases (rung H's search,
   scripts/stage2_sig.py align: a pattern per key, each strike's offset within +-12.5 ms, its weight
   0.02 (offset / 4 ms)^2); keys 84 and up are not placed (N11);
2. each strike's coordinate per partial along the scaffold's principal pattern of that partial at its velocity
   (pianonn/stage2_sig.py: x_c = sum over the partial's modes of conj(e1 / sqrt(w1)) exp(-lg0 / 2) a(d)), at its
   found time (keys 84 and up: at the MIDI's time; the coordinate's phase there is not used, N11);
3. per key, partial and velocity 1..127: the pattern n (the mean coordinate), the power P (the mean of the EM
   statistic times the partial's modes: the coordinate's mean square plus the posterior's), the pattern's share
   s = |n|^2 / P; each a local fit along velocity (a Gaussian kernel), its width per key and partial chosen from
   WIDTHS by the coordinates' error on pieces left out (ten folds of pieces), a partial with under MIN_CV strikes
   taking its key's width (N15: "tied toward the key's own");
4. how much of each pattern is kept: its scatter across the ten folds' fits (plan D9): n x max(0, 1 - v / |n|^2),
   v the folds' variance of the mean over the number of folds;
5. the mean lag per key and velocity (keys 84 and up: the nearest key below 84 at the same velocity, N11);
6. the strike's own context (plan D4): per key and partial, the log power's shift with the sustain pedal down
   (CC64 >= 64), the soft pedal down (CC67 >= 64) and a re-strike (the key's previous note still sounding at the
   onset), a ridge fit over the key's strikes with the velocity fit as offset, the ridge set on left-out folds.
The strikes solved before the ring was held enter or not as N12 says (--first auto: the tables with and without
them are compared within the folds' scatter).
7. (added 2026-12-07 for round 1, docs/night_spec.md 12) the strike in company (section 3, N4 (a)): per key and
   partial, the log power's shifts with each other key struck within 50 ms and each other key still sounding, a ridge
   fit on what the velocity fit and the context leave, the ridge set on left-out folds, against the same fit with
   the company dealt among the key's strikes at random (the shuffled floor). Not in it: the dampers of a silent key
   lifted by the pedal (the same column for every key, so the pedal's context holds it) and the pattern's shift with
   a free key.
--fold_sec S: the folds are made of S-second stretches of the pieces, not of pieces (the planted case: two pieces).
--session X: the start from the pieces whose id holds X (a start per session, M9).
"""
import argparse, glob, json, math, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import stage2 as st2, stage2_ctx as sc, stage2_seg as sg
import stage2_rung1 as r1

SR = st2.SR
WIDTHS = (4.0, 8.0, 16.0, 32.0, 64.0)       # velocity units (decision: a grid; the plan's local fit)
MIN_CV = 30                                 # strikes (decision)
NFOLD = 10                                  # plan D9 via the spec 2: ten folds of the training pieces
TOP_KEY = 84                                # N11
MAXLAG_MS = 12.5                            # rung H's
LAM_T = 0.02                                # rung H's weight of (offset / 4 ms)^2
MAXN_PATTERN = 400                          # strikes a key's pattern is made from (decision: memory, CPU)
WPOW = 1.0                                  # the partials' weights in the time search: |z| ** WPOW (rung H's: 1; T5 tries others)


def logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, "a", encoding="utf-8")

    def log(s=""):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


# ================================================================ the store

def load_store(d, first="auto", like=None):
    """Every stored strike: a dict of arrays, and per (piece, key) the modes' lam and clusters. like: a store directory
    whose pieces alone are read (step 3b's pair: the pass's own solve of the same 100 min)."""
    S = {k: [] for k in ("piece", "note", "key", "vel", "t_midi", "on", "held", "sus", "soft", "restrike", "unit")}
    amp, em, lam, kc = [], [], {}, {}
    pieces = []
    only = None
    if like:
        only = {os.path.basename(f) for f in glob.glob(os.path.join(like, "*.npy")) if not f.endswith("_resid.npy")}
    for f in sorted(glob.glob(os.path.join(d, "*.npy"))):
        if f.endswith("_resid.npy") or (only is not None and os.path.basename(f) not in only):
            continue
        r = np.load(f, allow_pickle=True).item()
        # strikes from windows whose solve did not converge are left out (decision, 2026-12-07: a window of
        # Recital1-3 AUDIO_03 --2 at 439 s went to 6,000 iterations, residual 2e+01, +42 dB left)
        bad = [(w[0], w[1]) for w in r["win"] if not (np.isfinite(w[5]) and w[4] <= 1e-3 and w[5] <= 0.0)]
        if bad:
            on_ = np.asarray(r["on"])
            keep = np.ones(len(on_), bool)
            for w0, w1 in bad:
                keep &= ~((on_ >= w0) & (on_ < w1))
            for k_ in ("note", "key", "vel", "t_midi", "on", "amp", "em"):
                r[k_] = [x for x, kp in zip(r[k_], keep) if kp]
            print(f"   {r['pid'][-24:]}: {len(bad)} window(s) not converged, {int((~keep).sum())} strikes left out")
        pi = len(pieces)
        pieces.append(r)
        n = len(r["note"])
        notes = np.asarray(r["notes"])
        z = r["z"]
        t = np.asarray(r["t_midi"], float)
        S["piece"].append(np.full(n, pi)); S["note"].append(np.asarray(r["note"])); S["key"].append(np.asarray(r["key"]))
        S["vel"].append(np.asarray(r["vel"])); S["t_midi"].append(t); S["on"].append(np.asarray(r["on"]))
        S["held"].append(np.full(n, bool(r.get("ring_held", True))))
        S.setdefault("unit", []).append(np.full(n, pi))
        S["sus"].append(sc.step_value(z.get("sustain_t", np.zeros(0)), z.get("sustain_v", np.zeros(0)), t))
        S["soft"].append(sc.step_value(z.get("soft_t", np.zeros(0)), z.get("soft_v", np.zeros(0)), t))
        ends = np.asarray(r["ends"])
        rs = np.zeros(n, bool)
        for i, (j, k) in enumerate(zip(r["note"], r["key"])):
            prev = np.nonzero((notes[:, 0] == k) & (notes[:, 1] < notes[j, 1]))[0]
            if len(prev):
                p = prev[np.argmax(notes[prev, 1])]
                rs[i] = ends[p] > notes[j, 1]
        S["restrike"].append(rs)
        amp += list(r["amp"])
        em += list(r["em"])
        for k in r["lam"]:
            lam[(pi, k)] = r["lam"][k]
            kc[k] = r["kc"][k]
    S = {k: np.concatenate(v) if v else np.zeros(0) for k, v in S.items()}
    return S, amp, em, lam, kc, pieces


# ================================================================ 1. the strikes' times

def partial_values(amp, lamv, clu, d):
    """[nd, C]: the partials' values at the onset moved by d samples (scripts/stage2_sig.py partial_values)."""
    ids = np.unique(clu)
    rot = amp[None, :] * torch.exp(lamv[None, :] * d[:, None])
    return torch.stack([rot[:, torch.as_tensor(clu == c)].sum(1) for c in ids], 1)


def align_key(idx, S, amp, lam, kc_k, rng, use=None):
    """rung H's alignment (scripts/stage2_sig.py align) for one key's strikes: the pattern from at most MAXN_PATTERN
    strikes (four starts, the best kept), then every strike aligned to it. Returns the offsets (ms) and each strike's
    match. use: per partial (np.unique(kc_k)'s order) whether it takes part (the split reading); all by default."""
    ml = int(round(MAXLAG_MS * 1e-3 * SR))
    dgrid = torch.arange(-ml * 2, ml * 2 + 1, dtype=torch.float64) / 2.0                 # half-sample steps
    sig = 4e-3 * SR
    pen = LAM_T * (dgrid / sig) ** 2
    clu = kc_k
    um = torch.ones(len(np.unique(clu)), dtype=torch.float64) if use is None else torch.as_tensor(np.asarray(use, float))
    def phasors(ix):
        U, Wt = [], []
        for i in ix:
            Z = partial_values(torch.as_tensor(amp[i]), torch.as_tensor(lam[(int(S["piece"][i]), int(S["key"][i]))]), clu, dgrid)
            U.append((Z / (Z.abs() + 1e-300)).to(torch.complex64))
            z0 = Z[len(dgrid) // 2].abs() ** WPOW * um
            Wt.append((z0 / (z0.sum() + 1e-300)).to(torch.float32))
        return torch.stack(U), torch.stack(Wt)
    sel = idx if len(idx) <= MAXN_PATTERN else np.sort(rng.choice(idx, MAXN_PATTERN, replace=False))
    U, Wt = phasors(sel)
    n, nd, C = U.shape
    c0 = nd // 2
    best = None
    for ref in rng.choice(n, min(4, n), replace=False):
        m = U[ref, c0].clone()
        for it in range(10):
            sc_ = torch.real(torch.einsum("sdc,sc,c->sd", U, Wt.to(U.dtype), torch.conj(m))) - pen[None, :].float()
            di = torch.argmax(sc_, 1)
            med = int(torch.median(di)) - c0
            di = torch.clamp(di - med, 0, nd - 1)
            Us = U[torch.arange(n), di]
            m = (Wt.to(U.dtype) * Us).sum(0) / (Wt.sum(0) + 1e-12)
        q = float(torch.real((Wt.to(U.dtype) * Us * torch.conj(m)).sum(1)).mean())
        if best is None or q > best[0]:
            best = (q, m)
    m = best[1]
    off = np.zeros(len(idx))
    rho = np.zeros(len(idx))
    for b0 in range(0, len(idx), 200):
        ix = idx[b0:b0 + 200]
        U, Wt = phasors(ix)
        sc_ = torch.real(torch.einsum("sdc,sc,c->sd", U, Wt.to(U.dtype), torch.conj(m))) - pen[None, :].float()
        di = torch.argmax(sc_, 1)
        off[b0:b0 + len(ix)] = (dgrid[di] / SR * 1e3).numpy()
        rho[b0:b0 + len(ix)] = torch.real((Wt.to(U.dtype) * U[torch.arange(len(ix)), di] * torch.conj(m)).sum(1)).numpy()
    off -= np.median(off)                                                                # the gauge: the key's median at 0
    return off, rho


# ================================================================ 2. the coordinates

_du = {}


def dual(models, k, v):
    """dual [K] (design order): per partial e1 / sqrt(w1) of the scaffold's covariance at (k, v)."""
    if (k, v) not in _du:
        D = sg.DesignLite(4 * st2.BLK, np.array([[k, 0.0, 0.05, v]], float), np.array([0.05]), models, {}, 1e-6, attack=False)
        Q = np.asarray(D.pinv2_orig(0))
        cl = np.asarray(D.kd[k]["cluster"])
        du = np.zeros(len(cl), complex)
        for c in np.unique(cl):
            ix = np.nonzero(cl == c)[0]
            Pc = 2.0 * np.linalg.inv(Q[np.ix_(ix, ix)])
            w, V = np.linalg.eigh((Pc + Pc.conj().T) / 2)
            e = V[:, -1]
            e = e * np.exp(-1j * np.angle(e.sum() if abs(e.sum()) > 1e-9 else e[np.argmax(np.abs(e))]))
            du[ix] = e / np.sqrt(max(float(w[-1]), 1e-300))
        _du[(k, v)] = (du, D.kd[k]["order"], Q)
    return _du[(k, v)]


def soft_lg0(models, th, k, v, soft):
    """lg0 per mode (design order): the soft pedal's w^gamma times its log ratio (theta's prior without the EM offset)."""
    if soft <= 0:
        return 0.0
    _, order, _ = dual(models, k, v)
    lr = sc.soft_log_ratio(models[k], k, v)[order]
    gam = float(torch.exp(th.soft_loggamma[st2.reg_of(k)]))
    return (soft / 127.0) ** gam * lr


def coordinates(S, amp, lam, kc, models, th, off_ms, Z=None):
    """[n] dicts {kc: complex coordinate} at each strike's found time; Z (a list) gets each strike's amplitudes at its
    found time with the soft pedal's ratio taken off (the bank's units)."""
    out = []
    for i in range(len(S["key"])):
        k, v = int(S["key"][i]), int(S["vel"][i])
        du, _, _ = dual(models, k, v)
        lg0 = soft_lg0(models, th, k, v, float(S["soft"][i]))
        d = off_ms[i] * 1e-3 * SR
        lv = lam[(int(S["piece"][i]), k)]
        a = amp[i] * np.exp(lv * d)
        x = np.conj(du) * np.exp(-0.5 * lg0) * a
        if Z is not None:
            Z.append(np.exp(-0.5 * lg0) * a)
        kk = kc[k]
        out.append({int(c): complex(x[kk == c].sum()) for c in np.unique(kk)})
    return out


# ================================================================ 3-5. the fits along velocity

VGRID = np.arange(1, 128, dtype=float)


def kfit(v, y, w, h, grid=VGRID):
    """Gaussian-kernel means of y (complex or real) at grid; weights w; also the kernel mass."""
    K = np.exp(-0.5 * ((grid[:, None] - v[None, :]) / h) ** 2) * w[None, :]
    m = K.sum(1)
    return (K @ y) / np.maximum(m, 1e-12), m


def cv_width(v, y, folds, widths=WIDTHS):
    """The width whose fit, made without a fold's pieces, predicts that fold's strikes best (mean |error|^2)."""
    err = []
    for h in widths:
        e, n = 0.0, 0
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            if tr.sum() < 3 or te.sum() == 0:
                continue
            mu, m = kfit(v[tr], y[tr], np.ones(tr.sum()), h, grid=v[te])
            ok = m > 1e-3
            e += float(np.sum(np.abs(y[te][ok] - mu[ok]) ** 2)); n += int(ok.sum())
        err.append(e / n if n else np.inf)
    if not np.isfinite(err).any():
        return None, err
    return widths[int(np.argmin(err))], err


def tables(S, X, em, kc, models, log, sel):
    """Per key and partial: the width, the pattern n(v), the power P(v), the share s(v), the folds' scatter; per key the
    lag(v) is made outside."""
    out = {}
    folds_all = fold_ids(S)
    for k in sorted(set(S["key"][sel].tolist())):
        ix = np.nonzero(sel & (S["key"] == k))[0]
        if len(ix) < 4:
            continue
        cls = sorted(set(c for i in ix for c in X[i]))
        v = S["vel"][ix].astype(float)
        folds = folds_all[ix]
        rows = {}
        hs = {}
        for c in cls:
            ok = np.array([c in X[i] and em[i] is not None and c in em[i] for i in ix])
            if ok.sum() < 4:
                continue
            y = np.array([X[i][c] for i in ix[ok]])
            nm = int(np.sum(kc[k] == c))
            p = np.array([em[i][c] * nm for i in ix[ok]])                    # the partial's power, prior units
            h, err = cv_width(v[ok], y, folds[ok]) if ok.sum() >= MIN_CV and len(np.unique(folds[ok])) >= 2 else (None, None)
            rows[c] = (ok, y, p, h)
            if h is not None:
                hs[c] = h
        hk = float(np.exp(np.median(np.log(list(hs.values()))))) if hs else 16.0
        for c, (ok, y, p, h) in rows.items():
            h = h if h is not None else hk
            n_, m = kfit(v[ok], y, np.ones(ok.sum()), h)
            P_, _ = kfit(v[ok], p, np.ones(ok.sum()), h)
            # the folds' scatter of the mean (plan D9)
            fm = []
            for f in np.unique(folds[ok]):
                tr = folds[ok] != f
                if tr.sum() >= 3:
                    fm.append(kfit(v[ok][tr], y[tr], np.ones(tr.sum()), h)[0])
            if len(fm) >= 2:
                fm = np.array(fm)
                var = np.var(fm, 0) * (len(fm) - 1)                          # the jackknife's variance of the mean
            else:
                var = np.full(len(VGRID), np.inf)
            keep = np.clip(1 - var / np.maximum(np.abs(n_) ** 2, 1e-30), 0, 1)
            out[(k, c)] = {"h": h, "n": n_ * keep, "n_raw": n_, "keep": keep, "P": P_, "mass": m, "nstrikes": int(ok.sum())}
    return out


def set_units(S, fold_sec):
    """The folds' units: pieces, or (fold_sec > 0) stretches of fold_sec seconds of them."""
    S["unit"] = S["piece"].astype(np.int64) * 100000 + (np.floor(S["t_midi"] / fold_sec).astype(np.int64) if fold_sec > 0 else 0)


def fold_ids(S):
    u = np.unique(S["unit"])
    perm = np.random.default_rng(5).permutation(u)
    fold_of = {int(p): i % NFOLD for i, p in enumerate(perm)}
    return np.array([fold_of[int(p)] for p in S["unit"]])


def lags(S, off, sel, log):
    """Per key below 84 and velocity: the mean offset (ms) as a kernel fit (width 12); keys 84 and up: the nearest key
    below 84 at the same velocity (N11)."""
    L = {}
    for k in sorted(set(S["key"][sel].tolist())):
        if k >= TOP_KEY:
            continue
        ix = np.nonzero(sel & (S["key"] == k))[0]
        if len(ix) < 6:
            continue
        mu, m = kfit(S["vel"][ix].astype(float), off[ix], np.ones(len(ix)), 12.0)
        L[k] = mu
    below = sorted(L)
    for k in range(TOP_KEY, 109):
        if below:
            L[k] = L[max(kk for kk in below if kk < TOP_KEY)]
    return L


def share_reading(S, X, T, sel, folds_all, lam, log, label):
    """The pattern's share on strikes of pieces left out of its fit (rung H's reading): per (key, partial) and fold,
    the pattern from the other folds at each held-out strike's velocity; share = 1 - sum |x - n|^2 / sum |x|^2 over the
    held-out strikes; the floor: the same with every strike's coordinate turned by a random phase before the fit.
    By key range and by the partial's frequency (the key's lam at the strike's piece)."""
    rng = np.random.default_rng(9)
    rows = []
    for (k, c), t in T.items():
        ix = np.nonzero(sel & (S["key"] == k))[0]
        ok = np.array([c in X[i] for i in ix])
        ix = ix[ok]
        if len(ix) < 30:
            continue
        x = np.array([X[i][c] for i in ix])
        xr = x * np.exp(2j * np.pi * rng.random(len(x)))
        v = S["vel"][ix].astype(float)
        fo = folds_all[ix]
        num = num0 = den = 0.0
        for f in np.unique(fo):
            tr, te = fo != f, fo == f
            if tr.sum() < 10:
                continue
            n_, _ = kfit(v[tr], x[tr], np.ones(tr.sum()), t["h"], grid=v[te])
            n0, _ = kfit(v[tr], xr[tr], np.ones(tr.sum()), t["h"], grid=v[te])
            num += float(np.sum(np.abs(x[te] - n_) ** 2)); num0 += float(np.sum(np.abs(xr[te] - n0) ** 2)); den += float(np.sum(np.abs(x[te]) ** 2))
        if den <= 0:
            continue
        p0 = int(S["piece"][ix[0]])
        lv = lam.get((p0, k))
        rows.append((k, c, 1 - num / den, 1 - num0 / den, den))
    if not rows:
        return
    R_ = np.array([(r[0], r[2], r[3], r[4]) for r in rows])
    log(f"   the pattern's share on held-out folds ({label}; per (key, partial), weighted by the coordinates' energy) against its floor (random phases):")
    for lo, hi in ((21, 48), (48, 60), (60, 72), (72, 84), (84, 109)):
        m = (R_[:, 0] >= lo) & (R_[:, 0] < hi)
        if m.any():
            w = R_[m, 3]
            log(f"      keys {lo}-{hi - 1}: {np.sum(w * R_[m, 1]) / w.sum():.3f} against {np.sum(w * R_[m, 2]) / w.sum():.3f} ({int(m.sum())} (key, partial)s)")


def partial_ranks(kc, lam):
    """Per key: each partial's frequency rank within the key (1 = lowest), in np.unique(kc[k])'s order."""
    out = {}
    for k in kc:
        pk = next((p for (p, kk) in lam if kk == k), None)
        if pk is None:
            continue
        ids = np.unique(kc[k])
        fr = np.array([np.mean(np.abs(np.imag(lam[(pk, k)]))[kc[k] == c]) for c in ids])
        out[k] = np.argsort(np.argsort(fr)) + 1
    return out


def _held_out_share(S, X, T, sel, folds_all, want):
    """Per (key, partial) in want (a set): rung H's held-out share at the times X was made at: (key, partial, share,
    energy)."""
    rows = []
    for (k, c), t in T.items():
        if (k, c) not in want:
            continue
        ix = np.nonzero(sel & (S["key"] == k))[0]
        ix = ix[np.array([c in X[i] for i in ix], bool)] if len(ix) else ix
        if len(ix) < 30:
            continue
        x = np.array([X[i][c] for i in ix])
        v = S["vel"][ix].astype(float)
        fo = folds_all[ix]
        num = den = 0.0
        for f in np.unique(fo):
            tr, te = fo != f, fo == f
            if tr.sum() < 10:
                continue
            n_, _ = kfit(v[tr], x[tr], np.ones(tr.sum()), t["h"], grid=v[te])
            num += float(np.sum(np.abs(x[te] - n_) ** 2)); den += float(np.sum(np.abs(x[te]) ** 2))
        if den > 0:
            rows.append((k, c, 1 - num / den, den))
    return rows


def split_reading(S, amp, lam, kc, models, th, T, sel, folds_all, log, label, null=False, seed=11):
    """The pattern's reading that a time search cannot make (the round after stage 0, T2): the strikes' times from
    the odd partials (by frequency within the key), the held-out share read on the even ones, then the other way
    round; each partial read once, from times it took no part in. null: each strike's partials turned by independent
    random phases before the time search (no pattern exists; known answer 0.00 +- 0.02). A lower bound: it reads as
    much pattern as the times allow. Keys TOP_KEY and up are read at the MIDI's times. Returns rows (key, partial,
    rank, share, energy)."""
    rk = partial_ranks(kc, lam)
    A = amp
    if null:
        rg = np.random.default_rng(seed)
        A = []
        for i in range(len(S["key"])):
            cl = kc[int(S["key"][i])]
            ids = np.unique(cl)
            A.append(amp[i] * np.exp(2j * np.pi * rg.random(len(ids)))[np.searchsorted(ids, cl)])
    rng = np.random.default_rng(3)
    rows = []
    rho_all = []
    for par in (1, 0):                                   # times from the odd partials, read on the even; then turned
        off = np.zeros(len(S["key"]))
        for k in sorted(set(S["key"][sel].tolist())):
            if k >= TOP_KEY or k not in rk:
                continue
            idx = np.nonzero(sel & (S["key"] == k))[0]
            if len(idx) < 12:
                continue
            off[idx], rho = align_key(idx, S, A, lam, kc[k], rng, use=(rk[k] % 2 == par))
            rho_all.append(rho)
        X = coordinates(S, A, lam, kc, models, th, off)
        want = {(k, int(c)) for k in rk for c, r_ in zip(np.unique(kc[k]), rk[k]) if r_ % 2 != par}
        for k_, c_, sh, den in _held_out_share(S, X, T, sel, folds_all, want):
            rows.append((k_, c_, int(rk[k_][list(np.unique(kc[k_])).index(c_)]), sh, den))
    R = np.array(rows, float) if rows else np.zeros((0, 5))
    rho_m = float(np.median(np.concatenate(rho_all))) if rho_all else float("nan")
    parts = []
    for lo, hi in ((21, 48), (48, 60), (60, 72), (72, 84), (84, 109)):
        m = (R[:, 0] >= lo) & (R[:, 0] < hi)
        if m.any():
            w = R[m, 4]
            m8 = m & (R[:, 2] <= 8)
            parts.append(f"{lo}-{hi - 1}: {np.sum(w * R[m, 3]) / w.sum():+.3f} ({int(m.sum())}; partials 1-8 "
                         f"{(np.sum(R[m8, 4] * R[m8, 3]) / R[m8, 4].sum()) if m8.any() else float('nan'):+.3f})")
    log(f"   the split reading{' (NULL: phases turned before the time search)' if null else ''} ({label}; held-out share, weighted by energy; "
        f"keys 84 and up at the MIDI's times; the match median {rho_m:.2f}): " + "; ".join(parts))
    return R


def spread_shapes(S, Z, kc, models, T, sel):
    """Per (key, partial): the spread's shape over the partial's modes as measured (plan D3, form B): the mean over the
    strikes of r r^H / (r^H P_v^-1 r), r the strike's amplitudes less the pattern at its velocity, P_v the scaffold's
    prior at its velocity (so a draw from it at Mahalanobis power 1 on average)."""
    acc, cnt = {}, {}
    for i in np.nonzero(sel)[0]:
        k, v = int(S["key"][i]), int(S["vel"][i])
        du, _, Q = dual(models, k, v)
        mk = kc[k]
        u = np.zeros(len(du), complex)
        for c in np.unique(mk):
            T_ = T.get((k, int(c)))
            if T_ is None:
                continue
            ix = np.nonzero(mk == c)[0]
            Pinv = 0.5 * Q[np.ix_(ix, ix)]
            # u = sqrt(w1) e1 = P e1 / sqrt(w1)... from du = e1 / sqrt(w1): u = w1 du, w1 = 1 / (du^H Pinv du) per partial
            d_ = du[ix]
            w1 = 1.0 / max(float(np.real(np.conj(d_) @ Pinv @ d_)), 1e-300)
            r = Z[i][ix] - complex(T_["n"][v - 1]) * w1 * d_
            q = float(np.real(np.conj(r) @ Pinv @ r))
            if q <= 0:
                continue
            key = (k, int(c))
            acc[key] = acc.get(key, 0) + np.outer(r, np.conj(r)) / q
            cnt[key] = cnt.get(key, 0) + 1
    return {key: acc[key] / cnt[key] for key in acc if cnt[key] >= 10}


# ================================================================ 6. the strike's own context

def context_fit(S, em, kc, tabs, sel, folds_all):
    """Per key and partial: the log power's shifts with the sustain pedal down, the soft pedal down and a re-strike,
    ridge-fitted with the velocity fit as offset; the ridge from (0.1, 1, 10, 100) by the folds' error."""
    out = {}
    for k in sorted(set(S["key"][sel].tolist())):
        ix = np.nonzero(sel & (S["key"] == k))[0]
        for (kk, c), T in tabs.items():
            if kk != k:
                continue
            ok = np.array([em[i] is not None and c in em[i] for i in ix])
            if ok.sum() < 30:
                continue
            ii = ix[ok]
            nm = int(np.sum(kc[k] == c))
            y = np.log(np.maximum([em[i][c] * nm for i in ii], 1e-30)) - np.log(np.maximum(T["P"][S["vel"][ii] - 1], 1e-30))
            Xd = np.stack([S["sus"][ii] >= 64, S["soft"][ii] >= 64, S["restrike"][ii]], 1).astype(float)
            fo = folds_all[ii]
            best = None
            for lam_r in (0.1, 1.0, 10.0, 100.0):
                e = 0.0
                for f in np.unique(fo):
                    tr, te = fo != f, fo == f
                    A = Xd[tr].T @ Xd[tr] + lam_r * np.eye(3)
                    b = np.linalg.solve(A, Xd[tr].T @ (y[tr] - y[tr].mean()))
                    e += float(np.sum((y[te] - y[tr].mean() - Xd[te] @ b) ** 2))
                if best is None or e < best[0]:
                    best = (e, lam_r)
            lam_r = best[1]
            b = np.linalg.solve(Xd.T @ Xd + lam_r * np.eye(3), Xd.T @ (y - y.mean()))
            out[(k, c)] = {"shift": b, "ridge": lam_r, "n": [int(Xd[:, j].sum()) for j in range(3)]}
    return out


# ================================================================ 7. the strike in company (section 3, N4 (a))

def company_rows(S, pieces, sel):
    """Per strike in sel: {(j, "struck"): 1} for each other key j with an onset within 50 ms of it, and
    {(j, "ringing"): 1} for each other key j struck 50 ms or more before it and still sounding (its effective end,
    the pedal included, after the onset)."""
    rows = [None] * len(S["key"])
    for pi, r in enumerate(pieces):
        notes = np.asarray(r["notes"])
        ends = np.asarray(r["ends"])
        on, keys = notes[:, 1], notes[:, 0].astype(int)
        o = np.argsort(on, kind="stable")
        on_s = on[o]
        for i in np.nonzero(sel & (S["piece"] == pi))[0]:
            j0 = int(S["note"][i])
            t, k = on[j0], keys[j0]
            lo = np.searchsorted(on_s, t - 0.05, "left")
            hi = np.searchsorted(on_s, t + 0.05, "right")
            d = {}
            for q in o[lo:hi]:
                if keys[q] != k:
                    d[(int(keys[q]), "struck")] = 1.0
            lo2 = np.searchsorted(on_s, t - 60.0, "left")
            for q in o[lo2:lo]:
                if keys[q] != k and ends[q] > t:
                    d[(int(keys[q]), "ringing")] = 1.0
            rows[i] = d
    return rows


def company_fit(S, em, kc, tabs, ctx, sel, folds_all, rows, min_count=3):
    """Per (key, partial): the ridge fit of what the velocity fit and the context leave of the log power on the
    company's columns (those present 3 times or more), the ridge from (1, 10, 100, 1000) by the left-out folds'
    error; the held-out share explained against the same with the company rows dealt among the strikes at random."""
    out = {}
    rng = np.random.default_rng(17)
    for (k, c), T in tabs.items():
        ix = np.nonzero(sel & (S["key"] == k))[0]
        ok = np.array([em[i] is not None and c in em[i] for i in ix])
        if ok.sum() < 30:
            continue
        ii = ix[ok]
        nm = int(np.sum(kc[k] == c))
        y = np.log(np.maximum([em[i][c] * nm for i in ii], 1e-30)) - np.log(np.maximum(T["P"][S["vel"][ii] - 1], 1e-30))
        Xd = np.stack([S["sus"][ii] >= 64, S["soft"][ii] >= 64, S["restrike"][ii]], 1).astype(float)
        C = ctx.get((k, c))
        y = y - y.mean() - (Xd @ C["shift"] if C is not None else 0.0)
        cnt = {}
        for i in ii:
            for key_ in rows[i]:
                cnt[key_] = cnt.get(key_, 0) + 1
        cols = sorted(kk for kk, v in cnt.items() if v >= min_count)
        if not cols:
            continue
        ci = {kk: q for q, kk in enumerate(cols)}
        X = np.zeros((len(ii), len(cols)))
        for r_, i in enumerate(ii):
            for key_ in rows[i]:
                if key_ in ci:
                    X[r_, ci[key_]] = 1.0
        fo = folds_all[ii]

        def cv(Xm):
            best = None
            for lam_r in (1.0, 10.0, 100.0, 1000.0):
                e = 0.0
                for f in np.unique(fo):
                    tr, te = fo != f, fo == f
                    if tr.sum() < 10:
                        continue
                    mu = y[tr].mean()
                    b = np.linalg.solve(Xm[tr].T @ Xm[tr] + lam_r * np.eye(Xm.shape[1]), Xm[tr].T @ (y[tr] - mu))
                    e += float(np.sum((y[te] - mu - Xm[te] @ b) ** 2))
                if best is None or e < best[0]:
                    best = (e, lam_r)
            return best
        e0 = 0.0
        for f in np.unique(fo):
            tr, te = fo != f, fo == f
            if tr.sum() < 10:
                continue
            e0 += float(np.sum((y[te] - y[tr].mean()) ** 2))
        if e0 <= 0:
            continue
        e1, lam_r = cv(X)
        e2, _ = cv(X[rng.permutation(len(ii))])
        b = np.linalg.solve(X.T @ X + lam_r * np.eye(len(cols)), X.T @ (y - y.mean()))
        out[(k, c)] = {"coef": {kk: float(b[q]) for kk, q in ci.items()}, "count": {kk: cnt[kk] for kk in cols}, "ridge": lam_r,
                       "share": 1 - e1 / e0, "floor": 1 - e2 / e0, "n": len(ii)}
    return out


# ================================================================ the start (N5, N11)

PRE, POST, FADE = 0.030, 0.600, 0.150         # s (N5: 600 ms with a 150 ms fade; 30 ms before, start_fit's)
VNODES = np.arange(8, 128, 8, dtype=float)     # the start's velocity nodes (decision; linear between)


def top_offsets(S, amp, lam, kc, sel):
    """Keys 84 and up (N11): each strike lined up at the phase of its first partial (the lowest), whole periods free:
    the offset within half a period that brings the partial's phase to the key's mean (ms)."""
    off = np.zeros(len(S["key"]))
    for k in sorted(set(S["key"][sel].tolist())):
        if k < TOP_KEY:
            continue
        ix = np.nonzero(sel & (S["key"] == k))[0]
        if len(ix) < 6:
            continue
        kk = kc[k]
        z1, f1 = [], []
        for i in ix:
            lv = lam[(int(S["piece"][i]), k)]
            f = lv.imag * SR / (2 * np.pi)
            c0 = kk[np.argmin(f)]
            m = kk == c0
            z1.append(complex(amp[i][m].sum()))
            f1.append(float(np.mean(f[m])))
        z1 = np.array(z1)
        mean_ph = np.angle(np.sum(z1 / (np.abs(z1) + 1e-300) * np.abs(z1)))
        dph = np.angle(np.exp(1j * (mean_ph - np.angle(z1))))
        off[ix] = dph / (2 * np.pi * np.array(f1)) * 1e3
    return off


def smooth_f(x, f):
    """Mean over +-1/6 octave around each bin, at least +-100 Hz (start_fit.py's)."""
    h = np.maximum(100.0, f * (2 ** (1 / 6) - 1))
    lo = np.searchsorted(f, f - h, side="left")
    hi = np.searchsorted(f, f + h, side="right")
    cs = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, -1)], -1)
    return (cs[..., hi] - cs[..., lo]) / (hi - lo)


def cmd_start(a):
    """The start per key and velocity from what a solve leaves (N5): each strike's segment of PRE before to POST after
    its found time (the tables' offsets; keys 84 and up lined up on their first partial's phase, N11), stereo, at the
    microphones; per key a kernel mean along velocity at VNODES with the key's pattern width (the median of its
    partials' widths); weighted per frequency by how far it repeats on pieces it was not learned from (start_fit.py's
    keep weights, by piece: the per-frequency least-squares weight of the held-out strikes' segments on the mean from
    the other pieces, smoothed over 1/6 octave, shrunk by its standard error, in [0, 1]); a 150 ms fade at the end.
    The strikes are weighted equally (decision: the spec's weight by the predicted error variance is not in the store).
    Keys 84 and up: the start kept only if on held-out pieces it removes more than the same with the strikes' times
    swapped within the key (N11)."""
    log = logger(os.path.join(a.run, "start_log.txt"))
    t0 = time.perf_counter()
    T = np.load(os.path.join(a.run, a.tables), allow_pickle=True).item()
    S, amp, em, lam, kc, pieces = load_store(os.path.join(a.run, a.store))
    set_units(S, a.fold_sec)
    if a.session:                                    # a start per session (M9): that session's pieces only
        keep = np.array([a.session in pieces[int(p)]["pid"] for p in S["piece"]])
        S = {k: v[keep] for k, v in S.items()}
        amp = [x for x, kp in zip(amp, keep) if kp]
        em = [x for x, kp in zip(em, keep) if kp]
    # the found times: the tables' offsets are by strike of the tables' store; here by (piece id, note)
    off_t = {}
    st = T["strikes"]
    for i in range(len(st["key"])):
        off_t[(T["pieces"][int(st["piece"][i])], int(st["note"][i]))] = float(T["off_ms"][i])
    n = len(S["key"])
    off = np.array([off_t.get((pieces[int(S["piece"][i])]["pid"], int(S["note"][i])), 0.0) for i in range(n)])
    top = S["key"] >= TOP_KEY
    off[top] = top_offsets(S, amp, lam, kc, top)[top]
    npre, npost, nfade = int(PRE * SR), int(POST * SR), int(FADE * SR)
    Ls = npre + npost
    fade = np.ones(Ls)
    fade[-nfade:] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(nfade) + 0.5) / nfade)
    f = np.fft.rfftfreq(Ls, 1 / SR)
    res = {}
    for pi, r in enumerate(pieces):
        nm = r["pid"].replace("MIDI-Unprocessed_", "")
        res[pi] = np.load(os.path.join(a.run, a.store, nm + "_resid.npy"), mmap_mode="r")
    # each key's width: the median of its partials' widths in the tables
    hk = {}
    for (k, c), t in T["tables"].items():
        hk.setdefault(k, []).append(t["h"])
    out, keepw, info = {}, {}, {}
    for k in sorted(set(S["key"].tolist())):
        ix = np.nonzero(S["key"] == k)[0]
        segs, vel, pc = [], [], []
        for i in ix:
            tt = int(S["on"][i]) + int(round(off[i] * 1e-3 * SR)) - npre
            R_ = res[int(S["piece"][i])]
            if tt < 0 or tt + Ls > R_.shape[1]:
                continue
            segs.append(np.asarray(R_[:, tt:tt + Ls], np.float32))
            vel.append(float(S["vel"][i])); pc.append(int(S["unit"][i]))
        if len(segs) < 12:
            continue
        X = np.stack(segs).astype(np.float64)                                   # [n, 2, Ls]
        vel, pc = np.array(vel), np.array(pc)
        h = float(np.median(hk.get(k, [16.0])))
        Kw = np.exp(-0.5 * ((VNODES[:, None] - vel[None, :]) / h) ** 2)          # [V, n]
        W = np.einsum("vn,ncl->vcl", Kw, X) / np.maximum(Kw.sum(1), 1e-12)[:, None, None]
        # the keep weights by piece
        c_, d_, cc, cd, dd, cnt = (np.zeros(len(f)) for _ in range(6))
        for p in np.unique(pc):
            te = pc == p
            tr = ~te
            if tr.sum() < 6:
                continue
            Kt = np.exp(-0.5 * ((vel[te][:, None] - vel[tr][None, :]) / h) ** 2)
            M = np.einsum("tn,ncl->tcl", Kt, X[tr]) / np.maximum(Kt.sum(1), 1e-12)[:, None, None]   # each held-out strike's start
            Xr = np.fft.rfft(X[te] * fade, axis=-1)
            Xm = np.fft.rfft(M * fade, axis=-1)
            cs = smooth_f((Xr * Xm.conj()).real.sum(1), f)
            ds = smooth_f((np.abs(Xm) ** 2).sum(1), f)
            c_ += cs.sum(0); d_ += ds.sum(0); cc += (cs * cs).sum(0); cd += (cs * ds).sum(0); dd += (ds * ds).sum(0)
            cnt += te.sum()
        den = np.maximum(d_, 1e-300)
        aw = c_ / den
        var = (cc - 2 * aw * cd + aw * aw * dd) / den ** 2 * cnt / np.maximum(cnt - 1, 1)
        keep = np.where(aw > 0, aw * np.clip(1 - var / np.maximum(aw * aw, 1e-300), 0, None), 0.0).clip(0, 1) * (cnt >= 2)
        W = np.fft.irfft(np.fft.rfft(W * fade, axis=-1) * keep, n=Ls, axis=-1)
        # what it removes on the held-out strikes (by piece), and for keys 84 up against the times swapped within the key
        def removed(Xs):
            e0 = e1 = 0.0
            for p in np.unique(pc):
                te = pc == p
                tr = ~te
                if tr.sum() < 6:
                    continue
                Kt = np.exp(-0.5 * ((vel[te][:, None] - vel[tr][None, :]) / h) ** 2)
                M = np.einsum("tn,ncl->tcl", Kt, Xs[tr]) / np.maximum(Kt.sum(1), 1e-12)[:, None, None]
                M = np.fft.irfft(np.fft.rfft(M * fade, axis=-1) * keep, n=Ls, axis=-1)
                e0 += float((X[te][..., npre:npre + int(0.04 * SR)] ** 2).sum())
                e1 += float(((X[te] - M)[..., npre:npre + int(0.04 * SR)] ** 2).sum())
            return 1 - e1 / e0 if e0 > 0 else float('nan')
        rem = removed(X)
        sw = None
        if k >= TOP_KEY:
            rng = np.random.default_rng(k)
            # the times swapped within the key: each strike's segment cut at another strike's offset
            offs = off[ix].copy()
            rng.shuffle(offs)
            segs2 = []
            for j_, i in enumerate(ix):
                tt = int(S["on"][i]) + int(round(offs[j_] * 1e-3 * SR)) - npre
                R_ = res[int(S["piece"][i])]
                if tt < 0 or tt + Ls > R_.shape[1]:
                    continue
                segs2.append(np.asarray(R_[:, tt:tt + Ls], np.float32))
            if len(segs2) == len(segs):
                sw = removed(np.stack(segs2).astype(np.float64))
        play = (k < TOP_KEY) or (sw is not None and np.isfinite(rem) and rem > sw)
        out[k] = W.astype(np.float32)
        keepw[k] = keep.astype(np.float32)
        info[k] = {"n": len(segs), "h": h, "removed": rem, "swapped": sw, "play": bool(play)}
    log(f"== the start ({time.strftime('%Y-%m-%d %H:%M')}) from {a.run}/{a.store}: {len(info)} keys, {sum(v['n'] for v in info.values())} strikes; "
        f"{PRE * 1e3:.0f} ms before to {POST * 1e3:.0f} after the found time, a {FADE * 1e3:.0f} ms fade ({time.perf_counter() - t0:.0f} s) ==")
    for lo, hi in ((21, 48), (48, 60), (60, 72), (72, 84), (84, 109)):
        kk = [k for k in info if lo <= k < hi]
        if kk:
            log(f"   keys {lo}-{hi - 1}: {len(kk)} keys, {sum(info[k]['n'] for k in kk)} strikes; what it removes on held-out pieces' strikes' first 40 ms, "
                f"median over keys {100 * np.median([info[k]['removed'] for k in kk]):.1f} %" +
                (f"; with the times swapped within the key {100 * np.median([info[k]['swapped'] for k in kk if info[k]['swapped'] is not None]):.1f} %; played: "
                 f"{sum(info[k]['play'] for k in kk)} of {len(kk)}" if lo >= TOP_KEY and any(info[k]['swapped'] is not None for k in kk) else "") +
                f"; the keep weight median over keys at 0.5 / 2 / 5 kHz: " +
                " / ".join(f"{np.median([keepw[k][np.argmin(np.abs(f - fq))] for k in kk]):.2f}" for fq in (500, 2000, 5000)))
    np.save(os.path.join(a.run, a.out or f"start_{a.store}.npy"), {"w": out, "keep": keepw, "info": info, "vnodes": VNODES, "span": (PRE, POST, FADE)}, allow_pickle=True)
    log(f"   saved {os.path.join(a.run, a.out or f'start_{a.store}.npy')}")


# ================================================================ the command

def cmd_tables(a):
    log = logger(os.path.join(a.run, a.out.replace(".npy", "_log.txt") if getattr(a, "out_log", False) and a.out else "tables_log.txt"))
    t0 = time.perf_counter()
    models, damp = r1.load_bank()
    import stage2_loop as L
    th = L.init_theta_1c(models, damp, torch.device("cpu"))
    Sfit = torch.load("runs/two_stage/rungG/fit.pt", weights_only=False, map_location="cpu")
    for n_, v_ in Sfit["theta"].items():
        setattr(th, n_, v_)
    S, amp, em, lam, kc, pieces = load_store(os.path.join(a.run, a.store), like=os.path.join(a.run, a.like) if a.like else None)
    n = len(S["key"])
    log(f"== the tables ({time.strftime('%Y-%m-%d %H:%M')}): {a.run}/{a.store}: {len(pieces)} pieces, {n} strikes "
        f"({int(S['held'].sum())} solved after the ring was held) ==")
    rng = np.random.default_rng(3)
    jit = None
    if a.truth:                                        # the planted case (the round after stage 0, T3-T4)
        truth = np.load(a.truth, allow_pickle=True).item()
        jit = np.array([truth["jitter"][pieces[int(p)]["pid"]][int(j)] for p, j in zip(S["piece"], S["note"])], float)   # ms
        if a.jitter_scale != 1.0:                      # T4's ladder: the stored amplitudes moved as if the scatter were scaled
            for i in range(n):
                lv = lam[(int(S["piece"][i]), int(S["key"][i]))]
                amp[i] = amp[i] * np.exp(lv * (1.0 - a.jitter_scale) * jit[i] * 1e-3 * SR)
            jit = jit * a.jitter_scale
        log(f"   the planted scatter scaled by {a.jitter_scale:.2f}: sd {np.std(jit):.2f} ms; the times {a.times}")
    # 1. the times
    off = np.zeros(n)
    rho = np.full(n, np.nan)
    for k in sorted(set(S["key"].tolist())):
        if k >= TOP_KEY:
            continue
        idx = np.nonzero(S["key"] == k)[0]
        if len(idx) < 12:
            continue
        if a.times == "found":
            off[idx], rho[idx] = align_key(idx, S, amp, lam, kc[k], rng)
        elif a.times == "planted":                     # T3's known answer: the planted times, each key's median at 0 (the gauge)
            off[idx], rho[idx] = jit[idx] - np.median(jit[idx]), 1.0
        else:                                          # the MIDI's
            rho[idx] = 1.0
    ok = np.isfinite(rho)
    log(f"   1. the strikes' times: {int(ok.sum())} strikes of {len(set(S['key'][ok].tolist()))} keys placed; offsets sd {np.std(off[ok]):.2f} ms, "
        f"at the edge {100 * np.mean(np.abs(off[ok]) >= MAXLAG_MS - 0.1):.1f} %; match median {np.nanmedian(rho):.2f} ({time.perf_counter() - t0:.0f} s)")
    # 2. the coordinates
    Z = []
    X = coordinates(S, amp, lam, kc, models, th, off, Z)
    log(f"   2. the coordinates along the partials' patterns at the found times ({time.perf_counter() - t0:.0f} s)")
    set_units(S, a.fold_sec)
    folds_all = fold_ids(S)
    res = {}
    for lab, sel in (("all", np.ones(n, bool)), ("held only", S["held"])):
        if sel.sum() < 10:
            continue
        T = tables(S, X, em, kc, models, log, sel)
        res[lab] = T
        sh = np.array([np.sum(np.abs(t["n"]) ** 2 * t["mass"]) / max(np.sum(t["P"] * t["mass"]), 1e-30) for t in T.values()])
        log(f"   3-4. tables from {lab} strikes ({int(sel.sum())}): {len(T)} (key, partial)s; the widths " +
            ", ".join(f"{h:.0f}: {sum(1 for t in T.values() if t['h'] == h)}" for h in WIDTHS) +
            f"; the pattern's share after the folds' shrinkage, median over (key, partial) {np.median(sh):.3f} (quartiles "
            f"{np.quantile(sh, 0.25):.3f}-{np.quantile(sh, 0.75):.3f})")
    # N12: with and without the first third's strikes
    if "held only" in res:
        A, B = res["all"], res["held only"]
        d, sc_ = [], []
        for key_ in set(A) & set(B):
            m = np.minimum(A[key_]["mass"], B[key_]["mass"]) > 3
            if m.any():
                d.append(np.median(np.abs(A[key_]["n_raw"][m] - B[key_]["n_raw"][m])))
                sc_.append(np.median(np.sqrt(np.maximum(1 - A[key_]["keep"][m], 0)) * np.abs(A[key_]["n_raw"][m])))
        agree = np.median(d) <= np.median(sc_) if d else False
        log(f"   N12: the patterns with and without the first third's strikes differ by a median {np.median(d) if d else float('nan'):.3f} against the "
            f"folds' scatter {np.median(sc_) if sc_ else float('nan'):.3f}: {'they agree, all strikes kept' if agree else 'they do not agree: the strikes after the hold only'}")
        use = "all" if (agree or a.first == "with") and a.first != "without" else "held only"
    else:
        use = "all"
    T = res[use]
    sel = np.ones(n, bool) if use == "all" else S["held"]
    SR_ = {"reading": split_reading(S, amp, lam, kc, models, th, T, sel, folds_all, log, use),
           "null": split_reading(S, amp, lam, kc, models, th, T, sel, folds_all, log, use, null=True)}
    Lg = lags(S, off, sel, log)
    SH = spread_shapes(S, Z, kc, models, T, sel)
    log(f"   the spread's measured shape: {len(SH)} (key, partial)s with 10 strikes or more")
    C = context_fit(S, em, kc, T, sel, folds_all)
    sh = np.array([c["shift"] for c in C.values()]) if C else np.zeros((0, 3))
    log(f"   5. the lags: {len(Lg)} keys; median over keys and velocities {np.median(np.concatenate(list(Lg.values()))) if Lg else 0:+.2f} ms")
    if len(sh):
        log(f"   6. the strike's own context: {len(C)} (key, partial)s; the log power's shift (dB), median (quartiles): sustain pedal "
            + "; ".join(f"{nm_} {10 / np.log(10) * np.median(sh[:, j]):+.2f} ({10 / np.log(10) * np.quantile(sh[:, j], 0.25):+.2f} to {10 / np.log(10) * np.quantile(sh[:, j], 0.75):+.2f})"
                        for j, nm_ in enumerate(("down", "soft pedal down", "re-strike"))))
    rows = company_rows(S, pieces, sel)
    Cp = company_fit(S, em, kc, T, C, sel, folds_all, rows)
    if Cp:
        above = [v for v in Cp.values() if v["share"] > v["floor"]]
        allb = np.concatenate([np.abs(list(v["coef"].values())) for v in Cp.values() if v["coef"]]) if Cp else np.zeros(0)
        log(f"   7. the strike in company: {len(Cp)} (key, partial)s fitted; above the shuffled floor on left-out folds: {len(above)}; "
            f"the shifts' size (log power) median {np.median(allb):.3f}, 99 % {np.quantile(allb, 0.99):.3f} over {len(allb)} numbers")
    np.save(os.path.join(a.run, a.out or "tables.npy"), {"tables": T, "use": use, "lags": Lg, "context": C, "shapes": SH, "off_ms": off, "rho": rho,
                                                "company": Cp, "split": SR_,
                                                "strikes": {k: S[k] for k in ("piece", "note", "key", "vel", "t_midi")},
                                                "pieces": [p["pid"] for p in pieces]}, allow_pickle=True)
    log(f"   saved {os.path.join(a.run, a.out or 'tables.npy')} ({time.perf_counter() - t0:.0f} s)")


def cmd_step5(a):
    """Everything of step 5 that the store gives, in order (CPU): the tables from the pass; step 3b's pair (the tables
    from its 100 min at log -5.1, and from the pass's own solve of the same pieces); the start from each of the two
    solves of those 100 min (N5: the first is the player's)."""
    import copy
    runs = [("tables", dict(store="store", like="", out="tables.npy")),
            ("tables", dict(store="store_k51", like="", out="tables_k51.npy")),
            ("tables", dict(store="store", like="store_k51", out="tables_pass100.npy")),
            ("start", dict(store="store_k51", tables="tables_k51.npy", out="start_store_k51.npy")),
            ("start", dict(store="store", tables="tables_pass100.npy", out="start_store_pass100.npy"))]
    for cmd, kw in runs:
        b = copy.copy(a)
        for k_, v_ in kw.items():
            setattr(b, k_, v_)
        if cmd != "tables" and not os.path.exists(os.path.join(a.run, b.tables)):
            continue
        if not glob.glob(os.path.join(a.run, b.store, "*.npy")):
            print(f"   {b.store}: empty, skipped")
            continue
        {"tables": cmd_tables, "start": cmd_start}[cmd](b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--run", default="runs/player/night1")
    ap.add_argument("--store", default="store")
    ap.add_argument("--first", default="auto")
    ap.add_argument("--tables", default="tables.npy")
    ap.add_argument("--like", default="", help="tables: read only the pieces of this store (e.g. store_k51)")
    ap.add_argument("--out", default="")
    ap.add_argument("--fold_sec", type=float, default=0.0)
    ap.add_argument("--session", default="")
    ap.add_argument("--times", default="found", help="tables: found (the alignment), planted (needs --truth), midi")
    ap.add_argument("--truth", default="", help="the planted case's truth.npy")
    ap.add_argument("--jitter_scale", type=float, default=1.0, help="T4: the planted offsets in the amplitudes scaled")
    ap.add_argument("--out_log", action="store_true", help="tables: the log named after --out (runs side by side)")
    a = ap.parse_args()
    {"tables": cmd_tables, "start": cmd_start, "step5": cmd_step5}[a.cmd](a)


if __name__ == "__main__":
    main()

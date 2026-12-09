"""Stage 1 of the spectral-loss brief (2026-12-09): Pianoteq's single notes. Runs in runs/spec_loss/s1_<step>/.

    python scripts/spec_s1.py expect      # 1.1 the expected level against the average of many draws
    python scripts/spec_s1.py changes     # 1.2-1.3 the yardstick and the known changes, every set of looks, both floors
    python scripts/spec_s1.py timing      # 1.4 scattered times with the smear
    python scripts/spec_s1.py truth       # 1.5 the best score at the truth
    python scripts/spec_s1.py blind       # 1.6 power moved from the random part to the average
    python scripts/spec_s1.py pin         # 1.7 how tightly each look pins each number (no audio)
    python scripts/spec_s1.py recover     # 1.8 one key's numbers set wrong and fitted back
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402

OUT = "runs/spec_loss"
PRE = 2400                       # samples before the note-on kept (the takes' own lead)
DUR = 3.0                        # s after the note-on: the span the bank was grown on (grown_step3 --dur 3)
T1 = PRE + int(DUR * SR)
DB = math.log(10) / 10


def dev_():
    d = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    return d


# ---------------------------------------------------------------- 1.1

def draws_vs_expected(E, P, S, T, N, sigma2, seed, log, label, path=None, onsets=None):
    with torch.no_grad():
        Em = sm.expected(E, P, S, sigma2, path=None if path is None else torch.as_tensor(path, device=E.dev))
    sc = C.Scorer(E)
    rng = np.random.default_rng(seed)
    pools, keys = [], []
    tb = {li: sc.tbin(li, onsets) for li in sc.meta}
    for li in sc.meta:
        for o in range(8):
            for b in range(6):
                m = (sc.oct[li] == o) & (tb[li] == b) & sc.meta[li][3]
                if m.sum():
                    keys.append((li, o, b, m))
    t0 = time.perf_counter()
    for i in range(N):
        if path is None:
            y = sm.render_gpu(P, S, T, rng, sigma2, E.dev)
        else:
            y = sm.render_gpu(P, S, T, rng, 0.0, E.dev)
            from scipy.signal import oaconvolve
            y = oaconvolve(y, path)[:T] + rng.standard_normal(T) * math.sqrt(sigma2)
        A = sc.flat(E.audio(y))
        A = {li: v.cpu().numpy() for li, v in A.items()}
        pools.append([A[li][m].sum() for (li, o, b, m) in keys])
    pools = np.array(pools)
    fm = {li: v.cpu().numpy() for li, v in sc.flat(Em).items()}
    log(f"== 1.1 {label}: {N} draws ({time.perf_counter() - t0:.0f} s); per look, octave and time after the strike: the draws' mean level "
        f"over the expected (pooled over the bin's cells), its standard error, z ==")
    zs = []
    for j, (li, o, b, m) in enumerate(keys):
        e = fm[li][m].sum()
        mu, se = pools[:, j].mean(), pools[:, j].std(ddof=1) / math.sqrt(N)
        z = (mu - e) / max(se, 1e-300)
        zs.append(z)
        log(f"   {E.looks[li].name:7s} {sl.OCT_NAMES[o]:8s} {sl.TBIN_NAMES[b]:8s} cells {int(m.sum()):6d}: ratio {mu / e:7.4f} (se {se / e:.4f}) z {z:+5.1f}")
    zs = np.array(zs)
    log(f"   summary: {len(zs)} bins, z mean {zs.mean():+.2f}, sd {zs.std():.2f}, |z| > 3 in {int((np.abs(zs) > 3).sum())}; "
        f"largest |ratio - 1| where se < 0.01: " + (f"{np.max([abs(pools[:, j].mean() / fm[li][m].sum() - 1) for j, (li, o, b, m) in enumerate(keys) if pools[:, j].std() / math.sqrt(N) / fm[li][m].sum() < 0.01]):.4f}"
                                                     if any(pools[:, j].std() / math.sqrt(N) / fm[li][m].sum() < 0.01 for j, (li, o, b, m) in enumerate(keys)) else "none"))


def cmd_expect(a):
    dev = dev_()
    out = os.path.join(OUT, "s1_expect")
    log = C.logger(os.path.join(out, "log.txt"))
    looks = [sl.Look(n) for n in C.LOOK_NAMES]
    sig2 = 10 ** (-90 / 10)
    log(f"== 1.1 the expected level against draws ({time.strftime('%Y-%m-%d %H:%M')}); looks {', '.join(l.name for l in looks)}; floor -90 dBFS ==")
    for l in looks:
        log(f"   look {l.name}: {len(l.fc)} filters {l.fc[0]:.1f}-{l.fc[-1]:.0f} Hz, {l.ncells_per_s():.0f} cells/s, hops "
            f"{int(l.hop.min())}-{int(l.hop.max())} samples, cell weights {l.weight.min():.2f}-{l.weight.max():.2f}")
    # (a) one note, the scaffold (zero mean) with its start
    E = sl.Engine(looks, T1, dev)
    S = sm.Strikes([60], [80], [PRE])
    P = sm.Params([60], dev)
    draws_vs_expected(E, P, S, T1, a.n, sig2, 1, log, "key 60 v80, the scaffold (zero mean, the start)", onsets=[PRE / SR])
    # (b) a non-zero mean: each partial's principal pattern at half its power, a fixed phase per partial
    kd = sm.key_data(57)
    S = sm.Strikes([57], [70], [PRE])
    P = sm.Params([57], dev)
    rng = np.random.default_rng(3)
    mu = np.zeros(len(kd.f), complex)
    g = kd.gscale(70)
    for ci, c in enumerate(kd.clusters):
        ix, L0 = kd.mix[c]
        w, V = np.linalg.eigh(kd.m.C0[c])
        mu[ix] = math.sqrt(0.5 * g[ci] * max(w[-1], 0)) * V[:, -1] * np.exp(2j * np.pi * rng.random())
    P.mu = {0: mu}
    draws_vs_expected(E, P, S, T1, a.n, sig2, 2, log, "key 57 v70 with a mean (each partial's main pattern at half its power) and the start",
                      onsets=[PRE / SR])
    # (c) a passage: overlapping notes, a repeated note, the pedal, through rung D's response (left)
    T = 4 * SR
    notes = np.array([[48, 0.10, 0.90, 70], [55, 0.30, 1.00, 60], [64, 0.50, 0.70, 80], [64, 0.80, 1.20, 90], [64, 1.10, 1.40, 75],
                      [60, 1.60, 2.60, 65], [67, 1.60, 2.60, 65], [72, 1.62, 2.60, 72], [36, 2.40, 3.00, 50]])
    z = {"notes": notes, "sustain_t": np.array([0.0, 0.5, 2.2]), "sustain_v": np.array([0.0, 100.0, 0.0]),
         "soft_t": np.array([]), "soft_v": np.array([])}
    S = sm.Strikes.from_midi(z)
    P = sm.Params(sorted(set(S.key.tolist())), dev)
    hm = np.load("runs/two_stage/rungD/response.npy").astype(np.float64)[0]
    hm = hm / math.sqrt(np.sum(hm[:int(0.030 * SR)] ** 2))
    E = sl.Engine(looks, T, dev)
    log(f"   the passage: {len(S)} strikes (key 64 struck three times, a chord, the pedal down 0.5-2.2 s), ends after the onset "
        f"{', '.join(f'{e / SR:.2f}' for e in S.end)} s; the path: rung D's response (left), {len(hm) / SR:.1f} s, its first 30 ms at unit energy")
    draws_vs_expected(E, P, S, T, a.n_passage, sig2, 3, log, "the passage through the path", path=hm, onsets=notes[:, 1])


# ---------------------------------------------------------------- 1.2-1.3

KEYS_S1 = list(range(21, 109, 3))
VELS_S1 = (10, 30, 50, 70, 90, 112)
PARTS = (1, 2, 4, 8)                 # partial numbers (the bank's partials in order of frequency)
BASS_MAX = 44                        # "bass" for the late start: A0-G#2 (decision)
HISS_VMAX = 40                       # "quiet notes" for the hiss (decision)
MODEL_CHANGES = [f"p{p} lvl{s}3dB" for p in PARTS for s in "+-"] + [f"p{p} decay{s}10%" for p in PARTS for s in "+-"] + \
    ["start -6dB", "start cut +80ms", "bass start +10ms", "pitch +1 cent"]
AUDIO_CHANGES = ["hiss 5-6k +9dB", "fresh draw"]


def partial_index(kd, p):
    """The cluster index (into kd.clusters) of the bank's p-th partial by frequency, or None."""
    order = sorted(range(len(kd.clusters)), key=lambda ci: float(np.mean(kd.f[kd.cl == kd.clusters[ci]])))
    return order[p - 1] if p <= len(order) else None


def hiss(y, on, rng):
    """Noise in 5-6 kHz over -5..+80 ms of the strike (5 ms ramps), 9 dB over the take's own level there."""
    a, b = on - int(0.005 * SR), on + int(0.080 * SR)
    n = b - a
    f = np.fft.rfftfreq(n, 1 / SR)
    band = (f >= 5000) & (f < 6000)
    Y = np.fft.rfft(y[a:b])
    p_take = np.sum(np.abs(Y[band]) ** 2)
    N = np.fft.rfft(rng.standard_normal(n)) * band
    p_n = np.sum(np.abs(N) ** 2)
    x = np.fft.irfft(N * math.sqrt(10 ** 0.9 * p_take / max(p_n, 1e-300)), n)
    r = int(0.005 * SR)
    w = np.ones(n)
    w[:r] = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
    w[-r:] = w[:r][::-1]
    out = y.copy()
    out[a:b] += x * w
    return out


def note_levels(E, key, vel, dev):
    """The pieces of the true model's level for one note (no floor), {name: {li: flat tensor}}: modes, det, the chosen
    partials (and their decay variants), the det variants, the pitch variant."""
    kd = sm.key_data(key)
    S = sm.Strikes([key], [vel], [PRE])
    fl = lambda lv: {li: sl.Engine.flat(v) for li, v in lv.items()}
    out = {}
    P = sm.Params([key], dev)
    with torch.no_grad():
        out["modes"] = fl(sm.expected(E, P, S, None, parts=("modes",)))
        out["det"] = fl(sm.expected(E, P, S, None, parts=("start",)))
        for p in PARTS:
            ci = partial_index(kd, p)
            if ci is None:
                continue
            out[f"c{p}"] = fl(sm.expected(E, P, S, None, parts=("modes",), only={ci}))
            for s, fac in (("+", 1.1), ("-", 0.9)):
                Q = P.copy()
                Q.dec[key][ci] = math.log(fac)
                out[f"c{p}{s}"] = fl(sm.expected(E, Q, S, None, parts=("modes",), only={ci}))
        Q = P.copy(); Q.start_cut = int(0.080 * SR)
        out["det_cut"] = fl(sm.expected(E, Q, S, None, parts=("start",)))
        if key <= BASS_MAX:
            Q = P.copy(); Q.start_delay = {key: int(0.010 * SR)}
            out["det_late"] = fl(sm.expected(E, Q, S, None, parts=("start",)))
        Q = P.copy(); Q.cents = 1.0
        out["modes_pitch"] = fl(sm.expected(E, Q, S, None, parts=("modes",)))
    return out


def change_models(L, fl):
    """{change: {li: E}} for the model-side changes present, given the pieces L and the floor fl ({li: flat})."""
    base = {li: L["modes"][li] + L["det"][li] + fl[li] for li in fl}
    out = {"true": base}
    for p in PARTS:
        if f"c{p}" not in L:
            continue
        for s, g in (("+", 10 ** 0.3), ("-", 10 ** -0.3)):
            out[f"p{p} lvl{s}3dB"] = {li: base[li] + (g - 1) * L[f"c{p}"][li] for li in fl}
            out[f"p{p} decay{s}10%"] = {li: base[li] - L[f"c{p}"][li] + L[f"c{p}{s}"][li] for li in fl}
    out["start -6dB"] = {li: base[li] - 0.75 * L["det"][li] for li in fl}
    out["start cut +80ms"] = {li: base[li] - L["det"][li] + L["det_cut"][li] for li in fl}
    if "det_late" in L:
        out["bass start +10ms"] = {li: base[li] - L["det"][li] + L["det_late"][li] for li in fl}
    out["pitch +1 cent"] = {li: base[li] - L["modes"][li] + L["modes_pitch"][li] for li in fl}
    return out


def cmd_changes(a):
    from pianonn.losses import MultiResolutionSTFTLoss
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s1_changes")
    log = C.logger(os.path.join(out, "log.txt"))
    looks = [sl.Look(n) for n in C.LOOK_NAMES]
    E = sl.Engine(looks, T1, dev)
    sc = C.Scorer(E)
    mr = MultiResolutionSTFTLoss()
    keys = KEYS_S1[::a.key_step] if a.key_step > 1 else KEYS_S1
    notes = [(k, v) for k in keys for v in VELS_S1][:a.max_notes or None]
    log(f"== 1.2-1.3 the yardstick and the known changes ({time.strftime('%Y-%m-%d %H:%M')}): {len(notes)} notes (keys {keys[0]}-{keys[-1]} step 3, "
        f"velocities {VELS_S1}), the takes' left channel from {PRE / SR * 1e3:.0f} ms before the note-on to {DUR:.1f} s after; looks "
        f"{', '.join(l.name for l in looks)}; floors {C.FLOORS} dBFS ==")
    path = os.path.join(out, "scores.npz")
    rec = dict(np.load(path, allow_pickle=True)) if os.path.exists(path) and not a.fresh else {}
    rec = {k: (v.item() if v.dtype == object and v.shape == () else v) for k, v in rec.items()}
    res = rec.get("res", {})
    shares = rec.get("shares", {})
    tb = {li: sc.tbin(li, [PRE / SR]) for li in sc.meta}
    t_all = time.perf_counter()
    for ni, (key, vel) in enumerate(notes):
        if (key, vel) in res:
            continue
        t0 = time.perf_counter()
        takes = C.load_takes(key, vel, T1, PRE)
        if len(takes) != 3:
            continue
        L = note_levels(E, key, vel, dev)
        kd = sm.key_data(key)
        P = sm.Params([key], dev)
        S = sm.Strikes([key], [vel], [PRE])
        rng = np.random.default_rng([key, vel, 7])
        draws = [sm.render_gpu(P, S, T1, rng, 0.0, dev) for _ in range(3)]
        hissed = [hiss(y, PRE, np.random.default_rng([key, vel, i, 11])) for i, y in enumerate(takes)] if vel <= HISS_VMAX else None
        rn = {}
        for fl_db in C.FLOORS:
            s2 = 10 ** (fl_db / 10)
            fl = sc.flat(E.floor(s2))
            models = change_models(L, fl)
            noisy = lambda ys, tag: [C.add_floor(y, fl_db, [key, vel, i, tag]) for i, y in enumerate(ys)]
            A_t = [sc.flat(E.audio(y)) for y in noisy(takes, 1)]
            sco = {name: np.array([[sc.score(A, Em)[li] for li in range(len(looks))] for A in A_t]) for name, Em in models.items()}
            # where the truth's loss sits (summed over takes), and where each change's cost sits
            for A in A_t:
                D = {li: v.cpu().numpy() for li, v in sc.cells(A, models["true"]).items()}
                for li in D:
                    v = sc.meta[li][3]
                    key_ = (fl_db, "true", li)
                    h = shares.get(key_, np.zeros((2, 8, 6)))
                    np.add.at(h[0], (sc.oct[li][v], tb[li][v]), 1.0)
                    np.add.at(h[1], (sc.oct[li][v], tb[li][v]), D[li][v])
                    shares[key_] = h
                for name, Em in models.items():
                    if name == "true":
                        continue
                    Dc = {li: v.cpu().numpy() for li, v in sc.cells(A, Em).items()}
                    for li in Dc:
                        v = sc.meta[li][3]
                        key_ = (fl_db, name, li)
                        h = shares.get(key_, np.zeros((8, 6)))
                        np.add.at(h, (sc.oct[li][v], tb[li][v]), Dc[li][v] - D[li][v])
                        shares[key_] = h
            if hissed is not None:
                sco["hiss 5-6k +9dB"] = np.array([[sc.score(sc.flat(E.audio(y)), models["true"])[li] for li in range(len(looks))]
                                                  for y in noisy(hissed, 2)])
            sco["fresh draw"] = np.array([[sc.score(sc.flat(E.audio(y)), models["true"])[li] for li in range(len(looks))]
                                          for y in noisy(draws, 3)])
            rn[fl_db] = sco
        # the old multi-resolution distance (floor -90 only): renders of the true and the changed models (two seeds)
        old = {}
        with torch.no_grad():
            tk = [torch.as_tensor(C.add_floor(y, -90.0, [key, vel, i, 1]), dtype=torch.float32, device=dev) for i, y in enumerate(takes)]
            def dist(x):
                xt = torch.as_tensor(x, dtype=torch.float32, device=dev)
                return np.array([float(mr(xt, t)) for t in tk])
            def renders(Q):
                return [C.add_floor(sm.render_gpu(Q, S, T1, np.random.default_rng([key, vel, s, 21]), 0.0, dev), -90.0, [key, vel, s, 22])
                        for s in range(1)]
            base_r = renders(P)
            old["true"] = np.mean([dist(r) for r in base_r], 0)
            for name in MODEL_CHANGES:
                Q = P.copy()
                if name.startswith("p") and not name.startswith("pitch"):
                    p = int(name[1:name.index(" ")])
                    ci = partial_index(kd, p)
                    if ci is None:
                        continue
                    if "lvl" in name:
                        Q.lvl[key][ci] = (1 if "+" in name else -1) * 0.3 * math.log(10)
                    else:
                        Q.dec[key][ci] = math.log(1.1 if "+" in name else 0.9)
                elif name == "start -6dB":
                    Q.att[key][:] = math.log(0.5)
                elif name == "start cut +80ms":
                    Q.start_cut = int(0.080 * SR)
                elif name == "bass start +10ms":
                    if key > BASS_MAX:
                        continue
                    Q.start_delay = {key: int(0.010 * SR)}
                elif name == "pitch +1 cent":
                    Q.cents = 1.0
                old[name] = np.mean([dist(r) for r in renders(Q)], 0)
            ref = base_r[0]
            rt = torch.as_tensor(ref, dtype=torch.float32, device=dev)
            if hissed is not None:
                old["hiss 5-6k +9dB"] = np.array([float(mr(rt, torch.as_tensor(C.add_floor(y, -90.0, [key, vel, i, 2]), dtype=torch.float32, device=dev)))
                                                  for i, y in enumerate(hissed)])
                old["true_vs_take_ref"] = np.array([float(mr(rt, t)) for t in tk])
            old["fresh draw"] = np.array([float(mr(rt, torch.as_tensor(C.add_floor(y, -90.0, [key, vel, i, 3]), dtype=torch.float32, device=dev)))
                                          for i, y in enumerate(draws)])
            old["true_ref"] = np.array([float(mr(rt, t)) for t in tk])
        st_ = kd.start(vel).sum(0)
        rms = lambda a_, b_: math.sqrt(np.mean(st_[sm.LEAD + int(a_ * SR):sm.LEAD + int(b_ * SR)] ** 2) + 1e-300)
        peak = max(rms(x, x + 0.005) for x in np.arange(0, 0.03, 0.0025))
        res[(key, vel)] = {"scores": rn, "old": old, "start_at_80": 20 * math.log10(rms(0.0775, 0.0825) / peak)}
        log(f"   note {ni + 1}/{len(notes)} key {key} v{vel}: {time.perf_counter() - t0:.1f} s (truth's score per cell at -90 / -54: "
            + " / ".join(" ".join(f"{rn[f]['true'][:, li].mean() / float(sc.w[li][sc.v[li]].sum()):.3f}" for li in range(len(looks))) for f in C.FLOORS) + ")")
        if (ni + 1) % 10 == 0 or ni + 1 == len(notes):
            np.savez(path, res=np.array(res, dtype=object), shares=np.array(shares, dtype=object))
    log(f"   done in {(time.perf_counter() - t_all) / 60:.1f} min")
    np.savez(path, res=np.array(res, dtype=object), shares=np.array(shares, dtype=object))
    report_changes(res, shares, looks, log)


def set_scores(sco, looks, names):
    ix = [i for i, l in enumerate(looks) if l.name in names]
    return sco[..., ix].sum(-1)


def report_changes(res, shares, looks, log):
    notes = sorted(res)
    log(f"== the report: {len(notes)} notes; units: per set and floor, the standard deviation of the three takes' scores under the true model, "
        f"pooled over the notes (ddof 1). A change's cost per note: the mean over the three takes of (score under the change - score under the "
        f"truth), or for the audio changes the changed audio's score minus the takes'; 'seen' = more than 2 units (the brief's convention). ==")
    for fl in C.FLOORS:
        log(f"   ---- floor {fl:g} dBFS ----")
        hdr = f"      {'change':<20}" + "".join(f"{s[:24]:>26}" for s in C.SETS) + f"{'old MR-STFT':>22}"
        units = {}
        for sname, names in C.SETS.items():
            var = [np.var(set_scores(res[n]["scores"][fl]["true"], looks, names), ddof=1) for n in notes]
            units[sname] = math.sqrt(np.mean(var))
        ov = [np.var(res[n]["old"]["true"], ddof=1) for n in notes]
        unit_old = math.sqrt(np.mean(ov))
        log("      units: " + ", ".join(f"{s[:1]} {u:.1f}" for s, u in units.items()) + f"; old {unit_old:.4f}")
        log("      per change: the median over the notes of the cost in units [the share of notes over +2 / under -2 units]")
        log(hdr)
        for name in MODEL_CHANGES + AUDIO_CHANGES:
            have = [n for n in notes if name in res[n]["scores"][fl]]
            if not have:
                continue
            row = f"      {name:<20}"
            for sname, names in C.SETS.items():
                d = []
                for n in have:
                    s = res[n]["scores"][fl]
                    d.append((set_scores(s[name], looks, names).mean() - set_scores(s["true"], looks, names).mean()) / units[sname])
                d = np.array(d)
                row += f"{np.median(d):>+12.1f} [{100 * np.mean(d > 2):3.0f}/{100 * np.mean(d < -2):3.0f}%]"
            o = []
            for n in have:
                r = res[n]["old"]
                if name not in r:
                    continue
                if name == "fresh draw":
                    o.append((r[name].mean() - r["true_ref"].mean()) / unit_old)
                elif name.startswith("hiss"):
                    o.append((r[name].mean() - r["true_vs_take_ref"].mean()) / unit_old)
                else:
                    o.append((r[name].mean() - r["true"].mean()) / unit_old)
            o = np.array(o)
            row += f"{np.median(o):>+8.1f} [{100 * np.mean(o > 2):3.0f}/{100 * np.mean(o < -2):3.0f}%]" if len(o) else ""
            log(row + f"  (n {len(have)})")
        # the truth's cells and loss by octave and time, and where chosen changes cost
        log(f"      where the truth's loss sits (floor {fl:g}; summed over the notes' takes): per look, % of cells / % of the loss")
        for li, l in enumerate(looks):
            h = shares.get((fl, "true", li))
            if h is None:
                continue
            c, d = h
            log(f"         {l.name:8s} by octave " + " ".join(f"{n}:{100 * c[o].sum() / c.sum():.0f}/{100 * d[o].sum() / d.sum():.0f}" for o, n in enumerate(sl.OCT_NAMES)))
            log(f"         {'':8s} by time   " + " ".join(f"{n}:{100 * c[:, b].sum() / c.sum():.0f}/{100 * d[:, b].sum() / d.sum():.0f}" for b, n in enumerate(sl.TBIN_NAMES)))
        log(f"      where each change's cost sits (floor {fl:g}, look semi and coarse): % of the summed cost by octave | by time (negative: the change scores better there)")
        for name in MODEL_CHANGES:
            for li, l in enumerate(looks):
                if l.name not in ("semi", "coarse"):
                    continue
                h = shares.get((fl, name, li))
                if h is None:
                    continue
                tot = h.sum()
                if abs(tot) < 1e-12:
                    continue
                log(f"         {name:<18} {l.name:6s} total {tot:+10.1f}: " + " ".join(f"{n}:{100 * h[o].sum() / abs(tot):+.0f}" for o, n in enumerate(sl.OCT_NAMES))
                    + " | " + " ".join(f"{n}:{100 * h[:, b].sum() / abs(tot):+.0f}" for b, n in enumerate(sl.TBIN_NAMES)))
    s80 = np.array([res[n]["start_at_80"] for n in notes])
    log(f"   the start's level at +80 ms re its peak (5 ms windows): median {np.median(s80):+.1f} dB (10/90 %: {np.percentile(s80, 10):+.1f} / "
        f"{np.percentile(s80, 90):+.1f}); the heard click came from a part 5 dB under its peak (docs/state.md 2)")


def cmd_report(a):
    out = os.path.join(OUT, a.tag or "s1_changes")
    log = C.logger(os.path.join(out, "report.txt"))
    z = np.load(os.path.join(out, "scores.npz"), allow_pickle=True)
    looks = [sl.Look(n) for n in C.LOOK_NAMES]
    report_changes(z["res"].item(), z["shares"].item(), looks, log)


# ---------------------------------------------------------------- shared: a set's looks, the gradient pass

def set_looks(names, smear=0.0):
    return [sl.Look(n, smear_sd=smear) for n in names]


def flat(lv):
    return {li: sl.Engine.flat(v) for li, v in lv.items()}


def grad_pass(E, P, S, G, smear=0.0, path=None):
    """Backpropagate sum over cells of G * E_model through the model's parts one partial (and the start) at a time;
    the gradients land in P's leaves. G: {li: flat tensor} (zero on invalid cells)."""
    for k in sorted(set(S.key.tolist())):
        kd = sm.key_data(k)
        for ci in range(len(kd.clusters)):
            if not (P.lvl[k].requires_grad or P.dec[k].requires_grad):
                break
            lv = sm.expected(E, P, S, None, smear=smear, path=path, keys=[k], parts=("modes",), only={ci})
            tot = sum((G[li] * sl.Engine.flat(v)).sum() for li, v in lv.items())
            if tot.requires_grad:
                tot.backward()
        if P.att[k].requires_grad and P.with_start:
            lv = sm.expected(E, P, S, None, smear=smear, path=path, keys=[k], parts=("start",))
            tot = sum((G[li] * sl.Engine.flat(v)).sum() for li, v in lv.items())
            if tot.requires_grad:
                tot.backward()


# ---------------------------------------------------------------- 1.4

def cmd_timing(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s1_timing")
    log = C.logger(os.path.join(out, "log.txt"))
    sd = 0.005
    names = C.LOOK_NAMES
    looks = set_looks(names, smear=sd)
    E = sl.Engine(looks, T1, dev)
    sc = C.Scorer(E)
    keys = KEYS_S1[::3]
    notes = [(k, v) for k in keys for v in (30, 70, 112)]
    log(f"== 1.4 timing ({time.strftime('%Y-%m-%d %H:%M')}): every take's MIDI time moved by N(0, {sd * 1e3:.0f} ms) (seeded), the model's level "
        f"smeared by the same sd, the coarse look's windows at least {2.355 * sd * 1e3:.1f} ms (the smear's FWHM); {len(notes)} notes; both floors ==")
    for l in looks:
        if l.name == "coarse":
            log(f"   coarse under the smear: windows {l.win.min() * 1e3:.1f}-{l.win.max() * 1e3:.1f} ms, hops {int(l.hop.min())}-{int(l.hop.max())} samples")
    res = {}
    changes = ["p1 lvl+3dB", "p1 lvl-3dB", "p4 lvl+3dB", "p4 lvl-3dB", "p1 decay+10%", "p1 decay-10%", "start -6dB", "bass start +10ms", "shift +2ms"]
    t_all = time.perf_counter()
    for ni, (key, vel) in enumerate(notes):
        takes = C.load_takes(key, vel, T1, PRE)
        kd = sm.key_data(key)
        rng = np.random.default_rng([key, vel, 404])
        dl = np.round(rng.standard_normal(3) * sd * SR).astype(int)
        rn = {f: {c: [] for c in ["true"] + changes} for f in C.FLOORS}
        for i, y in enumerate(takes):
            on = PRE + int(dl[i])
            S = sm.Strikes([key], [vel], [on])
            S2 = sm.Strikes([key], [vel], [on + int(0.002 * SR)])
            P = sm.Params([key], dev)
            with torch.no_grad():
                Lm = flat(sm.expected(E, P, S, None, smear=sd, parts=("modes",)))
                Ld = flat(sm.expected(E, P, S, None, smear=sd, parts=("start",)))
                Ls = flat(sm.expected(E, P, S2, None, smear=sd))
                Lc = {}
                for p in (1, 4):
                    ci = partial_index(kd, p)
                    if ci is None:
                        continue
                    Lc[p] = flat(sm.expected(E, P, S, None, smear=sd, parts=("modes",), only={ci}))
                    if p == 1:
                        for s_, fac in (("+", 1.1), ("-", 0.9)):
                            Q = P.copy(); Q.dec[key][ci] = math.log(fac)
                            Lc[f"1{s_}"] = flat(sm.expected(E, Q, S, None, smear=sd, parts=("modes",), only={ci}))
                late = None
                if key <= BASS_MAX:
                    Q = P.copy(); Q.start_delay = {key: int(0.010 * SR)}
                    late = flat(sm.expected(E, Q, S, None, smear=sd, parts=("start",)))
            for fl_db in C.FLOORS:
                fl = sc.flat(E.floor(10 ** (fl_db / 10)))
                base = {li: Lm[li] + Ld[li] + fl[li] for li in fl}
                ms = {"true": base, "shift +2ms": {li: Ls[li] + fl[li] for li in fl}, "start -6dB": {li: base[li] - 0.75 * Ld[li] for li in fl}}
                for p in (1, 4):
                    if p in Lc:
                        ms[f"p{p} lvl+3dB"] = {li: base[li] + (10 ** 0.3 - 1) * Lc[p][li] for li in fl}
                        ms[f"p{p} lvl-3dB"] = {li: base[li] + (10 ** -0.3 - 1) * Lc[p][li] for li in fl}
                if "1+" in Lc:
                    ms["p1 decay+10%"] = {li: base[li] - Lc[1][li] + Lc["1+"][li] for li in fl}
                    ms["p1 decay-10%"] = {li: base[li] - Lc[1][li] + Lc["1-"][li] for li in fl}
                if late is not None:
                    ms["bass start +10ms"] = {li: base[li] - Ld[li] + late[li] for li in fl}
                A = sc.flat(E.audio(C.add_floor(y, fl_db, [key, vel, i, 1])))
                for name, Em in ms.items():
                    rn[fl_db][name].append([sc.score(A, Em)[li] for li in range(len(looks))])
        res[(key, vel)] = {f: {c: np.array(v) for c, v in d.items() if len(v) == 3} for f, d in rn.items()}
        log(f"   note {ni + 1}/{len(notes)} key {key} v{vel}: times moved {', '.join(f'{x / SR * 1e3:+.1f}' for x in dl)} ms "
            f"({(time.perf_counter() - t_all) / 60:.1f} min so far)")
    np.save(os.path.join(out, "scores.npy"), np.array(res, dtype=object), allow_pickle=True)
    notes = sorted(res)
    for fl in C.FLOORS:
        log(f"   ---- floor {fl:g} dBFS: median cost in units [% of notes over +2 / under -2] per set ----")
        log(f"      {'change':<18}" + "".join(f"{s[:24]:>26}" for s in C.SETS))
        units = {s: math.sqrt(np.mean([np.var(set_scores(res[n][fl]['true'], looks, nm), ddof=1) for n in notes])) for s, nm in C.SETS.items()}
        log("      units: " + ", ".join(f"{s[:1]} {u:.1f}" for s, u in units.items()))
        for name in changes:
            have = [n for n in notes if name in res[n][fl]]
            row = f"      {name:<18}"
            for s, nm in C.SETS.items():
                d = np.array([(set_scores(res[n][fl][name], looks, nm).mean() - set_scores(res[n][fl]["true"], looks, nm).mean()) / units[s] for n in have])
                row += f"{np.median(d):>+12.1f} [{100 * np.mean(d > 2):3.0f}/{100 * np.mean(d < -2):3.0f}%]"
            log(row + f"  (n {len(have)})")


# ---------------------------------------------------------------- 1.5

def cmd_truth(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s1_truth")
    log = C.logger(os.path.join(out, "log.txt"))
    looks = set_looks(C.LOOK_NAMES)
    E = sl.Engine(looks, T1, dev)
    sc = C.Scorer(E)
    keys = KEYS_S1[::3]
    notes = [(k, v) for k in keys for v in (30, 70, 112)]
    steps_db = np.arange(-6, 6.01, 1.5)
    steps_dec = np.array([-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2])
    log(f"== 1.5 the best score at the truth ({time.strftime('%Y-%m-%d %H:%M')}): {len(notes)} notes; each number stepped alone: partial 1, 2 and 4 "
        f"levels and the start's gain and the floor over {steps_db[0]:+.0f}..{steps_db[-1]:+.0f} dB by 1.5, partial 1 and 4 decays over "
        f"{steps_dec[0]:+.0%}..{steps_dec[-1]:+.0%} by 5 %; scored on the three takes and on three draws of the true model; both floors ==")
    res = {}
    t_all = time.perf_counter()
    for ni, (key, vel) in enumerate(notes):
        kd = sm.key_data(key)
        takes = C.load_takes(key, vel, T1, PRE)
        S = sm.Strikes([key], [vel], [PRE])
        P = sm.Params([key], dev)
        draws = [sm.render_gpu(P, S, T1, np.random.default_rng([key, vel, s, 55]), 0.0, dev) for s in range(3)]
        with torch.no_grad():
            Lm = flat(sm.expected(E, P, S, None, parts=("modes",)))
            Ld = flat(sm.expected(E, P, S, None, parts=("start",)))
            Lc, Ldec = {}, {}
            for p in (1, 2, 4):
                ci = partial_index(kd, p)
                if ci is None:
                    continue
                Lc[p] = flat(sm.expected(E, P, S, None, parts=("modes",), only={ci}))
                if p in (1, 4):
                    for st in steps_dec:
                        if st == 0:
                            Ldec[(p, st)] = Lc[p]
                            continue
                        Q = P.copy(); Q.dec[key][ci] = math.log(1 + st)
                        Ldec[(p, st)] = flat(sm.expected(E, Q, S, None, parts=("modes",), only={ci}))
        rec = {}
        for fl_db in C.FLOORS:
            fl = sc.flat(E.floor(10 ** (fl_db / 10)))
            base = {li: Lm[li] + Ld[li] + fl[li] for li in fl}
            auds = {"takes": [sc.flat(E.audio(C.add_floor(y, fl_db, [key, vel, i, 1]))) for i, y in enumerate(takes)],
                    "draws": [sc.flat(E.audio(C.add_floor(y, fl_db, [key, vel, i, 3]))) for i, y in enumerate(draws)]}
            curves = {}
            for p in Lc:
                curves[f"p{p} level (dB)"] = (steps_db, [{li: base[li] + (10 ** (s / 10) - 1) * Lc[p][li] for li in fl} for s in steps_db])
            for p in (1, 4):
                if (p, 0.0) in Ldec:
                    curves[f"p{p} decay (rate x)"] = (1 + steps_dec, [{li: base[li] - Lc[p][li] + Ldec[(p, s)][li] for li in fl} for s in steps_dec])
            curves["start gain (dB)"] = (steps_db, [{li: base[li] + (10 ** (s / 10) - 1) * Ld[li] for li in fl} for s in steps_db])
            curves["floor (dB)"] = (steps_db, [{li: base[li] + (10 ** (s / 10) - 1) * fl[li] for li in fl} for s in steps_db])
            for name, (xs, ms) in curves.items():
                for an, AA in auds.items():
                    sco = np.array([[[sc.score(A, Em)[li] for li in range(len(looks))] for A in AA] for Em in ms])   # [step, n, look]
                    rec[(fl_db, name, an)] = (xs, sco.mean(1))
        res[(key, vel)] = rec
        log(f"   note {ni + 1}/{len(notes)} key {key} v{vel} ({(time.perf_counter() - t_all) / 60:.1f} min so far)")
    np.save(os.path.join(out, "curves.npy"), np.array(res, dtype=object), allow_pickle=True)
    report_truth(res, looks, log)


def report_truth(res, looks, log):
    notes = sorted(res)
    names = sorted({k[1] for n in notes for k in res[n]})
    for fl in C.FLOORS:
        log(f"   ---- floor {fl:g}: per number, where each set's score is lowest (median over the notes; in brackets the share of notes whose "
            f"minimum sits at the truth's step, then at either end of the range) ----")
        for an in ("takes", "draws"):
            log(f"      on the {an}:")
            for name in names:
                row = f"         {name:<20}"
                for s, nm in C.SETS.items():
                    ix = [i for i, l in enumerate(looks) if l.name in nm]
                    am = []
                    for n in notes:
                        if (fl, name, an) not in res[n]:
                            continue
                        xs, sco = res[n][(fl, name, an)]
                        j = int(np.argmin(sco[:, ix].sum(1)))
                        am.append((xs[j], j, len(xs)))
                    if not am:
                        continue
                    xs0 = res[notes[0]][(fl, name, an)][0]
                    truth = 1.0 if "decay" in name else 0.0
                    v = np.array([x for x, _, _ in am])
                    at = np.mean(np.isclose(v, truth))
                    ends = np.mean([j in (0, L - 1) for _, j, L in am])
                    row += f"  {s[:1]}: {np.median(v):+6.2f} [{100 * at:3.0f}% {100 * ends:3.0f}%]"
                log(row)


# ---------------------------------------------------------------- 1.6

def cmd_blind(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s1_blind")
    log = C.logger(os.path.join(out, "log.txt"))
    looks = set_looks(C.LOOK_NAMES)
    E = sl.Engine(looks, T1, dev)
    sc = C.Scorer(E)
    keys = KEYS_S1[::3]
    notes = [(k, v) for k in keys for v in (30, 70, 112)]
    beta = 0.5
    log(f"== 1.6 the blind spot ({time.strftime('%Y-%m-%d %H:%M')}): every partial's main pattern gives {beta:.0%} of its variance to a fixed "
        f"mean (a random phase per partial), so E[a a^H] is unchanged; {len(notes)} notes; scored on the takes, with the start and without it "
        f"(the mean adds to the start as a waveform, so with the start the level can change in the start's span) ==")
    tb = {li: sc.tbin(li, [PRE / SR]) for li in sc.meta}
    out_rows = {True: [], False: []}
    where = {True: np.zeros((len(looks), 6)), False: np.zeros((len(looks), 6))}
    for ni, (key, vel) in enumerate(notes):
        kd = sm.key_data(key)
        takes = C.load_takes(key, vel, T1, PRE)
        S = sm.Strikes([key], [vel], [PRE])
        g = kd.gscale(vel)
        rng = np.random.default_rng([key, vel, 66])
        mu = np.zeros(len(kd.f), complex)
        keep = dict(kd.mix)
        moved = {}
        for ci, c in enumerate(kd.clusters):
            ix, L0 = kd.mix[c]
            C0 = (kd.m.C0[c] + kd.m.C0[c].conj().T) / 2
            w, V = np.linalg.eigh(C0)
            e1 = V[:, -1]
            mu[ix] = math.sqrt(beta * g[ci] * max(w[-1], 0)) * e1 * np.exp(2j * np.pi * rng.random())
            C1 = C0 - beta * max(w[-1], 0) * np.outer(e1, e1.conj())
            w1, V1 = np.linalg.eigh((C1 + C1.conj().T) / 2)
            w1 = np.maximum(w1, 0)
            moved[c] = (ix, (V1 * np.sqrt(w1)[None, :])[:, w1 > 1e-12 * max(w1.max(), 1e-300)])
        for with_start in (True, False):
            P = sm.Params([key], dev); P.with_start = with_start
            with torch.no_grad():
                kd.mix = keep
                E0 = flat(sm.expected(E, P, S, None))
                kd.mix = moved
                P2 = sm.Params([key], dev); P2.with_start = with_start; P2.mu = {0: mu}
                E1 = flat(sm.expected(E, P2, S, None))
                kd.mix = keep
            fl = sc.flat(E.floor(10 ** (-90 / 10)))
            d0, d1 = [], []
            for i, y in enumerate(takes):
                A = sc.flat(E.audio(C.add_floor(y, -90.0, [key, vel, i, 1])))
                c0 = sc.cells(A, {li: E0[li] + fl[li] for li in fl})
                c1 = sc.cells(A, {li: E1[li] + fl[li] for li in fl})
                d0.append([float(c0[li].sum()) for li in range(len(looks))])
                d1.append([float(c1[li].sum()) for li in range(len(looks))])
                for li in range(len(looks)):
                    v = sc.meta[li][3]
                    dd = (c1[li] - c0[li]).cpu().numpy()
                    np.add.at(where[with_start][li], tb[li][v], dd[v])
            lvl = {li: float((E1[li] - E0[li]).abs().sum() / E0[li].sum()) for li in E0}
            out_rows[with_start].append((np.array(d0), np.array(d1), lvl))
        log(f"   note {ni + 1}/{len(notes)} key {key} v{vel}")
    for with_start in (True, False):
        rows = out_rows[with_start]
        log(f"   ---- {'with' if with_start else 'without'} the start (floor -90) ----")
        for s, nm in C.SETS.items():
            ix = [i for i, l in enumerate(looks) if l.name in nm]
            unit = math.sqrt(np.mean([np.var(d0[:, ix].sum(1), ddof=1) for d0, d1, _ in rows]))
            d = np.array([(d1[:, ix].sum(1).mean() - d0[:, ix].sum(1).mean()) / unit for d0, d1, _ in rows])
            log(f"      {s:<26} the move's cost in units: median {np.median(d):+.2f}, max |.| {np.abs(d).max():.2f}, notes over 2 units {int((np.abs(d) > 2).sum())}/{len(d)}")
        lv = np.array([[r[2][li] for li in range(len(looks))] for r in rows])
        log("      the expected level's change, sum |E1 - E0| / sum E0, median over notes per look: " + ", ".join(f"{l.name} {np.median(lv[:, li]):.2e}" for li, l in enumerate(looks)))
        log("      where the cost sits by time (all notes, per look): " + "; ".join(f"{l.name} " + " ".join(f"{n}:{where[with_start][li, b]:+.1f}" for b, n in enumerate(sl.TBIN_NAMES)) for li, l in enumerate(looks)))


# ---------------------------------------------------------------- 1.7

def fisher_rows(E, sc, P, S, sigma2s, smear=0.0, keys=None, eps=0.05):
    """Per floor in sigma2s, per number (key, kind, index): {li: I = sum over valid cells of w (d log E / d theta)^2}.
    Kinds: 'lvl' (ln power of a partial), 'dec' (ln rate of a partial), 'att' (ln amplitude of a start band), 'floor'
    (ln power of the floor)."""
    fls = [flat(E.floor(s2)) for s2 in sigma2s]
    with torch.no_grad():
        E0 = flat(sm.expected(E, P, S, None, smear=smear))
    Etots = [{li: E0[li] + fl[li] for li in fl} for fl in fls]
    outs = [{} for _ in sigma2s]

    def add(name, dE):
        for o, Et in zip(outs, Etots):
            o[name] = {li: float(torch.where(sc.v[li] & (Et[li] > 0), sc.w[li] * (dE[li] / Et[li]) ** 2, torch.zeros_like(Et[li])).sum()) for li in dE}
    for o, fl, Et in zip(outs, fls, Etots):
        o[("all", "floor", 0)] = {li: float(torch.where(sc.v[li] & (Et[li] > 0), sc.w[li] * (fl[li] / Et[li]) ** 2, torch.zeros_like(Et[li])).sum()) for li in fl}
    for k in (keys or sorted(set(S.key.tolist()))):
        kd = sm.key_data(k)
        with torch.no_grad():
            for ci in range(len(kd.clusters)):
                Ec = flat(sm.expected(E, P, S, None, smear=smear, keys=[k], parts=("modes",), only={ci}))
                if max(float(v.max()) for v in Ec.values()) <= 0:
                    continue
                add((k, "lvl", ci), Ec)
                Q = P.copy(); Q.dec[k][ci] += eps
                Ep = flat(sm.expected(E, Q, S, None, smear=smear, keys=[k], parts=("modes",), only={ci}))
                Q = P.copy(); Q.dec[k][ci] -= eps
                Em = flat(sm.expected(E, Q, S, None, smear=smear, keys=[k], parts=("modes",), only={ci}))
                add((k, "dec", ci), {li: (Ep[li] - Em[li]) / (2 * eps) for li in Ec})
            for b in range(sm.NB):
                Q = P.copy(); Q.att[k][b] += eps
                Ep = flat(sm.expected(E, Q, S, None, smear=smear, keys=[k], parts=("start",)))
                Q = P.copy(); Q.att[k][b] -= eps
                Em = flat(sm.expected(E, Q, S, None, smear=smear, keys=[k], parts=("start",)))
                add((k, "att", b), {li: (Ep[li] - Em[li]) / (2 * eps) for li in Ep})
    return outs


UNIT = {"lvl": (10 / math.log(10), "dB"), "dec": (100.0, "%"), "att": (20 / math.log(10), "dB"), "floor": (10 / math.log(10), "dB")}


def pin_table(rows_list, looks, log, label, group_of):
    """rows_list: list of fisher_rows outputs; group_of(name) -> a row label or None."""
    groups = {}
    for rows in rows_list:
        for name, I in rows.items():
            gname = group_of(name)
            if gname is None:
                continue
            for s, nm in C.SETS.items():
                tot = sum(I[li] for li, l in enumerate(looks) if l.name in nm)
                groups.setdefault(gname, {}).setdefault(s, []).append(UNIT[name[1]][0] / math.sqrt(max(tot, 1e-30)))
    log(f"   {label}: the standard deviation each set pins the number to, median over the numbers in the row (1 / sqrt(Fisher "
        f"information), cells treated as independent; neighbouring cells overlap, so read these across sets, not as absolute errors)")
    log(f"      {'number':<26}{'n':>5}" + "".join(f"{s[:22]:>24}" for s in C.SETS))
    for gname in sorted(groups, key=str):
        g = groups[gname]
        n = len(next(iter(g.values())))
        log(f"      {str(gname):<26}{n:>5}" + "".join(f"{np.median(g[s]):>24.3g}" for s in C.SETS))


def cmd_pin(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s1_pin")
    log = C.logger(os.path.join(out, "log.txt"))
    looks = set_looks(C.LOOK_NAMES)
    log(f"== 1.7 how tightly each set of looks pins each number ({time.strftime('%Y-%m-%d %H:%M')}); no audio: the Fisher information of the "
        f"IS loss at the true model, sum over cells of w (d log E / d theta)^2 ==")
    E = sl.Engine(looks, T1, dev)
    sc = C.Scorer(E)
    notes = [(k, v) for k in KEYS_S1[::3] for v in (30, 70, 112)]
    rows_all = {f: [] for f in C.FLOORS}
    for (key, vel) in notes:
        kd = sm.key_data(key)
        S = sm.Strikes([key], [vel], [PRE])
        P = sm.Params([key], dev)
        outs = fisher_rows(E, sc, P, S, [10 ** (f / 10) for f in C.FLOORS])
        pn = {ci: i + 1 for i, ci in enumerate(sorted(range(len(kd.clusters)), key=lambda ci: float(np.mean(kd.f[kd.cl == kd.clusters[ci]]))))}
        for f, rows in zip(C.FLOORS, outs):
            rows_all[f].append({(nm[0], nm[1], pn[nm[2]] if nm[1] in ("lvl", "dec") else nm[2]): I for nm, I in rows.items()})

    def grp1(name):
        k, kind, i = name
        if kind in ("lvl", "dec"):
            return f"{kind} ({UNIT[kind][1]}) p{i}" if i in (1, 2, 4, 8, 16) else None
        if kind == "att":
            return f"start band {int(sm.st2.OCT[i])} Hz ({UNIT[kind][1]})"
        return f"floor ({UNIT[kind][1]})"
    for f in C.FLOORS:
        pin_table(rows_all[f], looks, log, f"single notes ({len(notes)}: keys {KEYS_S1[0]}-{KEYS_S1[-1]} step 9, v30/70/112), floor {f:g}", grp1)
    # one real MIDI passage: Pianoteq's render of a 2018 piece's first 20 s (the MIDI only)
    import glob
    mids = sorted(glob.glob("data/pianoteq/steinway_d_dry_music/midi/*.npz"))
    z = dict(np.load(mids[a.piece]))
    t0, dur = a.t0, 20.0
    S = sm.Strikes.from_midi(z, t0, t0 + dur)
    T = int(dur * SR)
    E = sl.Engine(looks, T, dev)
    sc = C.Scorer(E)
    keep = S.on >= 0
    log(f"   the passage: {os.path.basename(mids[a.piece])} {t0:.0f}-{t0 + dur:.0f} s, {int(keep.sum())} strikes of {len(set(S.key.tolist()))} keys "
        f"(strikes before {t0:.0f} s left out)")
    S = sm.Strikes(S.key[keep], S.vel[keep], S.on[keep], S.end[keep], S.soft[keep])
    t_ = time.perf_counter()
    P = sm.Params(sorted(set(S.key.tolist())), dev)
    outs = fisher_rows(E, sc, P, S, [10 ** (f / 10) for f in C.FLOORS])
    pn = {}
    for k in set(S.key.tolist()):
        kd = sm.key_data(k)
        pn[k] = {ci: i + 1 for i, ci in enumerate(sorted(range(len(kd.clusters)), key=lambda ci: float(np.mean(kd.f[kd.cl == kd.clusters[ci]]))))}
    rng_name = lambda k: "21-47" if k < 48 else ("48-71" if k < 72 else "72-108")

    def grp(name):
        k, kind, i = name
        if kind in ("lvl", "dec"):
            return f"{kind} p{i} keys {rng_name(k)}" if i in (1, 2, 4, 8) else None
        if kind == "att":
            return f"start {int(sm.st2.OCT[i])} Hz keys {rng_name(k)}"
        return "floor"
    for f, rows in zip(C.FLOORS, outs):
        rows2 = {(nm[0], nm[1], pn[nm[0]][nm[2]] if nm[1] in ("lvl", "dec") else nm[2]): I for nm, I in rows.items()}
        pin_table([rows2], looks, log, f"the passage, floor {f:g} ({time.perf_counter() - t_:.0f} s for both floors)", grp)


# ---------------------------------------------------------------- 1.8

def cmd_recover(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s1_recover")
    log = C.logger(os.path.join(out, "log.txt"))
    names = C.SETS[a.set]
    looks = set_looks(names)
    E = sl.Engine(looks, T1, dev)
    sc = C.Scorer(E)
    key = a.key
    kd = sm.key_data(key)
    ncl = len(kd.clusters)
    s2 = 10 ** (a.floor / 10)
    fl = flat(E.floor(s2))
    vels = sorted({d["vel"] for d in C.take_index() if d["set"] == "main" and d["key"] == key})
    audio = {}
    for v in vels:
        if a.on_draws:          # the model's own draws as the audio: there the truth is the loss's optimum on average
            ys = [sm.render_gpu(sm.Params([key], dev), sm.Strikes([key], [v], [PRE]), T1, np.random.default_rng([key, v, i, 808]), 0.0, dev)
                  for i in range(3)]
        else:
            ys = C.load_takes(key, v, T1, PRE)
        audio[v] = [flat(E.audio(C.add_floor(y, a.floor, [key, v, i, 1]))) for i, y in enumerate(ys)]
    P = sm.Params([key], dev)
    sign = np.where(np.arange(ncl) % 2 == 0, 1.0, -1.0)
    with torch.no_grad():
        P.lvl[key][:] = torch.as_tensor(sign * 0.3 * math.log(10), device=dev)
        P.dec[key][:] = torch.as_tensor(-sign * math.log(1.1), device=dev)
        P.att[key][:] = math.log(0.5)
    planted = (P.lvl[key].clone(), P.dec[key].clone(), P.att[key].clone())
    for t in (P.lvl[key], P.dec[key], P.att[key]):
        t.requires_grad_(True)
    opt = torch.optim.Adam([P.lvl[key], P.dec[key], P.att[key]], lr=a.lr)
    # the share of each partial's energy (to weight the summary): the true model's level per partial over the notes
    with torch.no_grad():
        Q = sm.Params([key], dev)
        en = np.zeros(ncl)
        for ci in range(ncl):
            en[ci] = sum(float(sl.Engine.flat(v).sum()) for v in sm.expected(E, Q, sm.Strikes([key] * len(vels), vels, [PRE] * len(vels)), None,
                                                                                    parts=("modes",), only={ci})[0])
    log(f"== 1.8 recovery ({time.strftime('%Y-%m-%d %H:%M')}): key {key}, its {len(vels)} velocities x 3 takes, set {a.set}, floor {a.floor:g}; "
        f"planted: partial levels alternately +3/-3 dB, decays alternately 10 % slower/faster, the start's seven bands -6 dB; {'L-BFGS (strong Wolfe), up to ' + str(a.iters) + ' rounds of 10 evaluations, stopped when it stalls' if a.opt == 'lbfgs' else 'Adam lr ' + str(a.lr) + ', ' + str(a.iters) + ' steps'}; the audio: {'three draws of the true model per velocity' if a.on_draws else 'the takes'} ==")

    def summary(tag):
        lv = P.lvl[key].detach().cpu().numpy() * 10 / math.log(10)
        dc = (np.exp(P.dec[key].detach().cpu().numpy()) - 1) * 100
        at = P.att[key].detach().cpu().numpy() * 20 / math.log(10)
        w = en / en.sum()
        big = w >= 0.01
        log(f"   {tag}: levels |error| median {np.median(np.abs(lv)):.2f} dB (energy-weighted mean {np.sum(w * np.abs(lv)):.2f}; partials with 1 %+ "
            f"of the energy ({int(big.sum())}) median {np.median(np.abs(lv[big])):.2f}); decays |error| median {np.median(np.abs(dc)):.1f} % (1 %+: "
            f"{np.median(np.abs(dc[big])):.1f}); start bands " + " ".join(f"{x:+.1f}" for x in at) + " dB")
        return lv, dc, at
    summary("planted")
    t0 = time.perf_counter()

    def evaluate():
        opt.zero_grad()
        tot = 0.0
        for v in vels:
            S = sm.Strikes([key], [v], [PRE])
            with torch.no_grad():
                Em = flat(sm.expected(E, P, S, None))
                Em = {li: Em[li] + fl[li] for li in fl}
                G = {li: torch.zeros_like(Em[li]) for li in Em}
                for A in audio[v]:
                    d = sc.cells(A, Em)
                    tot += sum(float(x.sum()) for x in d.values())
                    for li in Em:
                        G[li] += torch.where(sc.v[li], sc.w[li] * (1.0 / Em[li] - A[li] / Em[li] ** 2), torch.zeros_like(Em[li]))
            for part in ("modes", "start"):
                lv = sm.expected(E, P, S, None, parts=(part,))
                s_ = sum((G[li] * sl.Engine.flat(x)).sum() for li, x in lv.items())
                if s_.requires_grad:
                    s_.backward()
        return tot
    if a.opt == "lbfgs":
        opt = torch.optim.LBFGS([P.lvl[key], P.dec[key], P.att[key]], lr=1.0, max_iter=10, history_size=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-12)
        hist = []

        def closure():
            tot = evaluate()
            hist.append(tot)
            return torch.tensor(tot, dtype=torch.float64)
        for rnd in range(a.iters):
            opt.step(closure)
            log(f"   L-BFGS round {rnd + 1}: {len(hist)} evaluations, loss {hist[-1]:.1f} ({(time.perf_counter() - t0) / 60:.1f} min)")
            summary(f"   after round {rnd + 1}")
            if len(hist) > 12 and hist[-12] - hist[-1] < 1e-7 * abs(hist[-1]):
                log("   stalled: the loss moved by under 1e-7 of itself over the last 12 evaluations")
                break
    else:
        for it in range(a.iters):
            tot = evaluate()
            opt.step()
            if it % 5 == 0 or it == a.iters - 1:
                log(f"   step {it}: loss {tot:.1f} ({(time.perf_counter() - t0) / 60:.1f} min)")
                summary(f"   after step {it}")
    lv, dc, at = summary("final")
    np.savez(os.path.join(out, f"key{key}.npz"), lvl=lv, dec=dc, att=at, energy=en)


# ---------------------------------------------------------------- 1.4b: the strike time stepped, no scatter, no smear

def cmd_shift(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s1_shift")
    log = C.logger(os.path.join(out, "log.txt"))
    looks = set_looks(C.LOOK_NAMES)
    E = sl.Engine(looks, T1, dev)
    sc = C.Scorer(E)
    notes = [(k, v) for k in KEYS_S1[::3] for v in (30, 70, 112)]
    shifts = np.arange(-4, 4.01, 1.0)
    log(f"== 1.4b the model's strike time stepped by {shifts[0]:+.0f}..{shifts[-1]:+.0f} ms against the takes at their own time, no smear "
        f"({time.strftime('%Y-%m-%d %H:%M')}); {len(notes)} notes; floor -54; per set the mean over takes of the score re the unshifted model ==")
    fl = flat(E.floor(10 ** (-54 / 10)))
    D = np.zeros((len(notes), len(shifts), 3, len(looks)))
    for ni, (key, vel) in enumerate(notes):
        As = [flat(E.audio(C.add_floor(y, -54.0, [key, vel, i, 1]))) for i, y in enumerate(C.load_takes(key, vel, T1, PRE))]
        P = sm.Params([key], dev)
        for j, sh in enumerate(shifts):
            with torch.no_grad():
                Em = flat(sm.expected(E, P, sm.Strikes([key], [vel], [PRE + int(round(sh * 1e-3 * SR))]), None))
            Em = {li: Em[li] + fl[li] for li in fl}
            for i, A in enumerate(As):
                D[ni, j, i] = [sc.score(A, Em)[li] for li in range(len(looks))]
    j0 = int(np.argmin(np.abs(shifts)))
    for s, nm in C.SETS.items():
        ix = [i for i, l in enumerate(looks) if l.name in nm]
        d = D[..., ix].sum(-1) - D[:, j0:j0 + 1, :, ix].sum(-1)
        best = shifts[np.argmin(d.mean(2), 1)]
        log(f"   {s:<26} mean cost by shift: " + " ".join(f"{sh:+.0f}:{d[:, j].mean():+.1f}" for j, sh in enumerate(shifts))
            + f"; per note the best shift: median {np.median(best):+.1f} ms, " + " ".join(f"{sh:+.0f}:{int(np.sum(best == sh))}" for sh in shifts))
    np.save(os.path.join(out, "D.npy"), D)


# ---------------------------------------------------------------- 1.3b: the hiss at -54 dBFS, 9 dB over what is there

def hiss_over(y, on, rng, floor_db):
    """As hiss(), the level 9 dB over the take's own 5-6 kHz level there or the added floor's in that band, whichever
    is higher (the listening set's hiss stood 9 dB over what was there)."""
    a, b = on - int(0.005 * SR), on + int(0.080 * SR)
    n = b - a
    f = np.fft.rfftfreq(n, 1 / SR)
    band = (f >= 5000) & (f < 6000)
    p_take = np.sum(np.abs(np.fft.rfft(y[a:b])[band]) ** 2)
    p_floor = 10 ** (floor_db / 10) * n * band.sum()                 # E|X_k|^2 = n sigma^2 per bin
    N = np.fft.rfft(rng.standard_normal(n)) * band
    x = np.fft.irfft(N * math.sqrt(10 ** 0.9 * max(p_take, p_floor) / max(np.sum(np.abs(N) ** 2), 1e-300)), n)
    r = int(0.005 * SR)
    w = np.ones(n)
    w[:r] = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
    w[-r:] = w[:r][::-1]
    out = y.copy()
    out[a:b] += x * w
    return out


def cmd_hiss54(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s1_hiss54")
    log = C.logger(os.path.join(out, "log.txt"))
    looks = set_looks(C.LOOK_NAMES)
    E = sl.Engine(looks, T1, dev)
    sc = C.Scorer(E)
    fl_db = -54.0
    fl = flat(E.floor(10 ** (fl_db / 10)))
    notes = [(k, v) for k in KEYS_S1 for v in VELS_S1 if v <= HISS_VMAX]
    log(f"== 1.3b the hiss at {fl_db:g} dBFS, 9 dB over what is there (the take's own 5-6 kHz level over -5..+80 ms, or the added floor's, "
        f"whichever is higher), on the {len(notes)} quiet notes of the known-changes run ({time.strftime('%Y-%m-%d %H:%M')}); paired: the hissed "
        f"take minus the take, the same added noise ==")
    D = []
    for key, vel in notes:
        takes = C.load_takes(key, vel, T1, PRE)
        P = sm.Params([key], dev)
        with torch.no_grad():
            Em = flat(sm.expected(E, P, sm.Strikes([key], [vel], [PRE]), None))
        Em = {li: Em[li] + fl[li] for li in fl}
        for i, y in enumerate(takes):
            yn = C.add_floor(y, fl_db, [key, vel, i, 1])
            yh = hiss_over(yn, PRE, np.random.default_rng([key, vel, i, 11]), fl_db)
            s0 = sc.score(flat(E.audio(yn)), Em)
            s1 = sc.score(flat(E.audio(yh)), Em)
            D.append([s1[li] - s0[li] for li in range(len(looks))])
    D = np.array(D)
    for s, nm in C.SETS.items():
        ix = [i for i, l in enumerate(looks) if l.name in nm]
        d = D[:, ix].sum(1)
        log(f"   {s:<26} cost mean {d.mean():+.1f}, t {d.mean() / (d.std(ddof=1) / math.sqrt(len(d))):+.1f} (n {len(d)} takes), worse in {100 * np.mean(d > 0):.0f} % of takes")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n_passage", type=int, default=150)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max_notes", type=int, default=0)
    ap.add_argument("--key_step", type=int, default=1)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--piece", type=int, default=0)
    ap.add_argument("--t0", type=float, default=30.0)
    ap.add_argument("--set", default="A semi+erb+coarse")
    ap.add_argument("--key", type=int, default=48)
    ap.add_argument("--floor", type=float, default=-54.0)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--on_draws", action="store_true")
    ap.add_argument("--opt", default="adam")
    a = ap.parse_args()
    {"expect": cmd_expect, "changes": cmd_changes, "report": cmd_report, "timing": cmd_timing, "truth": cmd_truth,
     "blind": cmd_blind, "pin": cmd_pin, "recover": cmd_recover, "shift": cmd_shift, "hiss54": cmd_hiss54}[a.cmd](a)


if __name__ == "__main__":
    main()

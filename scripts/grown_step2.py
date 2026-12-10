"""Grown synth, step 2 (docs/grown_synth.md): Pianoteq's single notes. CPU only.

    python scripts/grown_step2.py fit --key 60 --noise -54 --seed_from table
    python scripts/grown_step2.py render --key 60 --noise -54 --seed_from table

Per key: the main set's strikes (12 velocities x 3 takes), the left channel, 0.1 s before the note-on to 3 s after,
white noise added at ``--noise`` dBFS (RMS); velocities 50 and 90 held out. Seeds: the mined table (one mode per
partial, rough decays) or harmonic partials of the nominal pitch (the deliberately poor base of grown_synth.md 4).
The staged fit by the likelihood's gradient (one mode per partial), then growth: the search step (every partial
re-seeded with the damped modes the strikes share, pianonn.grown_fit.regrow) and new partials where the innovation's
spectrum still shows lines; the third take of each velocity decides what stays. Readings on the held-out velocities:
the fitted frequencies against the table and against the strikes' own spectral peaks, bits and the tracking gap, what
the innovation still holds, how alike the takes' bursts are. ``render`` writes the listening files and reads how
well each free run follows its take's partial envelopes.
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import soundfile as sf

from pianonn import grown, grown_fit as gf
from pianonn.music_analysis import key_partials

SR = grown.SR
ROOT = os.environ.get("PIANONN_TAKES", "data/pianoteq/steinway_d_dry")          # another instrument's takes: its folder
HELD = (50, 90)


def load_key(key, noise_dbfs, dur=3.0, seed=0, sets=("main",)):
    idx = [d for d in json.load(open(os.path.join(ROOT, "index.json"))) if d["key"] == key and d["set"] in sets]
    R = 10 ** (noise_dbfs / 10)
    train, held, clean = [], [], {}
    for d in idx:
        n = d["note_on"] + int(dur * SR)
        x, sr = sf.read(os.path.join(ROOT, d["file"]), start=d["start"], frames=n, dtype="float64", always_2d=True)
        assert sr == SR
        x = x[:, 0]
        rng = np.random.default_rng([seed, key, d["vel"], d["take"]])
        c = gf.Clip(x + rng.normal(0, np.sqrt(R), len(x)), d["note_on"], R, d["vel"], d["take"], {"peak": d["peak_dbfs"]})
        clean[(d["vel"], d["take"])] = x
        (held if d["vel"] in HELD else train).append(c)
    return train, held, clean


def seed_model(key, how, mined, fmax, train):
    if how == "table":
        f = key_partials(mined, fmax)[key]
    else:
        f1 = 440.0 * 2 ** ((key - 69) / 12)
        f = f1 * np.arange(1, int(fmax / f1) + 1)
    rate = 6.908 / np.maximum(0.3, 12.0 * (f / 50.0) ** -0.6)
    Q = {}
    for v in sorted({c.vel for c in train}):
        p = np.mean([np.mean(c.y[c.on:c.on + int(0.05 * SR)] ** 2) for c in train if c.vel == v])
        Q[v] = np.full(len(f), max(p / len(f), train[0].R))
    return gf.KeyModel(f, rate, np.arange(len(f)), Q, lead_ms=0.5, len_ms=4.0, periods=4.0)


def spectral_peaks(clean, vels, on, f_ref, half, t0=0.05, dur=2.9):
    """The strikes' own partial frequencies, without the filter: the mean power spectrum of the clean strikes
    (t0 to t0 + dur after the note-on, Hann, zero-padded 8x), its maximum within +-half Hz of each reference frequency,
    parabolic on the log power. Returns (frequency, dB over the spectrum's median nearby)."""
    n = int(dur * SR)
    nfft = int(2 ** np.ceil(np.log2(n * 8)))
    win = np.hanning(n)
    S = 0.0
    for (v, tk), x in clean.items():
        if v in vels:
            S = S + np.abs(np.fft.rfft(x[on + int(t0 * SR):on + int(t0 * SR) + n] * win, nfft)) ** 2
    fr = np.fft.rfftfreq(nfft, 1 / SR)
    out = []
    for f in f_ref:
        sel = np.nonzero((fr > f - half) & (fr < f + half))[0]
        i = sel[np.argmax(S[sel])]
        a, b, c = np.log(S[i - 1] + 1e-300), np.log(S[i] + 1e-300), np.log(S[i + 1] + 1e-300)
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        wide = (fr > f - 40) & (fr < f + 40)
        out.append((fr[i] + d * (fr[1] - fr[0]), 10 * np.log10(S[i] / np.median(S[wide]))))
    return np.array(out)


def read(log, name, m, held, floors=(1.0, 10.0, 100.0)):
    """Held-out bits by floor: white (total and by window) and band-wise (total and after 100 ms)."""
    out = {"modes": int(m.K)}
    for bw in floors:
        es = gf.innovations(m, held, bw)
        tot = gf.bits(m, held, bw, es=es)
        win, pre = gf.bits_by_window(m, held, bw, es)
        bb, bb_late = gf.band_bits(m, held, bw, es=es), gf.band_bits(m, held, bw, es=es, t0=0.1)
        out[f"bw{bw:g}"] = {"white": tot, "win": win, "pre": pre, "band": bb, "band_late": bb_late}
        log(f"   {name:28s} floor {bw:5.1f} Hz: white {tot:6.3f} bits (0-20 ms {win[0]:.2f}, 20-100 {win[1]:.2f}, 100-500 {win[2]:.2f}, "
            f"0.5-3 s {win[3]:.2f}; before {pre:.3f}) | band-wise {bb:6.3f}, after 100 ms {bb_late:6.3f}")
    a, b = out[f"bw{floors[0]:g}"], out[f"bw{floors[-1]:g}"]
    out["gap_white"], out["gap_band"] = a["white"] - b["white"], a["band_late"] - b["band_late"]
    log(f"   {'':28s} tracking gap (floor {floors[0]:g} minus {floors[-1]:g} Hz): white {out['gap_white']:+.3f} bits, "
        f"band-wise after 100 ms {out['gap_band']:+.3f}")
    return out


def compare_freqs(log, m, f_tab, peaks, label):
    """The fitted modes against the table and against the strikes' own spectral peaks (those 15 dB over their
    surroundings), in cents; for clusters with several modes, the strongest (largest burst variance) mode."""
    qm = np.mean(np.stack(list(m.Q.values())), 0)
    rows = []
    for i, ft in enumerate(f_tab):
        k = np.argmin(np.abs(m.f - ft))
        mates = np.nonzero(m.cluster == m.cluster[k])[0]
        k = mates[np.argmax(qm[mates])]
        rows.append((i + 1, ft, m.f[k], peaks[i, 0], peaks[i, 1], len(mates)))
    r = np.array(rows)
    ok = r[:, 4] > 15
    c_tab = 1200 * np.log2(r[:, 2] / r[:, 1])
    c_pk = 1200 * np.log2(r[:, 2] / r[:, 3])
    c_tp = 1200 * np.log2(r[:, 1] / r[:, 3])
    q = lambda v: f"median |.| {np.median(np.abs(v)):.3f}, p90 {np.percentile(np.abs(v), 90):.3f}, max {np.abs(v).max():.3f}"
    log(f"   {label}: partials with a clear spectral peak: {int(ok.sum())} of {len(r)}")
    if ok.sum():
        log(f"      fitted - spectral peak (cents): {q(c_pk[ok])};  Hz: median |.| {np.median(np.abs(r[ok, 2] - r[ok, 3])):.4f}, max {np.abs(r[ok, 2] - r[ok, 3]).max():.3f}")
        log(f"      fitted - table (cents):         {q(c_tab[ok])}")
        log(f"      table - spectral peak (cents):  {q(c_tp[ok])}")
    return {"n": r[:, 0].tolist(), "f_table": r[:, 1].tolist(), "f_fit": r[:, 2].tolist(), "f_peak": r[:, 3].tolist(),
            "peak_db": r[:, 4].tolist(), "modes_in_cluster": r[:, 5].tolist()}


def whats_left(log, m, clips, bw):
    """The innovation after 100 ms, in units of the white floor: the share of its excess power (over the floor) within
    2 Hz of a mode, and the mean excess in dB near the modes and away from them."""
    fr, S = gf.innovation_spectrum(m, clips, bw)
    near = np.zeros(len(fr), bool)
    for f in m.f:
        near |= np.abs(fr - f) < 2.0
    band = (fr > 30) & (fr < 11500)
    ex = np.maximum(S - 1.0, 0.0)
    tot = ex[band].sum()
    share = ex[band & near].sum() / max(tot, 1e-30)
    lvl = 10 * np.log10(np.mean(S[band]))
    log(f"   innovation after 100 ms, floor {bw:g} Hz: mean level {lvl:+.2f} dB re the noise; mean near the modes (+-2 Hz) "
        f"{10 * np.log10(np.mean(S[band & near])):+.2f} dB, away {10 * np.log10(np.mean(S[band & ~near])):+.2f} dB; "
        f"share of the excess power within 2 Hz of a mode: {share * 100:.0f} %")
    return {"level_db": float(lvl), "near_db": float(10 * np.log10(np.mean(S[band & near]))),
            "away_db": float(10 * np.log10(np.mean(S[band & ~near]))), "share_near": float(share)}


def burst_alike(log, m, clips, bw):
    """How alike the three takes of one velocity are, in the innovation and in the signal: the deterministic share
    d of the power in windows after the note-on (takes aligned within +-8 samples by the signal's cross-correlation):
    |mean of the takes|^2 = d P + (1 - d) P / 3."""
    es = gf.innovations(m, clips, bw)
    wins = [(-0.001, 0.005), (0.005, 0.02), (0.02, 0.05), (0.05, 0.2)]
    by = {}
    for c, e in zip(clips, es):
        by.setdefault(c.vel, []).append((c, e))
    res = {"e": [], "y": []}
    for v, lst in sorted(by.items()):
        if len(lst) < 3:
            continue
        on = lst[0][0].on
        ref = lst[0][0].y[on - 48:on + 1200]
        shifts = [0]
        for c, _ in lst[1:]:
            cc = [np.dot(ref, c.y[on - 48 + s:on + 1200 + s]) for s in range(-8, 9)]
            shifts.append(int(np.argmax(cc)) - 8)
        for which in ("e", "y"):
            row = []
            for a, b in wins:
                seg = np.stack([(e if which == "e" else c.y)[on + s + int(a * SR):on + s + int(b * SR)] for (c, e), s in zip(lst, shifts)])
                P = np.mean(seg ** 2)
                Pm = np.mean(seg.mean(0) ** 2)
                row.append((3 * Pm / P - 1) / 2)
            res[which].append(row)
    for which, lab in (("e", "innovation"), ("y", "signal")):
        r = np.array(res[which])
        log(f"   takes alike, {lab:10s}: deterministic share, median over {len(r)} velocities, by window "
            + "  ".join(f"{int(a * 1000)}..{int(b * 1000)} ms {np.median(r[:, i]):.2f}" for i, (a, b) in enumerate(wins))
            + f"   (as a level under the take: " + " ".join(f"{10 * np.log10(max(1 - np.median(r[:, i]), 1e-6)):.0f}" for i in range(len(wins))) + " dB)")
    return {k: np.array(v).tolist() for k, v in res.items()}


def val_bits(m, train, bw=1.0, take=2):
    v = [c for c in train if c.take == take]
    return gf.bits(m, v, bw), gf.band_bits(m, v, bw)


def priors(m, train, log, rounds=2):
    """The strike's prior (EM per cluster) and the attack's noise profile, alternated."""
    info = gf.cluster_prior(m, train)
    for r in range(rounds):
        gf.attack_profile(m, train, 1.0, log=log if r == rounds - 1 else None)
        info = gf.cluster_prior(m, train, log=log if r == rounds - 1 else None)
    return info


def cmd_fit(a):
    out = os.path.join(a.out, f"key{a.key}_{a.seed_from}_n{int(-a.noise)}")
    os.makedirs(out, exist_ok=True)
    fh = open(os.path.join(out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    t00 = time.perf_counter()
    mined = json.load(open("runs/pianoteq/measure/mined.json"))
    train, held, clean = load_key(a.key, a.noise, a.dur)
    f_tab = key_partials(mined, a.fmax)[a.key]
    tv = {c.vel for c in train}
    peaks = spectral_peaks(clean, tv, train[0].on, f_tab, half=min(0.3 * f_tab[0], 25.0))
    lv = [10 * np.log10(np.mean(c.y[c.on:c.on + 2400] ** 2)) for c in train]
    log(f"step 2, key {a.key}, seed {a.seed_from}, noise {a.noise:g} dBFS: {len(train)} training strikes ({len(tv)} velocities), "
        f"{len(held)} held out (velocities {HELD}); first-100-ms level {min(lv):.1f} to {max(lv):.1f} dBFS; "
        f"{len(f_tab)} table partials to {a.fmax:g} Hz, {int((peaks[:, 1] > 15).sum())} with a clear spectral peak")
    res = {"key": a.key, "noise": a.noise, "seed_from": a.seed_from}
    m0 = seed_model(a.key, a.seed_from, mined, a.fmax, train)
    if m0.K > 60:
        m0.max_cpl_ms = 20.0
    stages = (10.0, 3.0, 1.0) if a.seed_from == "table" else (100.0, 30.0, 10.0, 3.0, 1.0)
    max_dev = min(3.0, 0.2 * f_tab[0]) if a.seed_from == "table" else 0.45 * m0.f[0]
    gf.update_Q(m0, train, stages[0])
    res["start"] = read(log, "start", m0, held)
    res["start_freqs"] = compare_freqs(log, m0, f_tab, peaks, "start")

    # 1. the gradient fit, one mode per partial
    t0 = time.perf_counter()
    m = gf.fit(m0, train, stages=stages, maxiter=a.maxiter, log=log, f_range=0.45 * f_tab[0], max_dev=max_dev)
    log(f"   fitted in {time.perf_counter() - t0:.0f} s (each mode held within {max_dev:.1f} Hz of its seed)")
    res["fit_freqs"] = compare_freqs(log, m, f_tab, peaks, "fitted")
    res["fit_plain"] = read(log, "fitted, one mode per partial", m, held)
    res["fit_left"] = whats_left(log, m, train, 1.0)

    # 2. growth: the search step, then new partials where lines are left; then the priors
    t0 = time.perf_counter()
    g, counts = gf.regrow(m, train, 1.0, log=log, max_modes=a.max_modes)
    res["search"] = {"modes": int(g.K), "counts": counts}
    res["grown_plain"] = read(log, "after the search step", g, held, floors=(1.0, 100.0))
    for rnd in range(a.new_rounds):
        props = [p for p in gf.propose(g, train, 1.0, max_new=a.max_new, near_hz=6.0) if p[1] is None]
        log(f"   lines left away from the modes (round {rnd + 1}): {len(props)} "
            f"(at {np.round([p[0] for p in props[:12]], 1).tolist()} Hz, {np.round([p[2] for p in props[:12]], 1).tolist()} dB over the floor)")
        if not props:
            break
        vb1 = val_bits(g, train)
        g2 = g.copy()
        for f, _, _ in props:
            g2.add_mode(f, float(np.median(g2.rate)), int(g2.cluster.max()) + 1, q_ratio=1.0)
        g2, counts2 = gf.regrow(g2, train, 1.0, log=log, max_modes=a.max_modes)
        vb2 = val_bits(g2, train)
        ok = vb2[1] < vb1[1]
        log(f"   the third takes (white / band-wise bits, floor 1 Hz): {vb1[0]:.4f} / {vb1[1]:.4f} -> {vb2[0]:.4f} / {vb2[1]:.4f}  -> {'kept' if ok else 'rejected'}")
        res[f"new{rnd + 1}"] = {"proposed": [p[0] for p in props], "val": vb2, "kept": bool(ok), "modes": int(g2.K)}
        if not ok:
            break
        g = g2
    log("   the priors, one mode per partial:")
    res["one_prior"] = priors(m, train, log)
    log("   the priors, grown bank:")
    res["grown_prior"] = priors(g, train, log)
    vb0, vb1 = val_bits(m, train), val_bits(g, train)
    log(f"   the third takes (white / band-wise bits, floor 1 Hz): one mode per partial {vb0[0]:.4f} / {vb0[1]:.4f}, grown {vb1[0]:.4f} / {vb1[1]:.4f}")
    res["val"] = {"one": vb0, "grown": vb1}
    log(f"   growth and priors took {time.perf_counter() - t0:.0f} s")
    gf.save_model(os.path.join(out, "fit.npz"), m)
    gf.save_model(os.path.join(out, "grown.npz"), g)
    res["fit"] = read(log, "one mode per partial, priors", m, held)
    res["grown"] = read(log, "grown, priors", g, held)
    for name, mm in (("one", m), ("grown", g)):
        cal = gf.calibration(mm, held, 1.0)
        res[f"{name}_cal"] = cal.tolist()
        log(f"   {name}: e^2 / F on the held-out strikes (dB) 0-20 ms {cal[0]:+.1f}, 20-100 {cal[1]:+.1f}, 100-500 {cal[2]:+.1f}, 0.5-3 s {cal[3]:+.1f}")
    res["grown_freqs"] = compare_freqs(log, g, f_tab, peaks, "grown")
    res["grown_left"] = whats_left(log, g, train, 1.0)
    res["grown_left10"] = whats_left(log, g, train, 10.0)
    res["alike"] = burst_alike(log, g, train, 1.0)
    npc = np.bincount(g.cluster)
    log(f"   modes per partial in the grown bank: " + " ".join(f"{c}: {int(np.sum(npc == c))}" for c in sorted(set(npc))) + f"; {g.K} modes")
    for cl in range(min(4, len(npc))):
        k = np.nonzero(g.cluster == cl)[0]
        o = np.argsort(g.f[k])
        log(f"      {np.mean(g.f[k]):9.2f} Hz: offsets from the table (Hz) {np.round(g.f[k][o] - f_tab[np.argmin(np.abs(f_tab - np.mean(g.f[k])))], 2).tolist()}, "
            f"T60 (s) {np.round(6.908 / g.rate[k][o], 2).tolist()}")
    res["modes_per_partial"] = npc.tolist()
    json.dump(res, open(os.path.join(out, "results.json"), "w"))
    log(f"   total {time.perf_counter() - t00:.0f} s")


def partial_env(x, on, fcs, half):
    """[P, T] the partials' envelopes in dB (the band fc +- half, from 0.1 s after the note-on)."""
    X = np.fft.fft(x)
    return np.stack([20 * np.log10(np.abs(gf._baseband(X, len(x), fc, half, on / SR + 0.1, len(x) / SR - 0.05)[0]) + 1e-12)
                     for fc in fcs])


def cmd_render(a):
    src = os.path.join(a.out, f"key{a.key}_{a.seed_from}_n{int(-a.noise)}")
    fh = open(os.path.join(src, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    models = {"grown": gf.load_model(os.path.join(src, "grown.npz")), "one": gf.load_model(os.path.join(src, "fit.npz"))}
    mined = json.load(open("runs/pianoteq/measure/mined.json"))
    train, held, clean = load_key(a.key, a.noise, a.dur)
    f_tab = key_partials(mined, a.fmax)[a.key]
    peaks = spectral_peaks(clean, {c.vel for c in train}, train[0].on, f_tab, half=min(0.3 * f_tab[0], 25.0))
    fcs = f_tab[:12][peaks[:12, 1] > 15][:10]
    half = min(25.0, 0.45 * f_tab[0])
    dst = os.path.join(a.samples, f"key{a.key}_n{int(-a.noise)}_{a.seed_from}")
    os.makedirs(dst, exist_ok=True)
    rng = np.random.default_rng(5)
    allc = train + held
    noise_env = partial_env(np.random.default_rng(1).normal(0, np.sqrt(train[0].R), len(train[0].y)), train[0].on, fcs, half)
    nlev = 10 * np.log10(np.mean(10 ** (noise_env / 10), 1))
    variants = ([("grown", bw, b, "model") for bw in a.floors for b in a.bursts] + [("grown", 1.0, b, "true") for b in a.bursts]
                + [("one", bw, b, "model") for bw in a.floors for b in a.bursts])
    listen = {("grown", 1.0, 0.0, "model"), ("grown", 1.0, 20.0, "model"), ("grown", 1.0, 100.0, "model"), ("grown", 10.0, 20.0, "model"),
              ("grown", 1.0, 20.0, "true"), ("one", 1.0, 20.0, "model"), ("one", 10.0, 20.0, "model")}
    table = {v: [] for v in variants}
    tt = []
    log(f"render, key {a.key}, noise {a.noise:g} dBFS: how well each free run follows its take: the RMS difference (dB) of the "
        f"envelopes of {len(fcs)} partials over 0.1-2.95 s, where the take's partial is 10 dB over the noise in its band")
    for v in a.vels:
        c0 = [c for c in allc if c.vel == v and c.take == 0][0]
        env0 = partial_env(c0.y, c0.on, fcs, half)
        mask = env0 > (nlev[:, None] + 10.0)
        err = lambda x: float(np.sqrt(np.mean((partial_env(x, c0.on, fcs, half) - env0)[mask] ** 2))) if mask.any() else float("nan")
        tt.append(float(np.mean([err(c.y) for c in allc if c.vel == v and c.take != 0])))
        tag = f"v{v:03d}"
        if v in a.listen_vels:
            sf.write(os.path.join(dst, f"{tag}_take.wav"), c0.y, SR, subtype="PCM_16")
        for var in variants:
            name, bw, burst, level = var
            y = gf.render(models[name], c0, bw, burst, rng, level=level)
            table[var].append(err(y))
            if v in a.listen_vels and var in listen:
                sf.write(os.path.join(dst, f"{tag}_{name}_floor{bw:g}_burst{burst:g}_{level}.wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
    log(f"   velocities {a.vels}; another take of the same velocity against the take: " + " ".join(f"{x:.2f}" for x in tt) + f"  (mean {np.nanmean(tt):.2f} dB)")
    out = {"another_take": tt, "vels": a.vels, "partials": fcs.tolist()}
    for (name, bw, burst, level), errs in table.items():
        log(f"   {('grown bank' if name == 'grown' else 'one mode per partial'):22s} floor {bw:4.1f} Hz, own innovation for {burst:5.1f} ms, white at the {level:5s} level: "
            + " ".join(f"{x:5.2f}" for x in errs) + f"  (mean {np.nanmean(errs):.2f} dB)")
        out[f"{name}_floor{bw:g}_burst{burst:g}_{level}"] = errs
    json.dump(out, open(os.path.join(src, "render.json"), "w"))
    open(os.path.join(dst, "README.txt"), "w").write(
        "Grown synth, step 2 renders (docs/grown_synth.md). <vel>_take: Pianoteq's strike + the added noise (the reference).\n"
        "grown / one: the grown bank / one mode per partial. floor<Hz>: the tracking floor. burst<ms>: the take's own\n"
        "innovation for that long from 2 ms before the note-on, white noise after (burst0: white everywhere, so the\n"
        "strike's partial amplitudes are drawn from the prior). model / true: the white noise's level is the filter's own\n"
        "prediction / the take's innovation's.\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "render"])
    ap.add_argument("--key", type=int, default=60)
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--seed_from", default="table", choices=["table", "harmonic"])
    ap.add_argument("--fmax", type=float, default=10000.0)
    ap.add_argument("--dur", type=float, default=3.0)
    ap.add_argument("--maxiter", type=int, default=60)
    ap.add_argument("--max_modes", type=int, default=8)
    ap.add_argument("--new_rounds", type=int, default=1)
    ap.add_argument("--max_new", type=int, default=40)
    ap.add_argument("--out", default="runs/grown/step2")
    ap.add_argument("--samples", default="samples/grown_step2")
    ap.add_argument("--floors", type=float, nargs="*", default=[1.0, 10.0])
    ap.add_argument("--bursts", type=float, nargs="*", default=[0.0, 20.0, 100.0])
    ap.add_argument("--vels", type=int, nargs="*", default=[20, 40, 50, 70, 90, 112])
    ap.add_argument("--listen_vels", type=int, nargs="*", default=[20, 50, 90, 112])
    a = ap.parse_args()
    {"fit": cmd_fit, "render": cmd_render}[a.cmd](a)

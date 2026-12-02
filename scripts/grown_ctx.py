"""The modal piano fitted from music, stage 1 on Pianoteq (docs/grown_synth.md 15.4). CPU only.

    python scripts/grown_ctx.py sep                       # step A: u per (strike, partial), from the MIDI alone
    python scripts/grown_ctx.py truth                     # step B, known answer 1: two pieces by our own modal renderer
    python scripts/grown_ctx.py fit --piece 3 [--source ka1] [--prior ridge]   # step B: one piece's amplitudes
    python scripts/grown_ctx.py ka1                       # step B, known answer 1: the errors against u, u*
    python scripts/grown_ctx.py ka2 --ustar 0.5           # step B, known answer 2: Pianoteq's music against the table
    python scripts/grown_ctx.py table --ustar 0.5         # step C: curves, sources, attack residuals, coverage
    python scripts/grown_ctx.py play --ustar 0.5          # step C: the 12 excerpts from the music's table, readings
    python scripts/grown_ctx.py page                      # step C: page 1 (blind, the key off the page)

The six pieces are those of the 12 excerpts (15.2), numbered 0-5 by length: 0 is the 141 s piece (excerpt 3), 1 the
251 s one (excerpts 2, 10). Every excerpt's 4 s of context and 8 s are held out of every fit (no weight; strikes with
their onset inside are nuisance). Banks: ``runs/grown/step3/bank_n54`` (the modes, the strike prior, the attack's
profile, the damper's rate); the isolated-take tables of 14.3: ``runs/grown/modal/table_n54``.
"""
import argparse
import json
import os
import pickle
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn import grown_ctx as gc, grown_fit as gf  # noqa: E402
from pianonn.bench import effective_ends  # noqa: E402

SR = gc.SR
MUSIC = "data/pianoteq/steinway_d_dry_music"
BENCH = "data/pianoteq/bench/bench.pkl"
BANK = "runs/grown/step3/bank_n54"
TABLE = "runs/grown/modal/table_n54"
OUT = "runs/grown/ctx"
NOISE_DB = -54.0
LEAD = 48                                       # the attack residual starts 2 ms before the note-on
RESID_MS = 150.0


def logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


def pieces():
    """The six pieces, shortest first: id, audio, midi, the excerpts (index, ts, preroll)."""
    ex = pickle.load(open(BENCH, "rb"))
    idx = {r["id"]: r for r in json.load(open(os.path.join(MUSIC, "index.json")))}
    by = {}
    for i, e in enumerate(ex):
        by.setdefault(e["id"], []).append((i, float(e["ts"]), float(e["preroll"])))
    out = []
    for pid, exs in by.items():
        r = idx[pid]
        out.append({"id": pid, "audio": os.path.join(MUSIC, r["audio"]), "midi": os.path.join(MUSIC, r["midi"]),
                    "excerpts": sorted(exs), "frames": sf.info(os.path.join(MUSIC, r["audio"])).frames})
    out.sort(key=lambda p: p["frames"])
    return out


def soft_at(z, t):
    st, sv = z["soft_t"], z["soft_v"]
    k = np.searchsorted(st, t, side="right") - 1
    return np.where(k >= 0, np.clip(sv[np.clip(k, 0, None)] / 127.0, 0.0, 1.0), 0.0) if len(st) else np.zeros(len(t))


def load_banks(keys):
    models, damp = {}, {}
    for k in keys:
        p = os.path.join(BANK, f"key{k}.npz")
        if os.path.exists(p):
            models[k] = gf.load_model(p)
            damp[k] = float(np.load(p)["damp"])
    return models, damp


def piece_design(P, prior="bank", ridge=1.0, T=None):
    z = np.load(P["midi"])
    notes = z["notes"]
    ends = effective_ends(notes, z["sustain_t"], z["sustain_v"])
    T = P["frames"] if T is None else T
    keep = notes[:, 1] < T / SR
    notes, ends = notes[keep], ends[keep]
    models, damp = load_banks(sorted({int(k) for k in notes[:, 0]}))
    held = [(ts - pre, ts + 8.0) for _, ts, pre in P["excerpts"]]
    D = gc.Design(T, notes, ends, models, damp, 10 ** (NOISE_DB / 10), held=held, soft=soft_at(z, notes[:, 1]),
                  prior=prior, ridge=ridge)
    return D, notes, ends, models, damp


def read_left(path, start=0, frames=-1):
    x, sr = sf.read(path, start=start, frames=frames, dtype="float64", always_2d=True)
    assert sr == SR
    return x[:, 0]


# ---- step A ----

REG = [(21, 44), (45, 68), (69, 92), (93, 108)]
RANKS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 99)]


def cmd_sep(a):
    log = logger(os.path.join(OUT, "A", "log.txt"))
    for i in a.pieces:
        P = pieces()[i]
        t0 = time.perf_counter()
        D = piece_design(P)[0]
        r = gc.separability(D)
        np.savez(os.path.join(OUT, "A", f"piece{i}.npz"), key=D.key, on=D.on, vel=D.vel, nuis=D.nuis, **r)
        k = D.key[r["strike"]]
        sel = ~D.nuis[r["strike"]]
        u = r["u"]
        log(f"piece {i} ({P['id'][17:60]}, {P['frames'] / SR:.0f} s): {D.S} strikes ({D.skipped} on keys without a bank, "
            f"{int(D.nuis.sum())} nuisance), {len(u)} (strike, partial) pairs; {time.perf_counter() - t0:.0f} s")
        log(f"   all (not nuisance, n {int(sel.sum())}): u >= 0.9 {np.mean(u[sel] >= 0.9):.2f}, >= 0.5 {np.mean(u[sel] >= 0.5):.2f}, median {np.median(u[sel]):.2f}")
        for lo, hi in REG:
            for rlo, rhi in RANKS:
                m = sel & (k >= lo) & (k <= hi) & (r["rank"] >= rlo) & (r["rank"] <= rhi)
                if m.sum():
                    log(f"   keys {lo}-{hi}, partial {rlo}{'' if rlo == rhi else '-' + str(rhi) if rhi < 99 else '+'}: n {int(m.sum()):6d}, "
                        f"u >= 0.9 {np.mean(u[m] >= 0.9):.2f}, >= 0.5 {np.mean(u[m] >= 0.5):.2f}, median {np.median(u[m]):.2f}")


# ---- step B ----

def tables(keys):
    import grown_modal as gm
    ns = argparse.Namespace(out="runs/grown/modal", tag="", noise=NOISE_DB)
    tab, stab = {}, {}
    for k in keys:
        if os.path.exists(os.path.join(TABLE, f"key{k}.npz")):
            tab[k] = gm.load_table(ns, k)
        if os.path.exists(os.path.join(TABLE, f"soft_key{k}.npz")):
            stab[k] = gm.load_table(ns, k, soft=True)
    return tab, stab


def cmd_truth(a):
    """Known answer 1: a piece rendered by our own modal renderer from 14.3's tables (each note: one take at random,
    the soft pedal as strike_soft has it, the attack residual), white noise at -54 dBFS."""
    import grown_modal as gm
    log = logger(os.path.join(OUT, "B", "log.txt"))
    for i in a.pieces:
        P = pieces()[i]
        D, notes, ends, models, damp = piece_design(P)
        tab, stab = tables(sorted(models))
        rng = np.random.default_rng([11, i])
        A, y = [], np.zeros(D.T)
        for s in range(D.S):
            k, v, w = int(D.key[s]), float(D.vel[s]), float(D.soft[s])
            tk = int(rng.integers(0, 3))
            if w > 0.02 and k in stab:
                As, r = gm.strike_soft(models[k], tab[k], stab[k], v, tk, w)
            else:
                As, r = gm.strike_for(models[k], tab[k], v, tk)
            A.append(As)
            if a.no_resid:
                continue
            a0 = int(D.on[s]) - LEAD
            n = min(len(r), D.T - a0)
            y[max(a0, 0):a0 + n] += r[max(-a0, 0):n]
        y = D.synth(D.from_bank(A), out=y)
        clean = y.copy()
        y += rng.normal(0, np.sqrt(D.R), D.T)
        path = os.path.join(OUT, "B", f"{a.ka}_piece{i}.npz")
        np.savez(path, y=y.astype(np.float64), A=np.concatenate(A), K=D.K, key=D.key, on=D.on)
        log(f"known answer 1 ({a.ka}), piece {i}: {D.S} strikes rendered from the isolated-take tables ({'with' if not a.no_resid else 'without'} the attack residuals), level {10 * np.log10(np.mean(clean ** 2)):.1f} dBFS, "
            f"noise {NOISE_DB:g} dBFS -> {path}")


def cmd_fit(a):
    log = logger(os.path.join(OUT, "B", "log.txt"))
    for i in a.pieces:
        P = pieces()[i]
        t0 = time.perf_counter()
        D = piece_design(P, prior=a.prior, ridge=a.ridge)[0]
        if a.source != "pianoteq":
            y = np.load(os.path.join(OUT, "B", f"{a.source}_piece{i}.npz"))["y"]
        else:
            y = read_left(P["audio"])[:D.T]
        ptag = a.prior
        if a.prior == "ridge" and a.ridge_auto:            # the piece's mean power spread over one strike's modes
            D.ridge = 2.0 * float(np.mean(y ** 2)) / float(np.mean(D.K))
            ptag = "ridgeauto"
            log(f"   flat ridge from the piece: {D.ridge:.2e} per mode (|a|^2)")
        check = None
        if a.source != "pianoteq" and os.path.exists(os.path.join(OUT, "A", f"piece{i}.npz")):
            at = unpack(np.load(os.path.join(OUT, "B", f"{a.source}_piece{i}.npz")), D)
            Pt, U, R = gc.partial_power(D, at), u_map(i), D.R
            bd = {k: gc.bands(D.models[k]) for k in D.kd}
            sel = [(q, u) for q, u in U.items() if not D.nuis[q[0]] and band_snr_db(Pt[q], bd[int(D.key[q[0]])][q[1]][1], R) >= 20]

            def check(it, x):
                Pf = gc.partial_power(D, x)
                e = np.array([10 * np.log10((Pf[q] + 1e-300) / (Pt[q] + 1e-300)) for q, _ in sel])
                u = np.array([u for _, u in sel])
                return " | ".join(f"u >= {g}: median {np.median(e[u >= g]):+.2f}, |.| {np.median(np.abs(e[u >= g])):.2f} dB, p90 {np.percentile(np.abs(e[u >= g]), 90):.2f}"
                                  for g in (0.9, 0.5, 0.0))
        t1 = time.perf_counter()
        D.precond()
        t2 = time.perf_counter()
        x, info = D.solve(y, tol=a.tol, maxiter=a.maxiter, log=log, check=check, every=a.every)
        t3 = time.perf_counter()
        tag = f"{a.source}_{ptag}"
        np.savez(os.path.join(OUT, "B", f"fit_{tag}_piece{i}.npz"), a=x, key=D.key, on=D.on, vel=D.vel, K=D.K, resid=np.array(info["resid"]))
        log(f"fit {tag}, piece {i} ({P['frames'] / SR:.0f} s): {D.S} strikes, {D.N} complex amplitudes; design {t1 - t0:.0f} s, "
            f"preconditioner {t2 - t1:.0f} s, {info['iters']} CG iterations to {info['resid'][-1]:.1e} in {t3 - t2:.0f} s "
            f"({(t3 - t2) / max(info['iters'], 1):.1f} s each)")



# ---- step B: the readings ----

def unpack(z, D):
    """The true amplitudes saved by ``truth`` (bank order, concatenated) -> the design's order."""
    parts = np.split(z["A"], np.cumsum(z["K"])[:-1])
    return D.from_bank(parts)


def u_map(i):
    z = np.load(os.path.join(OUT, "A", f"piece{i}.npz"))
    return {(int(s), int(c)): float(u) for s, c, u in zip(z["strike"], z["cluster"], z["u"])}


def band_snr_db(P, half, R):
    """A partial's power at the strike (sum |a|^2 / 2) over the noise's power in its band (4 R half / SR), dB."""
    return 10 * np.log10(np.maximum(P, 1e-300) / 2 / (4 * R * half / SR))


def u_star(u, err, grid=np.arange(0.0, 0.901, 0.05), width=0.1, lim=3.0, min_n=20):
    """The lowest u at which the 90th percentile of |error| stays under lim: per bin [g, g + width) on the grid (the
    last bin closed at 1), the lowest g from which every bin above passes. Returns (u*, [(g, n, p90)])."""
    rows = []
    for g in grid:
        m = (u >= g) & ((u < g + width) if g + width < 1.0 else (u <= 1.0))
        rows.append((float(g), int(m.sum()), float(np.percentile(np.abs(err[m]), 90)) if m.sum() >= min_n else float("nan")))
    best = None
    for g, n, p in rows[::-1]:
        if np.isfinite(p) and p >= lim:
            break
        best = g
    return best, rows


def cmd_ka1(a):
    log = logger(os.path.join(OUT, "B", f"{a.source if a.source != 'pianoteq' else 'ka1'}.txt"))
    R = 10 ** (NOISE_DB / 10)
    rows = []
    for i in a.pieces:
        P = pieces()[i]
        D, notes, ends, models, damp = piece_design(P)
        at = unpack(np.load(os.path.join(OUT, "B", f"{a.source if a.source != 'pianoteq' else 'ka1'}_piece{i}.npz")), D)
        fits = {}
        for pr in ("bank", "ridge", "ridgeauto"):
            f = os.path.join(OUT, "B", f"fit_{a.source if a.source != 'pianoteq' else 'ka1'}_{pr}_piece{i}.npz")
            if os.path.exists(f):
                fits[pr] = gc.partial_power(D, np.load(f)["a"])
        U = u_map(i)
        Pt = gc.partial_power(D, at)
        bd = {k: gc.bands(models[k]) for k in models}
        for (s, c), u in U.items():
            if D.nuis[s]:
                continue
            k = int(D.key[s])
            row = [i, s, k, c, u, band_snr_db(Pt[(s, c)], bd[k][c][1], R)]
            for pr in ("bank", "ridge", "ridgeauto"):
                row.append(10 * np.log10((fits[pr][(s, c)] + 1e-300) / (Pt[(s, c)] + 1e-300)) if pr in fits else np.nan)
            rows.append(row)
    X = np.array(rows, float)
    u, snr, eb, er, ea = X[:, 4], X[:, 5], X[:, 6], X[:, 7], X[:, 8]
    loud = snr >= 20
    log(f"known answer 1 ({a.source}; pieces {a.pieces}, our own modal render from the isolated-take tables, noise {NOISE_DB:g} dBFS): "
        f"{len(X)} (strike, partial) pairs outside the held-out stretches, {int(loud.sum())} standing 20 dB over the noise in their band")
    log("   error of each partial's power (fit / truth, dB) against u; partials 20 dB over the noise; bank prior | flat ridge")
    edges = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = loud & (u >= lo) & (u < hi)
        if m.sum():
            s_r = "".join(f" | {nm} median {np.median(q[m]):+.2f}, |.| median {np.median(np.abs(q[m])):.2f}, p90 {np.percentile(np.abs(q[m]), 90):.2f}"
                          for nm, q in (("ridge 1", er), ("ridge from the piece", ea)) if np.isfinite(q[m]).all())
            log(f"   u {lo:.1f}-{min(hi, 1):.1f}: n {int(m.sum()):6d}; median {np.median(eb[m]):+.2f}, |.| median {np.median(np.abs(eb[m])):.2f}, "
                f"p90 {np.percentile(np.abs(eb[m]), 90):.2f}" + s_r)
    m = loud & (u >= 0.9)
    med, p90 = np.median(np.abs(eb[m])), np.percentile(np.abs(eb[m]), 90)
    log(f"   PASS criterion (u >= 0.9, 20 dB over the noise; median |error| < 0.5 dB, p90 < 2 dB): median {med:.2f}, p90 {p90:.2f} -> "
        f"{'pass' if med < 0.5 and p90 < 2.0 else 'FAIL'}")
    for i in a.pieces:
        mm = m & (X[:, 0] == i)
        log(f"      piece {i}: n {int(mm.sum())}, median |error| {np.median(np.abs(eb[mm])):.2f}, p90 {np.percentile(np.abs(eb[mm]), 90):.2f}")
    for lo in (30, 40):
        mm = m & (snr >= lo)
        log(f"      (not a criterion) u >= 0.9 and {lo} dB over the noise: n {int(mm.sum())}, median |error| {np.median(np.abs(eb[mm])):.2f}, p90 {np.percentile(np.abs(eb[mm]), 90):.2f}")
    us, rows_u = u_star(u[loud], eb[loud])
    log(f"   u*: the lowest u at which the p90 of |error| stays under 3 dB (bins of 0.1 on a 0.05 grid): {us}   "
        + " ".join(f"[{g:.2f}: n {n}, {p:.2f}]" for g, n, p in rows_u))
    for nm, q in (("the flat ridge at 1", er), ("the flat ridge from the piece", ea)):
        if not np.isfinite(q).all():
            continue
        d = np.abs(eb - q)
        for name, mm in (("20 dB over the noise", loud), (f"u >= u* ({us}), 20 dB over", loud & (u >= (us or 0)))):
            log(f"   the bank prior against {nm}, {name}: |difference| median {np.median(d[mm]):.2f} dB, p90 {np.percentile(d[mm], 90):.2f}")
    if a.source == "ka1":
        json.dump({"ustar": us}, open(os.path.join(OUT, "B", "ustar.json"), "w"))
    np.save(os.path.join(OUT, "B", "ka1_rows.npy"), X)


def table_powers(tab, model):
    """The isolated-take table's partial powers: {cluster: [n_vel, n_take]}."""
    return {int(c): np.sum(np.abs(tab["A"][:, :, model.cluster == c]) ** 2, 2) for c in np.unique(model.cluster)}


def cmd_ka2(a):
    log = logger(os.path.join(OUT, "B", "ka2.txt"))
    R = 10 ** (NOISE_DB / 10)
    pts = {}
    left = []
    for i in a.pieces:
        P = pieces()[i]
        D, notes, ends, models, damp = piece_design(P)
        x = np.load(os.path.join(OUT, "B", f"fit_pianoteq_bank_piece{i}.npz"))["a"]
        U = u_map(i)
        Pf = gc.partial_power(D, x)
        for (s, c), u in U.items():
            if D.nuis[s] or D.soft[s] >= 0.02 or u < a.ustar:
                continue
            pts.setdefault((int(D.key[s]), c), []).append((float(D.vel[s]), np.log10(Pf[(s, c)] + 1e-300)))
        # what the modal model leaves outside the attacks
        y = read_left(P["audio"])[:D.T]
        e = y - D.synth(x)
        m = D.w > 0
        for o in D.on:
            m[max(int(o) - LEAD, 0):int(o) + int(RESID_MS * 1e-3 * SR)] = False
        left.append((i, 10 * np.log10(np.mean(e[m] ** 2) / np.mean(y[m] ** 2)), float(m.mean())))
        log(f"   piece {i}: the full modal model leaves {left[-1][1]:.1f} dB of the piece outside the attacks (2 ms before to "
            f"150 ms after every note-on) and the held-out stretches ({100 * left[-1][2]:.0f} % of its samples)")
    tab, _ = tables(sorted({k for k, _ in pts}))
    models, _ = load_banks(sorted(tab))
    diffs, spreads = [], []
    for k in sorted(tab):
        tp = table_powers(tab[k], models[k])
        bd = gc.bands(models[k])
        for c, pw in tp.items():
            if (k, c) not in pts:
                continue
            v, lp = np.array(pts[(k, c)]).T
            cur = gc.velocity_curve(v, lp)
            if cur is None:
                continue
            for j, vv in enumerate(tab[k]["vels"]):
                if vv < cur[0][0] - 5 or vv > cur[0][-1] + 5:              # inside the music's velocities only
                    continue
                pm = pw[j].mean()
                if band_snr_db(pm, bd[c][1], R) < 20:
                    continue
                diffs.append((k, c, vv, 10 * (gc.curve_at(cur, vv) - np.log10(pm))))
                spreads.append(float(np.mean(np.abs(10 * np.log10(pw[j] / pm)))))
    d = np.array([x[3] for x in diffs])
    sp = np.array(spreads)
    kk = np.array([x[0] for x in diffs])
    log(f"known answer 2 (Pianoteq's music, pieces {a.pieces}, u* {a.ustar}): {len(d)} (key, partial, velocity) points of the "
        f"isolated-take table inside the music's velocities, 20 dB over the noise")
    for lo, hi in REG + [(21, 108)]:
        m = (kk >= lo) & (kk <= hi)
        if m.sum():
            log(f"   keys {lo}-{hi}: n {int(m.sum()):5d}; music curve - table: median {np.median(d[m]):+.2f} dB, |.| median {np.median(np.abs(d[m])):.2f}, "
                f"p90 {np.percentile(np.abs(d[m]), 90):.2f}; the takes' spread median {np.median(sp[m]):.2f}")
    md, ms = np.median(np.abs(d)), np.median(sp)
    log(f"   PASS criterion (median |difference| <= the takes' spread + 1 dB): {md:.2f} against {ms:.2f} + 1 -> {'pass' if md <= ms + 1 else 'FAIL'}")
    log("   left outside the attacks, by piece (dB re the piece): " + ", ".join(f"{i}: {v:.1f}" for i, v, _ in left)
        + " (single notes, 14.2: -28.5)")


# ---- step C: the table from the music ----

def resid_window():
    L = LEAD + int(RESID_MS * 1e-3 * SR)
    fade = int(0.03 * SR)
    win = np.ones(L)
    win[-fade:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    win[:24] = 0.5 - 0.5 * np.cos(np.pi * np.arange(24) / 24)
    return win


def pool_of(w):
    return "main" if w < 0.02 else ("soft" if w >= 0.5 else None)


def cmd_table(a):
    """Velocity curves, sources and their attack residuals, from the fits of Pianoteq's six pieces."""
    import grown_modal as gm
    log = logger(os.path.join(OUT, "C", "log.txt"))
    os.makedirs(os.path.join(OUT, "C"), exist_ok=True)
    win = resid_window()
    Lr = len(win)
    pts = {}                      # (pool, key, cluster) -> [(vel, log10 P)]
    epts, egram = {}, {}          # the same with the partial's energy over its first second (the fallback's level)
    cands = []
    nrej = {"nuisance": 0, "no pool": 0, "share < 0.9": 0, "note-on in the window": 0, "others within 15 dB": 0}
    models_all, damp_all = {}, {}
    for i in a.pieces:
        P = pieces()[i]
        D, notes, ends, models, damp = piece_design(P)
        models_all.update(models)
        damp_all.update(damp)
        x = np.load(os.path.join(OUT, "B", f"fit_pianoteq_bank_piece{i}.npz"))["a"]
        U = u_map(i)
        Pf = gc.partial_power(D, x)
        y = read_left(P["audio"])[:D.T]
        mall = D.synth(x)
        e = y - mall
        A_bank = D.to_bank(x)
        all_on = np.sort(np.round(notes[:, 1] * SR).astype(np.int64))       # every note-on, banks or not
        for s in range(D.S):
            k, v = int(D.key[s]), float(D.vel[s])
            pool = pool_of(D.soft[s])
            cl = np.unique(models[k].cluster)
            us = np.array([U[(s, int(c))] for c in cl])
            ps = np.array([Pf[(s, int(c))] for c in cl])
            if not D.nuis[s] and pool is not None:
                for c, u, pw in zip(cl, us, ps):
                    if u >= a.ustar:
                        pts.setdefault((pool, k, int(c)), []).append((v, np.log10(pw + 1e-300)))
                        if (k, int(c)) not in egram:
                            egram[(k, int(c))] = gc.energy_gram(models[k], int(c))
                        ii, Gm = egram[(k, int(c))]
                        av = A_bank[s][ii]
                        epts.setdefault((pool, k, int(c)), []).append((v, np.log10(float(np.real(av.conj() @ Gm @ av)) + 1e-300)))
            if D.nuis[s]:
                nrej["nuisance"] += 1
                continue
            if pool is None:
                nrej["no pool"] += 1
                continue
            if np.sum(ps[us >= a.ustar]) < 0.9 * np.sum(ps):
                nrej["share < 0.9"] += 1
                continue
            o = int(D.on[s])
            a0 = o - LEAD
            j0, j1 = np.searchsorted(all_on, a0), np.searchsorted(all_on, a0 + Lr)
            if j1 - j0 > 1 or a0 < 0 or a0 + Lr > D.T:
                nrej["note-on in the window"] += 1
                continue
            own = gf.modal_render(models[k], A_bank[s], Lr, LEAD, end=(D.er[s] - 0) / SR if D.te[s] < gc.BIG else None,
                                  damp=damp.get(k, 0.0))
            others = mall[a0:a0 + Lr] - own
            if 10 * np.log10(np.mean(others ** 2) / max(np.mean(own ** 2), 1e-300)) > -15.0:
                nrej["others within 15 dB"] += 1
                continue
            cands.append({"key": k, "pool": pool, "vel": v, "A": A_bank[s].copy(), "u": dict(zip(cl.tolist(), us.tolist())),
                          "resid": (e[a0:a0 + Lr] * win).astype(np.float32), "piece": i, "strike": s, "soft": float(D.soft[s])})
        log(f"   piece {i}: {D.S} strikes, {sum(1 for c in cands if c['piece'] == i)} sources so far")
    # the curves
    curves, ecurves = {}, {}
    for (pool, k, c), lst in pts.items():
        v, lp = np.array(lst).T
        cur = gc.velocity_curve(v, lp)
        if cur is not None:
            curves[(pool, k, c)] = cur
    for (pool, k, c), lst in epts.items():
        v, lp = np.array(lst).T
        cur = gc.velocity_curve(v, lp)
        if cur is not None:
            ecurves[(pool, k, c)] = cur
    # each source's partials below u*: the prior's main pattern at the curve's power
    nfill = 0
    for c_ in cands:
        k, m = c_["key"], models_all[c_["key"]]
        pa = None
        for c, u in c_["u"].items():
            if u >= a.ustar:
                continue
            pa = gm.prior_amps(m, c_["vel"]) if pa is None else pa
            sel = m.cluster == c
            cur = ecurves.get((c_["pool"], k, c)) or ecurves.get(("main", k, c))
            pat = pa[sel]
            ii, Gm = egram.get((k, c)) or gc.energy_gram(m, c)
            en = float(np.real(pa[ii].conj() @ Gm @ pa[ii]))
            if cur is not None and en > 0:
                pat = pat * np.sqrt(10 ** gc.curve_held(cur, c_["vel"]) / en)
            c_["A"][sel] = pat
            nfill += 1
    # residual curves
    rpts = {}
    for c_ in cands:
        rpts.setdefault((c_["pool"], c_["key"]), []).append((c_["vel"], np.log10(np.sum(c_["resid"].astype(np.float64) ** 2) + 1e-300)))
    rcurves = {kk: gc.velocity_curve(*np.array(v).T) for kk, v in rpts.items()}
    rcurves = {kk: v for kk, v in rcurves.items() if v is not None}
    T = {"ustar": a.ustar, "curves": curves, "ecurves": ecurves, "rcurves": rcurves, "damp": damp_all, "sources": cands, "pieces": a.pieces}
    path = os.path.join(OUT, "C", f"table_u{a.ustar:g}.pkl")
    pickle.dump(T, open(path, "wb"))
    nm = sum(1 for c in cands if c["pool"] == "main")
    log(f"table (u* {a.ustar:g}, pieces {a.pieces}): {len(cands)} sources ({nm} main, {len(cands) - nm} soft); rejected: "
        + ", ".join(f"{k} {v}" for k, v in nrej.items()) + f"; {nfill} source partials under u* filled from the prior's pattern; "
        f"{len(curves)} velocity curves ({sum(1 for kk in curves if kk[0] == 'main')} main), {len(rcurves)} residual curves -> {path}")
    coverage(T, log)


def coverage(T, log):
    """Per key of the 12 excerpts: sources by velocity bin, against the velocities the excerpts' notes ask for."""
    import grown_step3 as s3
    exs = s3.excerpts(range(12))
    want = {}
    for e in exs:
        t1 = e["t0"] + len(e["x"]) / SR
        for (p, on, off, v), en in zip(e["notes"], e["ends"]):
            if on < t1 and en + 0.6 > e["t0"]:
                want.setdefault(int(p), []).append(int(v))
    by = {}
    for c in T["sources"]:
        by.setdefault((c["key"], c["pool"]), []).append(int(c["vel"]))
    log("   coverage: per key of the 12 excerpts, main sources by velocity bin (bins of 10: count), soft sources; "
        "'missing' lists the bins the excerpts' notes need that have no main source (those notes take the nearest velocity's)")
    nokey, miss_n, tot_n = [], 0, 0
    for k in sorted(want):
        mv = np.array(by.get((k, "main"), []), int)
        sv = by.get((k, "soft"), [])
        bins = np.bincount(mv // 10, minlength=13) if len(mv) else np.zeros(13, int)
        need = sorted(set(v // 10 for v in want[k]))
        missing = [b for b in need if bins[b] == 0]
        tot_n += len(want[k])
        miss_n += sum(1 for v in want[k] if bins[v // 10] == 0)
        if not len(mv):
            nokey.append(k)
        log(f"      key {k:3d}: {len(want[k]):3d} notes; main {len(mv):4d} [" + " ".join(f"{b * 10}:{n}" for b, n in enumerate(bins) if n)
            + f"]; soft {len(sv)}" + (f"; missing bins {[b * 10 for b in missing]}" if missing else ""))
    log(f"   keys without a main source: {nokey} (their notes take the nearest key's source residual and the prior's pattern "
        f"at the curve); notes in a bin without a source: {miss_n} of {tot_n}")


class MusicTable:
    """Notes from the music's table (15.4 step C): the main source nearest in velocity (a seeded choice among ties),
    every partial scaled by the curve's ratio between the note's and the source's velocity (strike_for's limits), the
    residual by its own curve's; with the soft pedal at w the partials brought down by the soft curve's ratio to the
    main one to the power w, from half way the pattern within a partial a soft source's (strike_soft)."""

    def __init__(self, T, models):
        import grown_modal as gm
        self.gm = gm
        self.T, self.models = T, models
        self.src = {}
        for c in T["sources"]:
            self.src.setdefault((c["key"], c["pool"]), []).append(c)
        self.notes_log = {"nearest key": 0, "soft ratio from neighbours": 0, "soft ratio 1": 0}

    def ranks(self, k):
        bd = gc.bands(self.models[k])
        return {c: i for i, c in enumerate(sorted(bd, key=lambda c: bd[c][0]))}

    def _ratio(self, k, c, vel):
        """log10 of soft over main power for partial c of key k at vel (None if not known)."""
        cs, cm = self.T["curves"].get(("soft", k, c)), self.T["curves"].get(("main", k, c))
        if cs is None or cm is None:
            return None
        return float(np.clip(gc.curve_held(cs, vel) - gc.curve_held(cm, vel), -1.0, 0.3))

    def soft_ratio(self, k, vel):
        """Per cluster of key k: log10 soft/main; from the key's own curves if it has 3 soft sources or more, else the
        mean by partial rank of the keys within two that do."""
        cl = np.unique(self.models[k].cluster)
        if len(self.src.get((k, "soft"), [])) >= 3:
            own = {int(c): self._ratio(k, int(c), vel) for c in cl}
            known = [v for v in own.values() if v is not None]
            fill = float(np.median(known)) if known else 0.0
            return {c: (v if v is not None else fill) for c, v in own.items()}, "own"
        rk = self.ranks(k)
        out = {}
        for c in cl:
            vals = []
            for k2 in range(k - 2, k + 3):
                if k2 == k or k2 not in self.models or len(self.src.get((k2, "soft"), [])) < 3:
                    continue
                inv = {r: cc for cc, r in self.ranks(k2).items()}
                c2 = inv.get(rk[int(c)])
                r = self._ratio(k2, c2, vel) if c2 is not None else None
                if r is not None:
                    vals.append(r)
            out[int(c)] = float(np.mean(vals)) if vals else None
        if all(v is None for v in out.values()):
            return {c: 0.0 for c in out}, "none"
        known = [v for v in out.values() if v is not None]
        return {c: (v if v is not None else float(np.median(known))) for c, v in out.items()}, "neighbours"

    def nearest(self, k, pool, vel, rng):
        lst = self.src.get((k, pool), [])
        if not lst:
            return None
        d = np.array([abs(c["vel"] - vel) for c in lst])
        ties = np.nonzero(d == d.min())[0]
        return lst[int(rng.choice(ties))]

    def strike(self, k, vel, w, rng):
        m = self.models[k]
        cl = np.unique(m.cluster)
        src = self.nearest(k, "main", vel, rng)
        if src is None:                                                  # no main source on this key
            self.notes_log["nearest key"] += 1
            A = self.gm.prior_amps(m, vel)
            for c in cl:
                cur = self.T["ecurves"].get(("main", k, int(c)))
                ii, Gm = gc.energy_gram(m, int(c))
                en = float(np.real(A[ii].conj() @ Gm @ A[ii]))
                if cur is not None and en > 0:
                    A[ii] *= np.sqrt(10 ** gc.curve_held(cur, vel) / en)
            for dk in (1, -1, 2, -2, 3, -3, 4, -4):
                s2 = self.nearest(k + dk, "main", vel, rng)
                if s2 is not None:
                    r = s2["resid"].astype(np.float64).copy()
                    break
            else:
                r = np.zeros(LEAD + int(RESID_MS * 1e-3 * SR))
            vs = vel
        else:
            A, r, vs = src["A"].copy(), src["resid"].astype(np.float64).copy(), src["vel"]
            for c in cl:
                cur = self.T["curves"].get(("main", k, int(c)))
                if cur is not None:
                    A[m.cluster == c] *= float(np.clip(np.sqrt(10 ** (gc.curve_at(cur, vel) - gc.curve_at(cur, vs))), 0.03, 10.0))
            rc = self.T["rcurves"].get(("main", k))
            if rc is not None:
                r *= float(np.clip(np.sqrt(10 ** (gc.curve_at(rc, vel) - gc.curve_at(rc, vs))), 0.03, 10.0))
        if w <= 0.02:
            return A, r
        ratio, how = self.soft_ratio(k, vel)
        if how == "neighbours":
            self.notes_log["soft ratio from neighbours"] += 1
        elif how == "none":
            self.notes_log["soft ratio 1"] += 1
        rs_c, rm_c = self.T["rcurves"].get(("soft", k)), self.T["rcurves"].get(("main", k))
        rr = float(np.clip(gc.curve_held(rs_c, vel) - gc.curve_held(rm_c, vel), -1.0, 0.3)) if rs_c is not None and rm_c is not None else 0.0
        ssrc = self.nearest(k, "soft", vel, rng) if w >= 0.5 else None
        if ssrc is None:
            for c in cl:
                A[m.cluster == c] *= 10 ** (0.5 * w * ratio[int(c)])
            return A, r * 10 ** (0.5 * w * rr)
        B = ssrc["A"].copy()
        for c in cl:
            sel = m.cluster == c
            tgt = np.sum(np.abs(A[sel]) ** 2) * 10 ** (w * ratio[int(c)])
            B[sel] *= float(np.clip(np.sqrt(tgt / (np.sum(np.abs(B[sel]) ** 2) + 1e-30)), 0.03, 30.0))
        rs = ssrc["resid"].astype(np.float64).copy()
        rs *= float(np.clip(np.sqrt(np.sum(r ** 2) * 10 ** (w * rr) / (np.sum(rs ** 2) + 1e-30)), 0.03, 30.0))
        return B, rs


def halves(x):
    """14.6's reading over seconds 2-6 of an 8 s excerpt: the median (the floor between the peaks) and the mean (the
    peaks) of the power spectrum at 1-5 kHz, dB."""
    seg = x[2 * SR:6 * SR]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    m = (f > 1000) & (f < 5000)
    return np.array([10 * np.log10(np.median(S[m])), 10 * np.log10(np.mean(S[m]))])


DENSE = [0, 1, 3, 4, 6, 7, 8, 9]
ISO = "samples/grown_modal_clean"


def cmd_play(a):
    import grown_step3 as s3
    log = logger(os.path.join(OUT, "C", "log.txt"))
    T = pickle.load(open(os.path.join(OUT, "C", f"table_u{a.ustar:g}.pkl"), "rb"))
    dst = a.samples
    os.makedirs(dst, exist_ok=True)
    midx = {r["id"]: r for r in json.load(open(os.path.join(MUSIC, "index.json")))}
    rows = []
    allm = load_banks(list(range(21, 109)))[0]
    mt = MusicTable(T, allm)
    for e in s3.excerpts(a.excerpts):
        t0c = time.perf_counter()
        models = {k: allm[k] for k in s3.keys_of([e]) if k in allm}
        z = np.load(os.path.join(MUSIC, midx[e["id"]]["midi"]))
        Tn_ = len(e["x"])
        t1 = e["t0"] + Tn_ / SR
        sel = [i for i, ((p, on, off, v), en) in enumerate(zip(e["notes"], e["ends"])) if int(p) in models and on < t1 and en + 0.6 > e["t0"]]
        rng = np.random.default_rng([5, e["i"]])
        pad, tail = 0.01, 0.6
        mix = np.zeros(Tn_)
        for j in sel:
            p, on, off, v = e["notes"][j]
            k = int(p)
            end = e["ends"][j] - on
            w = float(soft_at(z, np.array([on]))[0])
            A, r = mt.strike(k, float(v), w, rng)
            if a.no_resid:
                r = r * 0.0
            n = int((pad + end + tail) * SR)
            y = gf.modal_render(models[k], A, n, int(pad * SR), end=end, damp=T["damp"].get(k, 0.0))
            a0 = int(pad * SR) - LEAD
            nn = min(len(r), n - a0)
            y[a0:a0 + nn] += r[:nn]
            s0 = int(round((on - pad - e["t0"]) * SR))
            lo, hi = max(s0, 0), min(s0 + n, Tn_)
            if hi > lo:
                mix[lo:hi] += y[lo - s0:hi - s0]
        pre = e["pre"]
        out = mix[pre:]
        sf.write(os.path.join(dst, f"excerpt{e['i']:02d}_music.wav"), out.astype(np.float32), SR, subtype="FLOAT")
        iso = sf.read(os.path.join(ISO, f"excerpt{e['i']:02d}_modal.wav"), dtype="float64")[0]
        ref = sf.read(os.path.join(ISO, f"excerpt{e['i']:02d}_pianoteq.wav"), dtype="float64")[0]
        lv = lambda x: 10 * np.log10(np.mean(x ** 2) + 1e-30)
        bysec = lambda x: np.array([lv(x[q * SR:(q + 1) * SR]) for q in range(8)])
        audible = bysec(ref) > lv(ref) - 30
        d_iso = bysec(out) - bysec(iso)
        row = {"i": e["i"], "notes": len(sel), "lev_iso": lv(out) - lv(iso), "lev_ref": lv(out) - lv(ref), "iso_ref": lv(iso) - lv(ref),
               "sec_iso_max": float(np.max(np.abs(d_iso[audible]))) if audible.any() else float("nan"),
               "sec_iso_1db": float(np.mean(np.abs(d_iso[audible]) <= 1.0)) if audible.any() else float("nan")}
        if e["i"] in DENSE:
            hm, hi_, hr = halves(out), halves(iso), halves(ref)
            row.update(floor_ref=hm[0] - hr[0], peaks_ref=hm[1] - hr[1], floor_iso_ref=hi_[0] - hr[0], peaks_iso_ref=hi_[1] - hr[1])
        rows.append(row)
        log(f"   excerpt {e['i']:2d}: {len(sel)} notes; level re the isolated-take render {row['lev_iso']:+.1f} dB (by second: max |.| "
            f"{row['sec_iso_max']:.1f}, within 1 dB {100 * row['sec_iso_1db']:.0f} %), re Pianoteq {row['lev_ref']:+.1f} (the isolated-take render "
            f"{row['iso_ref']:+.1f})" + (f"; floor / peaks at 1-5 kHz re Pianoteq {row['floor_ref']:+.1f} / {row['peaks_ref']:+.1f} "
                                         f"(isolated-take render {row['floor_iso_ref']:+.1f} / {row['peaks_iso_ref']:+.1f})" if "floor_ref" in row else "")
            + f"  [{time.perf_counter() - t0c:.0f} s]")
    li = np.median([r["lev_iso"] for r in rows])
    fl = [r["floor_ref"] for r in rows if "floor_ref" in r]
    log(f"   notes: " + ", ".join(f"{k} {v}" for k, v in mt.notes_log.items()))
    log(f"   PASS criteria: level re the isolated-take render, median over {len(rows)}: {li:+.2f} dB (within 1 dB: {'pass' if abs(li) <= 1 else 'FAIL'}); "
        f"floor re Pianoteq on the dense excerpts: {min(fl):+.1f} to {max(fl):+.1f} dB (within 1.5 dB: {'pass' if max(abs(x) for x in fl) <= 1.5 else 'FAIL'})"
        if fl else f"   level median {li:+.2f}")
    json.dump(rows, open(os.path.join(OUT, "C", f"play_u{a.ustar:g}{'_noresid' if a.no_resid else ''}.json"), "w"), indent=1)


def cmd_page(a):
    """Page 1 (15.5): Pianoteq as the reference; under letters the modal passages from the isolated takes and from
    the music. One gain per excerpt (the loudest file peaks at -1 dBFS); the key goes to runs/grown/ctx/C."""
    import random
    from blind_page import render
    out = a.page_dir
    os.makedirs(out, exist_ok=True)
    rng = random.Random(a.seed)
    names = {"iso": "the modal notes from the isolated takes (14.3, the version heard before)",
             "music": "the modal notes from the music (15.4, step C)"}
    blind, named, key = [], [], {}
    for i in a.excerpts:
        files = [("reference", os.path.join(ISO, f"excerpt{i:02d}_pianoteq.wav"))]
        order = ["iso", "music"]
        rng.shuffle(order)
        src = {"iso": os.path.join(ISO, f"excerpt{i:02d}_modal.wav"), "music": os.path.join(a.samples, f"excerpt{i:02d}_music.wav")}
        files += [("AB"[j], src[n]) for j, n in enumerate(order)]
        audio = [sf.read(p, dtype="float64")[0] for _, p in files]
        g = 10 ** (-1 / 20) / max(float(np.max(np.abs(x))) for x in audio)
        pb, pn = [], []
        key[str(i)] = {"gain_db": round(20 * np.log10(g), 1)}
        for (tag, _), x in zip(files, audio):
            fn = f"e{i:02d}_{tag}.wav"
            sf.write(os.path.join(out, fn), np.clip(g * x, -1, 1), SR, subtype="PCM_16")
            if tag == "reference":
                pb.append(("Pianoteq (reference)", fn))
                pn.append(("Pianoteq (reference)", fn))
            else:
                n = order["AB".index(tag)]
                pb.append((tag, fn))
                pn.append((f"{tag} = {names[n]}", fn))
                key[str(i)][tag] = n
        sub = f"8 s; no noise floor; every file of this excerpt raised by {20 * np.log10(g):.0f} dB"
        blind.append((f"excerpt {i}", sub, pb))
        named.append((f"excerpt {i}", sub, pn))
    note = ("Passages rendered from the MIDI alone, every note on its own and the notes summed, against Pianoteq's render. Both "
            "versions are the grown banks' modes with amplitudes set at the strike: one from Pianoteq's isolated single notes, "
            "one fitted from Pianoteq's music (six pieces, the stretches heard here held out of the fit). Within an excerpt "
            "every file has the same gain. The letters are shuffled anew for every excerpt.")
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(render("Modal piano from music: page 1", note, blind, ""))
    # the page to publish: the layout of the passages page heard before (scratch/grown_synth/passages_artifact)
    tpl = open(a.template, encoding="utf-8").read()
    head, tail = tpl.split("<main>")[0], tpl.split("</main>")[1]
    head = head.replace("<title>Grown synth passages</title>", "<title>Modal passages from music</title>")
    import html as _h
    notes_li = [
        "Twelve passages of 8 s, rendered from the MIDI alone: every note on its own and the notes summed, against Pianoteq's render of the same MIDI.",
        "A and B are two versions of the same modal notes (the grown banks' modes, amplitudes set at the strike). One takes its strikes from Pianoteq's isolated single notes (the version heard before); the other fits them from Pianoteq's music (six pieces; the stretches on this page were held out of the fit). The letters are shuffled anew for every excerpt.",
        "No noise floor is added. Within an excerpt every file has the same gain, so loudness differences between the versions are real.",
        "Starting one player pauses the others. The files are the original WAV (24 kHz, 16 bit), not compressed."]
    body = ['<main>', '<header>', '  <h1>Modal passages: strikes from music vs from single notes</h1>', '  <ul class="notes">']
    body += [f"    <li>{_h.escape(x)}</li>" for x in notes_li]
    body += ['  </ul>', '  <p id="fail" class="fail" hidden>A file did not load. Reload the page; if it fails again, the audio is not reaching this device.</p>', '</header>']
    for i in a.excerpts:
        gdb = key[str(i)]["gain_db"]
        body += ['', '<section>', f'<div class="head"><h2>Excerpt {i}</h2><span class="meta">8 s · gain {gdb:+.0f} dB</span></div>'.replace("+-", "−"),
                 f'<div class="row"><div class="who"><span class="ref">Pianoteq</span><span class="tag">reference</span></div><audio id="e{i:02d}r" controls preload="none" src="e{i:02d}_reference.wav"></audio></div>']
        for L in "AB":
            body.append(f'<div class="row"><div class="who"><span class="chip">{L}</span></div><audio id="e{i:02d}{L.lower()}" controls preload="none" src="e{i:02d}_{L}.wav"></audio></div>')
        body.append('</section>')
    body.append('</main>')
    with open(os.path.join(out, "artifact.html"), "w", encoding="utf-8") as f:
        f.write(head + chr(10).join(body) + tail)
    kp = os.path.join(OUT, "C", "page1_key")
    json.dump({"seed": a.seed, "key": key, "names": names}, open(kp + ".json", "w"), indent=1)
    rel = os.path.relpath(out, os.path.dirname(os.path.abspath(kp))).replace(os.sep, "/") + "/"
    with open(kp + ".html", "w", encoding="utf-8") as f:
        f.write(render("Modal piano from music, page 1: the key", "The same letters as the blind page.", named, rel))
    print(f"{len(blind)} excerpts; page {out}/index.html, key {kp}.json")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sep", "truth", "fit", "ka1", "ka2", "table", "play", "page"])
    ap.add_argument("--pieces", type=int, nargs="*", default=list(range(6)))
    ap.add_argument("--source", default="pianoteq", help="pianoteq, or a known answer's render (ka1, ka1nr)")
    ap.add_argument("--ka", default="ka1", help="truth: the name of the render (ka1; ka1nr with --no_resid)")
    ap.add_argument("--no_resid", action="store_true", help="truth / play: without the attack residuals")
    ap.add_argument("--prior", default="bank", choices=["bank", "ridge"])
    ap.add_argument("--ridge", type=float, default=1.0, help="the flat prior's variance per mode, |a|^2 (1: full scale)")
    ap.add_argument("--ridge_auto", action="store_true", help="the flat ridge at the piece's mean power over one strike's modes")
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--maxiter", type=int, default=400)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--ustar", type=float, default=0.5)
    ap.add_argument("--excerpts", type=int, nargs="*", default=list(range(12)))
    ap.add_argument("--samples", default="samples/grown_ctx")
    ap.add_argument("--page_dir", default="samples/grown_ctx_page1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--template", default="scratch/grown_synth/passages_artifact/index.html")
    a = ap.parse_args()
    {"sep": cmd_sep, "truth": cmd_truth, "fit": cmd_fit, "ka1": cmd_ka1, "ka2": cmd_ka2, "table": cmd_table, "play": cmd_play, "page": cmd_page}[a.cmd](a)

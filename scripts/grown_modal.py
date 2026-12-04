"""Grown synth: notes from the strike's amplitudes (docs/grown_synth.md 14). CPU only.

    python scripts/grown_modal.py fit                    # per key: every strike's mode amplitudes and attack residual
    python scripts/grown_modal.py fit --set soft         # the same for the strikes with the soft pedal down
    python scripts/grown_modal.py check_soft             # the soft-pedal notes against their takes
    python scripts/grown_modal.py check                  # held-out velocities against the takes
    python scripts/grown_modal.py play                   # passages from the MIDI alone

The grown bank's modes (scripts/grown_step3.py bank), played as a plain modal sum: sum_k Re(A_k exp((-rate_k + 2 pi i
f_k) t)). ``fit``: A for every recorded strike, the posterior mean under the bank's strike prior given the whole clip
(``pianonn.grown_fit.strike_amps``), from the clean take with the bank's noise floor as the regulariser; and the
attack residual, the clean take minus that sum over the first ``--resid_ms`` (faded out). ``check`` and ``play``: a
note at any velocity is the nearest recorded velocity's strike (amplitudes and residual of one take), each partial
scaled to the power interpolated between the two neighbouring velocities (under the lowest recorded velocity, 10,
the two lowest are extended); the damper's rate is added from the key-up. The pedal is on or off: MAESTRO's
half-pedal values are not modelled. The soft pedal is graded (``strike_soft``): the main table's strike at the note's
velocity, every partial's power brought down by the soft-pedal table's ratio to the main one (3 velocities, 2 takes,
the same modes) to the power of the pedal's value at the note-on (0 to 1); from half way down the pattern within a
partial is the soft strike's. ``--no_soft`` ignores the pedal.
Nothing is trained here: this is the bank as a generator with its states set at the strike, against the free runs
driven by an innovation (sections 9 and 12).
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

import grown_step2 as s2
import grown_step3 as s3

SR = grown.SR
LEAD = 48


def table_dir(a):
    return os.path.join(a.out, f"table{a.tag}_n{int(-a.noise)}")


def cmd_fit(a):
    dst = table_dir(a)
    os.makedirs(dst, exist_ok=True)
    R = 10 ** (a.noise / 10)
    L = LEAD + int(a.resid_ms * 1e-3 * SR)
    fade = int(0.03 * SR)
    win = np.ones(L)
    win[-fade:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    win[:24] = 0.5 - 0.5 * np.cos(np.pi * np.arange(24) / 24)
    pre = "" if a.set == "main" else a.set + "_"
    for key in a.keys or range(21, 109):
        path = os.path.join(dst, f"{pre}key{key}.npz")
        models, damp = s3.load_bank(a, [key])
        if key not in models or os.path.exists(path):
            continue
        t0 = time.perf_counter()
        m = models[key]
        train, held, _ = s2.load_key(key, -200.0, a.dur, sets=(a.set,))   # the clean takes
        allc = sorted(train + held, key=lambda c: (c.vel, c.take))
        if not allc:
            continue
        vels = sorted({c.vel for c in allc})
        nt = len(allc) // len(vels)
        A = gf.strike_amps(m, allc, R=R).reshape(len(vels), nt, m.K)
        on, T = allc[0].on, len(allc[0].y)
        resid = np.zeros((len(vels), nt, L), np.float32)
        expl = []
        for i, c in enumerate(allc):
            y = gf.modal_render(m, A[i // nt, i % nt], T, on, rise=a.rise_ms * 1e-3)
            r = c.y - y
            resid[i // nt, i % nt] = (r[on - LEAD:on - LEAD + L] * win).astype(np.float32)
            sl = slice(on + int(0.2 * SR), T - int(0.05 * SR))
            expl.append(10 * np.log10(np.mean(r[sl] ** 2) / np.mean(c.y[sl] ** 2)))
        extra = {"rise_ms": np.array(a.rise_ms)} if a.rise_ms > 0 else {}      # the onset rise the residual was taken under
        np.savez(path, vels=np.array(vels), A=A.astype(np.complex64), resid=resid, damp=np.array(damp[key]), **extra)
        print(f"key {key} ({a.set}): {m.K} modes, {len(allc)} strikes; the clean take minus the modal sum over 0.2 s to the end: "
              f"{np.median(expl):.1f} dB re the take (worst {np.max(expl):.1f}); {time.perf_counter() - t0:.0f} s", flush=True)


def load_table(a, key, drop=(), soft=False):
    z = np.load(os.path.join(table_dir(a), f"{'soft_' if soft else ''}key{key}.npz"))
    keep = ~np.isin(z["vels"], drop)
    tab = {"vels": z["vels"][keep], "A": z["A"][keep].astype(complex), "resid": z["resid"][keep].astype(np.float64), "damp": float(z["damp"])}
    if "rise_ms" in z.files:                     # a table fitted with fit --rise_ms: its residual is the take minus the risen sum
        tab["rise_ms"] = float(z["rise_ms"])
    return tab


def strike_for(model, tab, vel, take=0, mix=True):
    """The amplitudes and the attack residual for a velocity: the nearest recorded velocity's take, with every
    partial's power (and the residual's) brought to the value interpolated between the two neighbours (log power
    against velocity). mix False: the nearest velocity as it is."""
    v = tab["vels"]
    near = int(np.argmin(np.abs(v - vel)))
    take = take % tab["A"].shape[1]
    A, r = tab["A"][near, take].copy(), tab["resid"][near, take].copy()
    if not mix or vel == v[near]:
        return A, r
    i = int(np.clip(np.searchsorted(v, vel) - 1, 0, len(v) - 2))
    w = float(np.clip((vel - v[i]) / (v[i + 1] - v[i]), -1.0, 1.0))        # under the lowest velocity: the two lowest, extended
    for c in np.unique(model.cluster):
        k = model.cluster == c
        p = np.mean(np.sum(np.abs(tab["A"][:, :, k]) ** 2, 2), 1) + 1e-30                 # per velocity
        tgt = np.exp((1 - w) * np.log(p[i]) + w * np.log(p[i + 1]))
        A[k] *= float(np.clip(np.sqrt(tgt / p[near]), 0.03, 10.0))
    pr = np.mean(np.sum(tab["resid"] ** 2, 2), 1) + 1e-30
    r *= float(np.clip(np.sqrt(np.exp((1 - w) * np.log(pr[i]) + w * np.log(pr[i + 1])) / pr[near]), 0.03, 10.0))
    return A, r


def strike_soft(model, tab, stab, vel, take=0, w=1.0):
    """A strike with the soft pedal at w (0..1). The main table gives the velocity curve (strike_for); the soft table
    gives, per partial, its power over the main table's at its own velocities (interpolated in log power against
    velocity, held outside them); the strike's partials are brought down by that ratio to the power w. From w = 0.5
    on the amplitudes within a partial are the soft table's nearest strike's, scaled to the same powers."""
    A, r = strike_for(model, tab, vel, take)
    vs, v = stab["vels"], tab["vels"]
    near = int(np.argmin(np.abs(vs - vel)))
    i = int(np.clip(np.searchsorted(vs, vel) - 1, 0, len(vs) - 2))
    u = float(np.clip((vel - vs[i]) / (vs[i + 1] - vs[i]), 0.0, 1.0))
    im = [int(np.argmin(np.abs(v - vs[i]))), int(np.argmin(np.abs(v - vs[i + 1])))]
    pw = lambda X, k: np.mean(np.sum(np.abs(X[:, k]) ** 2, 1)) + 1e-30                        # over the takes
    mixr = lambda s0, m0, s1, m1: float(np.exp((1 - u) * np.log(s0 / m0) + u * np.log(s1 / m1)))
    B = stab["A"][near, take % stab["A"].shape[1]].copy() if w >= 0.5 else None
    for c in np.unique(model.cluster):
        k = model.cluster == c
        ratio = mixr(pw(stab["A"][i], k), pw(tab["A"][im[0]], k), pw(stab["A"][i + 1], k), pw(tab["A"][im[1]], k))
        if B is None:
            A[k] *= ratio ** (0.5 * w)
        else:
            tgt = np.sum(np.abs(A[k]) ** 2) * ratio ** w
            B[k] *= float(np.clip(np.sqrt(tgt / (np.sum(np.abs(B[k]) ** 2) + 1e-30)), 0.03, 30.0))
    pr = lambda X: np.mean(np.sum(X ** 2, 1)) + 1e-30
    ratio = mixr(pr(stab["resid"][i]), pr(tab["resid"][im[0]]), pr(stab["resid"][i + 1]), pr(tab["resid"][im[1]]))
    if B is None:
        return A, r * ratio ** (0.5 * w)
    rs = stab["resid"][near, take % stab["resid"].shape[1]].copy()
    return B, rs * float(np.clip(np.sqrt(np.sum(r ** 2) * ratio ** w / (np.sum(rs ** 2) + 1e-30)), 0.03, 30.0))


def prior_amps(model, vel):
    """The strike as the bank's prior alone has it: per cluster the main pattern of the fitted covariance (its largest
    eigenvector), at the power the prior gives that velocity. No table."""
    A = np.zeros(model.K, complex)
    g = model._g(vel)
    for c, C in model.C0.items():
        w, V = np.linalg.eigh(C)
        A[model.cluster == c] = np.sqrt(max(g[c] * w[-1], 0.0)) * V[:, -1]
    return A


def render_note(model, tab, vel, T, on, end=None, take=0, mix=True, resid=True, soft=None, rise=None):
    """soft: (the soft-pedal table, the pedal's value 0..1) for a note struck with the soft pedal down. rise (s): the
    modal sum's onset rise (grown_fit.onset_rise); None: the table's own (fit --rise_ms; 0 for a table without one)."""
    A, r = strike_for(model, tab, vel, take, mix) if soft is None else strike_soft(model, tab, soft[0], vel, take, soft[1])
    if rise is None:
        rise = tab.get("rise_ms", 0.0) * 1e-3
    y = gf.modal_render(model, A, T, on, end=end, damp=tab["damp"], rise=rise)
    if resid:
        a0, n = on - LEAD, min(len(r), T - (on - LEAD))
        y[a0:a0 + n] += r[:n]
    return y


def cmd_check(a):
    """Held-out velocities (their rows removed from the table): the envelope reading of scripts/grown_play.py check
    over 0.1-2.95 s, and the level by segment up to 5.9 s, against the takes."""
    P = key_partials(json.load(open("runs/pianoteq/measure/mined.json")), 10000.0)
    R = 10 ** (a.noise / 10)
    fh = open(os.path.join(table_dir(a), "check.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    segs = [(0.0, 0.1), (0.1, 1.0), (1.0, 3.0), (3.0, 5.9)]
    keys = a.keys or [24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96]
    log(f"notes from the strike's amplitudes at the held-out velocities (bank{a.tag}, noise {a.noise:g} dBFS): envelope error 0.1-2.95 s (dB) | "
        f"level re the takes by segment {segs} s (dB)")
    rows = []
    for key in keys:
        if not os.path.exists(os.path.join(table_dir(a), f"key{key}.npz")):
            continue
        models, _ = s3.load_bank(a, [key])
        m = models[key]
        tab = load_table(a, key, drop=s2.HELD)
        train, held, clean = s2.load_key(key, a.noise, 3.0)
        tr6, he6, _ = s2.load_key(key, -200.0, 5.95)
        on, T3 = held[0].on, len(held[0].y)
        T6 = len(he6[0].y)
        f_tab = P[key]
        peaks = s2.spectral_peaks(clean, {c.vel for c in train}, on, f_tab, half=min(0.3 * f_tab[0], 25.0))
        fcs = f_tab[:12][peaks[:12, 1] > 15][:10]
        half = min(25.0, 0.45 * f_tab[0])
        nenv = s2.partial_env(np.random.default_rng(1).normal(0, np.sqrt(R), T3), on, fcs, half)
        nlev = 10 * np.log10(np.mean(10 ** (nenv / 10), 1))
        rng = np.random.default_rng([17, key])
        lv = lambda x, s: 10 * np.log10(np.mean(x[on + int(s[0] * SR):on + int(s[1] * SR)] ** 2) + 1e-30)
        out = {"another": [], "layer": [], "mix": [], "near": [], "prior": [], "lev": []}
        vs = sorted({c.vel for c in train})
        for vel in s2.HELD:
            takes = sorted([c for c in held if c.vel == vel], key=lambda c: c.take)
            t6 = [c for c in he6 if c.vel == vel]
            envs = [s2.partial_env(c.y, on, fcs, half) for c in takes]
            masks = [e > (nlev[:, None] + 10.0) for e in envs]
            err = lambda x: float(np.mean([np.sqrt(np.mean((s2.partial_env(x, on, fcs, half) - e)[mk] ** 2)) for e, mk in zip(envs, masks) if mk.any()]))
            out["another"] += [float(np.sqrt(np.mean((envs[i] - envs[j])[masks[j]] ** 2))) for i in range(3) for j in range(3) if i != j and masks[j].any()]
            ref1 = float(np.mean([lv(c.y, (0.0, 1.0)) for c in takes]))
            for vn in (max(v for v in vs if v < vel), min(v for v in vs if v > vel)):
                for tk in range(3):
                    x = clean[(vn, tk)][:T3]
                    g = 10 ** ((ref1 - 10 * np.log10(np.mean(x[on:on + SR] ** 2) + R)) / 20)
                    out["layer"].append(err(g * x + rng.normal(0, np.sqrt(R), T3)))
            yp = gf.modal_render(m, prior_amps(m, vel), T3, on)
            out["prior"].append(err(yp + rng.normal(0, np.sqrt(R), T3)))
            for tk in range(3):
                for name, mix in (("mix", True), ("near", False)):
                    y = render_note(m, tab, vel, T6, on, take=tk, mix=mix)
                    out[name].append(err(y[:T3] + rng.normal(0, np.sqrt(R), T3)))
                    if mix:
                        out["lev"].append([lv(y, s) - np.mean([lv(c.y, s) for c in t6]) for s in segs])
        lev = np.mean(out["lev"], 0)
        rows.append((key, {k: float(np.mean(v)) for k, v in out.items() if k != "lev"}, lev))
        r = rows[-1][1]
        log(f"   key {key:3d}: two takes {r['another']:5.2f} | a neighbouring velocity's take {r['layer']:5.2f} | the modal note {r['mix']:5.2f} "
            f"(the nearest velocity unscaled {r['near']:5.2f}; the prior's main pattern alone {r['prior']:5.2f}) | level " + " ".join(f"{x:+5.1f}" for x in lev))
    med = lambda k: float(np.median([r[k] for _, r, _ in rows]))
    L = np.array([l for _, _, l in rows])
    log(f"   medians over {len(rows)} keys: two takes {med('another'):.2f} | a neighbouring velocity's take {med('layer'):.2f} | the modal note {med('mix'):.2f} "
        f"(unscaled {med('near'):.2f}; the prior's main pattern {med('prior'):.2f}) | level " + " ".join(f"{x:+.1f}" for x in np.median(L, 0)) + " ; largest |level| " + " ".join(f"{x:.1f}" for x in np.abs(L).max(0)))


def cmd_check_soft(a):
    """The soft-pedal notes at their recorded velocities, the pedal full (strike_soft, the soft pattern from the
    take the note is not compared with): the envelope reading and the level by segment against the other take, next
    to what the two takes differ by and to the same note from the main table alone."""
    P = key_partials(json.load(open("runs/pianoteq/measure/mined.json")), 10000.0)
    R = 10 ** (a.noise / 10)
    fh = open(os.path.join(table_dir(a), "check_soft.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    segs = [(0.0, 0.1), (0.1, 1.0), (1.0, 2.9)]
    keys = a.keys or [24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96]
    log(f"soft-pedal notes (velocities 30, 70, 112; bank{a.tag}, noise {a.noise:g} dBFS): envelope error 0.1-2.95 s (dB) | level re the other take by segment {segs} s (dB)")
    rows = []
    for key in keys:
        models, _ = s3.load_bank(a, [key])
        m = models[key]
        tab, mtab = load_table(a, key, soft=True), load_table(a, key)
        train, held, clean = s2.load_key(key, a.noise, 3.0, sets=("soft",))
        _, _, cmain = s2.load_key(key, a.noise, 3.0)
        cl = train + held
        on, T = cl[0].on, len(cl[0].y)
        f_tab = P[key]
        peaks = s2.spectral_peaks(cmain, {v for v, _ in cmain}, on, f_tab, half=min(0.3 * f_tab[0], 25.0))
        fcs = f_tab[:12][peaks[:12, 1] > 15][:10]
        half = min(25.0, 0.45 * f_tab[0])
        nenv = s2.partial_env(np.random.default_rng(1).normal(0, np.sqrt(R), T), on, fcs, half)
        nlev = 10 * np.log10(np.mean(10 ** (nenv / 10), 1))
        rng = np.random.default_rng([23, key])
        lv = lambda x, s: 10 * np.log10(np.mean(x[on + int(s[0] * SR):on + int(s[1] * SR)] ** 2) + 1e-30)
        out = {"another": [], "soft": [], "main": [], "lev": [], "mlev": []}
        for vel in tab["vels"]:
            takes = sorted([c for c in cl if c.vel == vel], key=lambda c: c.take)
            envs = [s2.partial_env(c.y, on, fcs, half) for c in takes]
            masks = [e > (nlev[:, None] + 10.0) for e in envs]
            for i in range(len(takes)):
                for j in range(len(takes)):
                    if i == j or not masks[j].any():
                        continue
                    err = lambda x: float(np.sqrt(np.mean((s2.partial_env(x, on, fcs, half) - envs[j])[masks[j]] ** 2)))
                    out["another"].append(float(np.sqrt(np.mean((envs[i] - envs[j])[masks[j]] ** 2))))
                    y = render_note(m, mtab, float(vel), T, on, take=i, soft=(tab, 1.0)) + rng.normal(0, np.sqrt(R), T)
                    ym = render_note(m, mtab, float(vel), T, on, take=i) + rng.normal(0, np.sqrt(R), T)
                    out["soft"].append(err(y))
                    out["main"].append(err(ym))
                    out["lev"].append([lv(y, s) - lv(takes[j].y, s) for s in segs])
                    out["mlev"].append([lv(ym, s) - lv(takes[j].y, s) for s in segs])
        lev, mlev = np.mean(out["lev"], 0), np.mean(out["mlev"], 0)
        rows.append(({k: float(np.mean(v)) for k, v in out.items() if k not in ("lev", "mlev")}, lev, mlev))
        r = rows[-1][0]
        log(f"   key {key:3d}: two takes {r['another']:5.2f} | from the soft table (the other take's strike) {r['soft']:5.2f}, level " + " ".join(f"{x:+5.1f}" for x in lev)
            + f" | from the main table {r['main']:5.2f}, level " + " ".join(f"{x:+5.1f}" for x in mlev))
    med = lambda k: float(np.median([r[k] for r, _, _ in rows]))
    log(f"   medians over {len(rows)} keys: two takes {med('another'):.2f} | the soft table {med('soft'):.2f}, level " + " ".join(f"{x:+.1f}" for x in np.median([l for _, l, _ in rows], 0))
        + f" | the main table {med('main'):.2f}, level " + " ".join(f"{x:+.1f}" for x in np.median([l for _, _, l in rows], 0)))


def cmd_play(a):
    R = 10 ** (a.noise / 10)
    dst = a.samples + ("_clean" if a.clean else "")
    os.makedirs(dst, exist_ok=True)
    sub = "FLOAT" if a.clean else "PCM_16"
    lines = []
    midx = {r["id"]: r for r in json.load(open(os.path.join(s3.MUSIC, "index.json")))}
    for e in s3.excerpts(a.excerpts):
        t0 = time.perf_counter()
        need = s3.keys_of([e])
        models, _ = s3.load_bank(a, need)
        tabs = {k: load_table(a, k) for k in need if k in models and os.path.exists(os.path.join(table_dir(a), f"key{k}.npz"))}
        stabs = {} if a.no_soft else {k: load_table(a, k, soft=True) for k in tabs if os.path.exists(os.path.join(table_dir(a), f"soft_key{k}.npz"))}
        z = np.load(os.path.join(s3.MUSIC, midx[e["id"]]["midi"]))
        st, sv = z["soft_t"], z["soft_v"]

        def soft_at(t):
            k = int(np.searchsorted(st, t, side="right")) - 1
            return float(np.clip(sv[k] / 127.0, 0.0, 1.0)) if k >= 0 else 0.0
        T = len(e["x"])
        t1 = e["t0"] + T / SR
        sel = [i for i, ((p, on, off, v), en) in enumerate(zip(e["notes"], e["ends"])) if int(p) in tabs and on < t1 and en + 0.6 > e["t0"]]
        rng = np.random.default_rng([5, e["i"]])
        tks = rng.integers(0, 3, len(sel))
        pad, tail = 0.01, 0.6

        def one(j):
            p, on, off, v = e["notes"][sel[j]]
            end = e["ends"][sel[j]] - on
            Tn = int((pad + end + tail) * SR)
            w = soft_at(on) if int(p) in stabs else 0.0
            return render_note(models[int(p)], tabs[int(p)], float(v), Tn, int(pad * SR), end=end, take=int(tks[j]),
                               soft=(stabs[int(p)], w) if w > 0.02 else None)

        mix = np.zeros(T)
        for j, y in enumerate(grown.pmap(one, list(range(len(sel))))):
            s0 = int(round((e["notes"][sel[j]][1] - pad - e["t0"]) * SR))
            a0, b0 = max(s0, 0), min(s0 + len(y), T)
            if b0 > a0:
                mix[a0:b0] += y[a0 - s0:b0 - s0]
        ref = e["x"].copy()
        if not a.clean:                                                    # --clean: no floor on either
            mix += rng.normal(0, np.sqrt(R), T)
            ref += np.random.default_rng([7, e["i"]]).normal(0, np.sqrt(R), T)
        pre = e["pre"]
        tag = f"excerpt{e['i']:02d}"
        sf.write(os.path.join(dst, f"{tag}_pianoteq.wav"), ref[pre:], SR, subtype=sub)
        sf.write(os.path.join(dst, f"{tag}_modal{a.tag}.wav"), np.clip(mix[pre:], -1, 1), SR, subtype=sub)
        lv = lambda x: 10 * np.log10(np.mean(x[pre:] ** 2))
        nsoft = sum(int(e["notes"][i][0]) in stabs and soft_at(e["notes"][i][1]) > 0.02 for i in sel)
        line = (f"excerpt {e['i']} ({e['id'][16:46]}): {len(sel)} notes on {len(tabs)} of {len(need)} keys, {nsoft} with the soft pedal; level Pianoteq {lv(ref):.1f} dBFS, "
                f"the modal notes {lv(mix):.1f} dBFS; {time.perf_counter() - t0:.0f} s")
        print(line, flush=True)
        lines.append(line)
    open(os.path.join(dst, f"README{a.tag}.txt"), "w").write(
        "Grown synth: passages from the MIDI alone as plain modal sums (docs/grown_synth.md 14), against Pianoteq's render of the\n"
        "same MIDI (left channel, white noise at %g dBFS in both). Each note: the grown bank's modes with the amplitudes of the\n"
        "nearest recorded velocity's strike, scaled per partial, plus that strike's attack residual; the notes summed (no\n"
        "sympathetic strings, no re-strike interaction). Notes struck with the soft pedal down are brought down by the\n"
        "soft-pedal table's ratio to the main one, graded by the pedal's value%s.\n" % (a.noise, " (off in this render)" if a.no_soft else "") + "\n".join(lines) + "\n")


def cmd_notes(a):
    """Single notes for the listening page of step 2 (scripts/grown_listen.py): 3 s with the floor's noise, into
    each key's folder there. Held-out velocities come from the neighbouring velocities' strikes; a recorded
    velocity is the modal sum of its take 1 (the page's reference is take 0)."""
    R = 10 ** (a.noise / 10)
    for key in a.keys or [21, 36, 60, 84]:
        dst = os.path.join("samples/grown_step2", f"key{key}_n{int(-a.noise)}_table")
        if not os.path.isdir(dst):
            continue
        models, _ = s3.load_bank(a, [key])
        tab_held, tab_all = load_table(a, key, drop=s2.HELD), load_table(a, key)
        train, held, _ = s2.load_key(key, a.noise, 3.0)
        on, T = train[0].on, len(train[0].y)
        rng = np.random.default_rng([19, key])
        for vel in (20, 50, 90, 112):
            y = render_note(models[key], tab_held if vel in s2.HELD else tab_all, vel, T, on, take=1)
            sf.write(os.path.join(dst, f"v{vel:03d}_modal.wav"), np.clip(y + rng.normal(0, np.sqrt(R), T), -1, 1), SR, subtype="PCM_16")
        print(f"key {key}: modal notes written to {dst}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "check", "check_soft", "play", "notes"])
    ap.add_argument("--set", default="main", choices=["main", "soft"], help="fit: which recorded strikes")
    ap.add_argument("--no_soft", action="store_true", help="play: ignore the soft pedal (the first renders)")
    ap.add_argument("--clean", action="store_true", help="play: no noise floor on the render or on Pianoteq's; float WAV into <samples>_clean")
    ap.add_argument("--keys", type=int, nargs="*", default=None)
    ap.add_argument("--excerpts", type=int, nargs="*", default=list(range(12)))
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--tag", default="", help="the bank: runs/grown/step3/bank<tag>_n<noise>")
    ap.add_argument("--dur", type=float, default=3.0, help="fit: seconds of each strike the amplitudes are fitted on")
    ap.add_argument("--resid_ms", type=float, default=150.0)
    ap.add_argument("--rise_ms", type=float, default=0.0, help="fit: the modal sum's onset rise (raised cosine, ms) the residual is taken "
                    "under; stored in the table, and render_note applies it. 0: none (the tables before 2026-12-03)")
    ap.add_argument("--bank_out", default="runs/grown/step3")
    ap.add_argument("--out", default="runs/grown/modal")
    ap.add_argument("--samples", default="samples/grown_modal")
    a = ap.parse_args()
    a_bank = argparse.Namespace(**vars(a))
    a_bank.out = a.bank_out
    _lb = s3.load_bank
    s3.load_bank = lambda aa, keys: _lb(a_bank, keys)                    # the banks live under --bank_out
    {"fit": cmd_fit, "check": cmd_check, "check_soft": cmd_check_soft, "play": cmd_play, "notes": cmd_notes}[a.cmd](a)

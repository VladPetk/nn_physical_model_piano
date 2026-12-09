"""Check A of the fast loss (pianonn/spec_fast.py) against the reference (spec_model.expected, smear 0).

    python scripts/spec_h1.py notes      # single notes without the path: runs/spec_loss/h1_notes/
    python scripts/spec_h1.py passage [--path]      # the saved 20 s passage, draw 0's moves: runs/spec_loss/h2_passage/
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_f1 as F  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402
from pianonn import spec_fast as fa  # noqa: E402

FLOOR = -90.0


ENDS = 0.020             # s beyond one window left out at the clip's ends (the reviewer's amendment, 2026-12-09)


def kept(E, li, ends=None):
    """Per cell (cell_meta order): the centre at least one full window of its filter plus `ends` s from both ends of the clip."""
    ends = ENDS if ends is None else ends
    l = E.looks[li]
    out = []
    for g in l.groups:
        t = np.arange(E.n // g["hop"]) * g["hop"] / SR
        for w in l.win[g["ix"]]:
            out.append((t - w >= ends) & (t + w <= E.T / SR - ends))
    return np.concatenate(out)


class Tally:
    """Collects (fast + floor) / (reference + floor) per cell, with each cell's look, region, octave, filter and time."""

    def __init__(self, looks):
        self.looks, self.rows, self.bins, self.neg = looks, [], {}, [0, 0]
        self.cost = {li: 0.0 for li in range(len(looks))}

    def add(self, name, sc, keep, onsets_s, Ef, Er, fl):
        worst = None
        for li in Ef:
            f_, r_, fl_ = (x[li].cpu().numpy().astype(np.float64) for x in (Ef, Er, fl))
            self.neg[0] += int((f_ < 0).sum()); self.neg[1] += int((r_ < 0).sum())
            m = keep[li]
            rg = F.regions(sc, li, onsets_s, r_, fl_)
            q = (f_ + fl_)[m] / (r_ + fl_)[m]
            o, g = sc.oct[li][m], rg[m]
            self.cost[li] += float(np.sum(sc.meta[li][2][m] * (1 / q + np.log(q) - 1)))
            for gg in range(5):
                for oo in range(8):
                    s = (g == gg) & (o == oo)
                    if s.any():
                        v = q[s].mean()
                        self.bins.setdefault((li, gg, oo), []).append((q[s].sum(), int(s.sum()), name))
                        if s.sum() >= 20 and (worst is None or abs(v - 1) > abs(worst[0] - 1)):
                            worst = (v, self.looks[li].name, F.REGIONS[gg], sl.OCT_NAMES[oo], int(s.sum()))
            self.rows.append((np.full(len(q), li), g, o, q, sc.meta[li][0][m], sc.meta[li][1][m], r_[m] / fl_[m], [name] * len(q)))
        return worst

    def report(self, log):
        tot = []
        for (li, g, o), v in self.bins.items():
            n = sum(x[1] for x in v)
            tot.append((sum(x[0] for x in v) / n, li, g, o, n, len(v)))
        tot.sort(key=lambda x: -abs(x[0] - 1))
        f = lambda x: f"{self.looks[x[1]].name} {F.REGIONS[x[2]]} {sl.OCT_NAMES[x[3]]} {x[0]:.4f} ({x[4]} cells, {x[5]} clips)"
        bad = [x for x in tot if abs(x[0] - 1) > 0.01]
        log(f"   negative cells: fast {self.neg[0]}, reference {self.neg[1]}; region-octave bins pooled over the clips: {len(tot)}, off by more than 1 %: "
            f"{len(bad)}; the worst: " + "; ".join(f(x) for x in tot[:8]))
        per = [(x[0] / x[1], li, g, o, x[1], x[2]) for (li, g, o), v in self.bins.items() for x in v if x[1] >= 20]
        per.sort(key=lambda x: -abs(x[0] - 1))
        log(f"   the same bins clip by clip (20 cells or more): {len(per)}, off by more than 1 %: {sum(abs(x[0] - 1) > 0.01 for x in per)}, more than 3 %: "
            f"{sum(abs(x[0] - 1) > 0.03 for x in per)}; the worst: " + "; ".join(
                f"{x[5]} {self.looks[x[1]].name} {F.REGIONS[x[2]]} {sl.OCT_NAMES[x[3]]} {x[0]:.3f} ({x[4]} cells)" for x in per[:8]))
        L, G, O, Q, FC, TM, LV = (np.concatenate([r[i] for r in self.rows]) for i in range(7))
        NM = np.concatenate([np.array(r[7], dtype=object) for r in self.rows])
        e = np.abs(np.log(Q))
        for li, l in enumerate(self.looks):
            m = L == li
            s = [(e[m] > np.log(x)).mean() * 100 for x in (1.05, 1.2, 2.0)]
            w = m & (e > np.log(1.05))
            wh = ", ".join(f"{F.REGIONS[g]} {100 * (G[w] == g).mean():.0f} %" for g in range(5) if (G[w] == g).any())
            log(f"   single cells, {l.name}: {int(m.sum())} cells; off by more than 5 %: {s[0]:.3f} %, 20 %: {s[1]:.4f} %, a factor of 2: {s[2]:.5f} % "
                f"(n {int((e[m] > np.log(2)).sum())}); those over 5 % sit: {wh or '-'}; the approximation's cost, sum of w (q - log q - 1): {self.cost[li]:.3f}")
        ix = np.argsort(-e)[:8]
        log("   the worst single cells (clip, look, filter Hz, time s, region, ratio, reference / floor): " + "; ".join(
            f"{NM[i]} {self.looks[L[i]].name} {FC[i]:.0f} {TM[i]:.3f} {F.REGIONS[G[i]]} {Q[i]:.3f} ({LV[i]:.3g})" for i in ix))
        return bad


class LongFrames:
    """The reference with longer frames (every look's reach 5 s in place of 1.6 s; its code untouched): how much of a
    difference is the reference's own ringing wrapping around its frames."""

    def __init__(self, E, on):
        self.E, self.on = E, on

    def __enter__(self):
        self.keep = [l.reach for l in self.E.looks]
        if self.on:
            for l in self.E.looks:
                l.reach = 5.0

    def __exit__(self, *a):
        for l, v in zip(self.E.looks, self.keep):
            l.reach = v


def note_list():
    """42 single notes: 14 keys x 3; velocities, key-ups (a third held), soft pedal on a third, a repeatable part on 9."""
    rng = np.random.default_rng(1)
    keys = [21, 27, 33, 39, 45, 51, 57, 62, 66, 72, 79, 86, 96, 108]
    out = []
    for i, k in enumerate(keys):
        for j in range(3):
            v = int((12, 30, 48, 66, 84, 102, 120)[(i + 2 * j) % 7])
            up = None if j == 0 else float((0.04, 0.08, 0.15, 0.3, 0.6, 1.2)[(i + 3 * j) % 6])
            out.append(dict(key=k, vel=v, on=2400 + int(rng.integers(0, 16384)), up=up, soft=float((0, 0.6, 1.0)[(i + j) % 3]), mu=(i + j) % 5 == 0))
    return out


def partial_index(k, n):
    """Position among the key's partials of partial n (the bank's partials in order of frequency)."""
    kd = sm.key_data(k)
    return next(i for i, c in enumerate(kd.clusters) if kd.pnum[c] == n - 1)


def mean_part(k, v, seed=3):
    """A repeatable part as spec_s1's check has it: each partial's main pattern at half its power, a phase per partial."""
    kd = sm.key_data(k)
    rng = np.random.default_rng([seed, k])
    mu = np.zeros(len(kd.f), complex)
    g = kd.gscale(v)
    for ci, c in enumerate(kd.clusters):
        w, V = np.linalg.eigh(kd.m.C0[c])
        mu[kd.mix[c][0]] = np.sqrt(0.5 * g[ci] * max(w[-1], 0)) * V[:, -1] * np.exp(2j * np.pi * rng.random())
    return mu


def one_note(x, dev):
    P = sm.Params([x["key"]], dev)
    if x["mu"]:
        P.mu = {0: mean_part(x["key"], x["vel"])}
    return P, sm.Strikes([x["key"]], [x["vel"]], [x["on"]], None if x["up"] is None else [int(x["up"] * SR)], [x["soft"]])


def cmd_ends(a):
    """Where the cells of the bin 'ERB, later than 600 ms, above 8 kHz' sit in time (the old end rule: one window)."""
    dev = F.dev_()
    log = C.logger("runs/spec_loss/h1_notes/log.txt")
    log(f"   -- {time.strftime('%Y-%m-%d %H:%M')}: the 55 cells of ERB later than 600 ms above 8 kHz (0.967): their distance to the clip's end (4 s)")
    log("   expectation (written before the run): the cells that are off all lie within 20 ms of the end; time estimate 1 min")
    looks = [sl.Look(n) for n in F.LOOKS]
    E = sl.Engine(looks, 4 * SR, dev)
    sc = C.Scorer(E)
    li = F.LOOKS.index("erb")
    fl = sc.flat(E.floor(10 ** (FLOOR / 10)))
    k0 = kept(E, li, 0.0)
    rows = []
    for x in note_list():
        P, S = one_note(x, dev)
        with torch.no_grad():
            Er = sc.flat(sm.expected(E, P, S, None))
        c = fa.Clip(E, P, S)
        f_, r_, fl_ = (v[li].cpu().numpy().astype(float) for v in (c.F.flat_looks(fa.expected_flat(c, P)), Er, fl))
        m = k0 & (F.regions(sc, li, [x["on"] / SR], r_, fl_) == 2) & (sc.oct[li] == 7)
        t = sc.meta[li][1]
        rows += [(x["key"], x["vel"], sc.meta[li][0][i], (4.0 - t[i]) * 1e3, (f_[i] + fl_[i]) / (r_[i] + fl_[i])) for i in np.nonzero(m)[0]]
    d, q = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
    log(f"      {len(rows)} cells, mean ratio {q.mean():.4f}; distance to the end: {d.min():.2f}..{d.max():.2f} ms; within 20 ms: {int((d <= 20).sum())} (mean ratio "
        f"{q[d <= 20].mean() if (d <= 20).any() else float('nan'):.4f}); further: {int((d > 20).sum())} (mean ratio {q[d > 20].mean() if (d > 20).any() else float('nan'):.4f}); "
        "off by more than 1 %: " + "; ".join(f"k{r[0]}v{r[1]} {r[2]:.0f} Hz {r[3]:.2f} ms {r[4]:.3f}" for r in rows if abs(r[4] - 1) > 0.01))


def cmd_notes(a):
    dev = F.dev_()
    log = C.logger("runs/spec_loss/h1_notes/log.txt")
    looks = [sl.Look(n) for n in F.LOOKS]
    notes = note_list()[:a.n]
    log(f"   -- {time.strftime('%Y-%m-%d %H:%M')}: {len(notes)} single notes, 4 s clips, no path, floor {FLOOR:g} dBFS, kept cells: one full window plus {ENDS * 1e3:.0f} ms from the "
        f"clip's ends; held {sum(x['up'] is None for x in notes)}, key-up in the clip {sum(x['up'] is not None for x in notes)}, soft pedal "
        f"{sum(x['soft'] > 0 for x in notes)}, with the repeatable part {sum(x['mu'] for x in notes)}")
    log("   expectation (written before the run): every pooled bin within 1 %, the ones nearest the mark just before the strike; no negative cell; "
        "single cells over 5 % mostly in the dips of the decaying tail after short key-ups")
    E = sl.Engine(looks, 4 * SR, dev)
    sc = C.Scorer(E)
    keep = {li: kept(E, li) for li in range(len(looks))}
    fl = sc.flat(E.floor(10 ** (FLOOR / 10)))
    if a.long:
        log("   this pass: the reference with its frames lengthened (every look's reach 5 s instead of 1.6 s, set from outside, its code untouched)")
    T, U = Tally(looks), Tally(looks)
    tr = tf = 0.0
    for i, x in enumerate(notes):
        P, S = one_note(x, dev)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(), LongFrames(E, a.long):
            Er = sc.flat(sm.expected(E, P, S, None))
        torch.cuda.synchronize(); t1 = time.perf_counter()
        if i == 0:
            log(f"   time estimate: the first reference note took {t1 - t0:.1f} s, {len(notes)} notes: about {len(notes) * (t1 - t0) / 60:.1f} min")
        c = fa.Clip(E, P, S)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        Ef = c.F.flat_looks(fa.expected_flat(c, P))
        torch.cuda.synchronize(); t3 = time.perf_counter()
        tr += t1 - t0; tf += t3 - t2
        nm = f"k{x['key']}v{x['vel']}{'held' if x['up'] is None else 'up%g' % x['up']}{'s' if x['soft'] else ''}{'m' if x['mu'] else ''}"
        w = T.add(nm, sc, keep, [x["on"] / SR], Ef, Er, fl)
        with torch.no_grad(), LongFrames(E, a.long):           # the yardstick: partial 1 half a dB up, reference against reference
            P2 = P.copy()
            P2.lvl[x["key"]][partial_index(x["key"], 1)] += 0.5 * np.log(10) / 10
            U.add(nm, sc, keep, [x["on"] / SR], sc.flat(sm.expected(E, P2, S, None)), Er, fl)
        if a.verbose:
            print(nm, w, flush=True)
    T.report(log)
    c1, c2 = [sum(v.cost.values()) for v in (T, U)]
    log(f"   in the loss's units, summed over the {len(notes)} notes: the approximation {c1:.1f} ({', '.join(f'{l.name} {T.cost[i]:.1f}' for i, l in enumerate(looks))}); partial 1 "
        f"of every note 0.5 dB up, reference against itself, {c2:.1f} ({', '.join(f'{l.name} {U.cost[i]:.1f}' for i, l in enumerate(looks))}); ratio {c1 / c2:.4f}")
    log(f"   time, not the speed check: reference {tr:.1f} s, fast {tf:.1f} s for the {len(notes)} notes one by one")


FRESH = {1: ("MIDI-Unprocessed_Recital20_MID--AUDIO_20_R1_2018_wav--4", 2010.0, 10.0),
         2: ("MIDI-Unprocessed_Recital4_MID--AUDIO_04_R1_2018_wav--5", 90.0, 10.0),
         3: ("MIDI-Unprocessed_Schubert7-9_MID--AUDIO_11_R2_2018_wav", 1470.0, 10.0)}


def most_played(key):
    k, n = np.unique(key, return_counts=True)
    return int(k[np.argmax(n)]), int(n.max())


def cmd_passage(a):
    """The saved passage at draw 0's true moves, against the reference as it stands and with longer frames; the yardsticks:
    partials 1 and 8 of the most played key half a dB up, reference against itself."""
    dev = F.dev_()
    log = C.logger("runs/spec_loss/h2_passage/log.txt")
    z = np.load(os.path.join(F.OUT, "set.npz"))
    S0 = sm.Strikes(z["pass_key"], z["pass_vel"], z["pass_on"], z["pass_end"], z["pass_soft"])
    d = z["pass_delta"][0].astype(np.int64)
    T_, what = F.T_PASS, "the saved passage, draw 0's saved moves"
    if a.fresh:         # a window no constant was set on: a dense piece with bass, random moves as the test set's
        f, t0, dur = FRESH[a.fresh]
        zz = dict(np.load(os.path.join("data/pianoteq/steinway_d_dry_music/midi", f + ".npz")))
        S0 = sm.Strikes.from_midi(zz, t0, t0 + dur)
        d = F.moved(S0, np.random.default_rng([10 + a.fresh, 2031]))[1]
        T_, what = int(dur * SR), f"a fresh window, {f} at {t0:.0f}-{t0 + dur:.0f} s, its strikes moved by N(0, 5 ms)"
    S = sm.Strikes(S0.key, S0.vel, S0.on + d, S0.end, S0.soft)
    P = sm.Params(sorted(set(S0.key.tolist())), dev)
    h = torch.as_tensor(F.path(), device=dev) if a.path else None
    looks = [sl.Look(n) for n in F.LOOKS]
    E = sl.Engine(looks, T_, dev)
    sc = C.Scorer(E)
    keep = {li: kept(E, li) for li in range(len(looks))}
    fl = sc.flat(E.floor(10 ** (FLOOR / 10)))
    k, nk = most_played(S0.key)
    f1 = float(np.mean(sm.key_data(k).f[sm.key_data(k).cl == sm.key_data(k).clusters[partial_index(k, 1)]]))
    f8 = float(np.mean(sm.key_data(k).f[sm.key_data(k).cl == sm.key_data(k).clusters[partial_index(k, 8)]]))
    log(f"== step h2, check A on music ({time.strftime('%Y-%m-%d %H:%M')}): {what}: {T_ / SR:.0f} s, {len(S0)} strikes, {len(set(S0.key.tolist()))} keys {S0.key.min()}-{S0.key.max()}, "
        f"{'through the path (3 s)' if a.path else 'without the path'}, floor {FLOOR:g} dBFS, smear 0; cells within one full window plus {ENDS * 1e3:.0f} ms of "
        f"the ends left out; yardsticks on the most played key, {k} ({nk} strikes): partial 1 ({f1:.0f} Hz) and partial 8 ({f8:.0f} Hz) 0.5 dB up ==")
    log("   constants of the fast version: " + ", ".join(f"{n} {getattr(fa, n):g}" for n in (
        "DFAR", "DLATE", "WIDE", "WHALF", "TE0", "TE1", "RANK_TOL", "NE", "EARLY_PRE", "EARLY_PRE_C", "ERB_ST", "EDGE_ST", "SPLIT_SF", "PULSE_S", "START_PATH_S", "GUARD",
        "LATE_GUARD", "EDGE_AFTER", "HOP_LATE")))
    log("   expectation (written before the run): against the lengthened reference every bin after the first strike within 1 %, the most at risk 'before "
        "the first strike' and the ones with few cells; no negative cell; the approximation's sum under a tenth of partial 1's in total, over a tenth of "
        "partial 8's in some look")
    sync = torch.cuda.synchronize
    sync(); torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
    c = fa.Clip(E, P, S0, h)
    sync(); t1 = time.perf_counter()
    for _ in range(2):
        sync(); t2 = time.perf_counter()
        v = fa.expected_flat(c, P, d)
        sync(); t3 = time.perf_counter()
    Ef = c.F.flat_looks(v)
    log(f"   the fast version, not the speed check: built once in {t1 - t0:.2f} s, one prediction {t3 - t2:.3f} s, peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    on = S.on / SR
    for long in (False, True):
        def ref(Q):
            with torch.no_grad(), LongFrames(E, long):
                return sc.flat(sm.expected(E, Q, S, None, path=h))
        sync(); t0 = time.perf_counter()
        Er = ref(P)
        sync(); dt = time.perf_counter() - t0
        log(f"   ---- against the reference {'with longer frames (reach 5 s)' if long else 'as it stands'} (one evaluation {dt:.1f} s; four here, about {4 * dt / 60:.1f} min) ----")
        T = Tally(looks)
        T.add("passage", sc, keep, on, Ef, Er, fl)
        T.report(log)
        ca = T.cost
        rows = []
        for n in (1, 8, "1 of every key"):
            Q = P.copy()
            if n == "1 of every key":               # alternately up and down by key
                for j, kk in enumerate(sorted(Q.lvl)):
                    Q.lvl[kk][partial_index(kk, 1)] += (-1) ** j * 0.5 * np.log(10) / 10
            else:
                Q.lvl[k][partial_index(k, n)] += 0.5 * np.log(10) / 10
            U = Tally(looks)
            U.add("y", sc, keep, on, ref(Q), Er, fl)
            cu = U.cost
            rows.append(f"partial {n} {'+-' if isinstance(n, str) else 'up'} 0.5 dB {sum(cu.values()):.2f} (" + ", ".join(f"{l.name} {cu[i]:.2f}" for i, l in enumerate(looks)) + f"), ratio {sum(ca.values()) / sum(cu.values()):.4f} ("
                        + ", ".join(f"{l.name} {ca[i] / cu[i]:.3f}" for i, l in enumerate(looks)) + ")")
        log(f"   in the loss's units: the approximation {sum(ca.values()):.3f} (" + ", ".join(f"{l.name} {ca[i]:.3f}" for i, l in enumerate(looks)) + "); " + "; ".join(rows))
        # who makes the cost: by region and octave
        by = []
        for L, G, O, Q_, FC, TM, LV, NM in T.rows:
            w = sc.meta[L[0]][2][keep[L[0]]]
            cc = w * (1 / Q_ + np.log(Q_) - 1)
            by += [(cc[(G == g) & (O == o)].sum(), looks[L[0]].name, F.REGIONS[g], sl.OCT_NAMES[o], int(((G == g) & (O == o)).sum())) for g in range(5) for o in range(8)]
        by.sort(reverse=True)
        log("   where the approximation's cost sits: " + "; ".join(f"{b[1]} {b[2]} {b[3]} {b[0]:.3f} ({b[4]} cells)" for b in by[:6]))


def cmd_far(a):
    """The far limit at 16, 24 and 32 sd on fresh window 2: the cost against the lengthened reference."""
    dev = F.dev_()
    log = C.logger("runs/spec_loss/h2_passage/log.txt")
    log(f"== step h2, the far limit ({time.strftime('%Y-%m-%d %H:%M')}): fresh window 2 at DFAR 16, 24, 32 sd against the lengthened reference ==")
    log("   expectation (written before the run): 24 brings the cost from 30 % of partial 1's 0.94 to near 10 %, 32 to about 4 %; time estimate 2 min")
    f, t0, dur = FRESH[2]
    S0 = sm.Strikes.from_midi(dict(np.load(os.path.join("data/pianoteq/steinway_d_dry_music/midi", f + ".npz"))), t0, t0 + dur)
    d = F.moved(S0, np.random.default_rng([12, 2031]))[1]
    S = sm.Strikes(S0.key, S0.vel, S0.on + d, S0.end, S0.soft)
    P = sm.Params(sorted(set(S0.key.tolist())), dev)
    h = torch.as_tensor(F.path(), device=dev)
    looks = [sl.Look(n) for n in F.LOOKS]
    E = sl.Engine(looks, int(dur * SR), dev)
    sc = C.Scorer(E)
    keep = {li: kept(E, li) for li in range(3)}
    fl = sc.flat(E.floor(10 ** (FLOOR / 10)))
    k = most_played(S0.key)[0]
    Q = P.copy()
    Q.lvl[k][partial_index(k, 1)] += 0.5 * np.log(10) / 10
    with torch.no_grad(), LongFrames(E, True):
        Er, Eq = (sc.flat(sm.expected(E, x, S, None, path=h)) for x in (P, Q))
    U = Tally(looks)
    U.add("y", sc, keep, S.on / SR, Eq, Er, fl)
    keepd = fa.DFAR
    for D in (16.0, 24.0, 32.0):
        fa.DFAR = D
        c = fa.Clip(E, P, S0, h)
        assert c.fused
        T = Tally(looks)
        T.add("w", sc, keep, S.on / SR, c.F.flat_looks(fa.expected_flat(c, P, d)), Er, fl)
        log(f"   DFAR {D:.0f}: cost {sum(T.cost.values()):.4f} (" + ", ".join(f"{l.name} {T.cost[i]:.4f}" for i, l in enumerate(looks)) + f"), {100 * sum(T.cost.values()) / sum(U.cost.values()):.1f} % of "
            f"{sum(U.cost.values()):.3f}; per look " + ", ".join(f"{l.name} {100 * T.cost[i] / U.cost[i]:.1f} %" for i, l in enumerate(looks)))
    fa.DFAR = keepd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--n", type=int, default=999)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--path", action="store_true")
    ap.add_argument("--fresh", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    {"notes": cmd_notes, "ends": cmd_ends, "passage": cmd_passage, "far": cmd_far}[a.cmd](a)


if __name__ == "__main__":
    main()

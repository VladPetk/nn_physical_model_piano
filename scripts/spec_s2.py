"""Stage 2 of the spectral-loss brief (2026-12-09): Pianoteq's pieces. Runs in runs/spec_loss/s2_<step>/.

The data: Pianoteq's dry render of 2018 pieces (data/pianoteq/steinway_d_dry_music; the ten with a second render in
steinway_d_dry_music_take2 for the yardstick), the left channel (the bank's), white noise at the floor added; windows of
the pieces with every strike that still rings at the window's start (from 10 s before it) in the model, gated to the
window. The model: the bank's strikes from the MIDI (pianonn/spec_model.py), the pedal's ends, the soft pedal, no path
(the truth for a dry render), the floor at its truth.

    python scripts/spec_s2.py time       # one step timed
    python scripts/spec_s2.py changes    # 2.1: stage 1's steps 3 and 5 on passages (the second render as the yardstick)
    python scripts/spec_s2.py train --start truth|wrong|nostart
"""
import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import glob
import math
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402
from spec_s1 import partial_index  # noqa: E402

OUT = "runs/spec_loss"
MUSIC = "data/pianoteq/steinway_d_dry_music"
TAKE2 = "data/pianoteq/steinway_d_dry_music_take2"
PAD = 10.0                       # s: strikes from this long before a window's start are in its model
DB = 10 / math.log(10)


def dev_():
    d = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    return d


def take2_ids():
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(TAKE2, "audio", "*.flac")))


class Window:
    """One window of one piece: audio (both renders when there are two), the strikes, the engine and scorer."""

    def __init__(self, pid, t0, dur, looks, dev, floor_db, smear=0.0, second=False):
        self.pid, self.t0, self.dur = pid, t0, dur
        z = dict(np.load(os.path.join(MUSIC, "midi", pid + ".npz")))
        self.z = z
        S = sm.Strikes.from_midi(z, t0, t0 + dur, pad=PAD)
        # strikes from before the window that have ended (with their life) are left in: they are gated and cost little
        self.S = S
        self.T = int(round(dur * SR))
        a = int(round(t0 * SR))
        self.y = sf.read(os.path.join(MUSIC, "audio", pid + ".flac"), start=a, frames=self.T, dtype="float64", always_2d=True)[0][:, 0]
        self.y2 = None
        if second and os.path.exists(os.path.join(TAKE2, "audio", pid + ".flac")):
            self.y2 = sf.read(os.path.join(TAKE2, "audio", pid + ".flac"), start=a, frames=self.T, dtype="float64", always_2d=True)[0][:, 0]
        self.E = sl.Engine(looks, self.T, dev)
        self.sc = C.Scorer(self.E)
        self.looks = looks
        self.smear = smear
        self.set_floor(floor_db)
        on_s = S.on / SR
        self.onsets = on_s[S.on >= 0]
        self.ends = (S.on + np.minimum(S.end, 30 * SR)) / SR

    def set_floor(self, floor_db):
        self.floor_db = floor_db
        self.fl = self.sc.flat(self.E.floor(10 ** (floor_db / 10)))
        import zlib
        seed = zlib.crc32(self.pid.encode()) % 100000
        self.A = self.sc.flat(self.E.audio(C.add_floor(self.y, floor_db, [seed, int(self.t0), 1])))
        self.A2 = None
        if self.y2 is not None:
            self.A2 = self.sc.flat(self.E.audio(C.add_floor(self.y2, floor_db, [seed, int(self.t0), 2])))

    def model(self, P, full=True):
        with torch.no_grad():
            Em = self.sc.flat(sm.expected(self.E, P, self.S, None, smear=self.smear, full=full))
        return {li: Em[li] + self.fl[li] for li in Em}

    def score(self, Em, which=1):
        A = self.A if which == 1 else self.A2
        return self.sc.score(A, Em)

    def grad(self, P, Em, full=True, chunk=None, which=1):
        chunk = chunk or (3 if full else 10)
        """Accumulate d loss / d P (the IS loss summed over valid weighted cells) into P's leaves: the two-pass form."""
        A = self.A if which == 1 else self.A2
        G = {li: torch.where(self.sc.v[li], self.sc.w[li] * (1.0 / Em[li] - A[li] / Em[li] ** 2), torch.zeros_like(Em[li])) for li in Em}
        S = self.S
        for k in sorted(set(S.key.tolist())):
            if not (P.lvl[k].requires_grad or P.dec[k].requires_grad or P.att[k].requires_grad):
                continue
            ix = np.nonzero(S.key == k)[0]
            for c0 in range(0, len(ix), chunk):
                sub = ix[c0:c0 + chunk]
                Ss = sm.Strikes(S.key[sub], S.vel[sub], S.on[sub], S.end[sub], S.soft[sub])
                parts = []
                if P.lvl[k].requires_grad or P.dec[k].requires_grad:
                    parts.append("modes")
                if P.att[k].requires_grad and P.with_start:
                    parts.append("start")
                for part in parts:
                    onlys = [None] if part == "start" else [{ci} for ci in range(len(sm.key_data(k).clusters))]
                    for only in onlys:
                        lv = sm.expected(self.E, P, Ss, None, smear=self.smear, full=full, parts=(part,), only=only)
                        tot = sum((G[li] * sl.Engine.flat(v)).sum() for li, v in lv.items())
                        if tot.requires_grad:
                            tot.backward()


def pick_windows(n, dur, seed, ids=None, exclude=()):
    """n windows of dur s from distinct pieces (the take2 pieces by default), each starting at 30 s or later."""
    ids = [i for i in (ids or take2_ids()) if i not in exclude]
    rng = np.random.default_rng(seed)
    out = []
    for pid in rng.permutation(ids)[:n]:
        L = sf.info(os.path.join(MUSIC, "audio", pid + ".flac")).duration
        t0 = float(np.round(rng.uniform(30.0, max(31.0, L - dur - 5.0)), 1))
        out.append((pid, t0))
    return out


def cmd_time(a):
    dev = dev_()
    names = C.SETS[a.set]
    looks = [sl.Look(n) for n in names]
    log = C.logger(os.path.join(OUT, "s2_time", "log.txt"))
    pid, t0 = pick_windows(1, a.dur, 1)[0]
    W = Window(pid, t0, a.dur, looks, dev, a.floor)
    keys = sorted(set(W.S.key.tolist()))
    P = sm.Params(keys, dev)
    log(f"== one step timed ({time.strftime('%Y-%m-%d %H:%M')}): {pid[-30:]} {t0:.0f}+{a.dur:.0f} s, {len(W.S)} strikes ({int((W.S.on >= 0).sum())} "
        f"in the window), {len(keys)} keys; set {a.set} ==")
    for full in (True, False):
        torch.cuda.synchronize(); t_ = time.perf_counter()
        Em = W.model(P, full)
        torch.cuda.synchronize(); tf = time.perf_counter() - t_
        log(f"   full={full}: forward {tf:.1f} s")
        for k in keys:
            for t in (P.lvl[k], P.dec[k], P.att[k]):
                t.requires_grad_(True)
        t_ = time.perf_counter()
        W.grad(P, Em, full)
        torch.cuda.synchronize(); tg = time.perf_counter() - t_
        for k in keys:
            for t in (P.lvl[k], P.dec[k], P.att[k]):
                t.grad = None
                t.requires_grad_(False)
        log(f"   full={full}: forward {tf:.1f} s, gradient pass {tg:.1f} s; peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
        if full:
            Ef = Em
        else:
            # what the near-only form misses, by octave and time after the latest strike
            for li, l in enumerate(looks):
                v = W.sc.meta[li][3]
                tb = W.sc.tbin(li, W.onsets)
                ef, en = Ef[li].cpu().numpy(), Em[li].cpu().numpy()
                fl = W.fl[li].cpu().numpy()
                rows = []
                for o in range(8):
                    m = v & (W.sc.oct[li] == o)
                    if m.sum():
                        rows.append(f"{sl.OCT_NAMES[o]} {10 * np.log10(en[m].sum() / ef[m].sum()):+.2f}")
                log(f"      {l.name}: the near-only level re full, by octave (floor in): " + ", ".join(rows))
                rows = []
                for b in range(5):
                    m = v & (tb == b)
                    if m.sum():
                        d = np.abs(10 * np.log10(en[m] / ef[m]))
                        rows.append(f"{sl.TBIN_NAMES[b]} median |dB| {np.median(d):.3f} 99 % {np.percentile(d, 99):.2f}")
                log(f"      {l.name}: by time: " + ", ".join(rows))




# ---------------------------------------------------------------- 2.2-2.4 training

PRIOR = {"lvl": 6.0 / DB, "dec": math.log(1.3), "att": 6.0 / (2 * DB)}   # weak priors (decision): 6 dB, 30 %, 6 dB


def leaves(P, keys, kinds):
    out = []
    for k in keys:
        for kind in kinds:
            t = getattr(P, kind)[k]
            t.requires_grad_(True)
            out.append(t)
    return out


def counts(Ws):
    """Strikes per key with an onset inside the windows."""
    c = {}
    for W in Ws:
        for k in W.S.key[W.S.on >= 0]:
            c[int(k)] = c.get(int(k), 0) + 1
    return c


def planted(P, keys, rng, frac, kinds):
    """One in `frac` numbers of each kind set wrong: levels +-3 dB, decays +-10 %, starts -6 dB (every band of the key)."""
    plant = {}
    with torch.no_grad():
        for k in keys:
            n = len(P.lvl[k])
            if "lvl" in kinds:
                m = rng.random(n) < frac
                s = np.where(rng.random(n) < 0.5, 1.0, -1.0) * m
                P.lvl[k] += torch.as_tensor(s * 3.0 / DB, device=P.dev)
                plant[(k, "lvl")] = s * 3.0
            if "dec" in kinds:
                m = rng.random(n) < frac
                s = np.where(rng.random(n) < 0.5, 1.0, -1.0) * m
                P.dec[k] += torch.as_tensor(np.log(1 + 0.1 * s), device=P.dev)
                plant[(k, "dec")] = 10.0 * s
            if "att" in kinds:
                m = rng.random() < frac
                if m:
                    P.att[k] += math.log(0.5)
                plant[(k, "att")] = np.full(sm.NB, -6.0 * m)
    return plant


def report_numbers(P, P0, keys, cnt, log, tag, plant=None, energy=None):
    """Per key range: the numbers' distance from the truth (P0), split into planted and untouched."""
    rng_of = lambda k: "21-47" if k < 48 else ("48-71" if k < 72 else "72-108")
    rows = {}
    for k in keys:
        kd = sm.key_data(k)
        lv = (P.lvl[k] - P0.lvl[k]).detach().cpu().numpy() * DB
        dc = (np.exp((P.dec[k] - P0.dec[k]).detach().cpu().numpy()) - 1) * 100
        at = (P.att[k] - P0.att[k]).detach().cpu().numpy() * 2 * DB
        en = energy.get(k) if energy else None
        pn = np.argsort(np.argsort([float(np.mean(kd.f[kd.cl == c])) for c in kd.clusters])) + 1
        for kind, v in (("lvl", lv), ("dec", dc), ("att", at)):
            pl = plant.get((k, kind)) if plant else None
            for i, x in enumerate(v):
                if kind != "att" and en is not None and en[i] < 1e-3:
                    continue                     # partials with under 0.1 % of the key's energy in these windows: left out of the table
                tagp = "planted" if (pl is not None and pl[i] != 0) else "untouched"
                rows.setdefault((kind, rng_of(k), tagp), []).append(abs(x))
                rows.setdefault((kind, "all", tagp), []).append(abs(x))
                if kind != "att":
                    rows.setdefault((kind, f"p{min(pn[i], 9)}{'+' if pn[i] >= 9 else ''}", tagp), []).append(abs(x))
    log(f"   {tag}: |distance from the truth| per kind, key range or partial number, planted or untouched: median [90 %] (n)")
    for key_ in sorted(rows):
        v = np.array(rows[key_])
        u = {"lvl": "dB", "dec": "%", "att": "dB"}[key_[0]]
        log(f"      {key_[0]:4s} {key_[1]:7s} {key_[2]:9s}: {np.median(v):6.2f} [{np.percentile(v, 90):6.2f}] {u} (n {len(v)})")


def key_energy(keys, vel=70):
    """Per key: each partial's share of a strike's energy at this velocity (the bank's prior: sum_j C_jj / (2 rate_j))."""
    out = {}
    for k in keys:
        kd = sm.key_data(k)
        g = kd.gscale(vel)
        e = np.array([g[ci] * float(np.sum(np.real(np.diag(kd.m.C0[c])) / (2 * kd.rate[kd.cl == c]))) for ci, c in enumerate(kd.clusters)])
        out[k] = e / max(e.sum(), 1e-300)
    return out


def cmd_train(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or f"s2_train_{a.start}")
    log = C.logger(os.path.join(out, "log.txt"))
    names = C.SETS[a.set]
    looks = [sl.Look(n) for n in names]
    wins = pick_windows(a.nwin, a.dur, a.seed)
    held = pick_windows(1, a.dur, a.seed + 1, exclude=[p for p, _ in wins])
    Ws = [Window(p, t, a.dur, looks, dev, a.floor) for p, t in wins]
    Wh = [Window(p, t, a.dur, looks, dev, a.floor) for p, t in held]
    keys = sorted(set().union(*[set(W.S.key.tolist()) for W in Ws]))
    cnt = counts(Ws)
    P0 = sm.Params(keys + [k for k in set().union(*[set(W.S.key.tolist()) for W in Wh]) if k not in keys], dev)
    P = P0.copy()
    kinds = ("lvl", "dec") if a.start == "nostart" else ("lvl", "dec", "att")
    if a.start == "nostart":
        P.with_start = False
    plant = None
    if a.start == "wrong":
        plant = planted(P, keys, np.random.default_rng(a.seed + 7), a.frac, kinds)
    trained = [k for k in keys if cnt.get(k, 0) >= a.min_strikes]
    log(f"== 2.{ {'truth': 2, 'wrong': 3, 'nostart': 4}[a.start]} training from {a.start} ({time.strftime('%Y-%m-%d %H:%M')}): set {a.set}, floor "
        f"{a.floor:g}; {a.nwin} windows of {a.dur:.0f} s ({a.nwin * a.dur / 60:.1f} min): " + ", ".join(f"{p[-28:]} {t:.0f} s" for p, t in wins)
        + f"; held out: " + ", ".join(f"{p[-28:]} {t:.0f} s" for p, t in held) + f"; trained: {', '.join(kinds)} of the {len(trained)} keys with "
        f"{a.min_strikes}+ strikes (strikes per key: median {int(np.median([cnt[k] for k in trained]))}, min {min(cnt[k] for k in trained)}, max "
        f"{max(cnt[k] for k in trained)}); weak priors around the starting numbers (not the truth): levels 6 dB, decays 30 %, starts 6 dB (sd); L-BFGS ==")
    if plant is not None:
        n_pl = {kind: int(sum(np.count_nonzero(v) for (k, kd_), v in plant.items() if kd_ == kind and k in trained)) for kind in kinds}
        log("   planted among the trained keys: " + ", ".join(f"{kind} {n}" for kind, n in n_pl.items()))
    energy = key_energy(trained)
    params = leaves(P, trained, kinds)
    full = not a.near
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=a.iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-9)
    t0 = time.perf_counter()
    state = {"n": 0, "hist": []}

    Pstart = P.copy()

    def prior_term():
        tot = 0.0
        for k in trained:
            for kind in kinds:
                d = getattr(P, kind)[k] - getattr(Pstart, kind)[k]
                tot = tot + 0.5 * (d ** 2).sum() / PRIOR[kind] ** 2
        return tot

    def closure():
        opt.zero_grad()
        tot = 0.0
        for W in Ws:
            Em = W.model(P, full)
            tot += sum(W.score(Em).values())
            W.grad(P, Em, full)
        pr = prior_term()
        pr.backward()
        tot += float(pr)
        state["n"] += 1
        state["hist"].append(tot)
        if True:
            log(f"   evaluation {state['n']}: loss {tot:.1f} ({(time.perf_counter() - t0) / 60:.1f} min)")
        return torch.tensor(tot, dtype=torch.float64)

    loss0 = sum(sum(W.score(W.model(P0 if a.start != "nostart" else P, full)).values()) for W in Wh)
    log(f"   the held-out window's loss under the truth{' (no start)' if a.start == 'nostart' else ''}: {loss0:.1f}")
    if a.start == "wrong":
        report_numbers(P, P0, trained, cnt, log, "before", plant, energy)
        log(f"   the held-out window's loss before: {sum(sum(W.score(W.model(P, full)).values()) for W in Wh):.1f}")
    Pref = None
    if a.ref and os.path.exists(a.ref):
        Pref = P0.copy()
        d = torch.load(a.ref)
        with torch.no_grad():
            for k, (lv, dc, at) in d.items():
                if k in Pref.lvl:
                    Pref.lvl[k][:] = lv.to(dev); Pref.dec[k][:] = dc.to(dev); Pref.att[k][:] = at.to(dev)
        log(f"   a second reference: where the run from the truth ended ({a.ref})")
    for rnd in range(a.rounds):
        opt.step(closure)
        if Pref is not None:
            report_numbers(P, Pref, trained, cnt, log, f"after round {rnd + 1}, against the run from the truth", plant, energy)
        report_numbers(P, P0, trained, cnt, log, f"after round {rnd + 1} ({state['n']} evaluations, {(time.perf_counter() - t0) / 60:.1f} min)", plant, energy)
        lh = sum(sum(W.score(W.model(P, full)).values()) for W in Wh)
        log(f"   the held-out window's loss: {lh:.1f} (truth {loss0:.1f})")
        torch.save({k: (P.lvl[k].detach().cpu(), P.dec[k].detach().cpu(), P.att[k].detach().cpu()) for k in keys}, os.path.join(out, "params.pt"))
        if len(state["hist"]) > 2 and abs(state["hist"][-1] - state["hist"][-2]) < 1e-3 * abs(state["hist"][-1]) * 1e-3:
            break
        if (time.perf_counter() - t0) / 60 > a.minutes:
            log(f"   stopped at the time cap ({a.minutes:.0f} min)")
            break


# ---------------------------------------------------------------- 2.1: stage 1's steps 3 and 5 on passages

def hiss_passage(y, S, rng):
    """5-6 kHz noise over -5..+80 ms of every strike at velocity 40 or under, 9 dB over the take's own level there."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import spec_s1 as S1
    out = y.copy()
    for on, v in zip(S.on, S.vel):
        if v <= S1.HISS_VMAX and on - int(0.005 * SR) >= 0 and on + int(0.080 * SR) <= len(y):
            out = S1.hiss(out, int(on), rng)
    return out


def cmd_changes(a):
    import zlib
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s2_changes")
    log = C.logger(os.path.join(out, "log.txt"))
    looks = [sl.Look(n) for n in C.LOOK_NAMES]
    wins = pick_windows(a.nwin, a.dur, a.seed + 100)
    log(f"== 2.1 stage 1's steps 3 and 5 on passages ({time.strftime('%Y-%m-%d %H:%M')}): {len(wins)} windows of {a.dur:.0f} s of the pieces "
        f"Pianoteq rendered twice; the unit: the two renders' scores under the truth, sd pooled over the windows; per window the key with the most "
        f"strikes carries the per-key changes; all five looks, both floors ==")
    rp = os.path.join(out, "res.npy")
    res = np.load(rp, allow_pickle=True).item() if os.path.exists(rp) else {}
    for wi, (pid, t0) in enumerate(wins):
        if (pid, t0) in res:
            continue
        t_ = time.perf_counter()
        W = Window(pid, t0, a.dur, looks, dev, C.FLOORS[0], second=True)
        S = W.S
        inw = S.on >= 0
        ks, cs = np.unique(S.key[inw], return_counts=True)
        kstar = int(ks[np.argmax(cs)])
        kd = sm.key_data(kstar)
        keys = sorted(set(S.key.tolist()))
        P = sm.Params(keys, dev)
        fl_ = lambda lv: W.sc.flat(lv)
        with torch.no_grad():
            Lm = fl_(sm.expected(W.E, P, S, None, parts=("modes",)))
            Ld = fl_(sm.expected(W.E, P, S, None, parts=("start",)))
            Lc = {}
            for p in (1, 4):
                ci = partial_index(kd, p)
                if ci is None:
                    continue
                Lc[p] = fl_(sm.expected(W.E, P, S, None, keys=[kstar], parts=("modes",), only={ci}))
                for st in (-0.2, -0.1, 0.1, 0.2):
                    Q = P.copy(); Q.dec[kstar][ci] = math.log(1 + st)
                    Lc[(p, st)] = fl_(sm.expected(W.E, Q, S, None, keys=[kstar], parts=("modes",), only={ci}))
            Q = P.copy(); Q.start_cut = int(0.080 * SR)
            Ld_cut = fl_(sm.expected(W.E, Q, S, None, parts=("start",)))
            bass = [k for k in keys if k <= 44]
            Ld_late = None
            if bass:
                Q = P.copy(); Q.start_delay = {k: int(0.010 * SR) for k in bass}
                Ld_late = fl_(sm.expected(W.E, Q, S, None, parts=("start",)))
            Q = P.copy(); Q.cents = 1.0
            Lm_p = fl_(sm.expected(W.E, Q, S, None, parts=("modes",)))
        draw = sm.render_gpu(P, S, W.T, np.random.default_rng([wi, 77]), 0.0, dev)
        hs = hiss_passage(W.y, S, np.random.default_rng([wi, 78]))
        nq = int(((S.vel <= 40) & inw).sum())
        seed = zlib.crc32(pid.encode()) % 100000
        rec = {"kstar": kstar, "n_kstar": int(cs.max()), "strikes": int(inw.sum()), "quiet": nq}
        for fl_db in C.FLOORS:
            W.set_floor(fl_db)
            fl = W.fl
            base = {li: Lm[li] + Ld[li] + fl[li] for li in fl}
            ms = {"true": base, "start -6dB": {li: base[li] - 0.75 * Ld[li] for li in fl},
                  "start cut +80ms": {li: base[li] - Ld[li] + Ld_cut[li] for li in fl},
                  "pitch +1 cent": {li: base[li] - Lm[li] + Lm_p[li] for li in fl}}
            if Ld_late is not None:
                ms["bass start +10ms"] = {li: base[li] - Ld[li] + Ld_late[li] for li in fl}
            for p in (1, 4):
                if p in Lc:
                    ms[f"k* p{p} lvl+3dB"] = {li: base[li] + (10 ** 0.3 - 1) * Lc[p][li] for li in fl}
                    ms[f"k* p{p} lvl-3dB"] = {li: base[li] + (10 ** -0.3 - 1) * Lc[p][li] for li in fl}
                    ms[f"k* p{p} decay+10%"] = {li: base[li] - Lc[p][li] + Lc[(p, 0.1)][li] for li in fl}
                    ms[f"k* p{p} decay-10%"] = {li: base[li] - Lc[p][li] + Lc[(p, -0.1)][li] for li in fl}
            sc_ = {name: np.array([[W.sc.score(A, Em)[li] for li in range(len(looks))] for A in (W.A, W.A2)]) for name, Em in ms.items()}
            Ad = W.sc.flat(W.E.audio(C.add_floor(draw, fl_db, [seed, 5])))
            Ah = W.sc.flat(W.E.audio(C.add_floor(hs, fl_db, [seed, int(t0), 1])))
            sc_["fresh draw"] = np.array([[W.sc.score(Ad, base)[li] for li in range(len(looks))]] * 2)
            if nq:
                sc_["hiss 5-6k +9dB"] = np.array([[W.sc.score(Ah, base)[li] for li in range(len(looks))], sc_["true"][1]])
            # step 5: the curves
            curves = {}
            steps_db = np.arange(-6, 6.01, 1.5)
            if 1 in Lc:
                curves["k* p1 level (dB)"] = (steps_db, [{li: base[li] + (10 ** (s / 10) - 1) * Lc[1][li] for li in fl} for s in steps_db])
                curves["k* p1 decay (rate x)"] = (np.array([0.8, 0.9, 1.0, 1.1, 1.2]), [
                    {li: base[li] - Lc[1][li] + (Lc[1][li] if s == 0 else Lc[(1, s)][li]) for li in fl} for s in (-0.2, -0.1, 0.0, 0.1, 0.2)])
            curves["start gain, all keys (dB)"] = (steps_db, [{li: base[li] + (10 ** (s / 10) - 1) * Ld[li] for li in fl} for s in steps_db])
            curves["floor (dB)"] = (steps_db, [{li: base[li] + (10 ** (s / 10) - 1) * fl[li] for li in fl} for s in steps_db])
            cur = {}
            for name, (xs, mss) in curves.items():
                cur[name] = (xs, np.array([[[W.sc.score(A, Em)[li] for li in range(len(looks))] for A in (W.A, W.A2)] for Em in mss]).mean(1))
            rec[fl_db] = {"scores": sc_, "curves": cur}
        res[(pid, t0)] = rec
        log(f"   window {wi + 1}/{len(wins)} {pid[-28:]} {t0:.0f} s: {rec['strikes']} strikes, k* = {kstar} ({rec['n_kstar']} strikes), "
            f"{nq} quiet strikes; {time.perf_counter() - t_:.0f} s")
        np.save(os.path.join(out, "res.npy"), np.array(res, dtype=object), allow_pickle=True)
    report_changes2(res, looks, log)


def report_changes2(res, looks, log):
    import spec_s1 as S1
    wins = sorted(res)
    for fl in C.FLOORS:
        log(f"   ---- floor {fl:g}: the cost per window in units, median over the windows [the windows over +2 / under -2] ----")
        units = {}
        for s, nm in C.SETS.items():
            d = [np.diff(S1.set_scores(res[w][fl]["scores"]["true"], looks, nm))[0] for w in wins]
            units[s] = math.sqrt(np.mean(np.square(d) / 2))
        log("      units: " + ", ".join(f"{s[:1]} {u:.1f}" for s, u in units.items()) + "; the two renders' score difference per window, "
            "set A: " + ", ".join(f"{np.diff(S1.set_scores(res[w][fl]['scores']['true'], looks, C.SETS['A semi+erb+coarse']))[0]:+.0f}" for w in wins))
        log(f"      {'change':<22}" + "".join(f"{s[:22]:>26}" for s in C.SETS))
        names = sorted({n for w in wins for n in res[w][fl]["scores"] if n != "true"})
        for name in names:
            have = [w for w in wins if name in res[w][fl]["scores"]]
            row = f"      {name:<22}"
            for s, nm in C.SETS.items():
                d = np.array([(S1.set_scores(res[w][fl]["scores"][name], looks, nm).mean() - S1.set_scores(res[w][fl]["scores"]["true"], looks, nm).mean())
                              / units[s] for w in have])
                if name.startswith("hiss"):      # the hissed render against render 1 only
                    d = np.array([(S1.set_scores(res[w][fl]["scores"][name], looks, nm)[0] - S1.set_scores(res[w][fl]["scores"]["true"], looks, nm)[0])
                                  / units[s] for w in have])
                row += f"{np.median(d):>+12.1f} [{int(np.sum(d > 2))}/{int(np.sum(d < -2))} of {len(d)}]"
            log(row)
        log(f"      step 5 on passages (floor {fl:g}): where each set's score is lowest, per window")
        for name in sorted({n for w in wins for n in res[w][fl]["curves"]}):
            row = f"         {name:<28}"
            for s, nm in C.SETS.items():
                ix = [i for i, l in enumerate(looks) if l.name in nm]
                v = []
                for w in wins:
                    if name in res[w][fl]["curves"]:
                        xs, sco = res[w][fl]["curves"][name]
                        v.append(xs[int(np.argmin(sco[:, ix].sum(1)))])
                row += f"  {s[:1]}: " + ",".join(f"{x:+.1f}" for x in v)
            log(row)


# ---------------------------------------------------------------- the level check before training (no loss)

def cmd_levels(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s2_levels")
    log = C.logger(os.path.join(out, "log.txt"))
    looks = [sl.Look(n) for n in C.SETS[a.set]]
    sets_w = {"2.1": pick_windows(6, 30.0, a.seed + 100), "train": pick_windows(a.nwin, a.dur, a.seed), "held": None}
    sets_w["held"] = pick_windows(1, a.dur, a.seed + 1, exclude=[p for p, _ in sets_w["train"]])
    log(f"== the render's level over the model's expected level, per window (no loss) ({time.strftime('%Y-%m-%d %H:%M')}): set {a.set}'s first "
        f"look ({looks[0].name}), floor {a.floor:g} in both, valid cells summed; dB by octave and by time after the latest strike; with each "
        f"window's soft-pedal share (strikes with CC67 > 0), sustain share (strikes whose end is the pedal's lift) and velocities ==")
    for tag, wins in sets_w.items():
        for pid, t0 in wins:
            W = Window(pid, t0, a.dur if tag != "2.1" else 30.0, looks, dev, a.floor)
            P = sm.Params(sorted(set(W.S.key.tolist())), dev)
            Em = W.model(P, full=False)
            li = 0
            v = W.sc.meta[li][3]
            A_, M_ = W.A[li].cpu().numpy(), Em[li].cpu().numpy()
            oc = W.sc.oct[li]
            tb = W.sc.tbin(li, W.onsets)
            db = lambda m: 10 * np.log10(A_[m].sum() / max(M_[m].sum(), 1e-30)) if m.sum() else float("nan")
            inw = W.S.on >= 0
            notes = np.asarray(W.z["notes"], float)
            m_ = (notes[:, 1] >= t0) & (notes[:, 1] < t0 + W.dur)
            ped_end = (W.S.end[inw] > np.round((notes[m_, 2] - notes[m_, 1]) * SR).astype(np.int64) + 1) if m_.sum() == inw.sum() else np.zeros(int(inw.sum()), bool)
            log(f"   [{tag}] {pid[-28:]} {t0:.0f} s: all {db(v):+.1f} dB; by octave " + " ".join(f"{n}:{db(v & (oc == o)):+.1f}" for o, n in enumerate(sl.OCT_NAMES))
                + " | by time " + " ".join(f"{n}:{db(v & (tb == b)):+.1f}" for b, n in enumerate(sl.TBIN_NAMES))
                + f" | {int(inw.sum())} strikes, soft {100 * np.mean(W.S.soft[inw] > 0):.0f} % (mean CC {127 * W.S.soft[inw].mean():.0f}), pedal-held ends "
                f"{100 * np.mean(ped_end):.0f} %, velocity median {np.median(W.S.vel[inw]):.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--set", default="A semi+erb+coarse")
    ap.add_argument("--dur", type=float, default=30.0)
    ap.add_argument("--floor", type=float, default=-54.0)
    ap.add_argument("--start", default="truth")
    ap.add_argument("--tag", default="")
    ap.add_argument("--nwin", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--min_strikes", type=int, default=10)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--near", action="store_true")
    ap.add_argument("--ref", default="")
    ap.add_argument("--minutes", type=float, default=90.0)
    a = ap.parse_args()
    {"time": cmd_time, "train": cmd_train, "changes": cmd_changes, "levels": cmd_levels}[a.cmd](a)


if __name__ == "__main__":
    main()

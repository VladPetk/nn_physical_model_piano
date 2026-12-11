"""A map of where Pianoteq's music departs from the model as it stands, the sum of separate notes (nothing fitted; 2026-12-11). runs/spec_music/<run>/.

    python scripts/spec_music.py time            # one window timed
    python scripts/spec_music.py draw            # the reading checked: a window whose "renders" are draws of the model
    python scripts/spec_music.py levels          # every window: the places' powers (places_<i>.npz)
    python scripts/spec_music.py report          # the tables (CPU)

The model: scaffold74e, a strike's members its takes 0, 1 and its neighbours' (as stage 1 scored it), strikes, key-ups, pedal lifts and the soft pedal from the MIDI, the strike
times the MIDI's. The audio: the left channel, white noise at -74 dBFS added (the scaffold's floor).
A place: a filter, the strike the model says is the loudest in it, the state that strike is in, a stretch of time (twice as long each from 20 ms on) since the strike, or since its
release once released; cells add up over it. Its numbers: the summed power of render 1, render 2, the render without sympathetic resonance, a draw of the model itself, and the expected level. The draw is the yardstick of the miss: notes that
meet do so in a phase the strikes' times fix, the same in every render, and the model, a sum of powers, cannot know it; render against render does not show that (run `draw`).
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_fit as F  # noqa: E402
import spec_notes as N  # noqa: E402
from spec_notes import C, SR, fa, sl, sm  # noqa: E402

M1, M2, OFF = "data/pianoteq/steinway_d_dry_music/", "data/pianoteq/steinway_d_dry_music_take2/", "runs/grown/stats/render_off/"
OUT, SEED, DUR, PAD, FLOOR = "runs/spec_music/map1/", 20261211, 30, 30, -74.0
STATES = ("before the strike", "held, pedal up at the strike", "held, pedal down at the strike", "re-strike of an open key", "after the key-up, pedal up", "after the pedal's lift", "only the floor expected")
dB = lambda x: 10 * np.log10(np.maximum(x, 1e-30))
BATCH = 48


def windows():
    """One 30 s window from each of the ten pieces rendered twice: the start drawn on a grid of 15 s from 30 s on, among the windows with 20 strikes or more. Sorted by strikes."""
    rng, o = np.random.default_rng(SEED), []
    for p in sorted(os.listdir(M2 + "audio")):
        i = p[:-5]
        n = np.load(M1 + f"midi/{i}.npz")["notes"]
        st = [t for t in np.arange(30, n[:, 2].max() - DUR - 5, 15) if ((n[:, 1] >= t) & (n[:, 1] < t + DUR)).sum() >= 20]
        t = float(rng.choice(st))
        o.append((int(((n[:, 1] >= t) & (n[:, 1] < t + DUR)).sum()), i, t))
    return [(i, t, n) for n, i, t in sorted(o)]


class Music:
    """The strikes of a window (those from PAD s before it on that are still in the model's life) and what the MIDI says of each."""

    def __init__(self, pid, t0):
        z = np.load(M1 + f"midi/{pid}.npz")
        S = sm.Strikes.from_midi(z, t0, t0 + DUR, pad=PAD)
        n = np.asarray(z["notes"], float)
        n = n[(n[:, 1] >= t0 - PAD) & (n[:, 1] < t0 + DUR)]
        up = np.round((n[:, 2] - n[:, 1]) * SR).astype(np.int64)                                       # the key-up, samples after the strike
        st, sv = np.asarray(z["sustain_t"], float), np.asarray(z["sustain_v"], float)
        at = lambda t: np.where((j := np.searchsorted(st, t, side="right") - 1) >= 0, sv[np.maximum(j, 0)], 0.0) if len(st) else np.zeros(np.shape(t))
        self.pedal = at(n[:, 1]) >= 64                                                                  # as effective_ends has it
        self.lift = S.end > up + 24                                                                     # ended by the pedal, not the key
        self.re = np.zeros(len(S), bool)                                                                # the key's earlier strike not yet released when it is struck again
        for k in set(S.key.tolist()):
            ix = np.nonzero(S.key == k)[0]
            ix = ix[np.argsort(S.on[ix], kind="stable")]
            for a, b in zip(ix, ix[1:]):
                self.re[b] = (S.on[ix[:list(ix).index(b)]] + S.end[ix[:list(ix).index(b)]] > S.on[b]).any()
        keep = S.on + S.end + 3 * SR > 0                                                                # released 3 s before the window: gone
        self.S = sm.Strikes(S.key[keep], S.vel[keep], S.on[keep], S.end[keep], S.soft[keep])
        self.pedal, self.lift, self.re = (x[keep] for x in (self.pedal, self.lift, self.re))
        self.ped_t = at                                                                                 # the pedal's value at a time of the piece
        self.half = float(np.mean((sv > 20) & (sv < 107))) if len(sv) else 0.0
        self.t0, self.pid = t0, pid


def setup():
    dev = N.dev_()
    sm.set_scaffold("runs/spec_notes/scaffold74e")
    return dev, N.Setup(dev, DUR * SR)


def kd_(k):
    kd = sm.key_data(int(k))
    return kd if kd.rep is not None else kd.use_repeat(N.FIT_T, N.HELD_V)


def free(G):
    """The engine keeps its filters' tables for every frame length it has met, and clips hold themselves: both let go."""
    G.E._cache.clear()
    gc.collect()
    torch.cuda.empty_cache()


def expected(G, W, dev, log=None):
    """(total level, the loudest strike's level, which strike) per cell: every strike's level apart, in batches."""
    S, tot = W.S, 0.0
    top, who = None, None
    order = np.argsort(S.on, kind="stable")
    for a in range(0, len(S), BATCH):
        ix = order[a:a + BATCH]
        keys = sorted(set(S.key[ix].tolist()))
        for k in keys:
            kd_(k)
        P, s = sm.repeat(sm.Params(keys, dev), sm.Strikes(S.key[ix], S.vel[ix], S.on[ix], S.end[ix], S.soft[ix]))
        c = fa.Clip(G.E, P, s)
        with torch.no_grad():
            for i in range(len(ix)):
                c.cls[i] = np.full(len(c.mem_s[i]), i)
            L = fa.split_levels(c, P, len(ix))
            m, j = L.max(0)
            tot = tot + L.sum(0)
            j = torch.as_tensor(ix, device=dev)[j]
            top, who = (m, j) if top is None else (torch.maximum(top, m), torch.where(m > top, j, who))
        del L, c, P
        free(G)
    return tot, top, who


def audio(G, path, pid, t0, r):
    y = sf.read(path + f"audio/{pid}.flac", start=int(round(t0 * SR)), frames=DUR * SR, dtype="float64", always_2d=True)[0][:, 0]
    return y + N.noise(len(y), FLOOR, [abs(hash(0)) + int(t0), r, len(pid), sum(map(ord, pid))])


def places(G, W, E, ys, dev):
    """The cells of three signals [render 1, 2, without resonance] added up by place: a dict of arrays, one row a place."""
    tot, top, who = E
    A = [G.levels(y[None])[0] for y in ys]
    fl, S = G.floor(FLOOR), W.S
    t = torch.as_tensor(G.t * SR, device=dev)
    f = torch.as_tensor(F.filters(G), device=dev)
    T_ = lambda x: torch.as_tensor(x, device=dev)
    u, rel = t - T_(S.on)[who], t - T_(S.on + np.minimum(S.end, 1 << 40))[who]
    st = torch.where(T_(W.re)[who], 3, torch.where(T_(W.pedal)[who], 2, 1))
    st = torch.where(rel >= 0, torch.where(T_(W.lift)[who], 5, 4), st)
    st = torch.where(u < 0, 0, st)
    st = torch.where(tot < 0.01 * fl, 6, st)
    tau = torch.where((rel >= 0) & (st != 6), rel, u).double() / SR
    j = torch.where(tau < 0, 0, torch.where(tau < 0.02, 1, 2 + torch.floor(torch.log2(tau.clamp(min=0.02) / 0.02)).long())).clamp(max=12)
    down = T_(W.ped_t(G.t + W.t0) >= 64)                                                                  # the pedal at the cell's own time
    key = ((f * len(S) + who) * 7 + st) * 13 + j
    on = G.wk > 0
    uq, b = torch.unique(key[on], return_inverse=True)
    su = lambda x: torch.zeros(len(uq), dtype=torch.float64, device=dev).index_add_(0, b, (G.wk * x)[on].double()).cpu().numpy()
    uq = uq.cpu().numpy()
    o = dict(j=uq % 13, st=uq // 13 % 7, who=uq // 91 % len(S), f=uq // 91 // len(S), W=su(torch.ones_like(fl)), fl=su(fl), E=su(tot), top=su(top), down=su(down.float()), **{n: su(a) for n, a in zip(("A1", "A2", "A0", "D"), A)})
    nf = int(f.max()) + 1
    fc, li = np.zeros(nf), np.zeros(nf, int)
    fi = F.filters(G)
    fc[fi], li[fi] = G.fc, G.li
    o["fc"], o["li"] = fc[o["f"]], li[o["f"]]
    main = {}
    for k in set(S.key.tolist()):
        kd = kd_(k)
        p = (kd.rep.p / kd.rep.p.sum(1, keepdims=True)).mean(0)
        main[k] = np.array([kd.f[kd.cl == c].mean() for c, q in zip(kd.clusters, p) if q >= 0.01])
    o["own"] = np.zeros(len(uq), bool)
    for k, v in main.items():
        m = (S.key[o["who"]] == k) & (o["li"] == 0)
        o["own"][m] = (np.abs(12 * np.log2(o["fc"][m][:, None] / v[None])) < 0.75).any(1)
    o["key"], o["vel"] = S.key[o["who"]], S.vel[o["who"]]
    return o


def line(x):
    return f"{np.median(x):+.2f} |{np.median(np.abs(x)):.2f}| {np.sqrt(np.mean(x ** 2)):.1f}" if len(x) else "-"


def rows(o, log, name="render 1"):
    """The table by class: what the model misses (render 1 over the expected), chance (render 2 over 1), the ring (with over without resonance), and the render without resonance over the expected."""
    sound = 1 - o["fl"] / o["E"]
    loud = sound > 0.8
    comp = 1 - o["top"] / np.maximum(o["E"] - o["fl"], 1e-30)
    d = [dB(o["A1"] / o["E"])] + ([dB(o["D"] / o["E"])] if "D" in o else []) + [dB(o["A2"] / o["A1"]), dB(o["A1"] / o["A0"]), dB(o["A0"] / o["E"])]

    def put(nm, m):
        if not m.any():
            return log(f"   {nm} (n 0)")
        log(f"   {nm} (n {m.sum()}, {len(np.unique(o['win'][m] * 100000 + o['who'][m])) if 'win' in o else len(np.unique(o['who'][m]))} strikes): " + " ; ".join(line(x[m]) for x in d))
    log("   per class: the model's miss ; the same on a draw of the model (what a right model would miss; not in the run `draw`) ; chance (render 2 over render 1) ; the ring (with over without resonance) ; the render without resonance over the model. Each: signed median |median| rms, dB")
    alone = comp < 0.01
    for tag, q in (("", np.ones(len(loud), bool)), ("  at the strike's main partials: ", o["own"])):
        log(f"   -- {'all places' if not tag else 'places at a main partial of the loudest strike (quarter-tone filters)'} where the model expects over 80 % sound")
        for s in range(1, 6):
            put(f"{STATES[s]}, alone", q & loud & (o["st"] == s) & alone)
            put(f"{STATES[s]}, others 1-10 % of the power", q & loud & (o["st"] == s) & ~alone & (comp < 0.1))
            put(f"{STATES[s]}, others over 10 %", q & loud & (o["st"] == s) & (comp >= 0.1))
        put("before the strike (a filter's window reaching back)", q & loud & (o["st"] == 0))
    put("expected between 1 % of the floor and 80 % sound", ~loud & (o["st"] != 6))
    dn = o["down"] / np.maximum(o["W"], 1e-9)
    put("only the floor expected, the pedal down", (o["st"] == 6) & (dn > 0.5))
    put("only the floor expected, the pedal up", (o["st"] == 6) & (dn <= 0.5))
    log("   -- by time, all places over 80 % sound (0-20 ms, 20-40, 40-80 .. doubling; since the strike, or since the release)")
    for s in range(1, 6):
        for j0, j1, tn in ((1, 2, "0-40 ms"), (3, 6, "40-640 ms"), (7, 8, "0.64-2.6 s"), (9, 12, "2.6 s on")):
            put(f"{STATES[s]}, {tn}", loud & (o["st"] == s) & (o["j"] >= j0) & (o["j"] <= j1))


EXPECT = """   expectation (written before the run): a strike alone, held: the model's miss close to chance (|median| within 0.5 dB of it); with others over 10 %: the miss over chance by about 1 dB (two notes meeting in phase or against), chance itself small there (the renders share the MIDI, so their phases repeat but for the hammers' jitter); re-strikes and the pedal
   down: the miss larger, the render louder than the model late, where the ring gives as much; after the key-up and the lift: the largest misses, 3-6 dB; only the floor expected: the render over the floor by several dB with the pedal down, and the ring the reason. Without resonance the model should come nearer in the pedal's classes"""
RULES = """   the rules: windows: the ten pieces rendered twice, one each, the start drawn (seed 20261211) on a grid of 15 s among the windows with 20 strikes or more; no look at any result. Strike times: the MIDI's: the search (pianonn/spec_times.py) does not take strikes made of members, and building that is not for this step; a common shift is checked on one window.
   over 80 % sound: there the known floor moves a ratio by under 1 dB (stage 1's reading). Only the floor: the model's sound under 1 % of the noise (milestone 0's class). Alone: the other strikes under 1 % of the sound in the place: at 20 dB under, their unknown phase moves the power by at most 0.9 dB, under what two takes differ by (about 2 dB). 10 %: there it is up to 3 dB.
   re-strike: the key's earlier strike not yet damped (by the key-up or the pedal's lift); the model lets both ring on. The pedal: down at 64, as the model's ends have it. Pedal at the strike, not later."""


def cmd_levels(a, only=None, draw=False, name="levels"):
    dev, G = setup()
    log = C.logger(OUT + "log.txt")
    ws = windows()
    log(f"== {name} ({F.now()}; scripts/spec_music.py) ==")
    if name == "levels" and (only is None or 0 in only):
        log(RULES + "\n" + EXPECT)
    for i, (pid, t0, n) in enumerate(ws):
        if only is not None and i not in only:
            continue
        s0 = time.perf_counter()
        W = Music(pid, t0)
        E = expected(G, W, dev)
        torch.cuda.synchronize()
        s1 = time.perf_counter()
        fl = G.floor(FLOOR)
        if draw:
            for k in set(W.S.key.tolist()):
                kd_(k)
            ys = []
            for r in range(3):
                P, s = sm.repeat(sm.Params(sorted(set(W.S.key.tolist())), dev), W.S)
                ys.append(sm.render_gpu(P, s, DUR * SR, np.random.default_rng([i, r, 5]), 0.0, dev) + N.noise(DUR * SR, FLOOR, [i, r, 6]))
        else:
            ys = [audio(G, p, pid, t0, r) for r, p in enumerate((M1, M2, OFF))]
            if name == "levels":
                P, s = sm.repeat(sm.Params(sorted(set(W.S.key.tolist())), dev), W.S)
                ys.append(sm.render_gpu(P, s, DUR * SR, np.random.default_rng([i, 0, 7]), 0.0, dev) + N.noise(DUR * SR, FLOOR, [i, 0, 8]))
        o = places(G, W, (E[0] + fl * 0, E[1], E[2]), ys, dev)
        o["E"] = o["E"] + o["fl"]
        np.savez(OUT + f"{'draw' if draw else 'places'}_{i}.npz", **o)
        inw = W.S.on >= 0
        log(f"   window {i}: {pid[-34:]} from {t0:.0f} s: {n} strikes, {len(W.S)} in the model with those before it; pedal down at {100 * W.pedal[inw].mean():.0f} %, re-strikes of an open key {100 * W.re[inw].mean():.0f} %, soft pedal at {100 * (W.S.soft[inw] > 0.5).mean():.0f} %, "
            f"velocity {np.median(W.S.vel[inw]):.0f} (median); the pedal between 20 and 107 in {100 * W.half:.0f} % of its messages; {len(o['W'])} places; the levels {s1 - s0:.1f} s, all {time.perf_counter() - s0:.1f} s; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
        if name == "time":
            c = []
            for sh in range(-240, 241, 24):                                                                 # the common shift, ms x 24
                A = G.levels(np.roll(ys[0], -sh)[None])[0]
                r = torch.where(G.wk > 0, A / (E[0] + fl), torch.ones_like(A)).double()
                c.append(float((G.wk.double() * (r - torch.log(r) - 1)).sum()))
            log("      a common shift of render 1, -10 .. +10 ms by 1: the old loss over its lowest, thousand: " + " ".join(f"{(v - min(c)) / 1e3:.1f}" for v in c) + f"; lowest at {np.argmin(c) - 10:+d} ms")
        if draw:
            rows(o, log)
        del E, o
        free(G)


def cmd_report(a):
    log = C.logger(OUT + "log.txt")
    log(f"== report ({F.now()}) ==")
    O = [np.load(OUT + f"places_{i}.npz") for i in range(len(windows()))]
    o = {k: np.concatenate([z[k] for z in O]) for k in O[0].files}
    o["win"] = np.concatenate([np.full(len(z["W"]), i) for i, z in enumerate(O)])
    rows(o, log)
    log("   -- by window (sparse to busy), places over 80 % sound: the miss ; a draw's ; chance ; the ring ; without resonance over the model")
    for i, z in enumerate(O):
        m = 1 - z["fl"] / z["E"] > 0.8
        log(f"   window {i} (n {m.sum()}): " + " ; ".join(line(dB(z[x][m] / z[y][m])) for x, y in (("A1", "E"), ("D", "E"), ("A2", "A1"), ("A1", "A0"), ("A0", "E"))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = [int(x) for x in a.only.split(",")] if a.only else None
    if a.cmd == "time":
        cmd_levels(a, only or [4], name="time")
    elif a.cmd == "draw":
        cmd_levels(a, only or [3], draw=True, name="draw: the reading on draws of the model itself, three 'renders'; every class should read as chance, the miss no wider than render against render")
    elif a.cmd == "levels":
        cmd_levels(a, only)
    else:
        cmd_report(a)

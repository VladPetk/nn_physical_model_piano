"""The demonstration of the fast loss: wrong numbers planted on every key of 3 minutes of the model's own music, found back
by training through the loss, with the strikes' times searched (real) or given (true). runs/spec_loss/h10_demo/.

    python scripts/spec_h10.py time                          # draws the audio (saved), times one evaluation and one search
    python scripts/spec_h10.py real --minutes 30 --expect f  # times found from zero with the wrong numbers in place
    python scripts/spec_h10.py true --minutes 20 --expect f  # the same with the true times given
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.signal import oaconvolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_f1 as F  # noqa: E402
import spec_h1 as H1  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402
from pianonn import spec_cuda, spec_fast as fa, spec_times as ST  # noqa: E402

OUT = "runs/spec_loss/h10_demo/"
PIECES = ("MIDI-Unprocessed_Recital12_MID--AUDIO_12_R1_2018_wav--3", "MIDI-Unprocessed_Recital13-15_MID--AUDIO_14_R1_2018_wav--2",
          "MIDI-Unprocessed_Recital8_MID--AUDIO_08_R1_2018_wav--4")
T0, DUR, FLOOR = 60.0, 60.0, -54.0
SEARCH_AT = (3, 10)                         # rounds of 10 L-BFGS steps after which the times are searched again (real)
DB = math.log(10) / 10
now = lambda: time.strftime("%Y-%m-%d %H:%M")
cat = lambda v: torch.cat([v[li] for li in sorted(v)])


def strikes():
    out = []
    for i, p in enumerate(PIECES):
        S0 = sm.Strikes.from_midi(dict(np.load(os.path.join("data/pianoteq/steinway_d_dry_music/midi", p + ".npz"))), T0, T0 + DUR)
        S, d = F.moved(S0, np.random.default_rng([i, 1010]))
        out.append((S0, S, d))
    return out


class Demo:
    def __init__(self, dev, log):
        self.dev, self.log = dev, log
        self.S = strikes()
        self.keys = sorted({int(k) for S0, _, _ in self.S for k in S0.key})
        self.count = {k: sum(int((S0.key == k).sum()) for S0, _, _ in self.S) for k in self.keys}
        E = self.E = sl.Engine([sl.Look(n) for n in F.LOOKS], int(DUR * SR), dev)
        h = torch.as_tensor(F.path(), device=dev)
        fn = "scratch/h/demo_audio.npz"
        if not os.path.exists(fn):
            P0 = sm.Params(self.keys, dev)
            t = time.perf_counter()
            np.savez(fn, **{f"y{i}": C.add_floor(oaconvolve(sm.render_gpu(P0, S, E.T, np.random.default_rng([i, 1011]), 0.0, dev), F.path())[:E.T], FLOOR, [i, 1012]) for i, (_, S, _) in enumerate(self.S)})
            log(f"   the 3 minutes of audio drawn by the reference's code in {time.perf_counter() - t:.0f} s ({fn})")
        y = np.load(fn)
        sc = C.Scorer(E)
        self.fl = cat(sc.flat(E.floor(10 ** (FLOOR / 10))))
        self.wk = cat({li: sc.w[li] * torch.as_tensor(H1.kept(E, li) & sc.meta[li][3], device=dev) for li in sc.w})
        self.A = [cat(sc.flat(E.audio(y[f"y{i}"]))) for i in range(len(self.S))]
        del sc
        self.bank = fa.Bank(self.keys, dev)
        B = self.bank
        sg = np.concatenate([np.where(np.arange(n) % 2 == 0, 1.0, -1.0) for n in B.ncl])
        self.plant = [torch.as_tensor(sg * 0.3 * math.log(10), device=dev), torch.as_tensor(-sg * math.log(1.1), device=dev), torch.full((len(B.keys), sm.NB), math.log(0.5), dtype=torch.float64, device=dev)]
        P = self.params(self.plant)
        self.clips = []
        for S0, _, _ in self.S:
            self.clips.append(fa.Clip(E, P, S0, h, bank=B))
            assert self.clips[-1].fused
        for c in self.clips[1:]:
            c._H = self.clips[0]._H
        self.true = [d.astype(np.int64) for _, _, d in self.S]
        # each partial's energy over the cells, summed over the music (the slope of the summed level in its log level)
        Z = self.params([torch.zeros_like(x) for x in self.plant])
        en = sum(spec_cuda.backward(c, Z, c.on0 + d, (self.wk > 0).float())["lvl"] for c, d in zip(self.clips, self.true)).cpu().numpy()
        self.kix = B.kidx
        self.main = en >= 0.01 * np.bincount(self.kix, en)[self.kix]
        self.n = np.array([self.count[k] for k in B.keys])
        self.group = np.where(self.n >= 20, 0, np.where(self.n >= 5, 1, 2))
        torch.cuda.empty_cache()

    def params(self, X):
        B = self.bank
        P = sm.Params([], self.dev)
        for i, k in enumerate(B.keys):
            q = slice(int(B.p0[i]), int(B.p0[i + 1]))
            P.lvl[k], P.dec[k], P.att[k] = X[0].detach()[q], X[1].detach()[q], X[2].detach()[i]
        return P

    def evaluate(self, X, delta, grad=True):
        P = self.params(X)
        tot, g = 0.0, [torch.zeros_like(x) for x in self.plant]
        for c, A, d in zip(self.clips, self.A, delta):
            l, b = fa.loss_grad(c, P, A, self.fl, self.wk, d, grad)
            tot += float(l)
            if grad:
                for q, k in zip(g, ("lvl", "dec", "att")):
                    q += b[k].detach()
        return tot, g

    def within(self, delta):
        e = np.concatenate([np.abs(a - b) for a, b in zip(delta, self.true)]) / SR * 1e3
        v = np.concatenate([S0.vel for S0, _, _ in self.S]) >= 50
        return 100 * np.mean(e <= 1), 100 * np.mean(e[v] <= 1), float(np.median(e))

    def search(self, X, delta):
        """Per clip: the three grids and the Fisher steps of spec_times; a grid's moves are taken whole if the joint loss
        falls, else in four sets (every fourth strike in time), each only if the loss falls."""
        P = self.params(X)
        out, notes = [], []
        for c, A, d in zip(self.clips, self.A, delta):
            s = ST.Search(c, P, A, self.fl, self.wk)
            d = d.copy()
            ns, rank = len(d), np.argsort(np.argsort(c.on0, kind="stable"))
            cur = s.loss(s.total(d), d)
            for name, cands in (("1", [np.full(ns, int(round(x * 1e-3 * SR))) for x in ST.GRID1]), ("2", ST.GRID2), ("3", ST.GRID3)):
                cands = cands if name == "1" else [d + int(round(x * 1e-3 * SR)) for x in cands if x != 0]
                new = s.grid(d, cands)
                l = s.loss(s.total(new), new)
                if l < cur:
                    d, cur = new, l
                    notes.append("whole")
                    continue
                took = 0
                for q in range(4):
                    x = np.where(rank % 4 == q, new, d)
                    l = s.loss(s.total(x), x)
                    if l < cur:
                        d, cur, took = x, l, took + 1
                notes.append(f"{took}/4")
            d, cur, _ = s.fisher(d)
            out.append(d)
            del s
            torch.cuda.empty_cache()
        return out, " ".join(notes)

    def errors(self, X):
        return (X[0].detach().cpu().numpy() / DB, (np.exp(X[1].detach().cpu().numpy()) - 1) * 100, X[2].detach().cpu().numpy() * 20 / math.log(10))

    def line(self, X, delta):
        lv, dc, at = self.errors(X)
        m, w = self.main, self.within(delta)
        g = self.group
        return (f"median |error|: levels main {np.median(np.abs(lv[m])):.2f} dB (by strikes 20+ / 5-19 / <5: " + " / ".join(f"{np.median(np.abs(lv[m & (g[self.kix] == j)])):.2f}" for j in range(3)) + f"), all {np.median(np.abs(lv)):.2f}; decays main "
                f"{np.median(np.abs(dc[m])):.1f} % (" + " / ".join(f"{np.median(np.abs(dc[m & (g[self.kix] == j)])):.1f}" for j in range(3)) + f"); start bands {np.median(np.abs(at)):.2f} dB, mean {at.mean():+.2f}; times within 1 ms {w[0]:.0f} %")

    def table(self, X, delta):
        lv, dc, at = self.errors(X)
        pl, pd, _ = self.errors(self.plant)
        log = self.log

        def part(e, pln, sel, unit):
            ks = [e[sel & (self.kix == i)].mean() for i in np.unique(self.kix[sel])]
            return (f"median |error| {np.median(np.abs(e[sel])):.2f} {unit}, 90 % within {np.percentile(np.abs(e[sel]), 90):.1f}, signed mean {np.mean(ks):+.2f} (se {np.std(ks, ddof=1) / math.sqrt(len(ks)):.2f} over keys), "
                    f"planted error left {100 * np.sum(e[sel] * pln[sel]) / np.sum(pln[sel] ** 2):+.0f} % (n {int(sel.sum())})")
        for j, nm in enumerate(("20 or more strikes", "5 to 19", "under 5", "all keys")):
            kg = self.group == j if j < 3 else self.group >= 0
            sel = kg[self.kix]
            log(f"   keys with {nm} ({int(kg.sum())} keys, {int(self.n[kg].sum())} strikes):" if j < 3 else f"   {nm} ({len(kg)}):")
            log("      levels, main partials: " + part(lv, pl, sel & self.main, "dB"))
            log("      levels, all partials:  " + part(lv, pl, sel, "dB"))
            log("      decays, main partials: " + part(dc, pd, sel & self.main, "%"))
            log("      decays, all partials:  " + part(dc, pd, sel, "%"))
            a = at[kg]
            log(f"      start bands: median |error| {np.median(np.abs(a)):.2f} dB, 90 % within {np.percentile(np.abs(a), 90):.1f}, signed mean {a.mean():+.2f} (se {a.mean(1).std(ddof=1) / math.sqrt(len(a)):.2f} over keys); by band, signed mean: "
                + " ".join(f"{v:+.1f}" for v in a.mean(0)) + "; median |error|: " + " ".join(f"{v:.1f}" for v in np.median(np.abs(a), 0)))
        w = self.within(delta)
        log(f"   the times: {w[0]:.1f} % within 1 ms, {w[1]:.1f} % at velocity 50 and over, median |error| {w[2]:.3f} ms; by minute " + ", ".join(f"{100 * np.mean(np.abs(a - b) <= 0.001 * SR):.0f} %" for a, b in zip(delta, self.true)))


def cmd_time(a):
    dev = F.dev_()
    log = C.logger(OUT + "time_log.txt")
    log(f"== step h10, timing before the demonstration ({now()}): {', '.join(PIECES)}, seconds {T0:.0f}-{T0 + DUR:.0f} ==")
    log("   expectation (written before the run): one evaluation (loss and gradient) 4-6 s, one search of the three minutes 60-90 s; time estimate 4 min")
    t = time.perf_counter()
    D = Demo(dev, log)
    log(f"   prepared in {time.perf_counter() - t:.0f} s: {sum(D.count.values())} strikes ({', '.join(str(len(x[0])) for x in D.S)}), {len(D.keys)} keys ({int((D.group == 0).sum())} with 20 or more strikes, {int((D.group == 1).sum())} with 5-19, "
        f"{int((D.group == 2).sum())} under 5), {D.bank.n} partials, {int(D.main.sum())} of them main (1 % or more of the key's energy over the music)")
    zero = [np.zeros(len(d), np.int64) for d in D.true]
    X = [x.clone() for x in D.plant]
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); t = time.perf_counter(); l, g = D.evaluate(X, zero); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    log(f"   one evaluation {np.median(ts[1:]):.2f} s; peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    # the assembly over the three clips: the slope along one random direction per kind against a finite difference
    rng = torch.Generator(dev).manual_seed(0)
    for j, nm in enumerate(("levels", "decays", "start bands")):
        u = torch.randn(X[j].shape, dtype=torch.float64, device=dev, generator=rng)
        e = 1e-3
        v = [D.evaluate([x + s * e * u if i == j else x for i, x in enumerate(X)], zero, False)[0] for s in (1, -1)]
        log(f"   {nm}, one random direction over every key: the gradient {float((g[j] * u).sum()):.2f}, finite difference {(v[0] - v[1]) / (2 * e):.2f}")
    torch.cuda.synchronize(); t = time.perf_counter(); d, how = D.search(X, zero); torch.cuda.synchronize(); tt = time.perf_counter() - t
    w = D.within(d)
    log(f"   one search with the wrong numbers in place, from zero: {tt:.0f} s; moves taken per grid and clip: {how}; {w[0]:.0f} % within 1 ms ({w[1]:.0f} % at velocity 50 and over), median |error| {w[2]:.2f} ms; peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    z = [torch.zeros_like(x) for x in X]
    log(f"   the loss: wrong numbers, offsets 0 {l:.1f}; wrong numbers, times found {D.evaluate(X, d, False)[0]:.1f}; wrong numbers, true times {D.evaluate(X, D.true, False)[0]:.1f}; the truth {D.evaluate(z, D.true, False)[0]:.1f}")
    e = float(np.median(ts[1:]))
    log(f"   what the budgets buy: 30 min with three searches: about {(1800 - 60 - 3 * tt) / e:.0f} evaluations; 20 min with the true times: about {(1200 - 60) / e:.0f}")


class Cut(Exception):
    pass


def cmd_fit(a):
    real = a.cmd == "real"
    start = time.perf_counter()
    dev = F.dev_()
    os.makedirs(OUT, exist_ok=True)
    log = C.logger(OUT + a.cmd + "_log.txt")
    log(f"== step h10, the demonstration, {'times found from zero with the wrong numbers in place, searched again after rounds ' + ' and '.join(map(str, SEARCH_AT)) if real else 'the true times given'} ({now()}); 3 minutes of the model's own "
        f"music through the path, floor {FLOOR:g}; planted on every key: levels alternately +3/-3 dB, decays 10 % slower/faster, start bands -6 dB; L-BFGS (strong Wolfe) in rounds of 10, no prior on the numbers; at most {a.minutes:g} min, preparation and searches included ==")
    for s in open(a.expect, encoding="utf8").read().strip().split("\n"):
        log("   " + s)
    D = Demo(dev, log)
    X = [x.clone().requires_grad_(True) for x in D.plant]
    delta = [np.zeros(len(d), np.int64) for d in D.true] if real else [d.copy() for d in D.true]
    zero = [torch.zeros_like(x) for x in D.plant]
    l_true = D.evaluate(zero, D.true, False)[0]
    el = lambda: time.perf_counter() - start
    log(f"   prepared ({el():.0f} s); the loss at the truth {l_true:.1f}, at the start {D.evaluate(X, delta, False)[0]:.1f}; {D.line(X, delta)}")
    hist, seg, best, longest, searches, t_eval = [], [0], [None, None], [6.0], 0, [0.0]

    def new_opt():
        return torch.optim.LBFGS(X, lr=1.0, max_iter=10, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-12)

    def closure():
        if el() + 1.2 * longest[0] > 60 * a.minutes - 8:
            raise Cut
        t = time.perf_counter()
        tot, g = D.evaluate(X, delta)
        torch.cuda.synchronize()
        t = time.perf_counter() - t
        longest[0] = max(longest[0], t) if len(hist) else t
        t_eval[0] += t
        if not math.isfinite(tot) or not all(bool(torch.isfinite(v).all()) for v in g):
            raise RuntimeError(f"not finite at evaluation {len(hist)}: loss {tot}")
        for x, v in zip(X, g):
            x.grad = v
        hist.append(tot)
        if best[0] is None or tot < best[0]:
            best[0], best[1] = tot, [x.detach().clone() for x in X]
        return torch.tensor(tot, dtype=torch.float64)

    def search(tag):
        nonlocal delta, searches
        t = time.perf_counter()
        l0 = D.evaluate(X, delta, False)[0]
        delta, how = D.search(X, delta)
        searches += 1
        log(f"   the times searched {tag}: {time.perf_counter() - t:.0f} s, moves taken {how}; the loss {l0:.1f} -> {D.evaluate(X, delta, False)[0]:.1f}; within 1 ms {D.within(delta)[0]:.0f} %, at velocity 50 and over {D.within(delta)[1]:.0f} %, median |error| {D.within(delta)[2]:.2f} ms")
        best[0] = None
        seg[0] = len(hist)

    def save():
        np.savez(OUT + a.cmd + ".npz", lvl=X[0].detach().cpu().numpy(), dec=X[1].detach().cpu().numpy(), att=X[2].detach().cpu().numpy(), loss=hist, l_true=l_true, main=D.main, kix=D.kix, keys=D.keys, strikes=D.n,
                 **{f"delta{i}": d for i, d in enumerate(delta)}, **{f"true{i}": d for i, d in enumerate(D.true)})
    end, rnd, left = "cut at its budget", 0, list(SEARCH_AT) if real else []
    try:
        if real:
            search("from zero")
        opt = new_opt()
        while True:
            opt.step(closure)
            rnd += 1
            stalled = len(hist) - seg[0] > 12 and hist[-12] - hist[-1] < 1e-7 * abs(hist[-1])
            if rnd % 2 == 0 or rnd <= 3 or stalled:
                log(f"   round {rnd}, {len(hist)} evaluations, {el() / 60:.1f} min: loss {hist[-1]:.1f} (truth {l_true:.1f}); {D.line(X, delta)}")
                save()
            if left and (rnd >= left[0] or stalled):
                left.pop(0)
                search(f"again after round {rnd}")
                opt = new_opt()
            elif stalled:
                end = "stalled (the loss moved by under 1e-7 of itself over the last 12 evaluations)"
                break
    except Cut:
        with torch.no_grad():
            if best[1] is not None and best[0] is not None:
                for x, b in zip(X, best[1]):
                    x.copy_(b)
    last = hist[max(len(hist) - 21, seg[0])] - min(hist[seg[0]:]) if len(hist) > seg[0] else float("nan")
    save()
    log(f"   the end: {end}, after {rnd} full rounds, {len(hist)} evaluations ({t_eval[0] / max(len(hist), 1):.2f} s each), {searches} searches, {el() / 60:.1f} min; the loss fell by {last:.1f} over the last 20 evaluations")
    log(f"   the loss at the end {D.evaluate(X, delta, False)[0]:.1f}; at the truth {l_true:.1f}; the numbers found with the true times {D.evaluate(X, D.true, False)[0]:.1f}; the true numbers with the times used {D.evaluate(zero, delta, False)[0]:.1f}; peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    D.table(X, delta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("time", "real", "true"))
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--expect")
    a = ap.parse_args()
    cmd_time(a) if a.cmd == "time" else cmd_fit(a)

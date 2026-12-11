"""The judge of the music training and the known answers of its fast model (pianonn/spec_piece.py); nothing here trains. runs/spec_music/<run>/.

    python scripts/spec_judge.py known --run again          # the batched version against today's: levels, gradient; the damper off and on again by hand
    python scripts/spec_judge.py time --run again           # one step on one window and on the twenty proposed for training
    python scripts/spec_judge.py read --run again [--only]  # the test windows: today's model and the one with the switch on the same places (reads_<i>.npz)
    python scripts/spec_judge.py report --run again         # the tables

The test windows: spec_music.windows() (map1's ten). Places: as spec_music.places, all by today's model (which strike is the loudest, its state, the
stretch of time), so that two models are read on the same places. Two numbers: the default loss per cell, and the miss by class beyond a draw (the root of the
miss's mean square less that of a draw of the same model).
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_fit as F  # noqa: E402
import spec_music as M  # noqa: E402
import spec_notes as N  # noqa: E402
from spec_notes import C, SR, fa, sm  # noqa: E402
from pianonn import spec_damper as sd, spec_piece as sp  # noqa: E402

SCAFFOLD = "runs/spec_notes/scaffold74f"
dB = M.dB
tic = time.perf_counter


def setup():
    dev, G = M.setup()
    sm.set_scaffold(SCAFFOLD)
    return dev, G


def sync():
    torch.cuda.synchronize()
    return tic()


BACK = 120.0                    # s before a window from which strikes are taken with the damper following the pedal; Window keeps those not yet 90 dB down


def strikes(pid, t0, again, back=BACK):
    """(spec_music.Music, its strikes; again: with the damper following the pedal after a note's end). Music's strikes come first and in its order; with again,
    behind them every other one of the last `back` s: Music leaves out what landed over 3 s before the window, and such a note may have been caught and still ring."""
    W = M.Music(pid, t0)
    S = W.S
    if again:
        z = np.load(M.M1 + f"midi/{pid}.npz")
        A = sm.Strikes.from_midi(z, t0, t0 + M.DUR, pad=back, again=True)
        q = {(int(k), int(o)): i for i, (k, o) in enumerate(zip(A.key, A.on))}
        first = [q[int(k), int(o)] for k, o in zip(S.key, S.on)]
        S = A.sub(np.array(first + sorted(set(range(len(A))) - set(first)), int))
    return W, S


def training(n=20, seed=20261212):
    """The windows proposed for training (not approved yet): n pieces of the 83 that are not test pieces, one window each by spec_music.windows' rule."""
    test = {p for p, _, _ in M.windows()}
    ps = sorted(p[:-5] for p in os.listdir(M.M1 + "audio") if p.endswith(".flac") and p[:-5] not in test)
    rng, o = np.random.default_rng(seed), []
    for p in [ps[i] for i in rng.permutation(len(ps))[:n]]:
        z = np.load(M.M1 + f"midi/{p}.npz")["notes"]
        o.append((p, float(rng.choice([t for t in np.arange(30, z[:, 2].max() - M.DUR - 5, 15) if ((z[:, 1] >= t) & (z[:, 1] < t + M.DUR)).sum() >= 20]))))
    return o


STORE = "runs/spec_music/store/"


def tables_store():
    """The 88 keys' tables on the CPU, from the file or made and filed (two minutes): what the preparation of a window needs and what a run takes to the card."""
    f = STORE + "tables.pt"
    if not os.path.exists(f):
        os.makedirs(STORE, exist_ok=True)
        sm.set_scaffold(SCAFFOLD)
        tab = sp.Tables(range(21, 109), M.kd_, torch.device("cpu"))
        for d in tab.kd:
            d.soft_lr(64.0)
            d._gm = None
            for q in ("st_m", "st", "_sb"):                                     # the attacks are in the tables already
                if hasattr(d.rep, q):
                    delattr(d.rep, q)
            if d.softn is not None:
                d.softn.pop("sb", None)
                d.softn.pop("st", None)
        torch.save(tab, f)
    return torch.load(f, weights_only=False)


def build_store(which="training", only=None, name=None, law=False, snap=False, **kw):
    """On the CPU, once: the windows' prepared strikes and the recording's sound, to files. A run on the card then starts in seconds."""
    cpu = torch.device("cpu")
    tab = tables_store()
    sm.set_scaffold(SCAFFOLD)
    for d in tab.kd:
        sm._KEYS[d.k] = d
    G = N.Setup(cpu, M.DUR * SR)
    ws = training() if which == "training" else [(p, t) for p, t, _ in M.windows()]
    memo, Fi, o = {}, fa.Filters(G.E), []
    for i, (pid, t0) in enumerate(ws):
        if only is not None and i not in only:
            continue
        _, S = strikes(pid, t0, True)
        if law or snap:
            ctl = sd.controls(np.load(M.M1 + f"midi/{pid}.npz"), t0, S, M.DUR * SR)
            sd.snap(S, ctl)
            kw["ctl"] = ctl if law else None
        w = (sd.LawWindow if law else sp.Window)(G.E, tab, S, Fi, halved=which == "training", memo=memo, **kw)
        w.E = w.F = w.tab = None
        torch.save(dict(w=w, y=M.audio(G, M.M1, pid, t0, 0)), STORE + f"{name or which}_{i}.pt")
        o.append((w.nm, len(w.batches), sum(b.n * b.m for b in w.batches) / 1e6, *(sum(q.n * len(q.rows) for b in w.batches for q in b.H if q.high == h) / 1e6 for h in (1, 2))))
        print(which, i, "members %d, batches %d, M samples in the long frames %.0f, in the higher filters' %.0f and %.0f" % o[-1], flush=True)
    return o


def load_store(G, dev, which="training", only=None, grad=True):
    """(tables, [(window, the recording's levels)]). grad: a gradient will be asked for (the test windows hold every member and are only read)."""
    tab = torch.load(STORE + "tables.pt", weights_only=False)
    tab.kd = None
    tab = sp.move(tab, dev)
    Fi, o = fa.Filters(G.E), []
    for i in only if only is not None else range(len([f for f in os.listdir(STORE) if f.startswith(which + "_")])):
        d = torch.load(STORE + f"{which}_{i}.pt", weights_only=False)
        w = sp.move(d["w"], dev)
        w.E, w.F, w.tab, w.dev, w.ctl = G.E, Fi, tab, dev, getattr(w, "ctl", None)
        o.append((w, G.levels(d["y"][None])[0]))
    fits(tab, o, grad=grad)
    return tab, o


def fits(tab, o, n=3, grad=True):
    """The n heaviest batches of all the windows run once, levels and gradient, before anything else: a run that does not fit in the card's memory stops here, in seconds."""
    kept = torch.cuda.memory_allocated() / 2 ** 30
    x = sp.zeros(tab) | (sd.start(tab) if any(w.ctl is not None for w, _ in o) else {})
    for size, k in sorted(((w.heaviest(), k) for k, (w, _) in enumerate(o)), reverse=True)[:n]:
        w = o[k][0]
        was, w.batches = w.batches, [w.batches[size[1]]]
        try:
            w.levels(x)
            if grad:
                w.backward(x, torch.zeros(w.ntot, device=w.dev))
        finally:
            w.batches = was
    print(f"fits: kept {kept:.1f} GB; the {n} heaviest batches peak at {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
    torch.cuda.empty_cache()


def today(G, S, dev, x=None, Ge=None):
    """The levels (and the gradient of sum Ge x level) as the code stood: spec_fast, batches of 48 strikes."""
    E, g, o = 0.0, None, np.argsort(S.on, kind="stable")
    for a in range(0, len(S), M.BATCH):
        s = S.sub(o[a:a + M.BATCH])
        keys = sorted(set(s.key.tolist()))
        P, q = sm.repeat(x["tab"].params(x) if x is not None else sm.Params(keys, dev), sm.Strikes(s.key, s.vel, s.on, s.end, s.soft))
        c = fa.Clip(G.E, P, q)
        E = E + fa.split_levels(c, P, 1)[0]
        if Ge is not None:
            d = fa.split_backward(c, P, Ge[None])
            b = c.bank
            g = g or {n: {} for n in sp.NAMES}
            lv = torch.zeros(b.n, dtype=torch.float64, device=dev).index_add(0, c.sp_p_t, d["lvl_sp"])
            at = torch.zeros(len(b.keys), sm.NB, dtype=torch.float64, device=dev).index_add(0, c.key_ix_t, d["att_s"])
            for i, k in enumerate(b.keys):
                h = slice(int(b.p0[i]), int(b.p0[i + 1]))
                for n, v in (("lvl", lv[h]), ("dec", d["dec"][h]), ("dmp", d["dmp"][h]), ("shp", d["shp"][h]), ("att", at[i])):
                    g[n][k] = g[n].get(k, 0) + v
        del c, P
        G.E._cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
    return E, g


def cmd_known(a, log):
    dev, G = setup()
    ws = M.windows()
    log(f"== known answers ({F.now()}; scripts/spec_judge.py known; {SCAFFOLD[15:]}; the batched version pianonn/spec_piece.py) ==")
    log("""   expectation (written before the run): levels of the batched version against spec_fast's the same to rounding (single precision: 1e-6 of the cell's level where the model is over the floor's hundredth), the gradient to 1e-5 of its size by each kind of number; frames that
   begin at the window instead of at the strike move nothing over 1e-4""")
    for i in [int(v) for v in (a.only or "1,9").split(",")]:
        pid, t0, n = ws[i]
        W, S = strikes(pid, t0, False)
        tab = sp.Tables(S.key.tolist(), M.kd_, dev)
        x = sp.zeros(tab)
        fl, wk, A = G.floor(M.FLOOR), G.wk, G.levels(M.audio(G, M.M1, pid, t0, 0)[None])[0]
        w = sp.Window(G.E, tab, S, tight=False)
        E = w.levels(x)
        E0, _ = today(G, S, dev)
        on = (wk > 0) & (E0 > 0.01 * fl)
        rel = lambda p, q: ((p - q).abs() / q)[on].double()
        show = lambda r: f"median {float(r.median()):.1e}, 99.9 % under {float(r[torch.randperm(len(r), device=dev)[:1000000]].quantile(0.999)):.1e}, largest {float(r.max()):.1e}"
        log(f"   window {i} ({n} strikes, {w.nm} members in {len(w.batches)} batches): levels against spec_fast's, relative, {int(on.sum())} cells: {show(rel(E, E0))}; against level + floor, what the loss reads: largest {float(((E - E0).abs() / (E0 + fl))[on].max()):.1e}")
        r = torch.where(wk > 0, A / (E0 + fl), torch.ones_like(fl))
        Ge = wk * (1 - r) / (E0 + fl)
        torch.cuda.reset_peak_memory_stats()
        _, g0 = today(G, S, dev, None, Ge)
        g = w.backward(x, Ge)
        for q in sp.NAMES:
            v0 = torch.cat([g0[q][k].reshape(-1) for k in tab.keys])
            v = g[q].reshape(-1)
            log(f"      gradient by {q}: size {float(v0.norm()):.3g}, the difference {float((v - v0).norm() / v0.norm()):.1e} of it; largest single difference {float((v - v0).abs().max() / v0.abs().max()):.1e} of the largest entry (n {len(v)})")
        w2 = sp.Window(G.E, tab, S, tight=True)
        E2 = w2.levels(x)
        log(f"      frames from the window on: {show(rel(E2, E))}; the loss per cell {loss(A, E2 + fl, wk):.6f} for {loss(A, E + fl, wk):.6f}")
        y, P_, s_ = w.draw(x, np.random.default_rng([i, 0, 7])).cpu().numpy(), *sm.repeat(sm.Params(tab.keys, dev), S)
        y0 = sm.render_gpu(P_, s_, M.DUR * SR, np.random.default_rng([i, 0, 7]), 0.0, dev)
        log(f"      a draw against spec_model.render_gpu's at the same seed: what differs {10 * np.log10(((y - y0) ** 2).sum() / (y0 ** 2).sum()):.0f} dB under it")
        # the switch against the reference's own waveforms
        _, S1 = strikes(pid, t0, True)
        w3 = sp.Window(G.E, tab, S1)
        P1, s1 = sm.repeat(sm.Params(tab.keys, dev), S1)
        y, y0 = w3.draw(x, np.random.default_rng([i, 1, 7])).cpu().numpy(), sm.render_gpu(P1, s1, M.DUR * SR, np.random.default_rng([i, 1, 7]), 0.0, dev)
        log(f"      the same with the damper leaving the string again (the reference's dose()): {10 * np.log10(((y - y0) ** 2).sum() / (y0 ** 2).sum()):.0f} dB; strikes with a return {sum(len(v) > 0 for v in S1.again)}, with a second landing {sum(len(v) > 1 for v in S1.again)}")
        del w, w2, w3, tab
        M.free(G)


def cmd_hand(a, log):
    """One note the pedal alone holds, the pedal lifted for 50 ms and pressed again, against the number worked out from the bank and the release curve."""
    dev, G = setup()
    log(f"== the hand-made case ({F.now()}; scripts/spec_judge.py hand) ==")
    log("""   one note on at 1 s, key up at 3 s, the pedal down from 0.5 s, up at 5 s, down again at 5.050 s; another time the pedal never lifted. In a quarter-tone filter at a partial, 0.5-2.5 s after the return, the level of the first over the second. By hand: the release curve's value 50 ms after a hold of 4 s,
   plus the 50 ms of its own decay the string is spared (the curve holds the whole decay while the damper is on). expectation: the two numbers agree to 0.02 dB where the partial has its filter to itself""")
    sus = lambda t, v: dict(notes=np.array([[k, 1.0, 3.0, vel]]), sustain_t=np.array(t), sustain_v=np.array(v), soft_t=np.zeros(0), soft_v=np.zeros(0))
    f = F.filters(G)
    for k, vel in ((33, 70), (45, 70), (60, 80), (76, 60)):
        tab = sp.Tables([k], M.kd_, dev)
        x, kd = sp.zeros(tab), tab.kd[0]
        z1, z0 = sus([0.5, 5.0, 5.05], [127, 0, 127]), sus([0.5], [127])
        S1 = sm.Strikes.from_midi(z1, 0, M.DUR, again=True)
        S0 = sm.Strikes([k], [vel], S1.on, [1 << 40], [0.0])
        Soff = sm.Strikes.from_midi(z1, 0, M.DUR)
        E1, E0, Eo = (sp.Window(G.E, tab, S).levels(x).double().cpu().numpy() for S in (S1, S0, Soff))
        h, d = kd.rep.times(vel)
        end, b = int(S1.end[0]) - d, int(round(0.050 * SR))
        assert S1.again[0] == (int(round(4.05 * SR)),)
        o = []
        for ci, c in enumerate(kd.clusters[:6]):
            m = kd.cl == c
            fc = kd.f[m].mean()
            q = np.nonzero((G.li == 0) & (G.t > 5.55) & (G.t < 7.55) & (np.abs(G.fc - min(set(G.fc[G.li == 0]), key=lambda v: abs(v - fc))) < 1e-6))[0]
            t = np.round(G.t[q] * SR) - int(S1.on[0]) - d                         # samples after the modes' onset
            A, ref, g, wt = kd.rep.refs(vel)
            lam = (-kd.rate[m] + 2j * np.pi * kd.f[m]) / SR
            if kd.damper.lh is None:
                law = sum(w * np.exp(np.interp(b, kd.damper.knots, kd.damper.law[j, ci])) for j, w in kd.damper.parts(end))
            else:
                law = np.exp(np.interp(b, kd.damper.knots, kd.damper.curve(end + d)[ci].real))
            amp = lambda spare: sum(w * np.abs((a[m] * np.exp(spare * kd.rate[m] / SR)) @ np.exp(np.outer(lam, t))) ** 2 for a, w in zip(A, wt)).sum()
            o.append((dB(E1[q].sum() / E0[q].sum()), dB(law ** 2 * amp(b) / amp(0)), dB(law ** 2), dB(Eo[q].sum() / E0[q].sum())))
        log(f"   key {k} velocity {vel}, its lowest six partials: the model / by hand (of it the curve alone): " + "; ".join(f"{p:+.2f} / {r:+.2f} ({v:+.2f})" for p, r, v, _ in o) + " dB | with the switch off: " + " ".join(f"{w:+.0f}" for *_, w in o))
        del tab
        M.free(G)
    # single notes without a pedal (read 1a's): the switch changes nothing
    z = dict(notes=np.array([[60, 1.0, 2.0, 80], [60, 2.03, 2.5, 50], [45, 2.2, 4.0, 90]]), sustain_t=np.zeros(0), sustain_v=np.zeros(0), soft_t=np.zeros(0), soft_v=np.zeros(0))
    S = sm.Strikes.from_midi(z, 0, M.DUR, again=True)
    log(f"   without pedal messages no strike gets a return: {S.again} (read 1a's notes have none, so the strikes, and with them every level, are the same numbers)")


def cmd_time(a, log):
    dev, G = setup()
    log(f"== one step timed, nothing fitted ({F.now()}; scripts/spec_judge.py time) ==")
    s0 = tic()
    ws = training()
    tab = sp.Tables(range(21, 109), M.kd_, dev)
    log(f"   the tables of the 88 keys {sync() - s0:.0f} s, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB (once a process)")
    x, fl, wk = sp.zeros(tab), G.floor(M.FLOOR), G.wk
    Fi, memo = fa.Filters(G.E), {}
    pid, t0, n = M.windows()[4]
    _, S = strikes(pid, t0, True)
    for h in (False, True) if not a.only else ():
        m0, s0 = torch.cuda.memory_allocated(), tic()
        w = sp.Window(G.E, tab, S, Fi, halved=h, memo=memo)
        s1 = sync()
        kept = torch.cuda.memory_allocated() - m0
        A = G.levels(M.audio(G, M.M1, pid, t0, 0)[None])[0]
        w.cost(x, A, fl, wk)
        a0 = sync()
        w.levels(x)
        a1 = sync()
        l, _ = w.cost(x, A, fl, wk)
        a2 = sync()
        log(f"   window 4 ({n} strikes), {'one take of each two' if h else 'every member'}: {w.nm} members, {len(w.batches)} batches; prepared in {s1 - s0:.1f} s; the levels {a1 - a0:.2f} s, levels and gradient {a2 - a1:.2f} s; kept {kept / 2 ** 30:.2f} GB, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB; loss per cell {l / float(wk.double().sum()):.4f}")
        del w
    s0, m0, o, ns = tic(), torch.cuda.memory_allocated(), [], 0
    for pid, t0 in ws:
        _, S = strikes(pid, t0, True)
        ns += int((S.on >= 0).sum())
        o.append((sp.Window(G.E, tab, S, Fi, halved=True, memo=memo), G.levels(M.audio(G, M.M1, pid, t0, 0)[None])[0]))
    log(f"   the twenty windows ({ns} strikes), one take of each two, the switch on: prepared in {sync() - s0:.0f} s, kept {(torch.cuda.memory_allocated() - m0) / 2 ** 30:.1f} GB")
    for r in range(2):
        s0 = tic()
        for w, A in o:
            w.cost(x, A, fl, wk)
        log(f"      one step (levels and gradient of all twenty), time {r + 1}: {sync() - s0:.1f} s; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")


def cmd_read(a, log):
    dev, G = setup()
    log(f"== the test windows read: today's model and the damper leaving the string again ({F.now()}; scripts/spec_judge.py read) ==")
    log("""   the switch: key up and pedal under 64: the damper is on the string (today's hard step, today's release curve); pedal back at 64 or over: off, what is left rings on at its own decay; under 64 again: the curve goes on from where it stood (a decision). The release's own sound once, at the first landing, whole. A key struck again does not free the old sound
   (a decision). No number trained, no delay, no law.
   places: today's model's, for both. Loss: the default, per cell; excess: over a draw of the same model at the same seed.
   expectation (written before the run): the switch off gives map2 in every class. On: releases after the pedal's return 6.2 (key-ups) and 6.2 (lifts) dB beyond a draw -> 2-3; the class after the key-up 2.36 -> about 1.5, after the lift 4.3 -> 3.5-4; about 30 of the 38 points of excess loss there gone, window 6's the most; all else within 0.1
   but notes under a returned note's sound, which may get better. Not all of it goes: above 64 the render's damper already acts, under 64 it may act less than fully, so some returned notes will now stand over the render""")
    Fi = fa.Filters(G.E)
    tab = sp.Tables(range(21, 109), M.kd_, dev)
    x, fl = sp.zeros(tab), G.floor(M.FLOOR)
    for i, (pid, t0, n) in enumerate(M.windows()):
        if a.only and str(i) not in a.only.split(","):
            continue
        s0 = tic()
        W, S0 = strikes(pid, t0, False)
        _, S1 = strikes(pid, t0, True)
        memo = {}
        w0 = sp.Window(G.E, tab, S0, Fi, memo=memo)
        w1 = sp.Window(G.E, tab, S1, Fi, memo=memo)
        tot, top, who = w0.loudest(x)
        E1 = w1.levels(x) + fl
        A = G.levels(M.audio(G, M.M1, pid, t0, 0)[None])[0]
        nz = N.noise(M.DUR * SR, M.FLOOR, [i, 0, 8])
        D0, D1 = (G.levels((w.draw(x, np.random.default_rng([i, 0, 7])).cpu().numpy() + nz)[None])[0] for w in (w0, w1))
        E0 = tot + fl
        W.S = S0
        o, su = places(G, W, tot, top, who, fl, dev)
        c = lambda a_, e: a_.double() / e.double() - torch.log(a_.double() / e.double()) - 1
        for q, v in dict(A=A, E0=E0, E1=E1, D0=D0, D1=D1, cA0=c(A, E0), cA1=c(A, E1), cD0=c(D0, E0), cD1=c(D1, E1), fl=fl, top=top).items():
            o[q] = su(v)
        o["over0"], o["over1"] = su(c(A, E0) * (A > 4 * E0)), su(c(A, E1) * (A > 4 * E1))
        ret = np.array([(v[0] - e) / SR if len(v) else 99.0 for v, e in zip(S1.again, S1.end)])
        again = np.array([(v[1] - e) / SR if len(v) > 1 else 99.0 for v, e in zip(S1.again, S1.end)])
        o["ret"], o["again"] = ret[o["who"]], again[o["who"]]                  # today's strikes come first in both
        kd = lambda j: tab.kd[tab.at[int(S1.key[j])]]
        live = np.array([len(v) > 0 and kd(j).damper.law is not None and kd(j).life(kd(j).rate.min(), int(S1.end[j])) > v[0] for j, v in enumerate(S1.again)])
        sec = np.array([live[j] and len(v) > 1 and kd(j).life(kd(j).rate.min(), int(S1.end[j]), v) > v[1] for j, v in enumerate(S1.again)])
        np.savez(OUT + f"reads_{i}.npz", **o)
        wk = G.wk
        log(f"   window {i} ({n} strikes; {int(live.sum())} notes the pedal catches before they are 90 dB down, {int(sec.sum())} of them damped a second time before that): loss per cell {loss(A, E0, wk):.4f} (a draw's {loss(D0, E0, wk):.4f}) -> {loss(A, E1, wk):.4f} ({loss(D1, E1, wk):.4f}); {len(o['W'])} places, {sync() - s0:.0f} s")
        del w0, w1, tot, top, who, E0, E1, D0, D1, A, memo
        M.free(G)


def places(G, W, tot, top, who, fl, dev):
    """The places of spec_music.places (its rule, by today's model): (who, st, j, f, key, vel, own-cell weight W), and the function that adds a map of the cells up by place."""
    S = W.S
    T_ = lambda x: torch.as_tensor(x, device=dev)
    t, f = T_(G.t * SR), T_(F.filters(G))
    u, rel = t - T_(S.on)[who], t - T_(S.on + np.minimum(S.end, 1 << 40))[who]
    st = torch.where(T_(W.re)[who], 3, torch.where(T_(W.pedal)[who], 2, 1))
    st = torch.where(rel >= 0, torch.where(T_(W.lift)[who], 5, 4), st)
    st = torch.where(tot < 0.01 * fl, 6, torch.where(u < 0, 0, st))
    tau = torch.where((rel >= 0) & (st != 6), rel, u).double() / SR
    j = torch.where(tau < 0, 0, torch.where(tau < 0.02, 1, 2 + torch.floor(torch.log2(tau.clamp(min=0.02) / 0.02)).long())).clamp(max=12)
    key = ((f * len(S) + who) * 7 + st) * 13 + j
    on = G.wk > 0
    uq, b = torch.unique(key[on], return_inverse=True)
    n, wk = len(uq), G.wk[on].double()
    su = lambda v: torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, b, wk * v[on].double()).cpu().numpy()
    uq = uq.cpu().numpy()
    o = dict(j=uq % 13, st=uq // 13 % 7, who=uq // 91 % len(S), f=uq // 91 // len(S), W=su(torch.ones_like(fl)))
    o["key"], o["vel"], o["soft"] = S.key[o["who"]], S.vel[o["who"]], S.soft[o["who"]]
    return o, su


T0 = np.concatenate([[0.0, 0.0], 0.02 * 2.0 ** np.arange(0, 11), [1e9]])         # the stretches' beginnings, s (j 0 and 1 from 0 on); the last one's end


def cmd_report(a, log):
    log(f"== report ({F.now()}; scripts/spec_judge.py report): the switch off -> on, on the same places (today's model's) ==")
    R = [dict(np.load(OUT + f"reads_{i}.npz")) for i in range(len(M.windows()))]
    for i, r in enumerate(R):
        r["win"] = np.full(len(r["W"]), i)
    o = {k: np.concatenate([r[k] for r in R]) for k in R[0]}
    # the switch off against map2
    z = [np.load(f"runs/spec_music/map2/places_{i}.npz") for i in range(len(R))]
    z = {k: np.concatenate([np.asarray(q[k]) for q in z] if k != "win" else [np.full(len(q["W"]), i) for i, q in enumerate(z)]) for k in ("A1", "E", "D", "fl", "st", "win", "who", "j", "f")}
    bey = lambda m, d: float(np.sqrt(max((m ** 2).mean() - (d ** 2).mean(), 0)))
    log("   the switch off against map2, beyond a draw (places over 80 % sound), map2 / here: " + "; ".join(f"{M.STATES[s]} " + " / ".join(
        f"{bey(dB(q[x] / q[e])[v], dB(q[y] / q[e])[v]):.2f} (n {v.sum()})" for q, x, y, e in ((z, "A1", "D", "E"), (o, "A", "D0", "E0")) for v in [(q["st"] == s) & (1 - q["fl"] / q[e] > 0.8)]) for s in range(6)))
    lost = len(set(zip(z["win"], z["who"], z["st"], z["j"], z["f"])) ^ set(zip(o["win"], o["who"], o["st"], o["j"], o["f"])))
    log(f"      places {len(z['W']) if 'W' in z else len(z['E'])} / {len(o['W'])}; in one of the two only {lost}")
    loud = 1 - o["fl"] / o["E0"] > 0.8
    m0, d0, m1, d1 = dB(o["A"] / o["E0"]), dB(o["D0"] / o["E0"]), dB(o["A"] / o["E1"]), dB(o["D1"] / o["E1"])
    x0, x1 = o["cA0"] - o["cD0"], o["cA1"] - o["cD1"]
    X, sq = x0.sum(), ((m0 ** 2 - d0 ** 2)[loud]).sum()
    Wt = o["W"].sum()
    wm = lambda v: np.mean([v[o["win"] == i].sum() / o["W"][o["win"] == i].sum() for i in range(len(R))])
    log(f"   loss per cell, the mean of the ten windows: {wm(o['cA0']):.4f} -> {wm(o['cA1']):.4f} (a draw's {wm(o['cD0']):.4f} -> {wm(o['cD1']):.4f}); the excess over a draw falls by {100 * (1 - x1.sum() / X):.0f} %, and in dB squared over the places with over 80 % sound by {100 * (1 - ((m1 ** 2 - d1 ** 2)[loud]).sum() / sq):.0f} %")
    log("   by window, loss per cell (a draw's): " + "; ".join(f"{i}: {o['cA0'][q].sum() / o['W'][q].sum():.3f} -> {o['cA1'][q].sum() / o['W'][q].sum():.3f} ({o['cD1'][q].sum() / o['W'][q].sum():.3f})" for i in range(len(R)) for q in [o["win"] == i]))

    def put(nm, q):
        v = q & loud
        if v.sum() < 50:
            return log(f"   {nm}: {v.sum()} places, too few")
        by = [bey(m1[v & w], d1[v & w]) - bey(m0[v & w], d0[v & w]) for i in range(len(R)) for w in [o["win"] == i] if (v & w).sum() >= 50]
        log(f"   {nm} (n {v.sum()}, {len(set(zip(o['win'][v], o['who'][v])))} strikes): beyond a draw {bey(m0[v], d0[v]):.2f} -> {bey(m1[v], d1[v]):.2f}; signed {np.median(m0[v]):+.2f} -> {np.median(m1[v]):+.2f}, |.| {np.median(np.abs(m0[v])):.2f} -> {np.median(np.abs(m1[v])):.2f} (a draw's {np.median(np.abs(d1[v])):.2f}); better in {sum(b < -0.02 for b in by)}, worse in {sum(b > 0.02 for b in by)} of {len(by)} windows"
            f" | every place: {100 * o['W'][q].sum() / Wt:.1f} % of the weight, of the old excess loss {100 * x0[q].sum() / X:.1f} -> {100 * x1[q].sum() / X:.1f} %; the render over 6 dB above the model {100 * o['over0'][q].sum() / X:.1f} -> {100 * o['over1'][q].sum() / X:.1f}")
    allq = np.ones(len(loud), bool)
    log("   -- by class (the excess loss of every row in % of today's whole excess; the last pair: the loss of cells where the render is over 4 times the model, in the same %)")
    put("all", allq)
    for s in range(7):
        if s < 6:
            put(M.STATES[s], o["st"] == s)
        else:
            q = o["st"] == 6
            log(f"   {M.STATES[6]}: {100 * o['W'][q].sum() / Wt:.1f} % of the weight, excess {100 * x0[q].sum() / X:.1f} -> {100 * x1[q].sum() / X:.1f} %; over 6 dB {100 * o['over0'][q].sum() / X:.1f} -> {100 * o['over1'][q].sum() / X:.1f}")
    t0, t1 = T0[o["j"]], T0[o["j"] + 1]
    rel = np.isin(o["st"], (4, 5)) & (o["key"] <= 91)
    for s, nm in ((4, "after the key-up"), (5, "after the pedal's lift")):
        c = rel & (o["st"] == s)
        put(f"{nm}: before the pedal's return", c & (t1 <= o["ret"]))
        put(f"{nm}: the stretch of its return", c & (t0 < o["ret"]) & (t1 > o["ret"]))
        put(f"{nm}: after it", c & (t0 >= o["ret"]))
        put(f"{nm}: after it, back within 60 ms", c & (t0 >= o["ret"]) & (o["ret"] < 0.06))
        put(f"{nm}: after it, back at 60-120 ms", c & (t0 >= o["ret"]) & (o["ret"] >= 0.06) & (o["ret"] < 0.12))
        put(f"{nm}: after it, back later", c & (t0 >= o["ret"]) & (o["ret"] >= 0.12))
        put(f"{nm}: after a second landing", c & (t0 >= o["again"]))
        put(f"{nm}: after the return, before a second landing", c & (t0 >= o["ret"]) & (t1 <= o["again"]))
    put("held, the soft pedal up", np.isin(o["st"], (1, 2)) & (o["soft"] < 0.1))
    put("held, the soft pedal over a tenth", np.isin(o["st"], (1, 2)) & (o["soft"] >= 0.1))
    for nm, k0, k1 in (("keys 21-38", 21, 38), ("keys 39-56", 39, 56), ("keys 57-74", 57, 74), ("keys 75-91", 75, 91), ("keys 92-108", 92, 108)):
        put(nm, (o["key"] >= k0) & (o["key"] <= k1))


def loss(A, E, wk):
    r = torch.where(wk > 0, A / E, torch.ones_like(E)).double()
    return float((wk.double() * (r - torch.log(r) - 1)).sum() / wk.double().sum())


def cmd_store(a, log):
    for which in (a.only or "training,test").split(","):
        build_store(which)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--run", default="again")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT = f"runs/spec_music/{a.run}/"
    globals()["cmd_" + a.cmd](a, C.logger(OUT + "log.txt"))

"""Check B and the speed of the fast loss's gradient (pianonn/spec_cuda.py backward).

    python scripts/spec_h4.py b          # against finite differences and the reference: runs/spec_loss/h4_grad/
    python scripts/spec_h4.py speed      # one gradient on the passage, the fresh windows, a busy minute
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
import spec_f1 as F  # noqa: E402
import spec_h1 as H1  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402
from pianonn import spec_fast as fa  # noqa: E402

LOG = "runs/spec_loss/h4_grad/log.txt"
DB = math.log(10) / 10


def small_case(dev, mu=False):
    """Nine strikes in 4 s through the path (the passage of spec_s1's check: overlapping notes, a key struck three times, a
    chord, a pedalled stretch), two with the soft pedal; the audio a draw of the true model at -54 dBFS, the model's numbers wrong."""
    T = 4 * SR
    on = np.round(np.array([0.10, 0.30, 0.50, 0.80, 1.10, 1.60, 1.60, 1.62, 2.40]) * SR).astype(np.int64)
    S0 = sm.Strikes([48, 55, 64, 64, 64, 60, 67, 72, 36], [70, 60, 80, 90, 75, 65, 65, 72, 50], on,
                    np.round(np.array([2.1, 1.9, 1.7, 1.4, 1.1, 1.0, 1.0, 0.98, 0.6]) * SR).astype(np.int64), [0, 0, 0, 0, 0, 0.8, 0.8, 0, 0])
    keys = sorted(set(S0.key.tolist()))
    h = F.path()
    from scipy.signal import oaconvolve
    P0 = sm.Params(keys, dev)
    y = oaconvolve(sm.render_gpu(P0, S0, T, np.random.default_rng(5), 0.0, dev), h)[:T]
    E = sl.Engine([sl.Look(n) for n in F.LOOKS], T, dev)
    sc = C.Scorer(E)
    A = sc.flat(E.audio(C.add_floor(y, -54.0, 6)))
    fl = sc.flat(E.floor(10 ** (-54 / 10)))
    wk = {li: sc.w[li] * torch.as_tensor(H1.kept(E, li) & sc.meta[li][3], device=dev) for li in A}
    P = sm.Params(keys, dev)
    for k in keys:
        n = len(P.lvl[k])
        s = torch.as_tensor((-1.0) ** np.arange(n), device=dev)
        P.lvl[k] = 2 * DB * s
        P.dec[k] = -math.log(1.1) * s
        P.att[k] = torch.full((sm.NB,), -0.3, dtype=torch.float64, device=dev)
    d = np.array([12, -30, 25, 0, 48, -20, 15, 33, -7], np.int64)
    if mu:
        P.mu = {1: H1.mean_part(55, 60)}
    cat = lambda v: torch.cat([v[li] for li in sorted(v)])
    return E, sc, S0, P, d, torch.as_tensor(h, device=dev), cat(A), cat(fl), cat(wk), cat


def cmd_b(a):
    dev = F.dev_()
    log = C.logger(LOG)
    E, sc, S0, P, d, h, A, fl, wk, cat = small_case(dev)
    log(f"== step h4, check B ({time.strftime('%Y-%m-%d %H:%M')}): the fast gradient on a small case: 9 strikes, 7 keys (36-72), 4 s through the path, two with the soft pedal, the "
        f"audio a draw at -54 dBFS, the model wrong on purpose (levels +-2 dB, decays 10 %, the start -2.6 dB, offsets up to 2 ms) ==")
    log("   expectation (written before the run): against finite differences of the fast loss within 1 % wherever the gradient is not tiny; against the reference (its "
        "finite differences, its own gradient on key 64) within 1-2 %, the approximations' own differences; time estimate 5 min")
    c = fa.Clip(E, P, S0, h)
    assert c.fused
    loss, g = fa.loss_grad(c, P, A, fl, wk, d)
    log(f"   the loss at the point: fast {float(loss):.3f}")

    def ref_level(Q, dd, **kw):
        S = sm.Strikes(S0.key, S0.vel, S0.on + dd, S0.end, S0.soft)
        return cat(sc.flat(sm.expected(E, Q, S, None, path=h, **kw)))

    def ref_loss(Q, dd):
        with torch.no_grad():
            Em = torch.where(wk > 0, ref_level(Q, dd) + fl, torch.ones_like(fl)).double()
            r = torch.where(wk > 0, A / Em, torch.ones_like(Em))
            return float((wk.double() * (r - torch.log(r) - 1)).sum())
    t0 = time.perf_counter()
    l0 = ref_loss(P, d)
    log(f"   the reference's loss there {l0:.3f} (one evaluation {time.perf_counter() - t0:.1f} s)")
    fast = lambda Q, dd: float(fa.loss_grad(c, Q, A, fl, wk, dd, grad=False)[0])
    i64 = c.bank.keys.index(64)
    p0 = {k: int(c.bank.p0[i]) for i, k in enumerate(c.bank.keys)}
    jobs = [("level", 64, 0), ("level", 48, 2), ("level", 36, 5), ("decay", 64, 0), ("decay", 48, 1), ("decay", 55, 3), ("start band", 64, 2), ("start band", 36, 0), ("start band", 72, 4),
            ("time", 0, None), ("time", 3, None), ("time", 8, None), ("time", 6, None)]
    rows = []
    for what, k, i in jobs:
        step = {"level": 0.05, "decay": 0.02, "start band": 0.05, "time": 1}[what]
        vals, steps = [], []
        for f in (fast, ref_loss):
            D = []
            for mult in (1, 2):                             # two steps, carried to a step of 0 (Richardson)
                v = []
                for s in (mult, -mult):
                    Q, dd = P.copy(), d.copy()
                    if what == "time":
                        dd[k] += s
                    else:
                        {"level": Q.lvl, "decay": Q.dec, "start band": Q.att}[what][k][i] += s * step
                    v.append(f(Q, dd))
                D.append((v[0] - v[1]) / (2 * mult * step))
            vals.append((4 * D[0] - D[1]) / 3)
            steps.append((D[0], D[1]))
        an = float(g["on"][k] if what == "time" else g["att"][c.bank.keys.index(k), i] if what == "start band" else g["lvl" if what == "level" else "dec"][p0[k] + i])
        rows.append((what, k, i, an, *vals))
        nm = f"strike {k} (key {S0.key[k]})" if what == "time" else f"key {k} {'band' if what == 'start band' else 'partial'} {i + 1}"
        log(f"      {what:10s} {nm:22s}: gradient {an:+.4f}; finite difference at step 0, fast loss {vals[0]:+.4f} ({100 * (an / vals[0] - 1):+.2f} %), reference loss {vals[1]:+.4f} "
            f"({100 * (an / vals[1] - 1):+.2f} %); the fast one at one and two steps {steps[0][0]:+.4f}, {steps[0][1]:+.4f}")
    # the reference's own gradient on key 64, the cells' d loss / d level from the reference's levels
    Em = torch.where(wk > 0, ref_level(P, d) + fl, torch.ones_like(fl))
    G = wk * (1 - torch.where(wk > 0, A / Em, torch.ones_like(Em))) / Em
    G = torch.where(wk > 0, G, torch.zeros_like(G)).detach()
    Q = P.copy()
    L = [Q.lvl[64].requires_grad_(True), Q.dec[64].requires_grad_(True), Q.att[64].requires_grad_(True)]
    ix = np.nonzero(S0.key == 64)[0]
    S = sm.Strikes(S0.key[ix], S0.vel[ix], (S0.on + d)[ix], S0.end[ix], S0.soft[ix])
    t0 = time.perf_counter()
    for part, onlys in (("start", [None]), ("modes", [{i} for i in range(len(L[0]))])):
        for only in onlys:
            (cat(sc.flat(sm.expected(E, Q, S, None, path=h, parts=(part,), only=only))) * G).sum().backward()
    torch.cuda.synchronize()
    log(f"   the reference's gradient on key 64 (3 strikes, one partial at a time): {time.perf_counter() - t0:.1f} s")
    q = slice(p0[64], p0[64] + len(L[0]))
    for nm, r, f in (("levels", L[0].grad, g["lvl"][q]), ("decays", L[1].grad, g["dec"][q]), ("start bands", L[2].grad, g["att"][i64])):
        e = f - r
        log(f"      {nm} ({len(r)}): |fast - reference| / |reference| {float(e.norm() / r.norm()):.4f}; the worst single one {float(e.abs().max() / r.abs().max()):.4f} of the largest; "
            f"reference {' '.join(f'{v:+.3g}' for v in r[:6].tolist())}; fast {' '.join(f'{v:+.3g}' for v in f[:6].tolist())}")
    # the kernels' gradient against the PyTorch code's own (autograd), everything at once
    with torch.no_grad():
        Ef = torch.where(wk > 0, fa.expected_flat(c, P, d) + fl, torch.ones_like(fl))
        Gf = torch.where(wk > 0, wk * (1 - A / Ef) / Ef, torch.zeros_like(Ef))
    for lab, mu in (("", False), (" with a repeatable part on strike 1", True)):
        Q = P.copy()
        if mu:
            Q.mu = {1: H1.mean_part(55, 60)}
        for dct in (Q.lvl, Q.dec, Q.att):
            for k in dct:
                dct[k] = dct[k].detach().clone().requires_grad_(True)
        cf = fa.Clip(E, Q, S0, h)
        ct = fa.Clip(E, Q, S0, h, fused=False, mem=60e6)
        from pianonn import spec_cuda
        b = spec_cuda.backward(cf, Q, cf.on0 + d, Gf)
        fa.backward_torch(ct, Q, Gf, d)
        for nm, dct, key in (("levels", Q.lvl, "lvl"), ("decays", Q.dec, "dec"), ("start bands", Q.att, "att")):
            r = torch.cat([dct[k].grad.reshape(-1) for k in cf.bank.keys])
            f = b[key].reshape(-1)
            log(f"   kernels against autograd through the PyTorch code{lab}, {nm} ({len(r)}, all keys): |difference| / |gradient| {float((f - r).norm() / r.norm()):.2e}")


def cmd_speed(a):
    dev = F.dev_()
    log = C.logger(LOG)
    import spec_h3 as H3
    log(f"== step h4, one gradient ({time.strftime('%Y-%m-%d %H:%M')}): the loss and its gradient in levels, decays, start bands, pitch and every strike's time; through the path, set B, "
        "alone on the GPU; the median of 7 after 2 warm-up calls; the reference's gradient 107.2 s on the passage (g1_time) ==")
    sync = torch.cuda.synchronize
    h = torch.as_tensor(F.path(), device=dev)
    jobs = [("the saved passage", None)] + [(f"fresh window {i}", H1.FRESH[i]) for i in (1, 2)] + [("a busy minute", (*H1.FRESH[1][:2], 60.0))]
    for name, w in jobs:
        if w is None:
            E, P, S0, d, _ = H3.passage(dev)
            dur = 20.0
        else:
            dur = w[2]
            S0 = sm.Strikes.from_midi(dict(np.load(os.path.join("data/pianoteq/steinway_d_dry_music/midi", w[0] + ".npz"))), w[1], w[1] + dur)
            P = sm.Params(sorted(set(S0.key.tolist())), dev)
            E = sl.Engine([sl.Look(n) for n in F.LOOKS], int(dur * SR), dev)
            d = F.moved(S0, np.random.default_rng(1))[1]
        c = fa.Clip(E, P, S0, h)
        assert c.fused
        sc = C.Scorer(E)
        cat = lambda v: torch.cat([v[li] for li in sorted(v)])
        fl = cat(sc.flat(E.floor(10 ** (-54 / 10))))
        wk = cat({li: sc.w[li] * torch.as_tensor(H1.kept(E, li) & sc.meta[li][3], device=dev) for li in sc.w})
        A = (fa.expected_flat(c, P, d) + fl) * torch.empty_like(fl).exponential_(generator=torch.Generator(dev).manual_seed(0))
        A = torch.where(wk > 0, A, torch.ones_like(A)).clamp(min=1e-30)
        del sc
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tp, tg = [], []
        for i in range(9):
            sync(); t = time.perf_counter(); fa.expected_flat(c, P, d); sync(); tp.append(time.perf_counter() - t)
            t = time.perf_counter(); l_, g = fa.loss_grad(c, P, A, fl, wk, d); sync(); tg.append(time.perf_counter() - t)
        mp, mg = (float(np.median(x[2:])) for x in (tp, tg))
        ref = f"; the reference 107.2 s: {107.2 / mg:.0f} times" if w is None else ""
        log(f"   {name}, {dur:.0f} s, {len(S0)} strikes: one gradient {mg:.3f} s ({min(tg[2:]):.3f}-{max(tg[2:]):.3f}), {mg * 60 / dur:.2f} s per minute of music{ref}; one prediction {mp:.3f} s; "
            f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    a = ap.parse_args()
    {"b": cmd_b, "speed": cmd_speed}[a.cmd](a)

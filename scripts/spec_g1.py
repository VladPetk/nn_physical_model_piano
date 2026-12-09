"""Step 1 of the speed task (2026-12-09, the reviewer's brief): where the time goes, without the blur.

The saved 20 s passage (runs/spec_loss/f1_testset/set.npz: 155 strikes, 18 keys), set B (quarter-tone + ERB + coarse,
the coarse look at its own windows since there is no smear), smear off, every filter (full) and near-only, with and
without rung D's path, with the frame margin of item 1 (the longest filter reach) and the one before it (the filters
near the key's partials). One expected-level evaluation is split by timing wrappers (each synchronises the GPU, so the
parts add up to the total within the wrappers' own cost): the columns (synth_cols), their FFT and the path, the band
filters per look (Engine.band), the adding into the global grid (add_frames less band), the start (_det less its
add_frames), the look's own smoothing and the sum's finish, the audio's side. Then one gradient of the IS loss on every
key's lvl, dec and att: autograd through one evaluation, and the two-pass form stage 2 used (spec_s2.Window.grad).

    python scripts/spec_g1.py
"""
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_f1 as F  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402

OUT = "runs/spec_loss/g1_time"
T_ = defaultdict(float)
N_ = defaultdict(int)
STACK = []


def sync():
    torch.cuda.synchronize()


def timed(name, fn, key=None):
    def w(*a, **k):
        sync()
        t0 = time.perf_counter()
        STACK.append(0.0)
        try:
            return fn(*a, **k)
        finally:
            sync()
            dt = time.perf_counter() - t0
            inner = STACK.pop()
            nm = key(a, k) if key else name
            T_[nm] += dt - inner                        # self time (the wrapped children subtracted)
            N_[nm] += 1
            if STACK:
                STACK[-1] += dt
    return w


def install():
    sm.synth_cols = timed("columns (synth_cols)", sm.synth_cols)
    sl.Engine.band = timed("band", sl.Engine.band, key=lambda a, k: f"band filters, {a[0].looks[a[3]].name}")
    sl.Engine.add_frames = timed("add into the grid", sl.Engine.add_frames)
    sl.Engine.finish = timed("finish (look smoothing, target hop)", sl.Engine.finish)
    sl.Engine.audio = timed("audio side", sl.Engine.audio)
    sm._det = timed("start (_det, own work)", sm._det)
    sm._modes_block = timed("modes block (FFT, path, scale, own work)", sm._modes_block)


def report(log, label, total):
    parts = sorted(T_.items(), key=lambda x: -x[1])
    log(f"      {label}: total {total:.2f} s; " + "; ".join(f"{k} {v:.2f} s ({100 * v / total:.0f} %, {N_[k]} calls)" for k, v in parts))
    T_.clear(); N_.clear()


def main():
    dev = F.dev_()
    os.makedirs(OUT, exist_ok=True)
    log = C.logger(os.path.join(OUT, "log.txt"))
    z = np.load("runs/spec_loss/f1_testset/set.npz")
    S0 = sm.Strikes(z["pass_key"], z["pass_vel"], z["pass_on"], z["pass_end"], z["pass_soft"])
    keys = sorted(set(S0.key.tolist()))
    looks = [sl.Look(n) for n in F.LOOKS]
    E = sl.Engine(looks, F.T_PASS, dev)
    sc = C.Scorer(E)
    h = torch.as_tensor(F.path(), device=dev)
    fl = sc.flat(E.floor(10 ** (-54 / 10)))
    log(f"== step 1, where the time goes without the blur ({time.strftime('%Y-%m-%d %H:%M')}): the saved passage (20 s, {len(S0)} strikes, "
        f"{len(keys)} keys), set B, smear off; alone on the GPU (checked); times after one warm-up call ==")
    log("   expectation (written before the run): without the smear one evaluation through the path costs about 10-20 s and without it a few s; "
        "most of it in the band filters of the quarter-tone look (the most filters, the longest frames), then the columns' synthesis; the path "
        "multiplies the frames' length (3 s more each) and so the cost, by about 3-5 times; the longest margin adds about 1.5 s to each frame, "
        "about 1.5-2 times; the gradient 3-10 times the forward")
    margin_long = sm.margin
    install()
    A = sc.flat(E.audio(z["pass_y"][0, 0].astype(np.float64)))
    T_.clear(); N_.clear()
    sync(); t0 = time.perf_counter()
    A = sc.flat(E.audio(z["pass_y"][0, 0].astype(np.float64)))
    sync(); report(log, "the audio's side, one 20 s clip", time.perf_counter() - t0)
    P = sm.Params(keys, dev)
    res = {}
    for mname, mfun in (("longest margin (item 1)", margin_long), ("near margin (before item 1)", sm.margin_near)):
        sm.margin = mfun
        for pname, path in (("no path", None), ("rung D's path (3 s)", h)):
            for full in (True, False):
                with torch.no_grad():
                    sm.expected(E, P, S0, None, path=path, full=full)        # warm-up (caches, kernels)
                T_.clear(); N_.clear()
                sync(); t0 = time.perf_counter()
                with torch.no_grad():
                    Em = sm.expected(E, P, S0, None, path=path, full=full)
                sync(); tt = time.perf_counter() - t0
                res[(mname, pname, full)] = tt
                report(log, f"forward, {mname}, {pname}, {'every filter' if full else 'near-only'}", tt)
                del Em
    sm.margin = margin_long
    log(f"   peak memory over the forwards {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    # gradients (longest margin, every filter)
    for pname, path in (("no path", None), ("rung D's path (3 s)", h)):
        for k in keys:
            for t in (P.lvl[k], P.dec[k], P.att[k]):
                t.requires_grad_(True); t.grad = None
        torch.cuda.reset_peak_memory_stats()
        T_.clear(); N_.clear()
        sync(); t0 = time.perf_counter()
        try:
            Em = sc.flat(sm.expected(E, P, S0, None, path=path, full=True))
            sync(); tf = time.perf_counter() - t0
            loss = sum((sc.w[li] * torch.where(sc.v[li], sl.is_div(A[li], Em[li] + fl[li]), torch.zeros_like(Em[li]))).sum() for li in Em)
            t1 = time.perf_counter()
            loss.backward()
            sync(); tb = time.perf_counter() - t1
            report(log, f"gradient by autograd in one pass, {pname}: forward with the graph {tf:.2f} s, backward {tb:.2f} s; peak memory "
                        f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB; the split of the forward", tf)
        except torch.cuda.OutOfMemoryError:
            log(f"      gradient by autograd in one pass, {pname}: out of memory (the 0.6 share of 24 GB) after {time.perf_counter() - t0:.1f} s")
            T_.clear(); N_.clear()
        for k in keys:
            for t in (P.lvl[k], P.dec[k], P.att[k]):
                t.grad = None
        torch.cuda.empty_cache()
    log("   per minute of music: multiply by 3 (this passage: 155 strikes in 20 s, 465 per minute; stage 2's timed window: 600 strikes in "
        "30 s, 1200 per minute)")



def grad_main():
    """The gradient, two-pass: the cells' d loss / d E once from one forward, then per key a forward with the graph of
    that key's strikes alone and its backward (Sum G E_key): (a) the key's strikes and partials at once, chunks of 16
    strikes; (b) as stage 2's Window.grad (chunks of 3 strikes, one partial at a time)."""
    dev = F.dev_()
    log = C.logger(os.path.join(OUT, "log.txt"))
    z = np.load("runs/spec_loss/f1_testset/set.npz")
    S0 = sm.Strikes(z["pass_key"], z["pass_vel"], z["pass_on"], z["pass_end"], z["pass_soft"])
    keys = sorted(set(S0.key.tolist()))
    looks = [sl.Look(n) for n in F.LOOKS]
    E = sl.Engine(looks, F.T_PASS, dev)
    sc = C.Scorer(E)
    h = torch.as_tensor(F.path(), device=dev)
    fl = sc.flat(E.floor(10 ** (-54 / 10)))
    A = sc.flat(E.audio(z["pass_y"][0, 0].astype(np.float64)))
    log(f"   the gradient, two-pass (the one-pass autograd ran out of memory): expectation (written before the run): the backward about 2-3 "
        f"times its forward; the whole gradient 5-10 times one forward")
    P = sm.Params(keys, dev)
    for pname, path in (("no path", None), ("rung D's path (3 s)", h)):
        for form, chunk, per_partial in (("whole key, chunks of 4 strikes", 4, False), ("stage 2's form (3 strikes, one partial at a time)", 3, True)):
          try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            sync(); t0 = time.perf_counter()
            with torch.no_grad():
                Em = sc.flat(sm.expected(E, P, S0, None, path=path, full=True))
            G = {li: torch.where(sc.v[li], sc.w[li] * (1.0 / (Em[li] + fl[li]) - A[li] / (Em[li] + fl[li]) ** 2), torch.zeros_like(Em[li])) for li in Em}
            sync(); t_first = time.perf_counter() - t0
            tf = tb = 0.0
            for k in keys:
                for t in (P.lvl[k], P.dec[k], P.att[k]):
                    t.requires_grad_(True); t.grad = None
                ix = np.nonzero(S0.key == k)[0]
                kd = sm.key_data(k)
                for c0 in range(0, len(ix), chunk):
                    sub = ix[c0:c0 + chunk]
                    Ss = sm.Strikes(S0.key[sub], S0.vel[sub], S0.on[sub], S0.end[sub], S0.soft[sub])
                    jobs = [("start", None)] + ([("modes", {ci}) for ci in range(len(kd.clusters))] if per_partial else [("modes", None)])
                    for part, only in jobs:
                        sync(); t1 = time.perf_counter()
                        lv = sm.expected(E, P, Ss, None, path=path, full=True, parts=(part,), only=only, keys=[k])
                        tot = sum((G[li] * sl.Engine.flat(v)).sum() for li, v in lv.items())
                        sync(); t2 = time.perf_counter()
                        if tot.requires_grad:
                            tot.backward()
                        sync(); t3 = time.perf_counter()
                        tf += t2 - t1; tb += t3 - t2
                for t in (P.lvl[k], P.dec[k], P.att[k]):
                    t.requires_grad_(False)
            T_.clear(); N_.clear()
            log(f"      gradient, {pname}, {form}: total {t_first + tf + tb:.1f} s = the first forward and d loss / d E {t_first:.1f} s + "
                f"the keys' forwards with the graph {tf:.1f} s + their backwards {tb:.1f} s; peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
          except torch.cuda.OutOfMemoryError:
            log(f"      gradient, {pname}, {form}: out of memory (0.6 of 24 GB)")
            for k in keys:
                for t in (P.lvl[k], P.dec[k], P.att[k]):
                    t.requires_grad_(False); t.grad = None


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "grad":
    grad_main()
    sys.exit(0)


if __name__ == "__main__":
    main()

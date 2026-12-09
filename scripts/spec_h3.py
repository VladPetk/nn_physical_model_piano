"""The fast loss's speed (pianonn/spec_fast.py): where one prediction's time goes.

    python scripts/spec_h3.py profile      # runs/spec_loss/h3_speed/
"""
import argparse
import collections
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

LOG = "runs/spec_loss/h3_speed/log.txt"


def passage(dev):
    z = np.load(os.path.join(F.OUT, "set.npz"))
    S0 = sm.Strikes(z["pass_key"], z["pass_vel"], z["pass_on"], z["pass_end"], z["pass_soft"])
    P = sm.Params(sorted(set(S0.key.tolist())), dev)
    E = sl.Engine([sl.Look(n) for n in F.LOOKS], F.T_PASS, dev)
    return E, P, S0, z["pass_delta"][0].astype(np.int64), torch.as_tensor(F.path(), device=dev)


def counts(c):
    """Bins and cells one prediction computes: per part, (inverse transforms, bins gathered, cells out, spectra's mode-bins)."""
    out = collections.OrderedDict()
    for x in c.chunks:
        v = out.setdefault({"full": "narrow filters, whole frame", "early": "wide filters, first 120 ms", "late": "wide filters, later"}[x.mode], np.zeros(6))
        v += [0, 0, 0, len(x.s_np) * x.R * x.NB * fa.KM, 1, len(x.groups)]
        for g in x.groups:
            v[:3] += [len(g.row), len(g.row) * g.S, len(g.row) * g.L]
    return out


def cmd_profile(a):
    dev = F.dev_()
    log = C.logger(LOG)
    E, P, S0, d, h = passage(dev)
    log(f"== step h3, speed: where one prediction's time goes ({time.strftime('%Y-%m-%d %H:%M')}), the saved passage through the path (20 s, {len(S0)} strikes); alone on the GPU ==")
    log("   expectation (written before the run): the bins within 2-3 times the design's 0.8 billion per minute; the rate far under the timed 6-7 billion per second, "
        "because most of the time is in many small GPU calls from Python loops; time estimate 1 min")
    for name, kw in (("as it stands", {}), ("band 600 Hz, limit 8 sd (the design's)", dict(WHALF=600.0, DFAR=8.0)), ("band 1200 Hz, limit 8 sd", dict(DFAR=8.0)), ("band 600 Hz, limit 16 sd", dict(WHALF=600.0))):
        keep = {k: getattr(fa, k) for k in kw}
        for k, v in kw.items():
            setattr(fa, k, v)
        c = fa.Clip(E, P, S0, h, fused=False)
        n = counts(c)
        tot = sum(n.values())
        log(f"   bins, {name}: {tot[1] / 1e9 * 3:.2f} billion gathered per minute of music, {tot[2] / 1e9 * 3:.2f} billion cells out, {tot[3] / 1e9 * 3:.2f} billion mode-column-bins in the spectra; by part (bins per minute): "
            + ", ".join(f"{k} {v[1] / 1e9 * 3:.2f}" for k, v in n.items()))
        for k, v in keep.items():
            setattr(fa, k, v)
    c = fa.Clip(E, P, S0, h, fused=False)
    sync = torch.cuda.synchronize
    run = lambda: fa.expected_flat(c, P, d)
    run(); sync()
    t = time.perf_counter(); run(); sync(); tot = time.perf_counter() - t
    n = counts(c)
    s = sum(n.values())
    log(f"   one prediction {tot:.3f} s: {s[1] / tot / 1e9:.2f} billion bins per second (the inner step alone was timed at 5.9-7.0); {int(s[4])} batches, {int(s[5])} filter groups in them")
    # parts, each ended by a synchronisation
    T = collections.Counter()
    keep = {k: getattr(fa, k) for k in ("_near", "_pulses", "_starts", "_edges")}

    def timed(k, f):
        def w(clip, x, *r):
            sync(); t = time.perf_counter(); f(clip, x, *r); sync()
            T[k if k != "_near" else "_near " + x.mode] += time.perf_counter() - t
        return w
    for k, f in keep.items():
        setattr(fa, k, timed(k, f))
    run()
    for k, f in keep.items():
        setattr(fa, k, f)
    log("   by part (s, with a synchronisation after each batch): " + ", ".join(f"{k} {v:.3f}" for k, v in T.most_common()))
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
        run(); sync()
    ev = [e for e in pr.key_averages()]
    gpu = sum(e.self_device_time_total for e in ev) / 1e6
    calls = sum(e.count for e in ev if e.key.startswith("aten::") and e.self_device_time_total > 0)
    log(f"   the profiler: the GPU busy {gpu:.3f} s; about {calls} GPU operations; by operation (GPU s, calls): " + ", ".join(
        f"{e.key} {e.self_device_time_total / 1e6:.3f} ({e.count})" for e in sorted(ev, key=lambda e: -e.self_device_time_total)[:14]))
    log("   on the Python side (own CPU s, calls): " + ", ".join(
        f"{e.key} {e.self_cpu_time_total / 1e6:.3f} ({e.count})" for e in sorted(ev, key=lambda e: -e.self_cpu_time_total)[:8]))


def cmd_speed(a):
    """One prediction alone on the GPU: the passage, the fresh windows of spec_h1, a busy minute."""
    import spec_h1 as H1
    dev = F.dev_()
    log = C.logger(LOG)
    log(f"== step h3, one prediction after the restructure ({time.strftime('%Y-%m-%d %H:%M')}); through the path, set B, alone on the GPU; the median of 9 after 2 warm-up calls; the reference's times from h2_passage ==")
    f1 = H1.FRESH[1]
    jobs = [("the saved passage", None, 14.9), ("fresh window 1", f1, 42.5), ("fresh window 2", H1.FRESH[2], None), ("a busy minute (the first window's piece, the same start)", (f1[0], f1[1], 60.0), None)]
    sync = torch.cuda.synchronize
    for name, w, ref in jobs:
        if w is None:
            E, P, S0, d, h = passage(dev)
            dur = 20.0
        else:
            dur = w[2]
            S0 = sm.Strikes.from_midi(dict(np.load(os.path.join("data/pianoteq/steinway_d_dry_music/midi", w[0] + ".npz"))), w[1], w[1] + dur)
            P = sm.Params(sorted(set(S0.key.tolist())), dev)
            E = sl.Engine([sl.Look(n) for n in F.LOOKS], int(dur * SR), dev)
            d, h = F.moved(S0, np.random.default_rng(1))[1], torch.as_tensor(F.path(), device=dev)
        for lab, p_ in (("through the path", h), ("without it", None)):
            t = time.perf_counter(); c = fa.Clip(E, P, S0, p_); sync(); tb = time.perf_counter() - t
            assert c.fused, 'the kernels are not in use'
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for i in range(11):
                sync(); t = time.perf_counter(); fa.expected_flat(c, P, d); sync(); ts.append(time.perf_counter() - t)
            m = float(np.median(ts[2:]))
            modes = int(c.bank.K[c.sp_p].sum())
            r = f"; the reference {ref:.1f} s: {ref / m:.0f} times" if ref and p_ is not None else ""
            log(f"   {name}, {dur:.0f} s, {len(S0)} strikes, {modes / len(S0):.0f} modes each, {lab}: {m:.3f} s ({min(ts[2:]):.3f}-{max(ts[2:]):.3f}), {m * 60 / dur:.2f} s per minute of music{r}; "
                f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB; the clip prepared once in {tb:.2f} s")
            del c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    a = ap.parse_args()
    {"profile": cmd_profile, "speed": cmd_speed}[a.cmd](a)

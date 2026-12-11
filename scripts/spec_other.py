"""The loudness loss on a piano the bank does not hold (2026-12-10): the Steinway's bank (runs/spec_notes/scaffold74e) fitted to single notes of Pianoteq's
U4 upright (data/pianoteq/u4_dry, scripts/pianoteq_notes.py; its own bank, the ceiling: runs/spec_notes/u4/scaffold). runs/spec_notes/u4/.

    python scripts/spec_other.py fit RUN --keys 28,36        # takes 0, 1 of ten velocities and velocity 40's releases
    python scripts/spec_other.py score RUN                   # the unseen take 2, velocities 50 and 90, velocity 90's releases: floor, fit, ceiling
    python scripts/spec_other.py numbers RUN                 # the fitted numbers against the U4's own bank's
    python scripts/spec_other.py listen RUN

The order: a tuning and a stretch per key by a scan of the quarter-tone look's loss; a descent on that look with every partial's tuning free; the full loss
with the tuning held. The cells whose window is shorter than two periods of the pitch are left out from 40 ms on (the reviewer's decision, u4/log.txt).
Fitted: levels, decays, tuning, the start's bands, the damper's strength, the strikes' times. The Steinway's still: every partial's beating, the start's waveform, the
time from the hammer to the modes, the damper's course, the release's sound.
"""
import argparse
import json
import os
import time

os.environ["PIANONN_TAKES"] = "data/pianoteq/u4_dry"
import numpy as np
import torch

import spec_fit as F
import spec_notes as N
from spec_fit import DB, NV
from spec_notes import C, SR, fa, sm

torch.cuda.is_available()                                                       # before grown_step2, which hides the GPU from what starts after it
import grown_step2 as s2

KEYS = (28, 36, 45, 53, 60, 68, 76, 87)
OWN, BASE, OUT = "runs/spec_notes/u4/scaffold", "runs/spec_notes/scaffold74e", "runs/spec_notes/u4/"
ROOTS = {OWN: "data/pianoteq/u4_dry"}
HV = [i for i in range(NV) if i not in F.FI]
_set = sm.set_scaffold


def set_scaffold(p):
    """The scaffold and the takes it was made of (a key's starts are read from them)."""
    s2.ROOT = ROOTS.get(p, "data/pianoteq/steinway_d_dry")
    _set(p)


sm.set_scaffold = set_scaffold
_AUD = {}


def takes(k, floor=-74.0, seed=0):
    """[3, NV SEG] the U4's takes at their own common time."""
    if k not in _AUD:
        was = sm.SCAFFOLD
        set_scaffold(OWN)
        out = np.zeros((3, NV * F.SEG))
        for vi, v in enumerate(N.VELS):
            for t, y in enumerate(N.main_takes(k, v)):
                out[t, vi * F.SEG:(vi + 1) * F.SEG] = y + N.noise(F.SEG, floor, [k, v, t, 74])
        _AUD[k] = out
        set_scaffold(was)
    return _AUD[k]


F.takes_long = takes


def key_fit(g, k, scaffold, log=lambda s: None):
    takes(k)                                                                    # first: it changes the scaffold, which forgets the keys
    set_scaffold(scaffold)
    f = F.KeyFit(g, k, -74.0, log)
    f.At, f.pw = f.A, 300.0
    f.short = torch.as_tensor(F.short_cells(g.S, k) & (g.rg >= 2), device=g.dev)
    f.w = g.w_upto * ~f.short
    return f


def numbers_of(k, f):
    """[ncl] every partial's place in the Steinway's series of partials, a real number (lines between partials lie between), and its B."""
    m = json.load(open("runs/pianoteq/measure/mined.json"))["per_key"][str(k)]
    B = m["B"] or 3.88e-3                                                       # key 87: fitted to the bank's partials (u4/log.txt)
    n = np.arange(0, 140)
    h = 440.0 * 2 ** ((k - 69) / 12 + m["cents"] / 1200) * n * np.sqrt((1 + B * n * n) / (1 + B))
    fc = np.array([f.kd.f[f.kd.cl == c].mean() for c in f.kd.clusters])
    return np.interp(fc, h, n), B


def scan(f, log, most=4, iters=20):
    """The key's tuning (cents) and stretch (times the Steinway's B) by the quarter-tone look's loss on the seen takes. With the levels still the Steinway's the loss has several
    valleys of nearly one depth (fit1, key 36): from each valley's floor a short descent with the levels, decays, start and tuning free, and the lowest loss after it
    decides. Leaves f.x at that descent's start: (tun [ncl], cents, stretch)."""
    n, B = numbers_of(f.k, f)
    tun = lambda c, r: c + 600 * np.log2((1 + r * B * n * n) / (1 + r * B) * (1 + B) / (1 + B * n * n))
    w, pw, f.pw, t0 = f.w, f.pw, 0.0, time.perf_counter()
    f.w = w * (torch.as_tensor(f.g.S.li, device=f.g.dev) == 0)
    T = {}

    def at(c, r):
        q = (round(c, 3), round(float(np.log(r)), 4))
        if q not in T:
            x = dict(f.x)
            x["tun"] = torch.as_tensor(tun(c, r), device=f.g.dev)
            T[q] = f.evaluate(x, False)[0]
        return T[q]
    cs, rs = np.arange(-12.0, 13.0, 3.0), np.geomspace(0.4, 4.0, 19)
    L = np.array([[at(c, r) for r in rs] for c in cs])
    P = np.pad(L, 1, constant_values=np.inf)
    low = [(L[i, j], cs[i], rs[j]) for i in range(len(cs)) for j in range(len(rs)) if L[i, j] <= P[i:i + 3, j:j + 3].min()]
    # along the valley's floor (the best tuning at each stretch) too: the plane's valleys run slanted between the grid's points
    ft = [(L[:, j].min(), cs[L[:, j].argmin()], rs[j]) for j in range(len(rs))]
    low += [q for j, q in enumerate(ft) if q[0] <= min(ft[max(j - 1, 0)][0], ft[min(j + 1, len(ft) - 1)][0])]
    # and the same floor a third and a half off the best on either side, so that no far valley goes untried
    b = min(low)
    low += [min(ft, key=lambda q: abs(np.log(q[2] / b[2] / m))) for m in (0.7, 1.4)]
    starts = []
    for q in sorted(set(low)):
        if all(abs(np.log(q[2] / z[2])) > 0.15 or abs(q[1] - z[1]) > 4 for z in starts) and len(starts) < most:
            starts.append(q)
    f.pw, x0, res = pw, {q: v.clone() for q, v in f.x.items()}, []
    f.w = w
    for l, c, r in starts:
        f.x = {q: v.clone() for q, v in x0.items()}
        f.x["tun"] = torch.as_tensor(tun(c, r), device=f.g.dev)
        f.mid["tun"] = f.x["tun"].clone()
        h = f.tune(iters)
        y = f.x["tun"].cpu().numpy()
        G = [(u, v) for u in np.arange(c - 8, c + 8.1, 0.5) for v in r * np.geomspace(0.7, 1.43, 37)]           # the two numbers the moved partials lie by, loud ones first
        e = np.sqrt(np.maximum(np.asarray(f.energy).reshape(-1, f.ncl).mean(0), 1e-30)) if np.size(f.energy) % f.ncl == 0 else np.ones(f.ncl)
        u, v = min(G, key=lambda z: np.sum(e * np.minimum(np.abs(y - tun(*z)), 10.0)))
        res.append((min(h), c, r, u, v, f.x))
    m0, more = min(q[0] for q in res), ""
    near = [m for m, q in enumerate(res) if q[0] <= 1.005 * m0]
    if len(near) > 1:                                                           # too close to call after so short a descent (key 28, scan2): carried on
        for m in near:
            f.x = res[m][5]
            f.mid["tun"] = torch.as_tensor(tun(*res[m][1:3]), device=f.g.dev)
            res[m] = (min(f.tune(40)),) + res[m][1:]
        more = "; carried on: " + ", ".join(f"x{res[m][4]:.2f} {res[m][0] / 1e3:.1f}" for m in near)
    i = min(near, key=lambda m: res[m][0])
    c, r = res[i][3:5]
    f.x = x0
    log(f"   key {f.k}: the scan: {len(T)} evaluations, then {len(res)} descents, {time.perf_counter() - t0:.0f} s; from (cents, stretch) to, loss in thousands: " + "; ".join(
        f"({q[1]:+.0f}, x{q[2]:.2f}) {starts[m][0] / 1e3:.0f} -> ({q[3]:+.1f}, x{q[4]:.2f}) {q[0] / 1e3:.1f}" for m, q in enumerate(res)) + more + f"; taken: tuning {c:+.1f}, stretch x{r:.2f}")
    return tun(c, r), c, r


def tracker(k):
    """The same two numbers as the partial tracker reads them from the seen notes and the Steinway's (scripts/pianoteq_measure.py); nothing in the fit uses them."""
    u, d = (json.load(open(p))["per_key"][str(k)] for p in (OUT + "mined_seen.json", "runs/pianoteq/measure/mined.json"))
    return u["cents"] - d["cents"], u["B"] / d["B"] if u["B"] and d["B"] else float("nan")


def cmd_fit(a):
    g = F.Grid(N.dev_())
    out = OUT + a.run + "/"
    os.makedirs(out, exist_ok=True)
    log = C.logger(out + "log.txt")
    log(f"== {a.run} ({F.now()}): keys {a.keys}; {a.note} ==" + (f"\n   expectation (written before the run): {a.expect}" if a.expect else ""))
    Z = np.load(OUT + "floor.npz")
    for k in [int(x) for x in a.keys.split(",")]:
        t0 = time.perf_counter()
        f = key_fit(g, k, BASE, log)
        f.delta, f.d0 = Z[f"delta_{k}"].copy(), Z[f"delta_{k}"].copy()
        f.sd = dict(lvl=12 * DB, dec=0.7)                                      # a foreign piano's partials: wider than between a bank and its own takes (a decision)
        c = float(Z["volume"])
        f.x["lvl"], f.x["att"] = torch.full_like(f.x["lvl"], c), torch.full_like(f.x["att"], c / 2)
        f.mid = dict(lvl=c, att=c / 2)
        notes = f.At[:2]
        f.outside(notes, False, ())
        st = json.loads(a.start).get(str(k))
        if st:                                                                  # this key's scan of an earlier run
            n, B = numbers_of(k, f)
            (c_, r_), tun = st, st[0] + 600 * np.log2((1 + st[1] * B * n * n) / (1 + st[1] * B) * (1 + B) / (1 + B * n * n))
            log(f"   key {k}: from {a.start_from}: tuning {c_:+.1f} cents, stretch x{r_:.2f}")
        else:
            tun, c_, r_ = scan(f, log)
        log("      the tracker reads, from the same notes: tuning %+.1f cents, stretch x%.2f" % tracker(k))
        if a.scan_only:
            np.savez(out + f"scan{k}.npz", scan=[c_, r_])
            del f
            sm._KEYS.clear()
            torch.cuda.empty_cache()
            continue
        f.x["tun"] = torch.as_tensor(tun, device=g.dev)
        f.mid["tun"] = f.x["tun"].clone()

        def correct():
            f.wb = f.excess(f.c, f.params())
            f.A = notes / f.wb[None]
        correct()
        t1 = time.perf_counter()
        h = f.tune()
        log(f"      the quarter-tone descent: the loss to {min(h) / 1e3:.1f} thousand; {f.neval} evaluations in all, {time.perf_counter() - t1:.0f} s; the tuning moved by at most {float((f.x['tun'] - f.mid['tun']).abs().max()):.1f} cents, median {float((f.x['tun'] - f.mid['tun']).abs().median()):.2f}")
        correct()
        f.free_tune, f.after, f.foreign, f.neval = False, True, True, 0
        f.fit(tmax=a.tmax)
        F.describe(f, log)
        np.savez(out + f"key{k}.npz", delta=f.delta, scan=[c_, r_], energy=f.energy, hist=f.evaluate(f.x, False)[0], **{q: v.detach().cpu().numpy() for q, v in f.x.items()})
        log(f"      ({time.perf_counter() - t0:.0f} s in all)")
        del f
        sm._KEYS.clear()
        torch.cuda.empty_cache()


def form(f, name, notes, w0):
    """The fit f made ready for a version: A the left-out cells back through longer windows (F.Longer); B the partials' shape free, the cells left out; C both; "0" as
    fit2. notes [n, ntot]: the raw levels to fit, w0: the weights of every cell."""
    f.long = f.rlong = None
    if hasattr(f, "rc"):
        del f.rc
    f.free_tune, f.free_shape, f.after, f.foreign = False, name in "BC", True, True
    if name in "AC":
        f.long = F.Longer(f.g.S, f.k, f.g.rg >= 2)
        tl = f.g.S.t * SR - f.g.seg * F.SEG
        in2 = torch.as_tensor((tl - f.long.win2 * SR >= 0.020 * SR) & (tl + f.long.win2 * SR <= F.SEG - 0.020 * SR), device=f.g.dev)
        f.w = torch.where(f.long.take, f.long.weights(w0) * in2, w0)
        notes = f.long(notes)
    else:
        f.w = w0 * ~f.short
    f.wb = f.excess(f.c, f.params())
    f.A, f.nd, f.neval = notes / f.wb[None], len(notes), 0


def ready(g, k, notes=None):
    """A key with the Steinway's bank, fit2's tuning and stretch put on, ready for its quarter-tone descent (the start the versions share)."""
    Z, z = np.load(OUT + "floor.npz"), np.load(OUT + f"fit2/key{k}.npz")["scan"]
    f = key_fit(g, k, BASE)
    f.delta, f.d0 = Z[f"delta_{k}"].copy(), Z[f"delta_{k}"].copy()
    f.sd = dict(lvl=12 * DB, dec=0.7)
    c = float(Z["volume"])
    f.x["lvl"], f.x["att"] = torch.full_like(f.x["lvl"], c), torch.full_like(f.x["att"], c / 2)
    n, B = numbers_of(k, f)
    f.x["tun"] = torch.as_tensor(z[0] + 600 * np.log2((1 + z[1] * B * n * n) / (1 + z[1] * B) * (1 + B) / (1 + B * n * n)), device=g.dev)
    f.mid = dict(lvl=c, att=c / 2, tun=f.x["tun"].clone())
    notes = f.At[:2] if notes is None else notes
    f.outside(notes, False, ())
    f.wb = f.excess(f.c, f.params())
    f.A = notes / f.wb[None]
    f.tune()
    return f, notes, g.w_upto


def cmd_mend(a):
    """The versions of form() on the keys given, each from the same start; run a.run + the version's name."""
    g = F.Grid(N.dev_())
    logs = {}
    for v in a.forms:
        os.makedirs(OUT + a.run + v, exist_ok=True)
        logs[v] = C.logger(OUT + a.run + v + "/log.txt")
        logs[v](f"== {a.run}{v} ({F.now()}): keys {a.keys}; {form.__doc__.split(chr(10))[0]}... this is {v}; {a.note} ==" + (f"\n   expectation (written before the run): {json.loads(a.expect)[v]}" if a.expect else ""))
    for k in [int(x) for x in a.keys.split(",")]:
        t0 = time.perf_counter()
        f, notes, w0 = ready(g, k)
        x0, d0, t1 = {q: u.clone() for q, u in f.x.items()}, f.delta.copy(), time.perf_counter() - t0
        for v in a.forms:
            t0, log = time.perf_counter(), logs[v]
            f.x, f.delta, f.log = {q: u.clone() for q, u in x0.items()}, d0.copy(), log
            form(f, v, notes, w0)
            f.tol, f.tol_strikes, f.tol_by = a.tol or None, not a.tol_bare, a.tol_by
            f.pw, f.learn, f._kept0 = a.pw, a.learn, (None, None)
            if a.raw:                                                            # without the correction for notes outside the prediction
                f.wb, f.A = None, notes if f.long is None else f.long(notes)
            if a.after:                                                          # no fit: that run's numbers, the repeating error learnt on what they leave
                z = np.load(OUT + f"{a.after}/key{k}.npz")
                f.x, f.delta = {q: torch.as_tensor(z[q], device=g.dev) for q in f.x}, z["delta"]
            else:
                f.fit(tmax=a.tmax)
            F.describe(f, log)
            s = f.x["shp"].cpu().numpy()
            big = f.energy >= 0.01
            log(f"      shape numbers (one unit: a mode ten times slower gains 20 dB): 1 %+ partials " + " ".join(f"{u:+.2f}" for u in s[big]) + f"; the others 10-90 % {np.quantile(s[~big], 0.1):+.2f}..{np.quantile(s[~big], 0.9):+.2f}")
            rep = {}
            if a.learn:
                f.tolerate()
                log(f"      the repeating error: " + ", ".join(f"{q} {u:.2f}" for q, u in f._tol.numbers.items()) + f" (sc, sv, sr in nepers; one is {1 / DB:.2f} dB); a strike's say {100 * f._tol.say:.0f} %, on the partials' numbers {100 * f.kept:.2f} %")
                rep = {q: u.cpu().numpy() for q, u in zip(("rep", "repshare"), f.places())}
            np.savez(OUT + a.run + v + f"/key{k}.npz", **rep, delta=f.delta, scan=np.load(OUT + f"fit2/key{k}.npz")["scan"], energy=f.energy, **{q: u.detach().cpu().numpy() for q, u in f.x.items()})
            log(f"      ({t1:.0f} s the shared start, {time.perf_counter() - t0:.0f} s this fit)")
        del f
        sm._KEYS.clear()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("run")
    ap.add_argument("--keys", default=",".join(map(str, KEYS)))
    ap.add_argument("--tmax", type=float, default=120.0)
    ap.add_argument("--scan-only", action="store_true")
    ap.add_argument("--forms", default="ABC")
    ap.add_argument("--tol", default="", help="mean or sums: the loss with the model's own error in it (spec_loss.Tolerant)")
    ap.add_argument("--tol_by", default="key", choices=("key", "filter"), help="the model's own error: one a key, or one a filter")
    ap.add_argument("--learn", action="store_true", help="with --tol: the part of the model's error that repeats learnt (spec_loss.Repeating)")
    ap.add_argument("--after", default="", help="with --learn: no fit, the repeating error learnt on the end of this run")
    ap.add_argument("--tol_bare", action="store_true", help="without the strikes' own scatter in it")
    ap.add_argument("--pw", type=float, default=300.0, help="what the priors are multiplied by (KeyFit.pw)")
    ap.add_argument("--raw", action="store_true", help="without KeyFit.excess")
    ap.add_argument("--start", default="{}")
    ap.add_argument("--start-from", default="scan2")
    ap.add_argument("--note", default="")
    ap.add_argument("--expect", default="")
    a = ap.parse_args()
    if a.cmd in ("fit", "mend"):
        dict(fit=cmd_fit, mend=cmd_mend)[a.cmd](a)
    else:
        import spec_other_read as R
        dict(score=R.cmd_score, numbers=R.cmd_numbers, listen=R.cmd_listen)[a.cmd](a)

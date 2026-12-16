"""The one evaluator of expected cell levels for music (pianonn/spec_eval.py): its content, the slow reference, the checks and the profile.
runs/spec_eval/proto/log.txt. Nothing here trains.

    python scripts/spec_eval_proto.py pick          # the six windows (two little pedal, two much, one dense and loud, one low)
    python scripts/spec_eval_proto.py count         # stage 1: the work counted on the six windows
    python scripts/spec_eval_proto.py refcheck      # stage 2: the reference on known answers, its scatter
    python scripts/spec_eval_proto.py ref           # stage 2: the reference of the six windows, to files (scratch)
    python scripts/spec_eval_proto.py compare       # stage 3/5: the evaluator against the reference, the marks
    python scripts/spec_eval_proto.py profile       # stage 4/5: time and memory by stage

The content (a decision; the brief: "for content use the present model"): the strikes of real 30 s windows of Pianoteq's Steinway music as
scripts/spec_judge.py builds them (the damper following the pedal, every strike of the last 120 s, scaffold74f, M.kd_'s members), each strike made
into generic partials:
  * one set of complex amplitudes per strike, the members' weighted mean (spec_model.Repeat.refs); the start and the release sounds are left out;
  * modes as the bank has them (frequency, decay), the strike's onset at the modes' time (Repeat.times);
  * one gain curve per partial: at the onset knots ONSET_MS, a rise from -60 dB at 0 to 0 dB at 1 ms along the present model's raised cosine,
    then 0 dB with a planted scatter (PLANT_DB in dB, PLANT_RAD in turn, a seed per window) to exercise gain changes inside filters' windows;
    after a damper's landing the damper's law of today's switch (spec_model.Damper.curve at the strike's hold, dose() with the pedal's turns),
    in dB and turn at its knots, plus the partial's own decay given back while the damper lies on (the present model stops a mode's own decay
    there; a shared gain cannot do that per mode: it gives back the partial's mean rate, weighted by the modes' power at the landing), the sum
    kept from rising (a running minimum over the law's knots);
  * a strike is left out when the present model's life (90 dB down) ends before the window.
The surfaces: the floor (white, -74 dBFS, as the music judge has it) and one planted surface (octave bands x 50 ms knots, PLANT_SURF).
"""
import argparse
import gc
import math
import os
import sys
import time

os.environ.setdefault("PIANONN_TAKES", "data/pianoteq/steinway_d_dry")
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_judge as J  # noqa: E402
import spec_music as M  # noqa: E402
import spec_notes as N  # noqa: E402
from pianonn import spec_eval as ev, spec_loss as sl, spec_model as sm  # noqa: E402

SR = sm.SR
OUT = "runs/spec_eval/proto/"
SCR = "scratch/spec_eval/"
ONSET_MS = (0.0, 1 / 3, 2 / 3, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 512.0)
PLANT_DB, PLANT_RAD = 1.0, 0.2
FLOOR = M.FLOOR
tic = time.perf_counter


def now():
    return time.strftime("%Y-%m-%d %H:%M")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return tic()


# ---------------------------------------------------------------- the windows

def candidates():
    """The ten test windows and the twenty training ones (spec_judge's rules)."""
    return [(p, float(t)) for p, t, _ in M.windows()] + [(p, float(t)) for p, t in J.training()]


def window_stats(pid, t0):
    z = np.load(M.M1 + f"midi/{pid}.npz")
    n = np.asarray(z["notes"], float)
    m = (n[:, 1] >= t0) & (n[:, 1] < t0 + M.DUR)
    st, sv = np.asarray(z["sustain_t"], float), np.asarray(z["sustain_v"], float)
    tt = t0 + np.arange(0, M.DUR, 0.01)
    j = np.searchsorted(st, tt, side="right") - 1
    ped = np.where(j >= 0, sv[np.maximum(j, 0)], 0.0) if len(st) else np.zeros(len(tt))
    return dict(n=int(m.sum()), pedal=float(np.mean(ped >= 64)), vel=float(n[m, 3].mean()), key=float(n[m, 0].mean()),
                loud=float(np.sum((n[m, 3] / 127.0) ** 2)))


def pick():
    """Six windows: the two with the least time with the sustain pedal down, the two with the most, the densest and loudest (the sum of
    (velocity / 127)^2 over its strikes), the one lowest in pitch (the mean key) of those left."""
    c = [(p, t, window_stats(p, t)) for p, t in candidates()]
    left = list(range(len(c)))
    out = []
    for name, key in (("little pedal", lambda i: c[i][2]["pedal"]), ("little pedal", lambda i: c[i][2]["pedal"]),
                      ("much pedal", lambda i: -c[i][2]["pedal"]), ("much pedal", lambda i: -c[i][2]["pedal"]),
                      ("dense and loud", lambda i: -c[i][2]["loud"]), ("low bass", lambda i: c[i][2]["key"])):
        i = min(left, key=key)
        left.remove(i)
        out.append((name, c[i][0], c[i][1], c[i][2]))
    return out


SIX = None


def six():
    global SIX
    if SIX is None:
        SIX = pick()
    return SIX


# ---------------------------------------------------------------- the content

def setup_model():
    sm.set_scaffold(J.SCAFFOLD)


def _gain_curve(kd, ci, rbar, er, again, hold, rng):
    """(knot times s after the onset, dB, turn rad) of partial ci of a strike: the onset's knots, then the damper's (see the module's doc)."""
    t_on = np.array(ONSET_MS) / 1e3
    x = np.clip(np.array(ONSET_MS) / 1.0, 0, 1)
    rc = 0.5 * (1 - np.cos(np.pi * x))
    db_on = np.where(t_on <= 0, -60.0, 20 * np.log10(np.maximum(rc, 1e-3)))
    rad_on = np.zeros(len(t_on))
    late = t_on >= 2e-3
    db_on[late] += PLANT_DB * rng.standard_normal(int(late.sum()))
    rad_on[late] += PLANT_RAD * rng.standard_normal(int(late.sum()))
    law = kd.damper.law if kd.damper is not None else None
    if law is None or er >= 1 << 30:
        return t_on, db_on, rad_on
    two = kd.damper.curve(hold)[ci] if kd.damper.lh is not None else None
    if two is None:                                                              # the first form (no turn): the mean of the two laws by the hold
        two = sum(q * kd.damper.law[h, ci] for h, q in kd.damper.parts(er)).astype(complex)
    kn = kd.damper.knots / SR                                                    # s of the damper's time
    lawdb = two.real * 20 / math.log(10)                                         # dB (curve() is in nepers)
    # the damper's time over(tau): on from er, off at again[0], on at again[1], ..
    turns = [er / SR] + [a / SR for a in again]
    pts_t, pts_o = [], []
    o = 0.0
    for j in range(len(turns)):
        a = turns[j]
        b = turns[j + 1] if j + 1 < len(turns) else None
        if j % 2 == 0:                                                           # on the string from a to b
            span = (b - a) if b is not None else np.inf
            ks = kn[(kn > o) & (kn < o + span)]
            pts_t += [a] + list(a + ks - o)
            pts_o += [o] + list(ks)
            if b is not None:
                o += b - a
                pts_t.append(b)
                pts_o.append(o)
            else:
                pts_t.append(a + kn[-1] - o if kn[-1] > o else a)
                pts_o.append(max(kn[-1], o))
        else:
            pts_t.append(a)
            pts_o.append(o)
    pts_t, pts_o = np.array(pts_t), np.array(pts_o)
    t_all = np.unique(np.concatenate([t_on, pts_t]))
    over = np.interp(t_all, pts_t, pts_o, left=0.0)
    kd_db = np.minimum.accumulate(lawdb + rbar * kn * 20 / math.log(10))             # the law with the own decay given back, never rising
    db = np.interp(t_all, t_on, db_on) + np.interp(over, kn, kd_db)
    rad = np.interp(t_all, t_on, rad_on) + np.interp(over, kn, two.imag)
    return t_all, db, rad


def window_sources(pid, t0, seed=0, back=J.BACK):
    """The window's strikes as generic partials (ev.Sources, numpy) and a description of each strike; kept in scratch/ once made."""
    import pickle
    f = SCR + f"src_{pid[-30:]}_{int(t0)}_{seed}_{int(back)}.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    src = _window_sources(pid, t0, seed, back)
    os.makedirs(SCR, exist_ok=True)
    pickle.dump(src, open(f, "wb"))
    return src


def _window_sources(pid, t0, seed, back):
    setup_model()
    _, S = J.strikes(pid, t0, True, back=back)
    rng = np.random.default_rng([20261213, seed, int(t0), sum(map(ord, pid))])
    memo, parts, strikes = {}, [], []
    for i in range(len(S)):
        k, v, w = int(S.key[i]), float(S.vel[i]), float(S.soft[i])
        kd = M.kd_(k)
        h, d = kd.rep.times(v)
        on = int(S.on[i]) + d
        live = S.end[i] < 1 << 39
        end = min(max(int(S.end[i]) - d, 0), 1 << 30) if live else 1 << 30
        again = tuple(max(int(t) - d, end) for t in S.after(i))
        again = tuple(t for t in again if on + t < M.DUR * SR)
        cut = kd.life(float(kd.rate.min()), end, again)
        if on + cut <= 0 or on >= M.DUR * SR:
            continue
        q = (k, v, w)
        if q not in memo:
            sn = kd.soft_numbers(v) if w > 0 else None
            a, ref, g, wt = kd.rep.refs(v, None if sn is None else [w * x for x in sn] + [w])
            if w > 0 and sn is None:
                a = a * np.exp(0.5 * kd.soft_lr(v) * w)[[kd.clusters.index(c) for c in kd.cl]][None]
            memo[q] = (wt[:, None] * a).sum(0)
        amp = memo[q]
        si = len(strikes)
        strikes.append(dict(key=k, vel=v, on=on / SR, end=end / SR if live else np.inf, again=tuple(a / SR for a in again), soft=w))
        for ci, c in enumerate(kd.clusters):
            m = np.nonzero(kd.cl == c)[0]
            pw = np.abs(amp[m]) ** 2 * np.exp(-2 * kd.rate[m] * min(end, 1 << 20) / SR)       # each mode's power at the landing
            rbar = float(np.sum(pw * kd.rate[m]) / max(pw.sum(), 1e-300))
            kt, kdb, krad = _gain_curve(kd, ci, rbar, end, again, end + d, rng)
            parts.append(dict(strike=si, on=on / SR, f=kd.f[m], rate=kd.rate[m], amp=amp[m], kt=kt, kdb=kdb, krad=krad, key=k, pn=kd.pnum[c]))
    return ev.Sources.from_list(parts, strikes)


# ---------------------------------------------------------------- the grid and the floor

def grid(dev):
    return ev.Grid([sl.Look(n) for n in N.LOOKS], M.DUR * SR, dev)


def cmd_pick(a, log):
    log(f"== the six windows ({now()}; scripts/spec_eval_proto.py pick) ==")
    log("   rule (mine): of the ten test windows and the twenty training ones (spec_judge), the two with the least time under the sustain pedal, the two with the most, "
        "the densest and loudest (sum of (vel/127)^2), the lowest by mean key of those left")
    for name, p, t, s in six():
        log(f"   {name:15s} {p} t0 {t:.0f} s: {s['n']} strikes in the window, pedal down {100 * s['pedal']:.0f} % of the time, mean velocity {s['vel']:.0f}, mean key {s['key']:.1f}")


def envelope(src, tw):
    """[P, len(tw)] each partial's power summed over its modes as if they did not beat (sum |a_j|^2 / 4 exp(-2 r_j tau) |g|^2) at window times tw (s)."""
    tau = tw[None, :] - src.on[:, None]
    out = np.zeros((len(src), len(tw)))
    for p in range(len(src)):
        u = tau[p]
        ok = u >= 0
        uu = np.where(ok, u, 0.0)
        m = src.nm[p]
        e = (np.abs(src.amp[p, :m, None]) ** 2 / 4 * np.exp(-2 * src.rate[p, :m, None] * uu[None])).sum(0)
        g = np.interp(uu, src.kt[p, :src.nk[p]], src.kdb[p, :src.nk[p]])
        out[p] = np.where(ok, e * 10 ** (np.minimum(g, 60) / 10), 0.0)
    return out


def fbar(src):
    w = np.abs(src.amp) ** 2
    return (w * src.f).sum(1) / np.maximum(w.sum(1), 1e-300)


def count_terms(src, gr, fl, rhos=(1.0, 0.1, 0.01), dev=None):
    """{rho: [P, nf] cells each partial is followed in, in each filter, from 3 s of the filter before its onset to the last moment its level there is over
    rho x the floor} (the modes taken at the partial's mean frequency, their power added; a 10 ms grid of times)."""
    dev = dev or torch.device("cpu")
    tw = np.arange(0, M.DUR + 1e-9, 0.010)
    L = torch.as_tensor(envelope(src, tw), dtype=F32 if False else torch.float32, device=dev)
    suf = torch.flip(torch.cummax(torch.flip(L, [1]), 1).values, [1])                        # [P, nt] the most it reaches from then on
    fb = torch.as_tensor(fbar(src), dtype=torch.float32, device=dev)
    fc, sf = (torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (gr.fc, gr.sf))
    flf = torch.as_tensor(fl[gr.base], dtype=torch.float32, device=dev)                       # the floor per filter (the same in all its cells)
    G2 = torch.exp(-((fb[:, None] - fc[None]) / sf[None]) ** 2)                               # [P, nf]
    on = torch.as_tensor(src.on, dtype=torch.float32, device=dev)
    hop = torch.as_tensor(gr.hop / SR, dtype=torch.float32, device=dev)
    sd = torch.as_tensor(gr.sd, dtype=torch.float32, device=dev)
    nc = torch.as_tensor(gr.ncell, dtype=torch.float32, device=dev)
    out = {}
    for rho in rhos:
        q = rho * flf[None] / G2.clamp(min=1e-38)                                              # [P, nf] the partial's level must pass this
        n_above = torch.searchsorted(-suf.contiguous(), -q.contiguous(), side="left")          # grid times with suf > q
        t_last = torch.where(n_above > 0, (n_above - 1).float() * 0.010 + 0.010, torch.full_like(q, -1.0))
        t_first = (on[:, None] - 3 * sd[None]).clamp(min=0)
        c0 = torch.ceil(t_first / hop[None])
        c1 = torch.minimum(torch.floor(t_last / hop[None]), nc[None] - 1)
        out[rho] = torch.where(n_above > 0, (c1 - c0 + 1).clamp(min=0), torch.zeros_like(q)).cpu().numpy()
    return out


def cmd_count(a, log):
    dev = torch.device("cpu")
    gr = grid(dev)
    fl = gr.floor(10 ** (FLOOR / 10))
    log(f"== stage 1: the work counted ({now()}; scripts/spec_eval_proto.py count) ==")
    log(f"   the looks {N.LOOKS}: filters {[int((gr.li == i).sum()) for i in range(len(N.LOOKS))]}, cells (t < 30 s) "
        f"{[int(gr.ncell[gr.li == i].sum()) for i in range(len(N.LOOKS))]}, in all {gr.ntot}; hops {sorted(set(gr.hop.tolist()))} samples")
    log("   a term: (partial, cell) with the partial followed in a filter from 3 sd of the filter's window before its onset until it is last over rho x the "
        "floor there (the modes' powers added at the partial's mean frequency, a 10 ms grid; -74 dBFS white floor). Mode-terms: terms x the partial's modes.")
    tot = {}
    for name, pid, t0, s in six():
        t = tic()
        src = window_sources(pid, t0)
        tb = tic() - t
        cnt = count_terms(src, gr, fl)
        ns = len(src.strikes)
        inwin = sum(1 for d in src.strikes if d["on"] >= 0)
        log(f"   {name} ({pid} t0 {t0:.0f}): strikes {ns} ({inwin} begin in the window, {ns - inwin} earlier and still ringing), partials {len(src)}, "
            f"modes {int(src.nm.sum())}; knots per partial median {int(np.median(src.nk))}, max {int(src.nk.max())}; built in {tb:.1f} s (CPU)")
        for rho in (1.0, 0.1, 0.01):
            c = cnt[rho]
            live = (c.sum(1) > 0)
            terms = c.sum()
            mterms = (c * src.nm[:, None]).sum()
            bylook = [c[:, gr.li == i].sum() / 1e6 for i in range(len(N.LOOKS))]
            pairs = (c > 0).sum()
            log(f"      over {rho:g} x the floor: live partials {int(live.sum())}, (partial, filter) pairs {int(pairs)} ({pairs / max(live.sum(), 1):.1f} a partial), "
                f"terms {terms / 1e6:.1f} M (by look {', '.join(f'{x:.1f}' for x in bylook)} M), mode-terms {mterms / 1e6:.1f} M")
            tot.setdefault(rho, []).append((terms, mterms))
        c = cnt[0.01]
        octs = np.searchsorted(sl.OCTAVES, gr.fc, side="right") - 1
        byo = [c[:, octs == o].sum() / max(c.sum(), 1) for o in range(8)]
        log("      at 0.01 x the floor, terms by the filter's octave: " + ", ".join(f"{n} {100 * x:.0f} %" for n, x in zip(sl.OCT_NAMES, byo)))
        byk = {}
        for k in set(src.key.tolist()):
            byk[k] = c[src.key == k].sum()
        top = sorted(byk.items(), key=lambda kv: -kv[1])[:8]
        log("      the keys holding most terms: " + ", ".join(f"{k} {100 * v / max(c.sum(), 1):.0f} %" for k, v in top)
            + f" (keys {len(byk)}); the partials by their number in the key, the first three {100 * c[src.pn < 3].sum() / max(c.sum(), 1):.0f} %")
        # the knots within the time a pair is followed: how many edges an exact treatment must take
        nk_live = 0.0
        for rho in (0.01,):
            P_, F_ = np.nonzero(c > 0)
            hopv = gr.hop[F_] / SR
            span = c[P_, F_] * hopv
            for p, f_, sp in zip(P_[::7], F_[::7], span[::7]):
                k = src.kt[p, :src.nk[p]]
                nk_live += 7 * np.sum(k < sp) * min(c[p, f_], 2 * ev.EDGE_SD * gr.sd[f_] / hopv[0] + 1 if False else 2 * ev.EDGE_SD * gr.sd[f_] / (gr.hop[f_] / SR) + 1) * src.nm[p]
        log(f"      edges (knot x filter x mode) within the time followed, times the cells within {ev.EDGE_SD:g} sd of each: about {nk_live / 1e6:.1f} M (every 7th pair counted)")
    for rho, v in tot.items():
        log(f"   over {rho:g} x the floor, the six windows: terms {np.mean([x for x, _ in v]) / 1e6:.1f} M a window (range {min(x for x, _ in v) / 1e6:.1f}-{max(x for x, _ in v) / 1e6:.1f}), "
            f"mode-terms {np.mean([y for _, y in v]) / 1e6:.1f} M")


# ---------------------------------------------------------------- the reference: rendered, filtered by spec_loss.Engine

CUT_UNDER = 1e-6        # a partial is rendered until its power (modes added as if they did not beat) is under this share of the lowest floor of any cell


def engine(dev, T=None):
    return sl.Engine([sl.Look(n) for n in N.LOOKS], T or M.DUR * SR, dev)


def render_strike(src, pix, T, dev, cut=None, chunk=1 << 16):
    """complex128 [T] on dev: the analytic sum x of partials pix (one strike) on samples 0..T-1 (plain additive synthesis, float64)."""
    x = torch.zeros(T, dtype=torch.complex128, device=dev)
    tw = np.arange(0, T / SR + 0.1, 0.010)
    env = envelope(src.sub(pix), tw)
    for q, p in enumerate(pix):
        on = src.on[p]
        s0 = max(0, int(math.ceil(on * SR)))
        if cut is not None:
            k = np.nonzero(env[q] > cut)[0]
            if len(k) == 0:
                continue
            s1 = min(T, int((tw[k[-1]] + 0.2) * SR))
        else:
            s1 = T
        m, nk = src.nm[p], src.nk[p]
        kt = torch.as_tensor(src.kt[p, :nk], device=dev)
        kl = torch.as_tensor(src.kdb[p, :nk] * ev.LN10_20, device=dev)
        kr = torch.as_tensor(src.krad[p, :nk], device=dev)
        lam = torch.as_tensor(-src.rate[p, :m] + 2j * np.pi * src.f[p, :m], device=dev)
        a = torch.as_tensor(src.amp[p, :m], device=dev)
        for c0 in range(s0, s1, chunk):
            tau = torch.arange(c0, min(c0 + chunk, s1), device=dev, dtype=torch.float64) / SR - on
            j = torch.clamp(torch.searchsorted(kt, tau, right=True) - 1, 0, nk - 1)
            j1 = torch.clamp(j + 1, max=nk - 1)
            dt = (kt[j1] - kt[j]).clamp(min=1e-300)
            u = torch.where(j1 > j, ((tau - kt[j]) / dt).clamp(0, 1), torch.zeros_like(tau))
            g = torch.exp(torch.complex(kl[j] + u * (kl[j1] - kl[j]), kr[j] + u * (kr[j1] - kr[j])))
            g = torch.where(tau >= 0, g, torch.zeros_like(g))
            x[c0:c0 + len(tau)] += g * (a[:, None] * torch.exp(lam[:, None] * tau[None])).sum(0)
    return x


def engine_levels(E, gr, X):
    """X [B, n // 2 + 1] complex spectra (positive bins) -> [B, ntot] levels in the grid's order (float64)."""
    out = {}
    for li, l in enumerate(E.looks):
        out[li] = [E.post(E.band(X, E.n, li, gi), li, gi) for gi in range(len(l.groups))]
    return gr.from_engine(out)


def reference(src, gr, E, dev, draws=0, seed=0, log=None, batch=8):
    """(levels [ntot]: the analytic part of each strike filtered, the strikes' levels added; levels [ntot]: the real waveform at a uniform random common
    phase per strike, its expectation exactly (the mean of the phases 0 and pi/2); the draws' levels [draws, ntot] of the real sum of all strikes at random
    common phases, or None). float64 throughout; the Engine's filters in complex128."""
    T, n = gr.T, E.n
    fl = gr.floor(10 ** (FLOOR / 10))
    cut = CUT_UNDER * float(fl.min())
    A = torch.zeros(gr.ntot, dtype=torch.float64, device=dev)
    R = torch.zeros(gr.ntot, dtype=torch.float64, device=dev)
    rng = np.random.default_rng([seed, 7])
    Y = torch.zeros(draws, T, dtype=torch.float64, device=dev) if draws else None
    strikes = np.unique(src.strike)
    xs = []
    t0 = tic()
    for i, s in enumerate(strikes):
        x = render_strike(src, np.nonzero(src.strike == s)[0], T, dev, cut)
        if draws:
            ph = torch.as_tensor(np.exp(2j * np.pi * rng.random(draws)), device=dev)
            Y += (ph[:, None] * x[None]).real
        xs.append(x)
        if len(xs) == batch or i == len(strikes) - 1:
            Xa = torch.fft.fft(torch.stack(xs) / 2, n)[:, :n // 2 + 1]
            A += engine_levels(E, gr, Xa).sum(0)
            del Xa
            xr = torch.stack(xs)
            Xr = torch.fft.rfft(torch.cat([xr.real, xr.imag]), n)
            R += 0.5 * engine_levels(E, gr, Xr).sum(0)
            del Xr, xr
            xs = []
            E._cache.clear()
        if log and (i + 1) % 200 == 0:
            log(f"      reference: {i + 1} of {len(strikes)} strikes, {tic() - t0:.0f} s")
    D = None
    if draws:
        D = torch.stack([engine_levels(E, gr, torch.fft.rfft(Y[d:d + 1], n))[0] for d in range(draws)])
    return A, R, D


def floor_check(gr, E):
    """The Engine's floor level against the grid's: [ntot] both."""
    fe = gr.from_engine({li: [E.floor_level(li, gi, 10 ** (FLOOR / 10))[:, None].expand(-1, E.n // g["hop"]) for gi, g in enumerate(l.groups)]
                         for li, l in enumerate(E.looks)})
    return fe.double(), torch.as_tensor(gr.floor(10 ** (FLOOR / 10)), device=fe.device)


def synth(parts, strikes):
    return ev.Sources.from_list(parts, strikes)


def steady(f, amp, on=-100.0, rate=1e-4, strike=0, key=60):
    return dict(strike=strike, on=on, f=np.array([f]), rate=np.array([rate]), amp=np.array([amp], complex), kt=np.array([0.0]), kdb=np.array([0.0]),
                krad=np.array([0.0]), key=key, pn=0)


def kept(gr, E=None):
    """[ntot] bool: the loss's cells (spec_notes.Setup._kept: a window and 20 ms from the clip's ends)."""
    wc = (sl.WIN_PER_B / (gr.sf / sl.SF_PER_B))[gr.fi]
    return (gr.t - wc >= 0.020) & (gr.t + wc <= gr.T / SR - 0.020)


def cmd_refcheck(a, log):
    dev = torch.device("cpu") if a.cpu else N.dev_()
    log(f"== stage 2: the reference's known answers ({now()}; scripts/spec_eval_proto.py refcheck) ==")
    log("   the reference: every strike rendered alone by additive synthesis (float64), its analytic part x / 2 filtered by spec_loss.Engine's filters "
        "(complex128), |z|^2 per cell, the strikes' levels added (the exact expectation for strikes at a uniform random common phase, the images at negative "
        f"frequencies left out); a partial rendered until its power is {CUT_UNDER:g} of the lowest floor of any cell. Beside it the real waveform's "
        "expectation (images in: the mean of phase 0 and pi/2) and draws of the real sum at random common phases.")
    T = 6 * SR
    gr, E = ev.Grid([sl.Look(n) for n in N.LOOKS], T, dev), engine(dev, T)
    kp = kept(gr, E)
    fe, fg = floor_check(gr, E)
    r = (fe / fg).cpu().numpy()
    if a.only != "2":
      log(f"   the floor: the Engine's discrete filters against int G^2 df: ratio median {np.median(r):.6f}, range {r.min():.6f}-{r.max():.6f} (n {len(r)} cells)")
    # 1: a steady sinusoid
    for f in ((61.7, 440.0, 1000.3, 4321.0, 9876.5) if a.only != "2" else ()):
        src = synth([steady(f, 0.1 + 0.05j)], [dict(key=60, vel=64, on=-100.0, end=np.inf, again=(), soft=0.0)])
        A, R, _ = reference(src, gr, E, dev)
        want = torch.as_tensor(abs(0.1 + 0.05j) ** 2 / 4 * np.exp(-((f - gr.fc[gr.fi]) / gr.sf[gr.fi]) ** 2) * np.exp(-2 * 1e-4 * (gr.t + 100)), device=dev)
        m = torch.as_tensor(kp, device=dev) & (want > 1e-4 * want.max())
        d = (10 * torch.log10(A[m] / want[m])).abs()
        dr = (10 * torch.log10(R[m] / want[m])).abs()
        log(f"   1. a steady sinusoid at {f} Hz, amplitude |a| {abs(0.1 + 0.05j):.4f}: the cells against |a|^2 / 4 G(f)^2, {int(m.sum())} cells within 40 dB of its peak: "
            f"|dB| median {float(d.median()):.2e}, largest {float(d.max()):.2e}; the real waveform's {float(dr.median()):.2e}, {float(dr.max()):.2e}")
    # 2: the same partial struck twice at a random phase
    P = lambda s, on: dict(strike=s, on=on, f=np.array([523.25, 523.9]), rate=np.array([0.8, 3.0]), amp=np.array([0.05, 0.03j]), kt=np.array([0.0, 0.001, 0.3]),
                           kdb=np.array([-60.0, 0.0, -3.0]), krad=np.array([0.0, 0.0, 0.4]), key=72, pn=0)
    st = [dict(key=72, vel=64, on=x, end=np.inf, again=(), soft=0.0) for x in (2.0, 2.0123)]
    both = synth([P(0, 2.0), P(1, 2.0123)], st)
    one, two = synth([P(0, 2.0)], st[:1]), synth([P(0, 2.0123)], st[:1])
    nd, sets = 64, 16
    A1, R1, _ = reference(one, gr, E, dev)
    A1b, R1b, _ = reference(two, gr, E, dev)
    for seed in (a.seeds or [1]):
      A2, R2, D2 = reference(both, gr, E, dev, draws=nd * sets, seed=seed)
      D2 = D2.reshape(sets, nd, -1)
      mean, sd = D2.mean(1), D2.std(1) / math.sqrt(nd)                                    # [sets, ntot]
      m = torch.as_tensor(kp, device=dev) & (R2 > 1e-3 * R2.max()) & ((sd / mean).min(0).values > 1e-3)
      z = ((mean - (R1 + R1b)[None]) / sd)[:, m]
      big = D2.mean((0, 1))
      log(f"   2. one partial (two modes, a gain curve) struck twice 12.3 ms apart (seed {seed}): the sum of the two strikes' expectations against {sets} sets of {nd} draws at random "
          f"common phase, on the {int(m.sum())} cells within 30 dB of the peak where the strikes meet (a set's standard error over 0.1 % of its mean): the sets' means off by "
          f"{float(z.mean()):+.3f} of their own standard error on average, rms {float(z.pow(2).mean().sqrt()):.3f} (1 if the levels add; the sets are independent, "
          f"the cells of one set are not), the standard error of one set {float((10 * torch.log10(1 + sd / mean))[:, m].median()):.3f} dB at the median cell; "
          f"all {nd * sets} draws' mean against the sum: median |dB| {float((10 * torch.log10(big / (R1 + R1b))).abs()[m].median()):.4f}")
      m = torch.as_tensor(kp, device=dev) & (R2 > 1e-3 * R2.max())
    log(f"   the images (the real waveform's expectation over the analytic part's), struck pair: median {float((10 * torch.log10(R2 / A2))[m].median()):+.2e} dB, "
        f"largest |dB| {float((10 * torch.log10(R2 / A2))[m].abs().max()):.2e} (cells within 30 dB of the peak)")


def cmd_ref(a, log):
    dev = N.dev_()
    gr, E = grid(dev), engine(dev)
    kp = torch.as_tensor(kept(gr), device=dev)
    fl = torch.as_tensor(gr.floor(10 ** (FLOOR / 10)), device=dev)
    log(f"== stage 2: the reference of the six windows ({now()}; scripts/spec_eval_proto.py ref; files {SCR}ref_<i>.pt) ==")
    only = [int(v) for v in a.only.split(",")] if a.only else range(6)
    for i in only:
        name, pid, t0, _ = six()[i]
        src = window_sources(pid, t0)
        torch.cuda.reset_peak_memory_stats()
        t = sync()
        nd = 16 if i == 3 else 0
        A, R, D = reference(src, gr, E, dev, draws=nd, seed=i, log=log)
        tt = sync() - t
        m = kp & (A > fl)
        img = 10 * torch.log10(R / A)[m]
        log(f"   {i} {name}: {len(np.unique(src.strike))} strikes, {len(src)} partials: {tt:.0f} s on the card (peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB); "
            f"cells kept and over the floor {int(m.sum())} of {int(kp.sum())}; the images (real over analytic) median {float(img.median()):+.4f} dB, "
            f"99.9 % within {float(img.abs().quantile(0.999)):.3f} dB, largest {float(img.abs().max()):.2f} dB")
        out = dict(A=A.cpu(), R=R.cpu())
        if D is not None:
            mean, sd = D.mean(0), D.std(0) / math.sqrt(nd)
            z = ((mean - R) / sd)[m]
            d = (10 * torch.log10(mean / R))[m]
            log(f"      {nd} draws of the whole window at random common phases (real waveforms) against the reference's real expectation: median |dB| {float(d.abs().median()):.3f}, "
                f"mean {float(d.mean()):+.3f} dB, the draws' mean off by {float(z.mean()):+.3f} standard errors on average (rms {float(z.pow(2).mean().sqrt()):.2f}); "
                f"one draw's own scatter {float((10 * torch.log10(1 + D.std(0) / mean))[m].median()):.2f} dB at the median cell")
            out["Dmean"], out["Dsd"] = mean.cpu(), sd.cpu()
        torch.save(out, SCR + f"ref_{i}.pt")
        del A, R, D
        E._cache.clear()
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- the marks

def classes(gr, src, pid, t0):
    """{class family: (names, [ntot] index)}: time since the latest strike (any strike of the list, onsets at the modes' time), since a key-up and
    since a pedal lift (the MIDI's, first 150 ms or not), the filter's octave, the look."""
    t = gr.t
    on = np.sort(np.array([d["on"] for d in src.strikes]))
    j = np.searchsorted(on, t, side="right") - 1
    dt = np.where(j >= 0, t - on[np.maximum(j, 0)], np.inf)
    tb = np.clip(np.searchsorted(sl.TBINS, dt, side="right") - 1, 0, 4)
    z = np.load(M.M1 + f"midi/{pid}.npz")
    ups = np.sort(np.asarray(z["notes"], float)[:, 2] - t0)
    st, sv = np.asarray(z["sustain_t"], float) - t0, np.asarray(z["sustain_v"], float)
    dn = sv >= 64
    lifts = np.sort(st[1:][dn[:-1] & ~dn[1:]]) if len(st) > 1 else np.zeros(0)

    def since(ev_, lim=0.150):
        if len(ev_) == 0:
            return np.ones(len(t), int)
        k = np.searchsorted(ev_, t, side="right") - 1
        d = np.where(k >= 0, t - ev_[np.maximum(k, 0)], np.inf)
        return np.where(d < lim, 0, 1)
    octs = np.clip(np.searchsorted(sl.OCTAVES, gr.fc[gr.fi], side="right") - 1, 0, 7)
    return {"since strike": (sl.TBIN_NAMES[:5], tb), "since key-up": (["0-150 ms", "later"], since(ups)),
            "since pedal lift": (["0-150 ms", "later"], since(lifts)), "octave": (sl.OCT_NAMES, octs), "look": (list(N.LOOKS), gr.li[gr.fi])}


def marks(E, R, fl, kp, cls, log, indent="      "):
    """The marks: on the kept cells where the reference is over the floor, the median |dB| (E over R, the sources alone) at most 0.1, no class with a mean
    signed error beyond 0.3 dB. Returns (median, [missing classes])."""
    m = kp & (R > fl)
    d = (10 * torch.log10(E.clamp(min=1e-300) / R))[m].cpu().numpy()
    dd = (10 * torch.log10((E + fl) / (R + fl)))[kp].cpu().numpy()
    med = float(np.median(np.abs(d)))
    log(f"{indent}cells kept and over the floor {int(m.sum())}: |dB| median {med:.4f}, 90 % {np.quantile(np.abs(d), 0.9):.3f}, 99 % {np.quantile(np.abs(d), 0.99):.3f}, "
        f"99.9 % {np.quantile(np.abs(d), 0.999):.2f}, mean {d.mean():+.4f}; with the floor added, every kept cell: |dB| median {np.median(np.abs(dd)):.5f}, 99.9 % {np.quantile(np.abs(dd), 0.999):.3f}")
    miss = []
    mk = m.cpu().numpy()
    for fam, (names, ix) in cls.items():
        q = ix[mk]
        row = []
        for b, nm in enumerate(names):
            s = q == b
            if s.sum() == 0:
                row.append(f"{nm} -")
                continue
            mean = float(d[s].mean())
            if abs(mean) > 0.3:
                miss.append(f"{fam} {nm} {mean:+.2f} dB (n {int(s.sum())})")
            row.append(f"{nm} {mean:+.3f}/{np.median(np.abs(d[s])):.3f} (n {int(s.sum())})")
        log(f"{indent}{fam}: mean/median|dB| " + "; ".join(row))
    log(f"{indent}classes beyond 0.3 dB: {', '.join(miss) if miss else 'none'}")
    return med, miss


def cmd_compare(a, log):
    dev = N.dev_()
    gr = grid(dev)
    fl = torch.as_tensor(gr.floor(10 ** (FLOOR / 10)), device=dev)
    kp = torch.as_tensor(kept(gr), device=dev)
    kw = dict(share=a.share, N=a.nterms, group=a.group, chunk=a.chunk, spread=not a.nospread, fused=a.fused, edge_sd=a.edge_sd)
    log(f"== the evaluator against the reference ({now()}; scripts/spec_eval_proto.py compare; {a.tag}; settings {kw}) ==")
    only = [int(v) for v in a.only.split(",")] if a.only else range(6)
    for i in only:
        name, pid, t0, _ = six()[i]
        src = window_sources(pid, t0)
        ref = torch.load(SCR + f"ref_{i}.pt")
        R = ref["A"].to(dev)
        p = ev.params(src, dev)
        evl = ev.Evaluator(gr, gr.floor(10 ** (FLOOR / 10)), **kw)
        torch.cuda.reset_peak_memory_stats()
        t = sync()
        pl = evl.plan(p)
        tp = sync() - t
        E = evl.levels(p, pl)
        tt = sync() - t
        log(f"   {i} {name}: plan {tp:.2f} s, levels {tt:.1f} s in all (peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB); pairs {evl.stats['pairs']}, terms {evl.stats['terms'] / 1e6:.1f} M")
        marks(E, R, fl, kp, classes(gr, src, pid, t0), log)
        torch.save(E.cpu(), SCR + f"eval_{a.tag}_{i}.pt")
        del E, p
        gc.collect()
        torch.cuda.empty_cache()


def is_cost(E, Y, fl, w):
    """(sum w (r - log r - 1), its gradient by E), r = Y / (E + fl)."""
    M_ = E + fl
    r = Y / M_
    return float((w * (r - torch.log(r) - 1)).sum()), w * (1 - r) / M_


def fd_check(src, gr, dev, log, kw, picks, h=1e-6, seed=0):
    """The gradient of sum G x levels (G random over the kept cells) against central differences, one number at a time (the plan held fixed)."""
    evl = ev.Evaluator(gr, gr.floor(10 ** (FLOOR / 10)), **kw)
    p = ev.params(src, dev, grad=True)
    pl = evl.plan(p)
    g = torch.as_tensor(np.random.default_rng(seed).standard_normal(gr.ntot) * kept(gr), device=dev)
    for n in ev.NAMES:
        p[n].grad = None
    evl.backward(p, g, pl)
    out = []
    for name, (n, ix) in picks.items():
        an = float(p[n].grad[ix])
        v0 = float(p[n].data[ix])
        step = h * max(abs(v0), 1.0) if n != "f" else 1e-5
        with torch.no_grad():
            p[n].data[ix] = v0 + step
            up = float((g * evl.levels(p, pl)).sum())
            p[n].data[ix] = v0 - step
            dn = float((g * evl.levels(p, pl)).sum())
            p[n].data[ix] = v0
        fd = (up - dn) / (2 * step)
        out.append((name, an, fd))
        log(f"      {name}: the gradient {an:+.6e}, differences {fd:+.6e}, relative difference {abs(an - fd) / max(abs(fd), 1e-300):.1e}")
    return out


def cmd_gradcheck(a, log):
    dev = N.dev_()
    gr = grid(dev)
    kw = dict(share=a.share, N=a.nterms, group=a.group, chunk=a.chunk, spread=not a.nospread, fused=a.fused, edge_sd=a.edge_sd)
    log(f"== the gradient against differences ({now()}; scripts/spec_eval_proto.py gradcheck; {a.tag}; {kw}) ==")
    name, pid, t0, _ = six()[3]
    src = window_sources(pid, t0)
    st = [s for s in np.unique(src.strike) if src.strikes[s]["on"] > 3.0][:3]
    sub = src.sub(np.nonzero(np.isin(src.strike, st))[0])
    pw = np.abs(sub.amp) ** 2
    p0, j0 = np.unravel_index(np.argmax(pw), pw.shape)
    k = int(np.argmin(np.abs(sub.kt[p0, :sub.nk[p0]] - 0.010)))
    land = sub.strikes[sub.strike[p0]]["end"]
    kd = int(np.argmin(np.abs(sub.kt[p0, :sub.nk[p0]] - (land + 0.060))))                # a knot of the damper's law, 60 ms after the landing
    log(f"   three strikes of window 3 ({[(sub.strikes[s]['key'], round(sub.strikes[s]['vel'])) for s in st]}), {len(sub)} partials; the loudest mode: partial {p0} (key {sub.key[p0]}, "
        f"partial {sub.pn[p0]}), mode {j0}, {sub.f[p0, j0]:.1f} Hz; the knot at {1e3 * sub.kt[p0, k]:.0f} ms and one of the damper's at {sub.kt[p0, kd]:.3f} s; G random normal over the kept cells")
    picks = {"amplitude (real part)": ("are", (p0, j0)), "amplitude (imaginary part)": ("aim", (p0, j0)), "decay": ("rate", (p0, j0)), "frequency": ("f", (p0, j0)),
             f"gain at {1e3 * sub.kt[p0, k]:.0f} ms (dB)": ("kdb", (p0, k)), f"turn at {1e3 * sub.kt[p0, k]:.0f} ms": ("krad", (p0, k)),
             f"gain at the damper's knot {sub.kt[p0, kd]:.3f} s (dB)": ("kdb", (p0, kd))}
    fd_check(sub, gr, dev, log, kw, picks)


def cell_weights(gr):
    """[ntot] the loss's weight of each cell (spec_loss: hop / (window / 2)) on the kept cells, 0 elsewhere."""
    win = (sl.WIN_PER_B / (gr.sf / sl.SF_PER_B))[gr.fi]
    return (gr.hop[gr.fi] / (win / 2 * SR)) * kept(gr)


def run_once(evl, p, Y, fl, w, grad=True, prof=None, sample=None):
    """(seconds forward, seconds forward and gradient, peak GB forward, peak GB both, the cost) for one window, the card synchronised. sample: (share,
    seed): the cost on a random share of whole tiles of cells (spec_eval.sample_tiles), the plan cut to them."""
    ev.PROF = prof
    torch.cuda.reset_peak_memory_stats()
    t = sync()
    pl = evl.plan(p)
    if sample is not None:
        with ev._T("sample"):
            mask, wt, tiles = ev.sample_tiles(evl.gr, sample[0], sample[1])
            pl = ev.restrict(pl, evl.gr, tiles)
            w = w * wt
    if grad and evl.fused == 3:
        El = evl.levels_grad(p, pl)                                                # one forward, its graph kept
        E = El.detach().double()
    else:
        E = evl.levels(p, pl)
    with ev._T("cost"):
        c, G = is_cost(E, Y, fl, w)
    tf = sync() - t
    mf = torch.cuda.max_memory_allocated() / 2 ** 30
    tb = mb = None
    if grad:
        if evl.fused == 3:
            with ev._T("bwd kernel"):
                El.backward(G.float())
        else:
            evl.backward(p, G, pl)
        tb = sync() - t
        mb = torch.cuda.max_memory_allocated() / 2 ** 30
    ev.PROF = None
    return tf, tb, mf, mb, c


def show_prof(prof, log, indent="      "):
    tot = sum(prof.values())
    log(indent + "; ".join(f"{k} {v:.2f} s" for k, v in sorted(prof.items(), key=lambda kv: -kv[1])) + f" (sum {tot:.1f} s)")


def cmd_profile(a, log):
    dev = N.dev_()
    gr = grid(dev)
    fl = torch.as_tensor(gr.floor(10 ** (FLOOR / 10)), device=dev)
    w = torch.as_tensor(cell_weights(gr), device=dev)
    kw = dict(share=a.share, N=a.nterms, group=a.group, chunk=a.chunk, spread=not a.nospread, fused=a.fused, edge_sd=a.edge_sd)
    log(f"== profile ({now()}; scripts/spec_eval_proto.py profile; {a.tag}; {kw}) ==")
    log("   the 'recording' is the window's own audio (Pianoteq, left channel, the -74 dBFS floor added) through spec_loss.Engine (float32, as the music code reads it); "
        "the cost the default loss (r - log r - 1, the kept cells, their weights)")
    E_ = engine(dev)
    only = [int(v) for v in a.only.split(",")] if a.only else [0]
    for i in only:
        name, pid, t0, _ = six()[i]
        t = tic()
        src = window_sources(pid, t0)
        tl = tic() - t
        t = sync()
        y = M.audio(None, M.M1, pid, t0, 0)
        tr0 = sync() - t
        t = sync()
        Y = gr.from_engine(E_.audio(y)).double()
        tr = sync() - t
        E_._cache.clear()
        t = sync()
        p = ev.params(src, dev, grad=True)
        tp = sync() - t
        evl = ev.Evaluator(gr, gr.floor(10 ** (FLOOR / 10)), **kw)
        if a.fused:
            run_once(evl, p, Y, fl, w, not a.nograd)                                    # a warm-up (the kernel's load, the allocator)
            for n in ev.NAMES:
                p[n].grad = None
        prof = {}
        tf, tb, mf, mb, c = run_once(evl, p, Y, fl, w, not a.nograd, prof)
        if a.fused:
            for n in ev.NAMES:
                p[n].grad = None
            tf, tb, mf, mb, c = run_once(evl, p, Y, fl, w, not a.nograd)                # without the profile's synchronisations
        log(f"   {i} {name}: {len(src)} partials, {len(src.strikes)} strikes; terms {evl.stats['terms'] / 1e6:.1f} M in {evl.stats['pairs']} pairs")
        if a.sample:
            for n in ev.NAMES:
                p[n].grad = None
            run_once(evl, p, Y, fl, w, True, None, (a.sample, 0))
            ts = []
            gs = []
            for sd_ in range(1, 6):
                for n in ev.NAMES:
                    p[n].grad = None
                ts.append(run_once(evl, p, Y, fl, w, True, None, (a.sample, sd_)))
                gs.append(torch.cat([p[n].grad.reshape(-1) for n in ("are", "aim", "rate", "kdb")]).clone())
            for n in ev.NAMES:
                p[n].grad = None
            full = run_once(evl, p, Y, fl, w, True)
            g0 = torch.cat([p[n].grad.reshape(-1) for n in ("are", "aim", "rate", "kdb")])
            gm = torch.stack(gs).mean(0)
            cos = lambda x, y: float((x * y).sum() / (x.norm() * y.norm()))
            log(f"      a share {a.sample} of whole tiles (64 cells of a filter): forward {np.mean([x[0] for x in ts]):.3f} s, forward and gradient {np.mean([x[1] for x in ts]):.3f} s "
                f"(peak {max(x[3] for x in ts):.1f} GB; five seeds); the cost {np.mean([x[4] for x in ts]) / full[4]:.4f} of the whole window's on average (sd {np.std([x[4] for x in ts]) / full[4]:.4f}); "
                f"the gradient's direction against the whole window's: one seed cos {np.mean([cos(x, g0) for x in gs]):.3f}, the five seeds' mean cos {cos(gm, g0):.3f}")
        log(f"      the events (today's model made into sources, CPU): made once in stage 1 (43-185 s a window), here loaded {tl:.2f} s; to the card {tp:.2f} s")
        log(f"      the recording's side: the audio read {tr0:.2f} s, filtered {tr:.2f} s")
        log(f"      forward {tf:.3f} s (peak {mf:.2f} GB)" + (f", forward and gradient {tb:.3f} s (peak {mb:.2f} GB)" if tb else "") + f"; the cost per cell {c / float(w.sum()):.4f} "
            "(the evaluator has no attack, release or noise of the recording: a number for timing only)")
        show_prof(prof, log)
        del p, evl
        gc.collect()
        torch.cuda.empty_cache()
    if a.scale is not None:
        i = a.scale
        name, pid, t0, _ = six()[i]
        src = window_sources(pid, t0)
        y = M.audio(None, M.M1, pid, t0, 0)
        Y = gr.from_engine(E_.audio(y)).double()
        E_._cache.clear()
        ss = np.unique(src.strike)
        rng = np.random.default_rng(0)
        log(f"   time against the live partials: window {i} ({name}), a random share of its strikes")
        for q in (1 / 8, 1 / 4, 1 / 2, 1.0):
            keep = rng.permutation(ss)[:max(1, int(round(q * len(ss))))]
            sub = src.sub(np.nonzero(np.isin(src.strike, keep))[0])
            p = ev.params(sub, dev, grad=True)
            evl = ev.Evaluator(gr, gr.floor(10 ** (FLOOR / 10)), **kw)
            if a.fused:
                run_once(evl, p, Y, fl, w, True)
                for n in ev.NAMES:
                    p[n].grad = None
            tf, tb, mf, mb, c = run_once(evl, p, Y, fl, w, q < 1.0 or a.fullgrad or bool(a.fused))
            live = int(torch.unique(evl.last_plan[0]).numel()) if hasattr(evl, "last_plan") else -1
            log(f"      {q:.3f} of the strikes: {len(sub)} partials ({live} followed), terms {evl.stats['terms'] / 1e6:.1f} M: forward {tf:.3f} s (peak {mf:.2f} GB)"
                + (f", forward and gradient {tb:.3f} s (peak {mb:.2f} GB)" if tb is not None else ""))
            del p, evl
            gc.collect()
            torch.cuda.empty_cache()


PLANT_SURF = (-70.0, 4.0)       # dBFS: the planted surface's mean level per band, and the sd of its random walk per knot (dB)


def planted_surface(seed=0, T=None):
    """Eight bands (spec_loss.OCTAVES' edges, the top one to SR / 2), knots every 50 ms over the window, levels a random walk in dB around PLANT_SURF[0]."""
    T = T or M.DUR
    rng = np.random.default_rng([20261213, 99, seed])
    edges = np.concatenate([sl.OCTAVES[:-1], [SR / 2]])
    t = np.arange(0, T + 0.05 + 1e-9, 0.05)
    db = PLANT_SURF[0] + np.cumsum(PLANT_SURF[1] * rng.standard_normal((len(edges) - 1, len(t))), 1) / 3
    db = db - db.mean(1, keepdims=True) + PLANT_SURF[0] + 6 * rng.standard_normal((len(edges) - 1, 1))
    return ev.Surface(edges, t, 10 ** (db / 10))


def floor_surface():
    return ev.Surface(np.array([0.0, SR / 2]), np.array([0.0]), np.array([[10 ** (FLOOR / 10)]]))


def surface_reference(sfc, gr, E, dev):
    """[ntot] the exact expected level of the surface's noise (band b: white noise of variance var_b(t) per sample, brick-wall to the band on the
    Engine's frame), through the Engine's own discrete filters: sum_s |k_ib(t - s)|^2 var_b(s), k_ib the filter's response with the band's mask."""
    n, T = E.n, gr.T
    f = torch.arange(n // 2 + 1, device=dev, dtype=torch.float64) * SR / n
    ts = torch.arange(T, device=dev, dtype=torch.float64) / SR
    out = torch.zeros(gr.ntot, dtype=torch.float64, device=dev)
    V = []
    for b in range(len(sfc.edges) - 1):
        v = torch.as_tensor(np.interp(ts.cpu().numpy(), sfc.t, sfc.var[b]) if len(sfc.t) > 1 else np.full(T, sfc.var[b, 0]), device=dev)
        V.append(torch.fft.rfft(v, n))
    row = 0
    for li, l in enumerate(E.looks):
        for gi, g in enumerate(l.groups):
            idx, G, L_, S_ = E._gidx(n, li, gi)
            h = int(g["hop"])
            for r in range(len(g["ix"])):
                fq = gr.fc[row]
                assert abs(fq - g["fc"][r]) < 1e-6
                acc = torch.zeros(n, dtype=torch.float64, device=dev)
                for b in range(len(sfc.edges) - 1):
                    lo, hi = sfc.edges[b], sfc.edges[b + 1]
                    if fq + 5 * gr.sf[row] < lo or fq - 5 * gr.sf[row] > hi:
                        continue
                    spec = torch.zeros(n, dtype=torch.complex128, device=dev)
                    m = (f[idx[r]] >= lo) & (f[idx[r]] < hi)
                    spec[idx[r]] = (G[r].double() * m).to(torch.complex128)
                    k = torch.fft.ifft(spec)                                            # (1/n) sum_bins G e^{2 pi i bin u / n}
                    P = torch.fft.rfft(k.real ** 2 + k.imag ** 2)
                    acc = acc + torch.fft.irfft(P * V[b], n)
                nc = gr.ncell[row]
                out[gr.base[row]:gr.base[row] + nc] = acc[torch.arange(nc, device=dev) * h]
                row += 1
    return out


def surface_draws(sfc, gr, E, dev, D, seed=0):
    """[D, ntot] the levels of D draws of the surface's noise (independent white noise per band, brick-wall to the band), through Engine.audio (float32)."""
    n, T = E.n, gr.T
    rng = torch.Generator(device=dev)
    rng.manual_seed(seed)
    f = torch.fft.rfftfreq(n, 1 / SR).to(dev)
    ts = np.arange(T) / SR
    out = []
    for d in range(D):
        y = torch.zeros(n, dtype=torch.float64, device=dev)
        for b in range(len(sfc.edges) - 1):
            v = torch.as_tensor(np.interp(ts, sfc.t, sfc.var[b]) if len(sfc.t) > 1 else np.full(T, sfc.var[b, 0]), device=dev)
            w = torch.zeros(n, dtype=torch.float64, device=dev)
            w[:T] = torch.randn(T, generator=rng, dtype=torch.float64, device=dev) * torch.sqrt(v)
            m = ((f >= sfc.edges[b]) & (f < sfc.edges[b + 1])).double()
            y += torch.fft.irfft(torch.fft.rfft(w) * m, n)
        out.append(gr.from_engine(E.audio(y[:T].cpu().numpy())).double())
        E._cache.clear()
    return torch.stack(out)


def cmd_surface(a, log):
    dev = N.dev_()
    gr, E = grid(dev), engine(dev)
    kp = torch.as_tensor(kept(gr), device=dev)
    log(f"== the surfaces against their reference ({now()}; scripts/spec_eval_proto.py surface) ==")
    log("   the reference: the exact expectation through the Engine's discrete filters (sum_s |k_ib(t - s)|^2 var_b(s), k_ib the filter with the band's "
        "brick-wall mask), and draws of the noise through Engine.audio to show it; the evaluator: spec_eval.surface_levels (c_ib x the variance "
        "smoothed by the filter's Gaussian energy window)")
    for name, sfc in (("the floor (white, -74 dBFS)", floor_surface()), (f"a planted surface (8 bands, knots every 50 ms, {PLANT_SURF[0]:.0f} dBFS +- a random walk)", planted_surface())):
        t = sync()
        Rf = surface_reference(sfc, gr, E, dev)
        tr = sync() - t
        t = sync()
        op = ev.SurfaceOp(sfc, gr)
        tmk = sync() - t
        vv = torch.as_tensor(sfc.var, device=dev).requires_grad_(True)
        op.levels(vv)
        t = sync()
        Ev = op.levels(vv)
        te = sync() - t
        Ev.sum().backward()
        t = sync()
        Ev = op.levels(vv)
        Ev.sum().backward()
        tg = sync() - t
        E2 = ev.surface_levels(sfc, gr)
        log(f"   {name}: the sparse form made in {tmk:.2f} s (once per grid and knot layout; nnz {op.A.values().numel() / 1e6:.1f} M); a call {te * 1e3:.1f} ms, with the gradient "
            f"{tg * 1e3:.1f} ms; against the direct form {float(((Ev - E2).abs() / E2)[kp].max()):.1e} relative at most")
        Ev = Ev.detach()
        d = (10 * torch.log10(Ev / Rf))[kp]
        log(f"   {name}: the evaluator {te * 1e3:.0f} ms (the reference {tr:.0f} s); |dB| on the kept cells median {float(d.abs().median()):.5f}, "
            f"99 % {float(d.abs().quantile(0.99)):.4f}, largest {float(d.abs().max()):.3f}, mean {float(d.mean()):+.5f} (n {int(kp.sum())})")
        cls = {"octave": (sl.OCT_NAMES, np.clip(np.searchsorted(sl.OCTAVES, gr.fc[gr.fi], side="right") - 1, 0, 7)), "look": (list(N.LOOKS), gr.li[gr.fi])}
        dn = d.cpu().numpy()
        kpn = kp.cpu().numpy()
        for fam, (names, ix) in cls.items():
            q = ix[kpn]
            log(f"      {fam}: " + "; ".join(f"{nm} {dn[q == b].mean():+.4f}/{np.median(np.abs(dn[q == b])):.4f}" for b, nm in enumerate(names) if (q == b).any()))
        if a.draws:
            Dr = surface_draws(sfc, gr, E, dev, a.draws)
            mean, se = Dr.mean(0), Dr.std(0) / math.sqrt(a.draws)
            z = ((mean - Rf) / se)[kp]
            pooled = "; ".join(f"{l} {10 * math.log10(float(mean[kp & torch.as_tensor(gr.li[gr.fi] == li, device=dev)].sum() / Rf[kp & torch.as_tensor(gr.li[gr.fi] == li, device=dev)].sum())):+.4f} dB"
                               for li, l in enumerate(N.LOOKS))
            log(f"      {a.draws} draws against the reference: per cell the mean off by {float(z.mean()):+.3f} standard errors on average (rms {float(z.pow(2).mean().sqrt()):.3f}; "
                f"|z|^2 of noise is exponential, so the ratio is skewed with 32 draws), the mean's own scatter {float((10 * torch.log10(1 + se / mean))[kp].median()):.3f} dB at "
                f"the median cell; pooled over the kept cells of each look, the draws' level over the reference: {pooled}")


def cmd_batch(a, log):
    """The six windows one after another, forward and gradient each (the card's queue kept full: no synchronisation between windows)."""
    dev = N.dev_()
    gr = grid(dev)
    fl = torch.as_tensor(gr.floor(10 ** (FLOOR / 10)), device=dev)
    w = torch.as_tensor(cell_weights(gr), device=dev)
    kw = dict(share=a.share, N=a.nterms, spread=not a.nospread, fused=a.fused, edge_sd=a.edge_sd)
    E_ = engine(dev)
    items = []
    for i in range(6):
        name, pid, t0, _ = six()[i]
        src = window_sources(pid, t0)
        Y = gr.from_engine(E_.audio(M.audio(None, M.M1, pid, t0, 0))).double()
        E_._cache.clear()
        items.append((ev.params(src, dev, grad=True), Y))
    evl = ev.Evaluator(gr, gr.floor(10 ** (FLOOR / 10)), **kw)

    def one(p, Y, sample):
        pl = evl.plan(p)
        ww = w
        if sample:
            _, wt, tiles = ev.sample_tiles(gr, sample, np.random.randint(1 << 30))
            pl = ev.restrict(pl, gr, tiles)
            ww = w * wt
        El = evl.levels_grad(p, pl)
        c, G = is_cost(El.detach().double(), Y, fl, ww)
        El.backward(G.float())
    for sample in (0.0, a.sample or 0.2):
        for p, Y in items:
            one(p, Y, sample)
        torch.cuda.reset_peak_memory_stats()
        t = sync()
        for p, Y in items:
            one(p, Y, sample)
        tt = sync() - t
        log(f"   the six windows back to back, forward and gradient, {'every cell' if not sample else f'a share {sample} of the tiles'}: {tt:.3f} s, "
            f"{tt / 6:.3f} s a window on average (peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB)")


def cmd_tails(a, log):
    """Where the evaluator's misses lie (the run `final`): the cells far under the reference and those over 1 dB, by look, octave and time since
    the latest onset; before an onset (the Engine's truncated Gaussian) or after it."""
    gr = grid(torch.device("cpu"))
    fl = torch.as_tensor(gr.floor(10 ** (FLOOR / 10)))
    kp = torch.as_tensor(kept(gr))
    log(f"== where the misses lie ({now()}; scripts/spec_eval_proto.py tails; run {a.tag}) ==")
    for i in range(6):
        name, pid, t0, _ = six()[i]
        src = window_sources(pid, t0)
        R = torch.load(SCR + f"ref_{i}.pt")["A"]
        E = torch.load(SCR + f"eval_{a.tag}_{i}.pt")
        m = kp & (R > fl)
        d = 10 * torch.log10(E.clamp(min=1e-300) / R)
        on = np.sort(np.array([s["on"] for s in src.strikes]))
        nxt = np.searchsorted(on, gr.t, side="left")
        to_next = np.where(nxt < len(on), on[np.minimum(nxt, len(on) - 1)] - gr.t, np.inf)
        before = torch.as_tensor(to_next < 6 * gr.sd[gr.fi] + 0.002)
        far = m & (d < -10)
        big = m & (d.abs() > 1)
        cnt = lambda q: int(q.sum())
        lk = lambda q: ", ".join(f"{l} {cnt(q & torch.as_tensor(gr.li[gr.fi] == li))}" for li, l in enumerate(N.LOOKS))
        log(f"   {i} {name}: of {cnt(m)} cells over the floor, {cnt(far)} more than 10 dB under the reference ({cnt(far & before)} of them within 6 sd + 2 ms "
            f"before an onset; by look {lk(far)}); {cnt(big)} beyond 1 dB either way ({cnt(big & before)} before an onset; by look {lk(big)}; mean "
            f"{float(d[big].mean()):+.1f} dB)")


def cmd_note(a, log):
    log(a.text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--only", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--text", default="")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--share", type=float, default=0.01)
    ap.add_argument("--nterms", type=int, default=12)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=1 << 20)
    ap.add_argument("--nospread", action="store_true")
    ap.add_argument("--scale", type=int, default=None)
    ap.add_argument("--fullgrad", action="store_true")
    ap.add_argument("--nograd", action="store_true")
    ap.add_argument("--draws", type=int, default=0)
    ap.add_argument("--sample", type=float, default=0.0)
    ap.add_argument("--edge_sd", type=float, default=ev.EDGE_SD)
    ap.add_argument("--fused", type=int, default=0, nargs="?", const=1)
    ap.add_argument("--seeds", type=lambda x: [int(v) for v in x.split(",")], default=None)
    a, rest = ap.parse_known_args()
    log = C.logger(OUT + "log.txt")
    globals()["cmd_" + a.cmd](a, log)


if __name__ == "__main__":
    main()

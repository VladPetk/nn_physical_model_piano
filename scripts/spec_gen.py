"""Step 2 of the loss redesign (2026-12-13): Pianoteq's Steinway single notes made from learnt numbers only (pianonn/spec_gen.py), fitted with the
loudness loss through pianonn/spec_eval.py; runs/spec_gen/<run>/log.txt.

    python scripts/spec_gen.py cut            # A: the Engine's filter cut at 4 and 6 sf on real takes
    python scripts/spec_gen.py check          # B: the generator's and the drawer's known answers
    python scripts/spec_gen.py fitc ...       # C: free numbers on the 12 keys
    python scripts/spec_gen.py images RUN     # A: the images (the mirror at -f) on a fitted model
    python scripts/spec_gen.py onset RUN      # A: a known change for the loss (an onset moved 3 ms against a level moved 1 dB)
    python scripts/spec_gen.py fitd ...       # D: the network on all 88 keys
    python scripts/spec_gen.py read RUN       # E: the three-column read
    python scripts/spec_gen.py listen RUN     # E: the listening set (samples/gen_notes/)

Set PIANONN_TAKES=data/pianoteq/steinway_d_dry (done here before any import that reads it); the scaffold is runs/spec_notes/scaffold74f.
"""
import argparse
import math
import os
import sys
import time

os.environ["PIANONN_TAKES"] = "data/pianoteq/steinway_d_dry"
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
import spec_notes as N  # noqa: E402
from pianonn import spec_cost, spec_eval as ev, spec_gen as sg, spec_loss as sl, spec_model as sm  # noqa: E402
import spec_audit as AU  # noqa: E402

SR = sm.SR
SCAFFOLD = "runs/spec_notes/scaffold74f"
RUNS = "runs/spec_gen/"
SCR = "scratch/spec_gen/"
FLOOR = -74.0
REG7 = ("before", "0-10 ms", "10-40 ms", "40-600 ms", "0.6 s-up", "0-150 ms after up", "later")
now = lambda: time.strftime("%Y-%m-%d %H:%M")
dB = lambda x: 10 * np.log10(np.maximum(x, 1e-30))
tic = time.perf_counter


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return tic()


def regions7(t, on, up):
    """[n] 0..6 (REG7) for cell times t (s) of a clip whose note-on is at `on` and key-up at `up` (s)."""
    u = t - on
    return np.where(u < 0, 0, np.where(u < 0.010, 1, np.where(u < 0.040, 2, np.where(u < 0.6, 3, np.where(t < up, 4, np.where(t < up + 0.150, 5, 6))))))


def setup_scaffold():
    sm.set_scaffold(SCAFFOLD)


# ---------------------------------------------------------------- A: the filter cut on real takes

def cmd_cut(a):
    log = C.logger(RUNS + "cut/log.txt")
    dev = N.dev_()
    setup_scaffold()
    vels = (30, 60, 100, 127)
    log(f"== A1 the Engine's filter cut on real takes ({now()}; scripts/spec_gen.py cut) ==")
    log(f"   keys {N.KEYS12} x velocities {vels} x takes 0-2 (main set, 6 s held, left channel, carried to the takes' common time as spec_notes.main_takes), "
        f"white noise at {FLOOR:g} dBFS (seed per take); the three looks {N.LOOKS}; the recording's levels with each Gaussian cut at +-4 sf (SUPPORT, today's) and +-6 sf "
        "(spec_loss.Engine(support=6)); cells kept as the single-note code keeps them (Setup.keep)")
    log("   expectation (written before the run): the wider cut changes cells only where a hard onset sits in a filter's ringing (before the strike, the first 10 ms), "
        "under 1 % of the cells over the floor by more than 0.5 dB; region medians within 0.1 dB")
    S = N.Setup(dev)
    E6 = sl.Engine(S.looks, N.T, dev, support=6.0)
    fl = S.floor(FLOOR)
    keep = torch.as_tensor(S.keep, device=dev)
    rg = regions7(S.t, N.PRE / SR, (N.PRE + N.HOLD) / SR)
    rg_t = torch.as_tensor(rg, device=dev)
    nb = 3 * 7 * 8
    base = torch.as_tensor((S.li * 7 + rg) * 8 + S.oct, device=dev)
    tm = {4: [], 6: []}
    rows = []                                   # per take: dB(A6/A4) per cell over the floor, its region
    B = {4: np.zeros((len(N.KEYS12), len(vels), 3, nb)), 6: np.zeros((len(N.KEYS12), len(vels), 3, nb))}
    cnt = np.zeros((len(N.KEYS12), len(vels), nb))
    for ki, k in enumerate(N.KEYS12):
        for vi, v in enumerate(vels):
            ys = np.stack([y + N.noise(N.T, FLOOR, [k, v, t, 74]) for t, y in enumerate(N.main_takes(k, v))])
            clean = np.stack(N.main_takes(k, v))
            t0 = sync()
            A4 = S.levels(ys)
            tm[4].append(sync() - t0)
            t0 = sync()
            a6 = E6.audio(ys)
            A6 = torch.cat([v_.reshape(3, -1) for li in sorted(a6) for v_ in a6[li]], 1)
            tm[6].append(sync() - t0)
            a6c = E6.audio(clean)
            C6 = torch.cat([v_.reshape(3, -1) for li in sorted(a6c) for v_ in a6c[li]], 1)
            over = keep[None] & (C6 > fl[None])
            for t in range(3):
                m = over[t]
                rows.append((dB((A6[t][m] / A4[t][m]).cpu().numpy()), rg[m.cpu().numpy()]))
            on = keep & (C6.mean(0) > fl)
            b = base[on]
            cnt[ki, vi] = torch.bincount(b, minlength=nb).cpu().numpy()
            for sup, A in ((4, A4), (6, A6)):
                for t in range(3):
                    B[sup][ki, vi, t] = torch.bincount(b, (A[t] / (fl + 1e-30))[on].double(), minlength=nb).cpu().numpy()
        log(f"   key {k} read")
    d = np.concatenate([r[0] for r in rows])
    r = np.concatenate([r[1] for r in rows])
    log(f"   cells over the floor (the clean take at 6 sf over the floor's expected level), all takes: n {len(d)}; moved by more than 0.5 dB: {int((np.abs(d) > 0.5).sum())} "
        f"({100 * np.mean(np.abs(d) > 0.5):.2f} %), by more than 3 dB {int((np.abs(d) > 3).sum())}")
    log("   by region: n, median of dB(6 sf / 4 sf) signed, mean, |.| 99 % point, largest |.|, cells beyond 0.5 dB (and their median signed move)")
    worst = 0.0
    for g, nm in enumerate(REG7):
        x = d[r == g]
        if not len(x):
            continue
        big = x[np.abs(x) > 0.5]
        worst = max(worst, abs(float(np.median(x))))
        log(f"      {nm:18s} n {len(x):8d}: median {np.median(x):+.4f}, mean {np.mean(x):+.4f}, 99 % {np.quantile(np.abs(x), 0.99):.3f}, max {np.abs(x).max():.2f}; "
            f"beyond 0.5 dB {len(big)}" + (f" (median {np.median(big):+.2f})" if len(big) else ""))
    log("   takes against each other (bins key x velocity x look x region x octave with 20 or more cells; take 2 against the mean of takes 0-1, the mean of A / floor per bin): |dB| median, 90 % point")
    for g, nm in enumerate(REG7):
        out = []
        for sup in (4, 6):
            R = B[sup] / np.maximum(cnt[:, :, None], 1)
            R = R.reshape(R.shape[:3] + (3, 7, 8))[..., g, :]
            n = cnt.reshape(cnt.shape[:2] + (3, 7, 8))[..., g, :]
            m = n >= 20
            x = (dB(R[:, :, 2]) - dB(R[:, :, :2].mean(2)))[m]
            out.append(f"{sup} sf: n {int(m.sum())} {np.median(np.abs(x)):.3f} / {np.quantile(np.abs(x), 0.9):.3f}" if m.sum() else f"{sup} sf: -")
        log(f"      {nm:18s} " + ";  ".join(out))
    log(f"   time for the recording's side (3 takes of 10 s, the three looks): 4 sf {np.median(tm[4]) * 1e3:.0f} ms, 6 sf {np.median(tm[6]) * 1e3:.0f} ms (median of {len(tm[4])})")
    use = worst > 0.1
    log(f"   READ: the largest region median moves {worst:.4f} dB: " + ("over 0.1 dB, so the recording's side in this work is read at 6 sf" if use else "within 0.1 dB, so the recording's side stays at 4 sf (today's)"))


# ---------------------------------------------------------------- data: takes in slots

_REL2 = {}


def load_take(set_, k, v, take, hold):
    """[SEG] float64: a take with its note-on at sg.PRE (the main set carried to the takes' common time as spec_notes.main_takes; the release sets as
    they are: their hammer's jitter at velocities 40-90 is under 0.1 ms, spec_model.Repeat)."""
    y = np.zeros(sg.SEG)
    if set_ == "main":
        x = N.main_takes(k, int(v))[take]
        y[:len(x)] = x
        return y
    if set_ == "release":
        x = N.load("release", k, int(v), take, hold, sg.SEG)
        return x
    import spec_rel as SRL
    x = SRL.load2(set_, k, int(v), take, hold)
    a = sg.PRE - sm.LEAD
    n = min(len(x), sg.SEG - a)
    y[a:a + n] = x[:n]
    return y


def take_seed(set_, k, v, take, hold):
    return [k, int(v), take, int(round(1000 * hold)), sum(map(ord, set_)) % 1000, 74]


def rec_levels(G, clip, cache=None):
    """[ntakes, n] float32: the clip's takes with the floor's noise, through the Engine."""
    key = (clip.key, clip.vel, clip.hold, tuple(clip.takes))
    if cache is not None and key in cache:
        return cache[key]
    ys = np.stack([load_take(s, clip.key, clip.vel, t, clip.hold) + N.noise(sg.SEG, FLOOR, take_seed(s, clip.key, clip.vel, t, clip.hold)) for s, t in clip.takes])
    A = G.levels(ys)
    if cache is not None:
        cache[key] = A
    return A


# ---------------------------------------------------------------- today's model, rendered

def today_members(kd, v, hold, T=sg.SEG, start=True, release=True, dev=None, wave=True):
    """([M, T] float64 the members' whole waveforms of today's model (scaffold74f: modes with the 1 ms rise, the damper's law with the modes' own decay
    stopped, the start with the key let go, the release's own sound), the note-on at sg.PRE; [M] weights). start/release False: those parts left out
    (release False: no key-up at all)."""
    dev = dev or torch.device("cuda")
    h = int(round(hold * SR))
    S = sm.Strikes([kd.k], [v], [0], [h])
    P, s = sm.repeat(sm.Params([kd.k], torch.device("cpu")), S)
    a, st, w, d, sh = P.mu[0], P.start_m[0], np.asarray(P.weight[0], float), int(s.on[0]), int(P.start_shift[0])
    end = int(s.end[0]) if release else 1 << 40
    on = sg.PRE + d
    tau = torch.arange(T, device=dev, dtype=torch.float64) - on
    tz = tau.clamp(min=0)
    be, ov = tz.clamp(max=end), (tz - end).clamp(min=0)
    rise = torch.where(tz < sm.RISE_N, .5 * (1 - torch.cos(math.pi * tz / sm.RISE_N)), torch.ones_like(tz)) * (tau >= 0)
    D = kd.damper
    r, wq = torch.as_tensor(kd.rate / SR, device=dev), torch.as_tensor(2 * np.pi * kd.f / SR, device=dev)
    cl = np.array([kd.clusters.index(c) for c in kd.cl])
    A = torch.as_tensor(a, dtype=torch.complex128, device=dev)
    out = torch.zeros((len(A), T), dtype=torch.float64, device=dev)
    law = release and D is not None and D.law is not None
    if law:
        o = ov.cpu().numpy()
        if D.lh is not None:
            c = D.curve(h)
            Gc = torch.as_tensor(np.stack([np.interp(o, D.knots, x.real) for x in c]), device=dev)
            Ph = torch.as_tensor(np.stack([np.interp(o, D.knots, x.imag) for x in c]), device=dev)
        else:
            g = 20 * np.log10(sum(q * np.exp(D.law[j]) for j, q in D.parts(h)) + 1e-30)
            Gc = torch.as_tensor(np.stack([np.interp(o, D.knots, x) for x in g]) * sg.LN, device=dev)
            Ph = torch.zeros_like(Gc)
    for b in range(0, len(r), 96):
        q = slice(b, b + 96)
        lg = -r[q, None] * (be if law else tz)[None] + (Gc[cl[q]] if law else 0.0)
        ph = torch.remainder(wq[q, None] * tz[None], 2 * math.pi) + (Ph[cl[q]] if law else 0.0)
        out += (A[:, q] @ torch.polar(torch.exp(lg), ph)).real
    out = out * rise
    if start:
        W = torch.as_tensor(st, device=dev, dtype=torch.float64)
        L = W.shape[-1]
        if release and D is not None and end < L:
            g, kk = D.start_gains(np.arange(L) - sm.LEAD + sh - end, h)
            W = W * torch.as_tensor(g, device=dev) + D.knock(W) * torch.as_tensor(kk, device=dev)
        W = W.sum(1)
        a0 = on - sm.LEAD + sh
        lo, hi = max(a0, 0), min(a0 + L, T)
        if hi > lo:
            out[:, lo:hi] += W[:, lo - a0:hi - a0]
    if release and wave and D is not None:
        wv = D.off(h, v)
        a0 = sg.PRE + h
        n = min(len(wv), T - a0)
        if n > 0:
            out[:, a0:a0 + n] += torch.as_tensor(wv[:n], device=dev)
    return out, w


def today_levels(G, kd, v, hold, **kw):
    """[n] today's model's expected level (the members' weighted mean level of their whole waveforms), no floor."""
    x, w = today_members(kd, v, hold, **kw)
    L = torch.cat([G.levels(x[i:i + 8].cpu().numpy()) for i in range(0, len(x), 8)])
    return (L.double() * torch.as_tensor(w / w.sum(), device=L.device)[:, None]).sum(0)


def analytic_levels(G, x):
    """[C, n] the levels of the analytic signals x [C, T] (complex; x / 2 filtered: no images), float64."""
    n = G.E.n
    X = torch.fft.fft(torch.as_tensor(x) / 2, n)[:, :n // 2 + 1]
    out = {}
    for li, l in enumerate(G.E.looks):
        out[li] = [G.E.post(G.E.band(X, n, li, gi), li, gi) for gi in range(len(l.groups))]
    return torch.cat([v.reshape(len(x), -1) for li in sorted(out) for v in out[li]], 1)[:, G.e2g]


def today_modes_analytic(kd, v, dev, T=sg.SEG):
    """([M, T] complex128 the members' modes with today's rise, analytic, no key-up; [M] weights)."""
    S = sm.Strikes([kd.k], [v], [0], [1 << 40])
    P, s = sm.repeat(sm.Params([kd.k], torch.device("cpu")), S)
    a, w, d = P.mu[0], np.asarray(P.weight[0], float), int(s.on[0])
    tau = torch.arange(T, device=dev, dtype=torch.float64) - (sg.PRE + d)
    tz = tau.clamp(min=0)
    rise = torch.where(tz < sm.RISE_N, .5 * (1 - torch.cos(math.pi * tz / sm.RISE_N)), torch.ones_like(tz)) * (tau >= 0)
    lam = torch.as_tensor((-kd.rate + 2j * np.pi * kd.f) / SR, device=dev)
    A = torch.as_tensor(a, dtype=torch.complex128, device=dev)
    out = torch.zeros((len(A), T), dtype=torch.complex128, device=dev)
    for b in range(0, len(lam), 64):
        q = slice(b, b + 64)
        out += A[:, q] @ torch.exp(lam[q, None] * tz[None])
    return out * rise, w


def statics(keys, scheme):
    return {k: sg.KeyStatic(k, scheme) for k in keys}


# ---------------------------------------------------------------- B: known answers

def cmd_check(a):
    log = C.logger(RUNS + "check/log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    G7 = sg.Grids(dev, FLOOR, support=7.0)
    sfc = G.g1.sf[G.fi]
    nyq = torch.as_tensor((G.fc + 4 * sfc > SR / 2) | (G.fc - 4 * sfc < 0), device=dev)   # filters whose Gaussian (to 4 sf) passes Nyquist or 0 Hz: the Engine cuts them there
    log(f"== B the generator's known answers ({now()}; scripts/spec_gen.py check) ==")
    # ---- B1: flat curves (today's rise), no body, no noise, no key-up: today's model without its start and release
    vels = (30, 60, 100)
    log(f"   B1: keys {N.KEYS12} x velocities {vels}: the generated model with today's 1 ms rise as its curve (knots every 1/12 ms to 1 ms, then 0 dB), no body, "
        "no noise, the key never let up, against today's members' modes with the rise (analytic, filtered by the Engine, the members' weighted mean level), "
        "nothing of today's start or release; the reference filtered at +-7 sf (the Engine's own +-4 sf rings before a hard onset: A1, eval_check2); the cells kept and over the floor; "
        "mark (step 1's): median |dB| <= 0.1, no region's mean beyond 0.3 dB. Apart: the filters whose Gaussian reaches Nyquist or 0 Hz within 4 sf (the Engine cuts them there, so "
        f"before an onset its response decays as a power, not as a Gaussian; the evaluator takes the whole Gaussian): {int(nyq.sum())} of {G.n} cells of a slot. Regions here from the modes' onset")
    log("   expectation (written before the run): median |dB| 0.002-0.02, the onset's first cells within 0.3 dB")
    keep = torch.as_tensor(G.keep(sg.SEG / SR), device=dev)
    allx, allr, alln, allrn, allf = [], [], [], [], []
    for k in N.KEYS12:
        st = statics([k], "rise")
        nums = sg.Free(st, np.array([100.0]), np.array([10.0]), dev, body_db=-300)
        for v in vels:
            clip = sg.Clip(k, v, 1000.0, [], t_end=sg.SEG / SR)
            with torch.no_grad():
                E, ctx = sg.model_levels(G, sg.Batch([clip], st, 1), nums, grad=False, body=False, noise=False)
            rg = regions7(G.t, sg.PRE / SR + ctx["tf"][0]["ham"], 1e9)
            x, w = today_modes_analytic(st[k].kd, v, dev)
            R = (analytic_levels(G7, x) * torch.as_tensor(w / w.sum(), device=dev)[:, None]).sum(0)
            m = keep & (R > G.floor) & ~nyq
            mn = keep & (R > G.floor) & nyq
            dn = dB(((E[0][mn] + G.floor[mn]) / (R[mn] + G.floor[mn])).cpu().numpy())
            alln.append(dn)
            allrn.append(rg[mn.cpu().numpy()])
            d = dB((E[0][m] / R[m]).cpu().numpy())
            dfl = dB(((E[0][m] + G.floor[m]) / (R[m] + G.floor[m])).cpu().numpy())
            allf.append(dfl)
            allx.append(d)
            allr.append(rg[m.cpu().numpy()])
            log(f"      key {k} v{v}: n {m.sum().item()} cells, median |dB| {np.median(np.abs(d)):.4f}, mean {d.mean():+.4f}, 99 % {np.quantile(np.abs(d), 0.99):.3f}, max {np.abs(d).max():.2f}")
    d, r = np.concatenate(allf), np.concatenate(allr)
    log(f"   B1 all, the floor added to both sides (as the loss reads a cell): median |dB| {np.median(np.abs(d)):.4f}, 99 % {np.quantile(np.abs(d), 0.99):.3f}, max {np.abs(d).max():.2f}; by region (mean, median |.|, 99 %, n): " + "; ".join(
        f"{REG7[g]} {d[r == g].mean():+.4f} {np.median(np.abs(d[r == g])):.4f} {np.quantile(np.abs(d[r == g]), 0.99):.3f} {int((r == g).sum())}" for g in range(7) if (r == g).any()))
    d, r = np.concatenate(allx), np.concatenate(allr)
    log(f"   B1 all, levels alone (cells where the evaluator reads 0: {int((d < -200).sum())}; the reference within 0.5 dB of the floor there: the Engine's Gaussian cut at Nyquist or 0 Hz rings before the onset): median |dB| {np.median(np.abs(d)):.4f}, 99 % {np.quantile(np.abs(d), 0.99):.3f}; by region (mean, median |.|, 99 %, n): " + "; ".join(
        f"{REG7[g]} {d[r == g].mean():+.4f} {np.median(np.abs(d[r == g])):.4f} {np.quantile(np.abs(d[r == g]), 0.99):.3f} {int((r == g).sum())}" for g in range(7) if (r == g).any()))
    d, r = np.concatenate(alln), np.concatenate(allrn)
    log(f"   B1 the filters cut at Nyquist or 0 Hz apart (the floor added): n {len(d)}, median |dB| {np.median(np.abs(d)):.4f}; by region (mean, median |.|, n): " + "; ".join(
        f"{REG7[g]} {d[r == g].mean():+.3f} {np.median(np.abs(d[r == g])):.4f} {int((r == g).sum())}" for g in range(7) if (r == g).any()))


# ---------------------------------------------------------------- the fit

LR = dict(bc=0.3, ham=2e-4, bon=2e-4, ud=2e-4, sl=2e-3, gn=0.2, cdb=0.3, crad=0.03, bs=0.3, bu=0.3, ns=0.3, nu=0.3, ldb=0.3, lrad=0.03, bf=0.2, blr=0.02,
          tau=0.03, dn=0.1, bps=0.05, bpu=0.05, tap=0.03, tab=0.03, rn=0.03, ra=0.03, bt=0.03, bn=0.03,
          bk=0.3, bkp=0.05, bg=0.3, btl=0.03)
TIMES = ("ham", "bon", "up", "nd")          # nd: the strike noise's delay (new form)
FD_DT = 2e-4                 # s: the step of the finite differences for the times


def kind(name):
    for k in sorted(LR, key=len, reverse=True):
        if name.startswith(k):
            return k
    return name


LR_NET = dict(net=1e-3, vec=1e-2, resid=2e-2)        # resid: the tables per key, in the network's raw units (10 dB, 1 ms, 1 rad)


def make_opt(nums, lr_scale=1.0):
    groups = {}
    for n, q in nums.p.items():
        groups.setdefault(kind(n), []).append(q)
    gl = [dict(params=v, lr=LR[k] * lr_scale, base=LR[k] * lr_scale, name=k) for k, v in groups.items()]
    if isinstance(nums, sg.Net):
        net = list(nums.curve.parameters()) + list(nums.strike.parameters()) + list(nums.keyh.parameters())
        gl += [dict(params=net, lr=LR_NET["net"] * lr_scale, base=LR_NET["net"] * lr_scale, name="net"),
               dict(params=[nums.ek, nums.up], lr=LR_NET["vec"] * lr_scale, base=LR_NET["vec"] * lr_scale, name="vec"),
               dict(params=[nums.bf], lr=LR["bf"] * lr_scale, base=LR["bf"] * lr_scale, name="bf"),
               dict(params=[nums.blr], lr=LR["blr"] * lr_scale, base=LR["blr"] * lr_scale, name="blr")]
        if len(nums.r):
            gl.append(dict(params=list(nums.r.parameters()), lr=LR_NET["resid"] * lr_scale, base=LR_NET["resid"] * lr_scale, name="resid"))
    return torch.optim.Adam(gl, betas=(0.9, 0.99))


class Data:
    """The clips' recording levels (cached on the CPU) and weights."""

    def __init__(self, G, clips):
        self.G, self.clips = G, clips
        self.cache = {}
        self.wk = {}

    def put(self, c, ys):
        """Takes given as audio [ntakes, SEG] (a plant) in place of the files."""
        self.cache[(c.key, c.vel, c.hold, tuple(c.takes))] = self.G.levels(ys).cpu()

    def A(self, c):
        key = (c.key, c.vel, c.hold, tuple(c.takes))
        if key not in self.cache:
            self.cache[key] = rec_levels(self.G, c).cpu()
        return self.cache[key].to(self.G.dev)

    def w(self, c):
        key = round(c.t_end, 4)
        if key not in self.wk:
            self.wk[key] = self.G.w * torch.as_tensor(self.G.keep(c.t_end), device=self.G.dev)
        return self.wk[key]


THIN = None                  # (N, offset) inside a fit's step (fit's thin): the late patches one group in N, that group's cost x N; None: every cell
THIN_FROM = 0.6              # s after the note-on: a patch (P cells of one filter) whose first cell is at or after it is late
_thin_cache = {}


def thin_masks(G, N, P):
    """([n] bool the late cells, [n] int each cell's group of N): a patch is P consecutive cells of one filter (pooled_cost's), late when its first
    cell is THIN_FROM or more after the note-on; groups ((patch + 7 x filter) mod N) so a group spreads over time and frequency."""
    key = (N, P)
    if key not in _thin_cache:
        ci = np.asarray(G.g1.ci)
        fi = np.asarray(G.fi)
        p0 = (ci // P) * P
        t0 = p0 * G.g1.hop[fi] / SR
        late = t0 >= sg.PRE / SR + THIN_FROM
        grp = ((ci // P) + 7 * fi) % N
        _thin_cache[key] = (torch.as_tensor(late, device=G.dev), torch.as_tensor(grp, device=G.dev))
    return _thin_cache[key]


def thin_on(G, N, off):
    """Set the thinned cells for one step (THIN, and the noise's cells sg.THIN_MASK); thin_on(G, 0, 0) clears both."""
    global THIN
    if N and N > 1:
        P_ = int(COST.split(":")[1]) if ":" in COST else 4
        late, grp = thin_masks(G, N, P_)
        THIN = (N, off % N)
        key = (N, P_, off % N)
        if key not in _thin_cache:
            _thin_cache[key] = ~late | (grp == off % N)
        sg.THIN_MASK, sg.THIN_KEY = _thin_cache[key], key
    else:
        THIN = None
        sg.THIN_MASK, sg.THIN_KEY = None, None


COST = "is"                  # "logsq:16" etc.: the test of the cost's two sides (sg.pooled_cost); nothing uses it unless a command sets it


def batch_cost(G, D, clips, statics_, nums, grad=True, shift=None, parts=None, held=None):
    """(the cost per clip [B] (sum over its takes and cells), the total weight per clip [B], ctx)."""
    b = sg.Batch(clips, statics_, nums.M)
    if COST.startswith("chance"):                           # "chance:P": the bias from each patch's own variance (pianonn/spec_cost.py); ctx["held"] the
        P_ = int(COST.split(":")[1])                        # bias used, held= an earlier pass's (the times' differences)
        ws = []
        for c in clips:
            w = D.w(c)
            if THIN is not None:
                late, grp = thin_masks(G, THIN[0], P_)
                ws.append([(w * ~late, 1.0), (w * (late & (grp == THIN[1])), float(THIN[0]))])
            else:
                ws.append([(w, 1.0)])
        cost, bias, ctx = spec_cost.clips_cost(G, b, nums, [D.A(c) for c in clips], ws, P_, shift, grad, held)
        ctx["held"] = bias
        return cost, torch.stack([D.w(c).double().sum() * len(c.takes) for c in clips]), ctx
    if COST.startswith(("logsqc", "logsqk")) and parts is None:
        parts = {}
    E, ctx = sg.model_levels(G, b, nums, shift=shift, grad=grad, parts=parts)
    E = E + G.floor[None]
    out, wt = [], []
    for i, c in enumerate(clips):
        Ai = D.A(c)
        w = D.w(c)
        if THIN is not None:                                # the early patches whole, the late ones one group in N, that group's cost x N
            late, grp = thin_masks(G, THIN[0], int(COST.split(":")[1]) if ":" in COST else 4)
            ws = [(w * ~late, 1.0), (w * (late & (grp == THIN[1])), float(THIN[0]))]
        else:
            ws = [(w, 1.0)]
        tot = 0.0
        for w_, f_ in ws:
            if COST != "is":                                # COST "kind:P" (sg.pooled_cost)
                kd_, P_ = COST.split(":")
                S = ((parts["noise"][i:i + 1] + G.floor[None]) / E[i:i + 1]).detach() if kd_ in ("logsqc", "logsqk") else None
                tot = tot + f_ * sg.pooled_cost(Ai[None], E[i:i + 1], w_[None], G.fi_t, G._ci_t(), kd_, int(P_), S)[0]
            else:
                tot = tot + f_ * sg.is_cost(Ai[None], E[i:i + 1], w_[None])[0]
        out.append(tot)
        wt.append(w.double().sum() * len(c.takes))
    return torch.stack(out), torch.stack(wt), ctx


def prior_shape(nums, lam, sd_step=6.0, sd_hz=20.0):
    """lam x sum over the curves of ((dB change from knot to knot) / sd_step)^2 / 2 + ((the turn's change / (2 pi x the knots' spacing)) / sd_hz)^2 / 2:
    a curve's steps and the frequency shift a turn implies (the fit used fast turns to move a partial's energy to other frequencies)."""
    out = 0.0
    for k, ks in nums.st.items():
        K = str(k)
        dt = torch.as_tensor(np.diff(ks.kt, axis=1), dtype=F64_, device=nums.dev)[:, None, :]
        ok = (dt > 0).double()
        d_db = torch.diff(nums.p["cdb" + K], dim=2)
        d_hz = torch.diff(nums.p["crad" + K], dim=2) / (2 * math.pi * dt.clamp(min=1e-6))
        out = out + ((d_db / sd_step) ** 2 * ok).sum() + ((d_hz / sd_hz) ** 2 * ok).sum()
    return lam * out / 2


F64_ = torch.float64


def prior_cost(nums, lam, sd_db=10.0, sd_rad=2.0):
    """lam x sum (x / sd)^2 / 2 over the curves' dB and turn (pulled to 0: the members as they are)."""
    if lam <= 0:
        return torch.zeros((), dtype=torch.float64, device=nums.dev)
    out = 0.0
    for n, q in nums.p.items():
        if n.startswith("cdb"):
            out = out + (q ** 2).sum() / sd_db ** 2
        elif n.startswith("crad"):
            out = out + (q ** 2).sum() / sd_rad ** 2
    return lam * out / 2


def fit(G, D, clips, statics_, nums, log, steps, bsize, lam=0.0, val=None, seed=0, lr_scale=1.0, every=25, fd=3, stall=None, budget_s=None,
        freeze=(), prior=None, plateau=None, halvings=3, save=None, thin=0):
    """Adam on the numbers over random batches of clips. The objective: (the cost summed over all the clips' takes and cells + the prior) / the clips'
    total weight; a batch stands for the whole by len(clips) / len(batch). The times by central differences (FD_DT). Every `every` steps the cost per
    weighted cell of the fitted clips and of val; stops at `steps`, at a stall of val (no fall over `stall` checks: the best numbers kept) or at the
    time budget (s). prior: a function nums -> the prior's cost (None: prior_cost(nums, lam)). thin N > 1: each step's cost (and its time differences)
    on the early patches and one group in N of the late ones (thin_masks; the group's cost x N), the group rotated step by step; the reads every
    `every` steps on every cell."""
    opt = make_opt(nums, lr_scale)
    for g in opt.param_groups:
        if g["name"] in freeze:
            g["lr"] = 0.0
    W = sum(float(D.w(c).double().sum()) * len(c.takes) for c in clips)
    rng = np.random.default_rng(seed)
    hist = []
    t0 = sync()
    best = (math.inf, None, 0)
    good, good_it = None, 0
    cuts, last_cut = 0, 0
    for it in range(steps + 1):
        if it % every == 0 or it == steps:
            tr = read_cost(G, D, clips if len(clips) <= 300 else [clips[i] for i in np.random.default_rng(1).choice(len(clips), 300, replace=False)], statics_, nums, bsize)
            vc = read_cost(G, D, val, statics_, nums, bsize) if val else float("nan")
            hist.append((it, tr, vc, sync() - t0))
            log(f"      step {it}: cost a cell fitted {tr:.5f}, held back {vc:.5f}; {sync() - t0:.0f} s")
            if not math.isfinite(tr):
                torch.save({k: v.detach().cpu() for k, v in nums.state_dict().items()}, SCR + "bad_numbers.pt")
                if good is not None:
                    nums.load_state_dict(good)
                log(f"      the cost is not finite: the numbers saved to {SCR}bad_numbers.pt, the last finite ones (step {good_it}) put back; stopped")
                break
            good, good_it = {k: v.detach().clone() for k, v in nums.state_dict().items()}, it
            if val:
                if vc < best[0] - 1e-6:
                    best = (vc, {k: v.detach().clone() for k, v in nums.state_dict().items()}, it)
                    if save:
                        save(nums)
                elif plateau and it - best[2] >= plateau * every and it - last_cut >= plateau * every:
                    if cuts >= halvings:
                        log(f"      stalled: the held-back cost has not fallen since step {best[2]} after {cuts} halvings of the step")
                        break
                    cuts += 1
                    last_cut = it
                    for g in opt.param_groups:
                        g["base"] *= 0.5
                    log(f"      the held-back cost has not fallen since step {best[2]}: the step halved ({cuts})")
                elif stall and not plateau and it - best[2] >= stall * every:
                    log(f"      stalled: the held-back cost has not fallen since step {best[2]}")
                    break
            if (budget_s and sync() - t0 > budget_s) or it == steps:
                if it < steps:
                    log("      stopped at the time budget")
                break
        frac = max(it / max(steps, 1), (sync() - t0) / budget_s if budget_s else 0.0)
        for g in opt.param_groups:                        # the step falls linearly to a tenth over the run (by steps or by the time budget); with
            if g["name"] not in freeze:                   # `plateau` it stays and is halved where the held-back cost stalls
                g["lr"] = g["base"] if plateau else g["base"] * (1 - 0.9 * min(frac, 1.0))
        ix = rng.choice(len(clips), size=min(bsize, len(clips)), replace=False)
        cb = [clips[i] for i in ix]
        sc = len(clips) / len(cb) / W
        opt.zero_grad()
        thin_on(G, thin, it)
        try:
            c, w, ctx = batch_cost(G, D, cb, statics_, nums, grad=True)
            pr = prior(nums, len(clips) / len(cb)) if prior is not None else prior_cost(nums, lam)
            sur = time_grads(G, D, cb, statics_, nums, ctx, sc * fd) if (fd and it % fd == 0) else 0.0   # the times every fd-th step, scaled to match
        finally:
            thin_on(G, 0, 0)
        (c.sum() * sc + pr / W + sur).backward()
        bad = any(q.grad is not None and not torch.isfinite(q.grad).all() for q in nums.parameters())
        if bad:                                           # a step whose gradient is not finite is skipped, and counted
            skipped = locals().get("skipped", 0) + 1
            log(f"      step {it}: the gradient is not finite (cost finite: {bool(torch.isfinite(c).all())}); skipped ({skipped} so far)")
            opt.zero_grad()
            continue
        opt.step()
    if val and best[1] is not None:
        nums.load_state_dict(best[1])
        log(f"      kept the numbers of step {best[2]} (held-back cost {best[0]:.5f})")
    return hist


def time_grads(G, D, clips, statics_, nums, ctx, sc):
    """Central differences of each clip's cost by its hammer, body onset and key-up event (s), times sc, returned as a surrogate sum (time x its
    difference, the difference without a graph) to add to the loss before the one backward pass (the network's times share its graph)."""
    sur = 0.0
    for kd_ in TIMES:
        if not any(torch.is_tensor(t.get(kd_)) and t[kd_].requires_grad for t in ctx["tt"]):
            continue
        with torch.no_grad():
            cp, _, _ = batch_cost(G, D, clips, statics_, nums, grad=False, shift={kd_: FD_DT}, held=ctx.get("held"))
            cm, _, _ = batch_cost(G, D, clips, statics_, nums, grad=False, shift={kd_: -FD_DT}, held=ctx.get("held"))
        g = (cp - cm) / (2 * FD_DT) * sc
        for t, gg in zip(ctx["tt"], g):
            if torch.is_tensor(t[kd_]) and t[kd_].requires_grad:
                sur = sur + (t[kd_] * gg.to(t[kd_].dtype)).sum()
    return sur


def read_cost(G, D, clips, statics_, nums, bsize):
    """The cost per weighted cell over clips (every cell, no gradient)."""
    if not clips:
        return float("nan")
    c_, w_ = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(clips), bsize):
            c, w, _ = batch_cost(G, D, clips[i:i + bsize], statics_, nums, grad=False)
            c_ += float(c.sum())
            w_ += float(w.sum())
    return c_ / w_


# ---------------------------------------------------------------- B2-B4

BODY_PLANT_F = np.array([57.0, 96.0, 125.0, 157.0, 166.0, 208.0, 290.0, 410.0])
BODY_PLANT_R = np.array([8.0, 10.0, 12.0, 9.0, 11.0, 14.0, 16.0, 20.0])


def planted(st, dev, rng, bf=BODY_PLANT_F, br=BODY_PLANT_R):
    """Free numbers with known changes: curves +-3 dB and +-0.3 rad a knot, the hammer 0.5 ms later, the body under it 3 ms earlier, body levels
    about -78 dBFS (strike) and -84 (key-up), noise about 15 dB over the floor's variance for the first 16 ms after the hammer and 5 dB for 40 ms after
    the key-up's event (falling after), the key-up's event 3 ms late, the law moved +-1 dB a knot."""
    nums = sg.Free(st, bf, br, dev)
    T = lambda x, q: torch.as_tensor(np.asarray(x, float), dtype=q.dtype, device=dev)
    with torch.no_grad():
        for n, q in nums.p.items():
            k = kind(n)
            if k == "cdb":
                q += T(rng.normal(0, 3, q.shape), q)
            elif k == "crad":
                q += T(rng.normal(0, 0.3, q.shape), q)
            elif k == "ham":
                q += 0.0005
            elif k == "bon":
                q -= 0.001
            elif k == "bs":
                q.copy_(T(rng.normal(-78, 3, q.shape), q))
            elif k == "bu":
                q.copy_(T(rng.normal(-84, 3, q.shape), q))
            elif k == "ns":
                prof = np.interp(sg.NOISE_KS[1:-1], [0, 0.016, 0.256, 1.0], [15, 15, -5, -20])
                q.copy_(T(prof[None, None, :] + rng.normal(0, 3, q.shape), q))
            elif k == "nu":
                prof = np.interp(sg.NOISE_KU[1:-1], [0, 0.04, 0.32, 1.28], [5, 5, -10, -20])
                q.copy_(T(prof[None, None, :] + rng.normal(0, 3, q.shape), q))
            elif k == "ud":
                q += 0.003
            elif k == "ldb":
                q += T(rng.normal(0, 1, q.shape), q)
    return nums


def cut_mask(G):
    sfc = G.g1.sf[G.fi]
    return (G.fc + 4 * sfc > SR / 2) | (G.fc - 4 * sfc < 0)


def region_line(d, r, fmt="{:+.3f}"):
    return "; ".join(f"{REG7[g]} n {int((r == g).sum())} mean " + fmt.format(d[r == g].mean()) + f" med|.| {np.median(np.abs(d[r == g])):.3f}" for g in range(7) if (r == g).any())


def cmd_draws(a):
    log = C.logger(RUNS + "check/log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    G7 = sg.Grids(dev, FLOOR, support=7.0)
    nd = 32
    conds = [(37, 60, 0.3), (60, 100, 6.0), (84, 30, 1.0), (100, 80, 0.1)]
    log(f"== B2 the drawer against the evaluator ({now()}; scripts/spec_gen.py draws) ==")
    log(f"   clips (key, velocity, hold s) {conds}, numbers planted (planted(): curves, hammer, body of {len(BODY_PLANT_F)} modes, noise, key-up); "
        f"{nd} seeds, every member drawn with every seed (each member's level times its weight, so the members' sampling adds no scatter), the body's modes "
        "and each member at random phases, the noise drawn; all read by the Engine at +-7 sf; cells kept, over the floor, not in the filters cut at 0 Hz or Nyquist")
    log("   expectation (written before the run): the evaluator and the strikes' analytic levels within 0.01 dB median; the images under 0.1 dB a region "
        "but at the onset; the draws' mean within their own scatter (about 0.1 dB median for 32 seeds)")
    rng = np.random.default_rng(5)
    keys = sorted(set(k for k, _, _ in conds))
    st = statics(keys, "ms")
    nums = planted(st, dev, rng)
    clips = [sg.Clip(k, v, h, []) for k, v, h in conds]
    batch = sg.Batch(clips, st, nums.M)
    parts = {}
    with torch.no_grad():
        E, ctx = sg.model_levels(G, batch, nums, grad=False, parts=parts)
        p, ctx = batch.build(nums)
    X = sg.strike_waves(p, ctx, batch.B)
    info = ctx["info"]
    B, n = batch.B, G.n
    Ea = torch.zeros(B, n, dtype=torch.float64, device=dev)
    Ei = torch.zeros_like(Ea)
    for s_, x in X.items():
        b = info[s_][0]
        Ea[b] += analytic_levels(G7, x[None])[0]
        Ei[b] += 0.5 * G7.levels(torch.stack([x.real, x.imag]).cpu().numpy()).double().sum(0)
    Dm = torch.zeros_like(Ea)
    Dh = torch.zeros(2, B, n, dtype=torch.float64, device=dev)
    Nm = torch.zeros_like(Ea)
    for sd in range(nd):
        r2 = np.random.default_rng([11, sd])
        for b, c in enumerate(clips):
            q, pk, tf = ctx["Q"][b], ctx["PK"][c.key], ctx["tf"][b]
            vs = sg.floor_var(FLOOR) * 10 ** (q["ns"].detach().cpu().numpy() / 10)
            vu = sg.floor_var(FLOOR) * 10 ** ((q["nu"] - pk["gain"] * tf["hx"]).detach().cpu().numpy() / 10)
            nz = sg.draw_noise(vs, sg.NOISE_KS, sg.PRE / SR + tf["ham"], sg.SEG, r2) + sg.draw_noise(vu, sg.NOISE_KU, sg.PRE / SR + tf["up"], sg.SEG, r2)
            body = sum(X[s_] * complex(np.exp(2j * np.pi * r2.random())) for s_, (bb, mi, w) in enumerate(info) if bb == b and mi < 0)
            mem = [(s_, w) for s_, (bb, mi, w) in enumerate(info) if bb == b and mi >= 0]
            ys = np.stack([(X[s_] / math.sqrt(w) * complex(np.exp(2j * np.pi * r2.random())) + body).real.cpu().numpy() + nz for s_, w in mem])
            L = torch.cat([G7.levels(ys[i:i + 8]) for i in range(0, len(ys), 8)]).double()
            wv = torch.as_tensor([w for _, w in mem], device=dev, dtype=torch.float64)
            m_ = (L * wv[:, None]).sum(0)
            Dm[b] += m_ / nd
            Dh[sd % 2, b] += m_ / (nd / 2)
            Nm[b] += G7.levels(nz[None])[0].double() / nd
    cut = torch.as_tensor(cut_mask(G), device=dev)
    pe = parts["eval"]
    rows = {k_: [] for k_ in ("ev", "img", "dr", "half", "nz", "r")}
    for b, c in enumerate(clips):
        keep = torch.as_tensor(G.keep(c.t_end), device=dev) & ~cut
        rg = regions7(G.t, sg.PRE / SR + ctx["tf"][b]["ham"], sg.PRE / SR + c.hold)
        m = keep & (Ea[b] > G.floor)
        mm = m.cpu().numpy()
        f = lambda x, y: dB(((x + G.floor) / (y + G.floor))[m].cpu().numpy())
        rows["ev"].append(f(pe[b], Ea[b]))
        rows["img"].append(f(Ei[b], Ea[b]))
        rows["dr"].append(f(Dm[b], Ei[b] + parts["noise"][b]))
        rows["half"].append(f(Dh[0, b], Dh[1, b]))
        mn = keep & (parts["noise"][b] > 0.1 * G.floor)
        rows["nz"].append((dB(((Nm[b] + G.floor) / (parts["noise"][b] + G.floor))[mn].cpu().numpy()), rg[mn.cpu().numpy()]))
        rows["r"].append(rg[mm])
    r = np.concatenate(rows["r"])
    for k_, nm in (("ev", "the evaluator (partials and body) against the strikes' analytic levels"), ("img", "the images: the real waveform's expectation against the analytic"),
                   ("dr", "the draws' mean against the expectation with the images and the evaluator's noise"), ("half", "the draws' own scatter: one half of the seeds against the other")):
        d = np.concatenate(rows[k_])
        log(f"   {nm}: n {len(d)}, median |dB| {np.median(np.abs(d)):.4f}, mean {d.mean():+.4f}; {region_line(d, r)}")
    d = np.concatenate([x for x, _ in rows["nz"]])
    rn = np.concatenate([y for _, y in rows["nz"]])
    log(f"   the noise alone, drawn against the evaluator's (cells where it is over a tenth of the floor, the floor added): n {len(d)}, median |dB| {np.median(np.abs(d)):.4f}, mean {d.mean():+.4f}; {region_line(d, rn)}")


def cmd_grads(a):
    log = C.logger(RUNS + "check/log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    conds = [(60, 60, 0.3), (84, 100, 6.0)]
    if "images=1" in a.rest:
        sg.IMAGES = True
    log(f"== B4 the gradient of every new number against differences ({now()}; scripts/spec_gen.py grads) ==")
    log(f"   clips {conds}, numbers planted, the recording a draw of other planted numbers with the floor; the cost sum w (r - log r - 1) over the kept cells; "
        "per kind three entries: autograd (the kernel's backward for the evaluator's numbers, PyTorch for the noise) against central differences; the times "
        "(hammer, body onset, key-up event) are differenced by construction: their step 2e-4 s against 5e-5 s" + ("; WITH the mirror term (every source's image at -f)" if sg.IMAGES else ""))
    rng = np.random.default_rng(3)
    keys = sorted(set(k for k, _, _ in conds))
    st = statics(keys, "ms")
    truth = planted(st, dev, np.random.default_rng(4))
    nums = planted(st, dev, rng)
    clips = [sg.Clip(k, v, h, [("plant", 0)]) for k, v, h in conds]
    D = Data(G, clips)
    ys = sg.draw(sg.Batch(clips, st, truth.M), truth, G, np.random.default_rng(9), floor_db=FLOOR)
    for i, c in enumerate(clips):
        D.put(c, ys[i:i + 1])
    J = lambda: float(batch_cost(G, D, clips, st, nums, grad=False)[0].sum())
    nums.zero_grad()
    c, w, ctx = batch_cost(G, D, clips, st, nums, grad=True)
    c.sum().backward()
    H = dict(cdb=0.05, crad=0.005, bs=0.05, bu=0.05, ns=0.05, nu=0.05, ldb=0.05, lrad=0.005, bf=0.01, blr=0.002, gn=0.02)
    if a.run == "big":                         # the body and the key-up gain again with ten times the step (their gradients are small against the rounding of a float32 sum)
        H = dict(bs=0.5, bu=0.5, bf=0.1, blr=0.02, gn=0.2)
    worst = {}
    for n, q in nums.p.items():
        k = kind(n)
        if k not in H or q.grad is None:
            continue
        flat = q.data.view(-1)
        gflat = q.grad.view(-1)
        big = torch.argsort(-gflat.abs())[:3].tolist()
        for j in big:
            h = H[k]
            old = float(flat[j])
            flat[j] = old + h
            jp = J()
            flat[j] = old - h
            jm = J()
            flat[j] = old
            fd = (jp - jm) / (2 * h)
            an = float(gflat[j])
            rel = abs(an - fd) / max(abs(fd), 1e-30)
            worst[k] = max(worst.get(k, 0), rel)
            log(f"      {n}[{j}]: autograd {an:+.6e}, differences {fd:+.6e}, relative {rel:.2e}")
    log("   worst relative error by kind: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    for kd_ in TIMES:
        out = []
        for h in (2e-4, 5e-5):
            with torch.no_grad():
                cp, _, _ = batch_cost(G, D, clips, st, nums, grad=False, shift={kd_: h})
                cm, _, _ = batch_cost(G, D, clips, st, nums, grad=False, shift={kd_: -h})
            out.append(((cp - cm) / (2 * h)).cpu().numpy())
        log(f"      {kd_}: per clip d cost / d t at 2e-4 s {np.round(out[0], 1)}, at 5e-5 s {np.round(out[1], 1)}")


# ---------------------------------------------------------------- the clips of the split

def clips_for(keys, phase):
    """{"fit": [...], "val": [...], "held": [...]} for the keys. phase "choose": fit take 0 of the fitted velocities and the release takes but the
    0.3 s holds; val take 1 and the 0.3 s holds (settings are chosen there). phase "final": fit takes 0-1 and every fitted release take; val empty.
    held (never fitted, never used to choose): take 2 of every velocity, every take of velocities 50 and 90, the release sets' held-out takes
    (rel_held: velocities 50 and 80 at 0.045-1.7 s, two takes; rel_take2: second takes of 40 and 90; velocity 90's release takes)."""
    out = dict(fit=[], val=[], held=[])
    for k in keys:
        for v in N.VELS:
            if v in N.HELD_V:
                out["held"].append(sg.Clip(k, v, 6.0, [("main", 0), ("main", 1), ("main", 2)], role="held"))
                continue
            if phase == "choose":
                out["fit"].append(sg.Clip(k, v, 6.0, [("main", 0)]))
                out["val"].append(sg.Clip(k, v, 6.0, [("main", 1)], role="val"))
            else:
                out["fit"].append(sg.Clip(k, v, 6.0, [("main", 0), ("main", 1)]))
            out["held"].append(sg.Clip(k, v, 6.0, [("main", 2)], role="held"))
        rel = [("release", 40, h) for h in (0.1, 0.3, 1.0)] + [("release", 90, h) for h in (0.1, 0.3, 1.0)]
        if k <= 91:
            rel += [("rel_fit_65", 65, h) for h in (0.1, 0.3, 1.0)] + [("rel_fit_new", v, h) for v in (40, 65, 90) for h in (0.035, 0.06, 2.5)]
        for st_, v, h in rel:
            c = sg.Clip(k, v, h, [(st_, 0)])
            if v == 90:
                c.role = "held"
                out["held"].append(c)
            elif phase == "choose" and h == 0.3:
                c.role = "val"
                out["val"].append(c)
            else:
                out["fit"].append(c)
        if k <= 91:
            out["held"] += [sg.Clip(k, v, h, [("rel_held", 0), ("rel_held", 1)], role="held") for v in (50, 80) for h in (0.045, 0.2, 0.6, 1.7)]
            out["held"] += [sg.Clip(k, v, h, [("rel_take2", 0)], role="held") for v in (40, 90) for h in (0.1, 0.3, 1.0)]
    return out


def body_init(M, keys=N.KEYS12, vel=100, exclude=()):
    """M frequencies (Hz) to start the body's modes at: the peaks of the takes' mean log spectrum between the key's partials (spec_model.knock_mask),
    40-600 ms after the note-on, over the keys at one velocity, 30 Hz - 2 kHz, peaks at least a sixth of an octave apart (and as far from `exclude`, Hz)."""
    n = 1 << 14
    acc = np.zeros(n // 2 + 1)
    fr = np.fft.rfftfreq(n, 1 / SR)
    for k in keys:
        kd = sm.key_data(k)
        y = N.main_takes(k, vel)[0][N.PRE + int(0.04 * SR):N.PRE + int(0.6 * SR)]
        Y = np.abs(np.fft.rfft(y * np.hanning(len(y)), n)) ** 2
        m = sm.knock_mask(kd.f, 440.0 * 2 ** ((k - 69) / 12), n)
        acc += np.log(Y + 1e-20) * m
    acc /= len(keys)
    sel = (fr > 30) & (fr < 2000)
    from scipy.signal import find_peaks
    pk, pr = find_peaks(np.where(sel, acc, -1e9), distance=3)
    order = pk[np.argsort(-acc[pk])]
    chosen = []
    for gap in (1 / 6, 1 / 12, 1 / 24):                     # fewer peaks than M a sixth of an octave apart: closer ones
        for i in order:
            if i not in chosen and all(abs(math.log2(fr[i] / fr[j])) > gap for j in chosen) and all(abs(math.log2(fr[i] / x)) > gap for x in exclude):
                chosen.append(i)
            if len(chosen) == M:
                break
        if len(chosen) == M:
            break
    return np.sort(fr[chosen])


def cmd_time(a):
    log = C.logger(RUNS + "check/log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    cl = clips_for(N.KEYS12, "final")
    log(f"== time a step ({now()}; scripts/spec_gen.py time) == clips: fit {len(cl['fit'])}, held {len(cl['held'])}")
    st = statics(N.KEYS12, "ms")
    bf = body_init(24)
    log(f"   body's starting frequencies (24): {np.round(bf, 1).tolist()}")
    nums = sg.Free(st, bf, np.full(24, 10.0), dev)
    D = Data(G, cl["fit"])
    rng = np.random.default_rng(0)
    for bs in (8, 16):
        cb = [cl["fit"][i] for i in rng.choice(len(cl["fit"]), bs, replace=False)]
        for c in cb:
            D.A(c)
        for rep in range(3):
            t0 = sync()
            nums.zero_grad()
            c, w, ctx = batch_cost(G, D, cb, st, nums, grad=True)
            t1 = sync()
            c.sum().backward()
            t2 = sync()
            time_grads(G, D, cb, st, nums, ctx, 1.0)
            t3 = sync()
            log(f"   batch {bs}: forward {t1 - t0:.2f} s, backward {t2 - t1:.2f} s, the times' differences {t3 - t2:.2f} s; peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


KNOTS_LBL = [f"{x:g} ms" for x in sg.KNOTS_MS]


def cmd_plant(a):
    log = C.logger(RUNS + "check/log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    conds = [(45, v, 6.0) for v in (30, 60, 100)] + [(76, v, 6.0) for v in (30, 60, 100)] + [(45, 60, 0.3), (76, 60, 0.3)]
    steps = int(a.run) if a.run else 300
    log(f"== B3 a plant ({now()}; scripts/spec_gen.py plant) ==")
    log(f"   clips (key, velocity, hold) {conds}; the truth planted (planted(), seed 21: curves +-3 dB / +-0.3 rad a knot, the hammer +0.5 ms, the body's "
        f"onset -1 ms, {len(BODY_PLANT_F)} body modes at {BODY_PLANT_F.tolist()} Hz, levels about -78 / -84 dBFS, noise 15 dB over the floor's variance for 16 ms, "
        "the key-up's event +3 ms, the law +-1 dB a knot); two takes per clip drawn (a member drawn by its weight, random phases, the noise, the white floor at "
        f"{FLOOR:g} dBFS); the fit from the start part C uses (curves 0, today's hammer and law, the body at the planted frequencies + 2 %, rates 10/s, "
        f"levels -80 dBFS, noise -20 dB), no prior, {steps} steps of all 8 clips")
    log("   expectation (written before the run): the curves come back within 1 dB where the partial is 10 dB over the floor; the turns only where partials "
        "overlap in a filter (a turn shared by a partial's modes is a phase the levels cannot see); the hammer within 0.1 ms; the body's levels within 2 dB "
        "and frequencies within 1 Hz where over the floor; the noise within 2 dB where over the floor; the key-up's gain and slide not separable from two holds")
    keys = sorted(set(k for k, _, _ in conds))
    st = statics(keys, "ms")
    truth = planted(st, dev, np.random.default_rng(21))
    clips = [sg.Clip(k, v, h, [("plant", 0), ("plant", 1)]) for k, v, h in conds]
    D = Data(G, clips)
    for t in range(2):
        ys = sg.draw(sg.Batch(clips, st, truth.M), truth, G, np.random.default_rng([31, t]), floor_db=FLOOR)
        for i, c in enumerate(clips):
            D.cache.setdefault((c.key, c.vel, c.hold, tuple(c.takes)), []).append(ys[i])
    for c in clips:
        D.put(c, np.stack(D.cache[(c.key, c.vel, c.hold, tuple(c.takes))]))
    nums = sg.Free(st, BODY_PLANT_F * 1.02, np.full(len(BODY_PLANT_F), 10.0), dev)
    with torch.no_grad():
        tc = read_cost(G, D, clips, st, truth, 8)
    log(f"   the truth's own cost a cell: {tc:.5f}")
    fit(G, D, clips, st, nums, log, steps, 8, every=50)
    save_nums(RUNS + "check/plant_nums.pt", nums, "ms", keys)
    report_plant(G, st, clips, truth, nums, log)
    report_heard(G, st, clips, truth, nums, log)


def report_heard(G, st, clips, truth, nums, log):
    """Each part's level (the curves' partials with the body, the body alone, the noise alone) fitted against planted, in the cells where that part is
    a fifth or more of the truth's expected level (floor included): what the loss can hear of it; per region."""
    dev = nums.dev
    for nm in ("partials", "body", "noise"):
        ds, rs = [], []
        for c in clips:
            b = sg.Batch([c], st, nums.M)
            lv = {}
            for tag, q in (("t", truth), ("n", nums)):
                with torch.no_grad():
                    pa = {}
                    Ef, ctx = sg.model_levels(G, b, q, grad=False, parts=pa)
                    Ep, _ = sg.model_levels(G, b, q, grad=False, body=False, noise=False)
                lv[tag] = dict(all=Ef[0], partials=Ep[0], body=pa["eval"][0] - Ep[0], noise=pa["noise"][0], ham=ctx["tf"][0]["ham"])
            tot = lv["t"]["all"] + G.floor
            m = torch.as_tensor(G.keep(c.t_end), device=dev) & (lv["t"][nm] > 0.2 * tot)
            ds.append(dB(((lv["n"][nm] + 1e-30) / (lv["t"][nm] + 1e-30))[m].cpu().numpy()))
            rs.append(regions7(G.t, sg.PRE / SR + lv["t"]["ham"], sg.PRE / SR + c.hold)[m.cpu().numpy()])
        d, r = np.concatenate(ds), np.concatenate(rs)
        if len(d):
            log(f"   heard, {nm} (cells where it is a fifth or more of the truth's level): n {len(d)}, fitted over planted median {np.median(d):+.2f}, |.| median "
                f"{np.median(np.abs(d)):.2f} dB; {region_line(d, r, '{:+.2f}')}")
        else:
            log(f"   heard, {nm}: no cell where it is a fifth of the truth's level")


def report_plant(G, st, clips, truth, nums, log):
    """What came back: each kind of number against the truth, split by whether the loss can see it (its sound over the floor)."""
    dev = nums.dev
    fl_var = sg.floor_var(FLOOR)
    # curves: per (key, partial, velocity, knot) the partial's level at the knot against the floor in its quarter-tone filter
    rows = []
    for c in clips:
        if c.hold < 6:
            continue
        ks = st[c.key]
        a, w = ks.members(c.vel)
        qt, qn = truth.at(c.key, c.vel), nums.at(c.key, c.vel)
        for ci, m in enumerate(ks.modes):
            kt = ks.kt[ci, :ks.nk[ci]]
            pw = np.array([(w[:, None] * np.abs(a[:, m] * np.exp(-ks.rate[m] * t)) ** 2).sum() / 4 for t in kt]) * 10 ** (qt["cdb"][ci, :len(kt)].detach().cpu().numpy() / 10)
            sf_ = 0.6 * ks.fbar[ci] * (2 ** (1 / 48) - 2 ** (-1 / 48))
            over = 10 * np.log10(pw / (fl_var * sf_ * ev.SQRTPI / SR))
            e_db = (qn["cdb"][ci, :len(kt)] - qt["cdb"][ci, :len(kt)]).detach().cpu().numpy()
            e_rad = (qn["crad"][ci, :len(kt)] - qt["crad"][ci, :len(kt)]).detach().cpu().numpy()
            for j in range(len(kt)):
                rows.append((over[j], e_db[j], e_rad[j], j))
    r = np.array(rows)
    m = r[:, 0] >= 20
    log("   curves by knot (partials 20 dB or more over the floor), |dB error| median: " + ", ".join(
        f"{KNOTS_LBL[j]} {np.median(np.abs(r[m & (r[:, 3] == j), 1])):.2f}" for j in range(len(KNOTS_LBL)) if (m & (r[:, 3] == j)).any()))
    for lo, hi in ((20, 200), (10, 20), (0, 10), (-200, 0)):
        m = (r[:, 0] >= lo) & (r[:, 0] < hi)
        if m.any():
            log(f"   curves, knots whose partial stands {lo}..{hi} dB over the floor (n {int(m.sum())}): dB error rms {np.sqrt(np.mean(r[m, 1] ** 2)):.2f}, median |.| "
                f"{np.median(np.abs(r[m, 1])):.2f}; turn error rms {np.sqrt(np.mean(r[m, 2] ** 2)):.3f} rad (the planted sd 3 dB, 0.3 rad: an error of that size is nothing learnt)")
    # the turn relative to the partial's own first knot (a turn shared by all its knots is a phase the loss cannot see)
    for nm_, key_ in (("hammer (ms)", "ham"), ("body onset (ms)", "bon")):
        e = [1e3 * float(nums.at(c.key, c.vel)[key_] - truth.at(c.key, c.vel)[key_]) for c in clips if c.hold >= 6]
        log(f"   {nm_}: error per clip {np.round(e, 3).tolist()} (start {1e3 * float(sg.Free(st, BODY_PLANT_F, BODY_PLANT_R, dev).at(clips[0].key, clips[0].vel)[key_] - truth.at(clips[0].key, clips[0].vel)[key_]):+.2f} for the first)")
    bf_t, br_t = (x.detach().cpu().numpy() for x in truth.body())
    bf_n, br_n = (x.detach().cpu().numpy() for x in nums.body())
    log(f"   body frequencies: truth {np.round(bf_t, 1).tolist()}, fitted {np.round(bf_n, 2).tolist()} (start +2 %)")
    log(f"   body rates (1/s): truth {np.round(br_t, 1).tolist()}, fitted {np.round(br_n, 2).tolist()} (start 10)")
    for c in clips:
        if c.hold < 6:
            continue
        qt, qn = truth.at(c.key, c.vel), nums.at(c.key, c.vel)
        log(f"   body levels k{c.key} v{c.vel:g}: strike error {np.round((qn['bdb_s'] - qt['bdb_s']).detach().cpu().numpy(), 1).tolist()} dB; key-up error "
            f"{np.round((qn['bdb_u'] - qt['bdb_u']).detach().cpu().numpy(), 1).tolist()} dB")
    for k in sorted(set(c.key for c in clips)):
        pt, pn = truth.key(k), nums.key(k)
        log(f"   key {k}: key-up delay error {1e3 * float(pn['updelay'] - pt['updelay']):+.2f} ms, slide {float(pn['slide']):.3f} (truth {float(pt['slide']):.3f}), "
            f"gain {float(pn['gain']):.2f} (truth {float(pt['gain']):.2f}) dB/s")
        if "law_db" in pt:
            hw6 = [j for j, _ in st[k].hold_weights(6.0)]
            e = (pn["law_db"] - pt["law_db"])[hw6].detach().cpu().numpy()
            log(f"      the law at the 6 s hold, error rms by knot {np.round(np.sqrt((e ** 2).mean((0, 1))), 2).tolist()} dB (planted sd 1 dB)")
    # noise: error where the planted variance in a band is over the floor's share of that band
    for nm_, key_, kn in (("strike noise", "ns", sg.NOISE_KS), ("key-up noise", "nu", sg.NOISE_KU)):
        er, ov = [], []
        for c in clips:
            if c.hold < 6:
                continue
            qt, qn = truth.at(c.key, c.vel), nums.at(c.key, c.vel)
            er.append((qn[key_] - qt[key_]).detach().cpu().numpy().ravel())
            ov.append(qt[key_].detach().cpu().numpy().ravel())
        er, ov = np.concatenate(er), np.concatenate(ov)
        for lo, hi in ((5, 100), (-5, 5), (-100, -5)):
            m = (ov >= lo) & (ov < hi)
            if m.any():
                log(f"   {nm_}, planted {lo}..{hi} dB re the floor's variance (n {int(m.sum())}): error median {np.median(er[m]):+.2f}, |.| median {np.median(np.abs(er[m])):.2f} dB")


# ---------------------------------------------------------------- C: free numbers on the 12 keys

LAM_C = 100.0               # the curves' prior in part C (a decision): lam (x / 10 dB)^2 / 2 + (turn / 2 rad)^2 / 2 a knot, in units of the cost's sum
M_BODY = 24


def save_nums(path, nums, scheme, keys, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bf, br = (x.detach().cpu().numpy() for x in nums.body())
    torch.save(dict(state={k: v.detach().cpu() for k, v in nums.state_dict().items()}, scheme=scheme, keys=list(keys), bf=bf, br=br, extra=extra or {}), path)


FORM_KEYS = ("phase", "rise", "early", "body", "spread", "resid", "qmin", "noise_lo", "rise_each", "tie", "rise_law", "body_rise", "body_tie", "tie_shape", "qmax", "law_modes")


def form_from(opt_):
    """The form's switches from a command's options (phase=const rise=2 early=0 body=pulse spread=1 resid=1 qmin=2)."""
    f = {}
    for k in FORM_KEYS:
        if k in opt_:
            v = opt_[k]
            f[k] = (v == "1") if k in ("early", "spread", "resid", "rise_each", "rise_law", "body_rise", "body_tie", "law_modes") else (int(v) if k == "rise" else (float(v) if k in ("qmin", "qmax", "noise_lo", "tie") else v))
    return f


def load_nums(path, dev, statics_=None):
    z = torch.load(path, map_location="cpu", weights_only=False)
    sg.set_form(**z["extra"].get("form", {}))
    if z["extra"].get("bodycurve"):
        sg.BODY_KT = BODY_KT_D
    st = statics_ or statics(z["keys"], z["scheme"])
    nums = sg.Free(st, z["bf"], z["br"], dev)
    nums.load_state_dict({k: v.to(dev) for k, v in sg.drop_bands(z["state"]).items()})
    return nums, st, z


def cmd_fitc(a):
    """python scripts/spec_gen.py fitc RUN scheme=ms phase=choose minutes=20 lam=100 bs=16"""
    opt_ = dict(x.split("=") for x in a.rest)
    scheme, phase = opt_.get("scheme", "ms"), opt_.get("phase", "choose")
    minutes, lam, bs = float(opt_.get("minutes", 20)), float(opt_.get("lam", LAM_C)), int(opt_.get("bs", 16))
    steps = int(opt_.get("steps", 100000))
    lrs = float(opt_.get("lr", 4.0))
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    cl = clips_for(N.KEYS12, phase)
    st = statics(N.KEYS12, scheme)
    bf = body_init(M_BODY)
    log(f"== C free numbers on the 12 keys ({now()}; scripts/spec_gen.py fitc {a.run} {' '.join(a.rest)}) ==")
    log(f"   knots: {scheme} ({'0, 1, 2, 4, .. 512 ms' if scheme == 'ms' else '0, 1, 2, 4, .. periods of the partial to 512 ms, then 512 ms'}); phase {phase}: "
        f"fitted clips {len(cl['fit'])} ({sum(len(c.takes) for c in cl['fit'])} takes), held back for choosing {len(cl['val'])}, never fitted {len(cl['held'])}; "
        f"the curves' prior lam {lam:g}; batches of {bs} clips, the times differenced every 3rd step; a budget of {minutes:g} min; body {M_BODY} modes from "
        f"{np.round(bf, 1).tolist()} Hz; noise {sg.NB} third-octave bands, knots {np.round(sg.NOISE_KS * 1e3).astype(int).tolist()} ms after the hammer, "
        f"{np.round(sg.NOISE_KU * 1e3).astype(int).tolist()} ms after the key-up's event (the outer two at 0)")
    nums = sg.Free(st, bf, np.full(M_BODY, 10.0), dev)
    D = Data(G, cl["fit"] + cl["val"])
    t0 = sync()
    for c in cl["fit"] + cl["val"]:
        D.A(c)
    log(f"   the recordings' levels read in {sync() - t0:.0f} s; numbers {sum(q.numel() for q in nums.parameters())}")
    log(f"   the steps: {lrs:g} x {LR} (falling linearly to a tenth over the budget)")
    hist = fit(G, D, cl["fit"], st, nums, log, steps, bs, lam=lam, val=cl["val"] or None, every=40, budget_s=minutes * 60, stall=6 if cl["val"] else None, lr_scale=lrs)
    save_nums(out + "nums.pt", nums, scheme, N.KEYS12, dict(hist=hist, lam=lam, phase=phase))
    bounds_report(nums, log)
    log(f"   saved {out}nums.pt")


def bounds_report(nums, log):
    """Numbers at a bound: none of the free numbers is bounded (dB, turns and times free; the noise and the body in log); the body's frequencies
    against the band they started in and the times against the clip are read here."""
    bf, br = (x.detach().cpu().numpy() for x in nums.body())
    log(f"   body after the fit: frequencies {np.round(bf, 1).tolist()} Hz, rates {np.round(br, 2).tolist()} /s")
    hams, cd, cr, ns, nu, bs = [], [], [], [], [], []
    with torch.no_grad():
        if hasattr(nums, "begin"):
            nums.begin([(k, float(v)) for k in nums.st for v in sg.FV + (50, 90)])
        for k in nums.st:
            for v in sg.FV + (50, 90):
                q = nums.at(k, float(v))
                hams.append(1e3 * float(q["ham"]))
                cd.append(q["cdb"].cpu().numpy().ravel())
                cr.append(q["crad"].cpu().numpy().ravel())
                ns.append(q["ns"].cpu().numpy().ravel())
                nu.append(q["nu"].cpu().numpy().ravel())
                bs.append(q["bdb_s"].cpu().numpy().ravel())
    cd, cr, ns, nu, bs = (np.concatenate(x) for x in (cd, cr, ns, nu, bs))
    log(f"   hammer times after the note-on (ms): min {min(hams):.2f}, median {np.median(hams):.2f}, max {max(hams):.2f}")
    log(f"   no number is bounded; the extremes: curve knots (dB) 1 % {np.quantile(cd, 0.01):+.1f}, 99 % {np.quantile(cd, 0.99):+.1f}, min {cd.min():+.1f}, max {cd.max():+.1f}, "
        f"beyond +-30 dB {100 * np.mean(np.abs(cd) > 30):.2f} %, beyond +-60 dB {100 * np.mean(np.abs(cd) > 60):.3f} % (n {len(cd)}); turns |rad| 99 % {np.quantile(np.abs(cr), 0.99):.2f}; "
        f"strike noise (dB re the floor's variance) median {np.median(ns):+.1f}, max {ns.max():+.1f}; key-up noise median {np.median(nu):+.1f}, max {nu.max():+.1f}; "
        f"body at the strike (dBFS) median {np.median(bs):+.1f}, max {bs.max():+.1f}")


# ---------------------------------------------------------------- E: the read

def col1_ref(c):
    """The takes the clip's 'another take' column compares: (takes read, takes they are compared against)."""
    sets = [s_ for s_, _ in c.takes]
    if sets[0] == "main":
        return [("main", 2)], [("main", 0), ("main", 1)]
    if sets[0] == "rel_held":
        return [("rel_held", 1)], [("rel_held", 0)]
    if sets[0] == "rel_take2":
        ref = ("release", 0) if c.hold in (0.1, 0.3, 1.0) else ("rel_fit_new", 0)
        return [("rel_take2", 0)], [ref]
    return [c.takes[0]], [c.takes[0]]


NREG = 7


def read_clips(G, clips, gen, st, today=True, log=None, keep_levels=False):
    """Per clip the bins key x velocity x look x region x octave: R [4, nbins] the mean over the bin's cells of r = A / (E + floor): (0) the read take and
    (1) the takes compared, both over today's scaffold, (2) the read take over the generated model, (3) over today's scaffold without its replayed start and
    release sound (its modes under the damper's law only); S [3, nbins] the generated level's mean share from its partials, body and noise. The cells: kept
    and sounding (today's scaffold, the generated model or the takes compared over 1 % of the floor)."""
    out = []
    nb = 3 * NREG * 8
    for i, c in enumerate(clips):
        rd, cmp_ = col1_ref(c)
        cr = sg.Clip(c.key, c.vel, c.hold, rd)
        cc = sg.Clip(c.key, c.vel, c.hold, cmp_)
        A = rec_levels(G, cr)[0].double()
        A0 = rec_levels(G, cc).double().mean(0)
        pa = {}
        with torch.no_grad():
            Eg, ctx = sg.model_levels(G, sg.Batch([c], st, gen.M), gen, grad=False, parts=pa)
            Ep, _ = sg.model_levels(G, sg.Batch([c], st, gen.M), gen, grad=False, body=False, noise=False)
        Eg, Ep = Eg[0], Ep[0]
        kd = st[c.key].kd
        Et = today_levels(G, kd, c.vel, c.hold)
        E0 = today_levels(G, kd, c.vel, c.hold, start=False, wave=False)
        fl = G.floor
        keep = torch.as_tensor(G.keep(c.t_end), device=G.dev)
        on = keep & ((Et > 0.01 * fl) | (Eg > 0.01 * fl) | (A0 - fl > 0.01 * fl))
        rg = regions7(G.t, sg.PRE / SR, sg.PRE / SR + c.hold)
        base = torch.as_tensor((G.li * NREG + rg) * 8 + G.oct, device=G.dev)[on]
        bc = lambda x: torch.bincount(base, x[on].double(), minlength=nb).cpu().numpy()
        n = torch.bincount(base, minlength=nb).cpu().numpy()
        R = np.stack([bc(A / (Et + fl)), bc(A0 / (Et + fl)), bc(A / (Eg + fl)), bc(A / (E0 + fl))])
        tot = Eg + 1e-30
        S = np.stack([bc(Ep / tot), bc((pa["eval"][0] - Ep) / tot), bc(pa["noise"][0] / tot)])
        u_ = np.asarray(G.t) - sg.PRE / SR                                  # beside the seven regions: the last 500 ms before the key-up (the note sounding)
        pm = on & torch.as_tensor((u_ >= max(0.0, c.hold - 0.5)) & (u_ < c.hold), device=G.dev)
        pb = torch.as_tensor(G.li * 8 + G.oct, device=G.dev)[pm]
        bp = lambda x: torch.bincount(pb, x[pm].double(), minlength=24).cpu().numpy()
        pre = dict(n=torch.bincount(pb, minlength=24).cpu().numpy(), R=np.stack([bp(A / (Et + fl)), bp(A0 / (Et + fl)), bp(A / (Eg + fl)), bp(A / (E0 + fl))]))
        d = dict(key=c.key, vel=c.vel, hold=c.hold, sets=c.takes[0][0], n=n, R=R, S=S, ham=ctx["tf"][0]["ham"], pre=pre)
        if keep_levels:
            d["levels"] = (A.cpu(), Et.cpu(), Eg.cpu())
        out.append(d)
        if log and (i + 1) % 100 == 0:
            log(f"      read {i + 1} of {len(clips)}")
    return out


VBAND = {"to 30": (0, 30), "40-70": (40, 70), "80-100": (80, 100), "over 100": (101, 200)}
KRANGE = {"21-44": (21, 44), "45-68": (45, 68), "69-88": (69, 88), "89-108": (89, 108)}


REGN = ("before", "0-10 ms", "10-40 ms", "40-600 ms", "0.6-6 s", "0-150 ms after up", "later")


def read_table(rows, log, title):
    """The four columns by region (median |dB| over the bins of 20 cells or more, 90 % point, signed mean): take against take (the floor of what any model can
    reach) | today's scaffold (a ceiling: it replays the takes' start and release) | today's without its replayed start and release | the generated model;
    by velocity band and key range; 50 and 90 apart; the 20 worst places of the generated model; the gap to today's scaffold by region x key range x velocity
    band with the generated level's shares (partials / body / noise) and the part of the generator it points to."""
    recs = []
    for r in rows:
        n = r["n"].reshape(3, NREG, 8)
        R = r["R"].reshape(4, 3, NREG, 8) / np.maximum(n[None], 1)
        S = r["S"].reshape(3, 3, NREG, 8) / np.maximum(n[None], 1)
        cols = (dB(R[0]) - dB(R[1]), dB(R[0]), dB(R[3]), dB(R[2]))
        for li in range(3):
            for g in range(NREG):
                for o in range(8):
                    if n[li, g, o] >= 20:
                        recs.append([r["key"], r["vel"], r["hold"], li, g, o] + [c_[li, g, o] for c_ in cols] + [S[j, li, g, o] for j in range(3)])
    if not recs:
        return
    X = np.array(recs, float)                     # key vel hold li g o | c1 c2 c3 c4 | sp sb sn
    held_v = np.isin(X[:, 1], (50, 90))
    log(f"   {title}: bins key x velocity x look x region x octave (20 cells or more), dB; columns: take against take | today's scaffold | today's without its "
        "replayed start and release | the generated model; each median |.| / 90 % / signed mean (take over model)")

    def line(m, nm):
        if m.sum() < 3:
            return
        parts = [f"{np.median(np.abs(X[m, 6 + j])):.2f} / {np.quantile(np.abs(X[m, 6 + j]), 0.9):.2f} / {np.mean(X[m, 6 + j]):+.2f}" for j in range(4)]
        log(f"      {nm:34s} n {int(m.sum()):5d}: " + "  |  ".join(parts))
    for g in range(NREG):
        line((X[:, 4] == g) & ~held_v, REGN[g])
    log("      velocities 50 and 90 (never fitted):")
    for g in range(NREG):
        line((X[:, 4] == g) & held_v, "  " + REGN[g])
    log("      by velocity band and by key range (fitted velocities):")
    for g in (1, 2, 3, 4, 5):
        for nm, (lo, hi) in VBAND.items():
            line((X[:, 4] == g) & (X[:, 1] >= lo) & (X[:, 1] <= hi) & ~held_v, f"  {REGN[g]}, velocity {nm}")
        for nm, (lo, hi) in KRANGE.items():
            line((X[:, 4] == g) & (X[:, 0] >= lo) & (X[:, 0] <= hi) & ~held_v, f"  {REGN[g]}, keys {nm}")
    from collections import defaultdict
    acc = defaultdict(list)
    for x in X:
        acc[(int(x[0]), x[1], x[2], int(x[4]))].append(x[6:10])
    worst = sorted(acc.items(), key=lambda kv: -np.mean(np.abs(np.array(kv[1])[:, 3])))[:20]
    log("      the 20 worst places of the generated model (key, velocity, hold, region: mean |dB| over the bins, the four columns; signed generated):")
    for (k, v, h, g), xs in worst:
        xs = np.array(xs)
        log(f"         key {k} v{v:g} hold {h:g} s, {REGN[g]} ({len(xs)} bins): " + " | ".join(f"{np.mean(np.abs(xs[:, j])):.2f}" for j in range(4))
            + f"  (signed {np.mean(xs[:, 3]):+.2f})")
    log("      the gap to today's scaffold (generated minus today's median |dB|; signed means today's / generated) by region x key range x velocity band, the "
        "generated level's shares partials/body/noise, and the part it points to (rule, mine: before the strike or 0-10 ms with the model loud: the onset "
        "(hammer time, the curves' first knots, the body's onset); after the key-up: the damper's law and the key-up's events; elsewhere the part that "
        "holds the most of the level there, its sign telling too loud or too quiet). Gaps over 0.3 dB:")
    for g in range(NREG):
        for kn, (klo, khi) in KRANGE.items():
            for vn, (vlo, vhi) in VBAND.items():
                m = (X[:, 4] == g) & (X[:, 0] >= klo) & (X[:, 0] <= khi) & (X[:, 1] >= vlo) & (X[:, 1] <= vhi) & ~held_v
                if m.sum() < 10:
                    continue
                gap = np.median(np.abs(X[m, 9])) - np.median(np.abs(X[m, 7]))
                if gap < 0.3:
                    continue
                sg_ = np.mean(X[m, 9])
                sh = X[m, 10:13].mean(0)
                if g <= 1 and sg_ < 0:
                    ptr = "the onset (hammer time, first knots, body onset): too loud"
                elif g >= 5:
                    ptr = "the damper's law / the key-up's events: " + ("too loud" if sg_ < 0 else "too quiet")
                else:
                    ptr = ("the curves", "the body", "the noise")[int(np.argmax(sh))] + (": too loud" if sg_ < 0 else ": too quiet")
                log(f"         {REGN[g]:18s} keys {kn:6s} v {vn:8s} n {int(m.sum()):4d}: gap {gap:+.2f} dB (today {np.median(np.abs(X[m, 7])):.2f}, generated "
                    f"{np.median(np.abs(X[m, 9])):.2f}; signed {np.mean(X[m, 7]):+.2f} / {sg_:+.2f}); shares {sh[0]:.2f}/{sh[1]:.2f}/{sh[2]:.2f}; points to {ptr}")
    return X


def cmd_read(a):
    """python scripts/spec_gen.py read RUN [keys=12|88] [what=held|val]"""
    opt_ = dict(x.split("=") for x in a.rest)
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    gen, st, z = load_any(out + "nums.pt", dev)
    keys = z["keys"]
    what = opt_.get("what", "held")
    cl = clips_for(keys, "final")
    clips = cl["held"] if what == "held" else cl["fit"]
    log(f"== E the read of {a.run} ({now()}; scripts/spec_gen.py read {a.run} {' '.join(a.rest)}): {len(clips)} clips ({what}), keys {keys[0]}-{keys[-1]} ==")
    log("   per bin (key x velocity x look x region x octave) the mean over the cells of r = take / (expected + floor), in dB: take against take (the read take "
        "over the takes it is compared with, both over today's scaffold: the floor of what any model can reach), today's scaffold (scaffold74f as it is: its "
        "members' whole waveforms, start and release included, rendered and filtered: a ceiling, it replays the takes' own start and release), today's "
        "scaffold without its replayed start and release sound (its members' modes under the damper's law), the generated model (its expectation by the "
        "evaluator and the noise); floor at -74 dBFS; regions from the note-on and the key-up")
    t0 = sync()
    rows = read_clips(G, clips, gen, st, log=log)
    np.save(out + f"read_{what}.npy", np.array(rows, dtype=object), allow_pickle=True)
    log(f"   read in {sync() - t0:.0f} s")
    X = read_table([r for r in rows if r["sets"] == "main"], log, "the 6 s notes (take 2; velocities 50 and 90: take 2)")
    read_table([r for r in rows if r["sets"] != "main"], log, "the held-out releases (rel_held: velocities 50, 80 at 0.045-1.7 s, take 1; rel_take2: second takes of 40 and 90; velocity 90's release takes)")


# ---------------------------------------------------------------- A2, A3 on a fitted model

def cmd_images(a):
    """python scripts/spec_gen.py images RUN [images=1]: the evaluator's expectation against the real waveform's (the mean of common phases 0 and pi/2)."""
    opt_ = dict(x.split("=") for x in a.rest)
    use = opt_.get("images", "0") == "1"
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    G7 = sg.Grids(dev, FLOOR, support=7.0)
    nums, st, z = load_nums(out + "nums.pt", dev)
    conds = [(k, v, 6.0) for k in N.KEYS12 for v in (30, 60, 100)] + [(k, 65, 0.3) for k in N.KEYS12 if k <= 91]
    log(f"== A2 the images on the fitted model ({now()}; scripts/spec_gen.py images {a.run} {' '.join(a.rest)}) ==")
    log(f"   {len(conds)} clips (12 keys x 30, 60, 100 held 6 s; v65 held 0.3 s): the evaluator's expectation ({'with' if use else 'without'} the mirror term) against "
        "the expectation of the real waveform at a uniform random common phase per strike (each strike's analytic waveform rendered, the mean of the levels of "
        "its real and imaginary parts, the Engine at +-7 sf), the body included, the noise left out of both; cells kept, the reference over the floor, not in "
        "the filters cut at 0 Hz or Nyquist; the floor added to both; mark: no region's mean beyond 0.1 dB" + ("; with the mirror term step 1's marks: median |dB| <= 0.1, no region's mean beyond 0.3 dB" if use else ""))
    ds, rs = [], []
    for i in range(0, len(conds), 4):
        clips = [sg.Clip(k, v, h, []) for k, v, h in conds[i:i + 4]]
        batch = sg.Batch(clips, st, nums.M)
        parts = {}
        with torch.no_grad():
            E, ctx = sg.model_levels(G, batch, nums, grad=False, parts=parts, images=use)
            p, ctx0 = batch.build(nums, images=False)
        X = sg.strike_waves(p, ctx0, batch.B)
        Ei = torch.zeros(batch.B, G.n, dtype=torch.float64, device=dev)
        for s_, x in X.items():
            b = ctx0["info"][s_][0]
            Ei[b] += 0.5 * G7.levels(torch.stack([x.real, x.imag]).cpu().numpy()).double().sum(0)
        cut = torch.as_tensor(cut_mask(G), device=dev)
        for b, c in enumerate(clips):
            m = torch.as_tensor(G.keep(c.t_end), device=dev) & ~cut & (Ei[b] > G.floor)
            ds.append(dB(((parts["eval"][b] + G.floor) / (Ei[b] + G.floor))[m].cpu().numpy()))
            rs.append(regions7(G.t, sg.PRE / SR + ctx["tf"][b]["ham"], sg.PRE / SR + c.hold)[m.cpu().numpy()])
    d, r = np.concatenate(ds), np.concatenate(rs)
    log(f"   the evaluator over the real waveform's expectation: n {len(d)}, median |dB| {np.median(np.abs(d)):.4f}; {region_line(d, r)}")
    worst = max(abs(d[r == g].mean()) for g in range(7) if (r == g).any())
    log(f"   READ: the largest region mean {worst:.3f} dB " + ("(over 0.1 dB: the mirror term is needed)" if worst > 0.1 else "(within 0.1 dB)"))


def wide_look():
    """One look of filters several octaves wide (windows near 1 ms): centres 700 and 2800 Hz, widths 1.5 x the centre (windows 1.4 and 0.34 ms)."""
    return sl.Look("wide", defs={"wide": dict(kind="cq", step=2.0, f_lo=700.0, f_hi=2800.0)})


def cmd_onset(a):
    """python scripts/spec_gen.py onset RUN: a known change for the loss, the onset of a low note moved 3 ms against its level moved 1 dB."""
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    nums, st, z = load_nums(out + "nums.pt", dev)
    log(f"== A3 a known change for the loss ({now()}; scripts/spec_gen.py onset {a.run}) ==")
    log("   the fitted generated model, the low keys 21, 29, 37, 45 at velocities 30, 60, 100 held 6 s, against take 0: the cost's rise (sum over the kept cells) when "
        "the hammer (the partials and the strike's noise) is moved 3 ms later, and when every curve is moved 1 dB up; by look; then the same with one added look "
        "of filters several octaves wide (700 and 2800 Hz, widths 1.5 x the centre, windows 1.4 and 0.34 ms; reported only, not adopted)")
    W = wide_look()
    log(f"   the wide look: centres {np.round(W.fc).tolist()} Hz, widths {np.round(W.B).tolist()} Hz, windows {np.round(W.win * 1e3, 2).tolist()} ms, hops {W.hop.tolist()}")
    Gw = ev.Grid([W], sg.SEG, dev)
    Ew = sl.Engine([W], sg.SEG, dev)
    flw = torch.as_tensor(Gw.floor(sg.floor_var(FLOOR)), device=dev)
    evw = sg.SegEvaluator(Gw, Gw.floor(sg.floor_var(FLOOR)), N=12, fused=3)
    tw = Gw.t
    rows = []
    for k in (21, 29, 37, 45):
        for v in (30, 60, 100):
            c = sg.Clip(k, v, 6.0, [("main", 0)])
            A = rec_levels(G, c)[0].double()
            y = load_take("main", k, v, 0, 6.0) + N.noise(sg.SEG, FLOOR, take_seed("main", k, v, 0, 6.0))
            aw = Ew.audio(y[None])
            Aw = Gw.from_engine({0: [q_[0] for q_ in aw[0]]}).double()
            w = G.w * torch.as_tensor(G.keep(c.t_end), device=dev)
            winw = np.repeat(W.win, Gw.ncell)
            ww = torch.as_tensor(((tw - winw >= 0.02) & (tw + winw <= c.t_end - 0.02)) * np.repeat(W.weight, Gw.ncell), device=dev)
            res = {}
            for nm, shift, ddb in (("as fitted", None, 0.0), ("onset +3 ms", {"ham": 0.003}, 0.0), ("level +1 dB", None, 1.0)):
                q = nums.at(k, v)
                if ddb:
                    with torch.no_grad():
                        for nn in ("cdb" + str(k),):
                            nums.p[nn] += ddb
                with torch.no_grad():
                    E, ctx = sg.model_levels(G, sg.Batch([c], st, nums.M), nums, grad=False, shift=shift)
                    pp, ctx2 = sg.Batch([c], st, nums.M).build(nums, shift)
                    pl = evw.plan({kk: vv.detach() for kk, vv in pp.items()})
                    Ewl = evw.levels({kk: vv.detach() for kk, vv in pp.items()}, pl)
                    Nw = 0.0
                if ddb:
                    with torch.no_grad():
                        nums.p["cdb" + str(k)] -= ddb
                Et = E[0] + G.floor
                r = A / Et
                cl = (w.double() * (r - torch.log(r) - 1))
                bylook = [float(cl[torch.as_tensor(G.li == li, device=dev)].sum()) for li in range(3)]
                Ew_ = Ewl + flw
                rw = Aw / Ew_
                cw = float((ww * (rw - torch.log(rw) - 1)).sum())
                res[nm] = (bylook, cw)
            b0, w0 = res["as fitted"]
            line = []
            for nm in ("onset +3 ms", "level +1 dB"):
                b1, w1 = res[nm]
                line.append(f"{nm}: three looks {sum(b1) - sum(b0):+.1f} (quarter {b1[0] - b0[0]:+.1f}, ERB {b1[1] - b0[1]:+.1f}, octave {b1[2] - b0[2]:+.1f}), the wide look {w1 - w0:+.2f}")
            rows.append((k, v, [sum(res[n][0]) - sum(b0) for n in ("onset +3 ms", "level +1 dB")], [res[n][1] - w0 for n in ("onset +3 ms", "level +1 dB")]))
            log(f"   key {k} v{v}: cost as fitted {sum(b0):.1f} (wide look {w0:.2f}); " + "; ".join(line))
    R = np.array([r_[2] + r_[3] for r_ in rows])
    log(f"   READ: over the 12 notes the cost rises {R[:, 0].mean():.1f} for 3 ms against {R[:, 1].mean():.1f} for 1 dB (ratio {R[:, 0].mean() / R[:, 1].mean():.2f}); "
        f"the wide look alone {R[:, 2].mean():.2f} against {R[:, 3].mean():.2f} (ratio {R[:, 2].mean() / max(R[:, 3].mean(), 1e-9):.2f}); the wide look adds "
        f"{100 * R[:, 2].mean() / R[:, 0].mean():.1f} % to the onset's change and {100 * R[:, 3].mean() / R[:, 1].mean():.1f} % to the level's")


# ---------------------------------------------------------------- D: the network on all 88 keys

KEYS88 = tuple(range(21, 109))
BODY_KT_D = np.array([0, 1, 2, 4, 8, 16, 32, 64]) / 1e3


def save_net(path, nums, scheme, keys, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bf, br = (x.detach().cpu().numpy() for x in nums.body())
    torch.save(dict(state={k: v.detach().cpu() for k, v in nums.state_dict().items()}, scheme=scheme, keys=list(keys), bf=bf, br=br, net=True, extra=extra or {}), path)


def load_any(path, dev):
    z = torch.load(path, map_location="cpu", weights_only=False)
    if not z.get("net"):
        return load_nums(path, dev)
    if z["extra"].get("bodycurve"):
        sg.BODY_KT = BODY_KT_D
    sg.IMAGES = bool(z["extra"].get("images", False))
    sg.set_form(**z["extra"].get("form", {}))
    if os.environ.get("UP_ZERO") == "0":                                  # an old read as it was made, with the key-up's first knot (FORM up_zero)
        sg.FORM["up_zero"] = False
    sg.set_found(z["extra"].get("found"))                                 # the rows found from the takes the numbers were made with (none before 2026-12-15)
    st = statics(z["keys"], z["scheme"])
    nums = sg.Net(st, z["bf"], z["br"], dev)
    nums.load_state_dict({k: v.to(dev) for k, v in grow_state(sg.drop_bands(z["state"], nums), nums).items()})
    return nums, st, z


def bank_ncl(k):
    """The bank's partials (clusters) of key k, before any found row."""
    return len(sm.key_data(k).clusters)


def grow_state(state, nums):
    """A network's numbers saved on rows other than nums' (sg.FOUND): per key the bank's rows kept in place (a replaced row keeps its own vector and
    law), each added row's partial vector and law table copied from the bank's partial nearest in frequency (KeyStatic.src). As it is when they match."""
    if state["up"].shape[0] == nums.up.shape[0]:
        return state
    out, up, n = dict(state), [], 0
    for k in sorted(nums.st):
        ks, nb = nums.st[k], bank_ncl(k)
        rows = state["up"][n:n + nb]
        n += nb
        new = [ks.src[j] for j in range(nb, ks.ncl)]
        up.append(torch.cat([rows, rows[new]]) if new else rows)
        if not new:
            continue
        for nm in ("p.ldb", "p.lrad"):
            if nm + str(k) in state:
                x = state[nm + str(k)]
                out[nm + str(k)] = torch.cat([x, x[:, new]], 1)
        if "r.c" + str(k) in state:
            x = state["r.c" + str(k)]
            out["r.c" + str(k)] = torch.cat([x, x[new]], 0)
    assert n == state["up"].shape[0], "the saved rows are not the bank's"
    out["up"] = torch.cat(up)
    return out


def cmd_fitd(a):
    """python scripts/spec_gen.py fitd RUN scheme=ms split=choose minutes=15 lam=100 bs=16 [start=RUN/nums.pt] [the form's switches: phase=const ..]
    [cost=logsqk:4] [thin=8] [stallon=fit plateau=3 halvings=2]: the cost (as notefloor's), the late cells thinned, the stall read on a fixed 240 of
    the fitted clips (the held clips stay the test); with start= the body's modes are the start file's (its bf, br: M from netstart)
    (before 2026-12-14 the split was phase=choose|final; phase now names the form's phase when it is const or turn)"""
    opt_ = dict(x.split("=") for x in a.rest)
    scheme = opt_.get("scheme", "ms")
    phase = opt_.get("split", opt_.get("phase", "choose") if opt_.get("phase") in ("choose", "final") else "choose")
    if opt_.get("phase") in ("choose", "final"):
        del opt_["phase"]
    minutes, lam, bs = float(opt_.get("minutes", 15)), float(opt_.get("lam", 100)), int(opt_.get("bs", 16))
    global COST
    COST = opt_.get("cost", "is")
    thin = int(opt_.get("thin", 0))
    sg.IMAGES = opt_.get("images", "1") == "1"
    if opt_.get("bodycurve", "1") == "1":
        sg.BODY_KT = BODY_KT_D
    fm = form_from(opt_)
    sg.set_form(**fm)
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    keys_ = KEYS88 if opt_.get("keys", "88") == "88" else tuple(N.KEYS12)
    cl = clips_for(keys_, phase)
    start = opt_.get("start")
    z0 = torch.load(start, map_location="cpu", weights_only=False) if start else None
    sg.set_found(opt_.get("found") or (z0["extra"].get("found") if z0 is not None else None))     # found=RUN/found.pt: the rows found from the takes
    st = statics(keys_, scheme)
    if start:
        bf, br0 = np.asarray(z0["bf"]), np.asarray(z0["br"])
        if sg.FORM.get("qmax", 0.0) > 0:                                  # the file's rates are after the cap: back to the raw rates the Net stores
            br0 = np.maximum(br0 - np.pi * np.abs(bf) / sg.FORM["qmax"], 1e-3)
        nums = sg.Net(st, bf, br0, dev)
    else:
        bf = body_init(M_BODY)
        nums = sg.Net(st, bf, np.full(M_BODY, 10.0), dev)
    if start:
        nums.load_state_dict({k: v.to(dev) for k, v in grow_state(sg.drop_bands(z0["state"], nums), nums).items()})
        if sg.FORM["up_zero"]:                                             # the law's first knot is no number: 0 in the file too, for whoever reads the tables
            with torch.no_grad():
                for nm, q in nums.p.items():
                    if nm.startswith(("ldb", "lrad")):
                        q[..., 0] = 0.0
    log(f"== D the network on all 88 keys ({now()}; scripts/spec_gen.py fitd {a.run} {' '.join(a.rest)}) ==")
    log(f"   knots {scheme}; phase {phase}: fitted clips {len(cl['fit'])} ({sum(len(c.takes) for c in cl['fit'])} takes), held back {len(cl['val'])}, never fitted "
        f"{len(cl['held'])} (velocities 50 and 90 never fitted); the network: a vector of 16 per key, 4 per (key, partial), heads of two hidden layers of 96; "
        f"{sum(q.numel() for q in nums.parameters())} numbers (the damper's law tables {sum(q.numel() for n, q in nums.p.items())}); the prior (vectors and the "
        f"batch's curves to zero) lam {lam:g}; batches of {bs}; a budget of {minutes:g} min; the mirror term {'on' if sg.IMAGES else 'off'} (A2); the body's strike "
        f"under a gain curve per key and velocity {'at ' + str(np.round(sg.BODY_KT * 1e3).tolist()) + ' ms' if sg.BODY_KT is not None else 'no'} (the one addition that helped in C's focused fits)")
    D = Data(G, cl["fit"] + cl["val"])
    t0 = sync()
    cpath = SCR + f"levels_{phase}_{len(keys_)}keys.pt"          # the takes' levels kept between runs (the same clips, the same floor's noise)
    if os.path.exists(cpath):
        D.cache.update(torch.load(cpath, weights_only=False))
    for c in cl["fit"] + cl["val"]:
        D.A(c)
    if not os.path.exists(cpath):
        torch.save(D.cache, cpath)
    log(f"   the recordings' levels read in {sync() - t0:.0f} s ({cpath})")
    val = cl["val"] or None
    if opt_.get("stallon") == "fit":
        val = [cl["fit"][i] for i in np.random.default_rng(2).choice(len(cl["fit"]), 240, replace=False)]
        log(f"   the stall read on a fixed random 240 of the {len(cl['fit'])} fitted clips (the held clips are never fitted)")
    elif val and len(val) > 240:
        val = [val[i] for i in np.random.default_rng(2).choice(len(val), 240, replace=False)]
        log(f"   held-back cost read on a fixed random 240 of the {len(cl['val'])} held-back clips")
    if opt_.get("time", "0") == "1":
        rng = np.random.default_rng(0)
        cb = [cl["fit"][i] for i in rng.choice(len(cl["fit"]), bs, replace=False)]
        for rep in range(3):
            t0 = sync()
            nums.zero_grad()
            c, w, ctx = batch_cost(G, D, cb, st, nums, grad=True)
            t1 = sync()
            t2 = sync()
            sur = time_grads(G, D, cb, st, nums, ctx, 1.0)
            t3 = sync()
            (c.sum() / w.sum() + nums.prior(lam, 1.0) / w.sum() + sur).backward()
            t2 = sync() - (t3 - t2)
            log(f"   a step of {bs}: forward {t1 - t0:.2f} s, backward {t2 - t1:.2f} s, the times' differences {t3 - t2:.2f} s; peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return
    prior = lambda q, rs: q.prior(lam, rs)
    freeze = ()
    if fm:
        ps = sg.PriorSet(lam=lam, rough=float(opt_.get("rough", 30)), lam_t=float(opt_.get("lam_t", 100)), pull=float(opt_.get("pull", 0)),
                         lam_r=float(opt_.get("lam_r", 100)), lam_rv=float(opt_.get("lam_rv", 100)))
        prior = lambda q, rs: q.prior_form(ps, rs)
        freeze = ("lrad",) if sg.FORM["phase"] == "const" else ()
        log(f"   the form {sg.FORM}; priors lam {ps.lam:g}, roughness {ps.rough:g}, delays {ps.lam_t:g}, the noise's pull {ps.pull:g}, the tables {ps.lam_r:g} / "
            f"{ps.lam_rv:g}; the law's turns {'frozen (data)' if freeze else 'learnt'}; noise knots {np.round(sg.NOISE_KS * 1e3, 1).tolist()} ms; "
            f"the step {'kept and halved where the held-back cost stalls (' + opt_.get('plateau', '0') + ' checks)' if opt_.get('plateau') else 'falling over the budget'}")
    extra = lambda hist: dict(hist=hist, lam=lam, phase=phase, bodycurve=sg.BODY_KT is not None, images=sg.IMAGES, form=dict(sg.FORM), found=sg.FOUND_PATH)
    if sg.FOUND:
        log(f"   the rows found from the takes: {sg.FOUND_PATH} ({sum(len(v) for v in sg.FOUND.values())} rows on {len(sg.FOUND)} keys)")
    plateau = int(opt_["plateau"]) if "plateau" in opt_ else None
    hist = fit(G, D, cl["fit"], st, nums, log, 100000, bs, val=val, every=int(opt_.get("every", 100)), budget_s=minutes * 60, stall=5 if val else None,
               prior=prior, freeze=freeze, plateau=plateau, lr_scale=float(opt_.get("lr", 1.0)), thin=thin, halvings=int(opt_.get("halvings", 3)),
               save=(lambda q: save_net(out + "nums.pt", q, scheme, keys_, extra([])) if plateau else None))
    save_net(out + "nums.pt", nums, scheme, keys_, extra(hist))
    bounds_report(nums, log)
    log(f"   saved {out}nums.pt")


# ---------------------------------------------------------------- the partials the bank lacks, found from the takes (2026-12-15)

FIND_TOP = 11000.0             # partials up to here (the count's reach)
FIND_V = (30, 60, 100, 127)     # the velocities the bank's rows are judged at (the count's)
FIND_SEARCH = 0.012             # the search round the inharmonicity's guess (+-1.2 %, and under 0.4 of the spacing to the next partial)
FIND_AGREE = 1.5                # Hz: takes 0 and 1 put the line within this (or 0.03 %)
FIND_OFF = 0.002                # a bank cluster further than 0.2 % from the take's line is off it


FIND_SEP = 1.5                  # a partial's own cells: a filter's sd from every other partial times this (the finest look only)


def own_cells(fc, sfw, F, look=None):
    """(index into F of each cell's nearest frequency, a cell's own: within half a filter width (sd) of it and FIND_SEP widths from every other; with
    look (the cells' look index) the finest look's only: a wide look's filter takes in every line near the partial)."""
    F = np.asarray(F, float)
    if len(F) == 1:
        own = np.abs(fc - F[0]) < 0.5 * sfw
        return np.zeros(len(fc), int), own if look is None else own & (look == 0)
    j = np.clip(np.searchsorted(F, fc), 1, len(F) - 1)
    dl, dr = fc - F[j - 1], F[j] - fc
    i1 = np.where(dl < dr, j - 1, j)
    d1 = np.minimum(dl, dr)
    lo = np.where(i1 > 0, np.abs(fc - F[np.clip(i1 - 1, 0, len(F) - 1)]), 1e9)
    hi = np.where(i1 < len(F) - 1, np.abs(fc - F[np.clip(i1 + 1, 0, len(F) - 1)]), 1e9)
    own = (d1 < 0.5 * sfw) & (np.minimum(lo, hi) > FIND_SEP * sfw)
    return i1, own if look is None else own & (look == 0)


def inharm_guess(keys):
    """Per key (f1 / the nominal pitch, B) from its bank clusters (numbered by the nominal pitch; (f / n)^2 = f1^2 (1 + B n^2)), each the median of the
    keys within 3 that have two numbered clusters or more (a misplaced cluster of one key does not move it)."""
    own = {}
    for k in keys:
        kd = sm.key_data(k)
        fb = np.array(sorted(float(np.mean(kd.f[kd.cl == c])) for c in kd.clusters))
        f0 = sg.f0_nominal(k)
        n = np.maximum(1, np.round(fb / f0))
        n, ix = np.unique(n, return_index=True)
        fb = fb[ix]
        if len(n) < 2:
            continue
        A = np.stack([np.ones(len(n)), n ** 2], 1)
        sol, *_ = np.linalg.lstsq(A, (fb / n) ** 2, rcond=None)
        if sol[0] > 0:
            own[k] = (np.sqrt(sol[0]) / f0, max(sol[1] / sol[0], 0.0))
    out = {}
    for k in keys:
        nb = [own[j] for j in range(k - 3, k + 4) if j in own]
        if not nb:
            nb = [own[min(own, key=lambda j: abs(j - k))]]
        out[k] = (float(np.median([x[0] for x in nb])), float(np.median([x[1] for x in nb])))
    return out


def find_line(ys, guess, half, t0=0.02, t1=0.42):
    """The line nearest the strongest round `guess` (+- half Hz) in each take (Hann, 0.02-0.42 s, 0.18 Hz bins, the peak refined by a parabola):
    ([per take (f, dB)], a second line within 0.4 % and 6 dB of the first in every take or None)."""
    nfft = 1 << 17
    fr = np.fft.rfftfreq(nfft, 1 / SR)
    sel = np.abs(fr - guess) < half
    out, second = [], []
    for y in ys:
        seg = y[sg.PRE + int(t0 * SR):sg.PRE + int(t1 * SR)]
        Y = 10 * np.log10(np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft)) ** 2 + 1e-30)
        idx = np.nonzero(sel)[0]
        i = idx[np.argmax(Y[idx])]
        a_, b_, c_ = Y[i - 1], Y[i], Y[i + 1]
        d = 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) if (a_ - 2 * b_ + c_) != 0 else 0.0
        f = fr[i] + d * (fr[1] - fr[0])
        out.append((float(f), float(b_)))
        from scipy.signal import find_peaks
        near = idx[np.abs(fr[idx] - f) < 0.004 * f]
        pk, _ = find_peaks(Y[near])
        pk = [near[p] for p in pk if abs(fr[near[p]] - f) > 2.0 and Y[near[p]] > b_ - 6]
        second.append(float(fr[max(pk, key=lambda p: Y[p])]) if pk else None)
    sec = None
    if all(x is not None for x in second) and abs(second[0] - second[1]) < max(FIND_AGREE, 3e-4 * second[0]):
        sec = float(np.mean(second))
    return out, sec


def line_decay(ys, fs, t0=0.02, t1=1.5, frame=0.2, hop=0.05):
    """1/s (amplitude): the line's level in the takes over time (Hann frames of 0.2 s, +-10 Hz of each mode), a straight fit in dB while within 30 dB
    of its first frame and before a fall of 12 dB from one frame to the next (Pianoteq ends a partial so); the takes' mean."""
    nfft = 1 << 14
    fr = np.fft.rfftfreq(nfft, 1 / SR)
    m = np.zeros(len(fr), bool)
    for f in fs:
        m |= np.abs(fr - f) < 10.0
    rates = []
    for y in ys:
        L, T = [], []
        t = t0
        n = int(frame * SR)
        while t + frame < t1:
            seg = y[sg.PRE + int(t * SR):sg.PRE + int(t * SR) + n]
            L.append(10 * np.log10((np.abs(np.fft.rfft(seg * np.hanning(n), nfft)) ** 2)[m].sum() + 1e-30))
            T.append(t + frame / 2)
            t += hop
        L, T = np.array(L), np.array(T)
        stop = len(L)
        for i in range(1, len(L)):
            if L[i] < L[0] - 30 or L[i - 1] - L[i] > 12:
                stop = i
                break
        if stop >= 3:
            sl = np.polyfit(T[:stop], L[:stop], 1)[0]
            rates.append(float(np.clip(-sl * math.log(10) / 20, 0.3, 60.0)))
    return float(np.mean(rates)) if rates else None


def cmd_findrows(a):
    """python scripts/spec_gen.py findrows RUN net=runs/spec_gen/d_r5/nums.pt [keys=21-108]: every key's partials up to 11 kHz judged against the
    takes (0 and 1) in their own cells; a partial the bank lacks, or holds 20 dB or more under the take off the take's line, is found from the takes
    (frequency, decay, one mode or a pair) and its level set per table velocity from the takes through the network's expectation. Saves RUN/found.pt
    (sg.set_found) and RUN/nums.pt (the network's numbers on the grown rows; fitd start=)."""
    opt_ = dict(x.split("=") for x in a.rest)
    out = RUNS + a.run + "/"
    os.makedirs(out, exist_ok=True)
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    sg.set_found(None)
    net0, st0, z = load_any(opt_.get("net", RUNS + "d_r5/nums.pt"), dev)
    if "keys" in opt_:
        lo_, hi_ = (int(x) for x in opt_["keys"].split("-"))
        keys = [k for k in z["keys"] if lo_ <= k <= hi_]
    else:
        keys = list(z["keys"])
    G = sg.Grids(dev, FLOOR)
    fc = np.asarray(G.fc)
    sfw = G.g1.sf[G.g1.fi]
    t = np.asarray(G.t) - sg.PRE / SR
    fl = G.floor.double().cpu().numpy()
    li = np.asarray(G.li)
    WIN = ((0.010, 0.150), (0.150, 0.600))
    over_floor = 6 + 10 * np.log10(1 + 10 ** -0.6)                    # the take (the floor's noise in) 6 dB over the floor once the floor is out
    log(f"== the partials the bank lacks, found from the takes ({now()}; scripts/spec_gen.py findrows {a.run} {' '.join(a.rest)}) ==")
    log(f"   keys {keys[0]}-{keys[-1]}; partials up to {FIND_TOP:g} Hz; a partial's own cells: the finest look's, within half a filter width (sd), {FIND_SEP:g} widths from every other partial to Nyquist; "
        f"judged at velocities {FIND_V} (the count's); the line searched +-{FIND_SEARCH * 100:g} % round the inharmonicity's guess (the neighbours' median), "
        f"takes 0 and 1 to agree within {FIND_AGREE} Hz; a bank cluster off the line by over {FIND_OFF * 100:g} % and 20 dB or more under is replaced")
    guess = inharm_guess(z["keys"])

    def rows_in(st_, nums_, k, v):
        """The partials' expected levels (no body, no noise) [n] of key k at v, one clip."""
        b = sg.Batch([sg.Clip(k, v, 6.0, [("main", 0)])], st_, nums_.M)
        with torch.no_grad():
            p, ctx = b.build(nums_)
            isb = p["strike"] >= ctx["nmember"]
            return _eval_rows(G, p, ~isb).cpu().numpy()

    def take_cells(k, v):
        c = sg.Clip(k, v, 6.0, [("main", 0), ("main", 1)])
        return rec_levels(G, c).double().mean(0).cpu().numpy(), Data(G, [c]).w(c).double().cpu().numpy()

    rows, notes, tally = {}, [], dict(no_line=0, disagree=0, added=0, replaced=0, kept_off=0)
    for k in keys:
        ks = st0[k]
        r1, B = guess[k]
        f0 = sg.f0_nominal(k)
        fn = lambda n: n * f0 * r1 * math.sqrt(1 + B * n * n)
        nmax = 1
        while fn(nmax + 1) < FIND_TOP:
            nmax += 1
        cl = {}                                                            # n -> the bank's cluster (numbered by the guess)
        for ci, f in enumerate(ks.fbar):
            n = int(np.argmin([abs(fn(m) - f) for m in range(1, nmax + 2)])) + 1
            if abs(fn(n) - f) < 0.03 * f and n not in cl:
                cl[n] = ci
        nall = nmax
        while fn(nall + 1) < SR / 2:
            nall += 1
        F = sorted(set([fn(n) for n in range(1, nall + 2) if n not in cl] + [float(x) for x in ks.fbar]))     # every partial to Nyquist, found or guessed
        nearest, own = own_cells(fc, sfw, F, li)
        TV = {}
        for v in sorted(set(FIND_V) | set(sg.FV)):
            TV[v] = take_cells(k, v)
        EV = {v: rows_in(st0, net0, k, v) for v in FIND_V}
        cand = []
        for n in range(1, nmax + 1):
            fx = float(ks.fbar[cl[n]]) if n in cl else fn(n)
            mine = own & (nearest == int(np.argmin(np.abs(np.array(F) - fx))))
            lv = {}
            for v, (A, w) in TV.items():
                for wi, (a_, b_) in enumerate(WIN):
                    m = mine & (t >= a_) & (t < b_) & (w > 0)
                    if m.sum() < 2:
                        continue
                    L = lambda X: 10 * np.log10(max((w * X)[m].sum() / w[m].sum(), 1e-30))
                    lv[(v, wi)] = (L(A), L(fl), L(EV[v]) if v in EV else None, m)
            heard = [(v, wi) for (v, wi), x in lv.items() if x[0] - x[1] >= over_floor]
            if not heard:
                if n not in cl:
                    tally["no_line"] += 1
                continue
            if n in cl:
                under = [(v, wi) for (v, wi) in heard if lv[(v, wi)][2] is not None and lv[(v, wi)][0] - lv[(v, wi)][2] >= 20]
                if not under:
                    continue
            cand.append((n, fx, heard, lv))
        if not cand:
            continue
        found = []
        for n, fx, heard, lv in cand:
            vbest = max(heard, key=lambda x: lv[x][0] - lv[x][1])[0]
            ys = [load_take("main", k, vbest, tk, 6.0) for tk in (0, 1)]
            g = fn(n)
            sp = min(abs(fn(n + 1) - g), abs(g - fn(n - 1)) if n > 1 else 1e9)
            half = min(FIND_SEARCH * g, 0.4 * sp)
            pk, sec = find_line(ys, g, half)
            if abs(pk[0][0] - pk[1][0]) > max(FIND_AGREE, 3e-4 * pk[0][0]):
                tally["disagree"] += 1
                notes.append(f"key {k} n{n}: the takes disagree ({pk[0][0]:.1f} / {pk[1][0]:.1f} Hz, {pk[0][1]:.0f} / {pk[1][1]:.0f} dB in the 0.02-0.42 s "
                             f"spectrum at v{vbest}; the guess {g:.1f} Hz), not taken")
                continue
            fl_ = float(np.mean([x[0] for x in pk]))
            fs = [fl_] + ([sec] if sec is not None else [])
            if n in cl:
                off = abs(float(ks.fbar[cl[n]]) / fl_ - 1)
                if off <= FIND_OFF:
                    tally["kept_off"] += 1
                    notes.append(f"key {k} n{n}: the bank's cluster {ks.fbar[cl[n]]:.1f} Hz is at the take's line {fl_:.1f} Hz but 20 dB or more under (a curve's matter), kept")
                    continue
            rate = line_decay(ys, fs)
            if rate is None:
                notes.append(f"key {k} n{n}: no decay read at v{vbest}, not taken")
                continue
            e = dict(kind="replace" if n in cl else "add", ci=cl.get(n), n=n, f=np.array(fs), rate=np.full(len(fs), rate), vdb={v: 0.0 for v in sg.FV},
                     heard={f"{v}/{wi}": round(lv[(v, wi)][0] - lv[(v, wi)][1], 1) for v, wi in heard}, guess=g, vbest=vbest,
                     bank=float(ks.fbar[cl[n]]) if n in cl else None)
            found.append(e)
        if not found:
            continue
        rows[k] = found
        # the levels: each found row's level per table velocity from the takes in its own cells, 10-150 ms, through the network's expectation
        sg.FOUND = {k: found}
        st1 = {k: sg.KeyStatic(k, z["scheme"])}
        sg.FOUND = {}
        ks1 = st1[k]
        net1 = net_for(st1, net0, z, dev)
        Fg = np.array(sorted(set([fn(n) for n in range(1, nall + 2) if n not in cl and not any(e["n"] == n for e in found)] + [float(x) for x in ks1.fbar])))
        near1, own1 = own_cells(fc, sfw, Fg, li)
        lev = {}
        for v in sg.FV:
            A, w = TV[v]
            def set_all(x):
                ks1._mem = {}
                for j, (idx, _) in enumerate(ks1.extra):
                    ks1.extra[j] = (idx, {u: x for u in sg.FV})
            set_all(0.0)
            E1 = rows_in(st1, net1, k, v)
            set_all(sg.FOUND_NONE)
            E0 = rows_in(st1, net1, k, v)
            for i, e in enumerate(found):
                m = own1 & (near1 == int(np.argmin(np.abs(Fg - float(np.mean(e["f"])))))) & (t >= 0.01) & (t < 0.15) & (w > 0)
                L = lambda X: 10 * np.log10(max((w * X)[m].sum() / max(w[m].sum(), 1e-30), 1e-30))
                lt, lf_, l1, l0 = L(A), L(fl), L(E1), L(E0)
                lev[(i, v)] = (10 * np.log10(max(10 ** (lt / 10) - 10 ** (lf_ / 10), 1e-30)) - 10 * np.log10(max(10 ** (l1 / 10) - 10 ** (l0 / 10), 1e-30)), lt - lf_ >= over_floor)
        kept = []
        for i, e in enumerate(found):
            ok = [v for v in sg.FV if lev[(i, v)][1]]
            if not ok:                                                     # the found line not 6 dB over the floor in its own cells at any table velocity
                tally["no_line"] += 1
                notes.append(f"key {k} n{e['n']}: the line found at {' + '.join(f'{x:.1f}' for x in e['f'])} Hz is not 6 dB over the floor in its own cells "
                             f"at any table velocity, no row")
                continue
            kept.append(e)
            vdb = {v: float(lev[(i, v)][0]) if v in ok else sg.FOUND_NONE for v in sg.FV}     # not read at v (not 6 dB over the floor in its own cells): nothing there
            e["vdb"], e["read"] = vdb, ok
            tally["replaced" if e["kind"] == "replace" else "added"] += 1
            what = e["kind"] if e["bank"] is None else f"{e['kind']} of the bank cluster at {e['bank']:.1f} Hz"
            log(f"   key {k} n{e['n']} ({what}): guess {e['guess']:.1f} Hz, "
                f"found {' + '.join(f'{x:.1f}' for x in e['f'])} Hz at v{e['vbest']}, decay {e['rate'][0]:.1f} /s; heard (dB over the floor) "
                f"{ {kk: float(x) for kk, x in e['heard'].items()} }; level per mode (dB) " + " ".join(f"v{v}:{vdb[v]:.0f}" if v in ok else f"v{v}:none" for v in sg.FV))
        if kept:
            rows[k] = kept
        else:
            del rows[k]
    for x in notes:
        log("   " + x)
    torch.save(dict(rows=rows, made=now()), out + "found.pt")
    log(f"   rows added {tally['added']}, replaced {tally['replaced']}; bank clusters at the line but under, kept {tally['kept_off']}; takes disagreeing "
        f"{tally['disagree']}; partials the bank lacks with no line 6 dB over the floor at any velocity (no row) {tally['no_line']}; saved {out}found.pt")
    sg.set_found(out + "found.pt")
    st2 = statics(z["keys"], z["scheme"])
    net2 = sg.Net(st2, z["bf"], z["br"], dev)
    net2.load_state_dict({kk: v.to(dev) for kk, v in grow_state(sg.drop_bands(z["state"], net2), net2).items()})
    ex = dict(z["extra"])
    ex["found"] = out + "found.pt"
    save_net(out + "nums.pt", net2, z["scheme"], z["keys"], ex)
    log(f"   the network's numbers on the grown rows: {out}nums.pt")


def net_for(st_, net0, z, dev):
    """A network on statics st_ (some keys, grown rows) with net0's numbers: the shared heads and body as they are, the keys' rows grown."""
    n = sg.Net(st_, z["bf"], z["br"], dev)
    sd = {kk: v for kk, v in net0.state_dict().items()}
    keys0 = sorted(net0.st)
    ki = [keys0.index(k) for k in sorted(st_)]
    sd["ek"] = sd["ek"][ki]
    ups = []
    for k in sorted(st_):
        nb = net0.st[k].ncl
        rows = sd["up"][net0.poff[k]:net0.poff[k] + nb]
        new = [st_[k].src[j] for j in range(nb, st_[k].ncl)]
        ups.append(torch.cat([rows, rows[new]]) if new else rows)
        for nm in ("p.ldb", "p.lrad"):
            if nm + str(k) in sd and new:
                sd[nm + str(k)] = torch.cat([sd[nm + str(k)], sd[nm + str(k)][:, new]], 1)
    sd["up"] = torch.cat(ups)
    sd = {kk: v for kk, v in sd.items() if not (kk.startswith("p.") or kk.startswith("r.")) or any(kk.endswith(str(k)) and kk[2:-len(str(k))].isalpha() for k in st_)}
    n.load_state_dict(sd)
    return n


# ---------------------------------------------------------------- E: the listening set

SET12 = [(24, 30, 6.0, ("main", 2)), (36, 100, 6.0, ("main", 2)), (48, 60, 6.0, ("main", 2)), (60, 30, 6.0, ("main", 2)), (72, 112, 6.0, ("main", 2)),
         (84, 60, 6.0, ("main", 2)), (96, 100, 6.0, ("main", 2)), (36, 50, 0.045, ("rel_held", 1)), (48, 80, 0.2, ("rel_held", 1)),
         (60, 80, 0.2, ("rel_held", 1)), (72, 50, 0.6, ("rel_held", 1)), (84, 80, 0.045, ("rel_held", 1))]
BANDS_OCT = [(0, 125), (125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 12000)]


def band_times(y, on, up, end):
    """[time stretch, octave band] energies (sum of squares of the band-passed signal) and the stretches' names."""
    st = [("-100-0 ms", on - 0.1, on), ("0-10 ms", on, on + 0.01), ("10-40 ms", on + 0.01, on + 0.04), ("40-150 ms", on + 0.04, on + 0.15),
          ("0.15-0.6 s", on + 0.15, on + 0.6), ("0.6 s-up", on + 0.6, up), ("up-up+150 ms", up, up + 0.15), ("up+150 ms-end", up + 0.15, end)]
    st = [x for x in st if x[2] > x[1] + 1e-4]
    n = 1 << int(math.ceil(math.log2(len(y))))
    Y = np.fft.rfft(y, n)
    fr = np.fft.rfftfreq(n, 1 / SR)
    out = np.zeros((len(st), len(BANDS_OCT)))
    for j, (lo, hi) in enumerate(BANDS_OCT):
        x = np.fft.irfft(Y * ((fr >= lo) & (fr < hi)), n)[:len(y)] ** 2
        for i, (_, a_, b_) in enumerate(st):
            out[i, j] = x[int(a_ * SR):int(b_ * SR)].sum()
    return out, [x[0] for x in st]


def cmd_listen(a):
    """python scripts/spec_gen.py listen RUN [out=samples/gen_notes] [cut=smooth|brick]: brick is the noise's band cut the first set was drawn with."""
    import soundfile as sfile
    opt_ = dict(x.split("=") for x in a.rest)
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dst = opt_.get("out", "samples/gen_notes")
    os.makedirs(dst, exist_ok=True)
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    gen, st, z = load_any(out + "nums.pt", dev)
    log(f"== E the listening set ({now()}; scripts/spec_gen.py listen {a.run}): {dst}/ ==")
    log("   12 notes: the take (never fitted) as the open reference, a blind pair of today's player (scaffold74f: one member drawn by its weight, its whole "
        "waveform with its start and release) and the generated model's draw (one member drawn by its weight at a random phase, the body at random phases, the "
        "noise drawn); no test floor; from 0.3 s before the note-on to 2 s after the key-up; WAV 16 bit, one gain for every file; the order A/B balanced (six "
        "each way, the key in key.txt)")
    rng = np.random.default_rng(20261213)
    order = rng.permutation([0] * 6 + [1] * 6)
    files, keyl = [], []
    t0 = int(sg.PRE - 0.3 * SR)
    for i, (k, v, h, take) in enumerate(SET12):
        c = sg.Clip(k, v, h, [take])
        ref = load_take(take[0], k, v, take[1], h)
        kd = st[k].kd if k in st else statics([k], z["scheme"])[k].kd
        xs, w = today_members(kd, v, h)
        today = xs[rng.choice(len(w), p=w / w.sum())].cpu().numpy()
        g = sg.draw(sg.Batch([c], st, gen.M), gen, G, np.random.default_rng([7, i]), floor_db=None, cut=opt_.get("cut", "smooth"))[0]
        end = sg.PRE + int((h + 2.0) * SR)
        clips = [x[t0:end] for x in (ref, today, g)]
        files.append((i, k, v, h, clips))
        keyl.append(f"{i + 1:02d}: key {k} velocity {v} hold {h:g} s; A = {'today' if order[i] == 0 else 'generated'}, B = {'generated' if order[i] == 0 else 'today'}")
    peak = max(np.abs(x).max() for f in files for x in f[4])
    gain = 10 ** (-1 / 20) / peak
    log(f"   one gain {20 * np.log10(gain):+.2f} dB for every file (the loudest file's peak at -1 dBFS)")
    rows = []
    for i, k, v, h, (ref, today, g) in files:
        A, B = (today, g) if order[i] == 0 else (g, today)
        for nm, y in (("ref", ref), ("A", A), ("B", B)):
            sfile.write(os.path.join(dst, f"{i + 1:02d}_{nm}.wav"), np.clip(y * gain, -1, 1), SR, subtype="PCM_16")
        on, up = 0.3, 0.3 + h
        end = len(ref) / SR
        er, names = band_times(ref, on, up, end)
        for nm, y in (("today", today), ("generated", g)):
            em, _ = band_times(y, on, up, end)
            d = dB(em / np.maximum(er, 1e-30))
            ok = (er > 1e-9) | (em > 1e-9)
            d = np.where(ok, d, 0.0)
            io, jo = np.unravel_index(np.argmax(d), d.shape)
            iu, ju = np.unravel_index(np.argmin(d), d.shape)
            rows.append((i, nm, d, names))
            log(f"   {i + 1:02d} key {k} v{v} hold {h:g} s, {nm:9s}: most over the take {d[io, jo]:+.1f} dB ({names[io]}, {BANDS_OCT[jo][0]}-{BANDS_OCT[jo][1]} Hz), most under "
                f"{d[iu, ju]:+.1f} dB ({names[iu]}, {BANDS_OCT[ju][0]}-{BANDS_OCT[ju][1]} Hz); all stretches, the whole band: "
                + ", ".join(f"{names[q]} {dB(em[q].sum() / max(er[q].sum(), 1e-30)):+.1f}" for q in range(len(names))))
    log("   the table by band and time (dB, the file over the take; rows the time stretches, columns the octave bands <125 .. 8-12k), per file:")
    for i, nm, d, names in rows:
        log(f"      {i + 1:02d} {nm}:")
        for q, n_ in enumerate(names):
            log(f"         {n_:14s} " + " ".join(f"{x:+6.1f}" for x in d[q]))
    log("   the whole band before the note-on, as written (the gain in): rms over -300..-20 ms and -20..0 ms (dBFS), the take | today's | generated:")
    for i, k, v, h, (ref, today, g) in files:
        lv = lambda y, a_, b_: 10 * np.log10(np.mean((gain * y[int((0.3 + a_) * SR):int((0.3 + b_) * SR)]) ** 2) + 1e-30)
        log(f"      {i + 1:02d} key {k} v{v}: " + " | ".join(f"{lv(y, -0.3, -0.02):6.1f} {lv(y, -0.02, 0.0):6.1f}" for y in (ref, today, g)))
    log("   the start and the glide per file (scripts/spec_audit.py on the clips as written, against the take): the -20 / -40 dB crossings of the 1 ms "
        "envelope, model minus take (ms); partials 1-2's frequency by the phase's slope, model minus take (Hz) at 2-8 / 8-16 / 16-32 / 32-64 / 64-128 ms "
        "(blank: the band too narrow for the stretch):")
    R = AU.Reader(len(files[0][4][0]))
    for i, k, v, h, (ref, today, g) in files:
        if len(ref) != R.T:
            R = AU.Reader(len(ref))
        on, up = int(0.3 * SR), int((0.3 + h) * SR)
        ks = st[k] if k in st else statics([k], z["scheme"])[k]
        parts = audit_parts(ks)
        rr = R.read(ref, on, up, parts)
        line = []
        for nm, y in (("today", today), ("generated", g)):
            rm = R.read(y, on, up, parts)
            gl = rm["glide"][:2] - rr["glide"][:2]
            line.append(f"{nm} start {rm['t20'] - rr['t20']:+.2f} / {rm['t40'] - rr['t40']:+.2f} ms, glide " + " ".join(
                (f"{np.nanmean(gl[:, w]):+.1f}" if np.isfinite(gl[:, w]).any() else "  .") for w in range(5)))
        log(f"      {i + 1:02d} key {k} v{v} hold {h:g} s: " + "; ".join(line))
    open(os.path.join(dst, "key.txt"), "w").write("\n".join(keyl) + "\n")
    log(f"   written {3 * len(files)} files and key.txt")


def cmd_diag(a):
    """python scripts/spec_gen.py diag RUN [what=val|fit|held]: where the cost sits, the generated model beside today's scaffold on the same clips and
    takes: per region and octave the cost per weighted cell and the signed mean dB of take over model."""
    opt_ = dict(x.split("=") for x in a.rest)
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    nums, st, z = load_any(out + "nums.pt", dev)
    phase = z["extra"].get("phase", "final")
    what = opt_.get("what", "val" if phase == "choose" else "held")
    clips = clips_for(z["keys"], phase)[what]
    if what == "held":
        clips = [sg.Clip(c.key, c.vel, c.hold, [c.takes[-1]] if c.takes[0][0] == "main" else c.takes[:1], role="held") for c in clips]
    if len(clips) > 240:
        clips = [clips[i] for i in np.random.default_rng(3).choice(len(clips), 240, replace=False)]
    D = Data(G, clips)
    nb = NREG * 8
    acc = {m: [np.zeros(nb) for _ in range(3)] for m in ("gen", "today")}
    for c in clips:
        with torch.no_grad():
            E, ctx = sg.model_levels(G, sg.Batch([c], st, nums.M), nums, grad=False)
        Et = today_levels(G, st[c.key].kd, c.vel, c.hold)
        A = D.A(c).double()
        w = D.w(c).double()
        rg = regions7(G.t, sg.PRE / SR, sg.PRE / SR + c.hold)
        b = torch.as_tensor(rg * 8 + G.oct, device=dev)
        for m, EE in (("gen", E[0]), ("today", Et)):
            EE = EE + G.floor
            for t in range(len(A)):
                r = A[t] / EE
                acc[m][0] += torch.bincount(b, w * (r - torch.log(r) - 1), minlength=nb).cpu().numpy()
                acc[m][1] += torch.bincount(b, w, minlength=nb).cpu().numpy()
                acc[m][2] += torch.bincount(b, w * 10 * torch.log10(r), minlength=nb).cpu().numpy()
    log(f"   == where the cost sits ({now()}; diag {a.run}, {len(clips)} clips of {what}; regions from the note-on): region: cost a weighted cell generated | today's "
        "scaffold; take over model (dB, weighted mean) generated | today's; by octave <125 .. >8k the cost generated/today ==")
    for m in acc:
        C_, W_, S_ = acc[m]
        log(f"      {m}: all {C_.sum() / W_.sum():.4f} a cell")
    Cg, Wg, Sg = acc["gen"]
    Ct, Wt, St = acc["today"]
    for g in range(NREG):
        q = slice(g * 8, g * 8 + 8)
        if Wg[q].sum() == 0:
            continue
        log(f"      {REG7[g]:18s} {Cg[q].sum() / Wg[q].sum():.3f} | {Ct[q].sum() / Wt[q].sum():.3f} a cell; {Sg[q].sum() / Wg[q].sum():+.2f} | {St[q].sum() / Wt[q].sum():+.2f} dB;  "
            + " ".join(f"{Cg[g * 8 + o] / max(Wg[g * 8 + o], 1e-9):.2f}/{Ct[g * 8 + o] / max(Wt[g * 8 + o], 1e-9):.2f}" for o in range(8)))


def region_costs(G, D, clips, st, nums, today=True):
    """{model: (cost [NREG], weight [NREG])} per region from the note-on over the clips' takes, the generated model and today's scaffold."""
    out = {"gen": [np.zeros(NREG), np.zeros(NREG)], "today": [np.zeros(NREG), np.zeros(NREG)]}
    for c in clips:
        with torch.no_grad():
            E, ctx = sg.model_levels(G, sg.Batch([c], st, nums.M), nums, grad=False)
        mods = [("gen", E[0])] + ([("today", today_levels(G, st[c.key].kd, c.vel, c.hold))] if today else [])
        A = D.A(c).double()
        w = D.w(c).double()
        b = torch.as_tensor(regions7(G.t, sg.PRE / SR, sg.PRE / SR + c.hold), device=G.dev)
        for m, EE in mods:
            EE = EE + G.floor
            for t in range(len(A)):
                r = A[t] / EE
                out[m][0] += torch.bincount(b, w * (r - torch.log(r) - 1), minlength=NREG).cpu().numpy()
                out[m][1] += torch.bincount(b, w, minlength=NREG).cpu().numpy()
    return out


def cmd_focus(a):
    """python scripts/spec_gen.py focus RUN form=plain|rich minutes=12: four keys, take 0 fitted with every clip in every step, take 1 read by region
    beside today's scaffold."""
    opt_ = dict(x.split("=") for x in a.rest)
    form, minutes = opt_.get("form", "plain"), float(opt_.get("minutes", 12))
    lam_s = float(opt_.get("shape", 0))
    fm = form_from(opt_)
    sg.set_form(**fm)
    if opt_.get("bodycurve", "0") == "1":
        sg.BODY_KT = np.array([0, 1, 2, 4, 8, 16, 32, 64]) / 1e3
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    keys = (37, 60, 92, 108)
    M = 24
    scheme = opt_.get("scheme", "ms")
    if form == "rich":
        sg.set_noise(6, ks=np.array([-4, -2, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128, 256, 512, 1024, 2048]) / 1e3)
        M, scheme = 48, "ms2"
    G = sg.Grids(dev, FLOOR)
    fitc = [sg.Clip(k, v, 6.0, [("main", 0)]) for k in keys for v in sg.FV]
    valc = [sg.Clip(k, v, 6.0, [("main", 1)], role="val") for k in keys for v in sg.FV]
    st = statics(keys, scheme)
    bf = body_init(M)
    nums = sg.Free(st, bf, np.full(M, 10.0), dev)
    log(f"== C, the form against the fit ({now()}; scripts/spec_gen.py focus {a.run} {' '.join(a.rest)}) ==")
    log(f"   keys {keys}, the ten fitted velocities held 6 s: take 0 fitted with all {len(fitc)} clips in every step, take 1 read; form {form}: knots {scheme} "
        f"({np.round(sg.strike_knots(100, scheme) * 1e3, 2).tolist()} ms), body {M} modes, noise {sg.NB} bands, strike knots {np.round(sg.NOISE_KS * 1e3, 1).tolist()} ms; "
        f"the curves' prior lam {LAM_C:g}; a budget of {minutes:g} min; {sum(q.numel() for q in nums.parameters())} numbers")
    D = Data(G, fitc + valc)
    log(f"   the shape prior lam {lam_s:g} (steps 6 dB a knot, the turn's frequency shift 20 Hz); the body's strike under a gain curve per key and velocity: "
        f"{'knots ' + str(np.round(sg.BODY_KT * 1e3).tolist()) + ' ms' if sg.BODY_KT is not None else 'no (a step onset)'}")
    pr = (lambda q, rs: prior_cost(q, LAM_C) + prior_shape(q, lam_s)) if lam_s > 0 else None
    if fm:
        ps = sg.PriorSet(lam=LAM_C, rough=float(opt_.get("rough", 30)), lam_t=float(opt_.get("lam_t", 100)), pull=float(opt_.get("pull", 0)))
        pr = lambda q, rs: sg.free_prior(q, ps)
        log(f"   the form {sg.FORM}; the priors lam {ps.lam:g}, roughness {ps.rough:g}, delays {ps.lam_t:g}, the noise's pull {ps.pull:g}; noise knots "
            f"{np.round(sg.NOISE_KS * 1e3, 1).tolist()} ms")
    freeze = ("lrad",) if sg.FORM["phase"] == "const" else ()
    bs_ = int(opt_.get("bs", len(fitc)))
    fit(G, D, fitc, st, nums, log, 100000, bs_, lam=LAM_C, val=valc, every=int(opt_.get("every", 20)), budget_s=minutes * 60, lr_scale=4.0, prior=pr, freeze=freeze)
    rc = region_costs(G, D, valc, st, nums)
    log("   take 1 by region (from the note-on), cost a weighted cell: generated | today's scaffold")
    for g in range(NREG):
        if rc["gen"][1][g] > 0:
            log(f"      {REG7[g]:18s} {rc['gen'][0][g] / rc['gen'][1][g]:.3f} | {rc['today'][0][g] / rc['today'][1][g]:.3f}")
    log(f"      all                {rc['gen'][0].sum() / rc['gen'][1].sum():.4f} | {rc['today'][0].sum() / rc['today'][1].sum():.4f}")
    save_nums(out + "nums.pt", nums, scheme, keys, dict(formname=form, form=dict(sg.FORM), bodycurve=sg.BODY_KT is not None))


# ---------------------------------------------------------------- A1: the audit of the files as written

AUDIT_V = (30, 50, 60, 90, 112)


def audit_notes(keys):
    """[(key, velocity, hold, the reference take (set, take), another take of the same condition for the scatter or None)]: the 6 s notes at AUDIT_V
    (take 2 read, take 0 for the scatter), velocity 90 held 0.1 s (release take 0; rel_take2 for the scatter, keys to 91), velocity 80 held 0.045 s (rel_held
    take 1, take 0 for the scatter; keys to 91). None of these was fitted (take 2, velocities 50 and 90, the release sets' held takes)."""
    out = []
    for k in keys:
        for v in AUDIT_V:
            out.append((k, v, 6.0, ("main", 2), ("main", 0)))
        out.append((k, 90, 0.1, ("release", 0), ("rel_take2", 0) if k <= 91 else None))
        if k <= 91:
            out.append((k, 80, 0.045, ("rel_held", 1), ("rel_held", 0)))
    return out


def audit_parts(ks, n=3):
    """[(frequency, the narrow band's FWHM)] of the key's first n partials (the scaffold's partials, the mean of each one's modes): FWHM 0.8 x the distance
    to the nearest other partial, at most 0.25 x the partial's frequency."""
    f = np.sort(ks.fbar)
    out = []
    for j in range(min(n, len(f))):
        d = min([abs(f[j] - x) for x in f if x != f[j]] + [f[j]])
        out.append((float(f[j]), float(min(0.8 * d, 0.25 * f[j]))))
    return out


def audit_read(R, y, k, ks, hold):
    """The reads of y (sg.SEG, note-on at sg.PRE) for key k."""
    on, up = sg.PRE, sg.PRE + int(round(hold * SR))
    r = R.read(y, on, up, audit_parts(ks))
    kd = ks.kd
    f1 = 440.0 * 2 ** ((k - 69) / 12)
    r["between"] = R.between(y, on, lambda nf: sm.knock_mask(kd.f, f1, nf))
    return r


AUD_WB = (-114.0, -118.0)      # the whole band's and the band over 2 kHz's audible level before the note-on (dBFS): AUD at 1-2 kHz and 2-4 kHz (mine)
AUD_CLASSES = ("start -20 dB early", "start -20 dB late", "start -40 dB early", "pre-onset sound", "click (0-10 ms, 2 kHz up, over)",
               "start short under 250 Hz (0-40 ms, under)", "knock short (10-150 ms, 125-500 Hz, under)", "hiss (4-12 kHz, from 40 ms, over)",
               "ring after the release (over, under 4 kHz)", "release short (after the key-up, under)", "other band over", "other band under",
               "glide (2-32 ms)", "glide (32-256 ms)", "between partials over", "between partials under", "draw off its expectation",
               "strike noise 0.5-2 kHz, 0-40 ms, between the partials, over")


def audit_flags(d, rm, rr, thr):
    """{class: excess} for one note: d = compare(model, reference) reads, rm / rr the model's and the reference's own reads, thr the thresholds."""
    fl = {}
    put = lambda c, x: fl.__setitem__(c, max(fl.get(c, 0.0), float(x)))
    for nm, lim in (("t20", thr["t20"]), ("t40", thr["t40"])):
        x = d[nm]
        if np.isfinite(x) and x < -lim:
            put("start -20 dB early" if nm == "t20" else "start -40 dB early", -x - lim)
        if nm == "t20" and np.isfinite(x) and x > lim:
            put("start -20 dB late", x - lim)
    P = d["pre"]
    for w in range(2):
        for i in range(2):
            if P[w, i] > thr["pre"][w, i] and rm["pre"][w, i] > AUD_WB[w]:
                put("pre-onset sound", P[w, i] - thr["pre"][w, i])
    D, Lm, Lr, T = d["band"], rm["band"], rr["band"], thr["band"]
    for s in range(2, D.shape[0]):
        for b in range(8):
            if not np.isfinite(D[s, b]):
                continue
            if D[s, b] > T[s, b] and Lm[s, b] > AU.AUD[b]:
                ex = D[s, b] - T[s, b]
                if s == 2 and b >= 5:
                    put("click (0-10 ms, 2 kHz up, over)", ex)
                elif b >= 6 and s >= 4:
                    put("hiss (4-12 kHz, from 40 ms, over)", ex)
                elif s >= 7 and b <= 5:
                    put("ring after the release (over, under 4 kHz)", ex)
                else:
                    put("other band over", ex)
            elif D[s, b] < -T[s, b] and Lr[s, b] > AU.AUD[b]:
                ex = -D[s, b] - T[s, b]
                if s in (2, 3) and b <= 1:
                    put("start short under 250 Hz (0-40 ms, under)", ex)
                elif s in (3, 4) and b in (1, 2):
                    put("knock short (10-150 ms, 125-500 Hz, under)", ex)
                elif s >= 7:
                    put("release short (after the key-up, under)", ex)
                else:
                    put("other band under", ex)
    G = d["glide"]
    for j in range(G.shape[0]):
        for i in range(G.shape[1]):
            if not np.isfinite(G[j, i]) or j >= len(rm["_fp"]):
                continue
            bnd = int(np.clip(np.searchsorted([b for _, b in AU.BANDS], rm["_fp"][j]), 0, 7))
            if min(rm["glide_lv"][j, i], rr["glide_lv"][j, i]) < AU.AUD[bnd] + 10:
                continue
            if abs(G[j, i]) > thr["glide"][j, i]:
                put("glide (2-32 ms)" if i <= 2 else "glide (32-256 ms)", abs(G[j, i]) - thr["glide"][j, i])
    Bt, T2 = d["between"], thr["between"]
    for i in (0, 1):                                        # the owner's "whip" on file 01: noise between the partials at 0.5-2 kHz in the first 40 ms
        for b in (3, 4):
            if Bt[i, b] > T2[i, b] and rm["between"][i, b] > AU.AUD[b]:
                put("strike noise 0.5-2 kHz, 0-40 ms, between the partials, over", Bt[i, b] - T2[i, b])
    for i in range(Bt.shape[0]):
        for b in range(8):
            if Bt[i, b] > T2[i, b] and rm["between"][i, b] > AU.AUD[b]:
                put("between partials over", Bt[i, b] - T2[i, b])
            elif Bt[i, b] < -T2[i, b] and rr["between"][i, b] > AU.AUD[b]:
                put("between partials under", -Bt[i, b] - T2[i, b])
    if "exp" in rm:
        X = rm["exp"]
        ok = np.isfinite(X)
        if ok.any() and np.abs(X[ok]).max() > 1.5:
            put("draw off its expectation", np.abs(X[ok]).max() - 1.5)
    return fl


def audit_thresholds(scat):
    """The flags' levels from the takes' own scatter (take against take, the same reads): per read class the 95 % point of |difference| over the notes,
    at least 3 dB (levels), 1 ms (start), 1 Hz (glide)."""
    q = lambda xs, lo: np.maximum(np.nan_to_num(np.nanquantile(np.abs(np.stack(xs)), 0.95, axis=0), nan=lo), lo)
    return dict(t20=float(q([d["t20"] for d in scat], 1.0)), t40=float(q([d["t40"] for d in scat], 1.0)), pre=q([d["pre"] for d in scat], 3.0),
                band=q([d["band"] for d in scat], 3.0), glide=q([d["glide"] for d in scat], 1.0), between=q([d["between"] for d in scat], 3.0))


def audit_model_draws(G, st, gen, notes, log, model="gen", seed=11, bs=8, exp_keys=()):
    """{i: (the draw [SEG], the draw's level against its expectation per region x octave [7, 8] dB, or None)}; the expectation read only on the
    notes of exp_keys (every strike filtered on its own: about 8 s a note)."""
    out = {}
    rng = np.random.default_rng(seed)
    for i0 in range(0, len(notes), bs):
        chunk = notes[i0:i0 + bs]
        clips = [sg.Clip(k, v, h, [ref]) for k, v, h, ref, _ in chunk]
        if model == "today":
            for j, (k, v, h, _, _) in enumerate(chunk):
                xs, w = today_members(st[k].kd, v, h)
                out[i0 + j] = (xs[rng.choice(len(w), p=w / w.sum())].cpu().numpy(), None)
            continue
        b = sg.Batch(clips, st, gen.M)
        ys = sg.draw(b, gen, G, rng, floor_db=None)
        if not any(k in exp_keys for k, _, _, _, _ in chunk):
            for j in range(len(clips)):
                out[i0 + j] = (ys[j], None)
            if log and (i0 // bs) % 10 == 0:
                log(f"      drawn {i0 + len(chunk)} of {len(notes)}")
            continue
        with torch.no_grad():
            E, _ = sg.model_levels(G, b, gen, grad=False)
            p, ctx0 = b.build(gen, images=False)
        X_ = sg.strike_waves(p, ctx0, b.B)                     # the expectation of what the drawer plays: every strike's wave averaged over its common
        L = torch.zeros(b.B, G.n, dtype=torch.float64, device=G.dev)       # phase (the mean of the levels of its real and imaginary parts), the noise drawn
        items = list(X_.items())
        for c0 in range(0, len(items), 12):                    # 12 strikes (24 waves) through the Engine at once
            ch = items[c0:c0 + 12]
            Lw = G.levels(torch.cat([torch.stack([x.real, x.imag]) for _, x in ch]).cpu().numpy()).double()
            for j, (s_, _) in enumerate(ch):
                L[ctx0["info"][s_][0]] += 0.5 * (Lw[2 * j] + Lw[2 * j + 1])
        nz = sg.draw(b, gen, G, rng, floor_db=None, partials=False, body=False)
        L += G.levels(nz).double()
        for j, c in enumerate(clips):
            m = torch.as_tensor(G.keep(c.t_end), device=G.dev) & (E[j] > 0.1 * G.floor)
            rg = torch.as_tensor(regions7(G.t, sg.PRE / SR, sg.PRE / SR + c.hold) * 8 + G.oct, device=G.dev)
            se = torch.bincount(rg[m], E[j][m], minlength=56).cpu().numpy()
            sd = torch.bincount(rg[m], L[j][m], minlength=56).cpu().numpy()
            n = torch.bincount(rg[m], minlength=56).cpu().numpy()
            X = np.where(n >= 50, dB(sd / np.maximum(se, 1e-300)), np.nan).reshape(7, 8)
            out[i0 + j] = (ys[j], X)
        if log and (i0 // bs) % 10 == 0:
            log(f"      drawn {i0 + len(chunk)} of {len(notes)}")
    return out


def audit_summary(log, notes, flags, title):
    """Counts of notes flagged per class by key range, velocity and hold; the 20 worst notes of each class."""
    log(f"   {title}: notes flagged per class (n {len(notes)} notes); by key range 21-44 / 45-68 / 69-88 / 89-108; by velocity "
        f"{' / '.join(str(v) for v in AUDIT_V)} (6 s); the short holds 0.1 s (v90) / 0.045 s (v80)")
    kr = [(21, 44), (45, 68), (69, 88), (89, 108)]
    tot = {}
    for c in AUD_CLASSES:
        hit = [i for i, f in enumerate(flags) if c in f]
        tot[c] = len(hit)
        if not hit:
            log(f"      {c:44s} 0")
            continue
        byk = [sum(1 for i in hit if lo <= notes[i][0] <= hi) for lo, hi in kr]
        byv = [sum(1 for i in hit if notes[i][2] == 6.0 and notes[i][1] == v) for v in AUDIT_V]
        bys = [sum(1 for i in hit if notes[i][2] == h) for h in (0.1, 0.045)]
        log(f"      {c:44s} {len(hit):4d}: keys {'/'.join(map(str, byk))}; v {'/'.join(map(str, byv))}; short {'/'.join(map(str, bys))}")
    for c in AUD_CLASSES:
        hit = sorted([(f[c], i) for i, f in enumerate(flags) if c in f], reverse=True)[:20]
        if hit:
            log(f"      worst, {c}: " + ", ".join(f"k{notes[i][0]} v{notes[i][1]} h{notes[i][2]:g} {x:.1f}" for x, i in hit))
    return tot


def cmd_audit(a):
    """python scripts/spec_gen.py audit RUN [model=gen|today|take] [keys=88|bench] [log=RUN2] [plants=1]: the audit of the files as written (A1)."""
    opt_ = dict(x.split("=") for x in a.rest)
    model = opt_.get("model", "gen")
    dst = RUNS + opt_.get("log", a.run) + "/"
    log = C.logger(dst + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    if model == "gen":
        gen, st, z = load_any(RUNS + a.run + "/nums.pt", dev)
        keys = z["keys"]
    else:
        gen, keys = None, list(KEYS88)
        st = statics(keys, "ms")
    if opt_.get("keys") == "bench":
        keys = [k for k in (37, 60, 92, 108) if k in keys]
    elif opt_.get("keys") == "12":
        keys = [k for k in N.KEYS12 if k in keys]
    notes = audit_notes(keys)
    tag = opt_.get("tag", f"{a.run}_{model}")
    log(f"== A1 the audit of the files as written ({now()}; scripts/spec_gen.py audit {a.run} {' '.join(a.rest)}): model {model}, {len(notes)} notes on keys "
        f"{keys[0]}-{keys[-1]} ==")
    log(f"   notes: 6 s holds at velocities {AUDIT_V} (take 2; 50 and 90 never fitted), v90 held 0.1 s (release take 0), v80 held 0.045 s (rel_held take 1; keys "
        "to 91); the reads of scripts/spec_audit.py on the model's draw (one member by its weight, no floor) and on the take; the flags' levels from the takes' own scatter "
        f"(take 2 against take 0; rel_take2 against release; rel_held 0 against 1): the 95 % point of |difference| per read class, at least 3 dB / 1 ms / 1 Hz; "
        f"audible: over the threshold of hearing with full scale at 100 dB SPL and the sets' +12 dB (AUD {np.round(AU.AUD).astype(int).tolist()} dBFS by octave)")
    R = AU.Reader(sg.SEG)
    t0 = sync()
    refs, scat, refs_by = [], [], {}
    for k, v, h, ref, sc in notes:
        x = load_take(ref[0], k, v, ref[1], h)
        rr = audit_read(R, x, k, st[k], h)
        refs.append(rr)
        refs_by[(k, v, h, ref, sc)] = rr
        if sc is not None:
            scat.append(AU.compare(audit_read(R, load_take(sc[0], k, v, sc[1], h), k, st[k], h), rr))
    thr = audit_thresholds(scat)
    log(f"   the takes read in {sync() - t0:.0f} s; the scatter's levels: start {thr['t20']:.2f} / {thr['t40']:.2f} ms (-20 / -40 dB); band x stretch (dB, rows "
        f"{AU.SNAMES}, columns {AU.BNAME}):")
    for s, nm in enumerate(AU.SNAMES):
        log(f"      {nm:14s} " + " ".join(f"{x:5.1f}" for x in thr["band"][s]))
    log(f"   glide (Hz; partials 1-3 x stretches {AU.GL_WIN} ms): " + "; ".join(" ".join(f"{x:.1f}" for x in r) for r in thr["glide"]))
    log(f"   between the partials (dB; 0-10 / 10-40 / 40-150 ms x octaves): " + "; ".join(" ".join(f"{x:.1f}" for x in r) for r in thr["between"]))
    t0 = sync()
    if model == "take":
        draws = {}
        for i, (k, v, h, ref, sc) in enumerate(notes):
            if sc is not None:
                draws[i] = (load_take(sc[0], k, v, sc[1], h), None)
    else:
        ek = tuple(k for k in keys if (k - keys[0]) % int(opt_.get("exp_every", 8)) == 0) if opt_.get("exp", "1") == "1" else ()
        notes = sorted(notes, key=lambda nt: nt[0] not in ek)          # the notes read against the expectation first (their own batches)
        refs = [refs_by[nt] for nt in notes]
        draws = audit_model_draws(G, st, gen, notes, log, model, exp_keys=ek)
    log(f"   drawn in {sync() - t0:.0f} s")
    flags, reads, ok = [], [], []
    for i, (k, v, h, ref, sc) in enumerate(notes):
        if i not in draws:
            continue
        y, X = draws[i]
        rm = audit_read(R, y, k, st[k], h)
        rm["_fp"] = [f for f, _ in audit_parts(st[k])]
        if X is not None:
            rm["exp"] = X
        d = AU.compare(rm, refs[i])
        flags.append(audit_flags(d, rm, refs[i], thr))
        reads.append(dict(note=notes[i][:3], d=d, rm={kk: vv for kk, vv in rm.items()}, rr=refs[i]))
        ok.append(notes[i])
    np.save(dst + f"audit_{tag}.npy", np.array(reads, dtype=object), allow_pickle=True)
    tot = audit_summary(log, ok, flags, f"the audit of {a.run} ({model})")
    # medians that put a number on each fault (two-sided, all notes)
    D = lambda key: np.stack([r["d"][key] for r in reads])
    t20 = D("t20")
    log(f"   start (-20 dB crossing, model minus take, ms): median {np.nanmedian(t20):+.2f}, 5 % {np.nanquantile(t20, 0.05):+.2f}, 95 % {np.nanquantile(t20, 0.95):+.2f}")
    Bd = D("band")
    log("   band x stretch, model over take, median dB over the notes (rows stretches, columns octaves):")
    for s, nm in enumerate(AU.SNAMES):
        log(f"      {nm:14s} " + " ".join(f"{x:+6.1f}" for x in np.nanmedian(Bd[:, s], 0)))
    Gd = D("glide")
    log("   glide, model minus take (Hz), median / 90 % of |.| over the notes, partials 1-3 x stretches " + str(AU.GL_WIN) + ":")
    for j in range(3):
        log(f"      partial {j + 1}: " + "  ".join(f"{np.nanmedian(Gd[:, j, i]):+.2f}/{np.nanquantile(np.abs(Gd[:, j, i]), 0.9):.2f} (n {int(np.isfinite(Gd[:, j, i]).sum())})" for i in range(len(AU.GL_WIN))))
    for lo, hi in ((21, 44), (45, 68), (69, 88), (89, 108)):
        m = np.array([lo <= r["note"][0] <= hi for r in reads])
        if m.any():
            log(f"      keys {lo}-{hi}, partials 1-2 pooled, median model minus take (Hz) per stretch: " + "  ".join(
                f"{np.nanmedian(Gd[m][:, :2, i]):+.2f} (n {int(np.isfinite(Gd[m][:, :2, i]).sum())})" for i in range(len(AU.GL_WIN))))
    Bt = D("between")
    log("   between the partials, model over take, median dB (rows 0-10 / 10-40 / 40-150 ms, columns octaves): " + "; ".join(" ".join(f"{x:+.1f}" for x in np.nanmedian(Bt[:, i], 0)) for i in range(3)))
    if model == "gen" and any("exp" in r["rm"] for r in reads):
        X = np.stack([r["rm"]["exp"] for r in reads if "exp" in r["rm"]])
        log(f"   (n {len(X)} notes) the draw over its expectation, median dB over the notes (rows regions " + str(REG7) + ", columns octaves): " + "; ".join(
            " ".join(f"{x:+.1f}" for x in np.nanmedian(X[:, g], 0)) for g in range(7)))
    pre = np.stack([r["rm"]["pre"] for r in reads])
    log(f"   the whole band before the note-on (dBFS, median / max over the notes): -300..-20 ms {np.median(pre[:, 0, 0]):.1f} / {pre[:, 0, 0].max():.1f}; -20..0 ms "
        f"{np.median(pre[:, 0, 1]):.1f} / {pre[:, 0, 1].max():.1f}; over 2 kHz -20..0 ms {np.median(pre[:, 1, 1]):.1f} / {pre[:, 1, 1].max():.1f}")
    if opt_.get("plants", "0") == "1":
        audit_plants(R, st, notes, refs, thr, log)


def audit_plants(R, st, notes, refs, thr, log):
    """Each read shown to see a planted fault: the other take of a condition (the scatter's) with the fault planted, against the reference; notes flagged in
    the class the fault should raise, with and without the plant (keys every 8th from 21)."""
    sel = [i for i, nt in enumerate(notes) if nt[4] is not None and (nt[0] - 21) % 8 == 0]
    plants = [("glide 5 Hz falling to 0 over 100 ms", lambda y, k, h: AU.plant_glide(y, sg.PRE), ("glide (2-32 ms)", "glide (32-256 ms)"), lambda nt: True),
              ("start 5 ms early", lambda y, k, h: AU.plant_early(y, 5.0), ("start -20 dB early", "start -40 dB early", "pre-onset sound"), lambda nt: True),
              ("hiss 4-12 kHz at -80 dBFS, short holds", lambda y, k, h: AU.plant_hiss(y, -80.0, seed=k), ("hiss (4-12 kHz, from 40 ms, over)",), lambda nt: nt[2] < 1),
              ("a ring at 1 kHz after the key-up, -70 dBFS, 0.4 s", lambda y, k, h: AU.plant_ring(y, sg.PRE + int(round(h * SR))), ("ring after the release (over, under 4 kHz)",), lambda nt: nt[2] < 1),
              ("noise at 0.5-2 kHz in the first 40 ms, 25 dB over the take's level there", lambda y, k, h: AU.plant_burst(y, sg.PRE, 500.0, 2000.0, 0.040, 25.0),
               ("strike noise 0.5-2 kHz, 0-40 ms, between the partials, over",), lambda nt: True),
              ("partial 1's level zigzag +-6 dB at 0, 1, 2, 4, 8 ms", lambda y, k, h: AU.plant_zigzag(y, sg.PRE, *audit_parts(st[k])[0]), None, lambda nt: nt[2] == 6.0)]
    log(f"   PLANTS: {len(sel)} notes (keys every 8th from 21, all their conditions with a second take): the other take with the fault planted against the reference; "
        "notes flagged per class without | with the plant")
    base = {}
    for i in sel:
        k, v, h, ref, sc = notes[i]
        y = load_take(sc[0], k, v, sc[1], h)
        base[i] = y
    for nm, fn, cls, which in plants:
        ii = [i for i in sel if which(notes[i])]
        f0, f1, g0, g1 = [], [], [], []
        for i in ii:
            k, v, h, _, _ = notes[i]
            y = base[i]
            for Y, acc, gacc in ((y, f0, g0), (fn(y, k, h), f1, g1)):
                rm = audit_read(R, Y, k, st[k], h)
                rm["_fp"] = [f for f, _ in audit_parts(st[k])]
                dd = AU.compare(rm, refs[i])
                acc.append(audit_flags(dd, rm, refs[i], thr))
                gacc.append(dd["glide"][:2])
        show = cls or AUD_CLASSES
        line = [f"{c} {sum(c in f for f in f0)}|{sum(c in f for f in f1)}" for c in show if cls or sum(c in f for f in f1) != sum(c in f for f in f0)]
        log(f"      {nm} (n {len(ii)}): " + ("; ".join(line) if line else "no class changes"))
        if cls and cls[0].startswith("glide"):
            log("         the pooled read, partials 1-2, median model minus take (Hz) per stretch without | with: " + ", ".join(
                f"{AU.GL_WIN[w][0]}-{AU.GL_WIN[w][1]} ms {np.nanmedian(np.stack(g0)[:, :, w]):+.2f}|{np.nanmedian(np.stack(g1)[:, :, w]):+.2f}" for w in range(len(AU.GL_WIN))))


# ---------------------------------------------------------------- C: the new form's checks (brief_fix C)

def form_test_model(dev, keys=(60, 92), rise=2, seed=3):
    """Free numbers in the new form with every new part away from its start: curves +-3 dB a knot, a constant phase per partial, the rise at 1.5 ms,
    the body as a pulse with random phases at about -72 dBFS, the body's onset +0.5 ms and the noise's delay +0.7 ms, the noise 10 dB over the floor's
    variance but nothing (-60 dB) in the top four bands, the key-up's event 20 ms late."""
    sg.set_form(phase="const", rise=rise, early=False, body="pulse", spread=True, qmin=2.0, noise_lo=500.0)
    st = statics(list(keys), "ms")
    nums = sg.Free(st, BODY_PLANT_F, BODY_PLANT_R, dev, body_db=-72.0, noise_db=10.0)
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for k in keys:
            K = str(k)
            P = nums.p
            P["cdb" + K] += torch.as_tensor(rng.normal(0, 3, P["cdb" + K].shape), device=dev)
            P["crad" + K] += torch.as_tensor(rng.uniform(-np.pi, np.pi, P["crad" + K].shape), device=dev)
            P["tau" + K] += math.log(1.5)
            P["dn" + K] += 0.7
            P["bon" + K] += 0.0005
            P["bps" + K] += torch.as_tensor(rng.uniform(-1, 1, P["bps" + K].shape), device=dev)
            P["ns" + K][:, -4:] = -60.0
            P["nu" + K][:, -4:] = -60.0
            P["ud" + K] += 0.02
    return nums, st


def cmd_checkform(a):
    """python scripts/spec_gen.py checkform RUN [draws=16] [rise=2]: C, the new form's drawer against its evaluator, and its gradients against
    differences."""
    opt_ = dict(x.split("=") for x in a.rest)
    nd = int(opt_.get("draws", 16))
    log = C.logger(RUNS + a.run + "/log.txt")
    dev = N.dev_()
    setup_scaffold()
    sg.IMAGES = True
    nums, st = form_test_model(dev, rise=int(opt_.get("rise", 2)))
    G = sg.Grids(dev, FLOOR)
    clips = [sg.Clip(k, v, h, [("plant", 0)]) for k in st for v, h in ((30, 6.0), (90, 0.1))]
    log(f"== C the new form's checks ({now()}; scripts/spec_gen.py checkform {a.run} {' '.join(a.rest)}) ==")
    log(f"   the form {sg.FORM}; numbers away from their start (form_test_model); clips {clips}; the noise's knots {np.round(sg.NOISE_KS * 1e3).tolist()} ms")
    b = sg.Batch(clips, st, nums.M)
    with torch.no_grad():
        E, ctx = sg.model_levels(G, b, nums, grad=False)
    acc = torch.zeros_like(E)
    t0 = sync()
    for i in range(nd):
        ys = sg.draw(b, nums, G, np.random.default_rng([90, i]), floor_db=None)
        acc += G.levels(ys).double()
    acc /= nd
    log(f"   {nd} draws in {sync() - t0:.0f} s")
    ds, rs, os_ = [], [], []
    for j, c in enumerate(clips):
        m = torch.as_tensor(G.keep(c.t_end), device=dev) & (E[j] > 0.1 * G.floor)
        d = dB(((acc[j] + G.floor) / (E[j] + G.floor))[m].cpu().numpy())
        ds.append(d)
        rs.append(regions7(G.t, sg.PRE / SR + ctx["tf"][j]["ham"], sg.PRE / SR + c.hold)[m.cpu().numpy()])
        os_.append(G.oct[m.cpu().numpy()])
    d, r, o = np.concatenate(ds), np.concatenate(rs), np.concatenate(os_)
    log(f"   the draws' mean over the expectation (floor added to both; cells kept, expected over 0.1 floor): n {len(d)}, median |dB| {np.median(np.abs(d)):.3f}, "
        f"mean {d.mean():+.3f}; {region_line(d, r)}")
    log("   by region x octave (mean dB, n): " + "; ".join(f"{REG7[g]}: " + " ".join(f"{d[(r == g) & (o == q)].mean():+.2f}" if ((r == g) & (o == q)).sum() > 30 else "  .  " for q in range(8)) for g in range(7) if (r == g).any()))
    # gradients against differences: data = one draw with the floor
    D = Data(G, clips)
    for j, c in enumerate(clips):
        D.put(c, sg.draw(sg.Batch([c], st, nums.M), nums, G, np.random.default_rng([91, j]), floor_db=FLOOR))
    k = clips[0].key
    K = str(k)
    probes = [("tau" + K, (2,)), ("dn" + K, (2,)), ("bps" + K, (2, 3)), ("cdb" + K, (0, 2, 1)), ("cdb" + K, (1, 2, 0)), ("crad" + K, (0, 2, 0)),
              ("ns" + K, (2, 14, 2)), ("bs" + K, (2, 3)), ("ham" + K, (2,)), ("bon" + K, (2,)), ("ud" + K, ()), ("blr", (3,)), ("bf", (3,))]
    cl = clips[:2]
    nums.zero_grad()
    c_, w_, ctx_ = batch_cost(G, D, cl, st, nums, grad=True)
    sur = time_grads(G, D, cl, st, nums, ctx_, 1.0)
    (c_.sum() + sur).backward()
    lines = []
    for nm, ix in probes:
        q = nums.p[nm]
        g = float(q.grad[ix]) if q.grad is not None else 0.0
        h = {"tau": 0.01, "dn": 0.05, "bps": 0.01, "cdb": 0.05, "crad": 0.01, "ns": 0.05, "bs": 0.05, "ham": 1e-4, "bon": 1e-4, "ud": 1e-4, "blr": 0.005, "bf": 0.05}[kind(nm)]
        vals = []
        for sgn in (1, -1):
            with torch.no_grad():
                q[ix] += sgn * h
                cc, _, _ = batch_cost(G, D, cl, st, nums, grad=False)
                q[ix] -= sgn * h
            vals.append(float(cc.sum()))
        fd = (vals[0] - vals[1]) / (2 * h)
        lines.append(f"{nm}{list(ix)} {g:+.4g} / {fd:+.4g} ({abs(g - fd) / max(abs(fd), 1e-9):.2%})")
    log("   gradients (autograd and the times' differences, as in a step) / central differences of the cost: " + "; ".join(lines))


def cmd_plantform(a):
    """python scripts/spec_gen.py plantform RUN [steps=300] [pull=0.1]: C, a plant with the new parts (form_test_model's truth on keys 45 and 76), fitted
    from the new form's start; the heard levels back and which numbers come back."""
    opt_ = dict(x.split("=") for x in a.rest)
    steps = int(opt_.get("steps", 300))
    log = C.logger(RUNS + a.run + "/log.txt")
    dev = N.dev_()
    setup_scaffold()
    sg.IMAGES = True
    keys = (45, 76)
    truth, st = form_test_model(dev, keys=keys, rise=int(opt_.get("rise", 1)), seed=21)
    G = sg.Grids(dev, FLOOR)
    conds = [(45, v, 6.0) for v in (30, 60, 100)] + [(76, v, 6.0) for v in (30, 60, 100)] + [(45, 60, 0.3), (76, 60, 0.3)]
    clips = [sg.Clip(k, v, h, [("plant", 0), ("plant", 1)]) for k, v, h in conds]
    D = Data(G, clips)
    acc = {}
    jit = float(opt_.get("jitter", 0.0))                       # ms: each take moved by a uniform random time in +-jit (A4: the takes' timing scatter)
    jr = np.random.default_rng(77)
    for t in range(2):
        ys = sg.draw(sg.Batch(clips, st, truth.M), truth, G, np.random.default_rng([31, t]), floor_db=None)
        for i, c in enumerate(clips):
            y = ys[i]
            if jit > 0:
                y = np.roll(y, int(round(jr.uniform(-jit, jit) * SR / 1e3)))
            acc.setdefault(i, []).append(y + N.noise(sg.SEG, FLOOR, [31, t, i]))
    for i, c in enumerate(clips):
        D.put(c, np.stack(acc[i]))
    nums = sg.Free(st, BODY_PLANT_F * 1.02, np.full(len(BODY_PLANT_F), 10.0), dev, body_db=-80.0, noise_db=-20.0)
    ps = sg.PriorSet(lam=LAM_C, rough=float(opt_.get("rough", 30)), lam_t=float(opt_.get("lam_t", 100)), pull=float(opt_.get("pull", 0.1)))
    log(f"== C a plant with the new parts ({now()}; scripts/spec_gen.py plantform {a.run} {' '.join(a.rest)}) ==")
    log(f"   the form {sg.FORM}; the truth form_test_model (seed 21) on keys {keys}: the rise at 1.5 ms, constant phases at random, the body a pulse of "
        f"{len(BODY_PLANT_F)} modes with random phases at -72 dBFS, the body's onset +0.5 ms, the noise's delay +0.7 ms, the noise 10 dB over the floor but "
        "-60 dB in the top four bands, the key-up's event +20 ms, curves +-3 dB; clips (key, velocity, hold) " + str(conds) + f"; two takes drawn per clip with "
        f"the floor; fitted from the new form's start (curves 0, phases 0, rise 1 ms, delays 0, the body -80 dBFS at the planted frequencies + 2 %, noise "
        f"-20 dB), the priors lam {ps.lam:g}, roughness {ps.rough:g}, delays {ps.lam_t:g}, pull {ps.pull:g}; {steps} steps of all 8 clips; each take moved by "
        f"a uniform random time in +-{jit:g} ms")
    with torch.no_grad():
        tc = read_cost(G, D, clips, st, truth, 8)
    log(f"   the truth's own cost a cell: {tc:.5f}")
    fit(G, D, clips, st, nums, log, steps, 8, every=50, lr_scale=4.0, prior=lambda q, rs: sg.free_prior(q, ps), freeze=("lrad",))
    save_nums(RUNS + a.run + "/plant_nums.pt", nums, "ms", keys, dict(form=dict(sg.FORM)))
    report_heard(G, st, clips, truth, nums, log)
    with torch.no_grad():
        for k in keys:
            K = str(k)
            tt_, nn_ = truth.p, nums.p
            j = [sg.FV.index(v) for v in (30, 60, 100)]
            log(f"   key {k} at v30/60/100: rise (ms) truth {np.round(1e3 * sg.TAU0 * np.exp(tt_['tau' + K][j].cpu().numpy()), 2).tolist()} fitted "
                f"{np.round(1e3 * sg.TAU0 * np.exp(nn_['tau' + K][j].cpu().numpy()), 2).tolist()}; hammer error (ms) {np.round(1e3 * (nn_['ham' + K] - tt_['ham' + K])[j].cpu().numpy(), 2).tolist()}; "
                f"body onset - hammer (ms) truth {np.round(1e3 * (tt_['bon' + K] - tt_['ham' + K])[j].cpu().numpy(), 2).tolist()} fitted {np.round(1e3 * (nn_['bon' + K] - nn_['ham' + K])[j].cpu().numpy(), 2).tolist()}; "
                f"noise delay (ms) truth {np.round(tt_['dn' + K][j].cpu().numpy(), 2).tolist()} fitted {np.round(nn_['dn' + K][j].cpu().numpy(), 2).tolist()}; key-up event error {1e3 * float(nn_['ud' + K] - tt_['ud' + K]):+.1f} ms")
            dph = (nn_["bps" + K] - tt_["bps" + K])[j].cpu().numpy()
            dph = dph - dph[:, :1]                                    # the phases relative to the first mode (a common phase is not seen)
            dph = (dph + np.pi) % (2 * np.pi) - np.pi
            log(f"      the body's phases re mode 0, error (rad) at v30/60/100: " + "; ".join(" ".join(f"{x:+.2f}" for x in r) for r in dph)
                + f"; levels error (dB) {np.round((nn_['bs' + K] - tt_['bs' + K])[j].cpu().numpy(), 1).tolist()}")
            ns_t, ns_n = tt_["ns" + K][j].cpu().numpy(), nn_["ns" + K][j].cpu().numpy()
            heard = sg.NOISE_EDGES[1:] > sg.FORM.get("noise_lo", 0.0)
            ns_t, ns_n = ns_t[:, heard], ns_n[:, heard]
            log(f"      the strike noise (bands over {sg.FORM.get('noise_lo', 0.0):g} Hz): planted 10 dB bands error median {np.median((ns_n - ns_t)[:, :-4]):+.2f} dB (|.| {np.median(np.abs(ns_n - ns_t)[:, :-4]):.2f}); "
                f"the top four bands planted at -60 dB came back at median {np.median(ns_n[:, -4:]):+.1f} dB (max {ns_n[:, -4:].max():+.1f})")
            cp = (nn_["crad" + K] - tt_["crad" + K])[:, j, 0].cpu().numpy()
            cp = cp - cp[:1]
            cp = (cp + np.pi) % (2 * np.pi) - np.pi
            log(f"      the partials' constant phases re partial 0, |error| median (rad) {np.median(np.abs(cp[1:])):.2f} (uniform guessing: 1.57); curves |dB error| median "
                f"{np.median(np.abs((nn_['cdb' + K] - tt_['cdb' + K])[:, j].cpu().numpy())):.2f}")
        bf_t, br_t = (x.cpu().numpy() for x in truth.body())
        bf_n, br_n = (x.cpu().numpy() for x in nums.body())
        log(f"   body frequencies truth {np.round(bf_t, 1).tolist()} fitted {np.round(bf_n, 2).tolist()}; rates truth {np.round(br_t, 1).tolist()} fitted {np.round(br_n, 1).tolist()}")


# ---------------------------------------------------------------- the form's floor: one note at a time (the designer's step 2, 2026-12-14)

FLOOR_REG = (("0-10 ms", 0.0, 0.010), ("10-40 ms", 0.010, 0.040), ("40-150 ms", 0.040, 0.150), ("0.15-6 s", 0.150, 6.0))


def note_region_costs(G, A, E, w, floor_added=False):
    """[len(FLOOR_REG)] cost a weighted cell of the levels A [n] against the model E [n] (the floor added to E unless floor_added), regions from the note-on."""
    EE = E if floor_added else E + G.floor
    r = A.double() / EE.double()
    c = w.double() * (r - torch.log(r) - 1)
    out = []
    for _, a, b in FLOOR_REG:
        m = torch.as_tensor((G.t >= sg.PRE / SR + a) & (G.t < sg.PRE / SR + b), device=G.dev)
        out.append(float(c[m].sum() / w.double()[m].sum()))
    return np.array(out)


def _eval_rows(G, p, keep):
    """[n] the evaluator's expected levels (no floor) of the rows of p where keep [rows] (bool), one slot."""
    gr, evl, idx = G.long(1)
    q = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in p.items()}
    q["are"], q["aim"] = q["are"] * keep[:, None].to(q["are"].dtype), q["aim"] * keep[:, None].to(q["aim"].dtype)
    with torch.no_grad():
        return evl.levels(q, evl.plan(q)).double()[idx][0]


def _cell_sets(G, D, c, ks, tf, nums):
    """The cells the procedure and the shares read on: (between the partials [n], at the partials [n], each body mode's near cells [n, M], the window
    function t0 -> the 40 ms after it, the clip's weights, the cells' centres)."""
    t_ = torch.as_tensor(np.asarray(G.t), device=G.dev) - sg.PRE / SR
    fc = torch.as_tensor(np.asarray(G.fc), device=G.dev)
    sf_ = torch.as_tensor(G.g1.sf[G.g1.fi], device=G.dev)
    fm = torch.as_tensor(np.asarray(ks.f, float), device=G.dev)
    dmin = torch.cat([torch.abs(fc[i:i + 200000, None] - fm[None]).min(1).values for i in range(0, len(fc), 200000)])
    w = D.w(c).double()
    bf = nums.body()[0].detach()
    near = torch.abs(fc[:, None] - bf[None]) < sf_[:, None]
    win = lambda t0: (t_ >= t0) & (t_ < t0 + 0.04) & (w > 0)
    return dict(betw=dmin > 2 * sf_, atp=dmin < 0.5 * sf_, near=near, win=win, w=w, fc=fc, t=t_)


def part_shares(G, D, c, statics_, nums):
    """Each part's share of the level in its own cells in the first 40 ms (partials at the partials; body at its modes, between the partials; strike
    noise between the partials; key-up noise the same after the key-up), the model's own levels: a dict."""
    b = sg.Batch([c], statics_, nums.M)
    with torch.no_grad():
        p2, ctx2 = b.build(nums)
        tf = ctx2["tf"][0]
        isb = p2["strike"] >= ctx2["nmember"]
        Ep = _eval_rows(G, p2, ~isb)
        Eb = _eval_rows(G, p2, isb)
        Nz = sg.noise_batch(G, b, ctx2, grad=False)[0].double()
    cs = _cell_sets(G, D, c, statics_[c.key], tf, nums)
    E = Ep + Eb + Nz + G.floor.double()
    w, win, betw = cs["w"], cs["win"], cs["betw"]
    share = lambda X, m: float((w * X)[m].sum() / (w * E)[m].sum()) if int(m.sum()) else float("nan")
    return dict(partials=share(Ep, win(tf["ham"]) & cs["atp"]), body=share(Eb, cs["near"].any(1) & win(tf["bon"]) & betw),
                strike_noise=share(Nz, win(tf["ham"] + tf["nd"]) & betw), keyup_noise=share(Nz, win(tf["up"]) & betw))


def shares_line(d):
    return (f"partials {d['partials']:.3f} (at the partials), body {d['body']:.3f} (at its modes, between the partials), strike noise "
            f"{d['strike_noise']:.3f} (between the partials), key-up noise {d['keyup_noise']:.3f}")


START_SIGMA = 3.0            # start_parts: a part is read only where the take's level over the cost's floor is this many times the floor's scatter
KNOT_JOINT = 0.040           # s after the event: a noise band's knots up to here start from the band's joint read of these 40 ms; each later knot from its own

def start_parts(G, D, clips, statics_, nums, log, below=10.0, reads=None, shares=True):
    """The procedure that starts every part of a note from the takes' own read, for any piano's single notes (2026-12-14; under the two-sided cost a
    part that starts at nothing stays at nothing: at -50 dB re the floor's variance its share of its own cells is ~1e-5 and r4c's strike noise never
    moved under 3.6 kHz in 300 steps, where IS's steep miss side used to switch parts on). Per clip (its table velocity's numbers):
      the strike noise, per band: the take's level between the partials (cells over 2 filter widths from every mode) in the first 40 ms after the
        hammer, over the band's own level at 0 dB re the floor's variance (every knot) in the same cells, minus `below` dB;
      the key-up noise the same in the 40 ms after the key-up;
      the body's strike modes (their frequencies from the takes' peaks, as before): the take's level in the cells within a filter width of the mode,
        between the partials, in the first 40 ms, over the body alone at 0 dB a mode, minus `below` dB; with FORM body_tie the key's levels are
        each mode's mean over the key's clips of (its start - the clip's gain), the gain of a clip the median over the modes read in both of its
        start minus the reference clip's (velocity 100, else the loudest), the tilt 0;
      the partials: the scaffold's, as before.
    The take's level is read over the cost's floor (the takes' levels carry the floor's noise, FLOOR): sum w (A - floor) in the cells; where that is
    under START_SIGMA x the floor's own scatter there (sqrt(sum w^2 floor^2): each cell one exponential reading, an optimistic count since the
    cells overlap) the part is not read and starts at nothing (2026-12-14 night: read with the floor in, a band where the take holds nothing
    started 10 dB under the floor, and r5a-r5d's renders hissed at -75..-79 dBFS on every key and velocity, 25 dB over the takes).
    Logs each part's start and its share of the level in its own cells at step 0. reads: a dict to put what was read in, per (key, velocity):
    ns / nu [NB] (the numbers set, None where a band had no cells) and body [M] (None where a mode had none)."""
    tie = sg.FORM.get("body_tie")
    M = nums.M
    lines_of, body_vals = {}, {}
    for c in clips:
        ks = statics_[c.key]
        K = str(c.key)
        js = sg.vel_weights(c.vel)
        b = sg.Batch([c], statics_, nums.M)
        with torch.no_grad():
            p, ctx = b.build(nums)
        tf = ctx["tf"][0]
        A = D.A(c).double().mean(0)
        Fl = G.floor.double()
        cs = _cell_sets(G, D, c, ks, tf, nums)
        def over(m):
            """the take's level over the floor in the cells m (sum w (A - floor)), or None where it is under START_SIGMA x the floor's scatter"""
            ex = float((w * (A - Fl))[m].sum())
            sc = float(torch.sqrt(((w * Fl) ** 2)[m].sum()))
            return ex if ex > START_SIGMA * sc else None
        fc, w, win, betw = cs["fc"], cs["w"], cs["win"], cs["betw"]
        ews = win(tf["ham"] + tf["nd"]) & betw
        ewu = win(tf["up"]) & betw
        edges = sg.NOISE_EDGES
        Q0 = ctx["Q"][0]
        lines = []
        for which, ew, key_ in (("strike", ews, "ns"), ("key-up", ewu, "nu")):
            out = []
            for bi in range(sg.NB):
                inb = ew & (fc >= edges[bi]) & (fc < edges[bi + 1])
                if int(inb.sum()) < 3:
                    out.append(None)
                    continue
                q2 = dict(Q0)
                lo = torch.full_like(Q0["ns"], -300.0)
                lu = torch.full_like(Q0["nu"], -300.0)
                if key_ == "ns":
                    lo[bi] = 0.0
                else:
                    lu[bi] = 0.0 + ctx["PK"][c.key]["gain"].detach() * tf["hx"]
                q2["ns"], q2["nu"] = lo, lu
                with torch.no_grad():
                    U = sg.noise_batch(G, b, dict(ctx, Q=[q2]), grad=False)[0].double()
                u_ = float((w * U)[inb].sum())
                ex = over(inb)
                if u_ <= 0 or ex is None:
                    out.append(None)
                    continue
                val = 10 * math.log10(ex / u_) - below
                # the knots after KNOT_JOINT each from the take's level over the floor in its own window (the cells its hat dominates, between the
                # partials, in the band), with the same test; a knot under it starts at nothing (2026-12-15: every knot at the 0-40 ms read left the
                # late knots of loud bands under the floor after the fit, a broadband hiss at 1-3 s on keys 92 and 108)
                kn = sg.NOISE_KS if key_ == "ns" else sg.NOISE_KU
                inner = np.asarray(kn[1:-1], float)
                ev = (tf["ham"] + tf["nd"]) if key_ == "ns" else tf["up"]
                kv = np.full(len(inner), val)
                lk = np.nonzero(inner > KNOT_JOINT)[0]
                if len(lk):
                    with torch.no_grad():
                        Uk = sg.noise_unit_knots(G, sg.PRE / SR + ev, bi, kn) * sg.floor_var(G.floor_db)
                    tt = cs["t"] - ev
                    inband = betw & (w > 0) & (fc >= edges[bi]) & (fc < edges[bi + 1])
                    for kk in lk:
                        lo_ = (inner[kk - 1] + inner[kk]) / 2
                        hi_ = (inner[kk] + inner[kk + 1]) / 2 if kk + 1 < len(inner) else (inner[kk] + kn[-1]) / 2
                        mk = inband & (tt >= lo_) & (tt < hi_)
                        ex_k = over(mk) if int(mk.sum()) >= 3 else None
                        uk = float((w * Uk[kk])[mk].sum())
                        kv[kk] = 10 * math.log10(ex_k / uk) - below if (ex_k is not None and uk > 0) else sg.NOISE_START
                out.append(kv)
                with torch.no_grad():
                    for j, _ in js:                                                   # the key-up's numbers carry the key's gain law (noise_batch takes it off)
                        nums.p[key_ + K][j, bi, :] = torch.as_tensor(kv + (float(ctx["PK"][c.key]["gain"].detach()) * tf["hx"] if key_ == "nu" else 0.0), dtype=nums.p[key_ + K].dtype, device=nums.p[key_ + K].device)
            if reads is not None:                                                     # per band: None, or its knots (None where a late knot read nothing)
                gk = float(ctx["PK"][c.key]["gain"].detach()) * tf["hx"] if key_ == "nu" else 0.0
                reads.setdefault((c.key, c.vel), {})[key_] = [None if x is None else [None if y <= sg.NOISE_START else y + gk for y in x] for x in out]
            got = [x for x in out if x is not None]
            nlate = sum(int((x[np.asarray((sg.NOISE_KS if key_ == "ns" else sg.NOISE_KU)[1:-1]) > KNOT_JOINT] > sg.NOISE_START).sum()) for x in got)
            ntot = sum(int((np.asarray((sg.NOISE_KS if key_ == "ns" else sg.NOISE_KU)[1:-1]) > KNOT_JOINT).sum()) for _ in got)
            lines.append(f"{which} noise {len(got)} of {sg.NB} bands set, {min(x[0] for x in got):.0f}..{max(x[0] for x in got):.0f} dB re the floor's variance at the first knot, "
                         f"{nlate} of their {ntot} knots after {KNOT_JOINT * 1e3:.0f} ms read" if got else f"{which} noise: no band with cells")
        # the body's strike modes: the body alone at 0 dB a mode
        with torch.no_grad():
            if tie:
                nums.p["bk" + K][:] = 0.0
                for j, _ in js:
                    nums.p["bg" + K][j] = 0.0
                    nums.p["btl" + K][j] = 0.0
            else:
                for j, _ in js:
                    nums.p["bs" + K][j] = 0.0
            p1, ctx1 = b.build(nums)
            body = p1["strike"] >= ctx1["nmember"]
            Ub = _eval_rows(G, p1, body)
            eb = win(tf["bon"]) & betw
            vals = []
            for m in range(M):
                cm = cs["near"][:, m] & eb
                ex = over(cm) if int(cm.sum()) >= 2 else None
                if ex is None or float((w * Ub)[cm].sum()) <= 0:
                    vals.append(None)
                    continue
                vals.append(10 * math.log10(ex / float((w * Ub)[cm].sum())) - below)
            if not tie:
                v_ = [-80.0 if x is None else x for x in vals]
                for j, _ in js:
                    nums.p["bs" + K][j] = torch.as_tensor(v_, dtype=nums.p["bs" + K].dtype, device=nums.p["bs" + K].device)
        got = [x for x in vals if x is not None]
        lines.append(f"body {len(got)} of {M} strike modes read, {min(got):.0f}..{max(got):.0f} dB" if got else "body: no mode with cells")
        lines_of[id(c)] = lines
        body_vals[(c.key, c.vel)] = vals
        if reads is not None:
            reads.setdefault((c.key, c.vel), {})["body"] = list(vals)
    if tie:                                                                         # the key's levels and the velocities' gains
        for k in sorted({c.key for c in clips}):
            K = str(k)
            vs = sorted(v for (kk, v) in body_vals if kk == k)
            ref = 100.0 if 100.0 in vs else max(vs)
            R_ = body_vals[(k, ref)]
            gain = {}
            for v in vs:
                X = body_vals[(k, v)]
                d = [X[m] - R_[m] for m in range(M) if X[m] is not None and R_[m] is not None]
                gain[v] = float(np.median(d)) if d and v != ref else 0.0
            lev = []
            for m in range(M):
                xs = [body_vals[(k, v)][m] - gain[v] for v in vs if body_vals[(k, v)][m] is not None]
                lev.append(float(np.mean(xs)) if xs else -80.0)
            g_ref = gain[ref]
            gt = np.interp(np.asarray(sg.FV, float), np.asarray(vs, float), np.asarray([gain[v] - g_ref for v in vs]))
            with torch.no_grad():
                nums.p["bk" + K][:] = torch.as_tensor(lev, dtype=F64_, device=nums.dev) + g_ref
                nums.p["bg" + K][:] = torch.as_tensor(gt, dtype=F64_, device=nums.dev)
                nums.p["btl" + K][:] = 0.0
            log(f"      start, key {k}, the tied body: levels {min(lev):.0f}..{max(lev):.0f} dB ({sum(x > -80 for x in lev)} of {M} read); the gain against "
                f"v{ref:g}: " + ", ".join(f"v{v:g} {gain[v] - g_ref:+.1f}" for v in vs) + " dB")
    out = {}
    for c in (clips if shares else []):
        d = part_shares(G, D, c, statics_, nums)
        out[(c.key, c.vel)] = d
        log(f"      start (key {c.key} v{c.vel:g}): " + "; ".join(lines_of[id(c)]) + "; shares at step 0 in their own cells (first 40 ms): " + shares_line(d))
    return out


def knock_lines(path="scratch/redesign/knock_peaks.txt", keys=(108, 92), fmax=1000.0, merge=4.0):
    """The takes' body lines (the designer's read of the knock under the top keys' fundamental, v100, 3 takes): the peaks listed for `keys` under fmax,
    those within `merge` Hz of one already taken dropped; Hz, sorted."""
    out = []
    for ln in open(path, encoding="utf-8"):
        ln = ln.strip()
        for k in keys:
            if ln.startswith(f"key {k}:"):
                for tok in ln.split(":", 1)[1].split():
                    f = float(tok.split("(")[0])
                    if f < fmax and all(abs(f - g) > merge for g in out):
                        out.append(f)
    return np.sort(np.array(out))


def cmd_notefloor(a):
    """python scripts/spec_gen.py notefloor RUN [keys=37,60,92,108] [vels=30,60,100] [the form's switches] [steps=600] [thin=N] [budget=s] [joint=1]:
    every number of the form free, one key at a time (joint=1: the keys in one fit with one body, M body_m, its frequencies started from the takes'
    lines, knock_lines, and the rest as body_init), fitted to take 0 until its cost stops falling (the step halved twice on a stall) or the time
    budget a fit, read on takes 1 and 2; beside it today's scaffold and take 1 against take 0 through the same cost."""
    opt_ = dict(x.split("=") for x in a.rest)
    fm = form_from(opt_)
    sg.set_form(**fm)
    global COST
    COST = opt_.get("cost", "is")
    if opt_.get("bodycurve", "1") == "1":
        sg.BODY_KT = BODY_KT_D
    keys = [int(x) for x in opt_.get("keys", "37,60,92,108").split(",")]
    vels = [int(x) for x in opt_.get("vels", "30,60,100").split(",")]
    steps = int(opt_.get("steps", 600))
    thin = int(opt_.get("thin", 0))
    budget = float(opt_["budget"]) if "budget" in opt_ else None
    joint = opt_.get("joint", "0") == "1"
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    ps = sg.PriorSet(lam=LAM_C, rough=float(opt_.get("rough", 30)), lam_t=float(opt_.get("lam_t", 100)), pull=float(opt_.get("pull", 10)))
    log(f"== the form's floor, one note at a time ({now()}; scripts/spec_gen.py notefloor {a.run} {' '.join(a.rest)}) ==")
    log(f"   the form {sg.FORM}; body curve {'on' if sg.BODY_KT is not None else 'off'}; every number free (one key's Free numbers, the body's modes too), fitted "
        f"to take 0 of one note (6 s hold; {'the keys in ONE fit with one body (frequencies and decays shared, levels and phases per key)' if joint else 'a key in one fit, its notes each their own numbers, the key body shared'}), "
        f"the step kept and halved on a stall of the fitted cost (twice, then stop; at most {steps} steps{f', at most {budget:.0f} s a fit' if budget else ''}), read on takes 1 and 2; "
        f"{f'each step on the early patches and one group in {thin} of the late ones (from {THIN_FROM} s after the note-on, x {thin}, rotated); the reads on every cell; ' if thin > 1 else ''}"
        f"priors lam {ps.lam:g}, roughness {ps.rough:g}, delays {ps.lam_t:g}, pull {ps.pull:g}; the fit's cost {COST} (the read below always the IS cost). Cost a weighted cell by region from the note-on: "
        + ", ".join(r[0] for r in FLOOR_REG) + "; columns: the fitted take | take 1 | today's scaffold (take 1) | take 1 as the model of take 0 | take 2")
    rows = []
    t_all = sync()
    groups = [keys] if joint else [[k] for k in keys]
    for grp in groups:
        st = statics(grp, opt_.get("scheme", "ms"))
        t0 = sync()
        fitc = [sg.Clip(k, v, 6.0, [("main", 0)]) for k in grp for v in vels]
        valc = [sg.Clip(k, v, 6.0, [("main", 1)], role="val") for k in grp for v in vels]
        D = Data(G, fitc + valc)
        if joint:
            nb_ = int(opt_.get("body_m", 48))
            ln = knock_lines()
            bf_ = np.sort(np.concatenate([ln, body_init(nb_ - len(ln), exclude=ln)]))
            br_ = np.full(nb_, 10.0)
            log(f"      the shared body: {nb_} modes, {len(ln)} started at the takes' lines (keys 108 and 92 under 1 kHz, merged within 4 Hz: "
                + " ".join(f"{x:.0f}" for x in ln) + f"), {nb_ - len(ln)} from the takes' peaks (body_init): " + " ".join(f"{x:.0f}" for x in bf_))
        elif opt_.get("body_init", "peaks") == "log":               # round 3: a pulse spanning the band (the attack between the partials repeats to 8 kHz on top keys)
            nb_ = int(opt_.get("body_m", 48))
            bf_ = np.geomspace(40.0, 10000.0, nb_)
            br_ = np.maximum(10.0, np.pi * bf_ / 50.0)          # Q 50 at the start
        else:
            bf_, br_ = body_init(M_BODY), np.full(M_BODY, 10.0)
        nums = sg.Free(st, bf_, br_, dev, noise_db=sg.NOISE_START if not sg.FORM["early"] else -20.0)
        if "start" in opt_:                                       # a warm start from an earlier round's numbers (new numbers keep their start)
            z0 = torch.load(RUNS + opt_["start"] + f"/nums_k{grp[0]}.pt", map_location="cpu", weights_only=False)
            miss = nums.load_state_dict({kk: vv.to(dev) for kk, vv in z0["state"].items()}, strict=False)
            log(f"      keys {grp}: started from {opt_['start']} (numbers new to this form: {sorted(miss.missing_keys)})")
        sh0 = start_parts(G, D, fitc, st, nums, log) if opt_.get("start_proc", "0") == "1" else None
        for k in grp:                                              # the numbers at step 0 (the audit reads what moved)
            torch.save(dict(state={kk: vv.detach().cpu() for kk, vv in nums.state_dict().items()}), out + f"start_k{k}.pt")
        notes = []
        def keep_log(x):
            if any(w in x for w in ("stalled", "budget", "not finite", "kept the numbers", "halved")):
                notes.append(x.strip())
                log(f"      keys {grp}: " + x.strip())
            elif "step " in x and int(x.split("step ")[1].split(":")[0]) % 50 == 0:
                log(f"      keys {grp}: " + x.strip())
        def ckpt(q):                                               # the best numbers so far, as the run's files (start= resumes from them)
            z_ = dict(state={kk: vv.detach().cpu() for kk, vv in q.state_dict().items()}, form=dict(sg.FORM), keys=list(grp), scheme=st[grp[0]].scheme,
                      bf=q.body()[0].detach().cpu().numpy(), br=q.body()[1].detach().cpu().numpy(), extra=dict(form=dict(sg.FORM), bodycurve=sg.BODY_KT is not None))
            for k_ in grp:
                torch.save(z_, out + f"nums_k{k_}.pt")
        hist = fit(G, D, fitc, st, nums, keep_log, steps, len(fitc), lam=LAM_C, val=fitc, every=10, lr_scale=4.0, prior=lambda q, rs: sg.free_prior(q, ps),
                   freeze=("lrad",) if sg.FORM["phase"] == "const" else (), plateau=3, halvings=2, thin=thin, budget_s=budget, save=ckpt)
        log(f"      keys {grp}: {hist[-1][0]} steps, {hist[-1][3]:.0f} s; the fitted cost a cell {hist[0][1]:.4f} -> {min(h[1] for h in hist):.4f}; " + "; ".join(notes))
        state = dict(state={kk: vv.detach().cpu() for kk, vv in nums.state_dict().items()}, form=dict(sg.FORM), keys=list(grp), scheme=st[grp[0]].scheme,
                     bf=nums.body()[0].detach().cpu().numpy(), br=nums.body()[1].detach().cpu().numpy(),
                     extra=dict(form=dict(sg.FORM), bodycurve=sg.BODY_KT is not None))
        for k in grp:
            torch.save(state, out + f"nums_k{k}.pt")
        if sh0 is not None:
            for c in fitc:
                d = part_shares(G, D, c, st, nums)
                log(f"      shares at the end (key {c.key} v{c.vel:g}): " + shares_line(d))
        if sg.FORM.get("body_tie"):
            for k in grp:
                K = str(k)
                g_ = (nums.p["bg" + K] * nums.vref).detach().cpu().numpy()
                t_ = (nums.p["btl" + K] * nums.vref).detach().cpu().numpy()
                log(f"      key {k}, the tied body: gain (dB re v100) / tilt (dB / octave about {sg.TILT_F0:g} Hz) at the table velocities: "
                    + ", ".join(f"v{v} {g_[j]:+.1f}/{t_[j]:+.2f}" for j, v in enumerate(sg.FV)))
        for c0, c1 in zip(fitc, valc):
            k = c0.key
            with torch.no_grad():
                E, ctx = sg.model_levels(G, sg.Batch([c0], st, nums.M), nums, grad=False)
            A0, A1 = D.A(c0)[0], D.A(c1)[0]
            A2 = rec_levels(G, sg.Clip(k, c0.vel, 6.0, [("main", 2)])).to(G.dev)[0]           # take 2 with the floor's noise, as takes 0 and 1
            w = D.w(c0)
            Et = today_levels(G, st[k].kd, c0.vel, 6.0)
            A1c = G.levels(load_take("main", k, c0.vel, 1, 6.0)[None])[0].double()     # take 1 without the floor's noise: its expectation is + the floor
            c = np.stack([note_region_costs(G, A0, E[0], w), note_region_costs(G, A1, E[0], w), note_region_costs(G, A1, Et, w),
                          note_region_costs(G, A0, A1c, w), note_region_costs(G, A2, E[0], w)])
            rows.append((k, c0.vel, c))
            log(f"   key {k} v{c0.vel:g}: " + "  ".join(f"{FLOOR_REG[r][0]} " + " | ".join(f"{c[j, r]:.3f}" for j in range(5)) for r in range(len(FLOOR_REG))))
        log(f"      (keys {grp}: {len(fitc)} notes; {sync() - t0:.0f} s)")
    C_ = np.stack([r[2] for r in rows])
    log(f"   MEAN over the {len(rows)} notes ({(sync() - t_all) / 60:.1f} min): " + "  ".join(f"{FLOOR_REG[r][0]} " + " | ".join(f"{C_[:, j, r].mean():.3f}" for j in range(5)) for r in range(len(FLOOR_REG))))
    np.save(out + "floor.npy", np.array([(k, v) for k, v, _ in rows]))
    np.save(out + "floor_costs.npy", C_)


def cmd_netstart(a):
    """python scripts/spec_gen.py netstart RUN [keys=88|12|37,60] [steps=3000] [images=0] [body_m=48] [regress=0|1] [the form's switches]: the network's start (the designer,
    2026-12-14 night): the start procedure (start_parts) per key on a Free of that key, its table velocities' 6 s holds (take 0), what it read kept
    (RUN/reads.pt, resumable); then the network's heads regressed to it: the strike head's raw outputs, the read bands' knots (all, as the
    procedure sets them) and the read body modes at the procedure's numbers, every other output at its start (0); the entries the procedure could
    not read have no target, so the network fills them from its neighbours (the designer's read: neighbouring keys' knocks correlate 0.95-0.99).
    body_m > M_BODY: the body's frequencies started as r5d's (knock_lines, the takes' lines for the top keys, and body_init for the rest).
    regress=0: the procedure only. Saves RUN/nums.pt for fitd start= and reports the fills of the unread entries on keys 37 and 60."""
    opt_ = dict(x.split("=") for x in a.rest)
    fm = form_from(opt_)
    sg.set_form(**fm)
    sg.IMAGES = opt_.get("images", "0") == "1"
    if opt_.get("bodycurve", "1") == "1":
        sg.BODY_KT = BODY_KT_D
    scheme = opt_.get("scheme", "ms")
    kk = opt_.get("keys", "88")
    keys_ = KEYS88 if kk == "88" else (tuple(N.KEYS12) if kk == "12" else tuple(int(x) for x in kk.split(",")))
    steps = int(opt_.get("steps", 3000))
    out = RUNS + a.run + "/"
    log = C.logger(out + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    st = statics(keys_, scheme)
    nb_ = int(opt_.get("body_m", M_BODY))
    if nb_ > M_BODY:
        ln = knock_lines()
        bf = np.sort(np.concatenate([ln, body_init(nb_ - len(ln), exclude=ln)]))
    else:
        bf = body_init(nb_)
    br = np.full(nb_, 10.0)
    log(f"== the network's start from the start procedure ({now()}; scripts/spec_gen.py netstart {a.run} {' '.join(a.rest)}) ==")
    log(f"   the form {sg.FORM}; images {'on' if sg.IMAGES else 'off'}; knots {scheme}; {len(keys_)} keys x {len(sg.FV)} table velocities (6 s holds, take 0)")
    rpath = out + "reads.pt"
    reads = torch.load(rpath, weights_only=False) if os.path.exists(rpath) else {}
    t0 = sync()
    quiet = lambda *x, **y: None
    for i, k in enumerate(keys_):
        if all((k, float(v)) in reads for v in sg.FV):
            continue
        stk = {k: st[k]}
        fr = sg.Free(stk, bf, br, dev, noise_db=sg.NOISE_START)
        clips = [sg.Clip(k, v, 6.0, [("main", 0)]) for v in sg.FV]
        D = Data(G, clips)
        start_parts(G, D, clips, stk, fr, quiet, reads=reads, shares=False)
        torch.save(reads, rpath)
        if i % 8 == 0:
            log(f"      the procedure: key {k} ({i + 1} of {len(keys_)}), {sync() - t0:.0f} s")
    log(f"   the procedure on {len(keys_)} keys: {sync() - t0:.0f} s; the body {nb_} modes at " + " ".join(f"{x:.0f}" for x in bf))
    if opt_.get("regress", "1") == "0":
        return
    nums = sg.Net(st, bf, br, dev)
    M = nums.M
    pairs = [(k, float(v)) for k in keys_ for v in sg.FV]
    n0 = sg.NOISE_START if not sg.FORM["early"] else -20.0
    T_ = np.zeros((len(pairs), nums.nkv))
    Mk = np.ones((len(pairs), nums.nkv))
    for i, p_ in enumerate(pairs):
        r = reads[p_]
        for m, x in enumerate(r["body"]):
            if x is None:
                Mk[i, 2 + m] = 0.0
            else:
                T_[i, 2 + m] = (x + 80.0) / 10.0
        for key_, off, nk in (("ns", 2 + 2 * M, sg.NKS), ("nu", 2 + 2 * M + sg.NB * sg.NKS, sg.NKU)):
            for b, x in enumerate(r[key_]):
                for kk in range(nk):
                    y = None if x is None else (x[kk] if isinstance(x, (list, tuple)) else x)
                    if y is None:
                        Mk[i, off + b * nk + kk] = 0.0
                    else:
                        T_[i, off + b * nk + kk] = (y - n0) / 10.0
    T_ = torch.as_tensor(T_, dtype=torch.float32, device=dev)
    Mk = torch.as_tensor(Mk, dtype=torch.float32, device=dev)
    rd = Mk.clone(); rd[:, :2] = 0; rd[:, 2 + M:2 + 2 * M] = 0; rd[:, 2 + 2 * M + sg.NB * (sg.NKS + sg.NKU):] = 0     # the read entries only (for the report)
    ki = torch.as_tensor([nums.kix[k] for k, _ in pairs], device=dev)
    vf = torch.as_tensor(sg.vel_feats([v for _, v in pairs]), dtype=torch.float32, device=dev)
    opt = torch.optim.Adam([nums.ek] + list(nums.strike.parameters()), lr=float(opt_.get("lr", 1e-3)))
    t0 = sync()
    for it in range(steps + 1):
        o = nums.strike(torch.cat([nums.ek[ki], vf], 1))
        err = (o - T_) ** 2 * Mk
        loss = err.sum() / Mk.sum()
        if it % 500 == 0 or it == steps:
            rms_rd = float(torch.sqrt(((o - T_) ** 2 * rd).sum() / rd.sum())) * 10
            rms_ot = float(torch.sqrt(((o - T_) ** 2 * (Mk - rd)).sum() / (Mk - rd).sum())) * 10
            log(f"      regression step {it}: rms over the read entries {rms_rd:.2f} dB, over the outputs held at their start {rms_ot:.2f} dB ({sync() - t0:.0f} s)")
        if it < steps:
            opt.zero_grad()
            loss.backward()
            opt.step()
    save_net(out + "nums.pt", nums, scheme, keys_, dict(hist=[], lam=0.0, phase="start", bodycurve=sg.BODY_KT is not None, images=sg.IMAGES, form=dict(sg.FORM),
                                                         start="the start procedure's numbers, regressed"))
    # the report: what holds cells at step 0 on keys 37 and 60, against the bench's start (the procedure alone)
    with torch.no_grad():
        nums.begin(pairs)
        for k in (37, 60):
            if k not in keys_:
                continue
            for v in (30.0, 60.0, 100.0):
                q = nums.at(k, v)
                r = reads[(k, v)]
                nb_read = sum(x is not None for x in r["ns"])                 # bands with a read (their late knots may be at nothing)
                nm_read = sum(x is not None for x in r["body"])
                ns_ = q["ns"].mean(1).cpu().numpy()
                bd_ = q["bdb_s"].cpu().numpy()
                log(f"   key {k} v{v:g}: strike-noise bands over -40 dB re the floor's variance: the network {int((ns_ > -40).sum())} of {sg.NB} (the procedure read {nb_read}); "
                    f"body modes over -75 dB: the network {int((bd_ > -75).sum())} of {M} (read {nm_read}); the unread bands at "
                    + " ".join(f"{x:.0f}" for x, rr in zip(ns_, r["ns"]) if rr is None) + " dB; the unread modes at " + " ".join(f"{x:.0f}" for x, rr in zip(bd_, r["body"]) if rr is None) + " dB")
            c = sg.Clip(k, 60, 6.0, [("main", 0)])
            d = part_shares(G, Data(G, [c]), c, st, nums)
            log(f"   key {k} v60, shares at step 0 in their own cells (first 40 ms): " + shares_line(d))
            # the fills: every unread strike band and body mode beside the nearest keys below and above where it was read (dB re the floor's
            # variance for the bands, the strike level for the modes); suspect where louder than both read neighbours
            for v in (60.0, 100.0):
                q = nums.at(k, v)
                for key_, nm, vals in (("ns", "strike band", q["ns"].mean(1).cpu().numpy()), ("body", "body mode", q["bdb_s"].cpu().numpy())):
                    lines_ = []
                    unread = lambda x: x is None or (isinstance(x, (list, tuple)) and all(y is None for y in x))
                    for i, x in enumerate(reads[(k, v)][key_]):
                        if not unread(x):
                            continue
                        nbr = []
                        for dirn in (-1, 1):
                            kk = k + dirn
                            while kk in st and unread(reads[(kk, v)][key_][i]):
                                kk += dirn
                            if kk in st:
                                rr = reads[(kk, v)][key_][i]
                                rr = float(np.mean([y for y in rr if y is not None])) if isinstance(rr, (list, tuple)) else rr
                                nbr.append((kk, float(nums.at(kk, v)["ns"][i].mean() if key_ == "ns" else nums.at(kk, v)["bdb_s"][i]), rr))
                        sus = len(nbr) > 0 and all(vals[i] > y for _, y, _ in nbr)
                        lab = f"{sg._C[i]:.0f} Hz" if key_ == "ns" else f"{bf[i]:.0f} Hz"
                        lines_.append(f"{lab} {vals[i]:+.0f}" + "".join(f" [key {kk}: {y:+.0f}, read {r_:+.0f}]" for kk, y, r_ in nbr) + (" SUSPECT" if sus else ""))
                    log(f"   key {k} v{v:g}, the unread {nm}s filled (the nearest keys where read: the network's, the procedure's): " + "; ".join(lines_))
    log(f"   saved {out}nums.pt")


def cmd_benchset(a):
    """python scripts/spec_gen.py benchset RUN out=samples/gen_notes5_bench/r1 [vels=30,60,100] [take=1]: a non-blind set from the per-key numbers
    RUN/nums_k{key}.pt (notefloor), keys 37, 60, 92, 108, 6 s holds: KK_VVV_ref (the take the fit did not use), _today (today's player), _new (a draw);
    one gain (the loudest peak at -1 dBFS), 0.3 s before the note-on to 2 s after the key-up, no floor; and the audit's reads on them."""
    import soundfile as sfile
    opt_ = dict(x.split("=") for x in a.rest)
    src = RUNS + a.run + "/"
    dst = opt_.get("out", "samples/gen_notes5_bench/r1")
    os.makedirs(dst, exist_ok=True)
    vels = [int(x) for x in opt_.get("vels", "30,60,100").split(",")]
    tk = int(opt_.get("take", 1))
    bkeys = [int(x) for x in opt_.get("keys", "37,60,92,108").split(",")]
    log = C.logger(src + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    files = []
    rng = np.random.default_rng(20261214)
    netz = load_any(src + "nums.pt", dev) if opt_.get("net", "0") == "1" else None    # the run's network (every key) in place of per-key files
    drawn = []
    for k in bkeys:
        path = src + f"nums_k{k}.pt"
        if netz is not None:
            nums, st, z = netz
        elif not os.path.exists(path):
            continue
        else:
            nums, st, z = load_nums(path, dev)
        for v in vels:
            c = sg.Clip(k, v, 6.0, [("main", tk)])
            ref = load_take("main", k, v, tk, 6.0)
            xs, w = today_members(st[k].kd, v, 6.0)
            today = xs[rng.choice(len(w), p=w / w.sum())].cpu().numpy()
            g = sg.draw(sg.Batch([c], st, nums.M), nums, G, np.random.default_rng([7, k, v]), floor_db=None)[0]
            gf = sg.draw(sg.Batch([c], st, nums.M), nums, G, np.random.default_rng([7, k, v]), floor_db=None, frozen=4242)[0]
            wm = st[k].members(v)[1]
            drawn.append(f"{k}/v{v}: m{int(np.random.default_rng([7, k, v]).choice(len(wm), p=wm / wm.sum()))}")   # sg.draw's first rng call picks it
            t0, end = int(sg.PRE - 0.3 * SR), sg.PRE + int(8.0 * SR)
            files.append((k, v, st[k], [x[t0:end] for x in (ref, today, g, gf)]))
    peak = max(np.abs(x).max() for f in files for x in f[3])
    gain = 10 ** (-1 / 20) / peak
    for k, v, ks, (ref, today, g, gf) in files:
        for nm, y in (("ref", ref), ("today", today), ("new", g), ("newf", gf)):
            sfile.write(os.path.join(dst, f"{k:02d}_{v:03d}_{nm}.wav"), np.clip(y * gain, -1, 1), SR, subtype="PCM_16")
    log(f"== a listening set, not blind ({now()}; scripts/spec_gen.py benchset {a.run} {' '.join(a.rest)}): {dst}/, {4 * len(files)} files (newf: the same numbers, the strike noise frozen per key, seed 4242), one gain "
        f"{20 * np.log10(gain):+.2f} dB; the reference take {tk} ==")
    log("   the member each note's new / newf drew (members(v): m0-m1 the velocity's own takes 0-1, m2-m9 the neighbours' two below to two above, by pairs): "
        + ", ".join(drawn))
    R = AU.Reader(len(files[0][3][0]))
    on, up = int(0.3 * SR), int(6.3 * SR)
    log("   per note, model minus take: start (-20 / -40 dB crossings, ms); glide partials 1-2 (Hz, 2-8 / 8-16 / 16-32 / 32-64 / 64-128 ms); between the partials "
        "0.5-1k / 1-2k at 0-10 and 10-40 ms (dB); the band x stretch table two-sided (rows 0-10 ms .. 0.6 s-up, octaves <125 .. 8-12k)")
    def lowpk(y):
        n_ = len(y); fr_ = np.fft.rfftfreq(n_, 1 / SR)
        lo_ = np.fft.irfft(np.fft.rfft(y) * (fr_ < 250), n_)
        return 10 * np.log10(np.mean(lo_[on:on + int(0.04 * SR)] ** 2) + 1e-30), 20 * np.log10(np.abs(y).max() * gain + 1e-30)
    log("   the low band (under 250 Hz, 0-40 ms) and the file's peak (as written), the take | today | new | newf:")
    for k, v, ks, (ref, today, g, gf) in files:
        L = [lowpk(y) for y in (ref, today, g, gf)]
        log(f"      {k} v{v}: under 250 Hz 0-40 ms (dBFS, gain out) " + " | ".join(f"{x[0]:.1f}" for x in L) + "; peaks (dBFS) " + " | ".join(f"{x[1]:.1f}" for x in L))
    for k, v, ks, (ref, today, g, gf) in files:
        parts = audit_parts(ks)
        rr = R.read(ref, on, up, parts)
        rr["between"] = R.between(ref, on, lambda nf: sm.knock_mask(ks.kd.f, 440.0 * 2 ** ((k - 69) / 12), nf))
        for nm, y in (("today", today), ("new", g)):
            rm = R.read(y, on, up, parts)
            rm["between"] = R.between(y, on, lambda nf: sm.knock_mask(ks.kd.f, 440.0 * 2 ** ((k - 69) / 12), nf))
            d = AU.compare(rm, rr)
            gl = d["glide"][:2]
            log(f"   {k} v{v} {nm:5s}: start {d['t20']:+.2f} / {d['t40']:+.2f}; glide " + " ".join(f"{np.nanmean(gl[:, i]):+.1f}" if np.isfinite(gl[:, i]).any() else "." for i in range(5))
                + f"; between 0.5-2k {d['between'][0, 3]:+.1f} {d['between'][0, 4]:+.1f} | {d['between'][1, 3]:+.1f} {d['between'][1, 4]:+.1f}; before the note -300..-20 / -20..0 ms "
                f"{rm['pre'][0, 0]:.0f} / {rm['pre'][0, 1]:.0f} dBFS (take {rr['pre'][0, 0]:.0f} / {rr['pre'][0, 1]:.0f})")
            for si in range(2, 7):
                log(f"         {AU.SNAMES[si]:12s} " + " ".join(f"{x:+6.1f}" for x in d["band"][si]))


def cmd_floorread(a):
    """python scripts/spec_gen.py floorread RUN: on the notefloor fits, take 1 against the model by time (0-10, 10-40, 40-150 ms) x octave, in the
    partials' own filters (the filter's centre within 2 sf of a partial) and between them: take over model in dB (the ratio of the sums, the floor
    added) and the share of the region's cost; beside it the share that repeats across the three takes (A2's coherence) there."""
    src = RUNS + a.run + "/"
    log = C.logger(src + "log.txt")
    dev = N.dev_()
    setup_scaffold()
    G = sg.Grids(dev, FLOOR)
    W3 = ((0.0, 0.010), (0.010, 0.040), (0.040, 0.150))
    acc = {}
    for k in (37, 60, 92, 108):
        path = src + f"nums_k{k}.pt"
        if not os.path.exists(path):
            continue
        nums, st, z = load_nums(path, dev)
        ks = st[k]
        fp = ks.fbar
        fcs, sfs = G.g1.fc, G.g1.sf
        near = np.array([np.min(np.abs(fp - fcs[i])) < 2 * sfs[i] for i in range(len(fcs))])[G.fi]
        for v in (30, 60, 100):
            c = sg.Clip(k, v, 6.0, [("main", 1)])
            with torch.no_grad():
                E, _ = sg.model_levels(G, sg.Batch([c], st, nums.M), nums, grad=False)
            A = rec_levels(G, c)[0].double()
            EE = E[0] + G.floor
            r = A / EE
            cost = (G.w.double() * (r - torch.log(r) - 1)).cpu().numpy()
            A, EE = A.cpu().numpy(), EE.cpu().numpy()
            ys = N.main_takes(k, v)
            for wi, (t0, t1) in enumerate(W3):
                m_t = (G.t >= sg.PRE / SR + t0) & (G.t < sg.PRE / SR + t1)
                L_ = int(round((t1 - t0) * SR))
                X = np.stack([np.fft.rfft(y[N.PRE + int(round(t0 * SR)):N.PRE + int(round(t0 * SR)) + L_] * np.hanning(L_), 1 << 15) for y in ys])
                P = (np.abs(X) ** 2).sum(0)
                coh = (3 * np.abs(X.sum(0)) ** 2 / np.maximum(3 * P, 1e-300) - 1) / 2 * P / 3
                fr = np.fft.rfftfreq(1 << 15, 1 / SR)
                mk = sm.knock_mask(ks.kd.f, 440.0 * 2 ** ((k - 69) / 12), 1 << 15)
                for o in range(8):
                    for cls, sel in (("at", near), ("between", ~near)):
                        m = m_t & (G.oct == o) & sel
                        key = (k, v, wi, o, cls)
                        sb = (fr >= sl.OCTAVES[o]) & (fr < (sl.OCTAVES[o + 1] if o + 1 < len(sl.OCTAVES) else 1e9))
                        mw = (mk if cls == "between" else 1 - mk) * sb
                        acc[key] = (A[m].sum(), EE[m].sum(), cost[m].sum(), float((coh * mw).sum() / max((P / 3 * mw).sum(), 1e-300)))
    log(f"== what the form misses (step 3; {now()}; scripts/spec_gen.py floorread {a.run}): take 1 against the per-key fits, keys 37, 60, 92, 108 x v30/60/100 ==")
    names = ("0-10 ms", "10-40 ms", "40-150 ms")
    for wi in range(3):
        tot = sum(x[2] for kk, x in acc.items() if kk[2] == wi)
        for cls in ("at", "between"):
            line = []
            for o in range(8):
                xs = [x for kk, x in acc.items() if kk[2] == wi and kk[4] == cls and kk[3] == o]
                if not xs:
                    line.append("   .")
                    continue
                Aa, Ee, cc = sum(x[0] for x in xs), sum(x[1] for x in xs), sum(x[2] for x in xs)
                rep = np.median([x[3] for x in xs])
                line.append(f"{dB(Aa / Ee):+5.1f}dB {100 * cc / tot:4.1f}% r{rep:.2f}")
            log(f"   {names[wi]:9s} {cls:8s}: " + " | ".join(line))
    log("   per octave <125 .. 8-12k: take over model (dB, sums with the floor), the share of the window's cost, r = the takes' repeating share there (median over notes)")
    for k in (37, 60, 92, 108):
        for wi in range(2):
            tot = sum(x[2] for kk, x in acc.items() if kk[2] == wi and kk[0] == k)
            worst = sorted([(x[2], kk) for kk, x in acc.items() if kk[2] == wi and kk[0] == k], reverse=True)[:4]
            log(f"      key {k} {names[wi]}: the largest shares of the cost " + "; ".join(
                f"v{kk[1]} {['<125', '125-250', '250-500', '0.5-1k', '1-2k', '2-4k', '4-8k', '8-12k'][kk[3]]} {kk[4]} {100 * c_ / tot:.0f}% ({dB(acc[kk][0] / acc[kk][1]):+.1f} dB)" for c_, kk in worst))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("run", nargs="?")
    a, rest = ap.parse_known_args()
    a.rest = rest
    {"cut": cmd_cut, "check": cmd_check, "draws": cmd_draws, "grads": cmd_grads, "time": cmd_time, "plant": cmd_plant, "fitc": cmd_fitc, "read": cmd_read, "images": cmd_images, "onset": cmd_onset, "fitd": cmd_fitd, "listen": cmd_listen, "diag": cmd_diag, "focus": cmd_focus, "audit": cmd_audit, "checkform": cmd_checkform, "plantform": cmd_plantform, "notefloor": cmd_notefloor, "netstart": cmd_netstart, "benchset": cmd_benchset, "floorread": cmd_floorread, "findrows": cmd_findrows}[a.cmd](a)

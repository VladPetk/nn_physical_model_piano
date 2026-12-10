"""Milestone 0 of the single-note fits: measured before any fit (runs/spec_notes/m0_takes/).

    python scripts/spec_n0.py takes      # recording / the bank's expected level, every take: take against take, and the bank's own misses
    python scripts/spec_n0.py report     # the tables from it
    python scripts/spec_n0.py start      # the bank's start against its modal sum at the same strike (CPU numbers)
    python scripts/spec_n0.py repeat     # how far a partial's size repeats over the takes (CPU numbers)
    python scripts/spec_n0.py marks      # the figures the marks rest on
    python scripts/spec_n0.py time       # one prediction and one gradient per key
"""
import sys
import time

import numpy as np
import torch

import spec_notes as N
from spec_notes import C, SR, fa, sl, sm

OUT = N.RUNS + "m0_takes/"
FLOORS = (-54.0, -74.0, -90.0)
now = lambda: time.strftime("%Y-%m-%d %H:%M")
dB = lambda x: 10 * np.log10(np.maximum(x, 1e-30))


def cmd_takes88():
    """The same for the other 76 keys (their own limits of the marks; the takes and the old bank only, no new model read)."""
    cmd_takes([k for k in range(21, 109) if k not in N.KEYS12], "bins88.npz")


def cmd_takes(KEYS=N.KEYS12, name="bins.npz"):
    dev = N.dev_()
    log = C.logger(OUT + "log.txt")
    log(f"== take against take and the unfitted bank ({now()}): keys {tuple(KEYS)} x 12 velocities x 3 takes, left channel, 2 s of silence + 6 s held + 2 s released; noise added at {FLOORS} dBFS (its own per take); "
        "the bank's expected level with the start's table from takes 0-1 of the ten fitted velocities; per look, region, octave: mean over the cells of recording / (expected + floor) ==")
    log("   expectation (written before the run): two takes' bins differ by about 0.5-1 dB (sd) at 0-600 ms and 1-3 dB later (beats fall differently); the bank at -54 within 2 dB in most bins from 40 ms on, over the takes by several dB "
        "around the onset at velocity 10-30; at -90 the takes far over the bank where it has no partials; time estimate 4 min")
    S = N.Setup(dev)
    log(f"   grid: frame {S.E.n}, {int(S.keep.sum())} cells kept of {int(np.concatenate([S.sc.meta[i][3] for i in range(3)]).sum())}")
    rg = S.regions()
    nb = 3 * N.NR * N.NO * N.NC
    R = np.zeros((len(KEYS), 12, len(FLOORS), 3, nb))            # sum of the ratio
    RL = np.zeros_like(R)                                             # sum of A
    EL = np.zeros((len(KEYS), 12, len(FLOORS), nb))             # sum of E
    CT = np.zeros((len(KEYS), 12, len(FLOORS), nb))
    LS = np.zeros_like(R)                                             # the loss
    fl = [S.floor(f) for f in FLOORS]
    base = torch.as_tensor((S.li * N.NR + rg) * N.NO + S.oct, device=dev)
    keep = torch.as_tensor(S.keep, device=dev)
    neg, t0 = 0, time.perf_counter()
    for ki, k in enumerate(KEYS):
        N.key_setup(k)
        P = sm.Params([k], dev)
        for vi, v in enumerate(N.VELS):
            ys = N.main_takes(k, v)
            c = fa.Clip(S.E, P, sm.Strikes([k], [v], [N.PRE], [N.HOLD]))
            e = fa.expected_flat(c, P)
            neg += int((e < 0).sum())
            for fi, f in enumerate(FLOORS):
                A = S.levels(np.stack([y + N.noise(N.T, f, [k, v, t, int(-f)]) for t, y in enumerate(ys)]))
                E = e + fl[fi]
                b = (base * 2 + (e < 0.01 * fl[fi]).long())[keep]
                bc = lambda x: torch.bincount(b, x[keep].double(), minlength=nb).cpu().numpy()
                CT[ki, vi, fi] = torch.bincount(b, minlength=nb).cpu().numpy()
                EL[ki, vi, fi] = bc(E)
                for t in range(3):
                    r = torch.where(keep, A[t] / E, torch.ones_like(E))
                    R[ki, vi, fi, t], RL[ki, vi, fi, t] = bc(r), bc(A[t])
                    LS[ki, vi, fi, t] = bc(S.wk * (r - torch.log(r) - 1))
        log(f"   key {k}: {len(sm.key_data(k).clusters)} partials; {time.perf_counter() - t0:.0f} s")
    np.savez(OUT + name, keys=np.array(KEYS), R=R, A=RL, E=EL, n=CT, loss=LS)
    log(f"   negative cells: {neg}")


VG = {"v10": [0], "v20-30": [1, 2], "v40-60": [3, 4, 5], "v70-90": [6, 7, 8], "v100-127": [9, 10, 11]}
KG = {"21-45": [0, 1, 2, 3], "53-76": [4, 5, 6, 7], "84-108": [8, 9, 10, 11]}


def shaped(name="bins.npz"):
    z = np.load(OUT + name)
    sh = (3, N.NR, N.NO, N.NC)
    return {q: z[q].reshape(z[q].shape[:-1] + sh) if q != "keys" else z[q] for q in z.files}


def cmd_report():
    log = C.logger(OUT + "log.txt")
    z = shaped()
    log(f"== the tables ({now()}) ==")
    for fi, f in enumerate(FLOORS):
        n = z["n"][:, :, fi]                                              # [k, v, look, reg, oct, cls]
        R = z["R"][:, :, fi] / np.maximum(n[:, :, None], 1)              # [k, v, take, ...]
        ok = n >= 20
        log(f"   ---- noise at {f:g} dBFS ----")
        for cls in (0, 1):
            log(f"   cells where the {'bank stands over 1 % of the noise' if cls == 0 else 'bank is under 1 % of the noise (only noise expected)'}:")
            for li, l in enumerate(N.LOOKS):
                for g, gn in enumerate(N.REGIONS):
                    m = ok[:, :, li, g, :, cls]
                    if m.sum() < 5:
                        continue
                    r = R[:, :, :, li, g, :, cls]                       # [k, v, take, oct]
                    d = dB(r[:, :, 2]) - dB(r[:, :, :2].mean(2))          # take 2 against the mean of takes 0, 1
                    b = dB(r.mean(2))
                    x, y = d[m], b[m]
                    ny = int(m.sum())
                    log(f"      {l:7s} {gn:12s} n {ny:4d} key-velocity-octave bins: take 2 over takes 0-1: median {np.median(x):+.2f}, |.| median {np.median(np.abs(x)):.2f}, 90 % under {np.quantile(np.abs(x), 0.9):.2f} dB; "
                        f"takes over the bank: median {np.median(y):+.2f}, 10-90 % {np.quantile(y, 0.1):+.2f}..{np.quantile(y, 0.9):+.2f} dB")
        # by velocity and register: the bank's miss, cells pooled over looks' bins (median over key-octave bins), and the take scatter
        for name, G, ax in (("velocity", VG, 1), ("register", KG, 0)):
            log(f"   by {name} (model-on cells; three looks; median over the bins): takes over the bank | median |take 2 against takes 0-1|, dB")
            for gn, ix in G.items():
                row = []
                for g, rn in enumerate(N.REGIONS):
                    sel = (ix, slice(None)) if ax == 0 else (slice(None), ix)
                    m = ok[sel][:, :, :, g, :, 0]
                    r = R[sel][:, :, :, :, g, :, 0]
                    if m.sum() < 3:
                        row.append(f"{rn} -")
                        continue
                    b = dB(r.mean(2))[m]
                    d = (dB(r[:, :, 2]) - dB(r[:, :, :2].mean(2)))[m]
                    row.append(f"{rn} {np.median(b):+.2f} | {np.median(np.abs(d)):.2f}")
                log(f"      {gn:9s} " + ";  ".join(row))
        L = z["loss"][:, :, fi].sum((0, 1, 2))                             # [look, reg, oct, cls]
        W = z["n"][:, :, fi].sum((0, 1))
        log("   where the loss sits, % by region: " + ", ".join(f"{rn} {100 * L[:, g].sum() / L.sum():.1f} (cells {100 * W[:, g].sum() / W.sum():.1f})" for g, rn in enumerate(N.REGIONS))
            + f"; floor-only cells {100 * L[..., 1].sum() / L.sum():.1f} % of the loss, {100 * W[..., 1].sum() / W.sum():.1f} % of the cells; weighted loss per cell (a true model: about 0.58 x the weight, 0.5-1) {L.sum() / (3 * W.sum()):.3f}")


def cmd_start():
    """The start is the take minus the modal sum (rise 1 ms): where the modal sum comes too early the start holds its opposite, and
    adding the two as levels counts it twice."""
    log = C.logger(OUT + "log.txt")
    import spec_notes
    log(f"== the bank's start against its modal sum ({now()}): per fitted take the level over 0-40 ms after the note-on of the take (its own table: modal sum + residual), of the modal sum, of the residual; and what adding "
        "modal sum and residual as levels gives over the take's level; median over the 12 keys x 2 takes, dB re the take ==")
    log("   expectation (written before the run): at velocity 10 the modal sum and the residual nearly cancel for the first 10-20 ms (the take's silence before the late hammer), so their levels added stand several dB over the take; near 0 dB from velocity 70 on")
    from pianonn import grown_fit as gf
    import argparse
    win = [(0, 10), (10, 20), (20, 40), (40, 80)]
    for v in N.VELS:
        rows = []
        for k in N.KEYS12:
            kd = sm.key_data(k)
            tab = kd._gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=sm.ATT), k)
            vi = int(np.nonzero(tab["vels"] == v)[0][0])
            for t in (0, 1):
                y = gf.modal_render(kd.m, tab["A"][vi, t], 2400 + 2400, 2400, rise=1e-3)[2400 - sm.LEAD:]
                r = np.zeros(len(y))
                q = tab["resid"][vi, t]
                n = min(len(q), len(y))
                r[:n] = q[:n]
                p = []
                for a, b in win:
                    s = slice(sm.LEAD + int(a * 24), sm.LEAD + int(b * 24))
                    pt, pm, pr = (np.mean(x[s] ** 2) for x in (y + r, y, r))
                    p.append((dB(pm / pt), dB(pr / pt), dB((pm + pr) / pt)))
                rows.append(p)
        a = np.median(np.array(rows), 0)
        log(f"   v{v:3d}: " + ";  ".join(f"{w[0]}-{w[1]} ms modal {a[i][0]:+.1f}, residual {a[i][1]:+.1f}, added as levels {a[i][2]:+.1f}" for i, w in enumerate(win)))


def cmd_repeat():
    log = C.logger(OUT + "log.txt")
    import argparse
    log(f"== how far a partial's strike repeats ({now()}): per partial and velocity, from the bank's table of fitted amplitudes (3 takes): the size along the prior's main pattern, its sd over the takes in dB; the main pattern's share of "
        "the prior; a complex Gaussian's size scatters by 5.6 dB ==")
    log("   expectation (written before the run): sd about 0.5-1.5 dB, far under 5.6: the model's draw scatters each partial's level more than Pianoteq does (docs/grown_synth.md 9 reads the same)")
    for nm, ix in KG.items():
        s, sh, co = [], [], []
        for k in np.array(N.KEYS12)[ix]:
            kd = sm.key_data(int(k))
            tab = kd._gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=sm.ATT), int(k))
            for c in kd.clusters:
                i, L0 = kd.mix[c]
                if not L0.shape[1]:
                    continue
                w = (np.abs(L0) ** 2).sum(0)
                u = L0[:, np.argmax(w)] / np.sqrt(w.max())
                a = tab["A"][:, :, i] @ u.conj()                           # [v, take]
                sh.append(w.max() / w.sum())
                x = 20 * np.log10(np.abs(a) + 1e-12)
                s += list(x[2:].std(1, ddof=1))
                co += list(np.abs((a[2:] / np.abs(a[2:])).mean(1)))
        log(f"   keys {nm}: n {len(s)} partial-velocities (v30 and over): sd of the size over 3 takes median {np.median(s):.2f} dB, 90 % under {np.quantile(s, 0.9):.2f}; the main pattern's share median {np.median(sh):.2f}; "
            f"the phase's resultant over the takes median {np.median(co):.2f} (1: the same phase every time; random: 0.5)")


def cmd_marks():
    """What 'within what two takes differ' can mean, as single figures per region: the same statistics the fitted model will be read by."""
    log = C.logger(OUT + "log.txt")
    z = shaped()
    log(f"== the take-against-take figures behind the marks ({now()}): bins = key x velocity x look x octave (20 cells or more, the bank over 1 % of the noise); (a) take 2 over the mean of takes 0-1, ten fitted velocities; "
        "(b) velocities 50 and 90: the takes' own ratio to the bank against the mean (in dB) of their two neighbours' ratios, i.e. what reading a held-out velocity off its neighbours costs; (c) the bank as it is, take 2 over it ==")
    hv = [N.VELS.index(v) for v in N.HELD_V]
    fv = [i for i in range(12) if i not in hv]
    q = lambda x: f"median {np.median(x):+.2f}, |.| median {np.median(np.abs(x)):.2f}, 90 % {np.quantile(np.abs(x), 0.9):.2f}"
    for fi, f in enumerate(FLOORS[:2]):
        n = z["n"][:, :, fi][..., 0]
        R = dB(z["R"][:, :, fi][..., 0] / np.maximum(n[:, :, None], 1))         # [k, v, take, look, reg, oct]
        Rm = dB((z["R"][:, :, fi][:, :, :2].mean(2))[..., 0] / np.maximum(n, 1))
        Ra = dB((z["R"][:, :, fi].mean(2))[..., 0] / np.maximum(n, 1))
        log(f"   noise at {f:g} dBFS")
        for g, rn in enumerate(N.REGIONS):
            m = n[:, fv][:, :, :, g] >= 20
            a = (R[:, fv, 2] - Rm[:, fv])[:, :, :, g][m]
            c = R[:, fv, 2][:, :, :, g][m]
            b = []
            for h in hv:
                mh = (n[:, h - 1:h + 2, :, g] >= 20).all(1)
                b += list((Ra[:, h, :, g] - 0.5 * (Ra[:, h - 1, :, g] + Ra[:, h + 1, :, g]))[mh])
            # the group medians of (a): how far the median over a velocity group or a register wanders between takes
            gm = []
            for G, ax in ((VG, 1), (KG, 0)):
                for ix in G.values():
                    d = (R[:, :, 2] - Rm)[:, :, :, g]
                    w = n[:, :, :, g] >= 20
                    d, w = (d[:, ix], w[:, ix]) if ax == 1 else (d[ix], w[ix])
                    if w.sum() >= 10:
                        gm.append(np.median(d[w]))
            log(f"      {rn:12s} n {len(a):4d}: (a) {q(a)};  (b) n {len(b)} {q(np.array(b))};  (c) {q(c)};  (a)'s median per velocity group and register: largest |.| {np.max(np.abs(gm)):.2f} dB")
    fi = 1
    n = z["n"][:, :, fi][..., 0]
    log("   per key, all velocities, 40-600 ms, takes' energy over the bank's expected energy (sum over the cells of the ERB look), dB, at -54 / -74 / -90 dBFS noise")
    for ki, k in enumerate(N.KEYS12):
        row = []
        for o in range(8):
            v = [dB(z["A"][ki, 6, f, :, 1, 2, o].sum() / 3 / max(z["E"][ki, 6, f, 1, 2, o].sum(), 1e-30)) for f in range(3)]
            row.append(f"{sl.OCT_NAMES[o]} " + "/".join(f"{x:+.0f}" for x in v))
        log(f"      key {k} v70: " + "  ".join(row))


def cmd_time():
    dev = N.dev_()
    log = C.logger(OUT + "log.txt")
    log(f"== one prediction and one gradient per key ({now()}), 10 s clips, one velocity ==")
    log("   expectation (written before the run): 0.05-0.15 s a gradient per velocity, so 0.5-1.5 s for a key's ten fitted velocities; time estimate 1 min")
    S = N.Setup(dev)
    fl = S.floor(-54.0)
    tot = 0.0
    for k in N.KEYS12:
        N.key_setup(k)
        P = sm.Params([k], dev)
        A = S.levels(np.stack([N.main_takes(k, 70)[0] + N.noise(N.T, -54.0, 1)]))[0]
        t = time.perf_counter()
        c = fa.Clip(S.E, P, sm.Strikes([k], [70], [N.PRE], [N.HOLD]))
        torch.cuda.synchronize(); tb = time.perf_counter() - t
        o = []
        for f in (lambda: fa.expected_flat(c, P), lambda: fa.loss_grad(c, P, A, fl, S.wk)):
            ts = []
            for _ in range(6):
                torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            o.append(np.median(ts[2:]))
        tot += 10 * o[1]
        log(f"   key {k}: the clip prepared {tb:.2f} s, a prediction {o[0]:.3f} s, a gradient {o[1]:.3f} s; ten velocities {10 * o[1]:.2f} s; peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    log(f"   one gradient of all 12 keys: {tot:.1f} s")


if __name__ == "__main__":
    {"takes": cmd_takes, "takes88": cmd_takes88, "report": cmd_report, "start": cmd_start, "repeat": cmd_repeat, "marks": cmd_marks, "time": cmd_time}[sys.argv[1]]()

"""The readings of scripts/spec_other.py's fits: score (unseen notes against the floor and the U4's own bank), numbers, listen."""
import itertools
import json
import math
import os

import numpy as np
import soundfile as sf
import torch

import spec_other as O
from spec_other import BASE, C, DB, F, HV, KEYS, N, NV, OUT, OWN, SR, fa, key_fit, sm

dB = lambda x: 10 * np.log10(np.maximum(x, 1e-30))
REG = ", ".join(N.REGIONS)


def put(f, run):
    """The key's numbers: a run's, or (None) the floor's: the volume and the times alone; "own": the U4's own bank, its volume as measured."""
    Z = np.load(OUT + "floor.npz")
    if run == "own":
        f.x["lvl"], f.x["att"] = torch.full_like(f.x["lvl"], -0.06 * DB), torch.full_like(f.x["att"], -0.03 * DB)
        f.delta = np.zeros(NV, np.int64)
    elif run is None:
        c = float(Z["volume"])
        f.x["lvl"], f.x["att"] = torch.full_like(f.x["lvl"], c), torch.full_like(f.x["att"], c / 2)
        f.delta = Z[f"delta_{f.k}"].copy()
    else:
        z = np.load(OUT + f"{run}/key{f.k}.npz")
        f.x = {q: torch.as_tensor(z[q], device=f.g.dev) if q in z else u for q, u in f.x.items()}
        f.delta = z["delta"]
        if "rep" in z:                                                        # the error that repeats, as the fit learnt it
            f.rep = tuple(torch.as_tensor(z[q], device=f.g.dev) for q in ("rep", "repshare"))
    return f


def releases(f, y, st):
    """(the expected level, with the noise) of the release set's six strikes."""
    S = F.release_grid(f.g.dev)[0]
    Q, S2 = sm.repeat(sm.Params([f.k], f.g.dev), st)
    k, x, vi = f.k, f.x, [N.VELS.index(v) for v in F.RV for _ in F.RH]
    Q.lvl[k], Q.dec[k], Q.dmp[k], Q.tun[k], Q.shp[k] = (x[q].detach() for q in ("lvl", "dec", "dmp", "tun", "shp"))
    Q.lvl_sp, Q.att_s = (f.M[vi] @ x["vb"].detach()).reshape(-1), f.M[vi] @ x["att"].detach()
    with torch.no_grad():
        return fa.expected_flat(fa.Clip(S.E, Q, S2), Q, f.delta[vi]) + S.floor(f.floor)


def cmd_score(a):
    g = F.Grid(N.dev_())
    log = C.logger(OUT + a.run + "/log.txt")
    keys = [int(k) for k in a.keys.split(",") if os.path.exists(OUT + f"{a.run}/key{k}.npz")]
    R, L = {}, {}
    W = (("ceiling", OWN, "own"), ("floor", BASE, None), ("fit", BASE, a.run))
    for k in keys:
        E, Er = {}, {}
        for tag, sc, run in W:
            f = put(key_fit(g, k, sc), run)
            with torch.no_grad():
                E[tag] = f.corrected()
            if tag == "ceiling":                                                 # the U4's takes are read while its own scaffold is on
                y, st = F.release_takes(k, -74.0)
            Er[tag] = releases(f, y, st)
            At, fl, sh = f.At, f.fl, f.short
            del f
        on = ((E["ceiling"] - fl) >= 0.01 * fl) & g.keep
        b = (g.base * 2 + sh.long())[on]
        shp = (NV, 3, N.NR, N.NO, 2)
        cnt = lambda w=None: torch.bincount(b, w, minlength=int(np.prod(shp))).cpu().numpy().reshape(shp)
        n = cnt()
        R[k] = {t: dB(cnt((At[2] / E[t])[on].double()) / np.maximum(n, 1)) for t in E}
        R[k]["n"] = n
        w = (g.w_all * on * ~sh).double()
        for t in E:
            r = torch.where(w > 0, At[2] / E[t], torch.ones_like(E[t])).double()
            L[k, t] = float((w * (r - torch.log(r) - 1)).sum() / w.sum())
        S, seg, rg, ok = F.release_grid(g.dev)
        A, fr = S.levels(y[None])[0], S.floor(-74.0)
        q = ok & (Er["ceiling"] - fr > 0.1 * fr).cpu().numpy() & ~(F.short_cells(S, k) & (rg >= 1))
        br = ((seg * 3 + S.li) * 5 + rg) * 8 + S.oct
        nr = np.bincount(br[q], minlength=720).reshape(6, 3, 5, 8)
        for t in Er:
            R[k]["rel_" + t] = dB(np.bincount(br[q], (A / Er[t]).double().cpu().numpy()[q], minlength=720).reshape(6, 3, 5, 8) / np.maximum(nr, 1))
        R[k]["nrel"] = nr
    np.savez(OUT + f"{a.run}/score.npz", **{f"{k}_{q}": v for k in keys for q, v in R[k].items()})

    def med(t, vs, cls, ks=keys, look=slice(None)):
        out = []
        for r in range(N.NR):
            x = np.concatenate([R[k][t][vs][:, look, r, :, cls][R[k]["n"][vs][:, look, r, :, cls] >= 20] for k in ks])
            out.append((np.median(np.abs(x)), np.quantile(np.abs(x), 0.9), np.median(x), len(x)) if len(x) else (np.nan,) * 4)
        return np.array(out)
    s = lambda m: "  ".join(f"{u:.2f}/{v:.2f} ({w:+.2f})" if np.isfinite(u) else "-" for u, v, w, _ in m)
    share = lambda m: " ".join("-" if not np.isfinite(v) else f"{100 * v:.0f}" for v in (m["floor"][:, 0] - m["fit"][:, 0]) / (m["floor"][:, 0] - m["ceiling"][:, 0]))
    log(f"== the score ({F.now()}): {len(keys)} keys, the U4's unseen notes over the expected level, dB: median |.| / 90 % (signed median) over the bins; regions: {REG} ==")
    for cls, cn in ((0, "the cells the fit reads"), (1, "the cells left out")):
        for nm, vs in (("the ten velocities, take 2", F.FI), ("50 and 90, take 2", HV)):
            m = {t: med(t, vs, cls) for t in ("floor", "fit", "ceiling")}
            log(f"   {cn}, {nm} ({int(np.nansum(m['fit'][:, 3]))} bins):")
            for t in m:
                log(f"      {t:8s} {s(m[t])}")
            log(f"      the fit's share of the way from floor to ceiling (%): {share(m)}")
    for nm, vs in (("40", slice(0, 3)), ("90", slice(3, 6))):
        for t in ("floor", "fit", "ceiling"):
            x = [np.concatenate([R[k]["rel_" + t][vs][:, :, w][R[k]["nrel"][vs][:, :, w] >= 20] for k in keys]) for w in range(5)]
            log(f"   velocity {nm} held 0.1-1 s{' (seen)' if nm == '40' else ''}, {t}: " + "  ".join(f"{c} {np.median(np.abs(v)):.2f}/{np.quantile(np.abs(v), 0.9):.2f} ({np.median(v):+.2f})" for c, v in zip(F.RNAMES, x)))
    for li, nm in enumerate(("quarter-tone", "ERB", "octave")):
        m = {t: med(t, F.FI, 0, look=slice(li, li + 1)) for t in ("floor", "fit", "ceiling")}
        log(f"   the {nm} look alone, median |.|: " + "; ".join(f"{t} " + " ".join(f"{v:.2f}" for v in m[t][:, 0]) for t in m))
    for k in keys:
        m = {t: med(t, F.FI, 0, [k]) for t in ("floor", "fit", "ceiling")}
        log(f"   key {k}: " + "; ".join(f"{t} " + " ".join(f"{v:.2f}" for v in m[t][:, 0]) for t in m) + f"; share {share(m)}; the loss a unit of weight on take 2: " + ", ".join(f"{t} {L[k, t]:.3f}" for t in m))


def partials(f, B, cents, fit):
    """By partial number of the series (cents, B): (power over the first second at the ten velocities [nv], decay dB/s, frequency, the power over 0.6-3 s against 0-0.6 s in dB). What lies within 0.4 of the pitch of a
    partial's place counts as that partial's; fit: the key's numbers put on."""
    kd, k = f.kd, f.k
    x = {q: v.detach().cpu().numpy() for q, v in f.x.items()}
    ci = np.array([kd.clusters.index(c) for c in kd.cl])
    fm, rate = kd.f * 2 ** (x["tun"][ci] / 1200), kd.rate * np.exp(x["dec"][ci])
    f1 = 440.0 * 2 ** ((k - 69) / 12 + cents / 1200)
    n = np.arange(1, int(11500 / f1) + 1)
    fn = f1 * n * np.sqrt((1 + B * n * n) / (1 + B))
    t = np.arange(0, 3 * SR, 12) / SR
    out = {}
    for a, c in zip(n, fn):
        m = np.nonzero(np.abs(fm - c) < 0.4 * f1)[0]
        if not len(m):
            continue
        En, sp = np.exp(np.outer(-rate[m] + 2j * np.pi * (fm[m] - c), t)), 0.0
        pw, cur = [], 0.0
        for i in range(len(F.FI)):
            A, w = f.mem[i]
            y = (A[:, m] * np.exp(0.5 * (x["lvl"] + x["vb"][i])[ci[m]] + x["shp"][ci[m]] * sm.tilt(kd)[m])[None]) @ En
            p = (w / w.sum()) @ (np.abs(y) ** 2)
            if getattr(f, "rep", None) is not None:                             # the learnt error in the quarter-tone filter at the partial
                p = p * np.exp(np.interp(np.log2(np.maximum(t, 0.01) / 0.02), np.arange(10) - 0.5, (f.rep[0] * f.rep[1])[np.argmin(np.abs(np.log(f.fc / c))), F.FI[i], 1:11]))
            pw.append(p[t < 1].mean())
            cur = cur + p / p[t < 1].mean()
            u = (t >= 0.05) & (t < 1.55)
            sp = sp + (w / w.sum()) @ np.abs(np.fft.fft(y[:, u] * np.hanning(u.sum()), 1 << 16)) ** 2 / pw[-1]
        lv = dB(cur / len(F.FI))
        u = (t >= 0.1) & (lv > lv[0] - 40)
        fr = np.fft.fftfreq(1 << 16, 12 / SR)
        out[int(a)] = (np.array(pw), -np.polyfit(t[u], lv[u], 1)[0] if u.sum() > 50 else np.nan, c + fr[int(np.argmax(sp))], float(dB(cur[t >= 0.6].mean()) - dB(cur[t < 0.6].mean())))
    return out


class Numbers:
    """What partials() needs of a key, without the GPU: the key's modes and takes and a run's numbers (as put()). rep: with the run's learnt error (spec_fit places()) on."""

    def __init__(self, k, scaffold, run, rep=False):
        O.set_scaffold(scaffold)
        self.k, self.kd = k, sm.key_data(k).use_repeat(N.FIT_T, N.HELD_V)
        n, nv = len(self.kd.clusters), len(F.FI)
        if run in (None, "own"):
            c = -0.06 * DB if run else float(np.load(OUT + "floor.npz")["volume"])
            x = dict(lvl=np.full(n, c), vb=np.zeros((nv, n)), dec=np.zeros(n), tun=np.zeros(n))
        else:
            x = dict(np.load(OUT + f"{run}/key{k}.npz"))
        if rep:
            self.rep = (x["rep"], x["repshare"])
            fc = [(l.name, q["fc"]) for l in map(N.sl.Look, N.LOOKS) for q in l.groups]
            self.fc = np.concatenate([v if nm == "quarter" else np.full(len(v), 1e-3) for nm, v in fc])
        x.setdefault("shp", np.zeros(n))
        self.x = {q: torch.as_tensor(x[q]) for q in ("lvl", "vb", "dec", "tun", "shp")}
        self.mem = [self.kd.rep.members(N.VELS[vi])[::2] for vi in F.FI]


def against(k, own, base, fit):
    """Rows [key, number, share of the U4's power, then fit - U4 and unfitted - U4: level dB (mean over the velocities), decay %, tuning cents, shape dB (late against early)]."""
    tot = sum(q[0] for q in own.values())
    d = lambda z, n: [float(np.mean(dB(z[n][0]) - dB(own[n][0]))), 100 * (z[n][1] / own[n][1] - 1), 1200 * np.log2(z[n][2] / own[n][2]), z[n][3] - own[n][3]]
    return np.array([[k, n, float(np.mean(own[n][0] / tot))] + d(fit, n) + d(base, n) for n in own if n in fit and n in base])


def series(k):
    """((B, cents) of the U4's partials, of the Steinway's, the fit's (tuning, stretch) put on the latter)."""
    mu, md = (json.load(open(p))["per_key"][str(k)] for p in (OUT + "mined_seen.json", "runs/pianoteq/measure/mined.json"))
    sc = np.load(OUT + f"fit2/key{k}.npz")["scan"]
    Bd = md["B"] or 3.88e-3
    return (mu["B"] or 2.98e-3, mu["cents"]), (Bd, md["cents"]), (Bd * sc[1], md["cents"] + sc[0])


def summary(T, log, name):
    """The main partials' errors, signed and absolute medians; T: rows of against()."""
    z = T[T[:, 2] >= 0.01]
    m = lambda x: f"{np.nanmedian(x):+.2f} |{np.nanmedian(np.abs(x)):.2f}|"
    log(f"   {name} ({len(z)} main partials), signed median |absolute|: level {m(z[:, 3])} dB (unfitted {m(z[:, 7])}, of it +2.95 the floor's volume); decay {m(z[:, 4])} % ({m(z[:, 8])}); tuning {m(z[:, 5])} cents ({m(z[:, 9])}); "
        f"shape, the power over 0.6-3 s against 0-0.6 s {m(z[:, 6])} dB ({m(z[:, 10])})")


def cmd_numbers(a, rep=False):
    """rep: the numbers read with the learnt error on (a run with --learn), after those of the partials alone."""
    log = C.logger(OUT + a.run + "/log.txt")
    if rep:
        log("   WITH the learnt error on the partials' power:")
    log(f"== the fitted numbers against the U4's own bank's ({F.now()}) ==\n   per partial: the power of the first second (dB, over the ten velocities), the fall over 0.1-3 s or 40 dB (%), the place of the line's peak (cents), the shape (dB)")
    T = []
    for k in [int(x) for x in a.keys.split(",")]:
        if not os.path.exists(OUT + f"{a.run}/key{k}.npz"):
            continue
        u, d, v = series(k)
        r = against(k, partials(Numbers(k, OWN, "own"), *u, True), partials(Numbers(k, BASE, None), *d, True), partials(Numbers(k, BASE, a.run, rep), *v, True))
        T.append(r)
        log(f"   key {k}; number: level, decay, cents, shape (the Steinway's unfitted): " + "; ".join(
            f"{int(z[1])}: {z[3]:+.1f} dB, {z[4]:+.0f} %, {z[5]:+.1f}, {z[6]:+.1f} ({z[7]:+.1f}, {z[8]:+.0f}, {z[9]:+.1f}, {z[10]:+.1f})" for z in r[r[:, 2] >= 0.01]))
        summary(r, log, f"key {k}")
    T = np.concatenate(T)
    np.savez(OUT + f"{a.run}/numbers{'_rep' if rep else ''}.npz", T=T)
    for nm, m in (("keys 28, 36", T[:, 0] < 40), ("keys 45 and up", T[:, 0] > 40)):
        if m.any():
            summary(T[m], log, nm)
    if not rep and "rep" in np.load(OUT + f"{a.run}/key{int(T[0, 0])}.npz"):
        cmd_numbers(a, True)


# (key, velocity, set, hold s, take): unseen by the fit
NOTES = [(28, 90, "main", 6.0, 2), (36, 60, "main", 6.0, 2), (45, 112, "main", 6.0, 2), (53, 50, "main", 6.0, 2), (60, 90, "release", 0.3, 0), (68, 100, "main", 6.0, 2), (76, 70, "main", 6.0, 2), (87, 90, "main", 6.0, 2)]


def version(f, v, T, hold, dev, seed):
    """[T] a note drawn from the model with the key's numbers as they stand in f."""
    k, x, vi = f.k, f.x, N.VELS.index(v)
    P = sm.Params([k], dev)
    row = f.M[vi]
    P.lvl[k], P.dec[k], P.dmp[k], P.tun[k], P.shp[k], P.att[k] = x["lvl"] + row @ x["vb"], x["dec"], x["dmp"], x["tun"], x["shp"], row @ x["att"]
    P, S = sm.repeat(P, sm.Strikes([k], [v], [N.PRE + int(f.delta[vi])], [int(hold * SR)]))
    return sm.render_gpu(P, S, T, np.random.default_rng(seed), 0.0, dev)


def cmd_listen(a):
    """Four versions a note in samples/u4b; every version twice in each place and after each other one about as often (two Williams squares)."""
    dev = N.dev_()
    g = F.Grid(dev)
    out, GAP, TAIL = "samples/u4b/", 0.8, 1.2
    os.makedirs(out, exist_ok=True)
    names, X = ("Pianoteq's U4 (the take)", "the Steinway's bank, unfitted", "the Steinway's bank fitted to the U4", "the U4's own bank"), []
    rng, W = np.random.default_rng(20261212), np.array([[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]])
    orders = np.concatenate([rng.permutation(4)[W][rng.permutation(4)] for _ in range(2)])
    assert all((np.bincount(orders[:, q], minlength=4) == 2).all() for q in range(4)) and (np.sort(orders, 1) == np.arange(4)).all()
    for k, v, set_, hold, take in NOTES:
        O.set_scaffold(OWN)
        d = N.records()[(set_, k, v, take, hold)]
        T = N.PRE + min(int((hold + TAIL) * SR), d["length"] - d["note_on"])
        w = [N.load(set_, k, v, take, hold, T)]
        f = key_fit(g, k, BASE)
        w += [np.asarray(version(put(f, run), v, T, hold, dev, [k, v, 3]), float) for run in (None, a.run)]
        w.append(np.asarray(version(put(key_fit(g, k, OWN), "own"), v, T, hold, dev, [k, v, 3]), float))
        fade = np.ones(T - N.PRE + 2400)
        fade[-4800:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(4800) / 4800)
        X.append([u[N.PRE - 2400:] * fade for u in w])
        del f
        torch.cuda.empty_cache()
    O.set_scaffold(OWN)
    q = [N.load("main", k, v, 0, 6.0, N.PRE + 3 * SR)[N.PRE - 2400:] for k, v in ((45, 60), (68, 80))]
    G = 10 ** (-1.5 / 20) / max(np.abs(u).max() for w in X + [q] for u in w)
    key = [f"U4 listening set, run {a.run}; one gain for all files ({20 * np.log10(G):+.1f} dB); each file: A, B, C, D, {GAP} s apart; the unfitted Steinway at the volume that suits the U4 (+2.95 dB)", ""]
    level = ["levels by octave band, read from the files as written (dB, against the take; 125 .. 8k; bands under -90 dBFS in the take left out)", ""]
    for i, ((k, v, set_, hold, take), w) in enumerate(zip(NOTES, X)):
        o, gap = orders[i], np.zeros(int(GAP * SR))
        z = np.concatenate([np.zeros(int(0.3 * SR))] + [u for j in o for u in (w[j] * G, gap)])
        assert np.isfinite(z).all() and np.abs(z).max() <= 1
        sf.write(f"{out}note{i + 1}.wav", z.astype(np.float32), SR, subtype="PCM_24")
        what = f"key {k}, velocity {v}, held {hold:g} s, take {take} of set {set_}"
        key.append(f"note{i + 1}.wav: {what}: " + "; ".join(f"{'ABCD'[n]} = {names[j]}" for n, j in enumerate(o)))
        r, n = sf.read(f"{out}note{i + 1}.wav")[0], len(w[0])
        s = {j: r[int(0.3 * SR) + m * (n + len(gap)):][:n] / G for m, j in enumerate(o)}
        B = [dB((sm.split_bands(s[j]) ** 2).mean(-1)) for j in range(4)]
        level.append(f"note{i + 1} {what}: " + "; ".join(f"{nm}: " + " ".join(f"{y - x:+.1f}" if x > -90 else "." for x, y in zip(B[0], B[j])) + f", all {dB((s[j] ** 2).mean()) - dB((s[0] ** 2).mean()):+.1f}" for nm, j in (("unfitted", 1), ("fitted", 2), ("own bank", 3))))
    sf.write(out + "warmup.wav", (np.concatenate([np.concatenate([u * np.linspace(1, 0, len(u)), np.zeros(int(GAP * SR))]) for u in q]) * G).astype(np.float32), SR, subtype="PCM_24")
    open(out + "KEY.txt", "w", encoding="utf-8").write("\n".join(key + [""] + level) + "\n")
    print("\n".join(level))

"""Grown synth, step 1 (docs/grown_synth.md): the known answer on the bank's own class. CPU only.

A synthetic key: the partials of Pianoteq's C4 table; two of every three partials are a pair of modes (hidden split
0.15-0.6 Hz, the companion 5 dB weaker and decaying half as fast), the rest single. Each strike draws every mode's
complex amplitude afresh (so the pairs' relative phase differs per strike), starts within +-4 ms (sd) of its MIDI
time, and gets white noise ``--snr`` dB under the mean power of the notes' first 100 ms.

1. The truth: the true table (pairs in clusters) scored on held-out strikes at floors 1 and 100 Hz.
2. Capture: one mode per partial, started ``--cents`` off (random sign) with decays off by up to 2x; the staged fit
   (floor 100 -> 1 Hz). Readings: the frequency error to the nearest true mode, held-out bits, the tracking gap.
3. Growth from each fit: companions proposed from the innovation's spectrum, refitted, each scored by leave-one-out
   on the held-out strikes; fakes forced onto the single partials must score nothing.
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

from pianonn import grown, grown_fit as gf

SR = grown.SR
TAB = json.load(open("runs/pianoteq/measure/mined.json"))["per_key"]


def partials(midi, fmax=11500.0):
    k = TAB[str(midi)]
    f0 = 440.0 * 2 ** ((midi - 69) / 12) * 2 ** (k["cents"] / 1200)
    n = np.arange(1, 3000)
    f = n * f0 * np.sqrt(1 + k["B"] * n ** 2)
    return f[f < fmax]


def true_key(rng, midi=60):
    fc = partials(midi)
    n = len(fc)
    f, rate, cl, q = [], [], [], []
    for i in range(n):
        r = 2.3 * (1 + 0.15 * (i + 1)) * np.exp(rng.normal(0, 0.15))       # T60 2.6 s at the fundamental, shorter above
        p = 1.0 / (i + 1) ** 2
        if i % 3 != 2:                                                     # a pair
            d = rng.uniform(0.15, 0.6)
            f += [fc[i] - d / 2, fc[i] + d / 2]
            rate += [r, 0.5 * r]
            q += [p, 0.3 * p]
            cl += [i, i]
        else:
            f.append(fc[i] + rng.uniform(-0.1, 0.1))
            rate.append(r)
            q.append(p)
            cl.append(i)
    return np.array(f), np.array(rate), np.array(cl), np.array(q), fc


def make_clips(rng, f, rate, q, n, snr_db, dur=2.6, pre=0.2, scatter_ms=4.0, R=None):
    T = int((pre + dur) * SR)
    on = int(pre * SR)
    t = np.arange(T)
    cleans, t0s = [], []
    for _ in range(n):
        t0 = on + int(round(np.clip(rng.normal(0, scatter_ms), -10, 10) * 1e-3 * SR))
        a = (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) * np.sqrt(q)     # Var(Re a) = q
        tt = np.maximum(t - t0, 0)
        y = np.zeros(T)
        for k in range(len(f)):
            y += (a[k] * np.exp((-rate[k] + 2j * np.pi * f[k]) * tt / SR)).real
        y[t < t0] = 0.0
        cleans.append(y)
        t0s.append(t0)
    if R is None:
        R = float(np.mean([np.mean(c[t0:t0 + int(0.1 * SR)] ** 2) for c, t0 in zip(cleans, t0s)])) * 10 ** (-snr_db / 10)
    return [gf.Clip(c + rng.normal(0, np.sqrt(R), T), on, R, None, i, {"t0": t0}) for i, (c, t0) in enumerate(zip(cleans, t0s))], R


def freq_errors(m, f_true):
    d = np.array([f_true[np.argmin(np.abs(f_true - f))] - f for f in m.f])
    return d, 1200 * np.log2((m.f + d) / m.f)


def report(log, name, m, held, f_true, t0=None):
    es1 = gf.innovations(m, held, 1.0)
    es100 = gf.innovations(m, held, 100.0)
    b1, pre = gf.bits_by_window(m, held, 1.0, es1)
    b100, _ = gf.bits_by_window(m, held, 100.0, es100)
    tot1, tot100 = gf.bits(m, held, 1.0, es=es1), gf.bits(m, held, 100.0, es=es100)
    d, c = freq_errors(m, f_true)
    log(f"   {name}: {m.K} modes; held-out bits over the floor at 1 Hz: total {tot1:.4f}, by window "
        + " / ".join(f"{v:.3f}" for v in b1) + f" (before the note {pre:.3f}); at 100 Hz: total {tot100:.4f}, "
        + " / ".join(f"{v:.3f}" for v in b100) + f"; tracking gap {tot1 - tot100:+.4f} bits")
    bb1, bb100 = gf.band_bits(m, held, 1.0, es=es1), gf.band_bits(m, held, 100.0, es=es100)
    log(f"      band-wise bits at 1 Hz {bb1:.4f}, at 100 Hz {bb100:.4f} (gap {bb1 - bb100:+.4f}); after 100 ms: "
        f"{gf.band_bits(m, held, 1.0, es=es1, t0=0.1):.4f} / {gf.band_bits(m, held, 100.0, es=es100, t0=0.1):.4f}")
    log(f"      frequency error to the nearest true mode: median {np.median(np.abs(d)):.4f} Hz ({np.median(np.abs(c)):.3f} cents), "
        f"p90 {np.percentile(np.abs(d), 90):.4f} Hz, max {np.abs(d).max():.3f} Hz ({np.abs(c).max():.2f} cents)"
        + (f"   [{time.perf_counter() - t0:.0f} s]" if t0 else ""))
    return {"modes": int(m.K), "bits_1": tot1, "bits_100": tot100, "band_1": bb1, "band_100": bb100, "win_1": b1, "win_100": b100, "pre": pre,
            "err_hz": d.tolist(), "err_cents": c.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=60.0)
    ap.add_argument("--cents", type=float, nargs="*", default=[1.0, 3.0, 10.0, 30.0])
    ap.add_argument("--train", type=int, default=16)
    ap.add_argument("--held", type=int, default=8)
    ap.add_argument("--maxiter", type=int, default=80)
    ap.add_argument("--loss", default="bands")
    ap.add_argument("--grow_from", type=float, nargs="*", default=[3.0, 30.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"runs/grown/step1/snr{int(a.snr)}"
    os.makedirs(out, exist_ok=True)
    fh = open(os.path.join(out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    rng = np.random.default_rng(a.seed)
    f_true, rate_true, cl_true, q_true, fc = true_key(rng)
    train, R = make_clips(rng, f_true, rate_true, q_true, a.train, a.snr)
    held, _ = make_clips(rng, f_true, rate_true, q_true, a.held, a.snr, R=R)
    sched = dict(lead_ms=12.0, len_ms=24.0, periods=4.0)
    n_pair = int(np.sum(np.bincount(cl_true) == 2))
    log(f"step 1, noise {a.snr:.0f} dB under the notes' first 100 ms: {len(fc)} partials, {n_pair} pairs, {len(f_true)} true modes; "
        f"{a.train} training and {a.held} held-out strikes of 2.6 s; burst window 24 ms from 12 ms before the MIDI time")
    res = {"snr": a.snr, "f_true": f_true.tolist(), "rate_true": rate_true.tolist(), "cl_true": cl_true.tolist()}

    log("1. the truth (true frequencies and decays, pairs in clusters, burst variances from the training strikes)")
    truth = gf.KeyModel(f_true.copy(), rate_true.copy(), cl_true.copy(), {None: q_true.copy()}, **sched)
    gf.update_Q(truth, train, 1.0)
    res["truth"] = report(log, "truth", truth, held, f_true)
    t1 = gf.KeyModel(f_true.copy(), rate_true.copy(), np.arange(len(f_true)), {None: q_true.copy()}, **sched)
    gf.update_Q(t1, train, 1.0)
    res["truth_no_clusters"] = report(log, "truth, every mode alone after the strike", t1, held, f_true)

    fits = {}
    for cents in a.cents:
        log(f"2. capture: one mode per partial, started {cents:g} cents off (random sign), decays off by up to 2x")
        t0 = time.perf_counter()
        sign = rng.choice([-1.0, 1.0], len(fc))
        f_start = fc * 2 ** (sign * cents / 1200)
        r_main = np.array([rate_true[cl_true == i][0] for i in range(len(fc))])
        m0 = gf.KeyModel(f_start, r_main * np.exp(rng.uniform(-0.69, 0.69, len(fc))), np.arange(len(fc)),
                         {None: np.full(len(fc), float(np.mean(q_true)))}, **sched)
        res[f"start_{cents:g}"] = report(log, "start", m0, held, f_true)
        m = gf.fit(m0, train, maxiter=a.maxiter, log=log, loss=a.loss, f_range=0.45 * fc[0])
        res[f"fit_{cents:g}"] = report(log, "fitted", m, held, f_true, t0)
        d_c = m.f - fc
        log(f"      fitted mode minus the partial's centre: median |.| {np.median(np.abs(d_c)):.3f} Hz, max {np.abs(d_c).max():.3f} Hz")
        fits[cents] = m

    for cents in a.grow_from:
        if cents not in fits:
            continue
        m = fits[cents]
        log(f"3. growth from the fit started {cents:g} cents off")
        t0 = time.perf_counter()
        props = gf.propose(m, train, 1.0)
        comp = [p for p in props if p[1] is not None]
        new = [p for p in props if p[1] is None]
        is_pair = np.bincount(cl_true) == 2
        hit = sum(1 for p in comp if is_pair[p[1]])
        log(f"   proposals at floor 1 Hz: {len(comp)} companions ({hit} on the {n_pair} paired partials, {len(comp) - hit} on the "
            f"{len(fc) - n_pair} single ones), {len(new)} elsewhere; peak levels {np.round(sorted([p[2] for p in comp], reverse=True)[:8], 1).tolist()} dB ...")
        # every partial gets a companion: the real pairs' and, forced, the single partials' (the fakes)
        forced = [(float(m.f[i] + 0.25), int(i), 0.0) for i in range(len(fc)) if i not in {p[1] for p in comp}]
        g, added = gf.grow(m, train, 1.0, comp + forced, maxiter=a.maxiter, log=log)
        loo = gf.leave_one_out(g, held, 1.0, added)
        real = [(k, loo[k]) for k in added if is_pair[g.cluster[k]]]
        fake = [(k, loo[k]) for k in added if not is_pair[g.cluster[k]]]
        log(f"   leave-one-out on the held-out strikes (bits lost without the mode, mean and SE over {a.held} strikes):")
        log(f"      companions on true pairs ({len(real)}): " + " ".join(f"{v[0] * 1e3:+.2f}" for _, v in real) + "  (x 1e-3 bits)")
        log(f"      fakes on single partials ({len(fake)}): " + " ".join(f"{v[0] * 1e3:+.3f}" for _, v in fake) + "  (x 1e-3 bits)")
        thr = lambda v: v[0] > 2 * (v[1] if np.isfinite(v[1]) else 0.0) and v[0] > 2e-5
        acc_real = sum(1 for _, v in real if thr(v))
        acc_fake = sum(1 for _, v in fake if thr(v))
        log(f"      accepted (gain > 2 SE and > 2e-5 bits): {acc_real} of {len(real)} real, {acc_fake} of {len(fake)} fakes")
        drop = [k for k in added if not thr(loo[k])]
        g2 = g.copy()
        g2.drop_modes(drop)
        gf.update_Q(g2, train, 1.0)
        g2, _ = gf.fit_stage(g2, train, 1.0, maxiter=a.maxiter, f_range=1.0, log=log)
        gf.update_Q(g2, train, 1.0)
        res[f"grown_{cents:g}"] = report(log, "grown, rejected modes dropped, refitted", g2, held, f_true, t0)
        res[f"grown_{cents:g}"].update({"proposed": len(comp), "proposed_on_pairs": hit, "accepted_real": acc_real,
                                        "accepted_fake": acc_fake, "n_real": len(real), "n_fake": len(fake),
                                        "loo_real": [v[0] for _, v in real], "loo_fake": [v[0] for _, v in fake]})
        # how well the pairs came back: every true mode's distance to the nearest fitted mode
        d_true = np.array([np.min(np.abs(g2.f - f)) for f in f_true])
        log(f"      every true mode's distance to the nearest fitted mode: median {np.median(d_true):.4f} Hz, p90 {np.percentile(d_true, 90):.4f}, "
            f"max {d_true.max():.3f} Hz; true modes with a fitted mode within 0.02 Hz: {np.sum(d_true < 0.02)} of {len(f_true)}")
        res[f"grown_{cents:g}"]["true_to_fit_hz"] = d_true.tolist()
        np.savez(os.path.join(out, f"grown_{cents:g}.npz"), f=g2.f, rate=g2.rate, cluster=g2.cluster)
    json.dump(res, open(os.path.join(out, "results.json"), "w"))


if __name__ == "__main__":
    main()

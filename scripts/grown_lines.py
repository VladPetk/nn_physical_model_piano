"""Grown synth, step 2: lines between the partials (docs/grown_synth.md 9). CPU only.

    python scripts/grown_lines.py --key 21 --noise -74

Starts from the grown bank of ``scripts/grown_step2.py fit``. Peaks left in the innovation's spectrum away from every
mode (6 Hz) are proposed as new partials; each is searched by the shared-subspace step and dropped where that finds
nothing; clusters with nothing over the noise are dropped; the priors are refitted; and the whole is kept if the
held-out velocities' bits fall. Rounds until nothing is left or nothing is gained. (The ``fit`` command itself
accepts or rejects all proposals at once, before the priors, which rejected real lines on A0.)
"""
import argparse
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

from pianonn import grown, grown_fit as gf

import grown_step2 as s2

ap = argparse.ArgumentParser()
ap.add_argument("--key", type=int, default=21)
ap.add_argument("--noise", type=float, default=-74.0)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out", default="runs/grown/step2")
a = ap.parse_args()
key, noise, rounds = a.key, a.noise, a.rounds
src = os.path.join(a.out, f"key{key}_table_n{int(-noise)}")
_fh = open(os.path.join(src, "lines.txt"), "a")


def print(*args, flush=True, _p=print):                     # noqa: A001  (the log goes to the run's folder too)
    _p(*args, flush=True)
    _fh.write(" ".join(str(x) for x in args) + "\n")
    _fh.flush()


g = gf.load_model(os.path.join(src, "grown.npz"))
train, held, clean = s2.load_key(key, noise, 3.0)
n, on = len(train[0].y), train[0].on
A = [c for c in train if c.take != 2]
B = [c for c in train if c.take == 2]
Xa, Xb = gf._spectra(A), gf._spectra(B)


def report(name, m):
    w1, w100 = gf.bits(m, held, 1.0), gf.bits(m, held, 100.0)
    win, _ = gf.bits_by_window(m, held, 1.0)
    fr, S = gf.innovation_spectrum(m, train, 1.0)
    band = (fr > 30) & (fr < 11500)
    print(f"{name}: {m.K} modes in {len(np.unique(m.cluster))} clusters; held-out white bits {w1:.3f} (windows {' / '.join(f'{v:.2f}' for v in win)}), "
          f"band-wise {gf.band_bits(m, held, 1.0):.3f}, tracking gap {w1 - w100:+.3f}; left after 100 ms {10 * np.log10(S[band].mean()):+.2f} dB re the noise", flush=True)
    return w1


def strip(m):
    q = {v: x.copy() for v, x in m.Q.items()}
    return gf.KeyModel(m.f.copy(), m.rate.copy(), m.cluster.copy(), q, m.lead_ms, m.len_ms, m.periods, m.max_cpl_ms)


best = report("as grown in step 2", g)
cur = g
for rnd in range(rounds):
    t0 = time.perf_counter()
    props = [p for p in gf.propose(cur, train, 1.0, max_new=60, near_hz=6.0) if p[1] is None]
    if not props:
        print("no lines left away from the modes")
        break
    g2 = strip(cur)
    cents = np.array([np.mean(g2.f[g2.cluster == cl]) for cl in np.unique(g2.cluster)])
    added, nothing = 0, 0
    for f, _, db in props:
        gap = np.min(np.abs(cents - f))
        h = min(25.0, 0.45 * gap)
        fm, rm, hist = gf.esprit_modes(Xa, Xb, n, on, f, h, max_modes=8)
        if fm is None:
            nothing += 1
            continue
        cl = int(g2.cluster.max()) + 1
        for a, b in zip(fm, rm):
            g2.add_mode(float(a), float(b), cl, q_ratio=1.0)
        added += 1
    print(f"round {rnd + 1}: {len(props)} lines proposed ({np.round([p[0] for p in props[:10]], 1).tolist()} Hz ...), the search finds modes at {added}, "
          f"nothing at {nothing}; {g2.K - cur.K} modes added", flush=True)
    if added == 0:
        break
    gf.update_Q(g2, train, 1.0)
    info = gf.cluster_prior(g2, train)
    dead = [d["cluster"] for d in info if d["noise_db"] > -1.0]
    if dead and len(dead) < len(info):
        g2.drop_modes(np.nonzero(np.isin(g2.cluster, dead))[0])
        gf.update_Q(g2, train, 1.0)
    s2.priors(g2, train, None)
    w = report(f"   after round {rnd + 1} ({time.perf_counter() - t0:.0f} s)", g2)
    if w >= best:
        print("   held-out bits did not fall: stopped")
        break
    best, cur = w, g2
gf.save_model(os.path.join(src, "grown_lines.npz"), cur)

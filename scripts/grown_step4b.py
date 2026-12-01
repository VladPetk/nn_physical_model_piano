"""Grown synth, step 4b (docs/grown_synth.md): a MAESTRO key grown from its isolated notes. CPU only.

    python scripts/grown_step4b.py --key 67
    python scripts/grown_step4b.py --key 67 --pianoteq        # the same pipeline on Pianoteq, cut to the same shape

MAESTRO 2018's mined notes (``runs/measurements/mined_2018.json``: no other key struck within a second) of one key,
those that sound and stay clear of new strikes for ``--dur`` s: left channel, from 0.15 s before the MIDI note-on,
whitened by one monic filter fitted to the pieces' noise before their first notes (each strike's floor R is its own
piece's noise after that filter), resampled so every strike has the key's median tuning (the mined cents per note),
velocities put in three bins. Then step 2's pipeline: the table's partials, the search step, the priors; every
fourth strike held out. Other notes still sound under most of these strikes (the pedal): the bank has no modes for
them. ``--pianoteq``: the same number of Pianoteq strikes of the key at the nearest velocities, cut to ``--dur`` and
with white noise at ``--noise`` dBFS, to tell what the short windows and few strikes cost on a known piano.
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import soundfile as sf
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter, resample

from pianonn import grown, grown_fit as gf
from pianonn.bench import effective_ends
from pianonn.music_analysis import key_partials

import grown_step2 as s2

SR = grown.SR
ROOT = "data/maestro24k"
PRE = 0.15


def load_maestro(key, dur, log, piece=None):
    m = json.load(open("runs/measurements/mined_2018.json"))
    idx = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "index.json")))}
    rows, acs, noise = [], {}, {}
    for d in [d for d in m["notes"] if d["pitch"] == key and (piece is None or piece in d["piece"])]:
        r = idx[d["piece"]]
        z = np.load(os.path.join(ROOT, r["midi"]))
        notes = z["notes"]
        ends = effective_ends(notes, z["sustain_t"], z["sustain_v"])
        i = int(np.argmin(np.abs(notes[:, 1] - d["onset"]) + 1e3 * (notes[:, 0] != key)))
        on = notes[:, 1]
        nxt = np.min(on[on > d["onset"] + 1e-6]) - d["onset"] if np.any(on > d["onset"] + 1e-6) else 99.0
        if ends[i] - notes[i, 1] < dur or nxt < dur:
            continue
        if d["piece"] not in noise:
            first = float(on.min())
            nz = sf.read(os.path.join(ROOT, r["audio"]), start=int(0.1 * SR), frames=max(int((first - 0.2) * SR), 0), dtype="float64", always_2d=True)[0][:, 0]
            noise[d["piece"]] = nz if len(nz) >= int(0.4 * SR) else None
        if noise[d["piece"]] is None:
            continue
        x = sf.read(os.path.join(ROOT, r["audio"]), start=int((d["onset"] - PRE) * SR), frames=int((PRE + dur + 0.05) * SR), dtype="float64", always_2d=True)[0][:, 0]
        held = int(np.sum((on < d["onset"] - 1e-6) & (ends > d["onset"])))
        rows.append({"x": x, "vel": int(notes[i, 3]), "cents": d["cents"], "piece": d["piece"], "held": held})
    cm = float(np.median([r["cents"] for r in rows]))
    rows = [r for r in rows if abs(r["cents"] - cm) < 4.0]
    # one whitener from the pieces' mean noise autocorrelation (each normalised)
    order = 16
    ac = 0.0
    for p in {r["piece"] for r in rows}:
        nz = noise[p] - noise[p].mean()
        a = np.correlate(nz, nz, "full")[len(nz) - 1:len(nz) + order]
        ac = ac + a / a[0]
    ac[0] *= 1.0001
    A = np.concatenate([[1.0], -solve_toeplitz(ac[:order], ac[1:order + 1])])
    Rp = {p: float(np.var(lfilter(A, [1.0], noise[p])[32:])) for p in {r["piece"] for r in rows}}
    n_out = int((PRE + dur) * SR)
    clips = []
    for r in rows:
        y = lfilter(A, [1.0], r["x"])
        ratio = 2 ** ((r["cents"] - cm) / 1200)
        y = resample(y, int(round(len(y) * ratio)))[:n_out]
        clips.append((y, r))
    log(f"MAESTRO key {key}: {len(clips)} strikes in {len(Rp)} pieces (sounding and clear for {dur:g} s, tuning within 4 cents of the median {cm:+.2f}); "
        f"velocities {sorted(r['vel'] for _, r in clips)}; other notes held under them: {sorted(r['held'] for _, r in clips)}; "
        f"floors after the whitening {np.round(sorted(10 * np.log10(list(Rp.values()))), 1).tolist()} dBFS")
    return [(y, r["vel"], Rp[r["piece"]]) for y, r in clips], cm


def load_pianoteq(key, dur, vels, noise_dbfs):
    idx = [d for d in json.load(open(os.path.join(s2.ROOT, "index.json"))) if d["key"] == key and d["set"] == "main"]
    pv = sorted({d["vel"] for d in idx})
    R = 10 ** (noise_dbfs / 10)
    out, used = [], set()
    for v in vels:
        cand = sorted(idx, key=lambda d: (abs(d["vel"] - v), d["take"]))
        d = next(c for c in cand if (c["vel"], c["take"]) not in used)
        used.add((d["vel"], d["take"]))
        x = sf.read(os.path.join(s2.ROOT, d["file"]), start=d["start"] + d["note_on"] - int(PRE * SR), frames=int((PRE + dur) * SR), dtype="float64", always_2d=True)[0][:, 0]
        out.append((x + np.random.default_rng([5, key, d["vel"], d["take"]]).normal(0, np.sqrt(R), len(x)), d["vel"], R))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=int, default=67)
    ap.add_argument("--dur", type=float, default=1.2)
    ap.add_argument("--pianoteq", action="store_true")
    ap.add_argument("--piece", default=None, help="only strikes from the piece whose id contains this")
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--fmax", type=float, default=8000.0)
    ap.add_argument("--max_modes", type=int, default=6)
    ap.add_argument("--lead_ms", type=float, default=12.0)
    ap.add_argument("--len_ms", type=float, default=24.0)
    ap.add_argument("--out", default="runs/grown/step4b")
    a = ap.parse_args()
    out = os.path.join(a.out, f"key{a.key}_{'pianoteq' if a.pianoteq else 'maestro'}" + ("_one_piece" if a.piece else ""))
    os.makedirs(out, exist_ok=True)
    fh = open(os.path.join(out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    raw, cm = load_maestro(a.key, a.dur, log, a.piece)
    mined_path = "runs/measurements/mined_2018.json"
    if a.pianoteq:
        raw = load_pianoteq(a.key, a.dur, [v for _, v, _ in raw], a.noise)
        mined_path = "runs/pianoteq/measure/mined.json"
        log(f"Pianoteq key {a.key}: {len(raw)} strikes at the velocities nearest to MAESTRO's, cut to {a.dur:g} s, white noise at {a.noise:g} dBFS")
    f_tab = key_partials(json.load(open(mined_path)), a.fmax)[a.key]
    # three velocity bins; the take is the strike's rank within its bin; every fourth strike (by velocity) held out
    order = np.argsort([v for _, v, _ in raw], kind="stable")
    bins = np.array_split(order, 3)
    on = int(PRE * SR)
    train, held = [], []
    for b in bins:
        vb = int(np.median([raw[i][1] for i in b]))
        for j, i in enumerate(b):
            y, v, R = raw[i]
            c = gf.Clip(y, on, R, vb, j % 3, {"vel": v})
            (held if j % 4 == 3 else train).append(c)
    lv = [10 * np.log10(np.mean(c.y[on:on + 2400] ** 2) / c.R) for c in train + held]
    log(f"   {len(train)} strikes to fit, {len(held)} held out; velocity bins {sorted({c.vel for c in train})}; the first 100 ms lie {min(lv):.0f} to {max(lv):.0f} dB over the floor; "
        f"{len(f_tab)} table partials to {a.fmax:g} Hz")
    # are the partials clusters of modes the strikes share? the validation residual by the number of shared modes
    A_ = [c for c in train if c.take != 2]
    B_ = [c for c in train if c.take == 2] or train[::3]
    n = len(train[0].y)
    Xa, Xb = gf._spectra(A_), gf._spectra(B_)
    half = min(25.0, 0.45 * f_tab[0])
    log(f"   residual (dB re the partial, 0.06 s to the end) on the strikes that choose, by the number of modes shared with the {len(A_)} others:")
    for i in range(min(8, len(f_tab))):
        f, r, hist = gf.esprit_modes(Xa, Xb, n, on, f_tab[i], half, max_modes=6, min_gain_db=-99)
        log(f"      partial {i + 1} ({f_tab[i]:7.1f} Hz): " + " ".join(f"{h:6.1f}" for h in hist))
    Q = {}
    for v in sorted({c.vel for c in train}):
        p = np.mean([np.mean(c.y[c.on:c.on + int(0.05 * SR)] ** 2) for c in train if c.vel == v])
        Q[v] = np.full(len(f_tab), p / len(f_tab))
    rate = 6.908 / np.maximum(0.3, 12.0 * (f_tab / 50.0) ** -0.6)
    m0 = gf.KeyModel(f_tab.copy(), rate, np.arange(len(f_tab)), Q, lead_ms=a.lead_ms, len_ms=a.len_ms, periods=4.0, max_cpl_ms=60.0)
    gf.update_Q(m0, train, 10.0)
    res = {"key": a.key, "strikes": len(train) + len(held)}
    one = m0.copy()
    g, counts = gf.regrow(m0, train, 1.0, log=log, max_modes=a.max_modes)
    log("   the priors, one mode per partial:")
    s2.priors(one, train, log)
    log("   the priors, grown bank:")
    res["grown_prior"] = s2.priors(g, train, log)
    res["one"] = s2.read(log, "one mode per partial, priors", one, held)
    res["grown"] = s2.read(log, "grown, priors", g, held)
    for name, mm in (("one", one), ("grown", g)):
        cal = gf.calibration(mm, held, 1.0, windows=((0.0, 0.02), (0.02, 0.1), (0.1, 0.5), (0.5, a.dur)))
        log(f"   {name}: e^2 / F on the held-out strikes (dB) 0-20 ms {cal[0]:+.1f}, 20-100 {cal[1]:+.1f}, 100-500 {cal[2]:+.1f}, 0.5 s on {cal[3]:+.1f}")
    res["left_one"] = s2.whats_left(log, one, train, 1.0)
    res["left_grown"] = s2.whats_left(log, g, train, 1.0)
    npc = np.bincount(g.cluster)
    log(f"   modes per partial in the grown bank: " + " ".join(f"{c}: {int(np.sum(npc == c))}" for c in sorted(set(npc))) + f"; {g.K} modes")
    gf.save_model(os.path.join(out, "grown.npz"), g)
    json.dump(res, open(os.path.join(out, "results.json"), "w"))


if __name__ == "__main__":
    main()

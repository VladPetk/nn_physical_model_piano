"""Grown synth, step 3 (docs/grown_synth.md): Pianoteq's music through banks grown on its isolated notes. CPU only.

    python scripts/grown_step3.py bank --excerpts 2 5 10 11 0        # the banks of the keys those excerpts need
    python scripts/grown_step3.py music --excerpts 2 5 10 11 0       # the teacher-forced readings
    python scripts/grown_step3.py tune --excerpts 2 10 11            # hidden detunings recovered from the music

``bank``: per key, the step 2 pipeline without the gradient fit (the table's partials, the search step, the strike's
prior and the attack's profile), on the main set with white noise at ``--noise`` dBFS; clusters with nothing over the
noise are dropped; the damper's rate from the release set. ``music``: the instrument's excerpts (4 s of context + 8 s,
Pianoteq's render of MAESTRO 2018's MIDI, left channel, the same noise added) through ``pianonn.grown_music``:
the innovation over the noise by facet and by floor, against the signal's own level. ``tune``: every key's
frequencies scaled by a hidden amount (cents), recovered by the likelihood's gradient from the music alone.
"""
import argparse
import json
import os
import pickle
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import soundfile as sf

from pianonn import grown, grown_fit as gf, grown_music as gm
from pianonn.bench import FACETS, HOP, effective_ends
from pianonn.music_analysis import key_partials

import grown_step2 as s2

SR = grown.SR
MUSIC = "data/pianoteq/steinway_d_dry_music"
NOTES = os.environ.get("PIANONN_TAKES", "data/pianoteq/steinway_d_dry")


def excerpts(which, root=MUSIC, bench="data/pianoteq/bench/bench.pkl"):
    ex = pickle.load(open(bench, "rb"))
    idx = {r["id"]: r for r in json.load(open(os.path.join(root, "index.json")))}
    out = []
    for i in which:
        e = ex[i]
        r = idx[e["id"]]
        z = np.load(os.path.join(root, r["midi"]))
        notes = z["notes"]
        ends = effective_ends(notes, z["sustain_t"], z["sustain_v"])
        t0 = e["ts"] - e["preroll"]
        n = int((e["preroll"] + 8.0) * SR)
        x = sf.read(os.path.join(root, r["audio"]), start=int(t0 * SR), frames=n, dtype="float64", always_2d=True)[0][:, 0]
        out.append({"i": i, "id": e["id"], "x": x, "t0": t0, "pre": int(e["preroll"] * SR), "notes": notes, "ends": ends,
                    "lab": np.asarray(e["lab"])})
    return out


def keys_of(exs, tail=0.6):
    ks = set()
    for e in exs:
        t1 = e["t0"] + len(e["x"]) / SR
        ks |= {int(p) for (p, a, b, v), en in zip(e["notes"], e["ends"]) if a < t1 and en + tail > e["t0"]}
    return sorted(ks)


def damper_rate(key):
    """The added decay rate (1/s) once the damper is down: the release set's level over 0-150 ms after the key-up."""
    idx = [d for d in json.load(open(os.path.join(NOTES, "index.json"))) if d["set"] == "release" and d["key"] == key]
    rs = []
    for d in idx:
        x, _ = sf.read(os.path.join(NOTES, d["file"]), start=d["start"], frames=d["length"], dtype="float64", always_2d=True)
        x = x[:, 0]
        off = d["note_on"] + int(d["hold"] * SR)
        lv = [np.mean(x[off + int(a * SR):off + int((a + 0.03) * SR)] ** 2) + 1e-20 for a in (0.0, 0.03, 0.06, 0.09, 0.12)]
        rs.append(-np.polyfit(np.arange(5) * 0.03, 0.5 * np.log(lv), 1)[0])
    return float(max(np.median(rs), 0.0)) if rs else 0.0


def cmd_bank(a):
    out = os.path.join(a.out, f"bank{a.tag}_n{int(-a.noise)}")
    os.makedirs(out, exist_ok=True)
    fh = open(os.path.join(out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    mined = json.load(open(os.environ.get("PIANONN_MINED", "runs/pianoteq/measure/mined.json")))
    keys = a.keys or keys_of(excerpts(a.excerpts))
    log(f"banks for {len(keys)} keys ({keys[0]}-{keys[-1]}), noise {a.noise:g} dBFS, the first {a.dur:g} s of each strike")
    for key in keys:
        path = os.path.join(out, f"key{key}.npz")
        if os.path.exists(path):
            continue
        t0 = time.perf_counter()
        train, held, clean = s2.load_key(key, a.noise, a.dur)
        m0 = s2.seed_model(key, "table", mined, a.fmax, train)
        if m0.K > 60:
            m0.max_cpl_ms = 20.0
        gf.update_Q(m0, train, 10.0)
        g, counts = gf.regrow(m0, train, 1.0, max_modes=a.max_modes)
        info = gf.cluster_prior(g, train)
        dead = [d["cluster"] for d in info if d["noise_db"] > -1.0]
        if dead and len(dead) < len(info):
            g.drop_modes(np.nonzero(np.isin(g.cluster, dead))[0])
            gf.update_Q(g, train, 1.0)
        s2.priors(g, train, None)
        b1 = gf.bits(g, held, 1.0)
        w1, _ = gf.bits_by_window(g, held, 1.0)
        dr = damper_rate(key)
        gf.save_model(path, g, damp=np.array(dr))
        log(f"   key {key}: {len(counts)} partials, {len(dead)} with nothing over the noise dropped, {g.K} modes; held-out white bits at floor 1 Hz "
            f"{b1:.3f} (0-20 ms {w1[0]:.2f}, 20-100 {w1[1]:.2f}, 100-500 {w1[2]:.2f}, 0.5-3 s {w1[3]:.2f}); damper {dr:.1f} /s; {time.perf_counter() - t0:.0f} s")


def load_bank(a, keys):
    src = os.path.join(a.out, f"bank{getattr(a, 'tag', '')}_n{int(-a.noise)}")
    models, damp = {}, {}
    for k in keys:
        p = os.path.join(src, f"key{k}.npz")
        if os.path.exists(p):
            models[k] = gf.load_model(p)
            damp[k] = float(np.load(p)["damp"])
    return models, damp


def facet_table(e_sig, y, F, R, lab, pre):
    """Per facet: frames (of HOP samples) of the 8 s after the context: the signal and the innovation in bits over the
    floor (0.5 log2 of the frame's mean square over R), and e^2 / F in dB."""
    n = min(len(lab), (len(y) - pre) // HOP)
    fr = lambda v: np.mean(v[pre:pre + n * HOP].reshape(n, HOP) ** 2, 1)
    py, pe, pf = fr(y), fr(e_sig), np.mean(F[pre:pre + n * HOP].reshape(n, HOP), 1)
    out = {}
    for fi, fn in list(enumerate(FACETS)) + [(-1, "all")]:
        m = np.ones(n, bool) if fi < 0 else lab[:n] == fi
        if m.sum() < 8:
            continue
        out[fn] = {"frames": int(m.sum()), "signal_bits": float(np.mean(0.5 * np.log2(py[m] / R))),
                   "innov_bits": float(np.mean(0.5 * np.log2(pe[m] / R))), "cal_db": float(10 * np.log10(pe[m].mean() / pf[m].mean())),
                   "signal_db": float(10 * np.log10(py[m].mean() / R)), "innov_db": float(10 * np.log10(pe[m].mean() / R))}
    return out


def cmd_music(a):
    out = os.path.join(a.out, f"music_n{int(-a.noise)}")
    os.makedirs(out, exist_ok=True)
    fh = open(os.path.join(out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    exs = excerpts(a.excerpts)
    R = 10 ** (a.noise / 10)
    res = {}
    for e in exs:
        need = keys_of([e])
        models, damp = load_bank(a, need)
        miss = [k for k in need if k not in models]
        rng = np.random.default_rng([7, e["i"]])
        y = e["x"] + rng.normal(0, np.sqrt(R), len(e["x"]))
        log(f"excerpt {e['i']} ({e['id'][16:46]}): {len(need)} keys ({len(miss)} without a bank: {miss}), "
            f"level {10 * np.log10(np.mean(e['x'][e['pre']:] ** 2)):.1f} dBFS, noise {a.noise:g} dBFS")
        res[e["i"]] = {}
        for label, kw in a_variants(a):
            for bw in (a.floors if label == "grown" else [1.0]):
                t0 = time.perf_counter()
                bank, info = gm.assemble(y, R, e["t0"], e["notes"], e["ends"], models, damp, bw, **kw)
                ev, ex = bank.run(y, want_F=True)
                ft = facet_table(ev, y, ex["F"], R, e["lab"], e["pre"])
                bb = grown.band_loss(ev[e["pre"]:], R, want_grad=False)
                res[e["i"]][f"{label}_bw{bw:g}"] = {"facets": ft, "band_bits": bb[0] / bb[2] / np.log(2), "modes": int(bank.K),
                                                    "work": ex["work"], "seconds": time.perf_counter() - t0}
                log(f"   {label:22s} floor {bw:5.1f} Hz, {bank.K} modes, {len(info['notes'])} notes ({info['struck']} struck): "
                    + " | ".join(f"{fn} {d['innov_bits']:.2f} of {d['signal_bits']:.2f} bits (e2/F {d['cal_db']:+.1f} dB)" for fn, d in ft.items())
                    + f" | band-wise {bb[0] / bb[2] / np.log(2):.3f}   [{time.perf_counter() - t0:.0f} s; active modes median {np.median(info['active_modes']):.0f}, "
                      f"floor in effect median {np.median(info['floor_hz']):.2f} Hz]")
                if a.save and label == "grown" and bw == a.floors[0]:
                    np.save(os.path.join(out, f"excerpt{e['i']:02d}_innovation.npy"), ev.astype(np.float32))
    pickle.dump(res, open(os.path.join(out, "results.pkl"), "wb"))
    # medians over the excerpts
    log("medians over the excerpts: innovation / signal, bits over the floor")
    for key in sorted({k for r in res.values() for k in r}):
        row = []
        for fn in list(FACETS) + ["all"]:
            v = [(r[key]["facets"][fn]["innov_bits"], r[key]["facets"][fn]["signal_bits"]) for r in res.values() if key in r and fn in r[key]["facets"]]
            if v:
                row.append(f"{fn} {np.median([x[0] for x in v]):.2f} / {np.median([x[1] for x in v]):.2f} (n {len(v)})")
        log(f"   {key:28s} " + " | ".join(row))


def a_variants(a):
    v = [("grown", {"ftol": a.ftol})]
    if a.ablate:
        v += [("no cross-key blocks", {"ftol": 0.0}), ("cross-key blocks 10 Hz", {"ftol": 10.0}),
              ("no prior", {"ftol": a.ftol, "use_prior": False}), ("no attack profile", {"ftol": a.ftol, "use_attack": False})]
    return v


def cmd_tune(a):
    """Hidden detunings per key, recovered by the gradient from the music."""
    out = os.path.join(a.out, f"tune_n{int(-a.noise)}")
    os.makedirs(out, exist_ok=True)
    fh = open(os.path.join(out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    exs = excerpts(a.excerpts)
    R = 10 ** (a.noise / 10)
    keys = keys_of(exs)
    models, damp = load_bank(a, keys)
    keys = [k for k in keys if k in models]
    rng = np.random.default_rng(a.seed)
    hidden = {k: float(rng.choice([-1.0, 1.0]) * a.cents) for k in keys}
    ys = [e["x"] + np.random.default_rng([7, e["i"]]).normal(0, np.sqrt(R), len(e["x"])) for e in exs]
    n_notes = {k: sum(int(np.sum((e["notes"][:, 0] == k) & (e["notes"][:, 1] >= e["t0"]) & (e["notes"][:, 1] < e["t0"] + len(e["x"]) / SR))) for e in exs)
               for k in keys}
    log(f"tune: {len(exs)} excerpts {a.excerpts}, {len(keys)} keys; every key's bank scaled by +-{a.cents:g} cents (hidden sign); "
        f"recovered by the band-wise likelihood's gradient, floors {a.stages}")
    x = np.array([hidden[k] for k in keys])                        # the model's error in cents; the truth is 0

    def fg(x, bw):
        fs = {k: 2 ** (c / 1200) for k, c in zip(keys, x)}

        def one(i):
            e = exs[i]
            bank, info = gm.assemble(ys[i], R, e["t0"], e["notes"], e["ends"], models, damp, bw, ftol=a.ftol, f_scale=fs)
            ev = bank.run(ys[i])
            skip = int(0.3 * SR)                                     # the whole stretch counts, context included
            L, de, cnt = grown.band_loss(ev[skip:], R)
            de = np.concatenate([np.zeros(skip), de])
            gfr, _, _ = bank.grad(ys[i], de)
            g = np.zeros(len(keys))
            mk = info["mode_key"]
            for j, k in enumerate(keys):
                sel = mk == k
                if sel.any():
                    g[j] = np.sum(gfr[sel] * bank.f[sel]) * np.log(2) / 1200       # d/d cents
            return L, g, cnt

        r = grown.pmap(one, list(range(len(exs))))
        tot = sum(v[2] for v in r) * np.log(2)
        return sum(v[0] for v in r) / tot, sum(v[1] for v in r) / tot

    hist = []
    for bw in a.stages:
        step = np.full(len(x), a.cents * 0.3 * min(1.0, bw / 10.0) + 0.05)
        t0 = time.perf_counter()
        L, g = fg(x, bw)
        L0 = L
        gp = np.zeros_like(g)
        best = (L, x.copy())
        for it in range(a.maxiter):
            sgn = g * gp
            step = np.where(sgn > 0, np.minimum(step * 1.3, 3.0 * a.cents), np.where(sgn < 0, np.maximum(step * 0.5, 1e-3), step))
            ge = np.where(sgn < 0, 0.0, g)
            x = x - np.sign(ge) * step
            gp = ge
            L, g = fg(x, bw)
            if L < best[0]:
                best = (L, x.copy())
        x = best[1]
        err = np.abs(x)
        log(f"   floor {bw:5.1f} Hz: loss {L0:.4f} -> {best[0]:.4f} bits; |error| median {np.median(err):.3f} cents, p90 {np.percentile(err, 90):.3f}, "
            f"max {err.max():.3f}  [{time.perf_counter() - t0:.0f} s]")
        hist.append({"bw": bw, "x": x.tolist(), "loss": best[0]})
    log("   per key: notes struck in the excerpts, hidden start, error left (cents)")
    for k, c in sorted(zip(keys, x), key=lambda t: -abs(t[1])):
        log(f"      key {k}: {n_notes[k]:3d} notes, start {hidden[k]:+.1f}, left {c:+.3f}")
    json.dump({"keys": keys, "hidden": hidden, "notes": n_notes, "hist": hist}, open(os.path.join(out, "results.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bank", "music", "tune"])
    ap.add_argument("--excerpts", type=int, nargs="*", default=[2, 5, 10, 11, 0])
    ap.add_argument("--keys", type=int, nargs="*", default=None)
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--fmax", type=float, default=10000.0)
    ap.add_argument("--max_modes", type=int, default=8)
    ap.add_argument("--dur", type=float, default=3.0, help="bank: seconds of each strike the bank is grown on")
    ap.add_argument("--tag", default="", help="bank folder: bank<tag>_n<noise>")
    ap.add_argument("--floors", type=float, nargs="*", default=[0.3, 1.0, 3.0])
    ap.add_argument("--ftol", type=float, default=3.0)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--cents", type=float, default=3.0)
    ap.add_argument("--stages", type=float, nargs="*", default=[10.0, 3.0, 1.0])
    ap.add_argument("--maxiter", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/grown/step3")
    a = ap.parse_args()
    {"bank": cmd_bank, "music": cmd_music, "tune": cmd_tune}[a.cmd](a)

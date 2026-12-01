"""Grown synth: what does a modal bank add over a backward linear predictor? (docs/grown_synth.md 11). CPU only.

    python scripts/grown_lp.py --source maestro                  # the plain bank, MAESTRO whitened
    python scripts/grown_lp.py --source pianoteq --bank grown    # Pianoteq's music through the grown banks

A network on the innovation has at least a short-term linear predictor's reach, so the bank's worth is what it
removes that such a predictor does not. Per excerpt (4 s of context + 8 s), teacher forced, in bits over the floor
by facet: the signal y; the bank's innovation e; and each of them through the backward-adaptive linear predictor of
``pianonn.armodel.backward_lp`` (exponentially weighted least squares over the past, refitted every 120 samples) at
orders 32 / 256 / 1024 with memories 0.05 / 0.2 / 0.5 s. The high orders are a reference for how much is linearly
predictable from the past at all, with parameters that follow the audio (which a bank's must not).
"""
import argparse
import json
import os
import pickle
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # threaded BLAS is ~500 times slower on these small solves
    os.environ.setdefault(_v, "1")
import numpy as np
import soundfile as sf
from scipy.signal import lfilter

from pianonn import grown, grown_music as gm
from pianonn.armodel import backward_lp
from pianonn.bench import FACETS
from pianonn.music_analysis import key_partials

import grown_step3 as s3
import grown_step4 as s4

SR = grown.SR
LPS = [(32, 0.05, 0.999), (256, 0.2, 0.9999), (1024, 0.5, 0.9999)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="maestro", choices=["maestro", "pianoteq"])
    ap.add_argument("--bank", default="plain", choices=["plain", "grown"])
    ap.add_argument("--excerpts", type=int, nargs="*", default=None)
    ap.add_argument("--orders", type=int, nargs="*", default=[32, 256, 1024])
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--fmax", type=float, default=8000.0)
    ap.add_argument("--bw", type=float, default=1.0)
    ap.add_argument("--ftol", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="runs/grown/step4")
    ap.add_argument("--bank_dir", default="runs/grown/step3")
    a = ap.parse_args()
    which = a.excerpts if a.excerpts is not None else (list(range(12)) if a.bank == "plain" else [2, 5, 10, 11, 0])
    os.makedirs(a.out, exist_ok=True)
    tag = f"lp_{a.source}_{a.bank}"
    fh = open(os.path.join(a.out, tag + ".txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    root, mined_path = s4.SOURCES[a.source]
    exs = s3.excerpts(which, root=root)
    idx = {r["id"]: r for r in json.load(open(os.path.join(root, "index.json")))}
    damp = {k: s3.damper_rate(k) for k in range(21, 109)}
    P = key_partials(json.load(open(mined_path)), fmax=a.fmax)
    lps = [l for l in LPS if l[0] in a.orders]
    log(f"{a.source}, {a.bank} bank at floor {a.bw:g} Hz; backward linear predictors (order, memory s, gamma): {lps}")

    def one(e):
        t0 = time.perf_counter()
        x = e["x"]
        if a.source == "maestro":
            first = float(e["notes"][:, 1].min())
            r = idx[e["id"]]
            nz = sf.read(os.path.join(root, r["audio"]), start=int(0.1 * SR), frames=max(int((first - 0.2) * SR), 0), dtype="float64", always_2d=True)[0][:, 0]
            if len(nz) < int(0.4 * SR):
                return e["i"], None
            A = s4.whitener(nz)
            y = lfilter(A, [1.0], x)
            R = float(np.var(lfilter(A, [1.0], nz)[32:]))
        else:
            R = 10 ** (a.noise / 10)
            y = x + np.random.default_rng([7, e["i"]]).normal(0, np.sqrt(R), len(x))
        keys = s3.keys_of([e])
        if a.bank == "plain":
            models = s4.plain_models(keys, P, float(np.mean(y[e["pre"]:] ** 2)), 12.0, 24.0)
            dm = damp
        else:
            ns = argparse.Namespace(out=a.bank_dir, noise=a.noise)
            models, dm = s3.load_bank(ns, keys)
        bank, info = gm.assemble(y, R, e["t0"], e["notes"], e["ends"], models, dm, a.bw, ftol=a.ftol)
        ev = bank.run(y)
        ones = np.full(len(y), R)
        out = {"R": R, "modes": int(bank.K), "floor_hz": float(np.median(info["floor_hz"]))}

        def read(sig):
            ft = s3.facet_table(sig, y, ones, R, e["lab"], e["pre"])
            b = grown.band_loss(sig[e["pre"]:], R, want_grad=False)
            return {"facets": {k: v["innov_bits"] for k, v in ft.items()}, "band": b[0] / b[2] / np.log(2)}

        out["y"] = read(y)
        out["y"]["facets_signal"] = {k: v["signal_bits"] for k, v in s3.facet_table(y, y, ones, R, e["lab"], e["pre"]).items()}
        out["e"] = read(ev)
        for order, tau, gam in lps:
            for name, sig in (("y", y), ("e", ev)):
                pred, _, _ = backward_lp(sig, order=order, tau=tau, gamma=gam, hop=120, sr=SR)
                out[f"{name}_lp{order}"] = read(sig - pred)
        out["seconds"] = time.perf_counter() - t0
        return e["i"], out

    res = {}
    for i, out in grown.pmap(one, exs, workers=a.workers):
        if out is None:
            log(f"   excerpt {i}: skipped (no noise before the first note)")
            continue
        res[i] = out
        cols = ["y", "e"] + [f"{n}_lp{o}" for o, _, _ in lps for n in ("y", "e")]
        log(f"   excerpt {i} ({out['modes']} modes, floor in effect {out['floor_hz']:.2f} Hz, {out['seconds']:.0f} s): all, white bits over the floor: "
            + "  ".join(f"{c} {out[c]['facets']['all']:.2f}" for c in cols) + " | band-wise: " + "  ".join(f"{c} {out[c]['band']:.2f}" for c in cols))
    pickle.dump(res, open(os.path.join(a.out, tag + ".pkl"), "wb"))
    cols = ["y", "e"] + [f"{n}_lp{o}" for o, _, _ in lps for n in ("y", "e")]
    log(f"medians over {len(res)} excerpts, white bits over the floor (y: the signal; e: the bank's innovation; _lpN: through the backward predictor of order N)")
    for fn in list(FACETS) + ["all"]:
        rows = [r for r in res.values() if fn in r["y"]["facets"]]
        if rows:
            log(f"   {fn:22s} (n {len(rows):2d}): " + "  ".join(f"{c} {np.median([r[c]['facets'][fn] for r in rows]):.2f}" for c in cols))
    log(f"   {'band-wise':22s} (n {len(res):2d}): " + "  ".join(f"{c} {np.median([r[c]['band'] for r in res.values()]):.2f}" for c in cols))


if __name__ == "__main__":
    main()

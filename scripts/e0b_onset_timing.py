"""E0b (docs/likelihood.md): how the training note-ons must be retimed for a strictly causal player, and the lag M.

On isolated MAESTRO notes (no other note-on 120 ms before to 40 ms after) whose band background is >= 20 dB under
the note's peak, the "first rise" (pianonn/onset_timing.py: causal band, trailing 1 ms power, >= 3 dB over the
background for 3 ms) is measured re the MIDI note-on. Then:

- the law: a median regression of the first rise on pitch and velocity, fitted on half the pieces;
- M: on the other half, the margin under the law that leaves 10 / 5 / 1 % of the notes with sound before the retimed
  note-on (retimed = MIDI + law - M). M is the lag the player would learn;
- checks: the false-alarm rate (the same test in a window with no note: 250-70 ms before isolated notes) and the
  sensitivity (a noise burst 15 dB under the peak injected 5 ms before the measured rise must move it there);
- context: N0 (the detector behind losses.ONSET_DELAY_MS) re the first rise, and the share of all notes the
  measure covers (a per-note retiming from the audio would need it on every note).

    .venv/Scripts/python.exe scripts/e0b_onset_timing.py --years 2018 --out runs/likelihood/e0b_onset
"""

import argparse
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pianonn.losses import ONSET_DELAY_MS
from pianonn.onset_timing import design, f0_of, first_rise, isolated, margin_for_share, quantile_fit

ROOT = "data/maestro24k"
SR = 24000
BEFORE, AFTER, NULL_BEFORE = 0.120, 0.040, 0.320
MIN_SNR_DB = 20.0


def old_law(p, v):
    a, b, c = ONSET_DELAY_MS
    return (a + b * (p - 60) + c * (v - 64)) / 1e3


def piece_notes(piece):
    import soundfile as sf

    from pianonn.measures import onset as n0_onset

    with np.load(os.path.join(ROOT, piece["midi"])) as z:
        notes = z["notes"]
    on = notes[:, 1]
    order = np.argsort(on, kind="stable")
    notes, on = notes[order], on[order]
    x, sr = sf.read(os.path.join(ROOT, piece["audio"]), dtype="float32", always_2d=True)
    assert sr == SR
    x = x.T.astype(np.float64)
    rng = np.random.default_rng(zlib.crc32(piece["id"].encode()))
    out = []
    n_all = len(notes)
    for i in range(n_all):
        t = on[i]
        if t < 0.5 or t > x.shape[1] / SR - 0.2 or not isolated(on, i, BEFORE, AFTER):
            continue
        p, v = int(notes[i, 0]), float(notes[i, 3])
        f0 = f0_of(p)
        i0 = int(round(t * SR))
        a = i0 - int(0.45 * SR)
        if a < 0:
            continue
        seg = x[:, a:i0 + int(0.1 * SR)]
        t0 = i0 - a
        rise, bg, pk = first_rise(seg, SR, t0, f0)
        snr = 10 * np.log10(pk / max(bg, 1e-30)) if np.isfinite(pk) else float("nan")
        rec = {"piece": piece["id"], "pitch": p, "vel": v, "t": float(t), "rise": rise, "snr": float(snr)}
        # N0 on the mono mix, searched around the old law's time
        try:
            rec["n0"] = n0_onset(seg.mean(0), SR, t0 / SR + old_law(p, v), f0) - t0 / SR
        except Exception:
            rec["n0"] = float("nan")
        # false alarms: the same test 150 ms earlier, where no note-on lies in [-320, +40] ms
        if isolated(on, i, NULL_BEFORE, AFTER):
            r0, b0, _ = first_rise(seg, SR, t0 - int(0.15 * SR), f0)
            rec["null"] = r0
        # sensitivity: a burst 15 dB under the peak, 5 ms before the measured rise, must move the rise there
        if np.isfinite(rise) and snr >= MIN_SNR_DB and rng.random() < 0.25:
            j0 = t0 + int(round((rise - 0.005) * SR))
            s2 = seg.copy()
            amp = np.sqrt(pk) * 10 ** (-15 / 20)
            s2[:, j0:j0 + int(0.004 * SR)] += amp * rng.standard_normal((2, int(0.004 * SR)))
            r2, _, _ = first_rise(s2, SR, t0, f0)
            rec["sens"] = r2 - (rise - 0.005)
        out.append(rec)
    return out, n_all


def summarise(recs, n_all, out):
    R = {k: np.array([r.get(k, np.nan) for r in recs], float) for k in ("pitch", "vel", "rise", "snr", "n0", "null", "sens")}
    pieces = sorted({r["piece"] for r in recs})
    half = {p: i % 2 for i, p in enumerate(pieces)}
    h = np.array([half[r["piece"]] for r in recs])
    clean = (R["snr"] >= MIN_SNR_DB) & np.isfinite(R["rise"])
    s = {"pieces": len(pieces), "notes_all": int(n_all), "isolated": len(recs),
         "isolated_clean": int(clean.sum()),
         "isolated_rise_nan": float(np.mean(~np.isfinite(R["rise"]))),
         "share_of_all_notes_measured": float(clean.sum() / max(1, n_all))}
    nul = R["null"][np.isfinite(R["null"]) | ~np.isnan(R["null"])]
    null_mask = np.array(["null" in r for r in recs])
    s["null_n"] = int(null_mask.sum())
    s["null_false_alarm"] = float(np.mean(np.isfinite(R["null"][null_mask]))) if null_mask.any() else float("nan")
    sens = R["sens"][np.isfinite(R["sens"])]
    s["sens_n"] = int(np.sum(np.array(["sens" in r for r in recs])))
    s["sens_within_0p5ms"] = float(np.mean(np.abs(R["sens"][np.array(["sens" in r for r in recs])]) <= 0.0005)) if s["sens_n"] else float("nan")
    s["sens_median_err_ms"] = float(np.median(sens) * 1e3) if len(sens) else float("nan")
    # the law on half 0, M on half 1 (and the reverse, for the spread of the estimate)
    laws, Ms = [], []
    for fit_h in (0, 1):
        f, e = clean & (h == fit_h), clean & (h != fit_h)
        beta = quantile_fit(design(R["pitch"][f], R["vel"][f]), R["rise"][f])
        resid_early = design(R["pitch"][e], R["vel"][e]) @ beta - R["rise"][e]
        laws.append([float(b * 1e3) for b in beta])
        Ms.append({f"M_{int(q * 100)}pct_ms": margin_for_share(resid_early, q) * 1e3 for q in (0.10, 0.05, 0.01)})
        Ms[-1]["n_eval"] = int(e.sum())
        Ms[-1]["resid_iqr_ms"] = [float(np.quantile(-resid_early, 0.25) * 1e3), float(np.quantile(-resid_early, 0.75) * 1e3)]
    s["law_ms(a,b_pitch,c_vel)"] = laws
    s["M_heldout"] = Ms
    # per bin, with the law fitted on all clean notes
    beta = quantile_fit(design(R["pitch"][clean], R["vel"][clean]), R["rise"][clean])
    s["law_all_ms"] = [float(b * 1e3) for b in beta]
    res = R["rise"] - design(R["pitch"], R["vel"]) @ beta
    bins = []
    for lo, hi in ((21, 36), (36, 48), (48, 60), (60, 72), (72, 84), (84, 96), (96, 109)):
        m = clean & (R["pitch"] >= lo) & (R["pitch"] < hi)
        bins.append({"pitch": f"{lo}-{hi - 1}", "n": int(m.sum()),
                     "median_rise_ms": float(np.median(R["rise"][m]) * 1e3) if m.any() else None,
                     "resid_q05_ms": float(np.quantile(res[m], 0.05) * 1e3) if m.sum() > 20 else None,
                     "resid_q95_ms": float(np.quantile(res[m], 0.95) * 1e3) if m.sum() > 20 else None})
    s["by_pitch"] = bins
    vb = []
    for lo, hi in ((1, 40), (40, 60), (60, 80), (80, 100), (100, 128)):
        m = clean & (R["vel"] >= lo) & (R["vel"] < hi)
        vb.append({"vel": f"{lo}-{hi - 1}", "n": int(m.sum()),
                   "median_rise_ms": float(np.median(R["rise"][m]) * 1e3) if m.any() else None,
                   "resid_q05_ms": float(np.quantile(res[m], 0.05) * 1e3) if m.sum() > 20 else None})
    s["by_velocity"] = vb
    d = (R["n0"] - R["rise"])[clean & np.isfinite(R["n0"])]
    s["n0_minus_rise_ms"] = {"n": int(len(d)), "q05": float(np.quantile(d, 0.05) * 1e3), "median": float(np.median(d) * 1e3),
                             "q95": float(np.quantile(d, 0.95) * 1e3)} if len(d) else None
    oldres = R["rise"][clean] - old_law(R["pitch"][clean], R["vel"][clean])
    s["rise_minus_old_law_ms"] = {"median": float(np.median(oldres) * 1e3), "q05": float(np.quantile(oldres, 0.05) * 1e3)}
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2018])
    ap.add_argument("--out", default="runs/likelihood/e0b_onset")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-pieces", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pieces = [p for p in json.load(open(os.path.join(ROOT, "index.json"))) if p["year"] in a.years]
    if a.max_pieces:
        pieces = pieces[:a.max_pieces]
    recs, n_all = [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (r, n) in enumerate(ex.map(piece_notes, pieces)):
            recs += r
            n_all += n
            if k % 10 == 0:
                print(f"{k + 1}/{len(pieces)} pieces, {len(recs)} isolated notes", flush=True)
    with open(os.path.join(a.out, "notes.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    summarise(recs, n_all, a.out)

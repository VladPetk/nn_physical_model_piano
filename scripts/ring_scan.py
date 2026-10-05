"""docs/physics_revamp.md 15.12. Ring-up scan: the partials' and the between bins' level profile over the first 160 ms (1.6-6.4 kHz, C4 and up,
isolated strikes), recording vs model variants, loud (>= 70) and soft (< 55) strikes; rms difference over 0-100 ms."""
import sys, json, os; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np, torch
from pianonn import measures as M
from pianonn.render import load_variant
from pianonn.config import year_to_condition
from error_predict import SR
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.6)
CK = "runs/physics_revamp/round2/train/best.pt"; TB = "runs/physics_revamp/fine/table_centred.pt"
RINGS = sys.argv[1:] or ["0/0/0/0/32/6/16/16/6", "0/0/0/0/32/6/8/8/6", "0/0/0/0/32/6/4/4/3", "0/0/0/0/32/6/8/8/3", "0/0/0/0/32/6/0/0/0"]
pieces = [p for p in json.load(open("data/maestro24k/index.json")) if p["year"] == 2018 and p["split"] != "train"]
rng = np.random.default_rng(0); ev = []
for p in rng.permutation(pieces):
    z = np.load(os.path.join("data/maestro24k", p["midi"])); nt = z["notes"]; on = np.sort(nt[:, 1])
    for pitch, t, off, v in nt:
        if (v >= 70 or v < 55) and pitch >= 60 and 3 < t < p["duration"] - 1:
            if np.sum(np.abs(on - t) < 0.15) == 1 and not np.any((on > t) & (on < t + 0.25)):
                ev.append({"piece": p["id"], "onset": float(t), "pitch": int(pitch), "vel": float(v)})
    if len(ev) > 600: break
ev = ev[:600]
loud = np.array([e["vel"] >= 70 for e in ev])
print(len(ev), "events,", loud.sum(), "loud")
N = 384; w = np.hanning(N); f = np.fft.rfftfreq(N, 1 / SR); df = f[1]
band = (f >= 1600) & (f < 6400)
starts = 0.1 - N / 2 / SR + np.arange(0, 0.16, 0.004)
t = (starts + N / 2 / SR - 0.1) * 1000
ref = (t >= 100) & (t < 150)
def profiles(xs, freqs):
    out = {"part": [], "betw": []}
    for e, x in zip(ev, xs):
        fk = freqs[e["pitch"] - 21]; part = np.zeros(len(f), bool)
        for y in fk[(fk > 1400) & (fk < 6600)]:
            part |= np.abs(f - y) <= 1.5 * df
        S = np.stack([(np.abs(np.fft.rfft(x[int(round(s * SR)):int(round(s * SR)) + N] * w[:, None], axis=0)) ** 2).sum(1) for s in starts])
        for k, m in (("part", band & part), ("betw", band & ~part)):
            lv = 10 * np.log10(S[:, m].sum(1) + 1e-20); out[k].append(lv - lv[ref].mean())
    return {k: np.array(v) for k, v in out.items()}
rec = None
early = (t >= 0) & (t < 100)
for ring in RINGS:
    lab, model, _ = load_variant(f"m={CK}:physics:body_ring_ms={ring},table={TB}", device=dev)
    model.strike_on = False
    freqs = M.partial_table(model, year_to_condition(2018), dev)
    c = M.render_clips("data/maestro24k", ev, [(lab, model, False)], model.cfg, dev, pre=0.1, post=0.3, batch=8)
    if rec is None:
        rec = profiles(c["recording"], freqs)
        for g, sel in (("loud", loud), ("soft", ~loud)):
            print(f"recording {g} partials: " + " ".join(f"{x:+.1f}" for x in np.median(rec["part"][sel], 0)[:20:2]))
    mp = profiles(c[lab], freqs)
    cells = []
    for g, sel in (("loud", loud), ("soft", ~loud)):
        for k in ("part", "betw"):
            d = np.median(mp[k][sel], 0) - np.median(rec[k][sel], 0)
            cells.append(f"{g} {k} {np.sqrt(np.mean(d[early] ** 2)):.2f}")
    print(f"ring {ring}: rms difference of the median profiles over 0-100 ms (dB): " + ", ".join(cells))
    print(f"   loud partials: " + " ".join(f"{x:+.1f}" for x in np.median(mp["part"][loud], 0)[:20:2]))
    del model; torch.cuda.empty_cache()

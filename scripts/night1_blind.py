"""The night's blind set (docs/night_spec.md 7; built 2026-12-07), on the CPU or the GPU once the night is done.

    .venv/Scripts/python.exe scripts/night1_blind.py set [--run runs/player/night1] [--out samples/night1]

- Four 20 s passages of the held-out pieces, picked from the MIDI alone (windows every 5 s from 15 s on, in the
  seven held-out pieces): the sparse one (fewest notes per s, at least one), the dense one (most), the loud one (the
  highest mean velocity), the pedalled one (the most time with CC64 >= 64), each from a piece not taken before where
  one is left (decision). Each as the recording, today's player (rung G's: scripts/stage2_reads.py player_x, its
  attack part in), the new player in form A and form B (scripts/night1_player.py: the tables, the lag, the context,
  the ring, the start).
- On the dense passage and the one with the most strikes from key 76 up, form A from step 3b's 100 min under each
  kappa (tables_k51.npy and tables_pass100.npy, when they exist): four more files.
- Two 20 s stretches of samples/demo.mid as the three players (no recording).
- Rendered from 10 s before the passage (the warm-up); one gain per passage, its loudest file's peak at -1 dBFS; the
  recording's floor (the quietest 1 s of its piece, its spectrum) under every player of a passage of the recording;
  16-bit WAV, letters shuffled per passage with the order rotated across passages; key.txt.
- Checked before it goes out: each file's level by octave band against the recording's, and on the strikes' first
  100 ms; a band of a player more than 3 dB over the recording is logged as a flag.
- The reading of change: the new player's level (form A) less today's, by band, and the same with the ring off.
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

import night1_player as NP
from night1_player import st2, sc, sg, r1, L, R, SR, F64

BANDS = (0, 125, 250, 500, 1000, 2000, 4000, 8000, 12000)


def logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, "a", encoding="utf-8")

    def log(s=""):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


def held_ids():
    import night1 as N1
    _, held, dur = N1.pieces()
    return held, dur


def pick_passages(held, dur, n=20.0):
    rows = []
    for pid in held:
        z, _ = L.load_maestro(pid)
        nt = z["notes"]
        T = dur[pid]
        for t0 in np.arange(15.0, T - n - 1, 5.0):
            m = (nt[:, 1] >= t0) & (nt[:, 1] < t0 + n)
            if m.sum() < n:
                continue
            tt = np.linspace(t0, t0 + n, 200)
            ped = float(np.mean(sc.step_value(z.get("sustain_t", np.zeros(0)), z.get("sustain_v", np.zeros(0)), tt) >= 64))
            rows.append({"pid": pid, "t0": float(t0), "nps": m.sum() / n, "vel": float(nt[m, 3].mean()), "ped": ped,
                         "top": int(np.sum(m & (nt[:, 0] >= 76)))})
    out, used = [], set()
    for name, key in (("sparse", lambda r: r["nps"]), ("dense", lambda r: -r["nps"]), ("loud", lambda r: -r["vel"]), ("pedalled", lambda r: -r["ped"])):
        cand = sorted(rows, key=key)
        pick = next((r for r in cand if r["pid"] not in used), cand[0])
        used.add(pick["pid"])
        out.append((name, pick))
    top = max(rows, key=lambda r: r["top"])
    return out, top


def floor_noise(y, n, rng):
    """The recording's floor: the quietest 1 s of the piece (hop 0.1 s), its spectrum per channel, as noise of n samples."""
    m, hop = int(SR), int(0.1 * SR)
    e = np.array([np.sum(y[:, i:i + m] ** 2) for i in range(0, y.shape[1] - m, hop)])
    i = int(np.argmin(e)) * hop
    x = y[:, i:i + m].astype(np.float64)
    nf = 2048
    win = np.hanning(nf)
    fr = [x[:, j:j + nf] * win for j in range(0, m - nf, nf // 4)]
    psd = np.mean([np.abs(np.fft.rfft(f_, axis=-1)) ** 2 for f_ in fr], axis=0) / (win ** 2).sum()
    f = np.fft.rfftfreq(n, 1 / SR)
    fp = np.fft.rfftfreq(nf, 1 / SR)
    out = np.zeros((2, n))
    for c in range(2):
        out[c] = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * np.sqrt(np.interp(f, fp, psd[c])), n)
    return out


def band_levels(x):
    X = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    f = np.fft.rfftfreq(x.shape[-1], 1 / SR)
    return np.array([10 * np.log10(X[:, (f >= lo) & (f < hi)].sum() + 1e-30) for lo, hi in zip(BANDS[:-1], BANDS[1:])])


def strike_mask(notes, lead, n):
    m = np.zeros(n, bool)
    for on in notes[:, 1]:
        a = int((on - lead) * SR)
        if 0 <= a < n:
            m[a:a + int(0.1 * SR)] = True
    return m


class Ctx:
    def __init__(self, a, dev, log):
        self.a, self.dev, self.log = a, dev, log
        sc.ATT_TABLES = "runs/grown/modal/rise1ms"
        sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
        self.models, self.damp = r1.load_bank()
        self.th = NP.load_theta(dev, self.models, self.damp)
        self.state = torch.load(os.path.join(a.run, "state.pt"), weights_only=False)
        self.table, self.g, _ = NP.ring_from_state(os.path.join(a.run, "state.pt"), self.th, dev)
        self.tabs = NP.Tables(os.path.join(a.run, a.tables))
        sp = os.path.join(a.run, a.start)
        self.start = NP.Start(sp) if os.path.exists(sp) else None
        if self.start is None:
            log(f"   no start file {sp}: the players without the start")

    def render(self, src, lead, n, form, tabs=None, ring=True, start=True):
        tabs = tabs or self.tabs
        if form == "G":
            x = R.player_x(self.th, src, self.models, self.dev)
        else:
            x, _ = NP.render(self.th, src, self.models, self.dev, form, tabs, (self.table, self.g) if ring else None)
        y = R.through_path(self.th.h, torch.ones(2, dtype=F64), x, src.T_data)
        if form != "G" and start and self.start is not None:
            notes = np.asarray(src.notes, float)
            y = self.start.add(y, notes, [tabs.lag_ms(k, v) for k, v in zip(notes[:, 0], notes[:, 3])])
        i0 = int(lead * SR)
        return y[:, i0:i0 + n]


def write_set(ctx, name, files, rec, outdir, rot, rng, log, notes=None, lead=0.0):
    """files: {label: [2, n]}; rec: the recording or None. One gain; letters rotated; the check by band."""
    import soundfile as sf
    labels = list(files)
    order = labels[rot % len(labels):] + labels[:rot % len(labels)]
    peak = max(np.abs(v).max() for v in files.values())
    gain = 10 ** (-1 / 20) / max(peak, 1e-12)
    key = []
    for i, lab in enumerate(order):
        letter = "ABCDEFGH"[i]
        sf.write(os.path.join(outdir, f"{name}_{letter}.wav"), np.clip(files[lab].T * gain, -1, 1).astype(np.float32), SR, subtype="PCM_16")
        key.append(f"{name}_{letter}: {lab}")
    if rec is not None:
        Br = band_levels(rec)
        n = rec.shape[1]
        sm = strike_mask(notes, lead, n) if notes is not None else np.ones(n, bool)
        Bs = band_levels(rec[:, sm])
        for lab in labels:
            if lab == "the recording":
                continue
            d = band_levels(files[lab]) - Br
            ds = band_levels(files[lab][:, sm]) - Bs
            flag = [f"{BANDS[j]}-{BANDS[j + 1]} Hz" for j in range(len(d)) if d[j] > 3 or ds[j] > 3]
            log(f"      {name} {lab}: level by octave band less the recording's (dB) " + " ".join(f"{v:+.1f}" for v in d) +
                f"; on the strikes' first 100 ms " + " ".join(f"{v:+.1f}" for v in ds) + (f"; FLAG over the recording by 3 dB: {', '.join(flag)}" if flag else ""))
    return key, gain


def cmd_set(a):
    dev = torch.device(a.dev)
    log = logger(os.path.join(a.run, "blind_log.txt"))
    os.makedirs(a.out, exist_ok=True)
    ctx = Ctx(a, dev, log)
    rng = np.random.default_rng(7)
    held, dur = held_ids()
    pas, top = pick_passages(held, dur)
    log(f"== the blind set ({time.strftime('%Y-%m-%d %H:%M')}) -> {a.out}; tables {a.tables}, start {a.start} ==")
    keys, n = [], int(20 * SR)
    change = {"ring on": [], "ring off": []}
    for rot, (name, p) in enumerate(pas):
        src, lead = NP.passage_source(p["pid"], p["t0"], 20.0)
        ctx.th.pitch = torch.as_tensor(ctx.state["pitch"].get(p["pid"], {}).get("pitch", 0.0), dtype=F64, device=dev)
        rec = src.y[:, int(lead * SR):int(lead * SR) + n].astype(np.float64)
        z, yfull = L.load_maestro(p["pid"])
        fl = floor_noise(yfull, n, rng)
        files = {"the recording": rec}
        for form in ("G", "A", "B"):
            files[{"G": "today's player (rung G's)", "A": "the new player, form A", "B": "the new player, form B"}[form]] = ctx.render(src, lead, n, form) + fl
        A_off = ctx.render(src, lead, n, "A", ring=False) + fl
        dG = band_levels(files["the new player, form A"]) - band_levels(files["today's player (rung G's)"])
        dG0 = band_levels(A_off) - band_levels(files["today's player (rung G's)"])
        change["ring on"].append(dG); change["ring off"].append(dG0)
        extra = []
        if name == "dense" or (p["pid"] == top["pid"] and abs(p["t0"] - top["t0"]) < 1):
            extra.append(p)
        log(f"   {name}: {p['pid'][-26:]} at {p['t0']:.0f}-{p['t0'] + 20:.0f} s ({p['nps']:.1f} notes/s, mean velocity {p['vel']:.0f}, "
            f"pedal down {100 * p['ped']:.0f} %, {p['top']} strikes from key 76 up)")
        k_, g_ = write_set(ctx, f"p{rot + 1}_{name}", files, rec, a.out, rot, rng, log, src.notes, lead)
        keys += [f"p{rot + 1}_{name}: {p['pid']} {p['t0']:.1f}-{p['t0'] + 20:.1f} s; one gain {20 * np.log10(g_):+.1f} dB; the recording's floor under the players"] + k_
    # the 3b pair (N7)
    for tname in ("tables_k51.npy", "tables_pass100.npy"):
        if not os.path.exists(os.path.join(a.run, tname)):
            log(f"   {tname} missing: the step 3b pair is left out")
            break
    else:
        TK, TP = NP.Tables(os.path.join(a.run, "tables_k51.npy")), NP.Tables(os.path.join(a.run, "tables_pass100.npy"))
        dense = next(p for nm, p in pas if nm == "dense")
        for j, p in enumerate((dense, top)):
            src, lead = NP.passage_source(p["pid"], p["t0"], 20.0)
            ctx.th.pitch = torch.as_tensor(ctx.state["pitch"].get(p["pid"], {}).get("pitch", 0.0), dtype=F64, device=dev)
            rec = src.y[:, int(lead * SR):int(lead * SR) + n].astype(np.float64)
            z, yfull = L.load_maestro(p["pid"])
            fl = floor_noise(yfull, n, rng)
            files = {"the recording": rec, "form A from 100 min at log kappa -5.1": ctx.render(src, lead, n, "A", TK) + fl,
                     "form A from the same 100 min at rung G's kappa": ctx.render(src, lead, n, "A", TP) + fl}
            k_, g_ = write_set(ctx, f"k{j + 1}", files, rec, a.out, j, rng, log, src.notes, lead)
            keys += [f"k{j + 1}: {p['pid']} {p['t0']:.1f}-{p['t0'] + 20:.1f} s (the kappa pair); one gain {20 * np.log10(g_):+.1f} dB"] + k_
    # samples/demo.mid
    from pianonn.data import load_midi
    notes, ped = load_midi("samples/demo.mid")
    Tm = float(notes[:, 2].max()) + 3
    for j, t0 in enumerate((15.0, max(15.0, Tm / 2))):
        a0 = t0 - 10.0
        nn = notes[(notes[:, 1] >= a0) & (notes[:, 1] < t0 + 20)].copy()
        nn[:, 1:3] -= a0
        zz = sg.shift_z({k: np.asarray(v) for k, v in ped.items()}, a0)
        src = sg.Source("demo", np.zeros((2, int(30 * SR)), np.float32), nn, zz)
        ctx.th.pitch = torch.zeros((), dtype=F64, device=dev)
        files = {lab: ctx.render(src, 10.0, n, f) for lab, f in (("today's player (rung G's)", "G"), ("the new player, form A", "A"), ("the new player, form B", "B"))}
        k_, g_ = write_set(ctx, f"demo{j + 1}", files, None, a.out, j, rng, log)
        keys += [f"demo{j + 1}: samples/demo.mid {t0:.1f}-{t0 + 20:.1f} s (no recording); one gain {20 * np.log10(g_):+.1f} dB"] + k_
    with open(os.path.join(a.out, "key.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(keys) + "\n")
    for lab, v in change.items():
        log(f"   the reading of change ({lab}): form A less today's player by octave band (dB), mean over the four passages: " +
            " ".join(f"{x:+.1f}" for x in np.mean(v, 0)))
    log(f"   written {a.out} (key.txt)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--run", default="runs/player/night1")
    ap.add_argument("--out", default="samples/night1")
    ap.add_argument("--tables", default="tables.npy")
    ap.add_argument("--start", default="start_store_k51.npy")
    ap.add_argument("--dev", default="cpu")
    a = ap.parse_args()
    {"set": cmd_set}[a.cmd](a)


if __name__ == "__main__":
    main()

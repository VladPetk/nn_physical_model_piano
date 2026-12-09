"""The blind listening set of the stretch-ahead training: per passage the recording and the players from the MIDI alone
(at the MIDI's times) under rung G's numbers (the table's takes: the scaffold's player), under rung H's fit (the
training's start) and under the trained fit; shuffled letters balanced over the passages, one common gain per passage,
the recording's own floor under the players; then the files as written are read back by band.

    python scripts/shoot_listen.py --fit runs/shoot/train1/best.pt --out samples/shoot1
"""
import argparse, gc, os, sys
import numpy as np, torch
import soundfile as sf
sys.path.insert(0, "scripts")
import shoot as S
from shoot import SH, L, sg, sc, st2, R, SR, F64, NM
from pianonn import stage2_rows as rw
from pianonn.bench import effective_ends
import stage2_rung1 as r1

EDGES = (0, 250, 500, 1000, 2000, 3000, 4000, 6000, 12000)


def floor_like(y, n, rng):
    """Stationary noise [2, n] with the spectrum of the recording's quietest second (the piece's own floor)."""
    fr = SR // 4
    e = np.array([(y[:, i:i + fr] ** 2).mean() for i in range(0, y.shape[1] - 4 * fr, fr)])
    w = np.convolve(e, np.ones(4), "valid")
    i0 = int(np.argmin(np.where(w > 0, w, np.inf))) * fr
    seg = y[:, i0:i0 + 4 * fr].astype(np.float64)
    nf = 2048
    win = np.hanning(nf)
    fr_ = np.stack([seg[:, j:j + nf] * win for j in range(0, seg.shape[1] - nf, nf // 2)], 1)      # [2, frames, nf]
    psd = (np.abs(np.fft.rfft(fr_, axis=-1)) ** 2).mean(1) / (win ** 2).sum()                        # [2, nf/2+1] per sample
    out = np.zeros((2, n + nf))
    for c in range(2):
        X = np.fft.rfft(rng.standard_normal(n + nf))
        f = np.interp(np.fft.rfftfreq(n + nf), np.fft.rfftfreq(nf), np.sqrt(psd[c]))
        out[c] = np.fft.irfft(X * f, n + nf)
    return out[:, nf // 2:nf // 2 + n], i0 / SR, 10 * np.log10(float((seg ** 2).mean()) + 1e-30)


def theta_of(fit, models, damp, dev, pp):
    th = L.init_theta_1c(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    R.load_state(fit, th, rw.RowParams(dev), [], dev)
    th.log_noise, th.gain, th.pitch = pp["log_noise"].to(dev), pp["gain"].to(dev), pp["pitch"].to(dev)
    return th


def play(fit, models, damp, dev, src, pp, mean):
    th = theta_of(fit, models, damp, dev, pp)
    x = SH.player_h(th, src, src.midi, models, dev, mean=mean)
    y = R.through_path(th.h, th.gain, x, src.T_data).astype(np.float64)
    del x, th
    gc.collect(); torch.cuda.empty_cache()
    return y


def band_levels(x, ref):
    f = np.fft.rfftfreq(x.shape[-1], 1 / SR)
    X, Y = np.abs(np.fft.rfft(x, axis=-1)) ** 2, np.abs(np.fft.rfft(ref, axis=-1)) ** 2
    return [10 * np.log10((X[:, (f >= lo) & (f < hi)].sum() + 1e-30) / (Y[:, (f >= lo) & (f < hi)].sum() + 1e-30)) for lo, hi in zip(EDGES[:-1], EDGES[1:])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="runs/shoot/train1/best.pt")
    ap.add_argument("--run", default="runs/shoot/train1")
    ap.add_argument("--out", default="samples/shoot1")
    ap.add_argument("--sec", type=float, default=20.0)
    ap.add_argument("--note", default="")
    ap.add_argument("--files", default="")          # name=dir: one more version read from dir/<passage>.wav, set to the recording's level
    ap.add_argument("--extra", default="")          # name=fit.pt of one more player (the baseline), comma separated
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(a.run, "listen_log.txt"))
    os.makedirs(a.out, exist_ok=True)
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    sg.ROWS_USE = ()
    models, damp = r1.load_bank()
    n_clip = int(a.sec * SR)
    rng = np.random.default_rng(int.from_bytes(os.urandom(4), "little"))
    fits = [("player G", "runs/two_stage/rungG/fit.pt", False), ("player H", S.FIT, True), ("trained", a.fit, True)]
    for e in [x for x in a.extra.split(",") if x]:
        fits.append((e.split("=")[0], e.split("=")[1], True))
    files = [(e.split("=")[0], e.split("=")[1]) for e in a.files.split(",") if e]
    names = ["recording"] + [f[0] for f in fits] + [f[0] for f in files]
    log(f"== the listening set -> {a.out}: {names}; the trained fit {a.fit} ==")

    # the held-out piece (per-piece numbers: rung H's held-out reading; rung G's own for its player), then a training piece
    passages = []
    Hs = torch.load("runs/two_stage/rungH/held.pt", weights_only=False)
    psG = torch.load("runs/two_stage/rungG/heldout/ckpt.pt", weights_only=False)["pieces"][0]
    src = R.held_source()
    assert psG["pid"] == src.pid
    src.midi = Hs["midi"].copy()
    ppH = Hs["pp"]
    full = {}
    for nm, fit, mean in fits:
        full[nm] = play(fit, models, damp, dev, src, psG if nm == "player G" else ppH, mean)
    for t in (92.0, 121.0):
        passages.append((f"held{int(t)}", f"MAESTRO {src.pid}, {t:.0f}-{t + a.sec:.0f} s (held out: only its noise, gains and pitch fitted, on its first 60 s)",
                         src.y.astype(np.float64), {k: v for k, v in full.items()}, int(t * SR)))
    Sg_ = torch.load("runs/two_stage/rungG/fit.pt", weights_only=False)
    Sh_ = torch.load(S.FIT, weights_only=False)
    srcs = L.sources_maestro(L.MAESTRO_TRAIN)
    for pi in (1, 3):
        s = srcs[pi]
        s.midi = s.notes.copy()
        pg = [p for p in Sg_["pieces"] if p["pid"] == s.pid][0]
        ph = [p for p in Sh_["pieces"] if p["pid"] == s.pid][0]
        fullt = {}
        for nm, fit, mean in fits:
            fullt[nm] = play(fit, models, damp, dev, s, pg if nm == "player G" else ph, mean)
        t = round(0.4 * s.T / SR)
        passages.append((f"train{pi}", f"MAESTRO {s.pid}, {t:.0f}-{t + a.sec:.0f} s (a training piece)", s.y.astype(np.float64), fullt, int(t * SR)))

    base = rng.permutation(len(names))
    key = [f"The stretch-ahead training's listening set (scripts/shoot_listen.py, 2026-12-09): per passage {len(names)} versions under shuffled letters "
           f"(each version takes each letter in turn over the passages); one common gain per passage (its loudest file's peak at -1 dBFS); the players "
           f"carry a noise floor with the spectrum of the recording's quietest second; 24 kHz 16-bit WAV, stereo, {a.sec:.0f} s; every player renders the "
           f"whole piece from its start, from the MIDI alone at the MIDI's times.",
           "recording: MAESTRO's audio.",
           "player G: rung G's numbers, each strike the table's take scaled by the session's strike powers (the scaffold's player).",
           "player H: rung H's fit (the training's start): each strike the key's mean plus the table's take about it, the attack waveform's correction.",
           f"trained: the same player under the stretch-ahead training's fit ({a.fit}).", a.note, ""]
    for pi_, (stem, desc, y, pl, t0) in enumerate(passages):
        fl, at, lvl = floor_like(y, n_clip, rng)
        clips = {"recording": y[:, t0:t0 + n_clip]}
        for nm in [f[0] for f in fits]:
            clips[nm] = pl[nm][:, t0:t0 + n_clip] + fl
        fnote = ""
        for nm, d in files:
            x, sr = sf.read(os.path.join(d, stem + ".wav"), dtype="float64")
            assert sr == SR
            x = x.T[:, :n_clip]
            dlev = 10 * np.log10((x ** 2).mean() / (clips["recording"] ** 2).mean())
            clips[nm] = x * 10 ** (-dlev / 20) + fl
            fnote += f"; {nm} as rendered stood {dlev:+.1f} dB re the recording and is set to the recording's level here"
        g = 10 ** (-1 / 20) / max(np.abs(c).max() for c in clips.values())
        key.append(f"{stem}: {desc}; the floor from {at:.1f} s of the piece ({lvl:+.1f} dBFS); gain {20 * np.log10(g):+.1f} dB{fnote}")
        log(f"   {stem}: {desc}; the floor from {at:.1f} s ({lvl:+.1f} dBFS); gain {20 * np.log10(g):+.1f} dB{fnote}")
        order = np.roll(base, pi_)
        for letter, j in zip("ABCDEFG", order):
            nm = names[j]
            fn = f"{stem}_{letter}.wav"
            sf.write(os.path.join(a.out, fn), (clips[nm] * g).T, SR, subtype="PCM_16")
            key.append(f"   {fn}: {nm}")
        # the band check on the files as written
        rec = None
        rows = {}
        for letter, j in zip("ABCDEFG", order):
            x, sr = sf.read(os.path.join(a.out, f"{stem}_{letter}.wav"), dtype="float64")
            assert sr == SR
            rows[names[j]] = x.T
        rec = rows["recording"]
        log("      level re the recording by band (dB), the files as written: " + " ".join(f"{lo}-{hi}".rjust(10) for lo, hi in zip(EDGES[:-1], EDGES[1:])) + "        all   peak dBFS")
        for nm in names:
            bl = band_levels(rows[nm], rec)
            tot = 10 * np.log10((rows[nm] ** 2).sum() / (rec ** 2).sum())
            flag = "  <-- a band over the recording by 3 dB or more" if nm != "recording" and max(bl) >= 3.0 else ""
            log(f"      {nm:>12}: " + " ".join(f"{v:>+10.1f}" for v in bl) + f" {tot:>+10.1f} {20 * np.log10(np.abs(rows[nm]).max()):>+8.1f}{flag}")
    open(os.path.join(a.out, "key.txt"), "w", encoding="utf-8").write("\n".join(key) + "\n")
    log(f"   written: {len(passages) * len(names)} files in {a.out} and key.txt")


if __name__ == "__main__":
    main()

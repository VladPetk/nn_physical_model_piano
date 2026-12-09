"""The plain level of what the solved model leaves of the data (2026-12-04; the owner's go in chat).

Per window: the amplitudes solved as in training, the residual R = Y0 - A(a*) with the attacks (MDCT coefficients of
both channels; the transform is orthogonal, so energies are the samples'), and its energy over the data's
  by band:   under 500 Hz, 0.5-2 kHz, over 2 kHz, all;
  by frame:  outside the attacks (no note-on from 150 ms before the frame's start to 2 ms after its end: the rule of
             docs/grown_synth.md 15.8, "2 ms before to 150 ms after every note-on", on frames of 85 ms), the others;
  by bin:    within +-2 bins (23 Hz) of a partial (the bank's cluster means) of a key sounding from its own strike in
             that frame, the others.
Only the segment's frames after the window's lead count (as the readings). The model's own level is read beside it.

Sets (--what, comma separated):
  D       the known answer: rung D's fit on its Pianoteq pieces (the right bank, the resonance on, one planted
          response), as fitted; then at the truth (the per-key offsets zero, the planted response as the path), and
          the known change there: every piece's pitch moved by +1, +2 and +4 cents
  E, G    rung E's and rung G's fits on their training pieces' evaluation windows (25 s at 40 %)
  heldE, heldG    the held-out piece (the Liszt) under each, with the per-piece numbers of the held-out reading
  rachE, rachG    the second held-out piece (the Rachmaninoff), the same
  listen  the ceiling listening set (the owner's go, 2026-12-04; run with --rows none --kappa -5.1): 20 s passages from
          rung G's training pieces' evaluation windows and from rung D's Pianoteq pieces at the truth, each as the
          data, the resynthesis (the model at the amplitudes solved from the data itself: not a player) and the free
          run (the player from the MIDI alone through the same path and gains); letters shuffled per passage, one
          common gain per passage, no added floor, 16-bit WAV in samples/night2_ceiling/ with key.txt
The references (kappa's map, the blocks) are the fit's own where it saved them (the truth and pitch variants of D
keep them: a stale map and preconditioner, the solve still to its tolerance). Log: runs/two_stage/level/log.txt.
"""
import os, sys, argparse, time, gc
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import stage2 as st2, stage2_ctx as sc, stage2_rows as rw, stage2_seg as sg
import stage2_rung1 as r1
import stage2_loop as L
import stage2_reads as R

SR, NM, F64 = st2.SR, st2.NM, torch.float64
OUT = "runs/two_stage/level"
FBIN = (np.arange(NM) + 0.5) * SR / (2 * NM)
BANDS = [FBIN < 500, (FBIN >= 500) & (FBIN < 2000), FBIN >= 2000, np.ones(NM, bool)]
PER_KEY0 = ("tune", "inharm", "shift", "decay", "att_logg", "pow_off")
ROWS_OFF = False      # --rows none: the rows' variance left out of the weights (the fit's noise and kappa kept)
TUNE_SEARCH = False   # --tune search: the keys' tunings from the plan's spectral search (runs/plan_checks/u8_tuning)
KAPPA = None          # --kappa v: log kappa set to v everywhere for the solves (the fit's own model-error share shrinks
                      # the amplitudes where many modes share a coefficient; rung D's -5.1 leaves them to the data)
RACH = "MIDI-Unprocessed_Recital17-19_MID--AUDIO_19_R1_2018_wav--5"
FCLASS = ("outside the attacks", "attack frames")
BCLASS = ("partials", "between")


def partial_bins(rows, half=2):
    """[88, NM] bool: the bins within +-half of a partial of each key (the bank's cluster means)."""
    K = np.zeros((88, NM), bool)
    b = np.floor(rows.kp_f / (SR / (2 * NM))).astype(int)
    for k, bi in zip(rows.kp_key, b):
        if 0 <= bi < NM:
            K[int(k) - 21, max(bi - half, 0):min(bi + half + 1, NM)] = True
    return K


def new_acc():
    return {(fc, bc): np.zeros((len(BANDS), 4)) for fc in FCLASS for bc in BCLASS}


def window_level(loop, src, w0, t0, w1, acc, log):
    th, dev = loop.th, loop.dev
    t_ = time.perf_counter()
    loop.use(src)
    Tw = w1 - w0
    W = sg.build_window(src, w0, w1, Tw, 0, Tw // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
    sg.window_setup(W, th, dev)
    t_b = time.perf_counter() - t_
    a, info = loop.solve(W)
    P = W["P"]
    with torch.no_grad():
        sg.apply(P, th, W["var"])
        P._add_extra = True
        try:
            M = P.A(a).to(F64)
        finally:
            P._add_extra = False
        Y = P.Y0.to(F64)
        R2 = ((Y - M) ** 2).sum(0).cpu().numpy()                  # [F, NM], both channels
        Y2 = (Y ** 2).sum(0).cpu().numpy()
        M2 = (M ** 2).sum(0).cpu().numpy()
    F = R2.shape[0]
    f = np.arange((t0 - w0) // NM, F - 2)
    lo, hi = (w0 + f * NM) / SR, (w0 + (f + 2) * NM) / SR
    on = np.sort(np.asarray(src.notes)[:, 1])
    i = np.searchsorted(on, lo - 0.150, side="right")
    att = (i < len(on)) & (on[np.clip(i, 0, len(on) - 1)] < hi + 0.002)
    rows = W["rows"]
    snd = np.zeros((88, F), bool)
    n_ = min(F, rows.sounding.shape[1])
    snd[:, :n_] = rows.sounding[:, :n_]
    onp = (snd.T.astype(np.float32) @ partial_bins(rows).astype(np.float32)) > 0        # [F, NM]
    for fc, fm in zip(FCLASS, (~att, att)):
        ff = f[fm]
        for bc, bm in zip(BCLASS, (onp[ff], ~onp[ff])):
            for bi, band in enumerate(BANDS):
                m = bm & band[None, :]
                acc[(fc, bc)][bi] += [R2[ff][m].sum(), Y2[ff][m].sum(), M2[ff][m].sum(), m.sum()]
    r_, y_ = R2[f].sum(), Y2[f].sum()
    log(f"      {src.pid[-24:]} [{t0 / SR:.1f}, {w1 / SR:.1f}) s, {int(W['D'].S)} strikes ({int(np.sum(W['cont']))} continued), "
        f"{len(f)} frames ({int(att.sum())} attack): the residual {10 * np.log10(r_ / y_):+.1f} dB re the data; solve "
        f"{info['iters']} it to {float(info['resid'][-1]):.0e}{' (alarm)' if info.get('alarm') else ''}; build {t_b:.1f} s, all {time.perf_counter() - t_:.1f} s")
    sg.drop_window(W, th)
    del W, P, M, Y
    gc.collect()
    torch.cuda.empty_cache()


def report(acc, log, label):
    db = lambda r, y: 10 * np.log10(r / y) if r > 0 and y > 0 else float("nan")
    tot = sum(acc.values())
    log(f"   {label}: the residual over the data (dB), under 500 Hz / 0.5-2 kHz / over 2 kHz / all "
        f"[the model over the data, all bands; the cells' share of the data's energy]")
    def line(name, A):
        log(f"      {name:44s} " + " / ".join(f"{db(A[b, 0], A[b, 1]):+6.1f}" for b in range(len(BANDS))) +
            f"   [{db(A[3, 2], A[3, 1]):+5.1f}; {100 * A[3, 1] / max(tot[3, 1], 1e-300):5.1f} %]")
    for fc in FCLASS:
        for bc in BCLASS:
            line(f"{fc}, {bc}", acc[(fc, bc)])
        line(f"{fc}, all bins", acc[(fc, BCLASS[0])] + acc[(fc, BCLASS[1])])
    for bc in BCLASS:
        line(f"all frames, {bc}", acc[(FCLASS[0], bc)] + acc[(FCLASS[1], bc)])
    line("all frames, all bins", tot)
    nf = {fc: (acc[(fc, BCLASS[0])] + acc[(fc, BCLASS[1])])[3, 3] / NM for fc in FCLASS}
    log(f"      frames: {nf[FCLASS[0]]:.0f} outside the attacks, {nf[FCLASS[1]]:.0f} attack; the partials' bins are "
        f"{100 * (acc[(FCLASS[0], 'partials')] + acc[(FCLASS[1], 'partials')])[3, 3] / max(tot[3, 3], 1):.0f} % of the cells")
    return tot


def run_set(loop, wins, log, label, maxw=0):
    acc = new_acc()
    for n, (src, w0, t0, w1) in enumerate(wins):
        if maxw and n >= maxw:
            break
        window_level(loop, src, w0, t0, w1, acc, log)
    return report(acc, log, label)


def load_fit(fitpath, sources, models, damp, dev, log):
    th = L.init_theta_1c(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    rp = rw.RowParams(dev)
    S = R.load_state(fitpath, th, rp, [], dev)
    meta = S.get("meta") or {}
    sg.ROWS_USE = () if ROWS_OFF else tuple(meta.get("rows_use", ("open", "contact", "halo")))
    loop = L.Loop(sources, th, rp, models, dev, log, OUT, freeze=True)
    if KAPPA is not None:
        log(f"   log kappa set to {KAPPA:+.1f} for the solves (the fit's mean {float(th.log_kappa.mean()):+.2f})")
        th.log_kappa = torch.full_like(th.log_kappa, KAPPA)
    return th, rp, loop, S


def search_tuning(th, sources, log):
    """The known change on MAESTRO: each key's tuning offset set to the session's from the plan's spectral search
    (the median over round 1's pieces of the key's offset re Pianoteq, cents; keys measured in under 5 pieces keep
    their absolute tuning), and each piece's pitch to the median over its keys of its own offsets less the session's.
    The fit's shifts, inharmonicities and everything else stay."""
    U = np.load("runs/plan_checks/u8_tuning/u8_maestro.npy", allow_pickle=True).item()
    r1 = [p for p in U if "_R1_" in p]
    med = {}
    for k in range(21, 109):
        v = [U[p][k]["off"] for p in r1 if k in U[p] and np.isfinite(U[p][k]["off"])]
        if len(v) >= 5:
            med[k] = float(np.median(v))
    old_pitch = [float(s_.pp["pitch"]) for s_ in sources]
    new_pitch = []
    for s_ in sources:
        d = [U[s_.pid][k]["off"] - med[k] for k in U.get(s_.pid, {}) if k in med and np.isfinite(U[s_.pid][k]["off"])]
        new_pitch.append(float(np.median(d)) if len(d) >= 10 else 0.0)
    dp = float(np.mean(old_pitch) - np.mean(new_pitch))
    with torch.no_grad():
        old = th.tune.clone()
        moved = []
        for k, i in th.kidx.items():
            if k in med:
                moved.append(med[k] - (float(old[i]) + dp))
                th.tune[i] = med[k]
            else:
                th.tune[i] = old[i] + dp
    for s_, p_ in zip(sources, new_pitch):
        s_.pp["pitch"] = torch.as_tensor(p_, dtype=F64, device=th.dev)
    moved = np.abs(np.array(moved))
    log(f"   tunings from the spectral search: {len(moved)} of {len(th.kidx)} keys set to round 1's median offset; against the fit's "
        f"absolute tuning they move by a median of {np.median(moved):.2f} c (90 % {np.percentile(moved, 90):.2f}, max {moved.max():.2f}); "
        f"the pieces' pitch " + ", ".join(f"{a_:+.2f} -> {b_:+.2f}" for a_, b_ in zip(old_pitch, new_pitch)) + " c")


def training_set(run, sources, models, damp, dev, log):
    fitpath = os.path.join("runs/two_stage", run, "fit.pt")
    th, rp, loop, S = load_fit(fitpath, sources, models, damp, dev, log)
    for s, ps in zip(sources, S["pieces"]):
        assert s.pid == ps["pid"], (s.pid, ps["pid"])
        s.pp = {n: ps[n].to(dev) for n in L.PER_PIECE}
    if TUNE_SEARCH:
        search_tuning(th, sources, log)
    L.load_refs(sources, os.path.join("runs/two_stage", run, "refs.pt"), log)
    log(f"== {run}: {fitpath}, {S['step']} steps; rows {'+'.join(sg.ROWS_USE) or 'none'}; kappa (log, mean) "
        f"{float(th.log_kappa.mean()):+.2f} ==")
    return th, rp, loop


def held_set(run, ckpt, models, damp, dev, log):
    src = R.held_source()
    fitpath = os.path.join("runs/two_stage", run, "fit.pt")
    th, rp, loop, S = load_fit(fitpath, [src], models, damp, dev, log)
    H = torch.load(ckpt, weights_only=False)
    ps = H["pieces"][0]
    assert ps["pid"] == src.pid, (ps["pid"], src.pid)
    src.pp = {n: ps[n].to(dev) for n in L.PER_PIECE}
    if TUNE_SEARCH:
        search_tuning(th, [src], log)
    t_ = time.perf_counter()
    loop.use(src)
    sg.refresh_reference(src, th, models, rp, dev, want_blocks=False)
    sg.refresh_reference(src, th, models, rp, dev)
    log(f"== {src.pid[-24:]} (held out, first {R.HELD_CROP:.0f} s) under {fitpath}; per-piece numbers from {ckpt} (gains "
        f"{20 * np.log10(float(ps['gain'][0])):+.2f}/{20 * np.log10(float(ps['gain'][1])):+.2f} dB, pitch {float(ps['pitch']):+.2f} c); "
        f"its references built in {time.perf_counter() - t_:.0f} s ==")
    q = lambda t: int(t * SR) // NM * NM
    wins = [(src, L.lead_w0(src, q(t) - L.LEAD, q(t)), q(t), q(t + 25.0)) for t in R.HELD_AT]
    return th, rp, loop, wins


def solved_clip(loop, src, w0, t0, w1, n_clip, log, maxiter=3000):
    """The window's model at the solved amplitudes in the time domain (the transform is orthogonal: its inverse) and
    the data, both [2, n_clip] from t0 (after the window's lead)."""
    th, dev = loop.th, loop.dev
    t_ = time.perf_counter()
    loop.use(src)
    Tw = w1 - w0
    W = sg.build_window(src, w0, w1, Tw, 0, Tw // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
    sg.window_setup(W, th, dev)
    a, info = loop.solve(W, maxiter=maxiter)
    P = W["P"]
    with torch.no_grad():
        sg.apply(P, th, W["var"])
        P._add_extra = True
        try:
            M = P.A(a).to(F64)
        finally:
            P._add_extra = False
        i0 = t0 - w0
        m = P.mdct.inv(M)[:, i0:i0 + n_clip].cpu().numpy()
        yb = P.mdct.inv(P.Y0.to(F64))[:, i0:i0 + n_clip].cpu().numpy()
    y = src.y[:, t0:t0 + n_clip].astype(np.float64)
    back = float(np.abs(yb - y).max() / (np.abs(y).max() + 1e-30))
    lvl = 10 * np.log10(np.sum((y - m) ** 2) / np.sum(y ** 2))
    log(f"      {src.pid[-24:]} [{t0 / SR:.1f}, {(t0 + n_clip) / SR:.1f}) s: {int(W['D'].S)} strikes in the window; solve {info['iters']} it "
        f"to {float(info['resid'][-1]):.0e}; the data back through the transform to {back:.0e} of its peak; the resynthesis leaves "
        f"{lvl:+.1f} dB re the data over the clip, its level {10 * np.log10(np.sum(m ** 2) / np.sum(y ** 2)):+.1f} dB re the data; "
        f"{time.perf_counter() - t_:.0f} s")
    sg.drop_window(W, th)
    del W, P, M
    gc.collect()
    torch.cuda.empty_cache()
    return m, y, lvl


def free_clip(loop, src, t0, n_clip, models, dev):
    """The player from the MIDI alone (stage2_reads.player_x: the table's takes scaled by the session's strike
    powers, its dampers and pedals, the attack residual with its gains), through the session's path and the piece's
    gains; the whole piece rendered, the clip cut from it (so it starts warm)."""
    loop.use(src)
    x = R.player_x(loop.th, src, models, dev)
    yy = R.through_path(loop.th.h, src.pp["gain"], x, src.T_data)
    del x
    torch.cuda.empty_cache()
    return yy[:, t0:t0 + n_clip].astype(np.float64)


def cmd_listen(a, models, damp, dev, log):
    import itertools
    import soundfile as sf
    outdir = "samples/night2_ceiling"
    os.makedirs(outdir, exist_ok=True)
    n_clip = int(20 * SR)
    out = []                                                   # (file stem, description, {version: clip})
    log(f"== the ceiling listening set -> {outdir} (rows out of the weights, log kappa {KAPPA}) ==")
    sources = L.sources_maestro(L.MAESTRO_TRAIN)
    th, rp, loop = training_set("rungG", sources, models, damp, dev, log)
    for i, (src, w0, t0, w1) in enumerate(L.eval_windows(sources)):
        if a.maxw and i >= a.maxw:
            break
        m, y, lvl = solved_clip(loop, src, w0, t0, w1, n_clip, log)
        fr = free_clip(loop, src, t0, n_clip, models, dev)
        out.append((f"maestro{i + 1}", f"MAESTRO {src.pid}, {t0 / SR:.1f}-{t0 / SR + 20:.1f} s (a training piece of rung G); the "
                    f"resynthesis leaves {lvl:+.1f} dB re the recording", {"recording": y, "resynthesis": m, "free run": fr}))
    del th, rp, loop
    gc.collect()
    torch.cuda.empty_cache()
    if not a.maxw:
        sources = L.sources_1c()
        th, rp, loop = training_set("rungD", sources, models, damp, dev, log)
        resp = np.load("runs/two_stage/rungD/response.npy").astype(np.float64)
        resp = resp * np.sqrt(2.0 / np.sum(resp[:, :st2.DIRECT] ** 2))
        h = np.zeros(tuple(th.h.shape))
        n_ = min(h.shape[-1], resp.shape[-1])
        h[:, :, :n_] = resp[:, None, :n_]
        with torch.no_grad():
            for n in PER_KEY0:
                getattr(th, n).zero_()
            th.h = torch.as_tensor(h, dtype=F64, device=dev)
        wins = L.eval_windows(sources)
        for j, i in enumerate((0, 2)):
            src, w0, t0, w1 = wins[i]
            m, y, lvl = solved_clip(loop, src, w0, t0, w1, n_clip, log)
            fr = free_clip(loop, src, t0, n_clip, models, dev)
            out.append((f"pianoteq{j + 1}", f"Pianoteq's render of {src.pid} (the resonance on) through the planted room, "
                        f"{t0 / SR:.1f}-{t0 / SR + 20:.1f} s, the model at the truth (the scaffold's own numbers, the planted "
                        f"room as the path); the resynthesis leaves {lvl:+.1f} dB re the render", {"recording": y, "resynthesis": m, "free run": fr}))
        del th, rp, loop
    perms = list(itertools.permutations(range(3)))
    np.random.default_rng(int.from_bytes(os.urandom(4), "little")).shuffle(perms)
    names = ("recording", "resynthesis", "free run")
    key = []
    for q, (stem, desc, clips) in enumerate(out):
        g = 10 ** (-1 / 20) / max(np.abs(c).max() for c in clips.values())
        key.append(f"{stem}: {desc}")
        lv = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-30)
        for letter, j in zip("ABC", perms[q % len(perms)]):
            n = names[j]
            fn = f"{stem}_{letter}.wav"
            sf.write(os.path.join(outdir, fn), (clips[n] * g).T, SR, subtype="PCM_16")
            cc = float(np.corrcoef(clips[n][0], clips[n][1])[0, 1])
            line = (f"   {fn}: {n}; level {lv(clips[n]) - lv(clips['recording']):+.1f} dB re the recording, channel correlation {cc:.2f}")
            key.append(line)
            log(line + f"; the passage's gain {20 * np.log10(g):+.1f} dB")
    if not a.maxw:
        open(os.path.join(outdir, "key.txt"), "w").write(
            "The ceiling listening set (2026-12-04): per passage three versions under shuffled letters; one common gain per passage "
            "(its loudest clip's peak at -1 dBFS); no added floor; 24 kHz 16-bit WAV, stereo, 20 s.\n"
            "recording: the data (MAESTRO's audio; for the pianoteq passages Pianoteq's render through the planted room).\n"
            "resynthesis: the model at the amplitudes solved from the data itself (every strike's modes through the path, plus the "
            "attack residuals); not a player: the best this model class does with these numbers. The rows out of the weights, log "
            "kappa -5.1.\n"
            "free run: the player from the MIDI alone (rung G's numbers on the maestro passages, the scaffold's own on the pianoteq "
            "ones), through the same path and gains.\n\n" + "\n".join(key) + "\n")
    log(f"   written: {len(out) * 3} clips in {outdir}" + ("" if a.maxw else " and key.txt"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="D")
    ap.add_argument("--maxw", type=int, default=0)
    ap.add_argument("--rows", default="fit")            # fit: the rows the fit trained with; none: left out of the weights
    ap.add_argument("--pitch", default="0,1,2,4")       # D at the truth: the pitch shifts (cents)
    ap.add_argument("--tune", default="fit")            # fit: the fit's tunings; search: the spectral search's (MAESTRO sets)
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--fitted", type=int, default=1)    # D: read the fit as fitted too
    a = ap.parse_args()
    ROWS_OFF = a.rows == "none"
    KAPPA = a.kappa
    TUNE_SEARCH = a.tune == "search"
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(OUT, exist_ok=True)
    log = L.logger(os.path.join(OUT, "log.txt"))
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    for what in a.what.split(","):
        t0_ = time.perf_counter()
        if what == "D":
            sources = L.sources_1c()
            th, rp, loop = training_set("rungD", sources, models, damp, dev, log)
            wins = L.eval_windows(sources)
            if a.fitted:
                run_set(loop, wins, log, "rung D (Pianoteq, the resonance on, one planted response), as fitted", a.maxw)
            if not a.maxw:
                resp = np.load("runs/two_stage/rungD/response.npy").astype(np.float64)
                resp = resp * np.sqrt(2.0 / np.sum(resp[:, :st2.DIRECT] ** 2))
                h = np.zeros(tuple(th.h.shape))
                n_ = min(h.shape[-1], resp.shape[-1])
                h[:, :, :n_] = resp[:, None, :n_]
                with torch.no_grad():
                    for n in PER_KEY0:
                        getattr(th, n).zero_()
                    th.h = torch.as_tensor(h, dtype=F64, device=dev)
                base = [s.pp["pitch"].clone() for s in sources]
                for dc in [float(v) for v in a.pitch.split(",")]:
                    for s, b in zip(sources, base):
                        s.pp["pitch"] = b + dc
                    run_set(loop, wins, log, f"rung D at the truth (per-key offsets zero, the planted response as the path), the pitch "
                            f"moved by {dc:+.0f} c")
        elif what == "listen":
            assert ROWS_OFF and KAPPA is not None, "listen: run with --rows none --kappa -5.1"
            cmd_listen(a, models, damp, dev, log)
            log(f"   (listen: {time.perf_counter() - t0_:.0f} s)")
            continue
        elif what in ("E", "G"):
            sources = L.sources_maestro(L.MAESTRO_TRAIN)
            th, rp, loop = training_set("rung" + what, sources, models, damp, dev, log)
            run_set(loop, L.eval_windows(sources), log, f"rung {what}, its training pieces' evaluation windows", a.maxw)
        elif what in ("heldE", "heldG", "rachE", "rachG"):
            run = "rung" + what[-1]
            if what.startswith("rach"):
                L.MAESTRO_HELD, R.HELD_CROP, R.HELD_AT = RACH, 240.0, (63.0, 128.0, 190.0)
                ckpt = f"runs/two_stage/rungF2/heldout_{run}/ckpt.pt"
            else:
                ckpt = f"runs/two_stage/{run}/heldout/ckpt.pt"
            th, rp, loop, wins = held_set(run, ckpt, models, damp, dev, log)
            run_set(loop, wins, log, f"{what}: the held-out piece under rung {what[-1]}, windows at " +
                    ", ".join(f"{t:.0f}" for t in R.HELD_AT) + " s", a.maxw)
        else:
            raise SystemExit(f"unknown set {what}")
        log(f"   ({what}{', the rows out of the weights' if ROWS_OFF else ''}{', the tunings from the search' if TUNE_SEARCH else ''}{f', log kappa {KAPPA:+.1f}' if KAPPA is not None else ''}: {time.perf_counter() - t0_:.0f} s)")
        del th, rp, loop
        gc.collect()
        torch.cuda.empty_cache()

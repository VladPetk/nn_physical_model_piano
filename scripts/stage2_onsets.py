"""The strikes' times from the audio (the plan's D21, not solved by the searches of rung 3).

The search, per strike, in the time domain and around its onset only. A strike's time is carried by two things:
where its modal sum starts (the 1 ms rise) and where its attack waveform sits. The modes' free complex amplitudes
absorb a shift everywhere else (a shift is a rotation of each amplitude), so given a window's solved amplitudes, moving
a strike by d samples is: the same modal signal, its start moved by d (the signal continued backwards by its modes'
own exponentials), and the attack waveform moved by d. For every d in +-maxlag at once the strike's local model goes
through its register's path (the first samples of h, both microphones, the piece's gains) and is compared with the
data less every other strike's model, over [onset - maxlag - 48, onset + after): the d with the least squared error
wins (decision: white in time; --pre 1 compares first differences). The strikes are swept in time order, each seeing
the residual as the earlier ones left it (decision). Then the window is solved again at the new times (the amplitudes
rotated as the warm start), and the search repeated.

Known answers: `own` (the player's own sound at the true times through the planted room, the fit given the scattered
MIDI: the true times exact) and `left` (Pianoteq's render, left channel, through the planted room: Pianoteq's own
onsets sit 0.33 ms sd from the MIDI's, so the residual's level is the reading there, beside the times).
Leaves out: an attack waveform of another piano (MAESTRO's case), a path that is not known.

    python scripts/stage2_onsets.py --case own --rounds 3
"""
import argparse, gc, os, sys, time
import numpy as np, torch, soundfile as sf
from scipy.signal import oaconvolve
sys.path.insert(0, "scripts")
import stage2_level as SL
from stage2_level import L, sg, sc, st2, r1, SR, F64

R = SL.R
NM = st2.NM
OUT = "runs/two_stage/onsets"
C128 = torch.complex128


def solved(loop, src, w0, w1, maxiter=None):
    """The window built at src.notes and solved: (W, a, e [2, Tw] the data less the model in time, info, seconds)."""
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
        m = P.mdct.inv(M)[:, :Tw]
        y = torch.as_tensor(src.y[:, w0:w1], dtype=F64, device=dev)
    return W, a, y - m, info, time.perf_counter() - t_


class Local:
    """One strike's local models at every offset. M [nd, 2, n]: the strike at on + d (d = -maxlag..maxlag) through
    the path, on the samples [lo, lo + n) of the window, lo = on - maxlag - 48."""

    def __init__(self, P, th, a, s, maxlag, after, Wg):
        D, dev = P.D, P.dev
        self.s, self.on = s, int(D.on[s])
        RN = int(P.st.RISE_N)
        lead = sc.ATT_LEAD
        cols = P.st.columns(s).to(C128)                                  # [K, Lm], the rise on its first RN samples
        av = a[int(D.off[s]):int(D.off[s + 1])].to(C128)
        Lm = cols.shape[1]
        have = min(Lm, after)
        c0 = cols[:, RN] if Lm > RN + 1 else torch.zeros(cols.shape[0], dtype=C128, device=dev)
        c1 = cols[:, RN + 1] if Lm > RN + 1 else c0
        ok = (c0.abs() > 0) & (c1.abs() > 0)
        lam = torch.where(ok, torch.log(torch.where(ok, c1, torch.ones_like(c1)) / torch.where(ok, c0, torch.ones_like(c0))),
                          torch.zeros_like(c0))                          # the modes' own rates per sample at the start
        self.lam = lam
        tau = torch.arange(-maxlag, after, dtype=torch.float64, device=dev)
        U = c0[:, None] * torch.exp(lam[:, None] * (tau[None, :] - RN))  # the modes without the rise, continued backwards
        if have > RN:
            U[:, maxlag + RN:maxlag + have] = cols[:, RN:have]
        U[:, maxlag + have:] = 0
        tail = (U * av[:, None]).real.sum(0)                             # [maxlag + after]
        n = maxlag + lead + after
        self.lo, self.n = self.on - maxlag - lead, n
        rel = torch.arange(n, device=dev) - maxlag - lead                # the sample's time from the onset
        d = torch.arange(-maxlag, maxlag + 1, device=dev)
        q = rel[None, :] - d[:, None]                                    # its time from the moved onset [nd, n]
        qf = q.to(torch.float64)
        gate = torch.where(q < 0, torch.zeros_like(qf),
                           torch.where(q < RN, 0.5 * (1 - torch.cos(np.pi * qf / max(RN, 1))), torch.ones_like(qf)))
        te = torch.zeros(n, dtype=torch.float64, device=dev)
        te[lead:] = tail
        w = Wg.to(torch.float64)
        qa = q + lead
        att = torch.where((qa >= 0) & (qa < w.shape[0]), w[torch.clamp(qa, 0, w.shape[0] - 1)], torch.zeros_like(qf))
        X = gate * te[None, :] + att                                     # [nd, n]
        r = int(P.st.reg[s])
        h = P.path.h[:, r, :n].to(torch.float64) * P.gain.to(torch.float64)[:, None]      # [2, n]
        nf = st2.next_fast(2 * n)
        self.M = torch.fft.irfft(torch.fft.rfft(X, nf)[:, None, :] * torch.fft.rfft(h, nf)[None, :, :], nf)[:, :, :n]
        self.x0 = gate[maxlag] * te                                      # the modal part at d = 0 (for the check)


def sweep(P, th, a, e, order, cur, maxlag, after, limit, pre=False, check=None, log=None):
    """One pass over the strikes in `order`: each moved to its best offset, e (the residual [2, Tw], changed in place)
    kept current. cur {s: offset now}; limit {s: (lo, hi)} the offsets allowed. Returns the modes' rates per strike."""
    Tw = e.shape[1]
    Wall = P.att.waves(th.att_logg, th.kidx)
    lam = {}
    for s in order:
        Lc = Local(P, th, a, s, maxlag, after, Wall[s])
        if check is not None and s in check:
            am = torch.zeros_like(a[:P.D.N])
            am[int(P.D.off[s]):int(P.D.off[s + 1])] = a[int(P.D.off[s]):int(P.D.off[s + 1])]
            xs = P.st.synth(am)[int(P.st.reg[s]), Lc.lo:Lc.lo + Lc.n].to(torch.float64)
            log(f"      check, strike {s}: the local modal signal against the model's own synthesis over the window: "
                f"max difference {float((xs - Lc.x0).abs().max() / (xs.abs().max() + 1e-30)):.1e} of its peak")
        c = cur[s] + maxlag
        seg = slice(Lc.lo, Lc.lo + Lc.n)
        r = e[:, seg] + Lc.M[c]
        E = r[None] - Lc.M                                               # [nd, 2, n]
        if pre:
            E = E[:, :, 1:] - E[:, :, :-1]
        J = (E ** 2).sum((1, 2))
        d = torch.arange(-maxlag, maxlag + 1, device=J.device)
        J = torch.where((d >= limit[s][0]) & (d <= limit[s][1]), J, torch.full_like(J, float("inf")))
        b = int(torch.argmin(J))
        e[:, seg] = r - Lc.M[b]
        cur[s] = b - maxlag
        lam[s] = Lc.lam
        del Lc, E
    return lam


def errors(src, idx):
    return (src.notes[idx, 1] - np.asarray(src.notes_true, float)[idx, 1]) * 1e3


def stats(err):
    a = np.abs(err)
    return (f"|error| median {np.median(a):.2f} ms, 90 % under {np.quantile(a, 0.9):.2f}, max {a.max():.2f}; within 0.1 / 0.25 / 0.5 / 1 ms: "
            f"{100 * np.mean(a <= 0.1):.0f} / {100 * np.mean(a <= 0.25):.0f} / {100 * np.mean(a <= 0.5):.0f} / {100 * np.mean(a <= 1.0):.0f} %; "
            f"signed median {np.median(err):+.2f} ms (n {len(err)})")


def find(loop, src, w0, t0, w1, log, rounds=3, sweeps=2, maxlag=None, after=None, pre=False, midi=None):
    """The times of the strikes in [w0, w1): `rounds` of (solve, `sweeps` passes of the local search, move). src.notes
    is changed in place (the note moved as a whole); midi: the notes as given (the offsets stay within +-maxlag of
    them). Returns the list of per-round readings."""
    th, dev = loop.th, loop.dev
    maxlag = int(round(0.0125 * SR)) if maxlag is None else maxlag
    after = int(round(0.080 * SR)) if after is None else after
    midi = src.notes.copy() if midi is None else midi
    sus = lambda: sg.effective_ends(src.notes, np.asarray(src.z.get("sustain_t", np.zeros(0)), float), np.asarray(src.z.get("sustain_v", np.zeros(0)), float))
    out = []
    i0 = t0 - w0
    for rd in range(rounds + 1):
        W, a, e, info, t_solve = solved(loop, src, w0, w1)
        P, D = W["P"], W["P"].D
        Tw = w1 - w0
        y = torch.as_tensor(src.y[:, w0:w1], dtype=F64, device=dev)
        lvl = 10 * np.log10(float((e[:, i0:] ** 2).sum() / (y[:, i0:] ** 2).sum()))
        idx = np.asarray(W["idx"])
        ok = np.array([(not W["cont"][s]) and D.on[s] - maxlag - sc.ATT_LEAD >= 0 and D.on[s] + after <= Tw - 2 * NM for s in range(D.S)])
        ss = [int(s) for s in np.argsort(D.on, kind="stable") if ok[s]]
        line = (f"   round {rd}: {int(D.S)} strikes ({len(ss)} searched); solve {info['iters']} it to {float(info['resid'][-1]):.0e}"
                f"{' (alarm)' if info.get('alarm') else ''}, {t_solve:.1f} s; the residual over [t0, w1) {lvl:+.2f} dB re the data")
        if src.notes_true is not None:
            line += "; " + stats(errors(src, idx[ss]))
        if rd == rounds:
            log(line)
            out.append({"round": rd, "lvl": lvl, "idx": idx[ss]})
            sg.drop_window(W, th)
            break
        t_ = time.perf_counter()
        with torch.no_grad():
            cur = {s: 0 for s in ss}
            tot = {s: int(round((src.notes[idx[s], 1] - midi[idx[s], 1]) * SR)) for s in ss}
            limit = {s: (-maxlag - tot[s], maxlag - tot[s]) for s in ss}
            for sw in range(sweeps):
                lam = sweep(P, th, a, e, ss, cur, maxlag, after, limit, pre=pre,
                            check=set(ss[:3]) if (rd == 0 and sw == 0) else None, log=log)
            loop.cache(W, a)
            for s in ss:
                dd = cur[s]
                if dd:
                    j = int(idx[s])
                    src.notes[j, 1:3] += dd / SR
                    src.cache_a[j] = (src.cache_a[j].to(C128) * torch.exp(lam[s].cpu() * dd)).to(src.cache_a[j].dtype)
            lvl2 = 10 * np.log10(float((e[:, i0:] ** 2).sum() / (y[:, i0:] ** 2).sum()))
        src.ends = sus()
        mv = np.array([cur[s] for s in ss]) / SR * 1e3
        log(line)
        log(f"      {sweeps} sweeps in {time.perf_counter() - t_:.1f} s: moved {int(np.sum(mv != 0))} of {len(ss)}, |move| median {np.median(np.abs(mv)):.2f} ms, "
            f"max {np.abs(mv).max():.2f}; the local models' residual after the moves {lvl2:+.2f} dB")
        out.append({"round": rd, "lvl": lvl, "idx": idx[ss]})
        sg.drop_window(W, th)
        del W, P, a, e, y
        gc.collect()
        torch.cuda.empty_cache()
    return out


def setup(dev, log):
    SL.ROWS_OFF, SL.KAPPA, SL.TUNE_SEARCH = True, -5.1, False
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    sources = L.sources_1c()
    th, rp, loop = SL.training_set("rungD", sources, models, damp, dev, log)
    hm = np.load("runs/two_stage/rungD/response.npy").astype(np.float64)
    resp = hm * np.sqrt(2.0 / np.sum(hm[:, :st2.DIRECT] ** 2))
    h = np.zeros(tuple(th.h.shape))
    n_ = min(h.shape[-1], resp.shape[-1])
    h[:, :, :n_] = resp[:, None, :n_]
    with torch.no_grad():
        for n in SL.PER_KEY0:
            getattr(th, n).zero_()
        th.h = torch.as_tensor(h, dtype=F64, device=dev)
    return models, sources, th, loop, hm


def setup_maestro(dev, log, run="rungG"):
    SL.ROWS_OFF, SL.KAPPA, SL.TUNE_SEARCH = True, -5.1, False
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    sources = L.sources_maestro(L.MAESTRO_TRAIN)
    th, rp, loop = SL.training_set(run, sources, models, damp, dev, log)
    return models, sources, th, loop


def spread(v):
    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    return f"median {q[2]:+.2f} ms, quartiles {q[1]:+.2f} / {q[3]:+.2f}, 5-95 % {q[0]:+.2f} / {q[4]:+.2f} (n {len(v)})"


def maestro(a, dev, log, maxlag, after):
    """No true times on MAESTRO. Read: the residual at the MIDI's times and at the found ones; the found offsets'
    spread, by velocity and by key; and a known change: the search started again from the MIDI scattered by N(0, 5 ms)
    (clipped at 12), the same range allowed: the two results should agree where the data places the strike."""
    models, sources, th, loop = setup_maestro(dev, log, a.run)
    wins = L.eval_windows(sources)
    saved = {}
    for i in [int(v) for v in a.pieces.split(",")]:
        src, w0, t0, w1 = wins[i]
        midi = src.notes.copy()
        log(f"-- {src.pid[-24:]} [{t0 / SR:.1f}, {w1 / SR:.1f}) s, MAESTRO under {a.run}")
        src.cache_a = {}
        acc = SL.new_acc()
        SL.window_level(loop, src, w0, t0, w1, acc, log)
        SL.report(acc, log, "the strikes at the MIDI's times")
        set_notes(src, midi)
        res = find(loop, src, w0, t0, w1, log, rounds=a.rounds, sweeps=a.sweeps, maxlag=maxlag, after=after, pre=bool(a.pre), midi=midi)
        fa = src.notes.copy()
        src.cache_a = {}
        acc = SL.new_acc()
        SL.window_level(loop, src, w0, t0, w1, acc, log)
        SL.report(acc, log, "the strikes at the found times")
        idx = res[-1]["idx"]
        off = (fa[idx, 1] - midi[idx, 1]) * 1e3
        vel, key = midi[idx, 3], midi[idx, 0]
        log(f"   the found times less the MIDI's: {spread(off)}; at the range's edge {100 * np.mean(np.abs(off) >= a.maxlag - 0.05):.0f} %")
        for lo, hi in ((0, 40), (40, 60), (60, 80), (80, 128)):
            m = (vel >= lo) & (vel < hi)
            if m.sum() >= 5:
                log(f"      velocity {lo}-{hi}: {spread(off[m])}")
        for lo, hi in ((0, 48), (48, 60), (60, 72), (72, 128)):
            m = (key >= lo) & (key < hi)
            if m.sum() >= 5:
                log(f"      key {lo}-{hi}: {spread(off[m])}")
        rng = np.random.default_rng(7 + i)
        sca = midi.copy()
        eps = np.clip(rng.normal(0, 0.005, len(sca)), -0.012, 0.012)
        sca[:, 1:3] += eps[:, None]
        set_notes(src, sca)
        log("   the same search started from the MIDI scattered by N(0, 5 ms):")
        res2 = find(loop, src, w0, t0, w1, log, rounds=a.rounds, sweeps=a.sweeps, maxlag=maxlag, after=after, pre=bool(a.pre), midi=midi)
        fb = src.notes.copy()
        both = np.intersect1d(idx, res2[-1]["idx"])
        dab = (fb[both, 1] - fa[both, 1]) * 1e3
        d0 = (sca[both, 1] - fa[both, 1]) * 1e3
        ab = np.abs(dab)
        log(f"   the two starts' found times, the scattered start's less the MIDI start's: |difference| median {np.median(ab):.2f} ms, 90 % under "
            f"{np.quantile(ab, 0.9):.2f}; within 0.1 / 0.25 / 0.5 / 1 ms: {100 * np.mean(ab <= 0.1):.0f} / {100 * np.mean(ab <= 0.25):.0f} / "
            f"{100 * np.mean(ab <= 0.5):.0f} / {100 * np.mean(ab <= 1.0):.0f} % (n {len(both)}); before the search the scattered start "
            f"sat |{np.median(np.abs(d0)):.2f}| ms (median) from the MIDI start's result")
        v2 = midi[both, 3]
        for lo, hi in ((0, 40), (40, 60), (60, 80), (80, 128)):
            m = (v2 >= lo) & (v2 < hi)
            if m.sum() >= 5:
                log(f"      velocity {lo}-{hi}: |difference| median {np.median(ab[m]):.2f} ms, within 0.5 ms {100 * np.mean(ab[m] <= 0.5):.0f} % (n {int(m.sum())})")
        saved[src.pid] = {"idx": idx, "midi": midi, "found": fa, "idx2": res2[-1]["idx"], "scattered": sca, "found2": fb}
        set_notes(src, midi)
    if a.save:
        np.save(os.path.join(OUT, a.save), saved, allow_pickle=True)


def set_notes(src, notes):
    src.notes = np.asarray(notes, float).copy()
    src.ends = sg.effective_ends(src.notes, np.asarray(src.z.get("sustain_t", np.zeros(0)), float), np.asarray(src.z.get("sustain_v", np.zeros(0)), float))
    src.cache_a = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="own", choices=("own", "left", "maestro"))
    ap.add_argument("--run", default="rungG", help="maestro: the fit whose numbers are used")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--after", type=float, default=80.0, help="ms after the onset in the local window")
    ap.add_argument("--maxlag", type=float, default=12.5, help="ms")
    ap.add_argument("--pre", type=int, default=0)
    ap.add_argument("--start", default="midi", choices=("midi", "true"), help="the times the search starts from")
    ap.add_argument("--pieces", default="0,2")
    ap.add_argument("--save", default="")
    ap.add_argument("--pitch", type=float, default=0.0, help="own/left: the model's pitch moved by this many cents (a handicap)")
    ap.add_argument("--att", type=float, default=0.0, help="own/left: the model's attack gains moved by this many dB (a handicap; -200: none)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(OUT, "log.txt"))
    log(f"== the strikes' times by the local search: case {a.case}, start {a.start}, {a.rounds} rounds of {a.sweeps} sweeps, "
        f"+-{a.maxlag} ms, the window to {a.after:.0f} ms after the onset, {'first differences' if a.pre else 'white'} ==")
    maxlag, after = int(round(a.maxlag * 1e-3 * SR)), int(round(a.after * 1e-3 * SR))
    if a.case == "maestro":
        maestro(a, dev, log, maxlag, after)
        return
    models, sources, th, loop, hm = setup(dev, log)
    wins = L.eval_windows(sources)
    if a.pitch or a.att:
        log(f"   handicaps: the model's pitch {a.pitch:+.1f} c, its attack gains {a.att:+.0f} dB")
        with torch.no_grad():
            th.att_logg += a.att * np.log(10) / 20
    saved = {}
    for i in [int(v) for v in a.pieces.split(",")]:
        src, w0, t0, w1 = wins[i]
        midi = src.notes.copy()
        true = np.asarray(src.notes_true, float).copy()
        if a.pitch:
            src.pp["pitch"] = src.pp["pitch"] + a.pitch
        if a.case == "own":
            set_notes(src, true)
            loop.use(src)
            x = R.player_x(th, src, models, dev)
            yy = R.through_path(th.h, src.pp["gain"], x, src.T_data)
            del x
            torch.cuda.empty_cache()
        else:
            x = sf.read(os.path.join("data/pianoteq/steinway_d_dry_music/audio", src.pid + ".flac"), dtype="float64")[0]
            yy = np.stack([oaconvolve(x[:, 0], hm[c])[:len(x)] for c in range(2)])
        yp = np.zeros_like(src.y)
        yp[:, :yy.shape[1]] = yy
        src.y = yp
        log(f"-- {src.pid[-24:]} [{t0 / SR:.1f}, {w1 / SR:.1f}) s, the data: {'the player at the true times through the planted room' if a.case == 'own' else 'the render (left channel) through the planted room'}")
        set_notes(src, true)
        acc = SL.new_acc()
        SL.window_level(loop, src, w0, t0, w1, acc, log)
        SL.report(acc, log, "the strikes at the true times")
        set_notes(src, midi)
        acc = SL.new_acc()
        SL.window_level(loop, src, w0, t0, w1, acc, log)
        SL.report(acc, log, "the strikes at the MIDI times as given")
        set_notes(src, midi if a.start == "midi" else true)
        res = find(loop, src, w0, t0, w1, log, rounds=a.rounds, sweeps=a.sweeps, maxlag=maxlag, after=after, pre=bool(a.pre),
                   midi=midi if a.start == "midi" else true)
        found = src.notes.copy()
        src.cache_a = {}
        acc = SL.new_acc()
        SL.window_level(loop, src, w0, t0, w1, acc, log)
        SL.report(acc, log, "the strikes at the found times")
        idx = res[-1]["idx"]
        e0, e1 = (midi[idx, 1] - true[idx, 1]) * 1e3, (found[idx, 1] - true[idx, 1]) * 1e3
        near = np.array([np.sum(np.abs(true[:, 1] - true[j, 1]) < 0.030) > 1 for j in idx])
        log(f"   the times against the true ones: as given {stats(e0)}")
        log(f"      found: {stats(e1)}")
        for nm, m in (("another strike within 30 ms", near), ("none within 30 ms", ~near)):
            if m.any():
                log(f"      found, {nm}: {stats(e1[m])}")
        saved[src.pid] = {"idx": idx, "midi": midi, "true": true, "found": found}
    if a.save:
        np.save(os.path.join(OUT, a.save), saved, allow_pickle=True)


if __name__ == "__main__":
    main()

"""The opening reading of scripts/shoot.py on Pianoteq's render (check 1 of 2026-12-09, the owner's "run them both").

The four pieces of rung H as Pianoteq rendered them dry (data/pianoteq/steinway_d_dry_music), set up as the Pianoteq
known-answer runs were (two_stage/level and two_stage/onsets, read from scripts/stage2_level.py and
scripts/stage2_onsets.py): the render's LEFT channel (the bank's tables were fitted on the left channel) through rung
D's one planted response, the model at the truth (the scaffold with rung D's fit's noise model, the per-key offsets
zero, the planted response as the path), rows out, log kappa -5.1, the strikes at the MIDI's times (the render's own).
The per-piece numbers (gain, pitch, noise) are rung D's first piece's, as two_stage/level used for its excerpts
(decision). The segments and cuts are runs/shoot/read1/cuts.npy's; the stretch ahead is 2 s (read1: 1 s).

    python scripts/shoot_pt.py read  --out runs/shoot/read_pt
    python scripts/shoot_pt.py table --out runs/shoot/read_pt [--recs runs/shoot/read1/cuts.npy]
"""
import argparse, gc, os, sys, time
import numpy as np, torch
sys.path.insert(0, "scripts")
import soundfile as sf
from scipy.signal import oaconvolve
import shoot as S0
import stage2_level as SL
from stage2_level import L, sg, sc, st2, r1, R
from pianonn import stage2_rows as rw

SR, NM, F64 = st2.SR, st2.NM, torch.float64
EDGES_MS = (-200, 0, 50, 100, 200, 400, 700, 1000, 1500, 2000)
BANDS = S0.BANDS
PT = "data/pianoteq/steinway_d_dry_music"
q = S0.q


def setup(a, dev, log, ranges=None):
    SL.ROWS_OFF, SL.KAPPA = True, a.kappa
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    hm = np.load("runs/two_stage/rungD/response.npy").astype(np.float64)          # [2, HL]
    sources = []
    for pid in L.MAESTRO_TRAIN:
        x = sf.read(os.path.join(PT, "audio", pid + ".flac"), dtype="float64")[0]
        y = np.stack([oaconvolve(x[:, 0], hm[c])[:len(x)] for c in range(2)])
        z = dict(np.load(os.path.join(PT, "midi", pid + ".npz")))
        sources.append(sg.Source(pid, y, z["notes"].astype(np.float64), z))
    th, rp, loop, S = SL.load_fit("runs/two_stage/rungD/fit.pt", sources, models, damp, dev, log)
    resp = hm * np.sqrt(2.0 / np.sum(hm[:, :st2.DIRECT] ** 2))
    h = np.zeros(tuple(th.h.shape))
    n_ = min(h.shape[-1], resp.shape[-1])
    h[:, :, :n_] = resp[:, None, :n_]
    with torch.no_grad():
        for n in SL.PER_KEY0:
            getattr(th, n).zero_()
        th.h = torch.as_tensor(h, dtype=F64, device=dev)
    ps = S["pieces"][0]
    t_ = time.perf_counter()
    import types
    import night1 as N1                    # its references in chunks, columns cut at 50 dB (a whole-piece build of the
    stub = types.SimpleNamespace(th=th, dev=dev, models=models, rp=rp, loop=loop)      # dense piece ran over 10 min)
    for i, s in enumerate(sources):
        s.pp = {n: ps[n].to(dev).clone() for n in L.PER_PIECE}
        rngs = [r for (pi, r) in ranges if pi == i] if ranges is not None else None
        if rngs is not None and not rngs:
            continue
        loop.use(s)
        cut0, sc.CUT, sg.strike_chunks_fast = sc.CUT, N1.REF_CUT, N1._scf_big
        try:
            N1.Night.references_chunked(stub, s, rngs)
        finally:
            sc.CUT, sg.strike_chunks_fast = cut0, N1._scf
        torch.cuda.empty_cache()
        log(f"   {s.pid[-24:]}: {s.T / SR:.0f} s, {len(s.notes)} notes; its references built ({time.perf_counter() - t_:.0f} s so far)")
    return models, sources, th, rp, loop


def cut_solve(loop, src, w0, c, w1, maxiter):
    """As shoot.cut_solve under the plain loop: the strikes after c have no data and a zero prior mean, so their solved
    amplitudes are zero; set to zero exactly."""
    th, dev = loop.th, loop.dev
    Tw = w1 - w0
    W = sg.build_window(src, w0, w1, Tw, 0, (c - w0) // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
    S0.setup_window(W, th, dev, cut=c - w0)
    keep, src.cache_a = src.cache_a, {}
    a, info = loop.solve(W, maxiter=maxiter)
    src.cache_a = keep
    D = W["P"].D
    fut = torch.zeros(a.shape[0], dtype=torch.bool, device=dev)
    for s in range(D.S):
        if not W["cont"][s] and D.on[s] >= c - w0:
            fut[int(D.off[s]):int(D.off[s + 1])] = True
    a = torch.where(fut, torch.zeros_like(a), a)
    return W, a, info, fut


def energies(sigs, c_rel, dev):
    keep, S0.EDGES_MS = S0.EDGES_MS, EDGES_MS
    try:
        return S0.energies(sigs, c_rel, dev)
    finally:
        S0.EDGES_MS = keep


def cmd_read(a):
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(a.out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "log.txt"))
    ref = list(np.load(a.cuts_from, allow_pickle=True))
    plan = {}
    for r in ref:
        plan.setdefault((int(r["piece"]), int(r["s0"])), []).append(int(r["c"]))
    keys = sorted(plan)
    if a.max_seg:
        keys = [keys[i] for i in np.linspace(0, len(keys) - 1, a.max_seg).astype(int)]
    ahead = q(EDGES_MS[-1] * 1e-3) + 2 * NM
    log(f"== the reading on Pianoteq's render (left channel through rung D's planted response; the model at the truth, rows out, log kappa "
        f"{a.kappa}); the segments and cuts of {a.cuts_from}: {len(keys)} segments, {sum(len(plan[k]) for k in keys)} cuts; {EDGES_MS[-1] / 1e3:.0f} s "
        f"ahead; cold solves to {a.tol:g}, cap {a.maxiter} ==")
    models, sources, th, rp, loop = setup(a, dev, log, [(pi, (s0, s0 + q(a.seg))) for pi, s0 in keys] if a.max_seg else None)
    path = os.path.join(a.out, "cuts.npy")
    recs = list(np.load(path, allow_pickle=True)) if os.path.exists(path) else []
    done = {(r["piece"], r["s0"]) for r in recs}
    t_all = time.perf_counter()
    for si, (pi, s0) in enumerate(keys):
        if (pi, s0) in done:
            continue
        src = sources[pi]
        loop.use(src)
        w1 = min(s0 + q(a.seg), src.T // NM * NM)
        Tw = w1 - s0
        if Tw < q(12.0):
            continue
        t_ = time.perf_counter()
        W = sg.build_window(src, s0, w1, Tw, 0, Tw // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
        if W["P"].D.S == 0:
            sg.drop_window(W, th)
            continue
        sg.window_setup(W, th, dev)
        keep, src.cache_a = src.cache_a, {}
        af, inf = loop.solve(W, maxiter=a.maxiter)
        src.cache_a = keep
        with torch.no_grad():
            sg.apply(W["P"], th, W["var"])
            m_full = S0.render(W["P"], af, Tw, extra=True)
        sg.drop_window(W, th)
        del W, af
        gc.collect(); torch.cuda.empty_cache()
        y_all = torch.as_tensor(src.y[:, s0:w1], dtype=F64, device=dev)
        lvl = 10 * np.log10(float(((y_all - m_full) ** 2).sum() / (y_all ** 2).sum()))
        log(f"   seg {si + 1}/{len(keys)} piece {pi} {s0 / SR:.1f} s: all-at-once {inf['iters']} it to {inf['resid'][-1]:.1e}, leaves {lvl:+.1f} dB, "
            f"{time.perf_counter() - t_:.1f} s")
        notes = np.asarray(src.notes, float)
        for c in plan[(pi, s0)]:
            w1c = c + ahead
            if w1c > w1:
                log(f"      cut {c / SR:7.2f} s: left out (the 2 s ahead pass the segment's end)")
                continue
            t_ = time.perf_counter()
            W, av, info, fut = cut_solve(loop, src, s0, c, w1c, a.maxiter)
            t_solve = time.perf_counter() - t_
            P = W["P"]
            Twc = w1c - s0
            with torch.no_grad():
                sg.apply(P, th, W["var"])
                carry = S0.render(P, av, Twc)
            y = y_all[:, :Twc]
            mf = m_full[:, :Twc]
            E = energies([y, y - carry, y - mf, carry, mf], c - s0, dev)
            on = notes[:, 1] * SR - c
            off = notes[:, 2] * SR - c
            n_on = [int(((on >= 0) & (on < e * 1e-3 * SR)).sum()) for e in EDGES_MS[1:]]
            n_off = [int(((off >= 0) & (off < e * 1e-3 * SR)).sum()) for e in EDGES_MS[1:]]
            recs.append({"piece": pi, "s0": s0, "c": c, "E": E, "n_on": n_on, "n_off": n_off,
                         "n_before": int(((on >= -0.1 * SR) & (on < 0)).sum()), "iters": info["iters"], "resid": info["resid"][-1],
                         "sec": t_solve, "strikes": int(P.D.S), "sounding": int((~fut).sum()), "full_iters": inf["iters"],
                         "edges": EDGES_MS, "sigs": ("y", "carry", "all-at-once", "m_carry", "m_full")})
            d = lambda i, j: 10 * np.log10(E[i, 3, j] / max(E[0, 3, j], 1e-30))
            log(f"      cut {c / SR:7.2f} s: {P.D.S} strikes, solve {info['iters']} it to {info['resid'][-1]:.1e} in {t_solve:.1f} s; onsets in the next "
                f"1 s {n_on[6]}; before the cut {d(1, 0):+.1f} dB (all-at-once {d(2, 0):+.1f}); carried at 100-200 ms {d(1, 3):+.1f} (all-at-once "
                f"{d(2, 3):+.1f}), at 700-1000 ms {d(1, 6):+.1f} ({d(2, 6):+.1f})")
            sg.drop_window(W, th)
            del W, P, av, carry
            gc.collect(); torch.cuda.empty_cache()
        np.save(path, np.array(recs, dtype=object), allow_pickle=True)
    log(f"   done: {len(recs)} cuts, {(time.perf_counter() - t_all) / 60:.1f} min")
    table(recs, log, "Pianoteq")


def unify(recs):
    """(E [n, 5, band, bin] as (y, carried error, all-at-once error, carried, all-at-once model or nan), edges)."""
    E = np.stack([r["E"] for r in recs])
    if "edges" in recs[0]:
        return E, tuple(recs[0]["edges"])
    return np.stack([E[:, 0], E[:, 1], E[:, 5], E[:, 6], np.full_like(E[:, 0], np.nan)], 1), S0.EDGES_MS     # shoot.py's records


def table(recs, log, label):
    E, edges = unify(recs)
    nb_ = len(edges) - 1
    n_on = np.array([r["n_on"] for r in recs])[:, :nb_]       # onsets in [0, the bin's end)
    n_off = np.array([r["n_off"] for r in recs])[:, :nb_]
    nb = np.array([r["n_before"] for r in recs])
    it = np.array([r["iters"] for r in recs]); sec = np.array([r["sec"] for r in recs])
    bins = [f"{edges[i]}..{edges[i + 1]}" for i in range(nb_)]
    dur = np.diff(np.array(edges)) * 1e-3
    bn = ["0-500", "500-2000", "2000-12000", "all"]
    db = lambda num, den: 10 * np.log10(num.sum(0) / max(den.sum(0), 1e-30))
    log(f"== {label}: {len(recs)} cuts; the cut solves: iterations median {np.median(it):.0f} (90 % {np.percentile(it, 90):.0f}, max {it.max()}), "
        f"{np.median(sec):.1f} s median; dB: error over the take's energy pooled over the cuts, by time from the cut (ms) ==")

    def rows(mask, title, b):
        ms = [mask(j) for j in range(nb_)]
        log(f"   {title} (band {bn[b]})")
        log("      " + f"{'bin':<24}" + " ".join(f"{x:>10}" for x in bins))
        log("      " + f"{'n':<24}" + " ".join(f"{int(m.sum()):>10}" for m in ms))
        for name, i in (("carried: error", 1), ("all-at-once: error", 2), ("carried's level re take", 3)):
            log("      " + f"{name:<24}" + " ".join((f"{db(E[m, i, b, j], E[m, 0, b, j]):>+10.1f}" if m.any() else f"{'nan':>10}")
                                                    for j, m in enumerate(ms)))

    one = np.ones(len(recs), bool)
    strict = lambda j: one if j == 0 else n_on[:, j] == 0
    for b in (3, 0, 1, 2):
        rows(lambda j: strict(j) & (nb == 0) if j else nb == 0, "strict class: no onset from 100 ms before the cut to the bin's end", b)
    rows(strict, "no onset from the cut to the bin's end (an onset in the 100 ms before allowed)", 3)
    rows(lambda j: one, "every cut (strikes after the cut included: the carried holds none of them)", 3)
    for last in range(4, nb_):
        m = (n_on[:, last] == 0) & (nb == 0)
        if m.sum() < 5:
            continue
        log(f"   the same {int(m.sum())} cuts through time: no onset from 100 ms before the cut to {edges[last + 1]} ms; releases in that span on "
            f"{int((n_off[m, last] > 0).sum())} of them")
        for b in (3, 0, 1):
            log(f"      band {bn[b]:<18}" + " ".join(f"{x:>10}" for x in bins[:last + 1]))
            ref, refc = E[m, 0, b, 0].sum() / dur[0], E[m, 3, b, 0].sum() / dur[0]
            log("      " + f"{'take level re -200..0':<24}" + " ".join(f"{10 * np.log10(E[m, 0, b, j].sum() / dur[j] / ref):>+10.1f}" for j in range(last + 1)))
            log("      " + f"{'carried level re -200..0':<24}" + " ".join(f"{10 * np.log10(E[m, 3, b, j].sum() / dur[j] / refc):>+10.1f}" for j in range(last + 1)))
            log("      " + f"{'carried: error':<24}" + " ".join(f"{db(E[m, 1, b, j], E[m, 0, b, j]):>+10.1f}" for j in range(last + 1)))
            log("      " + f"{'all-at-once: error':<24}" + " ".join(f"{db(E[m, 2, b, j], E[m, 0, b, j]):>+10.1f}" for j in range(last + 1)))
        pc = lambda i, j: np.median(10 * np.log10(E[m, i, 3, j] / np.maximum(E[m, 0, 3, j], 1e-30)))
        log("      per cut medians (all bands): carried error " + " ".join(f"{pc(1, j):+6.1f}" for j in range(last + 1)) + " | all-at-once " +
            " ".join(f"{pc(2, j):+6.1f}" for j in range(last + 1)))


def cmd_table(a):
    log = L.logger(os.path.join(a.out, "table.txt"))
    recs = list(np.load(a.recs or os.path.join(a.out, "cuts.npy"), allow_pickle=True))
    table(recs, log, a.label or (a.recs or a.out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default="runs/shoot/read_pt")
    ap.add_argument("--cuts_from", default="runs/shoot/read1/cuts.npy")
    ap.add_argument("--recs", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--kappa", type=float, default=-5.1)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--maxiter", type=int, default=1500)
    ap.add_argument("--seg", type=float, default=26.0)
    ap.add_argument("--max_seg", type=int, default=0)
    a = ap.parse_args()
    {"read": cmd_read, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()

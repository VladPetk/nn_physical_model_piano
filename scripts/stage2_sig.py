"""The strike's signature and its time, from the music (the owner's go, 2026-12-04; runs/two_stage/rungH).

    python scripts/stage2_sig.py pass      # every training strike's solved amplitudes at the MIDI's times -> pass0/
    python scripts/stage2_sig.py phases    # do a key's strikes share a phase pattern? (CPU/GPU, from pass0)

pass: rung G's fit on its four pieces, the rows out of the weights and log kappa -5.1 (the amplitudes left to the
data, as the level and onset readings), windows of 25 s every 20 s; a strike is kept from the window where its onset
lies in the first 20 s (so it has 5 s or the piece's end after it); continuations are not kept. Saved per strike: the
piece, the note's index, key, velocity, the MIDI onset (s), the onset's sample, the soft pedal at the onset, the
amplitudes [K] (the design's order: the modes sorted by decay rate) and, per piece and key, the modes' rates per
sample as the window used them (tuning, inharmonicity, shifts, the piece's pitch) and their clusters (partials).

phases: a strike that happens d later has every mode's amplitude turned by exp(lam d). Per strike the partial's value
at the onset moved by d is Z_c(d) = sum over the cluster's modes of a_j exp(lam_j d). Two strikes of one key at
near velocities share a phase pattern if for some relative shift their partials' phases agree:
    rho = max over d of | sum_c w_c u_c conj(u'_c(d)) | / sum_c w_c,   u = Z / |Z|,  w_c = min(|Z_c|, |Z'_c|)
The floor: the same with the second strike's partials turned by independent random phases (the same partials, the
same weights, the same range of d). Read by key range and by the partials' band.
"""
import argparse, gc, os, sys, time
import numpy as np, torch
sys.path.insert(0, "scripts")
import stage2_level as SL
from stage2_level import L, sg, sc, st2, r1, SR, F64

NM = st2.NM
OUT = "runs/two_stage/rungH"
C128 = torch.complex128


def setup_maestro(dev, log, run="rungG"):
    SL.ROWS_OFF, SL.KAPPA, SL.TUNE_SEARCH = True, -5.1, False
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    sources = L.sources_maestro(L.MAESTRO_TRAIN)
    th, rp, loop = SL.training_set(run, sources, models, damp, dev, log)
    return models, sources, th, loop


def soft_at(z, t):
    st_, sv = np.asarray(z.get("soft_t", np.zeros(0)), float), np.asarray(z.get("soft_v", np.zeros(0)), float)
    if not len(st_):
        return np.zeros(len(t))
    i = np.searchsorted(st_, t, side="right") - 1
    return np.where(i >= 0, sv[np.clip(i, 0, len(sv) - 1)], 0.0)


def cmd_pass(a, dev, log):
    out = os.path.join(OUT, "pass0")
    os.makedirs(out, exist_ok=True)
    models, sources, th, loop = setup_maestro(dev, log, a.run)
    hop, seg = int(20 * SR) // NM * NM, int(25 * SR) // NM * NM
    t_all = time.perf_counter()
    for pi, src in enumerate(sources):
        if a.pieces and pi not in [int(v) for v in a.pieces.split(",")]:
            continue
        rec = {"pid": src.pid, "note": [], "key": [], "vel": [], "t_midi": [], "on": [], "amp": [], "lam": {}, "cluster": {},
               "win": []}
        src.cache_a = {}
        w0 = 0
        while w0 < src.T - NM:
            w1 = min(w0 + seg, src.T)
            last = w1 >= src.T
            t_ = time.perf_counter()
            loop.use(src)
            Tw = w1 - w0
            W = sg.build_window(src, w0, w1, Tw, 0, Tw // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
            D = W["D"]
            if D.S == 0:
                sg.drop_window(W, th)
                w0 += hop
                continue
            sg.window_setup(W, th, dev)
            src.cache_a = {}                                   # no warm start: each window's solve is its own
            av, info = loop.solve(W, maxiter=a.maxiter)
            P = W["P"]
            with torch.no_grad():
                sg.apply(P, th, W["var"])
                P._add_extra = True
                try:
                    M = P.A(av).to(F64)
                finally:
                    P._add_extra = False
                Y = P.Y0.to(F64)
                lvl = 10 * np.log10(float(((Y - M) ** 2).sum() / (Y ** 2).sum()))
            ac = av[:D.N].detach().to(C128).cpu().numpy()
            keep = 0
            for s in range(D.S):
                if W["cont"][s] or (not last and D.on[s] >= hop):
                    continue
                k = int(D.key[s])
                j = int(W["idx"][s])
                rec["note"].append(j); rec["key"].append(k); rec["vel"].append(int(D.vel[s]))
                rec["t_midi"].append(float(src.notes[j, 1])); rec["on"].append(int(D.on[s]) + w0)
                rec["amp"].append(ac[int(D.off[s]):int(D.off[s + 1])].copy())
                if k not in rec["lam"]:
                    rec["lam"][k] = P.st.lam[k].detach().to(C128).cpu().numpy()
                    rec["cluster"][k] = np.asarray(D.kd[k]["cluster"]).copy()
                keep += 1
            rec["win"].append((w0, w1, int(D.S), info["iters"], float(info["resid"][-1]), lvl))
            log(f"   {src.pid[-24:]} [{w0 / SR:6.1f}, {w1 / SR:6.1f}) s: {int(D.S)} strikes ({int(np.sum(W['cont']))} continued), {keep} kept; "
                f"solve {info['iters']} it to {float(info['resid'][-1]):.0e}; the residual {lvl:+.1f} dB re the data; {time.perf_counter() - t_:.1f} s")
            sg.drop_window(W, th)
            del W, P, M, Y, av
            gc.collect()
            torch.cuda.empty_cache()
            if last:
                break
            w0 += hop
        n = np.asarray(rec["t_midi"])
        rec["soft"] = soft_at(src.z, n)
        np.save(os.path.join(out, f"piece{pi}.npy"), rec, allow_pickle=True)
        log(f"   {src.pid[-24:]}: {len(rec['note'])} strikes of {len(src.notes)} notes saved; soft pedal down at {int(np.sum(rec['soft'] >= 64))} of them")
    log(f"   (pass: {time.perf_counter() - t_all:.0f} s)")


# ---------------------------------------------------------------- the phases

def load_pass(run_dir=None):
    """{key: list of strikes (dict: piece, note, vel, t_midi, on, amp, soft)}, {(piece, key): lam}, {key: cluster}."""
    d = os.path.join(run_dir or OUT, "pass0")
    by, lam, clu = {}, {}, {}
    for fn in sorted(os.listdir(d)):
        if not fn.startswith("piece"):
            continue
        r = np.load(os.path.join(d, fn), allow_pickle=True).item()
        pi = int(fn[5:-4])
        for i in range(len(r["note"])):
            k = r["key"][i]
            by.setdefault(k, []).append({"piece": pi, "note": r["note"][i], "vel": r["vel"][i], "t_midi": r["t_midi"][i],
                                         "on": r["on"][i], "amp": r["amp"][i], "soft": float(r["soft"][i])})
        for k, v in r["lam"].items():
            lam[(pi, k)] = v
            clu[k] = r["cluster"][k]
    return by, lam, clu


def partial_values(amp, lam, clu, d):
    """Z [nd, C]: the partials' values at the onset moved by d samples (d [nd]); amp, lam [K]; clu [K] cluster ids.
    Also the clusters' mean frequency (Hz, weighted by |a|^2)."""
    ids = np.unique(clu)
    rot = amp[None, :] * torch.exp(lam[None, :] * d[:, None])            # [nd, K]
    Z = torch.stack([rot[:, torch.as_tensor(clu == c)].sum(1) for c in ids], 1)
    return Z


def cluster_freq(lam, clu):
    f = lam.imag * SR / (2 * np.pi)
    return np.array([float(np.mean(f[clu == c])) for c in np.unique(clu)])


def cmd_phases(a, dev, log):
    by, lam, clu = load_pass()
    rng = np.random.default_rng(0)
    maxd = int(round(a.maxlag * 2e-3 * SR))                              # the relative shift of two strikes
    dgrid = torch.arange(-maxd * 4, maxd * 4 + 1, dtype=torch.float64, device=dev) / 4.0
    bands = (("all", 0, 1e9), ("under 1 kHz", 0, 1000), ("1-3 kHz", 1000, 3000), ("over 3 kHz", 3000, 1e9))
    ranges = ((21, 36), (36, 48), (48, 60), (60, 72), (72, 84), (84, 109))
    res = {(r, b[0]): [] for r in ranges for b in bands}
    nkeys = 0
    t_ = time.perf_counter()
    for k in sorted(by):
        S = [s for s in by[k] if s["soft"] < 64]
        if len(S) < 6:
            continue
        nkeys += 1
        vel = np.array([s["vel"] for s in S])
        pairs = []
        for i in range(len(S)):
            near = np.nonzero((np.abs(vel - vel[i]) <= a.dvel) & (np.arange(len(S)) > i))[0]
            for j in near:
                pairs.append((i, int(j)))
        if len(pairs) > a.maxpairs:
            pairs = [pairs[i] for i in rng.choice(len(pairs), a.maxpairs, replace=False)]
        fc = cluster_freq(lam[(S[0]["piece"], k)], clu[k])
        Z0 = {}
        for i in set(p[0] for p in pairs) | set(p[1] for p in pairs):
            s = S[i]
            Z0[i] = (torch.as_tensor(s["amp"], device=dev), torch.as_tensor(lam[(s["piece"], k)], device=dev))
        rg = next(r for r in ranges if r[0] <= k < r[1])
        for i, j in pairs:
            za = partial_values(Z0[i][0], Z0[i][1], clu[k], torch.zeros(1, dtype=torch.float64, device=dev))[0]     # [C]
            zb = partial_values(Z0[j][0], Z0[j][1], clu[k], dgrid)                                                  # [nd, C]
            ua = za / (za.abs() + 1e-300)
            ub = zb / (zb.abs() + 1e-300)
            w = torch.minimum(za.abs()[None, :], zb.abs())
            ph = torch.as_tensor(np.exp(2j * np.pi * rng.random(len(fc))), device=dev)
            for bn, lo, hi in bands:
                m = torch.as_tensor((fc >= lo) & (fc < hi), device=dev)
                if int(m.sum()) < 4:
                    continue
                ww = w[:, m]
                wn = ww.sum(1) + 1e-300
                rho = float(((ww * ua[None, m] * torch.conj(ub[:, m])).sum(1).abs() / wn).max())
                nul = float(((ww * ua[None, m] * torch.conj(ub[:, m] * ph[None, m])).sum(1).abs() / wn).max())
                res[(rg, bn)].append((rho, nul, int(m.sum()), k))
    log(f"== the phases of a key's strikes, pairs within {a.dvel} velocity units, the relative shift within +-{2 * a.maxlag:.0f} ms "
        f"(steps of 1/4 sample), {nkeys} keys with 6 strikes or more (the soft pedal up); {time.perf_counter() - t_:.0f} s ==")
    log("   per key range and band: the pairs' coherence at the best shift (median, quartiles) | the floor (the second strike's "
        "partials turned by random phases: median, 95 %) | pairs over the floor's 95 % | partials per pair (median) | pairs, keys")
    for r in ranges:
        for bn, _, _ in bands:
            v = np.array(res[(r, bn)])
            if len(v) < 20:
                continue
            q = np.quantile(v[:, 0], [0.25, 0.5, 0.75])
            n95 = np.quantile(v[:, 1], 0.95)
            log(f"      keys {r[0]}-{r[1] - 1}, {bn:11s}: {q[1]:.2f} ({q[0]:.2f}, {q[2]:.2f}) | {np.median(v[:, 1]):.2f}, {n95:.2f} | "
                f"{100 * np.mean(v[:, 0] > n95):3.0f} % | {np.median(v[:, 2]):.0f} | {len(v)}, {len(np.unique(v[:, 3]))}")
    np.save(os.path.join(OUT, "pass0", "phase_pairs.npy"), {f"{r[0]}-{r[1]}|{b}": np.array(v) for (r, b), v in res.items()}, allow_pickle=True)


# ---------------------------------------------------------------- the pattern and the offsets per key

def strike_phasors(S, lam, clu_k, k, dgrid, dev):
    """U [n, nd, C] unit phasors of the partials' values at the onset moved by d; w [n, C] the partials' weights
    (their magnitude at d = 0 over the strike's sum)."""
    U, Wt = [], []
    for s in S:
        Z = partial_values(torch.as_tensor(s["amp"], device=dev), torch.as_tensor(lam[(s["piece"], k)], device=dev), clu_k, dgrid)
        U.append((Z / (Z.abs() + 1e-300)).to(torch.complex64))
        z0 = Z[len(dgrid) // 2].abs()
        Wt.append((z0 / (z0.sum() + 1e-300)).to(torch.float32))
    return torch.stack(U), torch.stack(Wt)


LAM_T = 0.02


def align(U, Wt, dgrid, sig, lam_t=None, iters=10, ref=0, sel=None):
    """Alternate: each strike's offset = the d where its phases best match the pattern (less lam_t (d / sig)^2), the
    pattern = the weighted mean phasor per partial at the offsets; the offsets' median held at 0 (the gauge).
    sel: the strikes the pattern is made from (all are aligned). Returns (index into dgrid [n], pattern [C],
    rho [n] the match at the offset with the strike itself left out of the pattern where it is in sel)."""
    n, nd, C = U.shape
    c0 = nd // 2
    pen = (LAM_T if lam_t is None else lam_t) * (dgrid / sig) ** 2
    sel = torch.ones(n, dtype=torch.bool, device=U.device) if sel is None else sel
    m = U[ref, c0].clone()
    di = torch.full((n,), c0, device=U.device)
    ar = torch.arange(n, device=U.device)
    for it in range(iters):
        sc_ = torch.real(torch.einsum("sdc,sc,c->sd", U, Wt.to(U.dtype), torch.conj(m))) - pen[None, :].to(torch.float32)
        di = torch.argmax(sc_, 1)
        med = int(torch.median(di[sel])) - c0
        di = torch.clamp(di - med, 0, nd - 1)
        Us = U[ar, di]                                                  # [n, C]
        num = (Wt[sel].to(U.dtype) * Us[sel]).sum(0)
        den = Wt[sel].sum(0) + 1e-12
        m = num / den
    Us = U[ar, di]
    num = (Wt[sel].to(U.dtype) * Us[sel]).sum(0)
    den = Wt[sel].sum(0)
    insel = sel.to(U.dtype)[:, None]
    mloo = (num[None, :] - insel * Wt.to(U.dtype) * Us) / (den[None, :] - insel.real * Wt + 1e-12)
    rho = torch.real((Wt.to(U.dtype) * Us * torch.conj(mloo)).sum(1))
    return di, m, rho


def cmd_align(a, dev, log):
    by, lam, clu = load_pass()
    rng = np.random.default_rng(1)
    ml = int(round(a.maxlag * 1e-3 * SR))
    dgrid = torch.arange(-ml * 4, ml * 4 + 1, dtype=torch.float64, device=dev) / 4.0
    sig = 4e-3 * SR
    ranges = ((21, 36), (36, 48), (48, 60), (60, 72), (72, 84), (84, 109))
    rows = []
    out = {}
    t_ = time.perf_counter()
    for k in sorted(by):
        S = [s for s in by[k] if s["soft"] < 64] if not a.soft else by[k]
        if len(S) < a.minn:
            continue
        if len(S) > a.maxn:
            S = [S[i] for i in np.sort(rng.choice(len(S), a.maxn, replace=False))]
        n = len(S)
        U, Wt = strike_phasors(S, lam, clu[k], k, dgrid, dev)
        best = None
        for ref in rng.choice(n, min(4, n), replace=False):
            di, m, rho = align(U, Wt, dgrid, sig, ref=int(ref))
            if best is None or float(rho.mean()) > float(best[2].mean()):
                best = (di, m, rho)
        di, m, rho = best
        # the floor: the same strikes with every partial turned by its own random phase per strike, aligned the same way
        ph = torch.as_tensor(np.exp(2j * np.pi * rng.random((n, 1, U.shape[2]))), device=dev).to(U.dtype)
        _, _, rho0 = align(U * ph, Wt, dgrid, sig, ref=0)
        # two halves: a pattern from each, every strike aligned to both; the two offsets differ by a constant if the
        # pattern is the key's
        perm = rng.permutation(n)
        hA = torch.zeros(n, dtype=torch.bool, device=dev); hA[torch.as_tensor(perm[:n // 2], device=dev)] = True
        dA, mA, _ = align(U, Wt, dgrid, sig, ref=int(perm[0]), sel=hA)
        dB, mB, _ = align(U, Wt, dgrid, sig, ref=int(perm[-1]), sel=~hA)
        dd = ((dgrid[dA] - dgrid[dB]) / SR * 1e3).cpu().numpy()
        dd = dd - np.median(dd)
        d0A, _, _ = align(U * ph, Wt, dgrid, sig, ref=int(perm[0]), sel=hA)      # the halves' floor: random phases
        d0B, _, _ = align(U * ph, Wt, dgrid, sig, ref=int(perm[-1]), sel=~hA)
        dd0 = ((dgrid[d0A] - dgrid[d0B]) / SR * 1e3).cpu().numpy()
        dd0 = dd0 - np.median(dd0)
        off = (dgrid[di] / SR * 1e3).cpu().numpy()
        vel = np.array([s["vel"] for s in S])
        coh = m.abs().cpu().numpy()
        fc = cluster_freq(lam[(S[0]["piece"], k)], clu[k])
        rows.append({"key": k, "n": n, "rho": float(rho.mean()), "rho0": float(rho0.mean()), "half_mad": float(np.median(np.abs(dd))),
                     "half_in": float(np.mean(np.abs(dd) <= 0.25)), "half_in1": float(np.mean(np.abs(dd) <= 1.0)), "half_in0": float(np.mean(np.abs(dd0) <= 0.25)), "off_sd": float(np.std(off)),
                     "off_iqr": float(np.subtract(*np.quantile(off, [0.75, 0.25]))), "edge": float(np.mean(np.abs(off) >= a.maxlag - 0.05)),
                     "rho_v": [float(rho[torch.as_tensor(mk, device=dev)].mean()) if mk.sum() >= 3 else np.nan
                               for mk in (vel < 45, (vel >= 45) & (vel < 70), vel >= 70)],
                     "coh_f": [float(np.mean(coh[mk])) if mk.any() else np.nan for mk in (fc < 1000, (fc >= 1000) & (fc < 3000), fc >= 3000)]})
        out[k] = {"piece": [s["piece"] for s in S], "note": [s["note"] for s in S], "vel": vel, "off_ms": off, "rho": rho.cpu().numpy(),
                  "pattern": m.cpu().numpy(), "fc": fc, "half_dd": dd}
        del U, Wt
        torch.cuda.empty_cache()
    log(f"== a pattern per key and each strike's offset from its phases ({'every strike' if a.soft else 'the soft pedal up'}; keys with "
        f"{a.minn} strikes or more, at most {a.maxn} used; offsets within +-{a.maxlag} ms in steps of 1/4 sample; {time.perf_counter() - t_:.0f} s) ==")
    log("   per key: n | the strikes' match to the pattern (each left out of it), the floor (random phases) | two halves' patterns: the "
        "offsets' difference, median |.| ms, within 0.25 ms, within 1 ms | the offsets: sd, IQR ms, at the edge | match by velocity "
        "(under 45, 45-69, 70 up) | the pattern's coherence by band (under 1 kHz, 1-3 kHz, over 3 kHz)")
    for r in rows:
        log(f"      key {r['key']:3d}: {r['n']:4d} | {r['rho']:.2f}, {r['rho0']:.2f} | {r['half_mad']:.2f}, {100 * r['half_in']:3.0f} %, {100 * r['half_in1']:3.0f} % | "
            f"{r['off_sd']:.1f}, {r['off_iqr']:.1f}, {100 * r['edge']:2.0f} % | " + " ".join(f"{v:.2f}" for v in r["rho_v"]) + " | " +
            " ".join(f"{v:.2f}" for v in r["coh_f"]))
    for lo, hi in ranges:
        rr = [r for r in rows if lo <= r["key"] < hi]
        if rr:
            f = lambda n_: float(np.median([r[n_] for r in rr]))
            log(f"   keys {lo}-{hi - 1} ({len(rr)} keys, {sum(r['n'] for r in rr)} strikes), medians over keys: match {f('rho'):.2f} against the floor "
                f"{f('rho0'):.2f}; the halves' offsets differ by {f('half_mad'):.2f} ms (median |.|), {100 * f('half_in'):.0f} % within 0.25 ms (random phases: "
                f"{100 * f('half_in0'):.0f} %), {100 * f('half_in1'):.0f} % within 1 ms; the offsets' sd {f('off_sd'):.1f} ms, at the edge {100 * f('edge'):.0f} %")
    np.save(os.path.join(OUT, "pass0", "align_soft.npy" if a.soft else "align.npy"), out, allow_pickle=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--run", default="rungG")
    ap.add_argument("--pieces", default="")
    ap.add_argument("--maxiter", type=int, default=500)
    ap.add_argument("--maxlag", type=float, default=12.5, help="ms: a strike's offset from the MIDI")
    ap.add_argument("--dvel", type=int, default=6)
    ap.add_argument("--maxpairs", type=int, default=300)
    ap.add_argument("--lam", type=float, default=0.02, help="align: the weight of (offset / 4 ms)^2 against the match")
    ap.add_argument("--minn", type=int, default=12)
    ap.add_argument("--maxn", type=int, default=250)
    ap.add_argument("--soft", type=int, default=0, help="align: 1 = the strikes under the soft pedal too")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(OUT, "pass0", "log.txt"))
    if a.cmd == "pass":
        log(f"== the pass at the MIDI's times: {a.run}'s fit, rows out of the weights, log kappa -5.1, windows of 25 s every 20 s, "
            f"the solve to 1e-4 or {a.maxiter} iterations ==")
        cmd_pass(a, dev, log)
    elif a.cmd == "phases":
        cmd_phases(a, dev, log)
    elif a.cmd == "align":
        global LAM_T
        LAM_T = a.lam
        log(f"   (the offset's weight in the alignment: {a.lam})")
        cmd_align(a, dev, log)
    else:
        raise SystemExit(a.cmd)


if __name__ == "__main__":
    main()

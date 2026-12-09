"""The time grid's test (the owner, 2026-12-04: "Definitely a candidate for thorough testing"; first thing overnight).

Can the objective see when a strike happens, and does a finer grid see it better? Rung H's fit (the mean strikes, the
strikes at the times their phases chose, the waveform's correction off: it lowered the held-out bits) is read under
the transform's hop PIANONN_NM (1024: frames of 85 ms every 43 ms, the model's; 128: 10.7 ms every 5.3 ms). The MDCT
is orthonormal at every hop (stage2.MDCT), so the bits of the same samples under two hops are two strict likelihoods
and compare directly. One process per hop (the hop is fixed at import):

    PIANONN_NM=1024 python scripts/stage2_grid.py --out runs/two_stage/grid/nm1024
    PIANONN_NM=128  python scripts/stage2_grid.py --out runs/two_stage/grid/nm128

Per hop: the references built under it; the numbers that are defined per coefficient refitted with everything else
fixed (decision: the trust term log_kappa and each piece's noise, gains and pitch, --minutes of steps); then on the
training pieces' evaluation windows the objective at the trained times and with every strike moved by a random
offset (normal, sd 1.5 ms and 5 ms: the known change; the same offsets under every hop; the whole note moved), cold
solves to --maxiter. The loss per strike, its parts (the data's with the weights' log determinant; the amplitudes'
prior, which holds the means' phases and sees a move under any hop) and the data's part by octave band on the
segment's frames. Then the held-out piece (its per-piece numbers fitted on its first 60 s, the means and the
correction off, the MIDI's times): the bits of its three windows under this hop.
"""
import os, sys, gc, math, time, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import stage2 as st2, stage2_seg as sg
from pianonn.bench import effective_ends
import stage2_loop as L
import stage2_reads as R
import stage2_h as H

SR, NM, F64 = st2.SR, st2.NM, torch.float64
FIT = "runs/two_stage/rungH/fit.pt"


def parts(loop, src, w0, t0, w1, maxiter):
    """The segment's objective given its lead (nats) and its parts; the data's part by octave band on the segment's
    frames of the full window's solve; the coefficients counted; the strikes in the segment; the solves' iterations."""
    th, dev = loop.th, loop.dev
    loop.use(src)
    full, lead = loop.build_pair(src, w0, t0, w1)
    sg.window_setup(full, th, dev)
    af, inf = loop.solve(full, maxiter=maxiter)
    its = [int(inf["iters"])]
    with torch.no_grad():
        P = full["P"]
        wp = {k: float(v) for k, v in sg.wparts(P, af, th, full["var"]).items()}
        n = sg.ncoef(P)
        P._add_extra = True
        try:
            Rr = P.Y0 - P.A(af)
        finally:
            P._add_extra = False
        t = (-0.5 * (Rr * P.weight(Rr)).sum(0).to(F64) + 0.5 * P.ldl.to(F64)) * P.fmask[:, None]       # [F, N]
        f_lead = (t0 - w0) // NM
        bb = torch.as_tensor(st2.band_of_bins(), device=t.device)
        band = np.array([float(t[f_lead:][:, bb == b].sum()) for b in range(len(st2.OCT))])
        D = P.D
        ns = int(np.sum((~np.asarray(full["cont"])) & (np.asarray(D.on) >= t0 - w0)))
        if lead is not None:
            sg.window_setup(lead, th, dev)
            al, inl = loop.solve(lead, maxiter=maxiter)
            its.append(int(inl["iters"]))
            for k, v in sg.wparts(lead["P"], al, th, lead["var"]).items():
                wp[k] -= float(v)
            n -= sg.ncoef(lead["P"])
    sg.drop_window(full, th)
    if lead is not None:
        sg.drop_window(lead, th)
    gc.collect()
    torch.cuda.empty_cache()
    return wp, band, n, ns, its


def read_set(loop, wins, maxiter, log, label):
    tot = {"data": 0.0, "amp_prior": 0.0, "logdet_lam": 0.0, "const": 0.0}
    band = np.zeros(len(st2.OCT))
    n = ns = 0
    its, per = [], []
    t_ = time.perf_counter()
    for src, w0, t0, w1 in wins:
        src.cache_a = {}                                   # cold: no amplitudes carried from another set of times
        wp, b, n_, ns_, it = parts(loop, src, w0, t0, w1, maxiter)
        for k in tot:
            tot[k] += wp[k]
        band += b
        n += n_; ns += ns_; its += it
        per.append(sum(wp.values()) / (n_ * math.log(2)))
    r = {"tot": tot, "band": band, "n": n, "ns": ns, "per": per}
    log(f"   {label}: " + " ".join(f"{v:+.4f}" for v in per) + f" bits/sample (all windows {sum(tot.values()) / (n * math.log(2)):+.4f}); {ns} strikes; "
        f"solves {min(its)}-{max(its)} iterations (limit {maxiter}); {time.perf_counter() - t_:.0f} s")
    return r


def loss_line(base, r, log, label):
    """What a set of times loses against the base, in bits per strike: all, the data's part, the prior's, by band."""
    ln2 = math.log(2)
    ns = base["ns"]
    d = lambda k: (r["tot"][k] - base["tot"][k]) / ln2 / ns
    allp = sum(d(k) for k in base["tot"])
    dat = d("data") + d("logdet_lam") + d("const")
    bd = (r["band"] - base["band"]) / ln2 / ns
    log(f"      {label}: {allp:+.2f} bits per strike ({allp * ns / base['n']:+.5f} bits/sample); the data's part {dat:+.2f}, the amplitudes' prior "
        f"{d('amp_prior'):+.2f}; the data's part by band (on the segment's frames) " + " ".join(f"{c}: {v:+.2f}" for c, v in zip(st2.OCT, bd)))


def move(sources, base_notes, sd_ms, seed):
    for i, s in enumerate(sources):
        n = base_notes[i].copy()
        if sd_ms > 0:
            d = np.random.default_rng(seed + i).normal(0.0, sd_ms * 1e-3, len(n))
            n[:, 1] += d
            n[:, 2] += d
        s.notes = n
        s.ends = effective_ends(s.notes, np.asarray(s.z.get("sustain_t", np.zeros(0)), float), np.asarray(s.z.get("sustain_v", np.zeros(0)), float))
        s.cache_a = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=8.0)
    ap.add_argument("--held_minutes", type=float, default=3.0)
    ap.add_argument("--maxiter", type=int, default=1500)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--held", type=int, default=1)
    a0 = ap.parse_args()
    a = argparse.Namespace(out=a0.out, init_from=FIT, minutes=a0.minutes, seg_lo=20.0, seg_hi=30.0, seed=0, eta=0.0, em_every=10 ** 9,
                           ref_every=60, tol=1e-4, kcap=200, eval_every=10 ** 9, resume=False)
    os.makedirs(a.out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "log.txt"))
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    t_all = time.perf_counter()
    models, sources, th, rp, loop, S0 = H.make_loop(a, dev, log, a.out, fit=FIT, train=True)
    log(f"== the time grid's test: hop {NM} (frames of {2e3 * NM / SR:.1f} ms every {1e3 * NM / SR:.1f} ms, bins of {SR / (2 * NM):.0f} Hz); {FIT} "
        f"({S0['step']} steps), the waveform's correction off; {len(sources)} pieces ==")
    with torch.no_grad():
        th.att_w = torch.zeros_like(th.att_w)
    loop.sweep_on, loop.store_on = False, False
    loop.fit_path, loop.fit_em = False, False
    loop.shared = ["log_kappa"]
    loop.step_n, loop.hist = 0, []
    loop.rng = np.random.default_rng(4000)
    t_ = time.perf_counter()
    for src in sources:
        src.E, src.blocks = None, {}
        loop.use(src)
        sg.refresh_reference(src, th, models, rp, dev, want_blocks=False)
        sg.refresh_reference(src, th, models, rp, dev)
    log(f"   the references built under this hop (kappa's map, then the blocks under it): {time.perf_counter() - t_:.0f} s")
    evals = L.eval_windows(sources)
    if a0.smoke:
        evals = evals[:1]
    base_notes = [s.notes.copy() for s in sources]
    r0 = read_set(loop, evals, a0.maxiter, log, "before the refit, the trained times")
    if a0.minutes > 0:
        quiet = L.logger(os.path.join(a.out, "refit_log.txt"))
        loop.log = quiet
        L.train(loop, a0.minutes, [], eval_every=10 ** 9, min_steps=10 ** 9)
        loop.log = log
        log(f"   the refit (log_kappa and the pieces' noise, gains, pitch): {loop.step_n} steps in {a0.minutes:.0f} min; kappa (log, mean) "
            f"{float(th.log_kappa.mean()):+.2f}; the pieces' noise (log, mean) " + " ".join(f"{float(s.pp['log_noise'].mean()):+.2f}" for s in sources))
        t_ = time.perf_counter()
        for src in sources:
            loop.use(src)
            sg.refresh_reference(src, th, models, rp, dev)
        log(f"   the references under the refitted numbers: {time.perf_counter() - t_:.0f} s")
    loop.save("fit.pt")
    base = read_set(loop, evals, a0.maxiter, log, "after the refit, the trained times")
    res = {"nm": NM, "before": r0, "base": base}
    for sd in (1.5, 5.0):
        move(sources, base_notes, sd, 77)
        r = read_set(loop, evals, a0.maxiter, log, f"every strike moved by a random offset, sd {sd} ms")
        loss_line(base, r, log, f"moved by {sd} ms against the trained times")
        res[f"moved{sd}"] = r
    move(sources, base_notes, 0.0, 0)
    # the MIDI's own times against the trained ones
    for i, s in enumerate(sources):
        s.notes = s.midi.copy()
        s.ends = effective_ends(s.notes, np.asarray(s.z.get("sustain_t", np.zeros(0)), float), np.asarray(s.z.get("sustain_v", np.zeros(0)), float))
        s.cache_a = {}
    r = read_set(loop, evals, a0.maxiter, log, "the MIDI's times")
    loss_line(base, r, log, "the MIDI's times against the trained ones")
    res["midi"] = r
    move(sources, base_notes, 0.0, 0)
    ln2 = math.log(2)
    log("   the trained times, the data's part by band (bits per coefficient of the segment's frames in the band): " +
        " ".join(f"{c}: {v / ln2 / (base['n'] * float(np.mean(st2.band_of_bins() == b))):+.3f}" for b, (c, v) in enumerate(zip(st2.OCT, base["band"]))))
    del loop, sources
    gc.collect()
    torch.cuda.empty_cache()
    if a0.held and not a0.smoke:
        models, src, th, rp, loop = H.held_loop(a, dev, log, os.path.join(a.out, "fit.pt"), a0.held_minutes)
        with torch.no_grad():
            th.sig_m, th.att_w = torch.zeros_like(th.sig_m), torch.zeros_like(th.att_w)
        loop.sweep_on, loop.store_on, loop.window = False, False, None
        q = lambda t: int(t * SR) // NM * NM
        wins = [(src, L.lead_w0(src, q(t) - L.LEAD, q(t)), q(t), q(t + 25.0)) for t in R.HELD_AT]
        rh = read_set(loop, wins, a0.maxiter, log, "the held-out piece's windows at 63, 92, 121 s (the means and the correction off, the MIDI's times)")
        res["held"] = rh
        log("   the held-out windows, the data's part by band (bits per coefficient): " +
            " ".join(f"{c}: {v / ln2 / (rh['n'] * float(np.mean(st2.band_of_bins() == b))):+.3f}" for b, (c, v) in enumerate(zip(st2.OCT, rh["band"]))))
    np.save(os.path.join(a.out, "res.npy"), res, allow_pickle=True)
    log(f"   ({time.perf_counter() - t_all:.0f} s) -> {os.path.join(a.out, 'res.npy')}")


if __name__ == "__main__":
    main()

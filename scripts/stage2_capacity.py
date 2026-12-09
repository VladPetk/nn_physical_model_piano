"""Which part of a strike's solved amplitudes carries the sound? A listening set with no training (2026-12-05).

The resynthesis (every strike's amplitudes solved from the recording) was heard as good; the table player (the
amplitudes from the MIDI: the table's take scaled to the session's strike powers) as much the same as the scaffold.
Both use the same modes, attack waveform, dampers and path, so the difference is in the strikes' amplitudes. This
set swaps them one part at a time, per strike and partial group (the modes of one partial of the struck key):

  recording                      the data
  resynthesis                    the solved amplitudes (the ceiling set's, `scripts/stage2_level.py` listen)
  solved powers, table pattern   the table's amplitudes (its split over the group's modes, its phases), each group
                                 scaled to that strike's solved power: every strike's partial powers exactly right,
                                 the inside of a partial and the phases Pianoteq's
  table powers, solved pattern   the solved amplitudes, each group scaled to the table's power: the inside of a
                                 partial and the phases as solved, the powers the player's
  table strikes                  the table's amplitudes: the player's strikes inside the same render

Everything else is the resynthesis': the same window, path, gains, dampers, attack residuals and solved event
noises; strikes that began before the window keep their solved amplitudes in every version. Rung G's numbers on its
four training pieces' evaluation windows, the rows out of the weights, log kappa -5.1 (as the ceiling set).

What it can and cannot say: a version that sounds like the resynthesis shows that the part it took from the table
is not what the ear misses. A version that does not may fail for what it changed or for the cancellation between
overlapping strikes that the swap breaks (the level by band is logged for that). No training, no fitted form.

Log: runs/two_stage/capacity/log.txt. Clips: samples/capacity_ladder/ (local), shuffled letters, key.txt.
"""
import os, sys, argparse, time, gc
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import stage2 as st2, stage2_ctx as sc, stage2_seg as sg
import stage2_rung1 as r1
import stage2_loop as L
import stage2_level as SL
import grown_modal as gm

SR, NM, F64, C128 = st2.SR, st2.NM, torch.float64, torch.complex128
OUT = "runs/two_stage/capacity"
SAMPLES = "samples/capacity_ladder"
NAMES = ("recording", "resynthesis", "solved powers, table pattern", "table powers, solved pattern", "table strikes")
BANDS = ((0, 500), (500, 2000), (2000, 6000), (6000, 12001))


def levels(x, ref):
    """dB of x re ref: overall and per band (both channels pooled)."""
    f = np.fft.rfftfreq(x.shape[1], 1 / SR)
    X, Rr = np.abs(np.fft.rfft(x, axis=1)) ** 2, np.abs(np.fft.rfft(ref, axis=1)) ** 2
    bands = [10 * np.log10(X[:, (f >= lo) & (f < hi)].sum() / Rr[:, (f >= lo) & (f < hi)].sum()) for lo, hi in BANDS]
    return 10 * np.log10(np.sum(x ** 2) / np.sum(ref ** 2)), bands


def passage(loop, src, w0, t0, w1, n_clip, models, tabs, rng, log):
    th, dev = loop.th, loop.dev
    t_ = time.perf_counter()
    loop.use(src)
    Tw = w1 - w0
    W = sg.build_window(src, w0, w1, Tw, 0, Tw // NM - 1, th, loop.models, loop.rp, dev, loop.dt)
    sg.window_setup(W, th, dev)
    a, info = loop.solve(W, maxiter=3000)
    t_solve = time.perf_counter() - t_
    P, D = W["P"], W["D"]
    cont = np.asarray(W["cont"]).astype(bool)
    with torch.no_grad():
        sg.apply(P, th, W["var"])
        # the table's strikes in the window's layout, as scripts/stage2_reads.player_x makes them
        A = np.zeros(D.N, complex)
        for s in range(D.S):
            k = int(D.key[s])
            if k not in tabs:
                tabs[k] = gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=sc.ATT_TABLES), k)
            a_, _ = gm.strike_for(models[k], tabs[k], float(D.vel[s]), take=int(rng.integers(0, 3)))
            A[D.off[s]:D.off[s + 1]] = a_[D.kd[k]["order"]]
        a_tab = torch.as_tensor(A, device=dev).to(C128) * torch.exp(0.5 * th.prior_logg(D)).to(C128)
        a_sol = a[:D.N].to(C128)
        pc = th._pctx[id(D)]
        assert len(pc.sid) == D.N and len(a) >= D.N
        nkc = int(pc.kc.max()) + 1
        gid = pc.sid.long() * nkc + pc.kc.long()                      # (strike, key-partial) per mode
        u, inv = torch.unique(gid, return_inverse=True)
        pw = lambda v: torch.zeros(len(u), dtype=F64, device=dev).index_add_(0, inv, (v.abs() ** 2).to(F64))
        # a group's power is its sounding energy, not sum |a|^2: modes of one partial lie within a few Hz and a solve
        # can hold them in opposition (the first timing run: sum |a|^2 matched, the swapped version came out +3.8 dB
        # over the recording at 0.5-2 kHz). Energy of sum_m a_m exp(lam_m t) over the note, in closed form, per group:
        # sum_mn a_m conj(a_n) (exp((lam_m + conj lam_n) T) - 1) / (lam_m + conj lam_n).
        lam = th.lam()
        idx = np.asarray(W["idx"])
        dur = np.maximum((np.minimum(src.ends[idx], w1 / SR) - src.notes[idx, 1]) * SR, 0.05 * SR)
        Gs = []
        for s in range(D.S):
            k = int(D.key[s])
            assert np.allclose(np.asarray(th.f0[k].cpu()), D.kd[k]["f"], rtol=1e-9), "theta's modes are not in the design's order"
            l = lam[k].to(C128)
            z = l[:, None] + l.conj()[None, :]
            kc_s = pc.kc[D.off[s]:D.off[s + 1]]
            Gs.append((torch.expm1(z * float(dur[s])) / z) * (kc_s[:, None] == kc_s[None, :]))

        def en(v):
            """The sounding energy per group of the amplitudes v (their modes alone, to the note's end)."""
            c = torch.cat([torch.real(v[D.off[s]:D.off[s + 1]] * (Gs[s] @ v[D.off[s]:D.off[s + 1]].conj())) for s in range(D.S)])
            return torch.zeros(len(u), dtype=F64, device=dev).index_add_(0, inv, c.to(F64))

        Qs, Qt = pw(a_sol), pw(a_tab)                                 # sum |a|^2, for the log only
        Ps, Pt = en(a_sol), en(a_tab)
        cm = torch.as_tensor(cont, device=dev)[pc.sid.long()]         # modes of the continued strikes: left as solved
        up = (Ps / Pt.clamp(min=1e-300)).sqrt()[inv].to(C128)         # the table's group brought to the solved power
        dn = (Pt / Ps.clamp(min=1e-300)).sqrt()[inv].to(C128)         # the solved group brought to the table's power
        ht, hs = (Pt > 0)[inv], (Ps > 0)[inv]
        ver = {
            "resynthesis": a_sol,
            "solved powers, table pattern": torch.where(cm | ~ht, a_sol, a_tab * up),
            "table powers, solved pattern": torch.where(cm, a_sol, torch.where(hs, a_sol * dn, a_tab)),
            "table strikes": torch.where(cm, a_sol, a_tab),
        }
        # the constructions against their definitions (groups of the strikes that begin in the window)
        gc_ = ~torch.zeros(len(u), dtype=torch.bool, device=dev).index_put_((inv[cm],), torch.tensor(True, device=dev))
        both = gc_ & (Pt > 0) & (Ps > 0)
        e1 = float(((en(ver["solved powers, table pattern"]) - Ps).abs() / Ps.clamp(min=1e-300))[both].max())
        e2 = float(((en(ver["table powers, solved pattern"]) - Pt).abs() / Pt.clamp(min=1e-300))[both].max())
        qratio = (10 * torch.log10(Qs[both].clamp(min=1e-300) / Qt[both].clamp(min=1e-300))).cpu().numpy()
        v1, v2 = ver["solved powers, table pattern"], ver["table powers, solved pattern"]

        def coh(x, y):
            """Per group |<x, y>| / (|x| |y|): 1 when the two hold the same split over the group's modes, up to a phase."""
            c = torch.zeros(len(u), dtype=C128, device=dev).index_add_(0, inv, x.conj() * y)
            return c.abs() / (pw(x) * pw(y)).clamp(min=1e-300).sqrt()

        e3 = float((1 - coh(v1, a_tab)[both]).abs().max())
        e4 = float((1 - coh(v2, a_sol)[both]).abs().max())
        alike = coh(a_sol, a_tab)[both].cpu().numpy()                 # the solved split against the table's
        ratio = (10 * torch.log10(Ps[both] / Pt[both])).cpu().numpy()
        wgt = Ps[both].cpu().numpy()
        multi = (torch.bincount(inv, minlength=len(u)) >= 2)[both].cpu().numpy()
        o = np.argsort(-wgt)
        top = o[:int(np.searchsorted(np.cumsum(wgt[o]) / wgt.sum(), 0.9)) + 1]
        i0 = t0 - w0
        clips = {}
        for name, av in ver.items():
            full = torch.cat([av.to(a.dtype), a[D.N:]])
            P._add_extra = True
            try:
                M = P.A(full).to(F64)
            finally:
                P._add_extra = False
            clips[name] = P.mdct.inv(M)[:, i0:i0 + n_clip].cpu().numpy()
            del M
    y = src.y[:, t0:t0 + n_clip].astype(np.float64)
    clips["recording"] = y
    res = 10 * np.log10(np.sum((y - clips["resynthesis"]) ** 2) / np.sum(y ** 2))
    q = lambda v: f"median {np.median(v):+.1f}, 10-90 % {np.percentile(v, 10):+.1f} to {np.percentile(v, 90):+.1f} dB"
    log(f"   {src.pid[-24:]} [{t0 / SR:.1f}, {(t0 + n_clip) / SR:.1f}) s: {int(D.S)} strikes ({int(cont.sum())} continued, left as "
        f"solved), {int(D.N)} modes in {int(both.sum())} groups, {int(len(a) - D.N)} event amplitudes; solve {info['iters']} it to "
        f"{float(info['resid'][-1]):.0e} in {t_solve:.0f} s; the resynthesis leaves {res:+.1f} dB re the recording")
    log(f"      the constructions: the group powers of 'solved powers' against the solved {e1:.1e}, of 'table powers' against the "
        f"table's {e2:.1e}; the patterns kept to {e3:.1e} and {e4:.1e} (each should be at rounding)")
    log(f"      solved power (sounding energy) over the table's, per strike and group: all groups {q(ratio)} (n {len(ratio)}); "
        f"the strongest groups holding 90 % of the solved power {q(ratio[top])} (n {len(top)}); as sum |a|^2: all {q(qratio)}, "
        f"the strongest {q(qratio[top])}")
    log(f"      the solved split over a group's modes against the table's (1: the same up to a phase; groups of 2+ modes): all "
        f"median {np.median(alike[multi]):.2f}, 10-90 % {np.percentile(alike[multi], 10):.2f}-{np.percentile(alike[multi], 90):.2f} "
        f"(n {int(multi.sum())}); the strongest {np.median(alike[top][multi[top]]):.2f}, "
        f"{np.percentile(alike[top][multi[top]], 10):.2f}-{np.percentile(alike[top][multi[top]], 90):.2f} (n {int(multi[top].sum())})")
    for name in NAMES[1:]:
        lv, bd = levels(clips[name], y)
        log(f"      {name}: level {lv:+.1f} dB re the recording; under 0.5 / 0.5-2 / 2-6 / over 6 kHz "
            + " / ".join(f"{b:+.1f}" for b in bd))
    sg.drop_window(W, th)
    del W, P
    gc.collect()
    torch.cuda.empty_cache()
    return clips, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxw", type=int, default=0)            # the first n passages only (a timing run: nothing written)
    ap.add_argument("--seed", type=int, default=91)
    a = ap.parse_args()
    import soundfile as sf
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(OUT, exist_ok=True)
    log = L.logger(os.path.join(OUT, "log.txt"))
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    SL.ROWS_OFF, SL.KAPPA, SL.OUT = True, -5.1, OUT
    t0_ = time.perf_counter()
    log(f"== the capacity ladder: rung G's numbers, rows out of the weights, log kappa {SL.KAPPA}; 20 s passages"
        + (f"; the first {a.maxw} only, nothing written" if a.maxw else f" -> {SAMPLES}") + " ==")
    sources = L.sources_maestro(L.MAESTRO_TRAIN)
    th, rp, loop = SL.training_set("rungG", sources, models, damp, dev, log)
    n_clip = int(20 * SR)
    rng = np.random.default_rng(a.seed)
    tabs, out = {}, []
    for i, (src, w0, t0, w1) in enumerate(L.eval_windows(sources)):
        if a.maxw and i >= a.maxw:
            break
        clips, res = passage(loop, src, w0, t0, w1, n_clip, models, tabs, rng, log)
        out.append((f"maestro{i + 1}", f"MAESTRO {src.pid}, {t0 / SR:.1f}-{t0 / SR + 20:.1f} s (a training piece of rung G); the "
                    f"resynthesis leaves {res:+.1f} dB re the recording", clips))
    if not a.maxw:
        os.makedirs(SAMPLES, exist_ok=True)
        prng = np.random.default_rng(int.from_bytes(os.urandom(4), "little"))
        key = []
        for stem, desc, clips in out:
            g = 10 ** (-1 / 20) / max(np.abs(c).max() for c in clips.values())
            key.append(f"{stem}: {desc}; the passage's gain {20 * np.log10(g):+.1f} dB")
            for letter, j in zip("ABCDE", prng.permutation(len(NAMES))):
                n = NAMES[j]
                fn = f"{stem}_{letter}.wav"
                sf.write(os.path.join(SAMPLES, fn), (clips[n] * g).T, SR, subtype="PCM_16")
                lv, _ = levels(clips[n], clips["recording"])
                key.append(f"   {fn}: {n}; level {lv:+.1f} dB re the recording")
        open(os.path.join(SAMPLES, "key.txt"), "w").write(
            "The capacity ladder (2026-12-05): per passage five versions under shuffled letters; one common gain per passage (its "
            "loudest clip's peak at -1 dBFS); no added floor; 24 kHz 16-bit WAV, stereo, 20 s. No training: only the strikes' "
            "amplitudes differ between the four model versions (same modes, attack residuals, dampers, path, gains).\n"
            "recording: MAESTRO's audio.\n"
            "resynthesis: every strike's amplitudes solved from the recording (rows out of the weights, log kappa -5.1).\n"
            "solved powers, table pattern: the table's amplitudes, each partial of each strike scaled to its solved power.\n"
            "table powers, solved pattern: the solved amplitudes, each partial of each strike scaled to the table's power.\n"
            "table strikes: the table's amplitudes (the player's strikes: the take scaled to rung G's strike powers).\n\n"
            + "\n".join(key) + "\n")
        log(f"   written: {len(out) * len(NAMES)} clips in {SAMPLES} and key.txt (the letters are in key.txt only)")
    log(f"   ({time.perf_counter() - t0_:.0f} s)")

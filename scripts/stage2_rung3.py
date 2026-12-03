"""Rung 3 of the night brief: the onset search per strike (D21), on a known answer.

The small case of rung 1 (4 s of a 2018 piece, 30 strikes). The known answer: every strike moved by a known offset
drawn uniformly within +-15 ms (integer samples), its amplitudes those solved from the recording at the MIDI times
(realistic levels), through the planted path, plus Gaussian noise at the noise spectrum per coefficient (the residual
here is the noise alone: the rung tests the search, not the variance; decision). The fit starts at the MIDI times,
solves, searches every strike on the grid of integer offsets within +-15 ms against what the solve leaves with the
other strikes fixed, moves the strikes, solves again: three rounds. Criterion (the brief's, mine): within 0.5 ms for
strikes more than 20 dB above the residual's floor (the strike's energy over the noise's on the same coefficients);
the rest reported too. Timed per strike.
"""
import os, sys, time, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import grown_ctx as gc, stage2 as st2
import stage2_rung1 as r1

OUT = "runs/two_stage/rung3"
SR = st2.SR


def logger():
    os.makedirs(OUT, exist_ok=True)
    fh = open(os.path.join(OUT, "log.txt"), "a")
    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


def design(notes, ends, on_samples, T, models, damp):
    n = notes.copy()
    e = ends.copy()
    shift = on_samples / SR - n[:, 1]
    n[:, 1] = on_samples / SR
    n[:, 2] += shift
    e = e + shift
    D = gc.Design(T, n, e, models, damp, 1e-6, attack=False)
    assert np.array_equal(D.on, on_samples.astype(np.int64))
    return D


def known_answer(dev, log=None):
    """The known answer of main(), rebuilt (same seeds)."""
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = r1.load_bank()
    notes, ends, y_rec, T = r1.load_piece(r1.P142, 73.0, 4.0)
    h = r1.planted()
    on_midi = np.round(notes[:, 1] * SR).astype(np.int64)
    maxlag = int(round(0.015 * SR))
    rng = np.random.default_rng(3)
    d_true = rng.integers(-maxlag, maxlag + 1, size=len(on_midi))
    on_true = np.clip(on_midi + d_true, 0, T - 1)
    d_true = on_true - on_midi
    # amplitudes from the recording at the MIDI times
    D0 = design(notes, ends, on_midi, T, models, damp)
    P0 = st2.Piece(D0, y_rec, h, np.ones((1, 1)), dev, torch.float64)
    bb = st2.band_of_bins()
    e = (P0.Y ** 2).mean(dim=(0, 1)).cpu().numpy()
    noise_b = np.array([1e-4 * e[bb == b].mean() for b in range(len(st2.OCT))])
    noise = noise_b[bb]                                                           # per bin
    lw = torch.as_tensor(np.broadcast_to(1.0 / noise, (P0.F, st2.NM)).copy(), device=dev)
    P0.set_weights(lw)
    a_rec, _ = P0.solve(tol=1e-10, maxiter=3000)
    # the known answer
    Dt = design(notes, ends, on_true, T, models, damp)
    Pt = st2.Piece(Dt, np.zeros((2, T)), h, lw, dev, torch.float64)
    with torch.no_grad():
        Yt = Pt.A(a_rec)
        nz = torch.randn(Yt.shape, generator=torch.Generator(device=dev).manual_seed(5), dtype=torch.float64, device=dev) * \
            torch.as_tensor(np.sqrt(noise), device=dev)[None, None, :]
        y = Pt.mdct.inv(Yt + nz)[:, :T].cpu().numpy()
        # each strike's level over the floor: on the coefficients that hold 90 % of its own energy, that energy over
        # the noise's expected energy there
        nz_t = torch.as_tensor(noise, device=dev)
        lvl = []
        for s in range(Dt.S):
            frames, C = Pt.strike_coefs(s)
            av = a_rec[Dt.off[s]:Dt.off[s + 1]]
            own = torch.einsum("cifn,i->cfn", C, torch.cat([av.real, av.imag])) ** 2
            flo = nz_t[None, None, :].expand_as(own).reshape(-1)
            e_, o_ = torch.sort(own.reshape(-1), descending=True)
            n90 = int(torch.searchsorted(torch.cumsum(e_, 0), 0.9 * e_.sum())) + 1
            lvl.append(10 * np.log10(float(e_[:n90].sum()) / float(flo[o_[:n90]].sum())))
        lvl = np.array(lvl)
    return dict(models=models, damp=damp, notes=notes, ends=ends, T=T, h=h, on_midi=on_midi, maxlag=maxlag, d_true=d_true,
                on_true=on_true, a_rec=a_rec, lw=lw, y=y, lvl=lvl, noise=noise)


def main():
    log = logger()
    log("== rung 3: the onset search on a known answer (small case, float64); the exact conditional search ==")
    dev = torch.device("cuda")
    ka = known_answer(dev)
    globals().update(ka)
    log(f"   {len(on_midi)} strikes; true offsets {d_true.min()}..{d_true.max()} samples (+-{maxlag} = 15 ms); levels over the floor "
        f"{np.percentile(lvl, 10):.0f} / {np.median(lvl):.0f} / {np.percentile(lvl, 90):.0f} dB (10/50/90 %)")
    # the fit
    on = on_midi.copy()
    a = None
    for rnd in range(4):
        D = design(notes, ends, on, T, models, damp)
        P = st2.Piece(D, y, h, lw, dev, torch.float64)
        P.build_blocks()
        a, info = P.solve(x0=a, tol=1e-8, maxiter=3000)
        err = (on - on_true) / SR * 1e3
        big = lvl > 20
        log(f"   round {rnd}: solve {info['iters']} iterations; |offset error| median {np.median(np.abs(err)):.2f} ms, "
            f"over 20 dB (n {big.sum()}) within 0.5 ms: {np.sum(np.abs(err[big]) <= 0.5)}, max {np.abs(err[big]).max():.2f} ms")
        if rnd == 3:
            break
        torch.cuda.synchronize(); t0 = time.perf_counter()
        res = P.onset_search_exact(a, maxlag)
        torch.cuda.synchronize(); ts = (time.perf_counter() - t0) / D.S
        if rnd == 0:
            res_old = P.onset_search(a, maxlag)
            # self-check: b(0) through the back-projection against the probe's columns directly
            with torch.no_grad():
                R = P.Y - P.A(a)
                s = int(np.argmax(lvl))
                frames, C = P.strike_coefs(s)
                av = a[D.off[s]:D.off[s + 1]]
                own = torch.einsum("cifn,i->cfn", C, torch.cat([av.real, av.imag]))
                rs = R[:, frames, :] + own
                lwf = P.lw[:, frames, :]
                Wr = torch.stack([lwf[0] * rs[0] + lwf[1] * rs[1], lwf[1] * rs[0] + lwf[2] * rs[1]])
                b_direct = torch.einsum("cifn,cfn->i", C, Wr)
                prof0 = 0.5 * float(b_direct @ torch.linalg.solve(P.blocks[s], b_direct))
                log(f"   self-check (strike {s}): the profile at offset 0 through the back-projection {res_old[s][1][maxlag]:.10e}, "
                    f"directly {prof0:.10e}; relative {abs(res_old[s][1][maxlag] - prof0) / abs(prof0):.1e}")
            log(f"   the exact conditional search (its block probed again at each candidate, a 1 ms grid then every sample "
                f"within 1 ms of the best): {ts:.1f} s per strike, {np.mean([len(v[1]) for v in res.values()]):.0f} probes")
        new = on.copy()
        for s, (d, prof) in res.items():
            new[s] = on[s] + d
        a = a.clone()
        on = new
    err = (on - on_true) / SR * 1e3
    for lo, hi in ((20, 99), (10, 20), (-99, 10)):
        m = (lvl > lo) & (lvl <= hi)
        if m.any():
            log(f"   final, strikes {lo}-{hi} dB over the floor (n {m.sum()}): |error| median {np.median(np.abs(err[m])):.2f} ms, "
                f"max {np.abs(err[m]).max():.2f} ms, within 0.5 ms {np.sum(np.abs(err[m]) <= 0.5)}")
    big = lvl > 20
    ok = bool(np.all(np.abs(err[big]) <= 0.5))
    log(f"   criterion (every strike over 20 dB within 0.5 ms): {'pass' if ok else 'MISS'}")
    np.savez(os.path.join(OUT, "onsets.npz"), d_true=d_true, on_final=on, on_midi=on_midi, lvl=lvl)


if __name__ == "__main__":
    main()

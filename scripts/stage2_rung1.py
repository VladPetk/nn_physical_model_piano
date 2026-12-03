"""Rung 1 of the night brief (scratch/night_brief_stage2.md): the exact stereo solve on the GPU (pianonn/stage2.py).

  a      h a unit impulse in both channels, the weights constant: the amplitudes against grown_ctx's CPU solve on the
         passage of its brute-force test (tests/test_grown_ctx.py small_piece; 15.8)
  b      a small case of a 2018 piece (4 s, 30 strikes, 1973 columns), the planted path and weights per octave band,
         float64 on the GPU, against a dense build (independent columns, scipy convolution, an explicit MDCT basis):
         the amplitudes; the probed blocks against the dense H's blocks; their inverses against the dense posterior
         covariance's blocks, overlapping strikes apart. Also c (float32 against float64) and d (log-determinants).
  read   the readings on the two whole pieces: an iteration, a cold solve, k warm, memory.

Inputs for the checks are given, not results (the brief): h_cr = planted_hall(+6 dB, one seed per channel and
register), the weights one constant per octave band and piece: 1 / (10^-2.5 x the band's mean coefficient energy).
"""
import os, sys, json, time, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch
import soundfile as sf
from types import SimpleNamespace
from scipy.signal import fftconvolve

from pianonn import grown, grown_ctx as gc, stage2 as st2
from pianonn.bench import effective_ends

SR = grown.SR
OUT = "runs/two_stage/rung1"
P142 = "MIDI-Unprocessed_Recital17-19_MID--AUDIO_18_R1_2018_wav--3"
P702 = "MIDI-Unprocessed_Recital17-19_MID--AUDIO_19_R1_2018_wav--6"


def logger(name):
    os.makedirs(OUT, exist_ok=True)
    fh = open(os.path.join(OUT, name), "a")
    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


def load_bank():
    import grown_step3 as s3
    a = SimpleNamespace(noise=-54.0, tag="", out="runs/grown/step3")
    return s3.load_bank(a, range(21, 109))


def load_piece(pid, t0=0.0, dur=None):
    idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
    x = idx[pid]
    z = np.load("data/maestro24k/" + x["midi"])
    notes = z["notes"].astype(np.float64)
    ends = effective_ends(notes, z["sustain_t"], z["sustain_v"])
    y, sr = sf.read("data/maestro24k/" + x["audio"], dtype="float64")
    assert sr == SR
    dur = x["duration"] - t0 if dur is None else dur
    m = (notes[:, 1] >= t0) & (notes[:, 1] < t0 + dur)
    notes, ends = notes[m].copy(), ends[m].copy()
    notes[:, 1:3] -= t0
    ends -= t0
    a0 = int(round(t0 * SR))
    T = int(round(dur * SR))
    y = y[a0:a0 + T].T.copy()
    T = y.shape[1]
    return notes, ends, y, T


def planted(L=st2.HLEN):
    return np.stack([np.stack([st2.planted_hall(6.0, 1000 + 10 * c + r)[:L] for r in range(st2.NREG)]) for c in range(2)])


def band_weights(P, rel_db=-25.0):
    """One constant per octave band: 1 / (10^(rel/10) x the band's mean coefficient energy over both channels)."""
    bb = torch.as_tensor(st2.band_of_bins(), device=P.Y.device)
    e = (P.Y.to(torch.float64) ** 2).mean(dim=(0, 1))                  # [N]
    lw = torch.zeros(st2.NM, dtype=torch.float64, device=P.Y.device)
    for b in range(len(st2.OCT)):
        m = bb == b
        lw[m] = 1.0 / (10 ** (rel_db / 10) * e[m].mean())
    return lw[None, :].expand(P.F, st2.NM).contiguous()


# ------------------------------------------------------------------ check a

def cmd_a(args):
    log = logger("log.txt")
    log("== check a: unit-impulse path, constant weights, against grown_ctx's CPU solve (small_piece of the tests) ==")
    sys.path.insert(0, "tests")
    import test_grown_ctx as tg
    dev = torch.device("cuda")
    models = {60: tg.toy_key([261.0, 261.6, 523.5, 785.0], [1.0, 3.0, 2.0, 6.0], [0, 0, 1, 2], seed=1, attack=False),
              67: tg.toy_key([392.0, 784.2, 785.5], [1.5, 2.5, 4.0], [0, 1, 1], seed=2, attack=False)}
    damp = {60: 12.0, 67: 15.0}
    notes = np.array([[60, 0.05, 0.4, 70], [67, 0.05, 0.9, 50], [60, 0.6, 1.2, 90], [67, 0.62, 1.0, 30],
                      [60, 1.1, 1.3, 64], [67, 1.4, 1.45, 100]], float)
    ends = notes[:, 2].copy(); ends[1] = 1.3
    T = int(1.7 * SR)
    Rs = 1e-5                                          # the stereo weight per channel is 1 / Rs
    D = gc.Design(T, notes, ends, models, damp, R=Rs / 2, attack=False)
    rng = np.random.default_rng(5)
    A_true = [np.asarray(rng.normal(size=D.K[s]) + 1j * rng.normal(size=D.K[s])) * 0.05 for s in range(D.S)]
    y = D.synth(D.from_bank(A_true)) + rng.normal(0, np.sqrt(D.R), D.T)
    a_cpu, info = D.solve(y, tol=1e-12, maxiter=1000)
    h = np.zeros((2, st2.NREG, 1)); h[:, :, 0] = 1.0
    P = st2.Piece(D, np.stack([y, y]), h, np.full((-(-T // st2.NM), st2.NM), 1.0 / Rs), dev, torch.float64)
    a_gpu, ig = P.solve(tol=1e-12, maxiter=1000)
    a_gpu = a_gpu.cpu().numpy()
    err = np.linalg.norm(a_gpu - a_cpu) / np.linalg.norm(a_cpu)
    log(f"   {D.S} strikes, {D.N} columns; CPU {info['iters']} iterations to {info['resid'][-1]:.1e}, GPU {ig['iters']} to {ig['resid'][-1]:.1e}")
    log(f"   relative difference of the amplitudes: {err:.2e} (criterion 1e-6) -> {'pass' if err < 1e-6 else 'MISS'}")
    # the operator's pieces on their own
    M = st2.MDCT(dev)
    x = torch.randn(2, 37 * st2.NM, dtype=torch.float64, device=dev)
    X = M.fwd(x)
    log(f"   MDCT: |M^T M x - x| / |x| = {float(torch.linalg.norm(M.inv(X) - x) / torch.linalg.norm(x)):.1e}; "
        f"|Mx| / |x| - 1 = {float(torch.linalg.norm(X) / torch.linalg.norm(x) - 1):.1e}")
    av = torch.as_tensor(rng.normal(size=D.N) + 1j * rng.normal(size=D.N), device=dev)
    g = torch.randn(st2.NREG, T, dtype=torch.float64, device=dev)
    lhs = float(torch.sum(g * P.st.synth(av)))
    rhs = float(torch.real(torch.vdot(P.st.analyse(g), av)))
    log(f"   synth / analyse adjoint: relative mismatch {abs(lhs - rhs) / abs(lhs):.1e}")


# ------------------------------------------------------------------ check b, c, d

def dense_columns(D):
    """[T, N] complex: every column over the piece, from its own formula (tests/test_grown_ctx.py dense_column)."""
    X = np.zeros((D.T, D.N), complex)
    for s in range(D.S):
        d = D.kd[D.key[s]]
        for j in range(D.K[s]):
            L = int(D.L[D.off[s] + j])
            tau = np.arange(L, dtype=np.float64)
            lam = d["lam"][j]
            v = np.where(tau < D.te[s], np.exp(lam * tau), np.exp(lam * tau - d["dl"] * (tau - D.er[s])))
            n = min(L, D.T - int(D.on[s]))
            X[int(D.on[s]):int(D.on[s]) + n, D.off[s] + j] = v[:n]
    return X


def dense_mdct_basis(N=st2.NM):
    n = np.arange(2 * N)
    b = np.arange(N)
    w = np.sin(np.pi * (n + 0.5) / (2 * N))
    return np.sqrt(2.0 / N) * w[None, :] * np.cos(np.pi / N * (n[None, :] + 0.5 + N / 2) * (b[:, None] + 0.5))   # [N, 2N]


def dense_mdct(x, B):
    """x [..., T'] circular -> [..., F, N] with the explicit basis."""
    N = B.shape[0]
    Tp = x.shape[-1]
    F = Tp // N
    xx = np.concatenate([x, x[..., :N]], -1)
    idx = np.arange(F)[:, None] * N + np.arange(2 * N)[None, :]
    return xx[..., idx] @ B.T


def cmd_b(args):
    log = logger("log.txt")
    log("== checks b, c, d: a small case of a 2018 piece, the planted path and band weights ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = load_bank()
    notes, ends, y, T = load_piece(P142, 73.0, 4.0)
    D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
    h = planted()
    log(f"   piece {P142} from 73 s, {T / SR:.1f} s: {D.S} strikes, {D.N} columns ({2 * D.N} real), {D.skipped} skipped; "
        f"path: planted_hall(+6 dB), seeds 1000 + 10 c + r")
    t0 = time.perf_counter()
    P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float64)
    lw = band_weights(P)
    P.set_weights(lw)
    P.build_blocks()
    tb = time.perf_counter() - t0
    a64, i64 = P.solve(tol=1e-13, maxiter=3000)
    log(f"   GPU float64: blocks built in {tb:.1f} s; {i64['iters']} iterations to {i64['resid'][-1]:.1e}")
    # ---- the dense build
    t0 = time.perf_counter()
    X = dense_columns(D)
    Xr = np.concatenate([X.real, -X.imag], 1)                           # [T, 2N]
    del X
    Tp, F, N = P.Tp, P.F, st2.NM
    B = dense_mdct_basis()
    reg = np.array([st2.reg_of(k) for k in D.key])
    colreg = np.concatenate([np.full(D.K[s], reg[s]) for s in range(D.S)])
    colreg = np.concatenate([colreg, colreg])
    Psi = np.zeros((2, F, N, 2 * D.N))
    for c in range(2):
        Z = np.zeros((Tp, 2 * D.N))
        for r in np.unique(colreg):
            m = np.nonzero(colreg == r)[0]
            Z[:T, m] = fftconvolve(Xr[:, m], h[c, r][:, None], axes=0)[:T]
        for j0 in range(0, 2 * D.N, 256):
            Psi[c, :, :, j0:j0 + 256] = np.moveaxis(dense_mdct(Z[:, j0:j0 + 256].T, B), 0, -1)
        del Z
    Psi = Psi.reshape(2, F * N, 2 * D.N)
    lwn = lw.cpu().numpy().reshape(-1)
    Ypad = np.concatenate([y, np.zeros((2, Tp - T))], 1)
    Yd = dense_mdct(Ypad, B).reshape(2, -1)
    Hd = Psi[0].T @ (lwn[:, None] * Psi[0]) + Psi[1].T @ (lwn[:, None] * Psi[1])
    bd = Psi[0].T @ (lwn * Yd[0]) + Psi[1].T @ (lwn * Yd[1])
    yerr = float(np.linalg.norm(Yd.reshape(2, F, N) - P.Y.cpu().numpy()) / np.linalg.norm(Yd))
    del Psi
    Nn = D.N
    Qd = np.zeros_like(Hd)
    for s in range(D.S):
        sl = np.arange(D.off[s], D.off[s + 1])
        Q = D.pinv2(s)
        Qd[np.ix_(sl, sl)] += Q.real; Qd[np.ix_(sl, sl + Nn)] += -Q.imag
        Qd[np.ix_(sl + Nn, sl)] += Q.imag; Qd[np.ix_(sl + Nn, sl + Nn)] += Q.real
    Hd = Hd + Qd
    Hd = (Hd + Hd.T) / 2
    cf = np.linalg.cholesky(Hd)
    xd = np.linalg.solve(cf.T, np.linalg.solve(cf, bd))
    ad = xd[:Nn] + 1j * xd[Nn:]
    td = time.perf_counter() - t0
    log(f"   dense: built and solved in {td:.0f} s; the data's transform against the GPU's: {yerr:.1e}")
    e64 = np.linalg.norm(a64.cpu().numpy() - ad) / np.linalg.norm(ad)
    log(f"   b. amplitudes, GPU float64 against dense: relative difference {e64:.2e} (criterion 1e-6) -> {'pass' if e64 < 1e-6 else 'MISS'}")
    # ---- blocks
    sup = np.array([[int(D.on[s]), int(D.on[s]) + int(D.L[D.off[s]:D.off[s + 1]].max())] for s in range(D.S)])
    over = np.array([np.any((sup[:, 0] < sup[s, 1]) & (sup[:, 1] > sup[s, 0]) & (np.arange(D.S) != s)) for s in range(D.S)])
    Sig = np.linalg.inv(Hd)
    e_prec, e_cov = [], []
    ld_dense_blocks, ld_probe = 0.0, 0.0
    for s in range(D.S):
        sl = np.concatenate([np.arange(D.off[s], D.off[s + 1]), Nn + np.arange(D.off[s], D.off[s + 1])])
        Hs_d = Hd[np.ix_(sl, sl)]
        Hs_p = P.blocks[s].cpu().numpy()
        e_prec.append(np.linalg.norm(Hs_p - Hs_d) / np.linalg.norm(Hs_d))
        Ss_d = Sig[np.ix_(sl, sl)]
        Ss_p = np.linalg.inv(Hs_p)
        e_cov.append(np.linalg.norm(Ss_p - Ss_d) / np.linalg.norm(Ss_d))
        ld_dense_blocks += np.linalg.slogdet(Ss_d)[1]
        ld_probe += -np.linalg.slogdet(Hs_p)[1]
    e_prec, e_cov = np.array(e_prec), np.array(e_cov)
    log(f"   b. the probed blocks H_ss against the dense H's blocks: largest relative error {e_prec.max():.1e} (n {D.S})")
    for nm, m in (("strikes alone in time", ~over), ("strikes overlapping others", over)):
        if m.any():
            log(f"      posterior blocks, H_ss^-1 against the dense (H^-1)_ss, {nm} (n {m.sum()}): largest relative error "
                f"{e_cov[m].max():.2e}, median {np.median(e_cov[m]):.2e}")
    # ---- c: float32
    P32 = st2.Piece(D, y, h, lw.to(torch.float32), dev, torch.float32)
    P32.blocks = {s: b for s, b in P.blocks.items()}
    P32._pc = None
    for tol in (1e-4, 1e-6):
        a32, i32 = P32.solve(tol=tol, maxiter=3000)
        e32 = np.linalg.norm(a32.cpu().numpy() - ad) / np.linalg.norm(ad)
        log(f"   c. float32, tolerance {tol:.0e}: {i32['iters']} iterations, final residual {i32['resid'][-1]:.1e}; "
            f"amplitudes against dense {e32:.2e} (reported, not judged)")
    a32, i32 = P32.solve(tol=1e-12, maxiter=600)
    e32 = np.linalg.norm(a32.cpu().numpy() - ad) / np.linalg.norm(ad)
    a32d = a32.to(torch.complex128)
    b64 = P.rhs()
    tr = float(torch.linalg.norm(b64 - P.H(a32d)) / torch.linalg.norm(b64))
    log(f"   c. float32 floor: after {i32['iters']} iterations the recursive residual reads {i32['resid'][-1]:.1e}, the true one "
        f"(float64 operator) {tr:.1e}; amplitudes against dense {e32:.2e}")
    # where the floor comes from: the float32 operator against the float64 one on a random vector
    av = a64 / torch.linalg.norm(a64)
    d_op = float(torch.linalg.norm(P32.H(av.to(torch.complex64)).to(torch.complex128) - P.H(av)) / torch.linalg.norm(P.H(av)))
    ev = torch.linalg.eigvalsh(torch.as_tensor(Hd))
    log(f"   c. the float32 operator against float64 at the solution's direction: {d_op:.1e}; the dense H's condition number "
        f"{float(ev.max() / ev.min()):.1e}")
    # ---- d: log-determinants
    ld_dense = -np.linalg.slogdet(Hd)[1]
    ld_Q = P.prior.logdet()
    nsamp = 2 * Tp
    bits = lambda v: v / (nsamp * np.log(2))
    log(f"   d. log det of the posterior covariance (nats): dense {ld_dense:.1f}; sum of the dense posterior's per-strike "
        f"blocks {ld_dense_blocks:.1f}; sum of the probed blocks (-log det H_ss) {ld_probe:.1f}")
    occ_d = 0.5 * (ld_dense + ld_Q)
    occ_p = 0.5 * (ld_probe + ld_Q)
    log(f"   d. the Occam term 1/2 log det(Sigma_post Q), bits per sample of audio (both channels, {nsamp} samples): dense "
        f"{bits(occ_d):+.4f}, probed blocks {bits(occ_p):+.4f}, dense posterior's blocks {bits(0.5 * (ld_dense_blocks + ld_Q)):+.4f}; "
        f"per column {occ_d / D.N / np.log(2):+.2f} bits (dense)")
    np.savez(os.path.join(OUT, "check_b.npz"), e_prec=e_prec, e_cov=e_cov, over=over, a64=a64.cpu().numpy(), ad=ad)


# ------------------------------------------------------------------ readings on whole pieces

def perturbed_lam(st, rng, cents=1.0, rate=0.05):
    lam = {}
    for k in st.keys:
        f, r, cl = st.base[k]
        sgn = rng.choice([-1.0, 1.0])
        f2 = f * 2 ** (sgn * cents / 1200)
        r2 = r * (1 + rate * rng.choice([-1.0, 1.0], size=len(r)))
        lam[k] = torch.as_tensor((-r2 + 2j * np.pi * f2) / SR, device=st.dev)
    return lam


def cmd_read(args):
    log = logger("log.txt")
    log("== readings on whole pieces (float32): iteration, cold solve, k warm, memory ==")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    models, damp = load_bank()
    h = planted()
    for pid in args.pieces:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        notes, ends, y, T = load_piece(pid)
        mins = T / SR / 60
        t0 = time.perf_counter()
        D = gc.Design(T, notes, ends, models, damp, 1e-6, attack=False)
        P = st2.Piece(D, y, h, np.ones((1, 1)), dev, torch.float32)
        P.set_weights(band_weights(P).to(torch.float32))
        torch.cuda.synchronize(); tl = time.perf_counter() - t0
        log(f"   piece {pid}: {T / SR:.0f} s, {D.S} strikes, {D.N} columns; design and upload {tl:.0f} s")
        a = torch.zeros(D.N, dtype=P.cdtype, device=dev)
        P.H(a); torch.cuda.synchronize()
        ts = []
        for _ in range(3):
            t1 = time.perf_counter(); P.H(a); torch.cuda.synchronize(); ts.append(time.perf_counter() - t1)
        log(f"      one H apply (synth, path, transform, weights and back, prior): {min(ts) * 1e3:.0f} ms = {min(ts) / mins * 1e3:.1f} ms per minute")
        t1 = time.perf_counter(); P.build_blocks(); P.precond_setup(); torch.cuda.synchronize(); tb = time.perf_counter() - t1
        log(f"      the per-strike blocks by probing and their inverses: {tb:.1f} s = {tb / mins:.1f} s per minute")
        a1, i1 = P.solve(tol=1e-4, maxiter=200)
        log(f"      cold solve: {i1['iters']} iterations, relative residual {i1['resid'][-1]:.1e} "
            f"({'tolerance reached' if i1['resid'][-1] <= 1e-4 else 'the cap of 200'}); {i1['sec_per_iter'] * 1e3:.0f} ms per iteration "
            f"= {i1['sec_per_iter'] / mins * 1e3:.1f} ms per minute; residual at 20/50/100: "
            + "/".join(f"{i1['resid'][min(n, len(i1['resid']) - 1)]:.1e}" for n in (20, 50, 100)))
        rng = np.random.default_rng(7)
        P.st.set_lam(perturbed_lam(P.st, rng))
        a2, i2 = P.solve(x0=a1, tol=1e-4, maxiter=200)
        log(f"      warm after every key's tuning moved 1 cent and every mode's rate 5 % (blocks not rebuilt): k = {i2['iters']} "
            f"to {i2['resid'][-1]:.1e}; start residual {i2['resid'][0]:.1e}")
        P.build_blocks(); P.precond_setup()
        a3, i3 = P.solve(x0=a1, tol=1e-4, maxiter=200)
        log(f"      the same with the blocks rebuilt: k = {i3['iters']} to {i3['resid'][-1]:.1e}")
        it = i1["sec_per_iter"] / mins
        for k in (i2["iters"], i3["iters"], 20, 200):
            log(f"      (k + 2) x the iteration: k = {k}: {(k + 2) * it:.2f} s per minute")
        pk = torch.cuda.max_memory_allocated() / 2 ** 30
        log(f"      peak GPU memory {pk:.1f} GiB = {pk / mins:.2f} GiB per minute; at that rate 14 GB holds {14 / (pk / mins):.0f} min")
        del P, D
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--pieces", nargs="*", default=[P142, P702])
    args = ap.parse_args()
    {"a": cmd_a, "b": cmd_b, "read": cmd_read}[args.cmd](args)

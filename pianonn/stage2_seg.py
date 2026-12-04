"""Stage 2's training on segments (the plan's D24; the second night's brief, rung A).

A step works on one window of one piece: samples [w0, w1) (multiples of the hop), the lead [w0, t0) and the segment
[t0, w1). The window's model is stage 2's (pianonn/stage2.py, stage2_ctx.py, stage2_rows.py) with the strikes whose
onset lies in the window; the strikes before w0 are not in it (the lead is there so that the segment's frames have
their strikes' tails through the path). The window is padded with one hop of zeros, so the circular transform's last
frame holds the padding and the window's first hop; that frame is left out (mask 0) in every window.

The segment's objective is the conditional likelihood of its frames given the lead's (decision: the brief's "the
objective counts the segment's frames only", made exact so that the envelope theorem holds for its gradient):

    log p(y_seg | y_lead) = log p(y_window) - log p(y_lead)

each a marginal likelihood with the amplitudes integrated out (the Occam term left out, as in the first night: U5).
log p(y_lead) is the same model restricted to the lead's frames: frames f with f N < t0 - w0 (frame f covers
[f N, f N + 2 N)). It is computed on a small piece over [w0, t0 + 2 N) with the strikes whose onset is before
t0 + 2 N, its frames from t0 - w0 on left out (mask 0): every strike whose sound reaches a lead frame is in it, and
the lead frames' columns, weights and maps are the window's (checked in scripts/stage2_loop_check.py).

Context (open strings, re-strikes, pedals, note-off noises) is read from every note of the piece, shifted to the
window; the halo is injected by the window's strikes only (the model's strikes), as the strikes' own columns are.
"""

import math
import numpy as np
import torch

from . import grown_ctx as gc, stage2 as st2, stage2_ctx as sc, stage2_rows as rw
from .bench import effective_ends

SR = st2.SR
NM = st2.NM
F64 = torch.float64


# ---------------------------------------------------------------- per-piece pitch (the plan's D16: one offset per piece)

_lam_prev = st2.Theta.lam


def _lam_pitch(self):
    """Theta.lam with the piece's pitch offset (cents) added to every key's tuning (0 when absent)."""
    p = getattr(self, "pitch", None)
    if p is None:
        return _lam_prev(self)
    tune = self.tune
    self.tune = tune + p
    try:
        return _lam_prev(self)
    finally:
        self.tune = tune


st2.Theta.lam = _lam_pitch
if "pitch" not in sc.CtxTheta.KINDS:
    sc.CtxTheta.KINDS = sc.CtxTheta.KINDS + ("pitch",)
_ctx_init_prev = sc.CtxTheta.__init__


def _ctx_init_pitch(self, st, h, dev, damp0, **kw):
    _ctx_init_prev(self, st, h, dev, damp0, **kw)
    self.pitch = torch.zeros((), dtype=F64, device=dev)


sc.CtxTheta.__init__ = _ctx_init_pitch


# ---------------------------------------------------------------- caches (the per-window builds re-read the same tables)

_soft_prev = sc.soft_log_ratio
_soft_cache = {}


def _soft_cached(model, key, vel):
    k = (int(key), int(vel))
    if k not in _soft_cache:
        _soft_cache[k] = _soft_prev(model, key, vel)
    return _soft_cache[k]


sc.soft_log_ratio = _soft_cached

_att_cache = {}
_tab_cache = {}


class AttackWavesCached(sc.AttackWaves):
    """sc.AttackWaves with each (key, velocity)'s band waveforms kept between windows (the same computation)."""

    def __init__(self, D, dev, dtype):
        import argparse, sys
        sys.path.insert(0, "scripts")
        import grown_modal as gm
        self.D, self.dev, self.dtype = D, dev, dtype
        uniq, idx = {}, np.zeros(D.S, np.int64)
        for s in range(D.S):
            kv = (int(D.key[s]), int(D.vel[s]))
            if kv not in uniq:
                uniq[kv] = len(uniq)
            idx[s] = uniq[kv]
        rows = []
        for (k, v), u in sorted(uniq.items(), key=lambda x: x[1]):
            if (k, v) not in _att_cache:
                if k not in _tab_cache:
                    _tab_cache[k] = gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=sc.ATT_TABLES), k)
                tab = _tab_cache[k]
                Lw = int(tab["resid"].shape[-1])
                masks = sc._band_masks(Lw)
                mk = getattr(D.models[k], "own", D.models[k])   # step 1b: the table indexes the key's own modes
                r = np.mean([gm.strike_for(mk, tab, float(v), take=t)[1] for t in range(tab["resid"].shape[1])], 0)
                R = np.fft.rfft(r)
                _att_cache[(k, v)] = np.fft.irfft(R[None, :] * masks, Lw)
            rows.append(_att_cache[(k, v)])
        if rows:
            W = np.stack(rows)
            self.Lw = W.shape[-1]
        else:
            self.Lw = 3648
            W = np.zeros((0, len(st2.OCT), self.Lw))
        masks = sc._band_masks(self.Lw)
        self.W = torch.as_tensor(W, dtype=dtype, device=dev)
        eb = np.sum(W ** 2, -1)
        share = masks.sum(1) / masks.shape[1]
        self.sband = (eb / np.maximum(eb.sum(1, keepdims=True), 1e-300)) / share[None, :] if len(W) else np.zeros((0, len(st2.OCT)))
        self.u = torch.as_tensor(idx, device=dev)
        self.reg = torch.as_tensor([st2.reg_of(int(k)) for k in D.key], dtype=torch.int64, device=dev)
        self.key = np.asarray(D.key)
        self.cont = None

    def waves(self, att_logg, kidx):
        Wg = super().waves(att_logg, kidx)
        if self.cont is not None:
            Wg = Wg * (~self.cont).to(Wg.dtype)[:, None]
        return Wg


# ---------------------------------------------------------------- a piece's data and its windows

class Source:
    """One training piece: y [2, T] (numpy), notes [N, 4] (key, onset s, offset s, velocity: the MIDI given to the
    fit), z (the MIDI's controller arrays), notes_true (a known answer's true times) or None."""

    def __init__(self, pid, y, notes, z, notes_true=None):
        self.pid = pid
        y = np.asarray(y, np.float32)
        self.T_data = y.shape[1]
        Tp = -(-y.shape[1] // NM) * NM                     # padded with zeros to whole hops
        self.y = np.ascontiguousarray(np.concatenate([y, np.zeros((2, Tp - y.shape[1]), np.float32)], 1))
        self.T = self.y.shape[1]
        self.E = None              # [R, 3, F, N] float32 (CPU): the strikes' prior predictive energy over the piece
        self.blocks = {}           # note index -> H_ss (float64, CPU), from the whole-piece reference
        self.ref_step = None
        self.notes = np.asarray(notes, float)
        self.z = {k: np.asarray(v) for k, v in dict(z).items()}
        self.notes_true = notes_true
        sus_t = np.asarray(self.z.get("sustain_t", np.zeros(0)), float)
        sus_v = np.asarray(self.z.get("sustain_v", np.zeros(0)), float)
        self.ends = effective_ends(self.notes, sus_t, sus_v) if len(self.notes) else np.zeros(0)
        self.cache_a = {}          # note index -> the strike's last solved amplitudes (complex, CPU)

    @property
    def seconds(self):
        return self.T / SR


def shift_z(z, s0):
    out = dict(z)
    for k in ("sustain_t", "sostenuto_t", "soft_t"):
        if k in z:
            out[k] = np.asarray(z[k], float) - s0
    return out


ROWS_USE = ("open", "contact", "halo")   # the rows in the windows' variance (rung D reads them one at a time)
CONT_RELEASED = 0.2   # s: a note released (pedal included) this long before the window's start is left out (decision)


def build_window(src, w0, w1, strike_end, mask_lo, mask_hi, th, models, rp, dev, dt=torch.float32, cont=True):
    """The model of src's samples [w0, w1) (multiples of NM) plus one hop of zeros: strikes with onset in
    [w0, w0 + strike_end) samples, and (cont) the strikes still sounding at w0 as continuations: each a strike from
    the window's first sample, its amplitudes those of the modes at w0, its prior the strike's propagated by the modes'
    own decay and phase over the time since its onset (decision: the dampers and the pedal before w0 left out of the
    prior), no attack (it is past), no halo (injected at its onset). A continuation is a note whose effective end
    (pedal included) is after w0 - CONT_RELEASED and whose slowest mode is above the columns' cut (80 dB) at w0.
    Frames counted: [mask_lo, mask_hi). Returns a dict (P, var, rows, D, idx: the window strikes' note indices in
    src.notes, cont: the continuations' mask)."""
    assert w0 % NM == 0 and w1 % NM == 0 and w1 > w0
    T = w1 - w0
    s0 = w0 / SR
    notes = src.notes.copy()
    notes[:, 1:3] -= s0
    on_samp = np.round(notes[:, 1] * SR)
    sel = np.nonzero((on_samp >= 0) & (on_samp < strike_end))[0]
    cidx = np.zeros(0, np.int64)
    if cont:
        rmin = np.array([float(models[int(k)].rate.min()) if int(k) in models else np.inf for k in notes[:, 0]])
        cidx = np.nonzero((on_samp < 0) & (src.ends - s0 > -CONT_RELEASED) & (-notes[:, 1] * rmin < gc.CUT))[0]
    allidx = np.concatenate([cidx, sel])
    notes_d = notes[allidx].copy()
    # a continuation starts at its strike's first row boundary in the window (rows of BLK from the onset): its columns
    # are then the strike's own, up to a constant per mode (its amplitude), with the same row controls
    on_w = np.round(src.notes[cidx, 1] * SR).astype(np.int64) - w0
    kb = (-on_w + st2.BLK - 1) // st2.BLK
    cont_on = on_w + kb * st2.BLK                                  # in [0, BLK)
    notes_d[:len(cidx), 1] = cont_on / SR
    # the notes that bear on the window's context: sounding after its start, struck before its end
    rel = np.nonzero((src.ends - s0 > -0.5) & (notes[:, 1] < T / SR))[0]
    notes_r = notes[rel]
    zw = shift_z(src.z, s0)
    ctl = sc.Ctl(zw)
    D = DesignLite(T, notes_d, notes_d[:, 2].copy(), models, {}, 1e-6, attack=False)
    idx = allidx[D.note_idx]
    D.cont = D.note_idx < len(cidx)                               # the continuations come first in notes_d
    dts = np.zeros(len(allidx)); dts[:len(cidx)] = kb * st2.BLK
    D.cont_dt = dts[D.note_idx]                                   # samples since the onset (whole rows)
    D.t_on = np.where(D.cont, notes[idx, 1], D.t_on)                          # the soft pedal at the true onset
    damp = {k: float(torch.exp(th.log_damp[th.kidx[k]])) for k in D.kd}
    notes_st = notes[allidx]                                      # the true onsets: the sostenuto latch reads them
    st = sc.CtxStrikes(D, notes_st, ctl, dev, dt, damp=damp, c0=th.damp_c0.detach().cpu().numpy(),
                       w=torch.exp(th.damp_logw).detach().cpu().numpy(), delay=th.damp_delay.detach().cpu().numpy())
    kind, reg, tt = sc.noise_events(notes_r, ctl, T)
    P = st2.Piece(D, src.y[:, w0:w1], th.h.detach().cpu().numpy(), np.ones((1, 1)), dev, dt, st=st)
    # one hop of zeros after the window: the circular transform's last frame then holds no wrapped data of the end
    P.Tp = T + NM
    P.F = P.Tp // NM
    P.Y = P.mdct.fwd(P.pad(torch.as_tensor(src.y[:, w0:w1], dtype=dt, device=dev)))
    P.ev = sc.Events(kind, reg, tt, T, dev, dt)
    P.att = AttackWavesCached(D, dev, dt)
    P.att.cont = torch.as_tensor(D.cont, device=dev)
    P.att_theta = th
    th.attach(D, ctl)
    rows = rw.PieceRows(notes_r, zw, models, P.F, dev)
    hm = np.round(notes_r[:, 1] * SR) >= 0                       # the halo from the window's own strikes
    rows.h_frame, rows.h_key, rows.h_pow = rows.h_frame[hm], rows.h_key[hm], rows.h_pow[hm]
    var = rw.RowVariance(P, rows, rp, use=ROWS_USE)
    var.use_attack = True
    var.edt = F64                                                 # the rows' products in float64 (scripts/stage2_loop_check.py lead)
    # the attack profile on the padded frames (the last frame is the padding's: zero); none for the continuations
    sband = P.att.sband[P.att.u.cpu().numpy()] * (~D.cont)[:, None] if D.S else None
    A = st2.attack_profile(D, sband)                              # [R, F - 1, B]
    A = np.concatenate([A, np.zeros((A.shape[0], P.F - A.shape[1], A.shape[2]))], 1)
    var.Att = torch.as_tensor(A.transpose(1, 0, 2).reshape(A.shape[1], -1), device=dev)
    var._att_D = D
    m = torch.zeros(P.F, dtype=F64, device=dev)
    m[mask_lo:mask_hi] = 1.0
    P.fmask = m
    return {"P": P, "var": var, "rows": rows, "D": D, "idx": idx, "cont": D.cont, "w0": w0, "w1": w1, "src": src}


def drop_window(W, th):
    """Release a window's references held elsewhere (theta's prior context), and the weights' autograd graph: P.lw
    and P.ldl from a differentiable apply hold the variance's checkpoint, whose hooks (C++, unseen by Python's gc)
    close over var, and var.P is P, so the window was never freed unless a later no-grad apply replaced them (the
    path's step did in training; the held-out fit, path fixed, kept every window: 2026-12-04, runs/two_stage/rungE/oom_diag)."""
    th._pctx.pop(id(W["D"]), None)
    P = W.get("P")
    if P is not None:
        P.lw = None
        P.ldl = None


def apply(P, th, var):
    """Piece.apply, then the weights of the frames not counted set to zero."""
    P.apply(th, var)
    P.lw = P.lw * P.fmask.to(P.lw.dtype)[None, :, None]


def wparts(P, a, th, var):
    """The window's likelihood at fixed amplitudes over its counted frames (nats; differentiable in theta): the data
    term (the attacks through the strikes' path call), the amplitudes' prior, 1/2 log det Lam, the constant."""
    apply(P, th, var)
    P._add_extra = True
    try:
        R = P.Y0 - P.A(a)
    finally:
        P._add_extra = False
    m = P.fmask
    out = {"data": -0.5 * torch.sum(R * P.weight(R)).to(F64),
           "amp_prior": -0.5 * torch.real(torch.vdot(a, P.prior_apply(a))).to(F64),
           "logdet_lam": 0.5 * torch.sum(P.ldl.to(F64) * m[:, None]),
           "const": torch.tensor(-0.5 * 2 * float(m.sum()) * NM * math.log(2 * math.pi), dtype=F64)}
    return out


def ncoef(P):
    return 2 * float(P.fmask.sum()) * NM


# ---------------------------------------------------------------- the whole-piece reference: kappa's map and the blocks

def probe_merged(P, var, want_E=True, want_blocks=True, strikes=None):
    """One pass over the strikes (each strike's columns convolved with the path once): its block H_ss = Psi^T Lam Psi
    + Q (float64) under the current weights, and its prior predictive energy added to E [R, 3, F, N] (float32), from
    the same coefficients (stage2._probe_pass_chunked does the two in separate passes)."""
    D = P.D
    E = torch.zeros(st2.NREG, 3, P.F, NM, dtype=torch.float32, device=P.dev) if want_E else None
    blocks = {}
    for s in (range(D.S) if strikes is None else strikes):
        cols = P.st.columns(s)
        Q = P.prior.real_block(s).to(P.dev)
        G = None
        Lc = None
        if want_E:
            M = torch.linalg.inv(Q)
            Lc = torch.linalg.cholesky((M + M.T) / 2)
        r = int(P.st.reg[s])
        for frames, C in P._strike_chunks(s, cols):
            if want_blocks:
                lw = P.lw[:, frames, :].to(C.dtype)
                Z = torch.stack([lw[0] * C[0] + lw[1] * C[1], lw[1] * C[0] + lw[2] * C[1]])
                n2 = C.shape[1]
                g = C.reshape(2, n2, -1)[0] @ Z.reshape(2, n2, -1)[0].T + C.reshape(2, n2, -1)[1] @ Z.reshape(2, n2, -1)[1].T
                G = g if G is None else G + g
            if want_E:
                U = torch.einsum("im,cifn->cmfn", Lc.to(C.dtype), C)
                e = torch.stack([(U[0] ** 2).sum(0), (U[0] * U[1]).sum(0), (U[1] ** 2).sum(0)]).to(torch.float32)
                E[r].index_add_(1, frames, e)
        if want_blocks:
            G = G.to(F64)
            blocks[s] = ((G + Q + (G + Q).T) / 2).cpu()
    return blocks, E


def build_reference(src, th, models, rp, dev, dt=torch.float32):
    """The whole piece as one window (every frame counted but the last two: the end's and the wrapped one)."""
    F = src.T // NM + 1
    return build_window(src, 0, src.T, src.T, 0, F - 2, th, models, rp, dev, dt)


def refresh_reference(src, th, models, rp, dev, want_E=True, want_blocks=True, dt=torch.float32):
    """The piece's kappa map (src.E, CPU) and blocks (src.blocks by note index), from a whole-piece build under the
    current numbers, path, noise and gains (th must hold the piece's own log_noise and gain). The blocks are probed
    under the weights with the previous E (decision: one pass; a preconditioner and the EM's posterior blocks)."""
    W = build_reference(src, th, models, rp, dev, dt)
    P, var = W["P"], W["var"]
    with torch.no_grad():
        if src.E is not None:
            var.E = src.E.to(dev)
        apply(P, th, var)
        blocks, E = probe_fast(P, var, want_E, want_blocks)
    if want_E:
        src.E = E.cpu()
    if want_blocks:
        idx = W["idx"]
        src.blocks = {int(idx[s]): b for s, b in blocks.items()}
    drop_window(W, th)
    del W, P, var
    torch.cuda.empty_cache()


def window_E(src, w0, F):
    """[R, 3, F, N] on the window's frames from the piece's map (the window's last frame, the padding's, zero)."""
    g0 = w0 // NM
    E = torch.zeros(st2.NREG, 3, F, NM, dtype=torch.float32)
    n = min(F - 1, src.E.shape[2] - g0)
    E[:, :, :n] = src.E[:, :, g0:g0 + n]
    return E


def _real(Q, dev):
    Q = torch.as_tensor(Q, device=dev)
    return torch.cat([torch.cat([Q.real, -Q.imag], 1), torch.cat([Q.imag, Q.real], 1)], 0).to(F64)


def window_setup(W, th, dev, batched=True):
    """kappa's map from the piece, the blocks from the piece's by note, the preconditioner, the events' diagonal;
    batched: the prior and the preconditioner padded to the largest K (windows; not a whole piece: memory)."""
    P, var, src = W["P"], W["var"], W["src"]
    var.E = window_E(src, W["w0"], P.F).to(dev)
    D = P.D
    blocks = {s: src.blocks[int(W["idx"][s])].to(dev) for s in range(D.S) if not (W.get("cont") is not None and W["cont"][s])}
    cl = [s for s in range(D.S) if W.get("cont") is not None and W["cont"][s]]
    if cl:
        # the continuations' blocks probed in the window (decision: their columns are the strike's tail from the
        # continuation's start, damped or not; the whole piece's block of the strike preconditioned them badly,
        # scratch/stage2b/cont_blocks.py: 135 iterations against 85 with the window's own blocks)
        with torch.no_grad():
            apply(P, th, var)
            try:
                own = probe_fast(P, var, want_E=False, want_blocks=True, strikes=cl)[0]
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()                 # fragmentation: one retry with the cache released
                own = probe_fast(P, var, want_E=False, want_blocks=True, strikes=cl)[0]
        blocks.update({s: v.to(dev) for s, v in own.items()})
    P.blocks = blocks
    with torch.no_grad():
        apply(P, th, var)
        P.precond_setup()
        event_setup_batched(P)
        if batched:
            batch_setup(P)
            batch_precond_setup(P)
    if batched:
        P.prior_apply = lambda a, P=P: prior_apply_batched(P, a)
        P.precond = lambda r, P=P: precond_batched(P, r)


# ---------------------------------------------------------------- a faster probe (the same coefficients as stage2's)

def strike_chunks_fast(P, s, cols=None, budget=2.5e9, z_budget=1.2e9):
    """stage2._strike_chunks' coefficients: strike s's real columns through gain, path and transform, in chunks of
    frames (frames [nfc] global, C [2, 2K, nfc, N]). One convolution per strike (in column steps within budget
    bytes), the chunks gathered without host synchronisation; a strike whose convolved columns exceed z_budget bytes
    goes through stage2's chunked overlap-save instead (memory)."""
    N = NM
    if cols is None:
        cols = P.st.columns(s)
    pdt = getattr(P, "probe_dtype", None) or P.dtype
    n2, Lm = 2 * cols.shape[0], cols.shape[1]
    on = int(P.D.on[s])
    r = int(P.st.reg[s])
    L = P.path.L
    ln = min(Lm + L - 1, P.T - on)
    max_frames = int(min(64, max(8, 3e8 // (2 * n2 * 2 * N * 8))))
    if 2 * n2 * ln * 4 > z_budget:
        # the long path reads the columns in place: the copy below was made first and wasted (step 1b's reading,
        # 3.9 GiB for one strike under its fitted decays, 2026-12-04)
        yield from strike_chunks_long(P, s, cols, max_frames)
        return
    psi = torch.cat([cols.real, -cols.imag], 0)
    f0 = on // N - 1
    f1 = (on + ln - 1) // N
    whole = f1 - f0 + 1 >= P.F
    if whole:
        f0, f1 = 0, P.F - 1
    nf = st2.next_fast(Lm + L)
    Hf = torch.fft.rfft(P.path.h[:, r, :].to(pdt), nf)
    gain = P.gain[:, None, None].to(pdt)
    z = torch.empty(2, n2, ln + 1, dtype=pdt, device=P.dev)
    z[:, :, ln] = 0.0                                             # an index for "outside": zero
    step = max(1, int(budget // (nf * 8 * 6)))
    for j0 in range(0, n2, step):
        z[:, j0:j0 + step, :ln] = torch.fft.irfft(Hf[:, None, :] * torch.fft.rfft(psi[j0:j0 + step].to(pdt), nf)[None], nf)[:, :, :ln]
    z[:, :, :ln] *= gain
    nfr = f1 - f0 + 1
    ar = torch.arange((max_frames + 1) * N, device=P.dev)
    for j in range(0, nfr, max_frames):
        nfc = min(max_frames, nfr - j)
        g0 = f0 + j
        pos = (ar[:(nfc + 1) * N] + g0 * N) % P.Tp
        rel = torch.remainder(pos - on, P.Tp) if whole else pos - on
        idx = torch.where((rel >= 0) & (rel < ln), rel, torch.full_like(rel, ln))
        buf = z[:, :, idx]
        C = P.mdct.frames_fwd(buf.unfold(-1, 2 * N, N))
        yield (torch.arange(nfc, device=P.dev) + g0) % P.F, C


def strike_chunks_long(P, s, cols, max_frames):
    """stage2._strike_chunks' overlap-save path for a strike too long for one convolution, with each chunk's positions
    split into runs of consecutive offsets from the onset: a strike that covers the whole circle wraps inside a chunk,
    and one segment from the chunk's smallest to largest offset spanned the strike's whole length (1.8 GiB in one
    allocation, rung C's step 28, 2026-12-03)."""
    N = NM
    pdt = getattr(P, "probe_dtype", None) or P.dtype
    K, Lm = cols.shape
    n2 = 2 * K

    def psi_rows(j0, j1, a0, a1):
        """Rows [j0, j1) of [cols.real; -cols.imag] over samples [a0, a1), without the whole copy (rung C's floor run:
        a long continuation's copy took 1.7 GiB)."""
        parts = []
        if j0 < K:
            parts.append(cols[j0:min(j1, K), a0:a1].real)
        if j1 > K:
            parts.append(-cols[max(j0, K) - K:j1 - K, a0:a1].imag)
        return torch.cat(parts, 0) if len(parts) > 1 else parts[0]

    on = int(P.D.on[s])
    r = int(P.st.reg[s])
    L = P.path.L
    ln = min(Lm + L - 1, P.T - on)
    f0 = on // N - 1
    f1 = (on + ln - 1) // N
    whole = f1 - f0 + 1 >= P.F
    if whole:
        f0, f1 = 0, P.F - 1
    h_r = P.path.h[:, r, :].to(pdt)
    gain = P.gain[:, None, None].to(pdt)

    def seg_z(r0, r1):
        out = torch.zeros(2, n2, r1 - r0, dtype=pdt, device=P.dev)
        a0, a1 = max(r0 - L + 1, 0), min(r1, Lm)
        if a1 <= a0:
            return out
        nfs = st2.next_fast(a1 - a0 + L)
        Hs = torch.fft.rfft(h_r, nfs)
        step = max(1, int(3e8 // (nfs * 8 * 4)))
        for j0 in range(0, n2, step):
            seg = psi_rows(j0, min(j0 + step, n2), a0, a1).to(pdt)
            full = torch.fft.irfft(Hs[:, None, :] * torch.fft.rfft(seg, nfs)[None, :, :], nfs)
            out[:, j0:j0 + step] = full[:, :, r0 - a0:r1 - a0]
        return out * gain

    nfr = f1 - f0 + 1
    for j in range(0, nfr, max_frames):
        nfc = min(max_frames, nfr - j)
        g0 = f0 + j
        pos = (np.arange((nfc + 1) * N) + g0 * N) % P.Tp
        rel = (pos - on) % P.Tp if whole else pos - on
        ok = (rel >= 0) & (rel < ln)
        buf = torch.zeros(2, n2, (nfc + 1) * N, dtype=pdt, device=P.dev)
        if ok.any():
            idx = np.nonzero(ok)[0]
            brk = np.nonzero((np.diff(idx) != 1) | (np.diff(rel[idx]) != 1))[0] + 1
            for run in np.split(idx, brk):
                r0, r1 = int(rel[run[0]]), int(rel[run[-1]]) + 1
                buf[:, :, int(run[0]):int(run[-1]) + 1] = seg_z(r0, r1)
        C = P.mdct.frames_fwd(buf.unfold(-1, 2 * N, N))
        yield torch.as_tensor((np.arange(nfc) + g0) % P.F, device=P.dev), C


def probe_fast(P, var, want_E=True, want_blocks=True, strikes=None):
    """probe_merged with strike_chunks_fast."""
    D = P.D
    E = torch.zeros(st2.NREG, 3, P.F, NM, dtype=torch.float32, device=P.dev) if want_E else None
    blocks = {}
    for s in (range(D.S) if strikes is None else strikes):
        cols = P.st.columns(s)
        Q = P.prior.real_block(s).to(P.dev)
        G = None
        Lc = None
        if want_E:
            M = torch.linalg.inv(Q)
            Lc = torch.linalg.cholesky((M + M.T) / 2)
        r = int(P.st.reg[s])
        for frames, C in strike_chunks_fast(P, s, cols):
            n2 = C.shape[1]
            if want_blocks:
                lw = P.lw[:, frames, :].to(C.dtype)
                Z0 = lw[0] * C[0] + lw[1] * C[1]
                Z1 = lw[1] * C[0] + lw[2] * C[1]
                g = C[0].reshape(n2, -1) @ Z0.reshape(n2, -1).T + C[1].reshape(n2, -1) @ Z1.reshape(n2, -1).T
                G = g if G is None else G + g
            if want_E:
                U = torch.einsum("im,cifn->cmfn", Lc.to(C.dtype), C)
                e = torch.stack([(U[0] ** 2).sum(0), (U[0] * U[1]).sum(0), (U[1] ** 2).sum(0)]).to(torch.float32)
                E[r].index_add_(1, frames, e)
        if want_blocks:
            G = G.to(F64)
            blocks[s] = ((G + Q + (G + Q).T) / 2).cpu()
    return blocks, E


# ---------------------------------------------------------------- the builds' static parts, kept between windows

_pinv_cache = {}


class DesignLite(gc.Design):
    """grown_ctx.Design without the CPU solver's batches (stage 2 builds its own columns) and with the strike prior's
    pseudo-inverse per (key, velocity) kept across windows (it depends on the bank alone)."""

    def _build_batches(self):
        self.batches = []

    def pinv2(self, s):
        k, v = int(self.key[s]), int(self.vel[s])
        if (k, v) not in _pinv_cache:
            _pinv_cache[(k, v)] = gc.Design.pinv2(self, s)
        Q = _pinv_cache[(k, v)]
        cont = getattr(self, "cont", None)
        if cont is not None and cont[s]:
            # a continuation: a(w0) = f a(onset), f = exp(lam dt) per mode -> 2 P'^-1 = f^-H (2 P^-1) f^-1
            # in the log domain: |f| underflowed to 0 on a long-held note in rung E (step 131) and 0/0 made the prior NaN
            z = np.asarray(self.kd[k]["lam"]) * float(self.cont_dt[s])
            f = np.exp(np.maximum(z.real, -gc.CUT) + 1j * z.imag)   # modes decayed past the cut held at it (decision: range)
            Q = Q / (np.conj(f)[:, None] * f[None, :])
        return Q

    def pinv2_orig(self, s):
        k, v = int(self.key[s]), int(self.vel[s])
        if (k, v) not in _pinv_cache:
            _pinv_cache[(k, v)] = gc.Design.pinv2(self, s)
        return _pinv_cache[(k, v)]


_spread_prev = rw.spread_kernel
_spread_cache = {}


def _spread_cached(N=NM, ngrid=256, W=rw.KW, b0=300):
    key = (N, ngrid, W, b0)
    if key not in _spread_cache:
        _spread_cache[key] = _spread_prev(N, ngrid, W, b0)
    return _spread_cache[key]


rw.spread_kernel = _spread_cached
gc_Design_window = DesignLite

from . import grown_fit as _gf

_qfor_prev = _gf.KeyModel.q_for


def _qfor_cached(self, vel):
    """KeyModel.q_for kept per model and velocity (the bank is fixed while stage 2 trains); a copy is returned."""
    c = self.__dict__.setdefault("_qcache", {})
    if vel not in c:
        c[vel] = _qfor_prev(self, vel)
    return np.array(c[vel], copy=True)


_gf.KeyModel.q_for = _qfor_cached



# ---------------------------------------------------------------- the prior and the preconditioner in one batch

def batch_setup(P):
    """Every strike's modes padded to the largest K: the gather index [S, Kmax] (padding -> a slot past the end) and
    the strike's 2 P^-1 [S, Kmax, Kmax] (complex, zero-padded); the preconditioner's block inverses in real form
    [S, 2 Kmax, 2 Kmax]. Replaces Piece.prior_apply's and Piece.precond's loops over keys (same products)."""
    D = P.D
    Km = int(D.K.max()) if D.S else 1
    S = D.S
    ar = torch.arange(Km, device=P.dev)
    off = torch.as_tensor(D.off[:-1], device=P.dev)
    Kt = torch.as_tensor(D.K, device=P.dev)
    ok = ar[None, :] < Kt[:, None]
    idx = torch.where(ok, off[:, None] + ar[None, :], torch.full_like(ok, D.N, dtype=torch.int64))
    P._bidx, P._bok, P._Km = idx, ok, Km
    P._bsel = torch.nonzero(ok.reshape(-1))[:, 0]                 # integer positions (no host sync when used)
    P._bflat = idx.reshape(-1)[P._bsel]
    Q = torch.zeros(S, Km, Km, dtype=P.cdtype, device=P.dev)
    for k, (sk, ix, Qk) in P.prior.per_key.items():
        K = Qk.shape[-1]
        Q[sk, :K, :K] = Qk
    P._bQ = Q


def batch_precond_setup(P):
    D = P.D
    Km = P._Km
    Mi = torch.zeros(D.S, 2 * Km, 2 * Km, dtype=P.dtype, device=P.dev)
    for k, (ix, Mk) in P._pc.items():
        sk = P.prior.per_key[k][0]
        K = Mk.shape[-1] // 2
        Mi[sk[:, None, None], torch.cat([torch.arange(K), Km + torch.arange(K)]).to(P.dev)[None, :, None],
           torch.cat([torch.arange(K), Km + torch.arange(K)]).to(P.dev)[None, None, :]] = Mk
    P._bMi = Mi


def _gather(P, v):
    vp = torch.cat([v[:P.D.N], torch.zeros(1, dtype=v.dtype, device=v.device)])
    return vp[P._bidx]                                            # [S, Km]


def _scatter(P, u, n):
    out = torch.zeros(n, dtype=u.dtype, device=u.device)
    out.index_put_((P._bflat,), u.reshape(-1)[P._bsel])
    return out


def prior_apply_batched(P, a):
    """Piece.prior_apply (the strikes' 2 P^-1 a, the events' 2 / sigma^2 a) in one batched product."""
    if P.prior.logg is not None:
        sc_ = torch.exp(-0.5 * P.prior.logg).to(P._bQ.dtype)
        x = _gather(P, a[:P.D.N] * sc_)
        y = torch.matmul(P._bQ, x[..., None])[..., 0]
        out = _scatter(P, y, P.D.N) * sc_
    else:
        x = _gather(P, a[:P.D.N])
        out = _scatter(P, torch.matmul(P._bQ, x[..., None])[..., 0], P.D.N)
    ev = getattr(P, "ev", None)
    if ev is not None:
        out = torch.cat([out, ev.prior2().to(a.real.dtype) * a[P.D.N:]])
    return out


def precond_batched(P, r):
    Km = P._Km
    x = _gather(P, r)
    v = torch.cat([x.real, x.imag], 1)[..., None]
    u = torch.matmul(P._bMi, v)[..., 0]
    z = torch.zeros_like(r)
    z[:P.D.N] = _scatter(P, torch.complex(u[:, :Km], u[:, Km:]), P.D.N)
    ev = getattr(P, "ev", None)
    if ev is not None:
        hr, hi = ev.precond_diag()
        z[P.D.N:] = torch.complex(r[P.D.N:].real / hr.to(r.real.dtype), r[P.D.N:].imag / hi.to(r.real.dtype))
    return z


# ---------------------------------------------------------------- the damper's level term: the rows' levels per note

def _rows_of(W):
    """Per batch: the note index and the row's index from the note's onset, for every row."""
    P, D = W["P"], W["P"].D
    out = []
    kb = (np.asarray(D.cont_dt) // st2.BLK).astype(np.int64)
    for bt in P.st.batches:
        st_ = bt["strikes"].cpu().numpy()
        rs = bt["rs"].cpu().numpy()
        first = bt["first"].cpu().numpy()
        s_of_row = st_[rs]
        rb = np.arange(bt["nrows"]) - first + kb[s_of_row]
        out.append((W["idx"][s_of_row], rb))
    return out


def lvl_load(W):
    """The rows' levels from each note's last solve (the damper's level term; the first night's fixed-point step,
    across visits of a note here: decision); 0 where none."""
    src = W["src"]
    cache = src.__dict__.setdefault("cache_lvl", {})
    for bt, (notes, rb) in zip(W["P"].st.batches, _rows_of(W)):
        v = np.zeros(bt["nrows"])
        for i, (n, b) in enumerate(zip(notes, rb)):
            c = cache.get(int(n))
            if c is not None and b < len(c):
                v[i] = c[b]
        bt["lvl"] = torch.as_tensor(v, dtype=torch.float64, device=bt["rs"].device)


def lvl_store(W, a):
    """Each note's rows' levels from this window's solve (rows cut by the window's end are not stored past it)."""
    P, src = W["P"], W["src"]
    cache = src.__dict__.setdefault("cache_lvl", {})
    with torch.no_grad():
        P.st.synth(a[:P.D.N], keep_level=True)
    for bt, (notes, rb) in zip(P.st.batches, _rows_of(W)):
        lv = bt["lvl"].cpu().numpy()
        for n in np.unique(notes):
            m = notes == n
            b, l = rb[m], lv[m]
            c = cache.get(int(n))
            new = np.zeros(int(b.max()) + 1) if c is None else np.concatenate([c, np.zeros(max(0, int(b.max()) + 1 - len(c)))])
            new[b] = l
            cache[int(n)] = new


# ---------------------------------------------------------------- the solve with the operator as a CUDA graph

def solve_graph(P, x0, b, tol=1e-4, maxiter=500, alarm=200):
    """stage2.Piece.solve (PCG on H a = A^T Lam Y) with H captured once as a CUDA graph and replayed per iteration
    (the operator's Python and launch overhead halved its cost on a dense window: 69 -> 39 ms; graph against eager
    1.6e-5 in float32, scratch/stage2b/graph_H.py). The cap is an alarm (info["alarm"]); the solve goes on to tol
    up to maxiter."""
    import time as _t
    dot = lambda u, v: float(torch.real(torch.vdot(u, v)))
    static_in = x0.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        P.H(static_in)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    # thread-local capture: the builder thread prepares the next window on the GPU meanwhile
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        static_out = P.H(static_in)

    def H(v):
        static_in.copy_(v)
        g.replay()
        return static_out.clone()
    x = x0.clone()
    r = b - H(x)
    nb = math.sqrt(dot(b, b))
    z = P.precond(r)
    p = z.clone()
    rz = dot(r, z)
    hist = [math.sqrt(dot(r, r)) / nb]
    it = 0
    torch.cuda.synchronize()
    t0 = _t.perf_counter()
    while hist[-1] > tol and it < maxiter:
        Hp = H(p)
        alpha = rz / dot(p, Hp)
        x = x + alpha * p
        r = r - alpha * Hp
        hist.append(math.sqrt(dot(r, r)) / nb)
        z = P.precond(r)
        rz_new = dot(r, z)
        p = z + (rz_new / rz) * p
        rz = rz_new
        it += 1
    torch.cuda.synchronize()
    dt = (_t.perf_counter() - t0) / max(it, 1)
    del g, static_in, static_out
    return x, {"iters": it, "resid": hist, "sec_per_iter": dt, "alarm": it >= alarm}


def event_setup_batched(P, chunk=256):
    """stage2_ctx's event_setup (each event's psi^T Lam psi, for the preconditioner) with the events convolved and
    transformed in batches: an event's column is its waveform per register through the path, placed at its sample,
    over the frames it reaches (the same coefficients as _event_coefs, which loops over the events)."""
    ev = P.ev
    if ev.E == 0:
        ev.hd = torch.zeros(0, dtype=F64, device=P.dev)
        return
    N = NM
    Wv = ev._wave()                                                    # [E, 8, Lev]
    Lh = P.path.L
    ln = sc.EV_LEN + Lh - 1
    nf = st2.next_fast(sc.EV_LEN + Lh)
    Hf = torch.fft.rfft(P.path.h.to(Wv.dtype), nf)                     # [2, 8, nf/2+1]
    nfr = (ln + N - 1) // N + 2                                        # frames an event reaches (with its offset)
    out = []
    lw = P.lw
    for e0 in range(0, ev.E, chunk):
        e1 = min(ev.E, e0 + chunk)
        z = torch.fft.irfft(torch.einsum("crf,erf->ecf", Hf, torch.fft.rfft(Wv[e0:e1], nf)), nf)[..., :ln]   # [n, 2, ln]
        z = z * P.gain[None, :, None].to(z.dtype)
        t = torch.as_tensor(ev.t[e0:e1], device=P.dev)
        f0 = t // N - 1                                                # the first frame (may be -1)
        rel0 = t - f0 * N                                              # the event's start within the buffer
        n = e1 - e0
        buf = torch.zeros(n, 2, (nfr + 1) * N, dtype=z.dtype, device=P.dev)
        pos = rel0[:, None] + torch.arange(ln, device=P.dev)[None, :]   # [n, ln]
        ok = (t[:, None] + torch.arange(ln, device=P.dev)[None, :]) < P.T   # within the piece (crop as the events' columns are)
        zz = torch.where(ok[:, None, :], z, torch.zeros((), dtype=z.dtype, device=P.dev))
        buf.scatter_(2, pos[:, None, :].expand(n, 2, ln), zz)
        C = P.mdct.frames_fwd(buf.unfold(-1, 2 * N, N))                 # [n, 2, nfr, N]
        fr = (f0[:, None] + torch.arange(nfr, device=P.dev)[None, :]) % P.F   # [n, nfr]
        L_ = lw[:, fr, :].to(C.dtype)                                  # [3, n, nfr, N]
        g = torch.sum(C[:, 0] * (L_[0] * C[:, 0] + L_[1] * C[:, 1]) + C[:, 1] * (L_[1] * C[:, 0] + L_[2] * C[:, 1]), dim=(1, 2))
        out.append(g.to(F64))
    ev.hd = torch.cat(out)

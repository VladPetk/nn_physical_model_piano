"""The loudness loss's cost with its bias from the model's own chance (2026-12-15; one cost for the single notes and the music).

Patches of P consecutive cells of one filter, as spec_gen.pooled_cost: W (log r - b)^2 / 2, r = sum w A / sum w E over the patch. b is the mean of log r where the model is the
truth: the log of a chance reading averages under the log of its mean. "logsqk" takes b from the share of the noise and the floor alone; strikes that meet at random phase, and which
member a strike is, are chance as well, and on known sums of strikes that cost wanted the model 0.6-0.9 dB too quiet (scratch/spec_music2/cost_patchvar.py). Here b comes from the
patch's own mean m and variance: with z_s the strikes' filter outputs in the patch's cells, every strike at a uniform random phase,
    C = sum_s z_s z_s^H + C_noise,   Var = |C|^2 - sum_s |z_s z_s^H|^2 (+ the variance of a strike's level over its members),   V = Var / m^2,   b = psi(1 / V) - log(1 / V)
(a gamma of that mean and variance, its
known miss on pure noise taken out; the members of the strike that scatters most in the patch one by one: bias()). No calibration. b is a number of
the current model, held fixed in the gradient.

For the single notes' fit: clips_cost(). Known answers: scratch/spec_music2/cost_known.py (its output beside it)."""
import math

import torch

from . import spec_eval as ev

F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128
MICS = 1                         # (2026-12-18, brief_mm4.txt) the recording's level is the mean of this many microphones' powers: bias() with `indep` (and the room) taken as independent between them


def _gather(n_out, idx, v):
    return torch.zeros(n_out, *v.shape[1:], dtype=v.dtype, device=v.device).index_add_(0, idx, v)


class Patches:
    """The patches of a grid (spec_eval.Grid): P consecutive cells of one filter, numbered filter by filter. w [ntot]: the cells' weights (one value or 0 within a filter;
    a cell of weight 0 is in no patch); w [B, ntot]: B signals on that grid, one behind the other (cell c of signal b is number b ntot + c, its patch b n1 + its patch)."""

    def __init__(self, gr, w, P=4):
        self.gr, self.P, dev = gr, P, gr.dev
        B = w.shape[0] if w.dim() == 2 else 1
        T = lambda x: torch.as_tensor(x, device=dev)
        npf = (gr.ncell + P - 1) // P
        base = torch.cumsum(T(npf), 0) - T(npf)
        self.base, self.n1 = base.long(), int(npf.sum())
        self.n, self.B = B * self.n1, B
        self.fi, ci = T(gr.fi).long(), T(gr.ci).long()
        of = self.base[self.fi] + ci // P
        self.of = (of[None] + self.n1 * torch.arange(B, device=dev)[:, None]).reshape(-1)    # every cell's patch and its place there
        self.slot = (ci % P).repeat(B)
        self.w = w.to(dev, F64).reshape(-1)
        self.on = self.w > 0
        self.W = _gather(self.n, self.of, self.w)
        self.ok = self.W > 0
        # the correlation of a filter's output to white noise at lags of 0..P-1 cells: exp(-tau^2 / 4 s^2) at the filter's centre
        tau = gr.hop_t.double()[:, None] * torch.arange(P, device=dev, dtype=F64)[None] / ev.SR
        self.rho = torch.polar(torch.exp(-(tau / (2 * gr.sd_t.double()[:, None])) ** 2), ev.TWO_PI * gr.fc_t.double()[:, None] * tau)       # [nf, P]
        self.pf = torch.repeat_interleave(torch.arange(gr.nf, device=dev), T(npf).long()).repeat(B)
        if getattr(gr, "_miss", (None,))[0] != P:                                        # per filter: the exact mean log of a patch of its noise less the gamma's
            lag = torch.arange(P, device=dev)[:, None] - torch.arange(P, device=dev)[None]
            R = torch.where(lag[None] >= 0, self.rho[:, lag.abs()], self.rho[:, lag.abs()].conj())
            lam = torch.linalg.eigvalsh(R).clamp(min=0) / P
            gr._miss = (P, gauss_log(lam) - log_bias((lam ** 2).sum(1)))
        self.miss = gr._miss[1]

    def pool(self, x):
        """[n] the sum of w x over each patch."""
        return _gather(self.n, self.of, self.w * x.double())


def buffer(u):
    """The places of the fused kernel's per-strike buffer (spec_eval.units3's dict u): per entry (its group (strike, filter), the cell's number in the filter)."""
    return ev._expand(u["g_c0"].long(), u["g_n"].long())


def _runs(pt, strike, flat, Z, parent, chunk):
    """chance()'s outputs a chunk of whole strikes at a time, patch by patch: (member [u], patch [u], D [u, P] the member's outputs in the patch's cells)."""
    par, a = parent[strike].contiguous(), 0
    while a < len(Z):
        b = min(a + chunk, len(Z))
        if b < len(Z):                                                                     # cut only between strikes
            b = int(torch.searchsorted(par, par[b:b + 1], right=False)[0])
            b = b if b > a else int(torch.searchsorted(par, par[a:a + 1], right=True)[0])
        s_, c_, z_ = strike[a:b], flat[a:b], Z[a:b]
        a = b
        k = pt.on[c_]
        s_, c_, z_ = s_[k], c_[k], z_[k].to(C128)
        if len(z_):
            u, inv = torch.unique_consecutive(s_ * pt.n + pt.of[c_], return_inverse=True)  # a filter's cells come in order
            yield u // pt.n, u % pt.n, torch.zeros(len(u), pt.P, dtype=C128, device=z_.device).index_put_((inv, pt.slot[c_]), z_, accumulate=True)


def _moments(pt, strike, flat, Z, member_w, parent, noise, chunk, room=None, indep=None):
    """(C [n, P, P] the covariance of a patch's cells, own [n] what of |C|^2 is each strike's with itself, less the variance of its level over its members; per patch the strike whose members'
    levels scatter most: its number, that variance, its C_s and its own part of `own`; Ci [n, P, P] or None: the part of C independent between microphones (indep [ntot], a part of `noise`, as
    white noise through the filter, and the room's whole term; None when indep is None))."""
    P, dev = pt.P, pt.w.device
    C = torch.zeros(pt.n, P, P, dtype=C128, device=dev)
    own = torch.zeros(pt.n, dtype=F64, device=dev)
    top, tv, to = torch.full((pt.n,), -1, dtype=torch.int64, device=dev), torch.zeros(pt.n, dtype=F64, device=dev), torch.zeros(pt.n, dtype=F64, device=dev)
    tC = torch.zeros(pt.n, P, P, dtype=C128, device=dev)
    for us, up, D in _runs(pt, strike, flat, Z, parent, chunk):
        O = D[:, :, None] * D[:, None, :].conj()
        C.index_add_(0, up, O)
        q, iq = torch.unique(parent[us] * pt.n + up, return_inverse=True)                 # (strike, patch)
        Cs = _gather(len(q), iq, O)
        L = (D.real ** 2 + D.imag ** 2).sum(1)
        var = _gather(len(q), iq, L ** 2 / member_w[us]) - _gather(len(q), iq, L) ** 2
        o, pa = (Cs.real ** 2 + Cs.imag ** 2).sum((1, 2)) - var, q % pt.n
        own.index_add_(0, pa, o)
        m = torch.zeros(pt.n, dtype=F64, device=dev).scatter_reduce_(0, pa, var, "amax")
        k = torch.nonzero((var == m[pa]) & (var > tv[pa]) & (var > 0))[:, 0]
        top[pa[k]], tv[pa[k]], to[pa[k]], tC[pa[k]] = q[k] // pt.n, var[k], o[k], Cs[k]
    N = torch.zeros(pt.n, P, dtype=F64, device=dev)
    on = pt.on
    N[pt.of[on], pt.slot[on]] = torch.sqrt(noise.double()[on].clamp(min=0))
    lag = torch.arange(P, device=dev)[:, None] - torch.arange(P, device=dev)[None]
    R = pt.rho[:, lag.abs()]
    R = torch.where(lag[None] >= 0, R, R.conj())                                           # E z(c) z*(c'), [nf, P, P]
    Ci = None
    if indep is not None:
        Ni = torch.zeros(pt.n, P, dtype=F64, device=dev)
        Ni[pt.of[on], pt.slot[on]] = torch.sqrt(indep.double()[on].clamp(min=0))
        Ci = R[pt.pf] * (Ni[:, :, None] * Ni[:, None, :])
    if room is None:
        return C + R[pt.pf] * (N[:, :, None] * N[:, None, :]), own, (top, to, tC), Ci
    # a room's tail (2026-12-16; room: its level and how much of a steady sound's level it would have, both [ntot]): the sound through a random tail is Gaussian as noise is, but has the sound's own lines.
    # As much of it as the sound that is there would keep up is correlated over a patch as that sound; the rest comes from what has sounded before, many lines: as white noise.
    # Read on draws of two windows of MAESTRO's music (scratch/maestro_reads/mmbias.py)
    level, hold = room
    B = torch.zeros(pt.n, P, dtype=F64, device=dev)
    B[pt.of[on], pt.slot[on]] = torch.sqrt(level.double()[on].clamp(min=0))
    k = torch.zeros(pt.n, dtype=F64, device=dev).scatter_reduce_(0, pt.of[on], hold.double()[on], "amax")
    dg = torch.sqrt(torch.diagonal(C, dim1=1, dim2=2).real.clamp(min=0))
    dd = dg[:, :, None] * dg[:, None, :]
    lam = (k * (dg ** 2).sum(1) / (B ** 2).sum(1).clamp(min=1e-300)).clamp(max=1.0)[:, None, None]
    Q = lam * torch.where(dd > 0, C / torch.where(dd > 0, dd, torch.ones_like(dd)), R[pt.pf]) + (1 - lam) * R[pt.pf]
    Cb = Q * (B[:, :, None] * B[:, None, :])
    if Ci is not None:                                                                     # a diffuse room's tails at spaced microphones: independent (their coherence sinc(2 f d / c) left out, a decision)
        Ci = Ci + Cb
    return C + R[pt.pf] * (N[:, :, None] * N[:, None, :]) + Cb, own, (top, to, tC), Ci


_tr = lambda C: torch.diagonal(C, dim1=1, dim2=2).real.sum(1)
_sq = lambda C: (C.real ** 2 + C.imag ** 2).sum((1, 2))
_over = lambda v, m: torch.where(m > 0, v / torch.where(m > 0, m, torch.ones_like(m)) ** 2, torch.zeros_like(m))          # a patch without weight or sound: 0


def chance(pt, strike, flat, Z, member_w, parent, noise, chunk=1 << 22):
    """(m [pt.n], V [pt.n]): every patch's mean level and its variance over the mean squared, where the model is the truth.
      strike [z], flat [z], Z [z] complex: the filter output Z of member `strike` in the grid's cell `flat` (amplitudes holding sqrt(weight), as spec_gen's sources do);
                    sorted by strike, within it filter by filter in the cells' order; no (strike, cell) twice;
      member_w, parent [strikes]: each member's weight and the strike it is a member of (a strike alone: 1 and a number of its own); members of a strike next to each other;
      noise [ntot]: the level that is noise (the floor and the noise surfaces), correlated over a patch as white noise through its filter."""
    C, own, _, _ = _moments(pt, strike, flat, Z, member_w, parent, noise, chunk)
    m = _tr(C)
    return m, _over(_sq(C) - own, m)


def log_bias(V, lo=1e-6):
    """The mean of log(reading / its mean) for a gamma of relative variance V."""
    x = 1.0 / V.clamp(min=lo)
    return torch.special.digamma(x) - torch.log(x)


def gauss_log(lam):
    """[.., k] eigenvalues (>= 0, summing to 1) -> the exact mean of log(sum_i lam_i e_i), e_i independent unit exponentials (a patch of Gaussian noise whose covariance has these
    eigenvalues): int_0^inf (exp(-t) - prod_i 1 / (1 + lam_i t)) dt / t, on a grid in log t."""
    x = torch.linspace(-30.0, 40.0, 7001, dtype=F64, device=lam.device)
    t = torch.exp(x)
    f = torch.exp(-t) - torch.exp(-torch.log1p(lam[..., None] * t).sum(-2))
    return f.sum(-1) * (x[1] - x[0])


def _miss_n(pt, n):
    """[nf] as Patches.miss for the mean of n microphones' independent noises: the eigenvalues n times over, each over n."""
    gr = pt.gr
    if getattr(gr, "_miss_n", (None, None))[:2] != (pt.P, n):
        P, dev = pt.P, pt.w.device
        lag = torch.arange(P, device=dev)[:, None] - torch.arange(P, device=dev)[None]
        R = torch.where(lag[None] >= 0, pt.rho[:, lag.abs()], pt.rho[:, lag.abs()].conj())
        lam = (torch.linalg.eigvalsh(R).clamp(min=0) / P).repeat(1, n) / n
        gr._miss_n = (P, n, gauss_log(lam) - log_bias((lam ** 2).sum(1)))
    return gr._miss_n[2]


def bias(pt, strike, flat, Z, member_w, parent, noise, chunk=1 << 22, room=None, indep=None):
    """[pt.n] the mean of a patch's log reading where the model is the truth (chance()'s arguments). Two kinds of chance: phases and noise, taken as a gamma of the patch's mean and variance (where
    the noise carries the patch the gamma's known miss on that filter's noise taken out: the noise alone is Gaussian, its mean log exact, gauss_log; by the square of the noise's share, its share of
    the variance); and which member a strike is, a choice among a few: for the strike whose members scatter most in the patch the mean over its members is taken as it is, each member's own mean and
    variance under the gamma (2026-12-15: with the members in the gamma too, key 60 v100 read 0.3 dB loud; the other strikes' members stay in it). room: a room's level (not in `noise`) and its hold, [ntot] both (_moments)."""
    # MICS > 1 (2026-12-18, brief_mm4.txt): the reading is the mean of MICS microphones' powers. The strikes, the ring and the notes' noises reach every microphone as one sound (their image aside,
    # which the model does not hold): their part of the variance as with one. indep (a part of `noise`: the recording's hiss) and the room are independent between the microphones: of |C|^2, which
    # is |Cs|^2 + 2 <Cs, Ci> + |Ci|^2, the last two terms over MICS; the noise's known miss that of a mean of MICS independent noises where indep carries the noise.
    two = MICS > 1 and indep is not None
    C, own, (top, to, tC), Ci = _moments(pt, strike, flat, Z, member_w, parent, noise, chunk, room, indep if two else None)
    m = _tr(C)
    nz = _gather(pt.n, pt.of[pt.on], noise.double()[pt.on])
    if two:
        sq = lambda X: (_sq(X) + (MICS - 1) * _sq(X - Ci)) / MICS
        u = (_gather(pt.n, pt.of[pt.on], indep.double()[pt.on]) / nz.clamp(min=1e-300)).clamp(0, 1)
        miss = pt.miss[pt.pf] * (1 - u) + _miss_n(pt, MICS)[pt.pf] * u
    else:
        sq, miss = _sq, pt.miss[pt.pf]

    def one(mean, V, k):                                                                   # the mean log of a patch of that mean and variance, in patches k
        return torch.log(mean.clamp(min=1e-300)) + log_bias(V) + miss[k] * (nz[k] / mean.clamp(min=1e-300)).clamp(max=1.0) ** 2
    al = torch.arange(pt.n, device=m.device)
    out = one(m, _over(sq(C) - own, m), al)
    if bool((top >= 0).any()):
        Cr = torch.where((top >= 0)[:, None, None], C - tC, C)                             # without that strike
        mr, vr = _tr(Cr).clamp(min=0), (sq(Cr) - (own - to)).clamp(min=0)
        Cx = Cr if not two else Cr - Ci * (1 - 1 / MICS)                                    # a member's cross term with the independent part: over MICS
        left = (top >= 0).double()                                                         # the weight of the members not followed here: silent
        mix = torch.zeros_like(out)
        for us, up, D in _runs(pt, strike, flat, Z, parent, chunk):
            k = torch.nonzero(parent[us] == top[up])[:, 0]
            us, up, D = us[k], up[k], D[k]
            w = member_w[us]
            mean = mr[up] + (D.real ** 2 + D.imag ** 2).sum(1) / w
            var = vr[up] + 2 * torch.einsum("ka,kab,kb->k", D.conj(), Cx[up], D).real / w
            mix.index_add_(0, up, w * one(mean, _over(var.clamp(min=0), mean), up))
            left.index_add_(0, up, -w)
        left = left.clamp(min=0)
        quiet = left > 1e-9
        mix = mix + torch.where(quiet, left * one(mr, _over(vr, mr), al), torch.zeros_like(mix))
        out = torch.where(top >= 0, mix, out)
    return torch.where(m > 0, out - torch.log(m.clamp(min=1e-300)), torch.zeros_like(m))


def patch_cost(pt, A, E, bias):
    """Sum over the patches of W (log(sum w A / sum w E) - bias)^2 / 2; the gradient goes to E, not to bias [pt.n]."""
    ok = pt.ok
    r = torch.log(pt.pool(A)[ok]) - torch.log(pt.pool(E)[ok])
    return (pt.W[ok] * (r - bias.detach()[ok]) ** 2).sum() / 2


# ---------------------------------------------------------------- from the evaluator

def from_buffer(E, raw, u, pl, ids, gr):
    """(strike, flat, Z) of the fused kernel's buffer raw: the kernel leaves each strike's sums unscaled and halves them only where it squares them into the level (z = sum / 2, spec_eval_kernels.cu
    square_groups), so Z is half of it. Checked here every time: the outputs' power must be the level the kernel returned (2026-12-15: read as it lies it is twice spec_eval's definition, and the
    floor then counts four times too little beside it)."""
    Z = raw.detach()
    Z = 0.5 * (Z if Z.is_complex() else torch.view_as_complex(Z.reshape(-1, 2).contiguous()))
    g, c = buffer(u)
    first = torch.searchsorted(u["pr_g"].contiguous(), torch.arange(len(u["g_n"]), device=Z.device, dtype=u["pr_g"].dtype))
    s, f = ids[pl[4][first]][g], u["gfi"].long()[g]
    ok = c < gr.ncell_t[f]
    s, flat, Z = s[ok], (gr.base_t[f] + c)[ok], Z[:len(g)][ok]
    a, b = float((Z.real.double() ** 2 + Z.imag.double() ** 2).sum()), float(E.detach().double().sum())
    if abs(a - b) > 1e-3 * max(b, 1e-30):
        raise RuntimeError(f"the kernel's buffer is not in the scale of its levels: the outputs' power {a:.6g}, the levels {b:.6g}")
    return s, flat, Z


def strikes_out(evl, p, pl, grad=True):
    """(levels [ntot] with their graph if grad; strike [z], flat [z], Z [z]: every strike's filter output in every cell it is followed in, no gradient, sorted as chance() asks). On
    the GPU the fused kernel's own buffer (no second pass); on the CPU spec_eval's definition."""
    gr = evl.gr
    ids = torch.full((int(pl[5]),), -1, dtype=torch.int64, device=p["are"].device)          # the plan's number of a strike -> the strike; restrict() keeps the plan's numbers when a strike has no
    ids[pl[4]] = p["strike"][pl[0]].long()                                                  # cell left in the tiles, so it is read from the pairs and not counted off the strikes that are left
    if evl.fused == 3 and p["are"].is_cuda:
        u = ev.units3(pl, gr, ev.CB if ev.V4 else ev.BS, runs=ev.V4 == 2)
        q = p if grad and any(p[n].requires_grad for n in ev.NAMES) else dict(p, are=p["are"].detach().clone().requires_grad_(True))
        with torch.enable_grad():
            E = ev.fused3_levels(q, gr, pl, evl.N, evl.edge_sd, u=u)
        return (E if q is p else E.detach()), *from_buffer(E, E.grad_fn.Z, u, pl, ids, gr)
    E, S, F, ZZ = torch.zeros(gr.ntot, dtype=F64, device=p["are"].device), [], [], []
    pi, inv = pl[0], pl[4]
    with torch.set_grad_enabled(grad):
        for k in range(pl[5]):                                                             # a strike at a time
            a, b = (int(q) for q in torch.searchsorted(inv.contiguous(), torch.tensor([k, k + 1], device=inv.device)))
            z = torch.zeros(gr.ntot, dtype=C128, device=E.device)
            for P_, F_, c, flat, _ in evl._chunks(pl, a, b):
                z = z.index_add(0, flat, ev.contributions(p, gr, P_, F_, c, ev._mu(p), evl.edge_sd, evl.N).to(C128))
            E = E + z.real ** 2 + z.imag ** 2
            on = torch.nonzero(z.detach().abs() > 0)[:, 0]
            if not len(on):
                continue
            S.append(torch.full_like(on, int(ids[k])))
            F.append(on)
            ZZ.append(z.detach()[on])
    return E, torch.cat(S), torch.cat(F), torch.cat(ZZ)


def clips_cost(G, batch, nums, As, ws, P=4, shift=None, grad=True, held=None):
    """(the cost [B] of a batch of single-note clips, the bias [B n1] used, ctx): spec_gen's model of the clips (spec_gen.Batch on the grids G) against their takes' levels, in place of
    spec_gen.model_levels + pooled_cost. One evaluator pass, the floor added here.
      As: per clip its takes' levels [takes, n]; ws: per clip a list of (w [n], factor): the cells' weights and what that group's cost is multiplied by (the thinning's early cells and one
      group of the late ones; [(w, 1.0)]: every cell). A patch must lie in one group whole. The noise is made at the cells spec_gen.THIN_MASK asks for, as there.
      held: None: the bias made at these numbers; or an earlier call's, held (the times' central differences: pass the gradient pass's, so that a difference sees the cost and not the bias move)."""
    from . import spec_gen as sg
    p, ctx = batch.build(nums, shift)
    gr, evl, idx = G.long(batch.B)
    det = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in p.items()}
    pl = evl.plan(det)
    with torch.set_grad_enabled(grad):
        if held is None:
            El, s, flat, Z = strikes_out(evl, p if grad else det, pl, grad)
        else:
            El = strikes_out(evl, p if grad else det, pl, grad)[0] if not p["are"].is_cuda else (evl.levels_grad(p, pl) if grad else evl.levels(det, pl))
        E = El[idx].double()
        noise = sg.noise_batch(G, batch, ctx, grad) + G.floor.double()[None]
        E = E + noise
    if held is None:
        info = ctx["info"]
        assert int(p["strike"].max()) < len(info), "mirrored sources (images): their strikes are not in ctx['info']: not built"
        w_all = torch.stack([sum((w_ > 0).double() for w_, _ in w) for w in ws])
        assert float(w_all.max()) <= 1, "a cell in two weight groups"
        pt = Patches(G.g1, w_all, P)
        loc = torch.zeros(gr.ntot, dtype=torch.int64, device=El.device)                    # the long grid's cell -> clip x n + cell
        loc[idx.reshape(-1)] = torch.arange(idx.numel(), device=El.device)
        mw = torch.tensor([x[2] for x in info], dtype=F64, device=El.device)
        par = torch.tensor([x[0] if x[1] >= 0 else batch.B + i for i, x in enumerate(info)], device=El.device)
        held = bias(pt, s, loc[flat], Z, mw, par, noise.detach().reshape(-1))
    n1 = len(held) // batch.B
    out = []
    for b in range(batch.B):
        tot = 0.0
        for w_, f_ in ws[b]:
            q = Patches(G.g1, w_, P)
            for A in As[b]:
                tot = tot + f_ * patch_cost(q, A, E[b], held[b * n1:(b + 1) * n1])
        out.append(tot)
    return torch.stack(out), held, ctx

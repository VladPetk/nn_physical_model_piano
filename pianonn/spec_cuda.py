"""The fast spectral loss through fused CUDA kernels (pianonn/csrc/spec_kernels.cu), the same mathematics as
pianonn/spec_fast.py's PyTorch code, which stays the definition.

A Plan holds, per frame length, the list of columns (which partial of which strike, which bins), the list of
(column, filter) rows sorted by strike and filter, and nothing that depends on the trained numbers or the strikes'
offsets. One evaluation is, per frame length: the spectra (one launch), then per length of inverse transform: the bins
gathered and folded, the transforms, the sum into the grid (three launches).
"""

import math
import os
import warnings

import numpy as np
import torch

from . import cuda_ext, spec_loss as sl, spec_model as sm, stage2 as st2

SR = sl.SR
F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128
TWO_PI = 2 * math.pi
XMAX = 1 << 27              # complex numbers of spectra held at once (1 GB)
ZMAX = 1 << 26              # complex numbers of one batch of inverse transforms (512 MB, twice with its output)
MODES = {"full": 0, "early": 1, "late": 2}
_EXT, _TRIED = None, False
# asked at import: scripts/grown_modal.py, imported with the first key, hides the GPU from every later question about devices
_ARCH = "%d.%d" % torch.cuda.get_device_capability() if torch.cuda.is_available() else None


def get():
    """The compiled kernels, or None (no CUDA, switched off with PIANONN_FUSED=0, or the build failed: a warning says why)."""
    global _EXT, _TRIED
    if _TRIED:
        return _EXT
    _TRIED = True
    if not cuda_ext.enabled() or _ARCH is None:
        warnings.warn("pianonn: the spectral loss runs in PyTorch, not through its kernels (no CUDA, or PIANONN_FUSED=0)")
        return None
    try:
        cuda_ext._msvc_env()
        from torch.utils.cpp_extension import load
        if "TORCH_CUDA_ARCH_LIST" not in os.environ:
            os.environ["TORCH_CUDA_ARCH_LIST"] = _ARCH
        build = os.path.join(cuda_ext.SRC, "build", "spec")
        os.makedirs(build, exist_ok=True)
        _EXT = load(name="pianonn_spec", build_directory=build, sources=[os.path.join(cuda_ext.SRC, f) for f in ("spec_bindings.cpp", "spec_kernels.cu")],
                    extra_include_paths=[cuda_ext.SRC], extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
                    extra_cuda_cflags=["-O3", "-allow-unsupported-compiler"], verbose=False)
    except Exception as e:
        warnings.warn(f"pianonn: the spectral loss's kernels are unavailable, using the PyTorch code ({e})")
        _EXT = None
    return _EXT


class Block:
    pass


class Plan:
    def __init__(self, clip):
        from . import spec_fast as fa
        self.fa = fa
        self.clip = clip
        B, dev = clip.bank, clip.dev
        # mix matrices: L, conj L, Le, conj Le
        self.mix = torch.cat([B.L, B.L.conj(), B.Le, B.Le.conj()]).to(C64).resolve_conj().contiguous()
        self.blocks = []
        self.ncls = 0
        self.cls = []                                        # (mode, pre, hm, reach) per class of frames
        groups = {}
        for x in clip.raw:
            x["cls"] = len(self.cls)
            self.cls.append((x["mode"], clip.early_pre if x["mode"] == "early" else x["reach"], x["hm"], x["reach"]))
            groups.setdefault((x["mode"], x["n"]), []).append(x)
        for (mode, n), xs in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1])):
            self._group(mode, n, xs)
        self._starts()
        self._pulses()
        self._edges()

    # ---- partials
    def _group(self, mode, n, xs):
        clip, B = self.clip, self.clip.bank
        el = np.concatenate([x["el"] for x in xs])
        sg = np.concatenate([np.full(len(x["el"]), x["sg"]) for x in xs])
        blo = np.concatenate([x["blo"] for x in xs])
        nb = np.concatenate([x["nb"] for x in xs])
        cls = np.concatenate([np.full(len(x["el"]), x["cls"]) for x in xs])
        pe, pf, off = [], [], 0
        for x in xs:
            a, b = np.nonzero(x["direct"])
            pe.append(a + off); pf.append(x["ix"][b]); off += len(x["el"])
        pe, pf = np.concatenate(pe), np.concatenate(pf)
        R = (B.re if mode == "early" else B.K)[clip.sp_p[el]]
        size = R * nb
        s = clip.sp_s[el]
        # strikes in runs whose spectra fit in XMAX
        per = np.bincount(s, size, minlength=clip.ns)
        run, acc, rid = np.zeros(clip.ns, int), 0, 0
        for i in range(clip.ns):
            if acc and acc + per[i] > XMAX:
                rid, acc = rid + 1, 0
            run[i] = rid
            acc += per[i]
        for q in range(rid + 1):
            ee = np.nonzero(run[s] == q)[0]
            if not len(ee):
                continue
            back = np.full(len(el), -1)
            back[ee] = np.arange(len(ee))
            m = back[pe] >= 0
            self._block(mode, n, el[ee], sg[ee], blo[ee], nb[ee], cls[ee], R[ee], back[pe[m]], pf[m])

    def _block(self, mode, n, el, sg, blo, nb, cls, R, pe, pf):
        clip, F, B, dev = self.clip, self.clip.F, self.clip.bank, self.clip.dev
        fa = self.fa
        df = SR / n
        t = lambda v, d: torch.as_tensor(np.ascontiguousarray(v), dtype=d, device=dev)
        b = Block()
        b.mode, b.n = mode, n
        s, pt = clip.sp_s[el], clip.sp_p[el]
        b.s, b.cls, b.pt = s, cls, pt
        b.sp, b.pt_t, b.sg = t(el, torch.int64), t(pt, torch.int64), t(sg, F64)
        xoff = np.concatenate([[0], np.cumsum(R.astype(np.int64) * nb)])
        b.nx = int(xoff[-1])
        b.xoff = t(xoff[:-1], torch.int64)
        ei = np.zeros((len(el), 13), np.int32)
        ei[:, 0], ei[:, 1], ei[:, 2], ei[:, 3], ei[:, 4] = blo, nb, pt, R, B.nm[pt]
        ei[:, 10], ei[:, 11] = clip.reg[s], mode == "late"
        ei[:, 12] = pt + B.n * ((sg < 0) + 2 * (mode == "early"))
        b.ei = ei
        b.fcen = t(B.fcen[pt] * clip.pitch, F32)
        nblk = (nb + 255) // 256
        b.blk = t(np.stack([np.repeat(np.arange(len(el)), nblk), np.concatenate([np.arange(k) for k in nblk]) * 256], 1), torch.int32)
        hops, bases, ncs = (F.hop_l, F.base_l, F.nc_l) if mode == "late" else (F.hop, F.base, F.nc)
        b.parts = []
        for h in sorted(set(hops[pf].tolist())):
            m = hops[pf] == h
            e, f = pe[m], pf[m]
            key = np.lexsort((e, f, cls[e], s[e]))
            e, f = e[key], f[key]
            S = np.minimum(np.ceil(2 * sl.SUPPORT * F.sf[f] / df).astype(np.int64) + 2, nb[e])
            b0 = np.floor((F.fc[f] - sl.SUPPORT * F.sf[f]) / df).astype(np.int64)
            b0 = np.clip(b0, blo[e], blo[e] + nb[e] - S)
            seg_new = np.ones(len(e), bool)
            seg_new[1:] = (s[e][1:] != s[e][:-1]) | (f[1:] != f[:-1]) | (cls[e][1:] != cls[e][:-1])
            # a row per column
            rr = R[e]
            row_pair = np.repeat(np.arange(len(e)), rr)
            col = np.arange(len(row_pair)) - np.repeat(np.concatenate([[0], np.cumsum(rr)[:-1]]), rr)
            L = n // int(h)
            seg_of_row = (np.cumsum(seg_new) - 1)[row_pair]
            ps = np.nonzero(seg_new)[0]                                            # each segment's first pair
            rows_per_seg = np.bincount(seg_of_row)
            # batches of whole segments
            lim = max(1, ZMAX // L)
            cs = np.concatenate([[0], np.cumsum(rows_per_seg)])
            g0 = 0
            while g0 < len(rows_per_seg):
                g1 = max(g0 + 1, int(np.searchsorted(cs, cs[g0] + lim, side="right")) - 1)
                r = slice(cs[g0], cs[g1])
                p_, e_, f_ = row_pair[r], e[row_pair[r]], f[row_pair[r]]
                g = Block()
                g.h, g.L, g.nrow = int(h), L, len(p_)
                g.xs = t(xoff[e_] + col[r].astype(np.int64) * nb[e_] + (b0[p_] - blo[e_]), torch.int64)
                g.S = t(S[p_], torch.int32)
                g.flt = t(np.stack([b0[p_] * df - F.fc[f_], 1 / (2 * F.sf[f_] ** 2), sl.SUPPORT * F.sf[f_] + df], 1), F32)
                g.rsp = t(el[e_], torch.int64)
                g.rowptr = t(cs[g0:g1 + 1] - cs[g0], torch.int32)
                q = ps[g0:g1]
                g.seg = t(np.stack([cls[e[q]] * clip.ns + s[e[q]], ncs[f[q]], F.coarse[f[q]]], 1), torch.int32)
                g.base = t(bases[f[q]] + s[e[q]].astype(np.int64) * clip.stride, torch.int64)
                b.parts.append(g)
                g0 = g1
        self.blocks.append(b)

    # ---- the start
    def _starts(self):
        clip, F, dev, fa = self.clip, self.clip.F, self.clip.dev, self.fa
        self.starts = []
        plain = np.array([i for i in range(clip.ns) if i not in clip.mu], np.int64)
        if not clip.with_start or not len(plain):
            return
        t = lambda v, d: torch.as_tensor(np.ascontiguousarray(v), dtype=d, device=dev)
        for c in clip.st_classes:
            Lps = min(clip.Lp, int((fa.START_PATH_S if c.reach < 0.2 * SR else 3.0) * SR))
            need = clip.Lw + Lps + 2 * c.reach + c.hm + 2
            n = fa._nfft(need + c.guard, c.hm)
            df = SR / n
            per = max(1, XMAX // 4 // (n // 2 + 1))
            for q0 in range(0, len(plain), per):
                b = Block()
                b.si = plain[q0:q0 + per]
                b.n, b.need, b.reach, b.hm, b.Lps = n, need, c.reach, c.hm, Lps
                b.st = t(b.si, torch.int64)
                b.parts = []
                for h in sorted(set(F.hop[c.ix].tolist())):
                    fi = c.ix[F.hop[c.ix] == h]
                    L = n // int(h)
                    sp = max(1, ZMAX // (L * len(fi)))
                    S = np.minimum(np.ceil(8 * F.sf[fi] / df).astype(np.int64) + 2, n // 2 + 1)
                    b0 = np.clip(np.floor((F.fc[fi] - 4 * F.sf[fi]) / df).astype(np.int64), 0, n // 2 + 1 - S)
                    for s0 in range(0, len(b.si), sp):
                        k = np.arange(s0, min(s0 + sp, len(b.si)))
                        g = Block()
                        kk, ff = np.repeat(k, len(fi)), np.tile(np.arange(len(fi)), len(k))
                        g.h, g.L, g.nrow = int(h), L, len(kk)
                        g.xs = t(kk.astype(np.int64) * (n // 2 + 1) + b0[ff], torch.int64)
                        g.S = t(S[ff], torch.int32)
                        g.flt = t(np.stack([b0[ff] * df - F.fc[fi[ff]], 1 / (2 * F.sf[fi[ff]] ** 2), 4 * F.sf[fi[ff]] + df], 1), F32)
                        g.rs = torch.ones(len(kk), device=dev)
                        g.rowptr = torch.arange(len(kk) + 1, device=dev, dtype=torch.int32)
                        g.seg = t(np.stack([kk, F.nc[fi[ff]], 0 * kk], 1), torch.int32)
                        g.base = t(F.base[fi[ff]] + b.si[kk].astype(np.int64) * clip.stride, torch.int64)
                        b.parts.append(g)
                self.starts.append(b)

    # ---- pulses and ringing
    def _pulses(self):
        clip, dev = self.clip, self.clip.dev
        self.reg = torch.as_tensor(clip.reg, device=dev, dtype=torch.int32)
        split = torch.as_tensor(clip.F.sf > self.fa.SPLIT_SF, device=dev).to(F32)
        # events: the rise's splash in one pulse (narrower filters), at its two ends (wider), the key-up
        self.ev_fac = torch.stack([1 - split, 0.5 * split, 0.5 * split, torch.ones_like(split)])

    def _edges(self):
        clip, F, dev, fa = self.clip, self.clip.F, self.clip.dev, self.fa
        ix = np.nonzero(F.edge)[0]
        M = clip.edge_M
        flt = [[F.hop[i], F.nc[i], 0 if F.wide[i] else 1, (M + int((fa.EDGE_AFTER if F.wide[i] else 2 * fa.EDGE_AFTER) * SR)) // F.hop[i], M] for i in ix]
        self.ed_flt = torch.as_tensor(np.array(flt), dtype=torch.int32, device=dev)
        self.ed_base = torch.as_tensor(np.array([[F.base[i], F.g0[i] ** 2 / TWO_PI ** 2] for i in ix]), dtype=F64, device=dev)


class State:
    """What one evaluation shares between its parts (and the gradient's second pass): the trained numbers as tensors, the
    strikes' times."""

    def __init__(self, clip, P, on):
        fa, pl, B, dev, ns = clip.plan.fa, clip.plan, clip.bank, clip.dev, clip.ns
        self.lvl, self.dec, self.att = (v.detach() for v in B.params(P))
        self.on = on
        self.ls, self.att = fa.strike_numbers(clip, self.lvl, self.att, P.lvl_sp, P.att_s)           # per strike from here on
        self.sc = clip.scale * torch.exp(self.ls)
        self.sc32 = self.sc.to(F32)
        self.on_c, self.er, self.gate = fa._event_times(clip, on)
        self.a = -B.rate * torch.exp(self.dec)[:, None] / SR
        self.w = TWO_PI * B.f * clip.pitch / SR
        self.damp = B.damp.to(F32)
        # per class of frames and strike: the frame's start, the onset, the last sample that counts
        self.up = self.er < self.gate
        if not pl.cls:                                              # no random part in any strike
            return
        self.s0c = np.stack([((self.on_c - pre) // hm) * hm for _, pre, hm, _ in pl.cls])
        last = np.stack([clip.content + clip.Lp + reach if mode != "early" else np.full(ns, 1 << 30) for mode, _, _, reach in pl.cls])
        self.strk = _i32(np.stack([self.s0c, np.broadcast_to(self.on_c, self.s0c.shape), last], -1).reshape(-1, 3), dev)


def _i32(v, dev):
    return torch.as_tensor(np.ascontiguousarray(v), dtype=torch.int32, device=dev)


def _synth_args(clip, b, st):
    """The arguments of synth (after X) for one block, and the events' times [E, 3] (the adjoint's)."""
    fa, pl, B, dev = clip.plan.fa, clip.plan, clip.bank, clip.dev
    s = b.s
    ers, gs = st.er[s], st.gate[s]
    early = b.mode == "early"
    l1 = int(fa.TE1 * SR) + pl.cls[int(b.cls[0])][3] if early else None
    if early:
        gs = np.minimum(gs, l1)
    up = ers < gs
    need = gs < clip.cut[s]
    kind = np.where(need, np.where(up, 2, 1) + (2 * (gs == l1) if early else 0), 0)
    pre = st.on_c[s] - st.on[s]
    m = np.stack([pre, pre + np.where(up, ers, 0), pre + np.where(need, gs, 0)], 1).astype(np.float64)
    ei = b.ei.copy()
    ei[:, 5], ei[:, 6], ei[:, 7], ei[:, 8], ei[:, 9] = st.on_c[s] - st.s0c[b.cls, s], np.where(up, ers, 0), np.where(need, gs, 0), kind, up
    ae, we = st.a[b.pt_t], st.w[b.pt_t] * b.sg[:, None]
    mt = torch.as_tensor(m, device=dev)
    dm = torch.as_tensor(np.where(need & up, gs - ers, 0).astype(np.float64), device=dev)

    def event(i, extra=None):
        r, p = torch.exp(ae * mt[:, i:i + 1]), torch.remainder(we * mt[:, i:i + 1], TWO_PI)
        r = r if extra is None else r * extra[:, None]
        return torch.complex((r * torch.cos(p)).to(F32), (r * torch.sin(p)).to(F32))
    e0 = event(0) if pre.any() else torch.ones_like(ae, dtype=C64)
    e2 = event(2, torch.exp(-B.damp[b.pt_t] * dm))
    H = clip.H(b.n, l1)
    return (b.blk, _i32(ei, dev), b.xoff, b.fcen, ae.to(F32).contiguous(), we.contiguous(), st.damp, pl.mix, e0, event(1), e2), mt, \
        H.contiguous() if H is not None else torch.empty(0, device=dev)


def _start_wave(clip, st):
    """The starts' waveforms [ns, Lw], cut to the clip, their first samples and the cut's mask."""
    dev = clip.dev
    ga = torch.exp(st.att).to(F32)
    a0 = st.on - sm.LEAD + clip.start_delay
    t = torch.as_tensor(a0, device=dev)[:, None] + torch.arange(clip.Lw, device=dev)[None, :]
    ok = (t >= 0) & (t < clip.T)
    return torch.einsum("sb,sbt->st", ga, clip.start_w[clip.start_ix]) * ok, ga, a0, ok


def _start_spec(clip, st, b, wav, a0):
    """One block of starts: the spectra [m, n/2 + 1], the factor that took the waveforms' spectra there, the strikes' integers."""
    fa, dev, n = clip.plan.fa, clip.dev, b.n
    s0 = ((st.on[b.si] - sm.LEAD - b.reach) // b.hm) * b.hm
    ph = fa._cis(torch.arange(n // 2 + 1, device=dev)[None, :] * torch.as_tensor(a0[b.si] - s0, device=dev)[:, None], n)
    H = clip.H(n, b.Lps if b.Lps < clip.Lp else None)
    if H is not None:
        ph = ph * H[torch.as_tensor(clip.reg[b.si], device=dev)]
    return torch.fft.rfft(wav[b.st], n) * ph, ph, _i32(np.stack([s0, st.on[b.si], s0 + b.need - st.on[b.si]], 1), dev)


def _pulse_args(clip, st):
    fa, dev = clip.plan.fa, clip.dev
    t0 = _i32(np.stack([st.on_c + fa.RISE // 2, st.on_c, st.on_c + fa.RISE, st.on_c + np.where(st.up, st.er, 0)]), dev)
    return t0, _i32(st.on_c, dev)


def _pulse_stack(clip, W):
    """The weights per event [3 (a, e, l), 4 events, ns, nf]."""
    f = clip.plan.ev_fac[:, None, :]
    return torch.stack([torch.stack([W[v][0], W[v][0], W[v][0], W[v][1]]) * f for v in "ael"])


def _edge_args(clip, st, amps, times):
    fa, pl, dev = clip.plan.fa, clip.plan, clip.dev
    lim = fa._edge_limits(clip, st.on, st.on_c)
    lim = _i32(np.stack([np.stack(x, -1) for x in (lim + lim[-1:])[:2]]), dev)
    return (pl.ed_flt, pl.ed_base, torch.stack(amps, 1).detach().to(F32).contiguous(), _i32(np.stack(times, -1), dev), lim.contiguous(), pl.reg,
            clip.edge_h0.to(F32).contiguous(), clip.edge_tab.contiguous() if clip.edge_tab is not None else torch.empty(0, device=dev), clip.edge_l0, clip.edge_dl)


def _inverse(ext, X, g, n, der=False):
    Z = torch.empty(g.nrow, g.L, dtype=C64, device=X.device)
    ext.gather(Z, X, g.xs, g.S, g.flt, g.L, SR / n, TWO_PI / n if der else 0.0)
    return torch.fft.ifft(Z, norm="forward")


def _tail(fa, n, mode):
    return (1.0 / n ** 2, mode, SR, fa.TE0, fa.TE1, int(fa.EARLY_PRE_C * SR))


def _sum(ext, acc, D, X, g, n, rs, strk, mode, fa):
    """One batch of rows into the levels acc and, when D is given, their derivative in the strike's time (per sample)."""
    z = _inverse(ext, X, g, n)
    args = (g.rowptr, rs, g.seg, g.base, strk, g.L, g.h, *_tail(fa, n, mode))
    if acc is not None:
        ext.accum(acc, z, *args)
    if D is not None:
        ext.accum_d(D, z, _inverse(ext, X, g, n, True), *args)


def expected_flat(clip, P, on):
    """spec_fast.expected_flat through the kernels: the expected level of every cell, the strikes' onsets at `on`."""
    acc = torch.zeros(clip.F.next + 1, device=clip.dev)
    _levels(clip, P, on, acc)
    return clip.plan.fa.upsample(clip, acc)


def strike_levels(clip, P, on, deriv=False):
    """Every strike's own level, [ns, W] with the cells first (a clip built with per_strike), and its derivative in the
    strike's time (per sample) or None."""
    ext, ns, W = get(), clip.ns, clip.stride
    acc = torch.zeros(ns * W, device=clip.dev)
    D = torch.zeros(ns * W, device=clip.dev) if deriv else None
    _levels(clip, P, on, acc, D)
    F = clip.F
    late = torch.as_tensor([[int(F.base[i]), int(F.base_l[i]), int(F.nc_l[i]), int(F.nc[i] // F.nc_l[i])] for i in F.late_ix], dtype=torch.int64).reshape(-1, 4)
    ext.lift(acc, late, ns, W, 0, True)
    if deriv:
        ext.lift(D, late, ns, W, 0, False)
    return acc, D


def _levels(clip, P, on, acc, D=None):
    ext, fa, pl = get(), clip.plan.fa, clip.plan
    dev = clip.dev
    st = State(clip, P, on)
    for b in pl.blocks:
        args, _, H = _synth_args(clip, b, st)
        X = torch.empty(b.nx, dtype=C64, device=dev)
        ext.synth(X, *args, H, b.n, SR, fa.WHALF)
        for g in b.parts:
            _sum(ext, acc, D, X, g, b.n, st.sc32[g.rsp].contiguous(), st.strk, MODES[b.mode], fa)
        del X
    if pl.starts:
        wav, _, a0, _ = _start_wave(clip, st)
        for b in pl.starts:
            X, _, si = _start_spec(clip, st, b, wav, a0)
            for g in b.parts:
                _sum(ext, acc, D, X, g, b.n, g.rs, si, 0, fa)
            del X
    if clip.mu:
        assert D is None, "the time search does not know the repeatable part"
        fa._means(clip, P, on, _Sink(clip, acc))
    if not pl.cls and len(clip.mu) == clip.ns:                      # nothing but repeatable parts: no pulses, no ringing
        return
    W = _pulse_stack(clip, fa._pulse_weights(clip, st.sc, st.dec, on))
    t0, onc = _pulse_args(clip, st)
    for g in clip.pulses:
        w3 = [v.contiguous() for v in W[:, :, :, g.ix]]
        for a, der in ((acc, False), (D, True)):
            if a is not None:
                ext.pulses(a, g.tab, t0, onc, pl.reg, *w3, g.base, g.nc, g.h, g.q, g.reach, g.keep, g.ncell, SR, fa.TE0, fa.TE1, clip.stride, der)
    ea = _edge_args(clip, st, *fa._edge_amps(clip, P, st.sc, st.dec, st.att, on))
    for a, der in ((acc, False), (D, True)):
        if a is not None:
            ext.edges(a, *ea, clip.stride, der)


def backward(clip, P, on, G):
    """d (sum over the cells of G x level) / d the trained numbers and the strikes' times (samples), from G [ntot]: a dict with
    lvl [np], dec [np], att [nk, NB] (the bank's order of keys and partials), cents, on [ns]."""
    ext, fa, pl, B, dev, ns = get(), clip.plan.fa, clip.plan, clip.bank, clip.dev, clip.ns
    st = State(clip, P, on)
    z64 = lambda *n: torch.zeros(*n, dtype=F64, device=dev)
    g_sp, g_dec, g_att, g_on, g_w = z64(len(clip.sp_s)), z64(B.n), z64(ns, sm.NB), z64(ns), z64(())
    # the late grids' G: the cubic's transpose
    Ge = torch.cat([G.to(F32), torch.zeros(clip.F.next + 1 - clip.F.ntot, device=dev)])
    if len(clip.F.late_ix):
        with torch.enable_grad():
            x = torch.ones(clip.F.next + 1, device=dev, requires_grad=True)
            (fa.upsample(clip, x * 1.0) * G).sum().backward()
        Ge[clip.F.ntot:] = x.grad[clip.F.ntot:]
    # the partials
    for b in pl.blocks:
        args, mt, H = _synth_args(clip, b, st)
        X = torch.empty(b.nx, dtype=C64, device=dev)
        ext.synth(X, *args, H, b.n, SR, fa.WHALF)
        Xb = torch.zeros_like(X)
        for g in b.parts:
            _rows_back(ext, Ge, X, Xb, g, b.n, st.sc32[g.rsp].contiguous(), st.strk, MODES[b.mode], fa)
        gm, ge = z64(len(b.s), fa.KM, 2), z64(len(b.s), 2)
        ext.synth_adj(gm, ge, X, Xb, *args, mt.contiguous(), H, b.n, SR, fa.WHALF)
        del X, Xb
        ae, we = st.a[b.pt_t], st.w[b.pt_t] * b.sg[:, None]
        g_sp.index_add_(0, b.sp, ge[:, 0])
        g_on.index_add_(0, clip.sp_s_t[b.sp], 2 * ge[:, 1])
        g_dec.index_add_(0, b.pt_t, (2 * gm[:, :, 0] * ae).sum(1))
        g_w = g_w + (-2 * gm[:, :, 1] * we).sum()
    # the starts
    if pl.starts:
        wav, ga, a0, ok = _start_wave(clip, st)
        gw = torch.zeros_like(wav)
        for b in pl.starts:
            X, ph, si = _start_spec(clip, st, b, wav, a0)
            Xb = torch.zeros_like(X)
            for g in b.parts:
                _rows_back(ext, Ge, X.reshape(-1), Xb.reshape(-1), g, b.n, g.rs, si, 0, fa)
            om = torch.arange(b.n // 2 + 1, device=dev, dtype=F64) * (TWO_PI / b.n)
            g_on.index_add_(0, b.st, 2 * ((Xb.conj() * X).imag.double() * om).sum(1))
            U = Xb * ph.conj()
            U[:, 0] *= 2
            U[:, -1] *= 2
            gw.index_add_(0, b.st, torch.fft.irfft(U, b.n, norm="forward")[:, :clip.Lw])
            del X, Xb, U, ph
        g_att += (torch.einsum("st,sbt->sb", gw * ok, clip.start_w[clip.start_ix]) * ga).double()
    if not pl.cls and len(clip.mu) == clip.ns:
        m = fa.means_backward(clip, P, on, Ge)
        return dict(lvl=z64(B.n).index_add_(0, clip.sp_p_t, m["lvl_sp"]), dec=m["dec"], att=z64(len(B.keys), sm.NB).index_add_(0, clip.key_ix_t, m["att_s"]),
                    lvl_sp=m["lvl_sp"], att_s=m["att_s"], cents=g_w, on=m["on"], dmp=m["dmp"])          # cents: not built for the repeatable part
    # the pulses and the ringing: their cells through the kernels, their amplitudes through autograd
    with torch.enable_grad():
        lv, dc, at = (v.clone().requires_grad_(True) for v in (st.ls, st.dec, st.att))
        sc = clip.scale * torch.exp(lv)
        W = _pulse_stack(clip, fa._pulse_weights(clip, sc, dc, on))
        amps, times = fa._edge_amps(clip, P, sc, dc, at, on)
        amps_t = torch.stack(amps, 1)
        t0, onc = _pulse_args(clip, st)
        gW = torch.zeros_like(W)
        for g in clip.pulses:
            w3 = [v.contiguous() for v in W.detach()[:, :, :, g.ix]]
            gp = torch.zeros(3, *w3[0].shape, device=dev)
            ext.pulses_adj(gp, g_on, Ge, g.tab, t0, onc, pl.reg, *w3, g.base, g.nc, g.h, g.q, g.reach, g.keep, g.ncell, SR, fa.TE0, fa.TE1)
            gW[:, :, :, g.ix] += gp
        gA = z64(ns, 7)
        ext.edges_adj(gA, g_on, Ge, *_edge_args(clip, st, amps, times))
        tot = (W * gW).sum().double() + (amps_t * gA).sum()
        gl, gd, ga_ = torch.autograd.grad(tot, (lv, dc, at), allow_unused=True)
    z = lambda v, like: v if v is not None else torch.zeros_like(like)
    if clip.mu:
        m = fa.means_backward(clip, P, on, Ge)
        g_sp, g_dec, g_att, g_on = g_sp + m["lvl_sp"], g_dec + m["dec"], g_att + m["att_s"], g_on + m["on"]
    g_sp, g_att = g_sp + z(gl, g_sp), g_att + z(ga_, g_att)
    return dict(lvl=z64(B.n).index_add_(0, clip.sp_p_t, g_sp), dec=g_dec + z(gd, g_dec), att=z64(len(B.keys), sm.NB).index_add_(0, clip.key_ix_t, g_att), lvl_sp=g_sp, att_s=g_att, cents=g_w * math.log(2) / 1200, on=g_on)


def _rows_back(ext, Ge, X, Xb, g, n, rs, strk, mode, fa):
    """One batch of rows: the forward again, then Xb += gather^T FFT (G x z)."""
    z = _inverse(ext, X, g, n)
    if not hasattr(g, "rowseg"):
        g.rowseg = torch.repeat_interleave(torch.arange(len(g.rowptr) - 1, device=X.device, dtype=torch.int32), g.rowptr[1:] - g.rowptr[:-1])
    ext.weight(z, Ge, g.rowseg, rs, g.seg, g.base, strk, g.h, *_tail(fa, n, mode))
    Y = torch.fft.fft(z)
    del z
    ext.scatter(Xb, Y, g.xs, g.S, g.flt, SR / n)


class _Surrogate:
    """Takes levels with their graph and keeps the sum of G x level."""

    def __init__(self, clip, Ge):
        self.n, self.G, self.tot = clip.F.next, Ge, 0.0

    def add(self, s, base, nc, cell, lev):
        ok = (cell >= 0) & (cell < nc)
        self.tot = self.tot + (lev * torch.where(ok, self.G[torch.where(ok, base[:, None] + cell, self.n)], 0.0)).sum().double()


class _Sink:
    def __init__(self, clip, acc):
        self.n, self.acc, self.stride = clip.F.next, acc, clip.stride

    def add(self, s, base, nc, cell, lev):
        ok = (cell >= 0) & (cell < nc)
        self.acc.index_add_(0, (s[:, None] * self.stride + torch.where(ok, base[:, None] + cell, self.n)).reshape(-1), lev.reshape(-1))

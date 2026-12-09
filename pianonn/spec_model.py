"""The model's expected level per cell (pianonn/spec_loss.py) from the MIDI alone: the bank's strikes (the scaffold).

Per strike of key k at velocity v, onset `on` (sample), effective end `end` (samples after the onset; the damper's
extra rate from there), soft pedal value w:
    x(t) = Re sum_j a_j phi_j(t - on) + start(t - on + LEAD) (+ path, per register)
    phi_j(tau) = exp(lam_j tau) rise(tau) damper(tau),  lam_j = (-rate_j exp(dec_c) + 2 pi i f_j 2^(cents/1200)) / SR
    a_c ~ CN(mu_c, g_c(v) exp(lvl_c + w lr_c) C0_c) per partial c (the bank's prior: cx_for), independent between
    partials and strikes.
The start is piano A's attack residual as the stage-2 model has it (runs/grown/modal/rise1ms: the mean over the three
takes, scaled to the velocity as grown_modal.strike_for scales it, with the 1 ms rise of the modes), split into the
seven octave bands of stage2.OCT with a gain each (att, log).
Expected level: sum over strikes of [ |T(Re mu^T phi + start)|^2 + sum_c scale_c sum_m (|T u_cm|^2 + |T conj u_cm|^2) / 4 ],
u_cm = sum_j L0_c[j, m] phi_j with C0_c = L0_c L0_c^H. The columns of a partial live in a frame of their own on the
global time line (gated to [0, T)); a column is cut where its slowest mode is 90 dB down.
"""

import argparse
import math
import os
import sys

import numpy as np
import torch

from . import grown, grown_fit as gf, stage2 as st2, spec_loss as sl

SR = grown.SR
F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128
BANK = "runs/grown/step3/bank_n54"
ATT = "runs/grown/modal/rise1ms"
SOFT_TABLES = "runs/grown/modal/table_n54"
LEAD = 48
RISE_N = int(round(1e-3 * SR))
LIFE_DB = 90.0
NB = len(st2.OCT)


def band_masks(n):
    f = np.fft.rfftfreq(n, 1 / SR)
    out = []
    for i, c in enumerate(st2.OCT):
        lo = 0.0 if i == 0 else c / np.sqrt(2)
        hi = SR / 2 + 1 if i == NB - 1 else c * np.sqrt(2)
        out.append((f >= lo) & (f < hi))
    return np.stack(out)


class KeyData:
    """The bank's key: modes, partials, prior roots, damper, start tables."""

    def __init__(self, k):
        sys.path.insert(0, "scripts")
        import grown_modal as gm
        self.k = k
        m = gf.load_model(os.path.join(BANK, f"key{k}.npz"))
        self.m = m
        self.damp = float(np.load(os.path.join(BANK, f"key{k}.npz"))["damp"])
        self.f, self.rate, self.cl = m.f.copy(), m.rate.copy(), m.cluster.copy()
        self.clusters = sorted(m.C0)
        self.mix = {}
        for c in self.clusters:
            ix = np.nonzero(self.cl == c)[0]
            C = m.C0[c]
            C = (C + C.conj().T) / 2
            w, V = np.linalg.eigh(C)
            w = np.maximum(w, 0.0)
            L0 = V * np.sqrt(w)[None, :]
            keep = w > 1e-12 * max(w.max(), 1e-300)
            self.mix[c] = (ix, L0[:, keep])
        self.tab = gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=ATT), k)
        self._gm = gm
        self._start = {}
        self._soft = {}
        self.pnum = {c: i for i, c in enumerate(sorted(self.clusters, key=lambda c: float(np.mean(self.f[self.cl == c]))))}

    def gscale(self, vel):
        g = self.m._g(float(vel))
        return np.array([g[c] for c in self.clusters])

    def start(self, vel):
        """[NB, Lw] the start at this velocity split in octave bands (the mean over the takes)."""
        v = int(round(vel))
        if v not in self._start:
            r = np.mean([self._gm.strike_for(self.m, self.tab, float(v), take=t)[1] for t in range(self.tab["resid"].shape[1])], 0)
            R = np.fft.rfft(r)
            self._start[v] = np.fft.irfft(R[None, :] * band_masks(len(r)), len(r))
        return self._start[v]

    def soft_lr(self, vel):
        v = int(round(vel))
        if v not in self._soft:
            from . import stage2_ctx as sc
            keep = sc.TABLES
            sc.TABLES = SOFT_TABLES
            try:
                lr = sc.soft_log_ratio(self.m, self.k, v)
            finally:
                sc.TABLES = keep
            self._soft[v] = np.array([float(lr[self.cl == c][0]) for c in self.clusters])
        return self._soft[v]


_KEYS = {}


def key_data(k):
    if k not in _KEYS:
        _KEYS[k] = KeyData(k)
    return _KEYS[k]


class Params:
    """The numbers trained or changed: per key lvl [ncl], dec [ncl], att [NB] (logs, zero = the scaffold); global
    cents; per key start_delay (samples); start_cut (samples after the onset, or None); mean amplitudes per strike
    (complex [K], optional, dict strike index -> array)."""

    def __init__(self, keys, dev, cents=0.0):
        self.dev = dev
        self.lvl = {k: torch.zeros(len(key_data(k).clusters), dtype=F64, device=dev) for k in keys}
        self.dec = {k: torch.zeros(len(key_data(k).clusters), dtype=F64, device=dev) for k in keys}
        self.att = {k: torch.zeros(NB, dtype=F64, device=dev) for k in keys}
        self.cents = cents
        self.start_delay = {}
        self.start_cut = None
        self.mu = {}
        self.with_start = True
        self.lam_override = {}        # key -> complex [K] per-sample lam of the bank's modes (pitch and dec still applied)
        self.lvl_vb = {}              # key -> [ncl, nvb] log power offsets per velocity bin (nearest of the bank's velocities)
        self.soft_gamma = {}          # key -> exponent on the soft pedal's value (1 when absent)

    def copy(self):
        p = Params([], self.dev, self.cents)
        p.lvl = {k: v.detach().clone() for k, v in self.lvl.items()}
        p.dec = {k: v.detach().clone() for k, v in self.dec.items()}
        p.att = {k: v.detach().clone() for k, v in self.att.items()}
        p.start_delay = dict(self.start_delay)
        p.start_cut = self.start_cut
        p.mu = dict(self.mu)
        p.with_start = self.with_start
        p.lam_override = dict(self.lam_override)
        p.lvl_vb = dict(self.lvl_vb)
        p.soft_gamma = dict(self.soft_gamma)
        return p


class Strikes:
    """key, vel, on (sample), end (samples after the onset; large = never), soft (0..1), register."""

    def __init__(self, key, vel, on, end=None, soft=None):
        self.key = np.asarray(key, int)
        self.vel = np.asarray(vel, float)
        self.on = np.asarray(on, np.int64)
        self.end = np.full(len(self.key), 1 << 40, np.int64) if end is None else np.asarray(end, np.int64)
        self.soft = np.zeros(len(self.key)) if soft is None else np.asarray(soft, float)

    def __len__(self):
        return len(self.key)

    @staticmethod
    def from_midi(z, t0=0.0, t1=None, pad=0.0):
        """From a piece's MIDI dict (notes [n, 4]: key, on s, off s, vel; sustain_t/v; soft_t/v), the strikes with an
        onset in [t0 - pad, t1), times relative to t0. The end is the key-up, or the pedal's lift if it is down then."""
        from .bench import effective_ends
        notes = np.asarray(z["notes"], float)
        ends = effective_ends(notes, z["sustain_t"], z["sustain_v"])
        t1 = np.inf if t1 is None else t1
        m = (notes[:, 1] >= t0 - pad) & (notes[:, 1] < t1)
        st, sv = np.asarray(z["soft_t"], float), np.asarray(z["soft_v"], float)
        idx = np.searchsorted(st, notes[m, 1], side="right") - 1
        soft = np.where(idx >= 0, sv[np.clip(idx, 0, None)] / 127.0, 0.0) if len(st) else np.zeros(int(m.sum()))
        on = np.round((notes[m, 1] - t0) * SR).astype(np.int64)
        end = np.round((ends[m] - notes[m, 1]) * SR).astype(np.int64)
        return Strikes(notes[m, 0].astype(int), notes[m, 3], on, end, soft)


def life(rate_min, er, damp):
    """Samples until the slowest mode is LIFE_DB down (the damper's extra rate from er samples on)."""
    a = LIFE_DB / 20 * math.log(10)
    r = rate_min / SR
    d = damp / SR
    if r * er >= a:
        return int(a / r)
    return int(er + (a - r * er) / (r + d))


def margin(engine, fc):
    """Samples a frame carries beyond a strike's content: the longest reach of any filter of the looks (item 1, 2026-12-09:
    a strike's onset is broadband, so every filter holds some of its level, and a margin set by the filters near its
    partials let the lowest filters' responses wrap around the frame; before, the narrowest filter within 3 sf of fc)."""
    return int(max(l.reach for l in engine.looks) * SR) + 64


def margin_near(engine, fc):
    """The margin before 2026-12-09 (the narrowest filter within 3 sf of fc over the looks); kept for the record."""
    m = 0.0
    for l in engine.looks:
        near = np.abs(l.fc - fc) <= 3 * l.sf + 1.0
        if near.any():
            m = max(m, 4.5 * float(l.st[near].max()) + 4 * float(l.smooth[near].max()))
        else:
            m = max(m, 4.5 * float(l.st.min()))
    return int(m * SR) + 64


def synth_cols(lam, L0, on, end, s0, nloc, T, damp, cut, dev):
    """Columns u_m = sum_j L0[j, m] phi_j on frames [s0_b, s0_b + nloc) for strikes b: complex64 [B, M, nloc].
    lam [K] complex128 (per sample; differentiable), L0 [K, M] complex128. T: the clip's end (gated to [0, T)), or
    (lo, hi) to gate to [lo, hi) instead."""
    lo, hi = (0, T) if np.isscalar(T) else T
    B = len(on)
    t = torch.as_tensor(s0, device=dev, dtype=F64)[:, None] + torch.arange(nloc, device=dev, dtype=F64)[None, :]   # global
    tau = t - torch.as_tensor(on, device=dev, dtype=F64)[:, None]
    er = torch.as_tensor(end, device=dev, dtype=F64)[:, None]
    over = torch.clamp(tau - er, min=0.0)
    ok = (tau >= 0) & (tau < torch.as_tensor(cut, device=dev, dtype=F64)[:, None]) & (t >= lo) & (t < hi)
    tz = torch.where(ok, tau, torch.zeros_like(tau))
    env = -(damp / SR) * torch.where(ok, over, torch.zeros_like(over))
    rise = torch.where(tz < RISE_N, 0.5 * (1 - torch.cos(math.pi * tz / RISE_N)), torch.ones_like(tz))
    rise = torch.where(ok, rise, torch.zeros_like(rise))
    # e^{lam tau}: in float64 (phase), then the root's mix
    E = torch.exp(lam[None, :, None] * tz[:, None, :] + env[:, None, :])      # [B, K, n]
    E = E * rise[:, None, :]
    U = torch.einsum("km,bkn->bmn", L0, E)
    return U.to(C64)


def expected(engine, P, S, sigma2, smear=0.0, path=None, reg=None, full=True, grad=False, keys=None,
             parts=("modes", "start"), max_elems=1 << 25, det_only=False, only=None, smear_mode="fine"):
    """{li: [E per group]} on the target grid: the strikes S under params P, the floor sigma2 (a variance, or [7] per
    octave band of stage2.OCT), the smear (s; a float, or an array per strike), the path (torch [L], [R, L] per
    register, or [C, R, L] per channel and register: then a list over the channels is returned, the floor then [C] or
    [C, 7]). full: every filter for every partial (else only filters near the partial). smear_mode "fine" (from
    2026-12-09, item 1's fix): every strike's level is averaged over its time moved by N(0, smear^2) on a grid finer
    than z's own, per frame, never skipped; "grid" (stage 1 and item 1 before the fix): a Gaussian on the cells' natural
    grid, skipped under a quarter of a cell."""
    dev = engine.dev
    T = engine.T
    nch = path.shape[0] if (path is not None and path.dim() == 3) else 0
    paths = [path[c] for c in range(nch)] if nch else [path]
    smear_arr = np.broadcast_to(np.asarray(smear, float), (len(S),))
    classes = sorted(set(np.round(smear_arr, 6).tolist())) if len(S) else [0.0]
    out_total = [None] * len(paths)
    fine = smear_mode == "fine"
    for sm_ in classes:
        fs = float(sm_) if fine else 0.0
        accs = [engine.zeros() for _ in paths]
        sel_s = np.nonzero(np.round(smear_arr, 6) == sm_)[0]
        ks = sorted(set(S.key[sel_s].tolist())) if keys is None else [k for k in keys if k in set(S.key[sel_s].tolist())]
        for k in ks:
            sk = sel_s[S.key[sel_s] == k]
            kd = key_data(k)
            if "modes" in parts and not det_only:
                _modes(engine, accs, P, S, sk, kd, paths, reg, full, max_elems, only, fs)
            if "start" in parts and (P.with_start or P.mu):
                _det(engine, accs, P, S, sk, kd, paths, reg, max_elems, fs)
        for c, acc in enumerate(accs):
            tot = engine.finish(acc, smear=0.0 if fine else float(sm_))
            if fs > 0:      # smeared without the clip's cut (the strike moves, the clip's ends do not): the cut applied now
                tot = {li: [a * engine.edge_share(li, gi) for gi, a in enumerate(v)] for li, v in tot.items()}
            out_total[c] = tot if out_total[c] is None else {li: [a + b for a, b in zip(out_total[c][li], tot[li])] for li in tot}
    if sigma2 is not None:
        for c in range(len(paths)):
            s2 = sigma2[c] if nch else sigma2
            if np.all(np.asarray(s2) <= 0):
                continue
            fl = engine.floor(s2)
            out_total[c] = {li: [a + b for a, b in zip(out_total[c][li], fl[li])] for li in out_total[c]}
    return out_total if nch else out_total[0]


def _gate(engine, smear):
    """Where a strike's columns are gated: the clip [0, T) without smear; with it, 4 sd (+1 sample) wider on both
    sides, so that the strike is smeared without the clip's cut (applied after the smear as the window's share)."""
    if smear <= 0:
        return (0, engine.T)
    G0 = int(math.ceil(4 * smear * SR)) + 1
    return (-G0, engine.T + G0)


def _path_spec(path, reg, k, nloc, dev, cplx):
    if path is None:
        return None
    h = path if path.dim() == 1 else path[st2.reg_of(k)]
    return torch.fft.fft(h.to(F32), nloc) if cplx else torch.fft.rfft(h.to(F32), nloc)


def _modes(engine, accs, P, S, sk, kd, paths, reg, full, max_elems, only=None, smear=0.0):
    """full: all the key's (selected) partials in one block of columns, every filter; else one partial at a time, only
    the filters near it."""
    cis = [ci for ci in range(len(kd.clusters)) if (only is None or ci in only) and kd.mix[kd.clusters[ci]][1].shape[1] > 0]
    blocks = [cis] if full else [[ci] for ci in cis]
    for blk in blocks:
        if blk:
            _modes_block(engine, accs, P, S, sk, kd, paths, reg, full, max_elems, blk, smear)


def _modes_block(engine, accs, P, S, sk, kd, paths, reg, full, max_elems, blk, smear=0.0):
    dev = engine.dev
    k = kd.k
    pitch = 2.0 ** (P.cents / 1200.0)
    dec = P.dec[k]
    lvl = P.lvl[k]
    ixs = [kd.mix[kd.clusters[ci]][0] for ci in blk]
    L0s = [kd.mix[kd.clusters[ci]][1] for ci in blk]
    ix = np.concatenate(ixs)
    Kt, Mt = len(ix), sum(L.shape[1] for L in L0s)
    L0 = np.zeros((Kt, Mt), complex)
    colc = np.zeros(Mt, int)                       # each column's position in blk
    r = c = 0
    for j, L in enumerate(L0s):
        L0[r:r + L.shape[0], c:c + L.shape[1]] = L
        colc[c:c + L.shape[1]] = j
        r += L.shape[0]; c += L.shape[1]
    modec = np.concatenate([np.full(len(i_), ci) for i_, ci in zip(ixs, blk)])
    if k in P.lam_override:
        lo = np.asarray(P.lam_override[k])[ix]
        r0, f0 = -lo.real * SR, lo.imag * SR / (2 * np.pi)
    else:
        r0, f0 = kd.rate[ix], kd.f[ix]
    rate = torch.as_tensor(r0, dtype=F64, device=dev) * torch.exp(dec[torch.as_tensor(modec, device=dev)])
    lam = torch.complex(-rate / SR, torch.as_tensor(2 * np.pi * f0 * pitch / SR, dtype=F64, device=dev))
    L0t = torch.as_tensor(L0, dtype=C128, device=dev)
    M = margin(engine, float(np.min([np.mean(kd.f[i_]) for i_ in ixs]))) + int(math.ceil(4 * smear * SR))
    if paths[0] is not None:
        M += paths[0].shape[-1]
    rmin = float(rate.detach().min())
    # per strike and column: the scale
    g = np.array([kd.gscale(v)[blk] for v in S.vel[sk]])                                  # [ns, nb]
    gam = P.soft_gamma.get(k, 1.0)
    sw = np.array([kd.soft_lr(v)[blk] for v in S.vel[sk]]) * (S.soft[sk] ** gam)[:, None]
    if k in P.lvl_vb:
        vels = np.array(sorted(v for v in kd.m.gv if v is not None))
        vb = np.array([int(np.argmin(np.abs(vels - v))) for v in S.vel[sk]])
        sw = sw + np.asarray(P.lvl_vb[k])[np.asarray(blk)][:, vb].T
    scale = torch.as_tensor(g * np.exp(sw) / 4.0, dtype=F64, device=dev) * torch.exp(lvl[torch.as_tensor(blk, device=dev)])[None, :]
    scale = scale[:, torch.as_tensor(colc, device=dev)]                                     # [ns, Mt]
    cut = np.array([life(rmin, min(int(e), 1 << 30), kd.damp) for e in S.end[sk]])
    on = S.on[sk]
    hm = engine.hmax
    s0 = (np.floor((on - M) / hm) * hm).astype(np.int64)
    gate = _gate(engine, smear)
    need = on + np.minimum(cut, gate[1] - on + 1) + M - s0
    nl = np.array([max(sl.pow2ceil(x), hm) for x in need])
    fmin = fmax = None
    if not full:
        spread = 3 * float(rate.detach().max()) / (2 * np.pi) + 2.0
        fmin, fmax = float(kd.f[ix].min()) * pitch - spread, float(kd.f[ix].max()) * pitch + spread
    for n in np.unique(nl):
        bix = np.nonzero(nl == n)[0]
        per = max(1, int(max_elems // (int(n) * Mt + int(n) * Kt)))
        for b0 in range(0, len(bix), per):
            bb = bix[b0:b0 + per]
            U = synth_cols(lam, L0t, on[bb], S.end[sk][bb], s0[bb], int(n), gate, kd.damp, cut[bb], dev)   # [b, Mt, n]
            X0 = torch.fft.fft(U, dim=-1)
            del U
            for acc, path in zip(accs, paths):
                Hs = _path_spec(path, reg, k, int(n), dev, True)
                X = X0 * Hs if Hs is not None else X0
                # the real signal Re(w u) = (w u + conj(w) conj(u)) / 2: both halves, E|z|^2 = (|T u|^2 + |T conj u|^2) / 4
                Xc = torch.conj(torch.roll(torch.flip(X, [-1]), 1, -1))
                X = torch.cat([X, Xc], 1)
                nb = X.shape[0]
                X = X.reshape(nb * 2 * Mt, int(n))
                sc = torch.cat([scale[bb], scale[bb]], 1).reshape(-1)
                engine.add_frames(acc, X, int(n), np.repeat(s0[bb], 2 * Mt), scale=sc.float(), fmin=fmin, fmax=fmax, smear=smear,
                                  sid=np.repeat(sk[bb], 2 * Mt))


def _det(engine, accs, P, S, sk, kd, paths, reg, max_elems, smear=0.0):
    """The deterministic part per strike: the start (band gains, delay, cut) plus the mean amplitudes' sum."""
    dev = engine.dev
    k = kd.k
    hm = engine.hmax
    Mg = int(max(l.reach for l in engine.looks) * SR) + 64 + (paths[0].shape[-1] if paths[0] is not None else 0) \
        + int(math.ceil(4 * smear * SR))
    att = torch.exp(P.att[k]).to(F32)
    delay = int(P.start_delay.get(k, 0))
    gate = _gate(engine, smear)
    for s in np.array_split(sk, max(1, len(sk) // 16)):
        if not len(s):
            continue
        waves, s0s, ns = [], [], []
        for i in s:
            parts = []
            on = int(S.on[i])
            Lw = 0
            if P.with_start:
                W = torch.as_tensor(kd.start(S.vel[i]), dtype=F32, device=dev)           # [NB, Lw]
                w = (att[:, None] * W).sum(0)
                if P.start_cut is not None:
                    tt = torch.arange(w.shape[0], device=dev) - LEAD
                    w = torch.where(tt < P.start_cut, w, torch.zeros_like(w))
                parts.append((on - LEAD + delay, w))
                Lw = w.shape[0] + delay
            mu = P.mu.get(int(i))
            if mu is not None:
                L_mu = int(min(engine.T - on, 30 * SR))
                parts.append(("mu", L_mu))
            s0 = int(math.floor((on - LEAD - Mg) / hm) * hm)
            L_mu = parts[-1][1] if (parts and parts[-1][0] == "mu") else 0
            end = on + max(Lw, L_mu) + Mg
            n = max(sl.pow2ceil(end - s0), hm)
            x = torch.zeros(n, dtype=F32, device=dev)
            for p0, w in parts:
                if p0 == "mu":
                    x = x + _mean_wave(kd, P, mu, on, s0, n, engine.T, S.end[i], dev)
                    continue
                a = p0 - s0
                x[a:a + w.shape[0]] = x[a:a + w.shape[0]] + w
            t = s0 + torch.arange(n, device=dev)
            x = torch.where((t >= gate[0]) & (t < gate[1]), x, torch.zeros_like(x))
            waves.append(x)
            s0s.append(s0)
            ns.append(n)
        for n in sorted(set(ns)):
            ii = [j for j in range(len(ns)) if ns[j] == n]
            X0 = torch.fft.rfft(torch.stack([waves[j] for j in ii]), dim=-1)
            for acc, path in zip(accs, paths):
                Hs = _path_spec(path, reg, k, n, dev, False)
                X = X0 * Hs if Hs is not None else X0
                engine.add_frames(acc, X, n, np.array([s0s[j] for j in ii]), smear=smear, sid=np.array([s[j] for j in ii]))


def _mean_wave(kd, P, mu, on, s0, n, T, end, dev):
    """Re sum_j mu_j phi_j on the frame (mu complex [K], the bank's order)."""
    lam = torch.complex(-torch.as_tensor(kd.rate, dtype=F64, device=dev) * torch.exp(P.dec[kd.k][torch.as_tensor(
        [kd.clusters.index(c) for c in kd.cl], device=dev)]) / SR,
        torch.as_tensor(2 * np.pi * kd.f * 2.0 ** (P.cents / 1200.0) / SR, dtype=F64, device=dev))
    lv = torch.exp(0.5 * P.lvl[kd.k][torch.as_tensor([kd.clusters.index(c) for c in kd.cl], device=dev)])
    m = torch.as_tensor(mu, dtype=C128, device=dev) * lv.to(C128)
    U = synth_cols(lam, torch.diag(m), np.array([on]), np.array([end]), np.array([s0]), n, T, kd.damp,
                   np.array([life(float(kd.rate.min()), min(int(end), 1 << 30), kd.damp)]), dev)    # [1, K, n]
    return U[0].sum(0).real.float()


# ---------------------------------------------------------------- draws (for the checks): the same model rendered

def render_draw(P, S, T, rng, sigma2=0.0, path=None, dev=None):
    """One draw of the model as audio [T]: amplitudes from the prior (with the mean), the start, the floor."""
    y = np.zeros(T)
    pitch = 2.0 ** (P.cents / 1200.0)
    for i in range(len(S)):
        k = int(S.key[i])
        kd = key_data(k)
        dec = P.dec[k].detach().cpu().numpy()
        lvl = P.lvl[k].detach().cpu().numpy()
        g = kd.gscale(S.vel[i])
        sw = kd.soft_lr(S.vel[i]) * S.soft[i]
        a = np.zeros(len(kd.f), complex)
        for ci, c in enumerate(kd.clusters):
            ix, L0 = kd.mix[c]
            wv = (rng.standard_normal(L0.shape[1]) + 1j * rng.standard_normal(L0.shape[1])) / np.sqrt(2)
            a[ix] = L0 @ wv * np.sqrt(g[ci] * np.exp(sw[ci] + lvl[ci]))
        mu = P.mu.get(i)
        if mu is not None:
            lv = np.exp(0.5 * lvl[[kd.clusters.index(c) for c in kd.cl]])
            a = a + np.asarray(mu) * lv
        on = int(S.on[i])
        rate = kd.rate * np.exp(dec[[kd.clusters.index(c) for c in kd.cl]])
        lam = (-rate + 2j * np.pi * kd.f * pitch) / SR
        er = int(min(S.end[i], 1 << 30))
        cut = life(float(rate.min()), er, kd.damp)
        n = int(min(T - on, cut))
        if n > 0:
            tau = np.arange(n)
            seg = np.zeros(n)
            for b in range(0, n, 8192):
                tt = tau[b:b + 8192]
                seg[b:b + 8192] = (np.exp(np.outer(tt, lam)) @ a).real
            seg *= np.exp(-kd.damp / SR * np.maximum(tau - er, 0))
            seg[:RISE_N] *= 0.5 * (1 - np.cos(np.pi * tau[:RISE_N] / RISE_N))
            y[on:on + n] += seg
        if P.with_start:
            W = kd.start(S.vel[i])
            w = (np.exp(P.att[k].detach().cpu().numpy())[:, None] * W).sum(0)
            if P.start_cut is not None:
                w = np.where(np.arange(len(w)) - LEAD < P.start_cut, w, 0.0)
            a0 = on - LEAD + int(P.start_delay.get(k, 0))
            lo, hi = max(a0, 0), min(a0 + len(w), T)
            if hi > lo:
                y[lo:hi] += w[lo - a0:hi - a0]
    if path is not None:
        from scipy.signal import oaconvolve
        y = oaconvolve(y, np.asarray(path, float))[:T]
    if sigma2 > 0:
        y = y + rng.standard_normal(T) * math.sqrt(sigma2)
    return y


def render_gpu(P, S, T, rng, sigma2=0.0, dev=None):
    """As render_draw, the modes on the GPU (one strike at a time); numpy [T]."""
    dev = dev or torch.device("cuda")
    y = torch.zeros(T, dtype=F64, device=dev)
    pitch = 2.0 ** (P.cents / 1200.0)
    for i in range(len(S)):
        k = int(S.key[i])
        kd = key_data(k)
        dec = P.dec[k].detach().cpu().numpy()
        lvl = P.lvl[k].detach().cpu().numpy()
        g = kd.gscale(S.vel[i])
        sw = kd.soft_lr(S.vel[i]) * S.soft[i]
        a = np.zeros(len(kd.f), complex)
        for ci, c in enumerate(kd.clusters):
            ix, L0 = kd.mix[c]
            wv = (rng.standard_normal(L0.shape[1]) + 1j * rng.standard_normal(L0.shape[1])) / np.sqrt(2)
            a[ix] = L0 @ wv * np.sqrt(g[ci] * np.exp(sw[ci] + lvl[ci]))
        mu = P.mu.get(i)
        if mu is not None:
            a = a + np.asarray(mu) * np.exp(0.5 * lvl[[kd.clusters.index(c) for c in kd.cl]])
        on = int(S.on[i])
        rate = kd.rate * np.exp(dec[[kd.clusters.index(c) for c in kd.cl]])
        lam = torch.as_tensor((-rate + 2j * np.pi * kd.f * pitch) / SR, dtype=C128, device=dev)
        er = int(min(S.end[i], 1 << 30))
        cut = life(float(rate.min()), er, kd.damp)
        s0 = max(on, 0)
        n = int(min(T, on + cut) - s0)
        Ad = torch.diag(torch.as_tensor(a, dtype=C128, device=dev))
        for c0 in range(s0, s0 + max(n, 0), 1 << 17):
            m = min(1 << 17, s0 + n - c0)
            U = synth_cols(lam, Ad, np.array([on]), np.array([er]), np.array([c0]), m, T, kd.damp, np.array([cut]), dev)[0]
            y[c0:c0 + m] += U.to(C128).sum(0).real
        if P.with_start:
            W = kd.start(S.vel[i])
            w = (np.exp(P.att[k].detach().cpu().numpy())[:, None] * W).sum(0)
            if P.start_cut is not None:
                w = np.where(np.arange(len(w)) - LEAD < P.start_cut, w, 0.0)
            a0 = on - LEAD + int(P.start_delay.get(k, 0))
            lo, hi = max(a0, 0), min(a0 + len(w), T)
            if hi > lo:
                y[lo:hi] += torch.as_tensor(w[lo - a0:hi - a0], device=dev)
    y = y.cpu().numpy()
    if sigma2 > 0:
        y = y + rng.standard_normal(T) * math.sqrt(sigma2)
    return y

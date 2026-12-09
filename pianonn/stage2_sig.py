"""The strike's signature from the music (the owner's go, 2026-12-04; rung H): a layer over stage2_seg.

Two per-key numbers taught by the key's strikes in the music, and one per strike:

  sig_m [key-partial, velocity bin, 2]   the mean of the partial's amplitude at the strike (complex, real and
        imaginary), in units of the scaffold's own prior deviation along the partial's principal pattern: for a strike
        of key k at velocity v its modes' prior mean is
            mu_j = exp(lg0_j / 2) u_j n[c(j), bin(v)],   u = sqrt(w1) e1 per partial (cluster) c,
        (w1, e1) the largest eigenpair of the scaffold's covariance of the cluster at that velocity (the pattern
        within a partial stays piano A's: the owner's rule; the phase of e1 fixed by sum(e1) real positive), lg0 the
        soft pedal's log ratio (the EM's power offset left out, so the mean does not move with it). The prior on the
        amplitudes becomes N(mu, P): a strike's amplitudes turned by a time error now cost against mu.
  att_w [key, velocity node, Lw]         a correction added to piano A's attack waveform (the 150 ms residual), in
        units of A's own waveform band by band: the correction is irfft(rfft(att_w) G), G per octave band (st2.OCT)
        the rms of A's waveform's band at that key and node velocity (25, 50, 75, 100; linear between, held outside)
        over the root of the band's share of the bins, so a white att_w of unit variance has A's rms in every band
        (floor: 1e-3 of A's whole rms: decision); prior N(0, 1) per sample. Not for continuations. (A first build
        scaled every band by A's whole rms: its steps put the low bands' level into the high ones, far over the
        recording's floor there, and the objective fell from +9 to -79 bits/sample in ten steps.)
  the strike's time                      the note's onset in Source.notes, moved by the trainer's sweeps.

The solve: H a = A^T Lam Y + Q mu (the same operator). The window's likelihood at the solved amplitudes: the prior
term on a - mu. Nothing changes while sig_m and att_w are zero.
"""
import argparse
import sys

import numpy as np
import torch

from . import stage2 as st2, stage2_ctx as sc, stage2_seg as sg

SR, NM = st2.SR, st2.NM
F64, C128 = torch.float64, torch.complex128
VNODES = np.array([25.0, 50.0, 75.0, 100.0])
NV = len(VNODES)
LW = 3648
NVB = 16

# ---------------------------------------------------------------- theta

_init_prev = sc.CtxTheta.__init__


def _init_sig(self, st, h, dev, damp0, **kw):
    _init_prev(self, st, h, dev, damp0, **kw)
    self.sig_m = torch.zeros(len(self.kc), NVB, 2, dtype=F64, device=dev)
    self.att_w = torch.zeros(len(self.keys), NV, LW, dtype=F64, device=dev)
    self.att_sigma = torch.zeros(len(self.keys), NV, dtype=F64, device=dev)     # A's rms per key and node (not a leaf)
    self.att_gain = torch.zeros(len(self.keys), NV, LW // 2 + 1, dtype=F64, device=dev)   # the bands' scale per bin
    self._sigma_done = set()


sc.CtxTheta.__init__ = _init_sig
if "sig_m" not in sc.CtxTheta.KINDS:
    sc.CtxTheta.KINDS = sc.CtxTheta.KINDS + ("sig_m", "att_w")
_extra_prev = sc.CtxTheta.extra_logprior


def _extra_sig(self, widths):
    return _extra_prev(self, widths) - 0.5 * torch.sum(self.att_w ** 2) / widths.get("att_w", 1.0) ** 2


sc.CtxTheta.extra_logprior = _extra_sig


# ---------------------------------------------------------------- the partials' principal patterns (the scaffold's)

_u_cache = {}


def principal(D, s):
    """(u [K], dual [K]) for strike s's (key, velocity), the design's order: per cluster u = sqrt(w1) e1 of the
    scaffold's covariance P_c = 2 Q_c^-1, and dual = e1 / sqrt(w1) (so that sum_j conj(dual_j) a_j is the amplitude's
    coordinate along u in units of the prior's deviation)."""
    k, v = int(D.key[s]), int(D.vel[s])
    if (k, v) not in _u_cache:
        Q = np.asarray(D.pinv2_orig(s))
        cl = np.asarray(D.kd[k]["cluster"])
        u = np.zeros(len(cl), complex)
        du = np.zeros(len(cl), complex)
        for c in np.unique(cl):
            ix = np.nonzero(cl == c)[0]
            Pc = 2.0 * np.linalg.inv(Q[np.ix_(ix, ix)])
            w, V = np.linalg.eigh((Pc + Pc.conj().T) / 2)
            e = V[:, -1]
            e = e * np.exp(-1j * np.angle(e.sum() if abs(e.sum()) > 1e-9 else e[np.argmax(np.abs(e))]))
            w1 = max(float(w[-1]), 1e-300)
            u[ix] = np.sqrt(w1) * e
            du[ix] = e / np.sqrt(w1)
        _u_cache[(k, v)] = (u, du)
    return _u_cache[(k, v)]


class SigCtx:
    """Per window: every mode's u and dual (zero for the continuations), on the device."""

    def __init__(self, P, W):
        D = P.D
        u = np.zeros(D.N, complex)
        du = np.zeros(D.N, complex)
        cont = W["cont"] if W is not None else getattr(D, "cont", np.zeros(D.S, bool))
        for s in range(D.S):
            if cont[s]:
                continue
            a, b = principal(D, s)
            u[D.off[s]:D.off[s + 1]] = a
            du[D.off[s]:D.off[s + 1]] = b
        self.u = torch.as_tensor(u, dtype=C128, device=P.dev)
        self.du = torch.as_tensor(du, dtype=C128, device=P.dev)


def ctx(P, W=None):
    c = getattr(P, "_sig", None)
    if c is None:
        c = P._sig = SigCtx(P, W)
    return c


def lg0(P, th):
    """The prior's log scale per mode without the EM's power offset (the soft pedal's part)."""
    pc = th._pctx[id(P.D)]
    return th.prior_logg(P.D) - th.pow_off[pc.kc, pc.vb]


def mean_amp(P, th):
    """[P.D.N + events] complex128: the amplitudes' prior mean (zero for the events and the continuations)."""
    c = ctx(P)
    pc = th._pctx[id(P.D)]
    n = th.sig_m[pc.kc, pc.vb]
    mu = torch.exp(0.5 * lg0(P, th)) * c.u * torch.complex(n[:, 0], n[:, 1])
    ne = int(getattr(P, "ev").E) if getattr(P, "ev", None) is not None else 0
    if ne:
        mu = torch.cat([mu, torch.zeros(ne, dtype=mu.dtype, device=mu.device)])
    return mu


def coords(P, th, a):
    """[P.D.N] complex: per mode conj(dual) exp(-lg0 / 2) a; summed over a cluster's modes it is the strike's
    coordinate along the partial's pattern (what sig_m is the mean of)."""
    c = ctx(P)
    return torch.conj(c.du) * torch.exp(-0.5 * lg0(P, th)) * a[:P.D.N].to(C128)


def has_mean(th):
    return hasattr(th, "sig_m") and bool((th.sig_m != 0).any())


# the window's likelihood: the prior term on a - mu
_wparts_prev = sg.wparts


def wparts_sig(P, a, th, var):
    out = _wparts_prev(P, a, th, var)
    if hasattr(th, "sig_m") and (th.sig_m.requires_grad or has_mean(th)):
        d = a - mean_amp(P, th).to(a.dtype)
        out["amp_prior"] = -0.5 * torch.real(torch.vdot(d, P.prior_apply(d))).to(F64)
    return out


sg.wparts = wparts_sig


def rhs_mean(P, th):
    """What the prior mean adds to the solve's right side: Q mu (zero while sig_m is zero)."""
    if not has_mean(th):
        return None
    return P.prior_apply(mean_amp(P, th).to(P.cdtype))


# ---------------------------------------------------------------- the attack waveform's correction

def node_weights(vel):
    """[n, NV]: linear interpolation between the velocity nodes, held outside them."""
    v = np.clip(np.asarray(vel, float), VNODES[0], VNODES[-1])
    i = np.clip(np.searchsorted(VNODES, v, side="right") - 1, 0, NV - 2)
    t = (v - VNODES[i]) / (VNODES[i + 1] - VNODES[i])
    w = np.zeros((len(v), NV))
    w[np.arange(len(v)), i] = 1 - t
    w[np.arange(len(v)), i + 1] = t
    return w


def fill_sigma(th, D, keys):
    """A's attack waveform per key at the node velocities (the mean over the takes, as the attack itself): its rms,
    and per bin the scale of its octave band (the band's rms over the root of the band's share of the bins)."""
    sys.path.insert(0, "scripts")
    import grown_modal as gm
    masks = sc._band_masks(LW)                                   # [B, F]
    share = masks.sum(1) * 2.0 / LW
    for k in keys:
        k = int(k)
        if k in th._sigma_done:
            continue
        if k not in sg._tab_cache:
            sg._tab_cache[k] = gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=sc.ATT_TABLES), k)
        tab = sg._tab_cache[k]
        mk = getattr(D.models[k], "own", D.models[k])
        for j, v in enumerate(VNODES):
            r = np.mean([gm.strike_for(mk, tab, float(v), take=t)[1] for t in range(tab["resid"].shape[1])], 0)
            tot = float(np.sqrt(np.mean(r ** 2)))
            rb = np.sqrt(np.mean(np.fft.irfft(np.fft.rfft(r)[None, :] * masks, LW) ** 2, -1))        # [B]
            rb = np.maximum(rb, 1e-3 * tot)
            th.att_sigma[th.kidx[k], j] = tot
            th.att_gain[th.kidx[k], j] = torch.as_tensor((masks * (rb / np.sqrt(share))[:, None]).sum(0), dtype=F64, device=th.att_gain.device)
        th._sigma_done.add(k)


def shaped(th, ki):
    """[len(ki), NV, LW]: the correction's waveforms of the keys ki (theta's indices), in A's units."""
    return torch.fft.irfft(torch.fft.rfft(th.att_w[ki]) * th.att_gain[ki], LW)


_waves_prev = sg.AttackWavesCached.waves


def _waves_sig(self, att_logg, kidx):
    Wg = _waves_prev(self, att_logg, kidx)
    th = getattr(self, "_th", None)
    if th is None or not hasattr(th, "att_w") or not (th.att_w.requires_grad or bool((th.att_w != 0).any())):
        return Wg
    D = self.D
    if getattr(self, "_nw", None) is None:
        fill_sigma(th, D, np.unique(D.key))
        uk, inv = np.unique([kidx[int(k)] for k in D.key], return_inverse=True)
        self._uk = torch.as_tensor(uk, device=self.dev)
        self._inv = torch.as_tensor(inv, device=self.dev)
        nw = torch.as_tensor(node_weights(D.vel), dtype=F64, device=self.dev)
        if self.cont is not None:
            nw = nw * (~self.cont).to(nw.dtype)[:, None]
        self._nw = nw
    if not len(D.key):
        return Wg
    corr = torch.einsum("sv,svl->sl", self._nw, shaped(th, self._uk)[self._inv])
    return Wg + corr.to(Wg.dtype)


sg.AttackWavesCached.waves = _waves_sig
_apply_prev = st2.Piece.apply


def _apply_sig(self, theta, var=None):
    att = getattr(self, "att", None)
    if att is not None:
        att._th = theta
    self._th_sig = theta
    _apply_prev(self, theta, var)


st2.Piece.apply = _apply_sig


# ---------------------------------------------------------------- kappa's map with the mean's energy

def probe_fast_sig(P, var, want_E=True, want_blocks=True, strikes=None):
    """sg.probe_fast, the strikes' prior predictive energy with the mean's: E[a a^H] = P + mu mu^H, so the mean enters
    as one more column beside the covariance's root (the EM's power is about the mean: without this the map would
    lose the energy the mean takes over)."""
    D = P.D
    th = getattr(P, "_th_sig", None)
    mu = mean_amp(P, th) if (want_E and th is not None and has_mean(th)) else None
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
            if mu is not None:
                m = mu[int(D.off[s]):int(D.off[s + 1])]
                Lc = torch.cat([Lc, torch.cat([m.real, m.imag]).to(Lc.dtype)[:, None]], 1)
        r = int(P.st.reg[s])
        for frames, C in sg.strike_chunks_fast(P, s, cols):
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


sg.probe_fast = probe_fast_sig

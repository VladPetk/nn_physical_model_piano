"""Stage 2's random context rows as expected energy in the predicted variance, and the bridge admittance (the plan's
2, "The bridge" and "Context"; the night brief's rung 5). Built on pianonn/stage2.py without changing it.

Rows (each an expected energy per MDCT coefficient with a learned law; random parts are integrated out, D11):
  open    generic open strings: every key whose dampers are up (key held, sostenuto latch, or the sustain pedal,
          graded as 1 - d(CC64)) and that is not sounding from a strike of its own: free energy at each of its
          partials; law per register x octave band x pedal state (CC64 >= 64 at the frame's centre)
  contact re-strike of a ringing string: energy on the struck key's partials over the first 150 ms, scaled by the
          ringing string's power at the re-strike; law per octave band
  halo    at each strike, every open string's partials get law_halo(f) x the strike's prior power x |Y(struck key,
          open key, f)|^2, decaying at the partial's own rate and carried from frame to frame times the key's
          openness; differentiable in the admittance and the law

Each row gives, per register r, a strings-domain energy map M_r[f, b] (the partial's energy per frame spread over
the bins by the expected MDCT energy of a random-phase sinusoid); it reaches the microphones through the path's power
per bin (|H_L|^2, Re(H_L conj H_R), |H_R|^2 averaged over the bin, times the gains): V += sum_r law(b) M_r[f, b] Pw_r(b).
"""

import math
import numpy as np
import torch

from . import stage2 as st2
from .bench import effective_ends

SR = st2.SR
NM = st2.NM
NREG = st2.NREG
OCT = st2.OCT
F_HI = 1400.0           # the board's modal region ends here (interactions.md 4: 1.1-1.4 kHz)
NBOARD = 64
BASS_BRIDGE = (21, 40)  # decision: the bass bridge carries keys 21-40, the long bridge 41-108 (no layout on record)
NSHAPE = 4              # smooth basis functions per bridge for a board mode's shape (cos(pi j x), j = 0..3)
KW = 12                 # the spreading kernel's half width in bins


# ---------------------------------------------------------------- the spreading kernel

def spread_kernel(N=NM, ngrid=256, W=KW, b0=300):
    """K[i, W + d]: the expected energy in bin b0 + d of one MDCT frame of a random-phase stationary sinusoid of unit
    power whose frequency sits at (b0 + 0.5 + (i + 0.5) / ngrid - 0.5) bins (offset in [-0.5, 0.5) of bin b0's centre
    ... stored by offset grid), divided by N (so a frame of a stationary partial of power P holds N P K over the bins).
    Returns (K [ngrid, 2W + 1], offsets [ngrid] in bins relative to bin b0's centre, captured share [ngrid])."""
    b0 = min(b0, N // 2)                 # a hop under 600 (the time grid's test): the reference bin inside the grid
    n = np.arange(2 * N)
    b = np.arange(N)
    w = np.sin(np.pi * (n + 0.5) / (2 * N))
    B = np.sqrt(2.0 / N) * w[None, :] * np.cos(np.pi / N * (n[None, :] + 0.5 + N / 2) * (b[:, None] + 0.5))   # [N, 2N]
    offs = (np.arange(ngrid) + 0.5) / ngrid - 0.5
    K = np.zeros((ngrid, 2 * W + 1))
    cap = np.zeros(ngrid)
    for i, o in enumerate(offs):
        om = np.pi * (b0 + 0.5 + o) / N                                   # rad per sample (bin centre b + 0.5 <-> pi (b + 0.5) / N)
        cc, cs = B @ np.cos(om * n), B @ np.sin(om * n)
        # unit power: x = sqrt(2) cos(om n + phase); E over the phase of c^2 = cc^2 + cs^2; a frame holds N on average
        e = (cc ** 2 + cs ** 2) / N
        K[i] = e[b0 - W:b0 + W + 1]
        cap[i] = K[i].sum()
    return K, offs, cap


class Spreader:
    """Places partials (frequency in Hz) on the MDCT bins: per partial its kernel row (linear in the offset grid)."""

    def __init__(self, dev, N=NM):
        K, offs, cap = spread_kernel(N)
        self.K = torch.as_tensor(K, device=dev)
        self.offs, self.cap, self.N, self.dev = offs, cap, N, dev
        self.ngrid = len(offs)

    def matrix(self, f_hz, dtype=torch.float64):
        """[n, N]: each partial's expected energy share per bin (energy per frame = N x power x this row)."""
        f_hz = np.asarray(f_hz, float)
        u = f_hz / (SR / (2 * self.N)) - 0.5                       # in bins, 0 = bin 0's centre
        b0 = np.floor(u + 0.5).astype(int)                         # the nearest bin
        o = u - b0                                                 # offset in [-0.5, 0.5)
        x = (o + 0.5) * self.ngrid - 0.5
        i0 = np.clip(np.floor(x).astype(int), 0, self.ngrid - 1)
        i1 = np.clip(i0 + 1, 0, self.ngrid - 1)
        t = np.clip(x - i0, 0.0, 1.0)
        rows = (1 - t)[:, None] * self.K[i0].cpu().numpy() + t[:, None] * self.K[i1].cpu().numpy()
        M = np.zeros((len(f_hz), self.N))
        for d in range(-KW, KW + 1):
            bb = b0 + d
            ok = (bb >= 0) & (bb < self.N)
            M[np.nonzero(ok)[0], bb[ok]] += rows[ok, KW + d]
        return torch.as_tensor(M, dtype=dtype, device=self.dev)


# ---------------------------------------------------------------- the bridge admittance

def bridge_pos(keys):
    """(bridge index 0 bass / 1 long, position 0..1 along it) per key."""
    keys = np.asarray(keys)
    bass = keys <= BASS_BRIDGE[1]
    x = np.where(bass, (keys - BASS_BRIDGE[0]) / (BASS_BRIDGE[1] - BASS_BRIDGE[0]),
                 (keys - (BASS_BRIDGE[1] + 1)) / (108 - (BASS_BRIDGE[1] + 1)))
    return (~bass).astype(int), x


class Admittance:
    """The transfer admittance between two places on the bridges (complex, per unit of the board's modal mass):

        Y(a, b, f) = sum_m phi_m(a) phi_m(b) i w / (w_m^2 - w^2 + i eta_m w_m w)     (the board's modes)
                   + exp(s0 + s1 log(f / 1400) + s2 |p_a - p_b| + s3 [other bridge]) sigmoid((f - 1400) / 200)

    phi_m(key) = sum_j c_m[bridge, j] cos(pi j x) (smooth along each bridge; decision), w = 2 pi f; p the position
    across the keyboard 0..1. Leaves (float64): log_fm [64] (Hz), log_eta [64], c [64, 2, 4], s [4]. Init (decision):
    frequencies log-uniform 60-1400 Hz, eta 0.02 (interactions.md 4: loss factor about 2 %), shapes N(0, 0.3^2) with
    seed, the smooth part at s0 = log of the modal part's median magnitude at 1.4 kHz, falling 12 dB per octave."""

    def __init__(self, dev, seed=0):
        rng = np.random.default_rng(seed)
        z = lambda v: torch.as_tensor(np.asarray(v, float), dtype=torch.float64, device=dev)
        self.dev = dev
        self.log_fm = z(np.log(np.geomspace(60.0, F_HI, NBOARD)))
        self.log_eta = z(np.full(NBOARD, np.log(0.02)))
        self.c = z(rng.normal(0, 0.3, (NBOARD, 2, NSHAPE)))
        self.s = z([0.0, -2.0 * np.log(2) * 2, -1.0, -1.0])
        with torch.no_grad():
            k = np.arange(21, 109)
            Y = self.Y(k[:, None], k[None, :], torch.full((88, 88), F_HI * 0.999, dtype=torch.float64, device=dev), modal_only=True)
            self.s[0] = float(torch.log(torch.median(torch.abs(Y))))

    def leaves(self):
        return {"adm_log_fm": self.log_fm, "adm_log_eta": self.log_eta, "adm_c": self.c, "adm_s": self.s}

    def shape(self, keys):
        """[n, 64] phi_m at the keys."""
        br, x = bridge_pos(keys)
        basis = torch.as_tensor(np.cos(np.pi * np.arange(NSHAPE)[None, :] * np.asarray(x, float)[:, None]), device=self.dev)  # [n, J]
        cb = self.c[:, torch.as_tensor(br, device=self.dev), :]                    # [64, n, J]
        return torch.einsum("mnj,nj->nm", cb, basis)

    def Y(self, ka, kb, f, modal_only=False):
        """ka, kb integer arrays broadcastable with f (Hz, torch float64). Complex Y of their broadcast shape."""
        ka, kb = np.broadcast_arrays(np.asarray(ka), np.asarray(kb))
        shp = np.broadcast_shapes(ka.shape, tuple(f.shape))
        ka, kb = np.broadcast_to(ka, shp).reshape(-1), np.broadcast_to(kb, shp).reshape(-1)
        fv = f.expand(shp).reshape(-1)
        uk, inv = np.unique(np.concatenate([ka, kb]), return_inverse=True)
        S = self.shape(uk)                                                          # [nu, 64]
        ia, ib = torch.as_tensor(inv[:len(ka)], device=self.dev), torch.as_tensor(inv[len(ka):], device=self.dev)
        w = 2 * math.pi * fv
        wm = 2 * math.pi * torch.exp(self.log_fm)
        eta = torch.exp(self.log_eta)
        den = (wm[None, :] ** 2 - w[:, None] ** 2) + 1j * (eta * wm)[None, :] * w[:, None]
        Ym = torch.sum(S[ia] * S[ib] * (1j * w[:, None]) / den, 1)
        if modal_only:
            return Ym.reshape(shp)
        pa = (np.asarray(ka, float) - 21) / 87.0
        pb = (np.asarray(kb, float) - 21) / 87.0
        dp = torch.as_tensor(np.abs(pa - pb), device=self.dev)
        other = torch.as_tensor((bridge_pos(ka)[0] != bridge_pos(kb)[0]).astype(float), device=self.dev)
        sm = torch.exp(self.s[0] + self.s[1] * torch.log(fv / F_HI) + self.s[2] * dp + self.s[3] * other)
        return (Ym + sm * torch.sigmoid((fv - F_HI) / 200.0)).reshape(shp)


# ---------------------------------------------------------------- the coupled modes

def coupled_modes(s, C, r=None):
    """Normal modes of string modes s [n] (complex, per second: -alpha + i w) coupled by C [n, n] (complex):
    x' = M x, M = diag(s) + C. Returns (lam [n], Pn [n, n, n] the spectral projectors, beta [n]): with the strike on
    string 0 (x(0) = e_0), the sound r^T x(t) = sum_n beta_n exp(lam_n t) (r: radiation weights, default e_0, the
    struck string's own motion). The projectors by Sylvester's formula from the eigenvalues alone,
    P_n = prod_{m != n} (M - lam_m I) / (lam_n - lam_m), so the gradient needs no eigenvectors (their phase is free);
    differentiable where the eigenvalues are distinct."""
    n = len(s)
    M = torch.diag(s) + C
    lam = torch.linalg.eigvals(M)
    I = torch.eye(n, dtype=M.dtype, device=M.device)
    Ps = []
    for i in range(n):
        Pi = I.clone()
        for m in range(n):
            if m != i:
                Pi = Pi @ (M - lam[m] * I) / (lam[i] - lam[m])
        Ps.append(Pi)
    Pn = torch.stack(Ps)
    if r is None:
        r = torch.zeros(n, dtype=M.dtype, device=M.device)
        r[0] = 1.0
    beta = torch.einsum("i,nij->n", r.to(M.dtype), Pn[:, :, :1])
    return lam, Pn, beta


def coupling_matrix(adm, keys, f_hz, g, self_terms=False):
    """C_ij = -2 g_i g_j Y(key_i, key_j, (f_i + f_j) / 2) (rad/s per unit), the cross terms of the bridge's coupling
    (Weinreich's form, interactions.md 4: a string's bridge loss is 2 Z f_1 Re Y). Decision: the diagonal is left out
    by default, since the scaffold's own rates and frequencies, measured on single notes, already hold each string's
    own bridge loss."""
    keys = np.asarray(keys)
    fm = (f_hz[:, None] + f_hz[None, :]) / 2
    Y = adm.Y(keys[:, None], keys[None, :], fm)
    C = -2.0 * (g[:, None] * g[None, :]) * Y
    if not self_terms:
        C = C - torch.diag(torch.diag(C))
    return C


# ---------------------------------------------------------------- the rows

class RowParams:
    """The rows' laws (log energy at the octave knots) and the admittance; float64 leaves."""

    KINDS = ("open_law", "contact_law", "halo_law", "adm_log_fm", "adm_log_eta", "adm_c", "adm_s")

    def __init__(self, dev, open_law=-30.0, contact_law=-30.0, halo_law=-10.0, seed=0):
        z = lambda v: torch.as_tensor(np.asarray(v, float), dtype=torch.float64, device=dev)
        self.open_law = z(np.full((NREG, 2, len(OCT)), open_law))
        self.contact_law = z(np.full(len(OCT), contact_law))
        self.halo_law = z(np.full(len(OCT), halo_law))
        self.adm = Admittance(dev, seed)

    def leaves(self):
        d = {"open_law": self.open_law, "contact_law": self.contact_law, "halo_law": self.halo_law}
        d.update(self.adm.leaves())
        return d

    def _set(self, name, t):
        if name.startswith("adm_"):
            setattr(self.adm, name[4:], t)
        else:
            setattr(self, name, t)

    def requires_grad_(self, flag=True):
        for n, t in self.leaves().items():
            u = t.detach().clone()
            u.requires_grad_(flag)
            self._set(n, u)
        return self

    def get(self, name):
        return self.leaves()[name]


class PieceRows:
    """The MIDI-fixed parts of the rows for one piece: partials per key, openness per key and frame, the sounding
    intervals, the re-strikes. notes [N, 4] (key, on, off, vel) seconds; z the MIDI npz (or a dict) with the pedals;
    models {key: KeyModel}; F frames. ring_power: optional {strike index (notes order): [n_clusters] the ringing
    string's power per partial at the re-strike} from solved amplitudes; default the prior's expected power decayed."""

    def __init__(self, notes, z, models, F, dev, c0=64.0, w=4.0, ring_power=None):
        self.dev, self.F = dev, F
        notes = np.asarray(notes, float)
        self.notes = notes
        get = lambda k: np.asarray(z[k], float) if k in z else np.zeros(0)
        sus_t, sus_v = get("sustain_t"), get("sustain_v")
        sos_t, sos_v = get("sostenuto_t"), get("sostenuto_v")
        self.tf = (np.arange(F) + 1.0) * NM / SR                       # frame centres
        c64 = _step(sus_t, sus_v, self.tf)
        self.ped = c64 >= 64
        dfac = 1.0 - 1.0 / (1.0 + np.exp(-(c64 - c0) / w))             # the damper's engagement, 1 with the pedal up
        keys = np.arange(21, 109)
        open_ = np.tile(1.0 - dfac, (88, 1))                            # [88, F]
        open_[keys >= 92] = 1.0                                         # no dampers above G6 on Pianoteq (pianoteq.md 2)
        ends = effective_ends(notes, sus_t, sus_v) if len(notes) else np.zeros(0)
        sounding = np.zeros((88, F), bool)
        for (k, a, b, v), e in zip(notes, ends):
            i = int(k) - 21
            if not 0 <= i < 88:
                continue
            open_[i] = np.where((self.tf >= a) & (self.tf < b), 1.0, open_[i])                  # key held
            sounding[i] |= (self.tf >= a) & (self.tf < e)
        # sostenuto: keys held when CC66 goes down stay open until it goes up
        for a, b in _intervals(sos_t, sos_v):
            for k, on, off, v in notes:
                if on <= a < off:
                    open_[int(k) - 21] = np.where((self.tf >= a) & (self.tf < b), 1.0, open_[int(k) - 21])
        self.open = open_
        self.sounding = sounding
        # partials per key: the bank's clusters
        kp_key, kp_f, kp_rate, kp_cl = [], [], [], []
        self.kp_of = {}
        for k in keys:
            if int(k) not in models:
                continue
            m = models[int(k)]
            q = m.q_for(64)
            idx = []
            for c in np.unique(m.cluster):
                j = m.cluster == c
                idx.append(len(kp_key))
                kp_key.append(int(k)); kp_f.append(float(np.mean(m.f[j])))
                kp_rate.append(float(np.sum(q[j] * m.rate[j]) / max(np.sum(q[j]), 1e-300))); kp_cl.append(int(c))
            self.kp_of[int(k)] = np.array(idx)
        self.kp_key, self.kp_f = np.array(kp_key), np.array(kp_f)
        self.kp_rate, self.kp_cl = np.array(kp_rate), np.array(kp_cl)
        self.kp_reg = np.array([st2.reg_of(k) for k in self.kp_key])
        self.models = models
        self.spread = Spreader(dev)
        self.Kmat = self.spread.matrix(self.kp_f)                       # [n_kp, N]
        # the open strings' energy per (kp, frame): openness, not sounding (unit power per sample, so N per frame)
        oi = self.kp_key - 21
        self.En_open = torch.as_tensor(np.where(sounding[oi], 0.0, open_[oi]) * NM, device=dev)          # [n_kp, F]
        # re-strikes: a strike on a key whose earlier strike still sounds
        win = np.sin(np.pi * (np.arange(2 * NM) + 0.5) / (2 * NM)) ** 2
        En_c = np.zeros((len(self.kp_key), F))
        self.restrikes = []
        bykey = {}
        for i_, k_ in enumerate(notes[:, 0].astype(int) if len(notes) else []):
            bykey.setdefault(k_, []).append(i_)
        for s, (k, a, b, v) in enumerate(notes):
            k = int(k)
            if k not in self.kp_of:
                continue
            prev = [p for p in bykey[k] if notes[p, 1] < a and ends[p] > a]
            if not prev:
                continue
            p = prev[-1]
            if ring_power is not None and s in ring_power:
                pw = np.asarray(ring_power[s], float)
            else:
                m = models[k]
                q = m.q_for(int(notes[p, 3]))
                dt = a - notes[p, 1]
                pw = np.array([np.sum(q[m.cluster == c] * np.exp(-2 * m.rate[m.cluster == c] * dt)) for c in np.unique(m.cluster)])
            self.restrikes.append((s, p))
            # frame weights: the window's energy over [a, a + 0.15 s)
            fa = max(int(a * SR) // NM - 2, 0)
            fb = min(int((a + 0.15) * SR) // NM + 1, F)
            fr = np.arange(fa, fb)
            tn = (fr[:, None] * NM + np.arange(2 * NM)[None, :]) / SR
            wf = np.sum(win[None, :] * ((tn >= a) & (tn < a + 0.15)), 1)                 # the window's energy inside
            En_c[np.ix_(self.kp_of[k], fr)] += pw[:, None] * wf[None, :]
        self.En_contact = torch.as_tensor(En_c, device=dev)
        # the halo's strikes: time, key, prior power
        self.h_frame = np.clip(np.round(notes[:, 1] * SR / NM - 1.0).astype(int), 0, F - 1) if len(notes) else np.zeros(0, int)
        self.h_key = notes[:, 0].astype(int)
        self.h_pow = np.array([float(np.sum(models[int(k)].q_for(int(v)))) if int(k) in models else 0.0 for k, a, b, v in notes])

    # ---- maps per register [R, F, N] from per-(kp, frame) energies
    def to_map(self, En, select=None):
        """En [n_kp, F] (energy per frame, strings domain) -> [R, F, N]."""
        out = []
        for r in range(NREG):
            m = self.kp_reg == r
            if select is not None:
                m &= select
            if not m.any():
                out.append(torch.zeros(self.F, NM, dtype=En.dtype, device=self.dev))
                continue
            ii = torch.as_tensor(np.nonzero(m)[0], device=self.dev)
            out.append(En[ii].T @ self.Kmat[ii].to(En.dtype))
        return torch.stack(out)

    def halo_energy(self, adm, chunk=32):
        """[n_kp, F]: per open partial and frame, sum over strikes of power_s |Y(struck key, open key, f)|^2, carried
        from frame to frame by exp(-2 rate dt) times the key's openness (zero while the key sounds on its own)."""
        dev = self.dev
        F = self.F
        keys = np.arange(21, 109)
        f_kp = torch.as_tensor(self.kp_f, device=dev)
        Y = adm.Y(keys[:, None], self.kp_key[None, :], f_kp[None, :].expand(88, -1))              # [88, n_kp]
        Y2 = (Y.real ** 2 + Y.imag ** 2)
        Y2 = torch.where(torch.as_tensor(keys[:, None] == self.kp_key[None, :], device=dev), torch.zeros_like(Y2), Y2)
        # injections per (kp, frame): sum over strikes in the frame of power_s Y2[key_s, kp]
        S = torch.zeros(88, F, dtype=torch.float64, device=dev)
        ok = (self.h_key >= 21) & (self.h_key <= 108)
        S.index_put_((torch.as_tensor(self.h_key[ok] - 21, device=dev), torch.as_tensor(self.h_frame[ok], device=dev)),
                     torch.as_tensor(self.h_pow[ok], device=dev), accumulate=True)
        inj = Y2.T @ S                                                                            # [n_kp, F]
        oi = self.kp_key - 21
        op = torch.as_tensor(np.where(self.sounding[oi], 0.0, self.open[oi]), device=dev)        # [n_kp, F]
        inj = inj * op
        dt = NM / SR
        la = -2.0 * torch.as_tensor(self.kp_rate, device=dev)[:, None] * dt + torch.log(torch.clamp(op, min=1e-300))  # carry per frame
        out = []
        carry = torch.zeros(len(self.kp_key), dtype=torch.float64, device=dev)
        tri = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=dev))
        for f0 in range(0, F, chunk):
            c = min(chunk, F - f0)
            Ls = torch.cumsum(la[:, f0:f0 + c], 1)                                                # [n, c]
            D = Ls[:, :, None] - Ls[:, None, :]                                                   # [n, i, j] = sum_{j<g<=i}
            P = torch.where(tri[:c, :c][None], torch.exp(torch.where(tri[:c, :c][None], D, torch.zeros_like(D))), torch.zeros_like(D))
            H = torch.einsum("nij,nj->ni", P, inj[:, f0:f0 + c]) + carry[:, None] * torch.exp(Ls)
            out.append(H)
            carry = H[:, -1]
        return torch.cat(out, 1) * NM                                                             # power -> energy per frame


def _step(ev_t, ev_v, t):
    if len(ev_t) == 0:
        return np.zeros_like(t)
    i = np.searchsorted(ev_t, t, side="right") - 1
    return np.where(i >= 0, ev_v[np.clip(i, 0, None)], 0.0)


def _intervals(ev_t, ev_v):
    out, start = [], None
    for t, v in zip(ev_t, ev_v):
        if v >= 64 and start is None:
            start = t
        elif v < 64 and start is not None:
            out.append((start, t)); start = None
    if start is not None:
        out.append((start, np.inf))
    return out


def path_power(h, gain, N=NM):
    """[3, R, N]: per register, the path's power per MDCT bin averaged over the bin: g_L^2 |H_L|^2, g_L g_R
    Re(H_L conj H_R), g_R^2 |H_R|^2 (h [2, R, L], differentiable)."""
    L = h.shape[-1]
    m = -(-L // (2 * N))
    nfft = 2 * N * m
    H = torch.fft.rfft(h, nfft)[..., :N * m]                                  # [2, R, N m]: bin b <-> fine [m b, m (b + 1))
    H = H.reshape(2, h.shape[1], N, m)
    ll = (H[0].real ** 2 + H[0].imag ** 2).mean(-1) * gain[0] ** 2
    lr = (H[0].real * H[1].real + H[0].imag * H[1].imag).mean(-1) * gain[0] * gain[1]
    rr = (H[1].real ** 2 + H[1].imag ** 2).mean(-1) * gain[1] ** 2
    return torch.stack([ll, lr, rr])


class RowVariance(st2.Variance):
    """stage2.Variance plus the rows: V += sum over rows and registers law(b) M_r[f, b] Pw_r(b) (2 x 2)."""

    def __init__(self, P, rows, rp, nu=None, use=("open", "contact", "halo")):
        super().__init__(P, nu)
        self.rows, self.rp, self.use = rows, rp, set(use)
        self.M_open_up = rows.to_map(rows.En_open * torch.as_tensor(~rows.ped, device=P.dev)[None, :])
        self.M_open_ped = rows.to_map(rows.En_open * torch.as_tensor(rows.ped, device=P.dev)[None, :])
        self.M_contact = rows.to_map(rows.En_contact)

    def row_energy(self, theta):
        """[3, F, N] the rows' 2 x 2 energy (ll, lr, rr)."""
        Pw = path_power(theta.h.to(torch.float64), theta.gain.to(torch.float64))       # [3, R, N]
        Wb = self.Wb.to(torch.float64)
        tot = torch.zeros(3, self.P.F, NM, dtype=torch.float64, device=self.P.dev)
        rp = self.rp
        # the maps' products in float32 (memory: [R, F, N] each), summed in float64; edt = float64 on small pieces
        # (stage2_seg's windows: the float32 rounding differed between windows of different lengths, 2026-12-03)
        f32 = getattr(self, "edt", torch.float32)
        if "open" in self.use:
            lu = torch.exp(rp.open_law[:, 0, :] @ Wb.T)                                  # [R, N]
            lp = torch.exp(rp.open_law[:, 1, :] @ Wb.T)
            for M, law in ((self.M_open_up, lu), (self.M_open_ped, lp)):
                tot = tot + torch.einsum("rn,crn,rfn->cfn", law.to(f32), Pw.to(f32), M.to(f32))
        if "contact" in self.use:
            lc = torch.exp(rp.contact_law @ Wb.T)                                        # [N]
            tot = tot + torch.einsum("n,crn,rfn->cfn", lc.to(f32), Pw.to(f32), self.M_contact.to(f32))
        if "halo" in self.use:
            Mh = self.rows.to_map(self.rows.halo_energy(rp.adm).to(f32))
            lh = torch.exp(rp.halo_law @ Wb.T)
            tot = tot + torch.einsum("n,crn,rfn->cfn", lh.to(f32), Pw.to(f32), Mh)
        return tot

    def V(self, theta):
        Vll, Vlr, Vrr = super().V(theta)
        e = self.row_energy(theta)
        return Vll + e[0].to(Vll.dtype), Vlr + e[1].to(Vll.dtype), Vrr + e[2].to(Vll.dtype)

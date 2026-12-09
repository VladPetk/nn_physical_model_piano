"""The ring of the other keys' free strings, in the solve (docs/night_spec.md 3, "The ring"; built 2026-12-06/07).

For partial q of a struck key i and partial p of a key j within TOL_HZ of it (partial numbers up to NMAX, the fit's
frequencies), j's partial p starts at the strike with the amplitude g x Z_q x free_j, where Z_q = sum over q's modes of
the strike's solved amplitudes (the partial's value at the onset), free_j how far j's dampers are up at the onset, and
g one complex number per entry (i, q, j, p), from zero. j's partial is its modes in the scaffold's pattern (the
principal pattern of j's partial at velocity 64, scaled to sum 1), at j's own frequencies and decays, with j's dampers
and pedal: a note of key j at the onset, released when j's key is released (at once if j is not held), so that
stage2_ctx.CtxStrikes damps it as it damps j's own notes. These are not unknowns of the solve: the struck strike's
columns carry the partner's partial (P.st.synth and P.st.analyse are wrapped per window).

Free: j held down (1), latched by the sostenuto (1), else the sustain pedal's grade at j's register under rung G's law
(1 - the damper factor of CtxStrikes: sigmoid((c - c0) / w)). Under FREE_MIN the partner is left out (decision: a
damper down rings nothing; 0.05 keeps the half pedal).

Left out (decisions): the ring of a strike before the window (its continuation carries none, as the halo); partials
above NMAX; anything not linear in the struck partial.

The estimator (spec: "the partner partial's weighted correlation with what the model leaves, over its weighted energy,
with a ridge toward zero and half steps"): per window, per entry e present, two columns C1 = A(ring of e at g = 1),
C2 = A(ring of e at g = i) through the path, gains and transform; running sums over windows
    b_e += [<C1, W R>, <C2, W R>] + G_e [Re g_e, Im g_e]     (R the residual with the ring at the current g: the sum is
    G_e += [[<C1,W C1>, <C1,W C2>], [., <C2,W C2>]]           the correlation with what is left without e's own ring)
and at a refresh g_e <- g_e + 1/2 ((G_e + I / SIGMA_G^2)^-1 b_e - g_e). Cross terms between entries and with the
strike's own columns are left out (the spec's estimator; the collinearity is the risk the spec names).
"""
import math

import numpy as np
import torch

from . import stage2 as st2, stage2_ctx as sc, stage2_seg as sg

SR, NM, BLK = st2.SR, st2.NM, st2.BLK
F64, C128 = torch.float64, torch.complex128
TOL_HZ = 1.0          # the spec (N3): the wide end of a string mode's width
NMAX = 8              # the spec (N3): both partial numbers up to 8
FREE_MIN = 0.05       # decision
SIGMA_G = 0.1         # decision: the prior sd of |g| (-20 dB re the struck partial; the cited ring is 25-40 dB under)
VEL_PAT = 64          # decision: the partner's pattern at one velocity
G_CAP = 0.3           # decision, 2026-12-07 (the pass's first piece: |g| median -22 dB, 90 % -11 dB, max +6 dB after
                      # six refreshes): |g| held at 0.3 (-10 dB): the solve's fixed point is exact to first order in g,
                      # and the cited ring stands 25-40 dB under the struck partial


def cap(g):
    m = np.abs(g)
    return np.where(m > G_CAP, g * (G_CAP / np.maximum(m, 1e-300)), g)


# ---------------------------------------------------------------- the partner table

class PartnerTable:
    """The entries (i, kc_q, j, kc_p): ordered key pairs with partials within TOL_HZ, partial numbers <= NMAX, under
    theta's frequencies at pitch 0 (the fit's)."""

    def __init__(self, th, tol_hz=TOL_HZ, nmax=NMAX):
        p0 = getattr(th, "pitch", None)
        th.pitch = torch.zeros((), dtype=F64, device=th.dev)
        with torch.no_grad():
            lam = th.lam()
        th.pitch = p0
        part = {}
        for k in th.keys:
            f = (lam[k].imag * SR / (2 * math.pi)).cpu().numpy()
            mk = th.mode_kc[k].cpu().numpy()
            n2 = th.mode_n2[k].cpu().numpy()
            for c in np.unique(mk):
                n = float(np.sqrt(n2[mk == c][0]))
                if n <= nmax + 0.5:
                    part.setdefault(k, []).append((int(c), float(f[mk == c].mean()), int(round(n))))
        E = []
        keys = sorted(part)
        for i in keys:
            for j in keys:
                if j == i:
                    continue
                for (cq, fq, nq) in part[i]:
                    for (cp, fp, np_) in part[j]:
                        if abs(fq - fp) <= tol_hz:
                            E.append((i, cq, j, cp, fq, fp, nq, np_))
        E = np.array(E, float) if E else np.zeros((0, 8))
        self.i, self.q, self.j, self.p = (E[:, c].astype(int) for c in range(4))
        self.fq, self.fp, self.nq, self.np = E[:, 4], E[:, 5], E[:, 6].astype(int), E[:, 7].astype(int)
        self.n = len(E)
        self.by_ij = {}
        for e in range(self.n):
            self.by_ij.setdefault((int(self.i[e]), int(self.j[e])), []).append(e)
        self.partners = {}
        for (i, j) in self.by_ij:
            self.partners.setdefault(i, []).append(j)

    def summary(self):
        pairs = len(self.by_ij)
        per_key = np.array([sum(len(self.by_ij[(i, j)]) for j in self.partners[i]) for i in self.partners]) if self.partners else np.zeros(1)
        return (f"{self.n} entries (complex numbers) in {pairs} ordered key pairs; partner partials per struck key: median "
                f"{np.median(per_key):.0f} (quartiles {np.quantile(per_key, 0.25):.0f}-{np.quantile(per_key, 0.75):.0f}), "
                f"{len(self.partners)} keys with partners")


# ---------------------------------------------------------------- a key's free state at a time (from the MIDI)

class FreeState:
    """Per piece: is key j's damper up at time t (s), and when does its key come up (the fake note's release)."""

    def __init__(self, src, th):
        n = np.asarray(src.notes, float)
        self.n = n
        z = src.z
        self.sus_t = np.asarray(z.get("sustain_t", np.zeros(0)), float)
        self.sus_v = np.asarray(z.get("sustain_v", np.zeros(0)), float)
        sos_t = np.asarray(z.get("sostenuto_t", np.zeros(0)), float)
        sos_v = np.asarray(z.get("sostenuto_v", np.zeros(0)), float)
        self.latch = sc.sostenuto_latch(n, sos_t, sos_v) if len(n) else []
        self.by_key = {}
        for x in range(len(n)):
            self.by_key.setdefault(int(n[x, 0]), []).append(x)
        self.c0 = th.damp_c0.detach().cpu().numpy()
        self.w = torch.exp(th.damp_logw).detach().cpu().numpy()

    def pedal(self, t):
        return sc.step_value(self.sus_t, self.sus_v, np.atleast_1d(t))[0]

    def at(self, j, t):
        """(free in [0, 1], release time s): held -> 1 and the note's offset (the latch's end if later); latched -> 1
        and the latch's end; else the pedal's grade and t (released at once: the pedal then holds it as CtxStrikes
        does for a released note)."""
        free, rel = 0.0, t
        for x in self.by_key.get(int(j), []):
            on, off = self.n[x, 1], self.n[x, 2]
            if on <= t < off:
                free, rel = 1.0, max(rel, off)
            for (a, b) in (self.latch[x] if self.latch else []):
                if a <= t < b and on <= a:
                    free, rel = 1.0, max(rel, min(b, 1e9))
        if free < 1.0:
            r = st2.reg_of(int(j))
            c = self.pedal(t)
            free = float(1.0 / (1.0 + math.exp(-(c - self.c0[r]) / self.w[r])))
        return free, rel


# ---------------------------------------------------------------- the ring of one window

_u_cache = {}


def _principal(D, s):
    """u [K] for strike s's (key, velocity), the design's order: per cluster sqrt(w1) e1 of the scaffold's covariance
    2 Q_c^-1 (as stage2_sig.principal, copied here: importing stage2_sig patches theta and the probes)."""
    k, v = int(D.key[s]), int(D.vel[s])
    if (k, v) not in _u_cache:
        Q = np.asarray(D.pinv2_orig(s))
        cl = np.asarray(D.kd[k]["cluster"])
        u = np.zeros(len(cl), complex)
        for c in np.unique(cl):
            ix = np.nonzero(cl == c)[0]
            Pc = 2.0 * np.linalg.inv(Q[np.ix_(ix, ix)])
            w, V = np.linalg.eigh((Pc + Pc.conj().T) / 2)
            e = V[:, -1]
            e = e * np.exp(-1j * np.angle(e.sum() if abs(e.sum()) > 1e-9 else e[np.argmax(np.abs(e))]))
            u[ix] = np.sqrt(max(float(w[-1]), 1e-300)) * e
        _u_cache[(k, v)] = u
    return _u_cache[(k, v)]


_pat_cache = {}


def _pattern(j, cp, th, models):
    """The partner's partial cp (theta's kc index) of key j in the scaffold's pattern: (its modes' positions in j's design
    order, [n] complex summing to 1), from a one-note design of j at VEL_PAT."""
    if (j, cp) not in _pat_cache:
        Dj = sg.DesignLite(4 * BLK, np.array([[j, 0.0, 0.05, VEL_PAT]], float), np.array([0.05]), models, {}, 1e-6, attack=False)
        u = _principal(Dj, 0)
        mk = th.mode_kc[j].cpu().numpy()
        ix = np.nonzero(mk == cp)[0]
        s_ = u[ix].sum()
        _pat_cache[(j, cp)] = (ix, u[ix] / s_ if abs(s_) > 1e-12 else np.full(len(ix), 1.0 / len(ix)))
    return _pat_cache[(j, cp)]


class _Sub:
    """A key's model reduced to some of its modes (the design's order kept): what grown_ctx.Design reads."""

    def __init__(self, m, sub):
        o = np.argsort(m.rate, kind="stable")
        self.rate, self.f, self.cluster = m.rate[o][sub].copy(), m.f[o][sub].copy(), m.cluster[o][sub].copy()
        self.K = len(sub)


_sub_cache = {}


def _sub_models(table, th, models):
    """Per partner key j: the modes of its partials that are some entry's p (design order positions), and the reduced
    model (the partner notes carry only those modes: decision, they are all the ring reads)."""
    if "m" not in _sub_cache:
        sub, red = {}, {}
        for j in set(int(x) for x in table.j):
            cps = sorted(set(int(table.p[e]) for e in range(table.n) if int(table.j[e]) == j))
            ix = np.sort(np.concatenate([_pattern(j, cp, th, models)[0] for cp in cps]))
            sub[j] = ix
            red[j] = _Sub(models[j], ix)
        _sub_cache["m"] = (sub, red)
    return _sub_cache["m"]


class Ring:
    """The ring's operator in one window: b = M a (the partner modes' amplitudes), x = st_r.synth(b)."""

    def __init__(self, W, th, table, g, models, dev, free_state, dt=torch.float32):
        src, D = W["src"], W["D"]
        self.dev, self.table, self.g = dev, table, g
        s0 = W["w0"] / SR
        T = D.T
        fake, info = [], []
        kc_of = {k: th.mode_kc[k].cpu().numpy() for k in set(D.key.tolist())}
        for s in range(D.S):
            if W["cont"][s]:
                continue
            i = int(D.key[s])
            js = table.partners.get(i)
            if not js:
                continue
            t_on = float(D.t_on[s])                                   # window-relative s
            for j in js:
                fr, rel = free_state.at(j, t_on + s0)
                if fr < FREE_MIN:
                    continue
                fake.append((j, t_on, max(rel - s0, t_on + 1.0 / SR), VEL_PAT))
                info.append((s, j, fr))
        self.n_fake = len(fake)
        self.active = self.n_fake > 0
        self.on = True
        if not self.active:
            return
        notes_f = np.array(fake, float)
        zw = sg.shift_z(src.z, s0)
        ctl = sc.Ctl(zw)
        self.sub, red = _sub_models(table, th, models)
        D_r = sg.DesignLite(T, notes_f, notes_f[:, 2].copy(), red, {}, 1e-6, attack=False)
        assert D_r.S == len(fake)
        damp = {k: float(torch.exp(th.log_damp[th.kidx[k]])) for k in D_r.kd}
        self.st = sc.CtxStrikes(D_r, notes_f, ctl, dev, dt, damp=damp, c0=th.damp_c0.detach().cpu().numpy(),
                                w=torch.exp(th.damp_logw).detach().cpu().numpy(), delay=th.damp_delay.detach().cpu().numpy())
        self.D_r = D_r
        rows, cols, base, pair = [], [], [], []
        for f in range(D_r.S):
            x = int(D_r.note_idx[f])
            s, j, fr = info[x]
            i = int(D.key[s])
            ents = table.by_ij[(i, j)]
            pos = {int(v): u for u, v in enumerate(self.sub[j])}
            for e in ents:
                iq = np.nonzero(kc_of[i] == table.q[e])[0]
                ixf, c = _pattern(j, int(table.p[e]), th, models)
                ixp = np.array([pos[int(v)] for v in ixf])
                for m in iq:
                    rows.append(D_r.off[f] + ixp)
                    cols.append(np.full(len(ixp), D.off[s] + m))
                    base.append(fr * c)
                    pair.append(np.full(len(ixp), e))
        T_ = lambda v, d=torch.int64: torch.as_tensor(np.concatenate(v), dtype=d, device=dev)
        self.rows, self.cols, self.pair = T_(rows), T_(cols), T_(pair)
        self.base = T_(base, C128)
        self.N, self.Nr = D.N, D_r.N
        self.cdtype = self.st.cdtype
        self.pairs = torch.unique(self.pair)

    def apply_theta(self, th):
        """theta's lam, dampers and pedal factor on the partner notes, restricted to their modes (as
        CtxTheta.apply_strikes)."""
        if not self.active:
            return
        lam = th.lam()
        keys = self.st.keys
        ix = {k: torch.as_tensor(self.sub[k], device=self.dev) for k in keys}
        damp = {k: torch.exp(th.log_damp[th.kidx[k]]) for k in keys}
        phi_m = {k: torch.exp(th.log_phi[th.mode_kc[k][ix[k]]]) for k in keys}
        psi_m = ({k: torch.exp(th.log_psi[th.mode_kc[k][ix[k]]]) for k in keys} if getattr(th, "use_psi", False) else None)
        self.st.set_params({k: lam[k][ix[k]] for k in keys}, damp, th.damp_c0, torch.exp(th.damp_logw), th.damp_delay,
                           th.damp_level, phi_m, psi_m)

    def coef(self, g=None):
        g = self.g if g is None else g
        return (self.base * g[self.pair]).to(self.cdtype)

    def b_of(self, a, coef):
        return torch.zeros(self.Nr, dtype=self.cdtype, device=self.dev).index_add_(0, self.rows, coef * a[self.cols].to(self.cdtype))

    def synth(self, a):
        return self.st.synth(self.b_of(a, self.coef()))

    def analyse(self, gx):
        pb = self.st.analyse(gx)
        return torch.zeros(self.N, dtype=self.cdtype, device=self.dev).index_add_(0, self.cols, torch.conj(self.coef()) * pb[self.rows])


def attach(W, ring, th):
    """Wrap the window's strike operator (synth, analyse) and apply with the ring (instance attributes). ring.on
    switches it: off inside the solves (scripts/night1.py solves to a fixed point instead), on for everything read
    from the solved model (what it leaves, bits, the estimator)."""
    P = W["P"]
    W["ring"] = ring
    if ring is None or not ring.active:
        return
    st = P.st
    syn0, ana0 = st.synth, st.analyse
    N = P.D.N

    def synth(a, keep_level=False):
        y = syn0(a, keep_level=keep_level)
        return y + ring.synth(a[:N]).to(y.dtype) if ring.on else y

    def analyse(g):
        return ana0(g) + ring.analyse(g) if ring.on else ana0(g)
    st.synth, st.analyse = synth, analyse
    ap0 = P.apply

    def apply(theta, var=None):
        ap0(theta, var)
        ring.apply_theta(theta)
    P.apply = apply
    ring.apply_theta(th)


# ---------------------------------------------------------------- the estimator

def _fwd_batch(P, X):
    """X [B, NREG, T] register signals -> [B, 2, F, NM] coefficients (gains, path, transform), as P.A without the strikes."""
    path = P.path
    T, nf, lc = path.T, path.nf, path.lc
    out = torch.zeros(X.shape[0], path.h.shape[0], T + nf, dtype=X.dtype, device=X.device)
    for c0 in range(0, T, lc):
        Xf = torch.fft.rfft(X[:, :, c0:c0 + lc], nf)
        out[:, :, c0:c0 + nf] += torch.fft.irfft(torch.einsum("crf,brf->bcf", path.Hf, Xf), nf)
    y = out[:, :, :T]
    y = torch.cat([y, torch.zeros(y.shape[:-1] + (P.Tp - T,), dtype=y.dtype, device=y.device)], -1)
    return P.gain[None, :, None, None] * P.mdct.fwd(y)


def ring_coefs(P, ring, a):
    """The ring's coefficients A_ring(a) [2, F, N] (gains, path, transform)."""
    with torch.no_grad():
        return _fwd_batch(P, ring.synth(a[:P.D.N])[None])[0]


class RingAcc:
    """The running sums over windows (CPU, float64) and the refresh."""

    SEP_HZ = 100.0    # entries pushed through the path together when their frequencies are this far apart (decision)
    HALF = 4          # bins either side of an entry's frequency that hold its energy (decision)

    def __init__(self, n, exact=False):
        self.b = np.zeros((n, 2))
        self.G = np.zeros((n, 2, 2))
        self.nwin = np.zeros(n, np.int64)
        self.exact = exact

    def _energy(self, P, ab, ring, pairs):
        """Per entry its column's weighted energy <C1, W C1>: entries whose partner partials are SEP_HZ apart are pushed
        through the path and gains together (g = 1), and each entry's energy is read on the HALF bins either side of
        its partner partial's frequency. The quadrature column (g = i) has the same energy and no cross term to within
        0.1 % and 1.5 % (median, the exact Gram on two windows, scratch/night1/gram_cal_log.txt). The exact Gram
        (exact=True) pushes each entry alone, twice: 100-150 s a dense window."""
        from . import stage2_rows as rw
        tab = ring.table
        f = tab.fp[pairs]
        o = np.argsort(f)
        groups = []                                                      # greedy: each entry to the first group it fits
        last = []
        for x in o:
            for gi, lf in enumerate(last):
                if f[x] - lf >= self.SEP_HZ:
                    groups[gi].append(x); last[gi] = f[x]
                    break
            else:
                groups.append([x]); last.append(f[x])
        out = np.zeros(len(pairs))
        binw = SR / (2 * NM)
        for grp in groups:
            m = torch.zeros(ring.pair.shape[0], dtype=torch.bool, device=P.dev)
            for x in grp:
                m |= ring.pair == int(pairs[x])
            b1 = torch.zeros(ring.Nr, dtype=ring.cdtype, device=P.dev).index_add_(
                0, ring.rows[m], (ring.base[m].to(ring.cdtype) * ab[ring.cols[m]]))
            C = _fwd_batch(P, ring.st.synth(b1)[None])[0]                # [2, F, N]: through the path and gains
            E = (C * P.weight(C)).sum(0).to(F64)                         # [F, N]
            for x in grp:
                b0 = int(f[x] / binw)
                bs = slice(max(b0 - self.HALF, 0), min(b0 + self.HALF + 1, NM))
                out[x] = float(E[:, bs].sum())
            del C, E
        return out

    def add(self, P, a, ring, th, var, batch=16):
        if ring is None or not ring.active:
            return 0
        with torch.no_grad():
            sg.apply(P, th, var)
            P._add_extra = True
            try:
                R = (P.Y0 - P.A(a))
            finally:
                P._add_extra = False
            WR = P.weight(R)
            gx = P.path.adj(P.mdct.inv(WR * P.gain[:, None, None])[:, :P.T])
            pb = ring.st.analyse(gx.to(P.dtype))
            ab = a[:P.D.N].to(ring.cdtype)
            ce = (ring.base.to(ring.cdtype) * ab[ring.cols] * torch.conj(pb[ring.rows])).to(C128)
            c = torch.zeros(ring.table.n, dtype=C128, device=P.dev).index_add_(0, ring.pair, ce)
            pairs = ring.pairs.cpu().numpy()
            gnow = ring.g.cpu().numpy()
            if not self.exact:
                e_ = self._energy(P, ab, ring, pairs)
                cc = c[torch.as_tensor(pairs, device=P.dev)].cpu().numpy()
                for x, e in enumerate(pairs):
                    G = e_[x] * np.eye(2)
                    ge = np.array([gnow[e].real, gnow[e].imag])
                    self.b[e] += np.array([cc[x].real, -cc[x].imag]) + G @ ge
                    self.G[e] += G
                    self.nwin[e] += 1
                return len(pairs)
            for b0 in range(0, len(pairs), batch):
                pe = pairs[b0:b0 + batch]
                X = []
                for e in pe:
                    m = ring.pair == int(e)
                    b1 = torch.zeros(ring.Nr, dtype=ring.cdtype, device=P.dev).index_add_(
                        0, ring.rows[m], (ring.base[m].to(ring.cdtype) * ab[ring.cols[m]]))
                    X.append(ring.st.synth(b1))
                    X.append(ring.st.synth(1j * b1))
                C = _fwd_batch(P, torch.stack(X))                      # [2B, 2, F, NM]
                WC = torch.stack([P.weight(C[x]) for x in range(C.shape[0])])
                for x, e in enumerate(pe):
                    C1, C2 = C[2 * x].to(F64), C[2 * x + 1].to(F64)
                    W1, W2 = WC[2 * x].to(F64), WC[2 * x + 1].to(F64)
                    G = np.array([[float((C1 * W1).sum()), float((C1 * W2).sum())], [float((C2 * W1).sum()), float((C2 * W2).sum())]])
                    G = 0.5 * (G + G.T)
                    ge = np.array([gnow[e].real, gnow[e].imag])
                    ce_ = complex(c[int(e)].cpu())
                    self.b[e] += np.array([ce_.real, -ce_.imag]) + G @ ge
                    self.G[e] += G
                    self.nwin[e] += 1
        return len(pairs)

    def target(self):
        ridge = 1.0 / SIGMA_G ** 2
        A = self.G + ridge * np.eye(2)[None]
        x = np.linalg.solve(A, self.b[..., None])[..., 0]
        return x[:, 0] + 1j * x[:, 1]

    def refresh(self, g, half=0.5):
        """g (device, complex128) moved half way to the target; returns the move's size (median and max |dg|, over the
        entries seen) and the new values (numpy)."""
        seen = self.nwin > 0
        gt = self.target()
        g0 = g.cpu().numpy()
        g1 = np.where(seen, g0 + half * (gt - g0), g0)
        g1 = cap(g1)
        g.copy_(torch.as_tensor(g1, dtype=C128, device=g.device))
        d = np.abs(g1 - g0)[seen]
        return (float(np.median(d)) if len(d) else 0.0, float(d.max()) if len(d) else 0.0), g1

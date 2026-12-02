"""The modal piano fitted from music (docs/grown_synth.md 15): every strike's mode amplitudes from a whole piece.

The model of a piece (left channel) is the sum of its strikes' modes plus white noise:

    y(t) = sum_s sum_j Re(a_sj phi_sj(t)) + n(t),   n(t) ~ N(0, sigma_t^2),

with phi_sj(t) = exp(lam_j tau) for tau = t - t_s in [0, tau_e) and exp(lam_j tau - delta (tau - e_s)) from the
note's end on (tau_e = ceil(e_s), e_s the end in samples after the onset, delta the damper's rate per sample), as
``grown_fit.modal_render`` has it. lam_j = (-rate_j + 2 pi i f_j) / SR from the key's grown bank. A column is cut once
it has fallen 80 dB, at the end of that 1024-sample block (counted from the onset, or from tau_e after the note's
end), and at the piece's end. A key struck again while it sounds gets new columns; the two add.

sigma_t^2 = R (1 + the attack profiles of every strike sounding at t) (``KeyModel.attack``); the weight 1 / sigma_t^2
is 0 in the held-out stretches. The prior on a strike's amplitudes is complex Gaussian per partial (cluster), the
bank's ``cx_for(vel)``, or a flat ridge. The fit is the posterior mean, the minimum of

    J(a) = 1/2 sum_t w_t (y_t - m_t(a))^2 + sum_{s, c} a_sc^H P_sc^-1 a_sc,

solved exactly in the time domain: conjugate gradients on the normal equations in the real inner product
Re(u^H v), the synthesis and the analysis done block-wise with BLAS (a mode is geometric within a block, so a block
of every strike is one matrix product with the key's 1024 x K basis), preconditioned per strike by its own Gram matrix
in closed form (geometric sums) plus the prior.

``separability`` (step A): per strike and partial, the share of the partial's own columns that the other columns in
its band cannot reproduce (the trace of the Schur complement of its block over the trace of the block).
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import grown

SR = grown.SR
BLK = 1024
CUT = float(np.log(1e4))          # a column is cut once it has fallen this much (80 dB)
BIG = 1 << 40                     # tau_e of a note that is never damped
ATTACK_EDGES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512], dtype=np.float64)


# ---- the columns ----

def phi_at(lam, te, er, dl, tau):
    """A column's value at tau samples after its onset (no cut): exp(lam tau), times exp(-dl (tau - er)) from te on."""
    tau = np.asarray(tau, dtype=np.float64)
    x = lam * tau
    return np.exp(np.where(tau >= te, x - dl * (tau - er), x))


def column_lengths(rate, te, er, dl, room):
    """Per mode, the column's length in samples: cut once it has fallen CUT nepers, at the end of that block (blocks
    counted from the onset before te, from te after it), at most ``room`` (the samples left in the piece)."""
    r = rate / SR
    raw1 = np.ceil(CUT / r)
    L1 = np.minimum(np.ceil(raw1 / BLK) * BLK, te)
    left = CUT - r * te                                                 # what is still to fall at te
    raw2 = np.ceil(np.maximum(left, 0.0) / (r + dl))
    L2 = te + np.ceil(raw2 / BLK) * BLK
    L = np.where(raw1 <= te, L1, L2)
    return np.minimum(L, room).astype(np.int64)


def _geo(mu, n):
    """sum_{u=0}^{n-1} exp(mu u), elementwise (mu complex, n >= 0)."""
    n = np.asarray(n, dtype=np.float64)
    small = np.abs(mu) < 1e-12
    mus = np.where(small, 1e-3, mu)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.where(small, n + 0.5 * mu * n * (n - 1), np.expm1(n * mus) / np.expm1(mus))


def pair_gram(A, B, holes=()):
    """G[i, k] = sum_t conj(phi_i(t)) phi_k(t) over absolute samples t, minus the same over each hole [ha, hb), for
    columns given as dicts of arrays: o (onset sample), te, er, dl, L, lam. Closed form: up to three geometric pieces
    per pair (split at the two notes' ends)."""
    def one(lo, hi):
        oa, ob = A["o"][:, None], B["o"][None, :]
        P0 = np.maximum(np.maximum(oa, ob), lo)
        P3 = np.minimum(np.minimum(oa + A["L"][:, None], ob + B["L"][None, :]), hi)
        P3 = np.maximum(P3, P0)
        ba = np.clip(oa + A["te"][:, None], P0, P3)
        bb = np.clip(ob + B["te"][None, :], P0, P3)
        p1, p2 = np.minimum(ba, bb), np.maximum(ba, bb)
        G = np.zeros(P0.shape, complex)
        for s0, s1 in ((P0, p1), (p1, p2), (p2, P3)):
            n = s1 - s0
            if not np.any(n > 0):
                continue
            ta, tb = s0 - oa, s0 - ob
            ea = A["lam"][:, None] - np.where(ta >= A["te"][:, None], A["dl"][:, None], 0.0)
            eb = B["lam"][None, :] - np.where(tb >= B["te"][None, :], B["dl"][None, :], 0.0)
            v = np.conj(phi_at(A["lam"][:, None], A["te"][:, None], A["er"][:, None], A["dl"][:, None], ta)) * \
                phi_at(B["lam"][None, :], B["te"][None, :], B["er"][None, :], B["dl"][None, :], tb)
            G += np.where(n > 0, v * _geo(np.conj(ea) + eb, np.maximum(n, 0)), 0.0)
        return G
    G = one(-BIG, BIG)
    for ha, hb in holes:
        G -= one(ha, hb)
    return G


# ---- a piece ----

class Design:
    """The columns of one piece. notes [N, 4] (key, onset s, offset s, velocity) and ends [N] (when each note stops
    sounding, the pedal included; ``pianonn.bench.effective_ends``) in seconds from the audio's first sample; models
    {key: grown_fit.KeyModel}; damp {key: the damper's added rate, 1/s}; R: the floor's variance; held: [(a, b)]
    seconds with no weight (strikes with their onset inside are nuisance: fitted, never sources); soft [N]: the soft
    pedal at each note-on (0..1); attack: add the strikes' attack profiles to the noise; prior: "bank" or "ridge";
    ridge: the flat prior's variance per mode (|a|^2). Notes on keys without a bank are left out (``skipped``)."""

    def __init__(self, T, notes, ends, models, damp, R, held=(), soft=None, attack=True, prior="bank", ridge=1.0,
                 f_scale=None, ngroup=1):
        self.T, self.R, self.prior, self.ridge, self.ngroup = int(T), float(R), prior, float(ridge), int(ngroup)
        notes = np.asarray(notes, dtype=np.float64)
        keep = np.array([int(k) in models for k in notes[:, 0]], bool)
        self.skipped = int((~keep).sum())
        idx = np.nonzero(keep)[0]
        self.note_idx = idx
        self.key = notes[idx, 0].astype(int)
        self.vel = notes[idx, 3].astype(int)
        self.on = np.round(notes[idx, 1] * SR).astype(np.int64)
        self.t_on = notes[idx, 1].copy()
        self.soft = np.zeros(len(idx)) if soft is None else np.asarray(soft, dtype=np.float64)[idx]
        self.holes = [(int(round(a * SR)), int(round(b * SR))) for a, b in held]
        self.nuis = np.array([any(a <= o < b for a, b in self.holes) for o in self.on], bool)
        self.S = len(idx)
        # the keys' modes, sorted by decay rate (slowest first: every strike's column lengths then fall with the index)
        self.models = models
        self.kd = {}
        for k in sorted(set(self.key.tolist())):
            m = models[k]
            order = np.argsort(m.rate, kind="stable")
            s = 1.0 if f_scale is None else float(f_scale.get(k, 1.0))
            lam = (-m.rate[order] + 2j * np.pi * m.f[order] * s) / SR
            dl = float(damp.get(k, 0.0)) / SR
            ar = np.arange(BLK)
            self.kd[k] = {"order": order, "inv": np.argsort(order), "lam": lam, "rate": m.rate[order], "f": m.f[order] * s,
                          "cluster": m.cluster[order], "dl": dl, "K": m.K,
                          "E1": np.exp(np.outer(ar, lam)), "E2": np.exp(np.outer(ar, lam - dl))}
        self.K = np.array([self.kd[k]["K"] for k in self.key], dtype=np.int64)
        self.off = np.concatenate([[0], np.cumsum(self.K)])
        self.N = int(self.off[-1])
        # each strike's end, the pieces and the column lengths
        e_rel = np.asarray(ends, dtype=np.float64)[idx] * SR - self.on
        self.er = np.zeros(self.S)
        self.te = np.zeros(self.S, np.int64)
        self.L = np.zeros(self.N, np.int64)
        self.n1 = np.zeros(self.S, np.int64)
        self.n2 = np.zeros(self.S, np.int64)
        for s in range(self.S):
            d = self.kd[self.key[s]]
            room = max(self.T - int(self.on[s]), 0)
            if d["dl"] > 0 and np.isfinite(e_rel[s]):
                self.er[s] = max(e_rel[s], 0.0)
                self.te[s] = int(np.ceil(self.er[s]))
            else:
                self.er[s], self.te[s] = float(BIG), BIG
            L = column_lengths(d["rate"], self.te[s], self.er[s], d["dl"], room)
            self.L[self.off[s]:self.off[s + 1]] = L
            Lm = int(L.max()) if len(L) else 0
            self.n1[s] = min(int(self.te[s]), Lm)
            self.n2[s] = max(Lm - int(self.te[s]), 0)
        self._build_batches()
        # the weights
        w = np.ones(self.T)
        if attack:
            for s in range(self.S):
                m = models[self.key[s]]
                prof = m.attack_for(int(self.vel[s])) if m.attack is not None else None
                if prof is None:
                    continue
                a0 = int(self.on[s]) - int(round(1e-3 * SR))
                for i in range(len(prof)):
                    lo = max(a0 + int(round(ATTACK_EDGES[i] * 1e-3 * SR)), 0)
                    hi = min(a0 + int(round(ATTACK_EDGES[i + 1] * 1e-3 * SR)), self.T)
                    if hi > lo:
                        w[lo:hi] += prof[i]
        self.w = 1.0 / (self.R * w)
        for a, b in self.holes:
            self.w[max(a, 0):min(b, self.T)] = 0.0
        self._pc = None
        self._pinv = {}

    def _build_batches(self, ngroup=None):
        """The operator's layout. Per key and piece (before / after the note's end): the strikes' blocks on one grid
        (the rows), and per group of the key's modes (contiguous in decay rate) the rows where any of its modes still
        sounds, with the columns' values at the rows' starts (F, zero where a column has ended) and the basis E."""
        ngroup = self.ngroup if ngroup is None else ngroup
        self.batches = []
        for k, d in self.kd.items():
            sk = np.nonzero(self.key == k)[0]
            K = d["K"]
            bounds = np.unique(np.linspace(0, K, min(ngroup, K) + 1).astype(int))
            for piece in (0, 1):
                start = np.zeros(len(sk), np.int64) if piece == 0 else self.te[sk].astype(np.int64)
                n = (self.n1 if piece == 0 else self.n2)[sk].astype(np.int64)
                live = n > 0
                sk_, start, n = sk[live], start[live], n[live]
                if not len(sk_):
                    continue
                nb = -(-n // BLK)
                roff = np.concatenate([[0], np.cumsum(nb)])
                rstrike = np.repeat(np.arange(len(sk_)), nb)
                rb = np.arange(roff[-1]) - roff[:-1][rstrike]
                rtau = start[rstrike] + rb * BLK
                E = d["E1"] if piece == 0 else d["E2"]
                groups = []
                for j0, j1 in zip(bounds[:-1], bounds[1:]):
                    Lg = np.stack([self.L[self.off[x] + j0:self.off[x] + j1] for x in sk_])      # [ns, Kg]
                    nbg = np.clip(-(-(Lg.max(1) - start) // BLK), 0, nb)
                    has = nbg > 0
                    if not has.any():
                        continue
                    rows = np.concatenate([roff[i] + np.arange(nbg[i]) for i in np.nonzero(has)[0]])
                    gi = np.cumsum(has) - 1                                                   # strike -> index among those with rows
                    rs = gi[rstrike[rows]]
                    st = np.concatenate([[0], np.cumsum(nbg[has])[:-1]])
                    tau = rtau[rows]
                    x = sk_[rstrike[rows]]
                    F = phi_at(d["lam"][j0:j1][None, :], self.te[x][:, None], self.er[x][:, None], d["dl"],
                               tau[:, None].astype(np.float64))
                    F = np.where(Lg[rstrike[rows]] > tau[:, None], F, 0.0)
                    cols = self.off[sk_[has]][:, None] + np.arange(j0, j1)[None, :]
                    Eg = E[:, j0:j1]
                    groups.append({"rows": rows, "all": len(rows) == roff[-1], "rs": rs, "starts": st, "F": F, "cols": cols,
                                   "Er": np.ascontiguousarray(np.vstack([Eg.T.real, Eg.T.imag])),          # [2 Kg, BLK]
                                   "Ea": np.ascontiguousarray(np.hstack([Eg.real, -Eg.imag]))})           # [BLK, 2 Kg]
                pos = self.on[sk_] + start
                self.batches.append({"nrows": int(roff[-1]), "roff": roff[:-1] * BLK, "pos": pos, "n": n, "groups": groups})

    # -- helpers --
    def cols(self, s, sel=None):
        """Strike s's columns (sorted order) as pair_gram wants them; sel: a subset of its modes."""
        d = self.kd[self.key[s]]
        sel = np.arange(self.K[s]) if sel is None else np.asarray(sel)
        n = len(sel)
        return {"o": np.full(n, int(self.on[s]), np.int64), "te": np.full(n, int(self.te[s]), np.int64),
                "er": np.full(n, float(self.er[s])), "dl": np.full(n, d["dl"]), "L": self.L[self.off[s]:self.off[s + 1]][sel],
                "lam": d["lam"][sel]}

    def to_bank(self, a):
        """[N] complex in the design's order -> list per strike of [K] in the bank's mode order."""
        return [a[self.off[s]:self.off[s + 1]][self.kd[self.key[s]]["inv"]] for s in range(self.S)]

    def from_bank(self, A):
        a = np.zeros(self.N, complex)
        for s in range(self.S):
            a[self.off[s]:self.off[s + 1]] = np.asarray(A[s])[self.kd[self.key[s]]["order"]]
        return a

    # -- the operator --
    def synth(self, a, out=None):
        """m(t) = sum over strikes and modes of Re(a_sj phi_sj(t)); a in the design's order."""
        y = np.zeros(self.T) if out is None else out
        for bt in self.batches:
            Y = None
            for g in bt["groups"]:
                C = g["F"] * a[g["cols"]][g["rs"]]
                part = np.hstack([C.real, -C.imag]) @ g["Er"]                  # Re(C E^T) as one real product
                if g["all"] and Y is None:
                    Y = part
                else:
                    if Y is None:
                        Y = np.zeros((bt["nrows"], BLK))
                    Y[g["rows"]] += part
            Y = Y.ravel()
            for r0, p0, n in zip(bt["roff"], bt["pos"], bt["n"]):
                y[p0:p0 + n] += Y[r0:r0 + n]
        return y

    def analyse(self, g):
        """p_sj = sum_t g_t conj(phi_sj(t)); [N] complex."""
        p = np.zeros(self.N, complex)
        for bt in self.batches:
            Gb = np.zeros(bt["nrows"] * BLK)
            for r0, p0, n in zip(bt["roff"], bt["pos"], bt["n"]):
                Gb[r0:r0 + n] = g[p0:p0 + n]
            Gb = Gb.reshape(bt["nrows"], BLK)
            for gr in bt["groups"]:
                Q2 = (Gb if gr["all"] else Gb[gr["rows"]]) @ gr["Ea"]              # G conj(E) as one real product
                kg = Q2.shape[1] // 2
                Q = Q2[:, :kg] + 1j * Q2[:, kg:]
                p[gr["cols"]] += np.add.reduceat(np.conj(gr["F"]) * Q, gr["starts"], axis=0)
        return p

    def pinv2(self, s):
        """2 P_s^-1 (K x K, the design's order) for strike s."""
        k, v = int(self.key[s]), int(self.vel[s])
        if self.prior == "ridge":
            return None
        if (k, v) not in self._pinv:
            d = self.kd[k]
            cx = self.models[k].cx_for(v)
            M = np.zeros((d["K"], d["K"]), complex)
            for c, C in cx.items():
                i = np.nonzero(d["cluster"] == c)[0]
                o = np.argsort(d["order"][i])               # the cluster's modes in the bank's order, as C0 holds them
                ib = i[o]
                w, V = np.linalg.eigh((C + C.conj().T) / 2)
                w = np.maximum(w, max(float(w.max()), 1e-300) * 1e-6)   # eigenvalues floored at -60 dB of the largest
                M[np.ix_(ib, ib)] = 2.0 * (V / w) @ V.conj().T
            self._pinv[(k, v)] = M
        return self._pinv[(k, v)]

    def _bykey(self):
        if not hasattr(self, "_bk"):
            self._bk = {}
            for k, d in self.kd.items():
                sk = np.nonzero(self.key == k)[0]
                self._bk[k] = (sk, self.off[sk][:, None] + np.arange(d["K"])[None, :])
        return self._bk

    def prior_apply(self, a):
        if self.prior == "ridge":
            return 2.0 / self.ridge * a
        out = np.empty_like(a)
        for k, (sk, idx) in self._bykey().items():
            for v in np.unique(self.vel[sk]):
                m = self.vel[sk] == v
                out[idx[m]] = a[idx[m]] @ self.pinv2(sk[np.nonzero(m)[0][0]]).T
        return out

    def H(self, a):
        return self.analyse(self.w * self.synth(a)) + self.prior_apply(a)

    def rhs(self, y):
        return self.analyse(self.w * y)

    def precond(self):
        """Per strike: 1/2 its Gram matrix (closed form, the floor's weight, holes out) + 2 P^-1, inverted; stacked
        per key."""
        if self._pc is None:
            self._pc = {}
            for k, (sk, idx) in self._bykey().items():
                Mi = np.zeros((len(sk), self.kd[k]["K"], self.kd[k]["K"]), complex)
                for n, s in enumerate(sk):
                    c = self.cols(s)
                    G = pair_gram(c, c, self.holes) * (0.5 / self.R)
                    P = self.pinv2(s)
                    M = G + (np.eye(len(G)) * 2.0 / self.ridge if P is None else P)
                    M = (M + M.conj().T) / 2
                    M += np.eye(len(M)) * 1e-12 * np.real(np.trace(M)) / len(M)
                    cf = cho_factor(M)
                    Mi[n] = cho_solve(cf, np.eye(len(M)))
                self._pc[k] = Mi
        return self._pc

    def precond_apply(self, r):
        pc = self.precond()
        z = np.empty_like(r)
        for k, (sk, idx) in self._bykey().items():
            z[idx] = np.matmul(pc[k], r[idx][..., None])[..., 0]
        return z

    def solve(self, y, tol=1e-6, maxiter=500, x0=None, log=None, check=None, every=10):
        """The posterior mean. Returns (a in the design's order, info)."""
        b = self.rhs(y)
        dot = lambda u, v: float(np.real(np.vdot(u, v)))
        x = self.precond_apply(b) if x0 is None else x0.copy()
        r = b - self.H(x)
        nb = np.sqrt(dot(b, b))
        z = self.precond_apply(r)
        p = z.copy()
        rz = dot(r, z)
        hist = [np.sqrt(dot(r, r)) / nb]
        it = 0
        while hist[-1] > tol and it < maxiter:
            Hp = self.H(p)
            alpha = rz / dot(p, Hp)
            x += alpha * p
            r -= alpha * Hp
            hist.append(np.sqrt(dot(r, r)) / nb)
            z = self.precond_apply(r)
            rz_new = dot(r, z)
            p = z + (rz_new / rz) * p
            rz = rz_new
            it += 1
            if log and it % every == 0:
                log(f"      cg {it}: relative residual {hist[-1]:.2e}" + (f"; {check(it, x)}" if check else ""))
        return x, {"iters": it, "resid": hist}


# ---- step A: how well each partial of each strike is determined ----

def bands(model):
    """Per cluster of a key: (centre Hz, half width Hz), as grown_fit.strike_amps takes them."""
    cl = list(np.unique(model.cluster))
    fcs = np.array([float(np.mean(model.f[model.cluster == c])) for c in cl])
    out = {}
    for i, c in enumerate(cl):
        k = model.cluster == c
        gap = np.min(np.abs(np.delete(fcs, i) - fcs[i])) if len(fcs) > 1 else 100.0
        out[int(c)] = (float(fcs[i]), float(max(min(25.0, 0.45 * gap), 1.5 * (np.ptp(model.f[k]) + 1.0))))
    return out


def schur_share(G, own):
    """tr(G_oo - G_oe G_ee^+ G_eo) / tr(G_oo): the share of the own columns that the others cannot reproduce."""
    o = np.asarray(own)
    e = np.setdiff1d(np.arange(len(G)), o)
    Goo = G[np.ix_(o, o)]
    t = float(np.real(np.trace(Goo)))
    if len(e) == 0 or t <= 0:
        return 1.0
    Gee, Geo = G[np.ix_(e, e)], G[np.ix_(e, o)]
    w, V = np.linalg.eigh((Gee + Gee.conj().T) / 2)
    keep = w > max(float(w.max()), 0.0) * 1e-10
    X = V[:, keep].conj().T @ Geo
    S = t - float(np.real(np.sum(np.abs(X) ** 2 / w[keep][:, None])))
    return float(np.clip(S / t, 0.0, 1.0))


def separability(D, strikes=None):
    """u per (strike, partial) of a Design: the partial's own columns against every other column in its band
    (other strikes' modes, and the strike's own other partials' modes that fall in it), each over the time it sounds;
    the floor's weight (zero in the holes), no attack profile. Returns a dict of arrays: strike, cluster, rank (the
    partial's place by frequency within its key, 1 = lowest), fc, u, n_others (columns)."""
    # every mode of every strike, sorted by frequency, for the band look-ups
    allf = np.concatenate([D.kd[D.key[s]]["f"] for s in range(D.S)])
    owner = np.repeat(np.arange(D.S), D.K)
    local = np.concatenate([np.arange(k) for k in D.K])
    srt = np.argsort(allf, kind="stable")
    fs = allf[srt]
    stop = np.array([int(D.on[s]) + int(D.L[D.off[s]:D.off[s + 1]].max()) for s in range(D.S)])
    out = {k: [] for k in ("strike", "cluster", "rank", "fc", "u", "n_others")}
    bcache = {}
    for s in (range(D.S) if strikes is None else strikes):
        k = int(D.key[s])
        if k not in bcache:
            bd = bands(D.models[k])
            ranks = {c: i + 1 for i, c in enumerate(sorted(bd, key=lambda c: bd[c][0]))}
            bcache[k] = (bd, ranks)
        bd, ranks = bcache[k]
        d = D.kd[k]
        for c, (fc, half) in bd.items():
            mine = np.nonzero(d["cluster"] == c)[0]
            Lmine = D.L[D.off[s] + mine]
            o0, o1 = int(D.on[s]), int(D.on[s]) + int(Lmine.max())
            i0, i1 = np.searchsorted(fs, fc - half), np.searchsorted(fs, fc + half, side="right")
            cand = srt[i0:i1]
            cs, cl = owner[cand], local[cand]
            sel = (cs != s) | ~np.isin(cl, mine)
            cs, cl = cs[sel], cl[sel]
            ov = (D.on[cs] < o1) & (stop[cs] > o0)
            cs, cl = cs[ov], cl[ov]
            if len(cs):
                ov2 = (D.on[cs] + D.L[D.off[cs] + cl] > o0)
                cs, cl = cs[ov2], cl[ov2]
            A = D.cols(s, mine)
            if len(cs):
                B = {"o": D.on[cs].astype(np.int64), "te": D.te[cs].astype(np.int64), "er": D.er[cs],
                     "dl": np.array([D.kd[D.key[x]]["dl"] for x in cs]), "L": D.L[D.off[cs] + cl],
                     "lam": np.array([D.kd[D.key[x]]["lam"][j] for x, j in zip(cs, cl)])}
                C = {q: np.concatenate([A[q], B[q]]) for q in A}
            else:
                C = A
            G = pair_gram(C, C, D.holes)
            u = schur_share(G, np.arange(len(mine)))
            out["strike"].append(s)
            out["cluster"].append(c)
            out["rank"].append(ranks[c])
            out["fc"].append(fc)
            out["u"].append(u)
            out["n_others"].append(len(cs))
    return {k: np.array(v) for k, v in out.items()}


def partial_power(D, a):
    """Per (strike, cluster): sum over the cluster's modes of |a|^2. Returns {(s, c): power}."""
    out = {}
    for s in range(D.S):
        d = D.kd[D.key[s]]
        av = a[D.off[s]:D.off[s + 1]]
        for c in np.unique(d["cluster"]):
            out[(s, int(c))] = float(np.sum(np.abs(av[d["cluster"] == c]) ** 2))
    return out


# ---- step C: velocity curves ----

def velocity_curve(vel, logp, width=10, min_n=3):
    """Knots of log power against velocity: per velocity bin of ``width``, the medians of the velocities and of the
    values; a bin with fewer than ``min_n`` points takes its neighbours' as well (and is left out if that is still
    too few). Returns (xs, ys), xs increasing, or None."""
    vel, logp = np.asarray(vel, float), np.asarray(logp, float)
    if len(vel) < min_n:
        return None
    b = np.floor(vel / width).astype(int)
    xs, ys = [], []
    for k in np.unique(b):
        m = b == k
        if m.sum() < min_n:
            m = np.abs(b - k) <= 1
        if m.sum() < min_n:
            continue
        xs.append(float(np.median(vel[m])))
        ys.append(float(np.median(logp[m])))
    if not xs:
        return None
    xs, ys = np.array(xs), np.array(ys)
    o = np.argsort(xs, kind="stable")
    xs, ys = xs[o], ys[o]
    keep = np.concatenate([[True], np.diff(xs) > 1e-9])
    return xs[keep], ys[keep]


def curve_at(curve, v):
    """The curve at velocity v: linear between the knots, the end segments extended beyond them."""
    xs, ys = curve
    if len(xs) == 1:
        return float(ys[0])
    if v <= xs[0]:
        return float(ys[0] + (v - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0]))
    if v >= xs[-1]:
        return float(ys[-1] + (v - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]))
    return float(np.interp(v, xs, ys))


def energy_gram(model, c, seconds=1.0):
    """The Gram matrix of a key's cluster c over its first ``seconds`` (undamped, the bank's mode order): a's energy
    there is Re(a^H G a). Returns (the cluster's mode indices in the bank, G)."""
    idx = np.nonzero(model.cluster == c)[0]
    n = len(idx)
    cols = {"o": np.zeros(n, np.int64), "te": np.full(n, BIG, np.int64), "er": np.full(n, float(BIG)), "dl": np.zeros(n),
            "L": np.full(n, int(seconds * SR), np.int64), "lam": (-model.rate[idx] + 2j * np.pi * model.f[idx]) / SR}
    return idx, pair_gram(cols, cols)


def curve_held(curve, v):
    """The curve at v, held at its end knots outside them (no extrapolation)."""
    xs, ys = curve
    return float(np.interp(v, xs, ys))

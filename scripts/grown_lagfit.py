"""The lag tables of a band by least squares, lag by lag (docs/from_music.md, step 1 onwards). CPU only.

In a band around a partial the music is z(t). Different strikes meet with a random phase, so for every lag d the
expected product z(t) conj(z(t + d)) is the sum, over the strikes sounding at both moments, of each strike's own:

    E z(t) z*(t + d) = sum_s  sqrt(E_s(tau) E_s(tau + d)) C_u(tau, d),      tau = t - t_s,

E_s the strike's energy envelope from the energy fit (its key, partial, velocity, pedals: what the energy fit already
recovers to a few tenths of a dB) and C_u the unknown coherence of its unit (a key's partial in a pedal state, or
another partial in the band), the same for all strikes of the unit. At d = 0 this is the energy fit again (C = 1).
For each lag it is one weighted linear least-squares problem over every moment of every piece, the weight 1 over the
product's variance, E z z* at t times at t + d from the energy fit's prediction. Nothing is chosen; a strike under
others weighs what its moments weigh. Replaces the passes of ``grown_stats.cmd_lag`` (which subtracted the other
strikes' guessed tables and left 22-25 % of the tables' diagonal at or below zero).

    python scripts/grown_lagfit.py --source sum8 --band 3      # one band of grown_unison.band_list()
"""
import argparse
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grown_stats as G  # noqa: E402

FS = 24.0                                   # the fit's sample rate: the band is +-12 Hz
TAU0 = -0.1                                 # a strike is modelled from 0.1 s before its note-on: the band's filter smears
#                                             the onset ~30-60 ms early (as the energy fit's first bin)
TAU_FINE = 3.0                              # tau at FS up to here
TAU_COARSE = np.array([3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 16.0])
NFINE = int(round((TAU_FINE - TAU0) * FS))
NTAU = NFINE + len(TAU_COARSE) - 1
DMAX = 66                                   # lags 0 .. DMAX samples (2.75 s)
ATT_TAU = float(G.EDGES_K[-1])             # other keys: their attack and what leaks in from their partials near the band, over
ATT_DMAX = DMAX                             # the energy fit's table for them (3 s); every lag (the leakage is tonal)


def tau_index(tau):
    """Index into the tau grid (fine samples, then coarse bins); -1 outside."""
    tau = np.asarray(tau, float)
    i = np.floor((tau - TAU0) * FS + 1e-9).astype(np.int64)
    out = np.where(tau < TAU_FINE, i, NFINE + np.searchsorted(TAU_COARSE, tau, side="right") - 1)
    out[(tau < TAU0) | (tau >= TAU_COARSE[-1])] = -1
    return out


def filled_tables(T):
    """The energy fit's target tables with empty cells filled from the nearest filled one (as grown_stats.cmd_lag)."""
    T = np.nan_to_num(np.array(T, float)).copy()
    wid = np.diff(G.EDGES)
    sel = (G.EDGES[:-1] >= 0.1) & (G.EDGES[1:] <= 2.0)
    for ti in range(T.shape[0]):
        e = np.sum((T[ti] * wid)[..., sel], -1)
        ok = e > 1e-5 * e.max() if e.max() > 0 else np.zeros_like(e, bool)
        for pd in range(T.shape[1]):
            for si in range(T.shape[2]):
                for vi in range(G.NV):
                    if ok[pd, si, vi]:
                        continue
                    cand = [(abs(vi - v2) + 10 * (p2 != pd) + 5 * (s2 != si), p2, s2, v2) for p2 in range(T.shape[1])
                            for s2 in range(T.shape[2]) for v2 in range(G.NV) if ok[p2, s2, v2]]
                    if cand:
                        _, p2, s2, v2 = min(cand)
                        T[ti, pd, si, vi] = T[ti, p2, s2, v2] * (G.KNOTS[vi] / G.KNOTS[v2]) ** 3.5
    return T


class Design:
    """A band's units and every strike's energy envelope on the fit's grid, from the energy fit's saved tables."""

    def __init__(self, source, fc, parts, no_pedal):
        self.fc = fc
        E = np.load(os.path.join(G.OUT, source, f"band_all_{fc:.1f}.npz"))
        self.B = G.Band(fc, parts, no_pedal=no_pedal)
        tl = list(self.B.col_t)
        assert [tuple(x) for x in E["targets"]] == [tuple(u) for u in tl], "the energy fit's targets differ"
        self.T = filled_tables(E["T"])
        if self.T.shape[1] == 1:
            self.T = np.broadcast_to(self.T, (self.T.shape[0], 2, 2) + self.T.shape[3:]).copy()
        self.x = np.nan_to_num(E["x"])
        self.pexp = {u: E["pexp"][i] for i, u in enumerate(tl)}
        self.tl = tl
        npd = 1 if no_pedal else 2
        self.units = [(u, pd) for u in tl for pd in range(npd)] + [(u, None) for u in self.B.col_n] + [("att", r) for r in range(4)]
        self.uid = {un: i for i, un in enumerate(self.units)}
        self.nu = len(self.units)
        self.ncol = self.nu * NTAU + 1                               # + the floor at d = 0
        self.floor = float(self.x[self.B.col_floor])

    def target_energy(self, ti, pd, soft, v, tau):
        u = self.tl[ti]
        b = np.clip(np.searchsorted(G.EDGES, tau, side="right") - 1, 0, G.NT - 1)
        v = float(np.clip(v, 1, 127))
        i = int(np.clip(np.searchsorted(G.KNOTS, v, side="right") - 1, 0, G.NV - 2))
        a = float(np.clip((v - G.KNOTS[i]) / (G.KNOTS[i + 1] - G.KNOTS[i]), 0.0, 1.0))
        pe = self.pexp[u][i]
        e = np.zeros(len(tau))
        for vi, wv in ((i, (1 - a) * (v / G.KNOTS[i]) ** pe), (i + 1, a * (v / G.KNOTS[i + 1]) ** pe)):
            for si, ws in ((0, 1.0 - soft), (1, soft)):
                if wv * ws > 1e-9:
                    e += wv * ws * self.T[ti, pd, si, vi][b]
        return e

    def strikes(self, key, on, end, vel, ped, soft, R):
        """Per strike of the piece that the band hears: (unit, first sample, number of samples it is modelled for,
        its energy over those samples). Also the energy prediction p over the piece, and the samples with no
        weight (a note's first second after its damper falls, as the energy fit)."""
        out = []
        p = np.full(R, self.floor)
        drop = np.zeros(R, bool)
        reg = np.clip((key - 21) // 22, 0, 3)
        for s in range(len(key)):
            k = int(key[s])
            i0 = int(np.ceil((on[s] + TAU0) * FS))
            if k not in self.B.bykey:                              # another key: its attack
                n = int((ATT_TAU - TAU0) * FS)
                tau = (i0 + np.arange(n)) / FS - on[s]
                bk = np.clip(np.searchsorted(G.EDGES_K, tau, side="right") - 1, 0, G.NK - 1)
                e = (vel[s] / 60.0) ** 3.5 * self.x[self.B.col_k + reg[s] * G.NK + bk]
                out.append((self.uid[("att", int(reg[s]))], i0, n, e))
                continue
            for pp in self.B.bykey[k]:
                u = (pp[0], pp[1])
                damped = k <= G.LAST_DAMPER
                t_end = min(end[s], on[s] + TAU_COARSE[-1]) if damped else on[s] + TAU_COARSE[-1]
                n = max(int(np.floor(t_end * FS)) - i0, 0)
                if damped and end[s] < on[s] + TAU_COARSE[-1]:
                    dd = min(1.0, 40.0 / (8.686 * max(pp[3], 1.0))) + 0.1
                    drop[max(int(np.floor((end[s] - 0.04) * FS)), 0):min(int(np.ceil((end[s] + dd) * FS)), R)] = True
                if n <= 0:
                    continue
                tau = (i0 + np.arange(n)) / FS - on[s]
                if u in self.B.col_t:
                    pd = int(ped[s]) if (u, 1) in self.uid else 0
                    e = self.target_energy(self.tl.index(u), pd, soft[s] if self.T.shape[2] > 1 else 0.0, vel[s], tau)
                    un = self.uid[(u, pd)]
                else:
                    bn = np.clip(np.searchsorted(G.EDGES_N, tau, side="right") - 1, 0, G.NTN - 1)
                    e = (vel[s] / 60.0) ** 3.5 * self.x[self.B.col_n[u] + bn]
                    un = self.uid[(u, None)]
                out.append((un, i0, n, e))
        for un, i0, n, e in out:
            a, b = max(i0, 0), min(i0 + n, R)
            if b > a:
                p[a:b] += e[a - i0:b - i0]
        return out, p, drop


def fit_band(source, fc, parts, rows, log, no_pedal):
    D = Design(source, fc, parts, no_pedal)
    cache = G.band_cache(source, rows, [fc], log)
    pieces = []
    for r in rows:
        z = cache[r["id"]][0][0].astype(np.complex128)
        fs0 = cache[r["id"]][1][0]
        step = int(round(fs0 / FS))
        z = z[::step]
        key, on, end, vel, ped, soft = G.strikes_for(r, source)
        st, p, drop = D.strikes(key, on, end, vel, ped, soft, len(z))
        un = np.array([q[0] for q in st], np.int64)
        i0 = np.array([q[1] for q in st], np.int64)
        n = np.array([q[2] for q in st], np.int64)
        off = np.r_[0, np.cumsum(n)[:-1]]
        ecat = np.concatenate([q[3] for q in st]) if st else np.zeros(0)
        pieces.append((z, p, drop, un, i0, n, off, ecat))
    log(f"   band {fc:.1f} Hz: {len(D.units)} units ({len(D.tl)} target partials), {D.ncol} unknowns per lag, {sum(len(q[3]) for q in pieces)} strike-partials")
    C = np.zeros((DMAX + 1, D.nu, NTAU), complex)
    V = np.zeros((DMAX + 1, D.nu, NTAU))
    t0 = time.time()
    for d in range(DMAX + 1):
        Nm = np.zeros((D.ncol, D.ncol))
        b = np.zeros(D.ncol, complex)
        ss, nrow = 0.0, 0
        parts_ = []
        for z, p, drop, un, i0, n, off, ecat in pieces:
            R = len(z)
            if R <= d:
                continue
            y = z[:R - d] * np.conj(z[d:])
            w = 1.0 / (p[:R - d] * p[d:])
            w[drop[:R - d] | drop[d:]] = 0.0
            # each strike's samples where it sounds at both t and t + d
            m = (n > d) & ((un < D.nu - 4) | (d <= ATT_DMAX))
            L = n[m] - d
            first = np.maximum(i0[m], 0) - i0[m]                    # skip samples before the piece starts
            L = np.maximum(L - first, 0)
            tot = int(L.sum())
            if tot == 0:
                continue
            rep = np.repeat(np.arange(len(L)), L)
            k = np.arange(tot) - np.repeat(np.cumsum(L) - L, L) + np.repeat(first, L)   # tau sample within the strike
            row = np.repeat(i0[m], L) + k
            ok = (row >= 0) & (row < R - d)
            row, k, rep = row[ok], k[ok], rep[ok]
            o = np.repeat(off[m], L)[ok]
            ti = tau_index(TAU0 + k / FS)
            val = np.sqrt(ecat[o + k] * ecat[o + k + d])
            col = np.repeat(un[m], L)[ok] * NTAU + ti
            good = ti >= 0
            A = sp.csr_matrix((val[good], (row[good], col[good])), shape=(R - d, D.ncol))
            if d == 0:
                A = A + sp.csr_matrix((np.full(R, D.floor), (np.arange(R), np.full(R, D.ncol - 1))), shape=(R, D.ncol))
            Aw = A.multiply(w[:, None]).tocsr()
            Nm += (A.T @ Aw).toarray()
            b += A.T @ (w * y)
            parts_.append((A, w, y))
        diag = np.diag(Nm).copy()
        live = diag > 1e-12 * max(diag.max(), 1e-300)
        Ni = Nm[np.ix_(live, live)] + np.eye(int(live.sum())) * 1e-9 * np.mean(diag[live])
        c = np.zeros(D.ncol, complex)
        c[live] = np.linalg.solve(Ni, b[live])
        for A, w, y in parts_:
            r_ = y - A @ c
            ss += float(np.sum(w * np.abs(r_) ** 2))
            nrow += int(np.sum(w > 0))
        sig2 = ss / max(nrow - int(live.sum()), 1)
        var = np.full(D.ncol, np.inf)
        var[live] = sig2 * np.diag(np.linalg.inv(Ni))
        C[d] = c[:-1].reshape(D.nu, NTAU)
        V[d] = var[:-1].reshape(D.nu, NTAU)
        if d % 11 == 0:
            log(f"      lag {d}: {int(live.sum())} unknowns with support, residual scale {sig2:.3f} (1 if the weights are the variances), {time.time() - t0:.0f} s")
    # each target unit's energy at the reference (velocity 70, its pedal state, no soft pedal) on the grid
    taug = np.r_[TAU0 + np.arange(NFINE) / FS, TAU_COARSE[:-1]]
    Eref = np.zeros((D.nu, NTAU))
    for i, (u, pd) in enumerate(D.units):
        if u != "att" and pd is not None:
            Eref[i] = D.target_energy(D.tl.index(u), pd, 0.0, 70.0, taug)
    return D, C, V, Eref


def table(Cu, Vu, Eu, t0=0.3, t1=3.0, sub=1):
    """A unit's lag table R(t1, t2) and its variance on the grid t0..t1 (FS / sub), from the coherence C(tau, d):
    R = sqrt(E(t1) E(t2)) C(t1, t2 - t1); entries further apart than the largest lag are left out (variance inf)."""
    idx = np.arange(int(round((t0 - TAU0) * FS)), int(round((t1 - TAU0) * FS)), sub)
    n = len(idx)
    R = np.zeros((n, n), complex)
    W = np.full((n, n), np.inf)
    for a in range(n):
        for b_ in range(a, n):
            d = idx[b_] - idx[a]
            if d > DMAX:
                continue
            g = np.sqrt(Eu[idx[a]] * Eu[idx[b_]])
            R[a, b_] = g * Cu[d, idx[a]]
            W[a, b_] = g * g * Vu[d, idx[a]]
            R[b_, a], W[b_, a] = np.conj(R[a, b_]), W[a, b_]
    return R, W, TAU0 + idx / FS


def cmd(a):
    import grown_unison as GU
    G.MAXP = GU.NPART
    G.MUSIC.setdefault(GU.SUM, G.MUSIC["sum"])
    fcs = GU.band_list()
    fcs = fcs if a.band is None else [fcs[a.band]]
    log = G.logger(os.path.join(G.OUT, a.source, "lagfit.txt"))
    rows = G.piece_rows(a.source, "all")
    for fc in fcs:
        t0 = time.time()
        D, C, V, Eref = fit_band(a.source, fc, GU.parts(), rows, log, a.source.startswith("sum"))
        np.savez(os.path.join(G.OUT, a.source, f"lagfit_{fc:.1f}.npz"), C=C.astype(np.complex64), V=V.astype(np.float32),
                 E=Eref.astype(np.float32), units=np.array([f"{u[0]}:{u[1]}:{pd}" for u, pd in D.units]))
        log(f"   band {fc:.1f} Hz done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="sum8")
    ap.add_argument("--band", type=int, default=None)
    cmd(ap.parse_args())

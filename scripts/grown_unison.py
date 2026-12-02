"""Step 1 onwards of docs/from_music.md (second version): the unison's structure fitted from music. CPU only.

    python scripts/grown_unison.py bands --source sum8       # band signals for the keys' partials 1-8 (the exact answer:
                                                             # the 93 pieces rebuilt from isolated takes, band by band)
    python scripts/grown_unison.py bands --source pianoteq   # the same from Pianoteq's render

The keys and partials: KEYS x partials 1-8, each band centred on the partial's slow modes in the bank
(``grown_stats.partials(rate_max=8)``). Band signals go to ``runs/grown/stats/cache/<source>/`` as the other
commands of ``grown_stats.py`` read them. One process per source: the cache files are rewritten whole.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grown_stats as G  # noqa: E402

KEYS = (33, 45, 57, 72)
NPART = 8
RATE_MAX = 8.0
OUT = os.path.join(G.OUT, "unison")
SUM = "sum8"            # the exact answer drawn afresh (seed 0, every piece in order); its own cache, never mixed with "sum"
G.MUSIC.setdefault(SUM, G.MUSIC["sum"])


def parts():
    return G.partials(RATE_MAX)


def band_list(keys=KEYS, npart=NPART):
    """Band centres for the keys' partials 1..npart; partials within 1.5 Hz of each other share one band."""
    by = {(p[0], p[1]): p[2] for p in parts()}
    fs = sorted(by[(k, n)] for k in keys for n in range(1, npart + 1) if (k, n) in by)
    groups = []
    for f in fs:
        if groups and f - groups[-1][-1] < 1.5:
            groups[-1].append(f)
        else:
            groups.append([f])
    return [float(np.mean(g)) for g in groups]


def synth_bands(rows, fcs, log):
    """The exact answer, rebuilt piece by piece as in ``grown_stats.cmd_synth`` (the same seed, so the same takes),
    and only its band signals kept."""
    import soundfile as sf  # noqa: F401
    ti = G.take_index()
    damp = {k: float(np.load(os.path.join(G.BANK, f"key{k}.npz"))["damp"]) for k in range(21, 109)}
    rng = np.random.default_rng(0)
    cache = {}
    d = os.path.join(G.OUT, "cache", SUM)
    os.makedirs(d, exist_ok=True)
    for r in G.piece_rows("sum", "all"):
        t0 = time.time()
        z = G.load_midi(r)
        key, on, end, vel, _, _ = G.strikes_of(z, SUM)
        y = np.zeros(int((r["duration"] + 1.0) * G.SR), np.float64)
        for k, a, b, v in zip(key, on, end, vel):
            rws = ti["by"][("main", int(k), int(v))]
            tk = rws[rng.integers(len(rws))]
            ck = (int(k), int(v), tk["take"])
            if ck not in cache:
                cache[ck] = G.take_audio(tk).astype(np.float32)
            x = cache[ck]
            i0 = int(round(a * G.SR)) - tk["note_on"]
            ne = tk["note_on"] + int(round((b - a) * G.SR))
            seg = x[:min(len(x), ne + G.SR)].astype(np.float64)
            if len(seg) > ne and k <= G.LAST_DAMPER:
                seg[ne:] *= np.exp(-damp[int(k)] * np.arange(len(seg) - ne) / G.SR)
            elif len(seg) > ne:
                seg = seg[:max(ne, 1)]
            j0, j1 = max(i0, 0), min(i0 + len(seg), len(y))
            y[j0:j1] += seg[j0 - i0:j1 - i0]
        if r not in rows:
            continue
        p = os.path.join(d, r["id"] + ".npz")
        have = {}
        if os.path.exists(p):
            with np.load(p) as c:
                have = {kk: c[kk] for kk in c.files}
        need = [fc for fc in fcs if f"z{fc:.3f}" not in have]
        if need:
            X = np.fft.rfft(y)
            for fc in need:
                zz, fsb, _ = G.band_signal(X, len(y), fc)
                have[f"z{fc:.3f}"] = zz.astype(np.complex64)
                have[f"fs{fc:.3f}"] = np.array(fsb)
            np.savez(p + ".part.npz", **have)
            os.replace(p + ".part.npz", p)
        log(f"   {r['id'][-40:]}: {len(key)} strikes, {len(need)} bands, {time.time() - t0:.0f} s")


def cmd_bands(a):
    log = G.logger(os.path.join(OUT, f"bands_{a.source}.txt"))
    fcs = band_list()
    log(f"== band signals, source {a.source}: {len(fcs)} bands for keys {KEYS}, partials 1-{NPART}: " + " ".join(f"{f:.1f}" for f in fcs))
    rows = G.piece_rows(a.source, "all")
    if a.source == SUM:
        synth_bands(rows, fcs, log)
    else:
        G.band_cache(a.source, rows, fcs, log)
    log("done")


# ---------------------------------------------------------------- the unison model (docs/physics_revamp.md 1, numpy)

def n_strings(k):
    """As ``pianonn.coupled.string_counts``: 1 string A0-E1, 2 F1-A#2, 3 above."""
    return 1 if k - 21 < 8 else (2 if k - 21 < 26 else 3)


def key_B(k):
    """The key's inharmonicity from its partial centres: f_n = n f0 sqrt(1 + B n^2), least squares on n <= 8."""
    by = {p[1]: p[2] for p in parts() if p[0] == k and p[1] <= 8}
    n = np.array(sorted(by), float)
    f = np.array([by[int(i)] for i in n])
    best = (np.inf, 0.0)
    for B in np.geomspace(1e-6, 1e-2, 400):
        f0 = np.sum(f * n * np.sqrt(1 + B * n ** 2)) / np.sum((n * np.sqrt(1 + B * n ** 2)) ** 2)
        e = np.sum((f - f0 * n * np.sqrt(1 + B * n ** 2)) ** 2)
        if e < best[0]:
            best = (e, B)
    return best[1]


class Unison:
    """One key's unison, every partial from the same few numbers. Shared: the strings' pitch offsets (cents) and
    inharmonicity offsets, the blow's evenness over the strings, the horizontal detuning, the bridge's coupling
    (conductance and its reactive ratio, each a line in log frequency), the horizontal / vertical conductance ratio and
    cross-coupling, the internal loss (a line in log frequency), the horizontal share of the blow, the spread of the
    blow from strike to strike. Per partial: a frequency offset from the band's centre, and the horizontal bus's
    complex gain at the microphone."""

    def __init__(self, k, partials_n, centres, N=None, E=0, adm="smooth", hz=False):
        self.k, self.N, self.B = k, (n_strings(k) if N is None else N), key_B(k)
        self.E = E                                                # extra free damped modes per partial (not the unison's)
        self.adm = adm                                            # "smooth": the coupling a line in log f; "partial": its
        self.na = 2 if adm == "partial" else 0                    # conductance and reactive ratio free per partial (the
        #                                                           board's modes make it uneven below ~1 kHz)
        self.pn = list(partials_n)
        self.fn = np.array(centres, float)                        # the bands' centres (Hz), one per partial
        self.hz = hz                                              # also a detuning per string constant in Hz over the
        self.ns = 3 * (self.N - 1) + 11 + (self.N - 1 if hz else 0)   # partials (per-partial fits on Pianoteq's takes
        #                                                           split its partials by ~0.12-0.2 Hz whatever the partial)
        self.npp = 3 + self.na + 3 * E
        self.np_ = self.ns + self.npp * len(self.pn)

    def split(self, th):
        N = self.N
        c = np.r_[th[0:N - 1], -np.sum(th[0:N - 1])]
        bo = np.r_[th[N - 1:2 * N - 2], -np.sum(th[N - 1:2 * N - 2])]
        w = np.exp(np.r_[th[2 * N - 2:3 * N - 3], -np.sum(th[2 * N - 2:3 * N - 3])])
        return c, bo, w, th[3 * N - 3:3 * N - 3 + 11], th[self.ns:].reshape(len(self.pn), self.npp)

    def hz_offsets(self, th):
        N = self.N
        if not self.hz:
            return np.zeros(N)
        h = th[3 * N - 3 + 11:self.ns]
        return np.r_[h, -np.sum(h)]

    def partial(self, th, j):
        """Partial j: (lam [2N]: the modes e^{i lam t}, t in s from the strike, frequency offsets from the band's
        centre included; mu [2N] the mean amplitudes; C [2N, 2N] their covariance from strike to strike)."""
        N = self.N
        c, bo, w, s, per = self.split(th)
        dh, lg0, lg1, b0, b1, lrh, rx, la0, la1, lsh, lrho = s
        n, f = self.pn[j], self.fn[j]
        fl = np.log(f / 200.0)
        Bn2 = self.B * n * n
        dv = 2 * np.pi * f * (c * np.log(2) / 1200 + Bn2 / (2 * (1 + Bn2)) * bo * 1e-2) + 2 * np.pi * self.hz_offsets(th)
        dhv = dv + 2 * np.pi * f * dh * np.log(2) / 1200
        if self.na:
            g, beta = np.exp(per[j][3]), per[j][4]
        else:
            g, beta = np.exp(lg0 + lg1 * fl), b0 + b1 * fl
        zv, zh = 1j * g * (1 + 1j * beta), 1j * g * (np.exp(lrh) + 1j * beta)
        one = np.ones((N, N))
        Om = np.block([[zv * one, rx * zv * one], [rx * zv * one, zh * one]]) + np.diag(np.r_[dv, dhv])
        if not np.all(np.isfinite(Om)):                           # a runaway parameter: modes that fit nothing
            z_ = np.zeros(2 * N, complex)
            return np.full(2 * N, 1e3j), z_, np.zeros((2 * N, 2 * N), complex)
        lam, R = np.linalg.eig(Om)
        L = R.T / np.sum(R * R, 0)[:, None]
        delta, ghr, ghi = per[j][:3]
        lam = lam + 1j * np.exp(la0 + la1 * fl) + 2 * np.pi * delta
        o = R[:N].sum(0) + (ghr + 1j * ghi) * R[N:].sum(0)
        e = np.r_[w, np.exp(lsh) * w]
        mu = o * (L @ (-1j * e))
        D = np.diag(np.r_[w ** 2, np.exp(2 * lsh) * w ** 2])
        C = np.exp(2 * lrho) * np.outer(o, o.conj()) * (L @ D @ L.conj().T)
        return lam, mu, C

    def extras(self, th, j):
        """The partial's extra modes: (offsets Hz, rates 1/s, powers relative to the unison's mean power at t = 0)."""
        e = self.split(th)[4][j][3 + self.na:].reshape(self.E, 3)
        return e[:, 0], np.exp(e[:, 1]), np.exp(e[:, 2])

    def table(self, th, j, t):
        lam, mu, C = self.partial(th, j)
        V = np.exp(1j * np.outer(t, lam))
        M = V @ (np.outer(mu, mu.conj()) + C) @ V.conj().T
        if self.E:
            off, rate, pw = self.extras(th, j)
            Ve = np.exp(np.outer(t, -rate + 2j * np.pi * off))
            M = M + (Ve * (pw * np.abs(np.sum(mu)) ** 2)) @ Ve.conj().T    # uncorrelated with the unison and each other
        return M

    def modes(self, th, j):
        """(frequency offsets from the band's centre in Hz, amplitude decay rates 1/s) of partial j, extras included."""
        lam = self.partial(th, j)[0]
        f, r = np.real(lam) / (2 * np.pi), np.imag(lam)
        if self.E:
            off, rate, _ = self.extras(th, j)
            f, r = np.r_[f, off], np.r_[r, rate]
        return f, r

    def start(self, rng):
        N = self.N
        s = np.r_[rng.normal(0, 1.5, N - 1), rng.normal(0, 1.0, N - 1), rng.normal(0, 0.2, N - 1),
                  rng.normal(0, 0.2), np.log(rng.uniform(0.3, 3.0)), rng.normal(0, 0.5), rng.normal(0, 0.5), 0.0,
                  np.log(rng.uniform(0.03, 0.3)), rng.normal(0, 0.05), np.log(rng.uniform(0.2, 2.0)), 0.0,
                  np.log(rng.uniform(0.05, 0.5)), np.log(rng.uniform(0.05, 0.5))]
        if self.hz:
            s = np.r_[s, rng.normal(0, 0.15, N - 1)]
        P = len(self.pn)
        per = [rng.normal(0, 0.1, P), rng.normal(0, 0.3, P), rng.normal(0, 0.3, P)]
        if self.na:
            per += [np.log(rng.uniform(0.3, 3.0, P)), rng.normal(0, 0.5, P)]
        for _ in range(self.E):
            per += [rng.uniform(-6, 6, P), np.log(rng.uniform(2, 40, P)), np.log(rng.uniform(0.01, 0.2, P))]
        return np.r_[s, np.c_[tuple(per)].ravel()]


def fit_unison(U, tables, t, weights=None, starts=12, seed=0, max_nfev=300, log=None, varpro=False, noise=None, x0s=()):
    """Least squares of the unison's tables against ``tables`` (one per partial, on the time grid t), each partial's
    residual relative to its own table's size, a free non-negative scale per partial. weights: per partial an array
    like the table (the number of strikes behind each entry), or None. Returns (parameters, relative error per partial
    in dB)."""
    from scipy.optimize import least_squares
    if noise is not None:
        # each entry by its own noise (estimated from two halves of the data): a noisy partial weighs little, and the
        # shared numbers are set where the tables are good
        Ws = [1.0 / np.sqrt(v) for v in noise]
        norms = [1.0] * len(tables)
    else:
        Ws = [np.ones(T.shape) if weights is None else np.sqrt(weights[j] / np.max(weights[j])) for j, T in enumerate(tables)]
        norms = [np.sqrt(np.sum(np.abs(W * T) ** 2)) for W, T in zip(Ws, tables)]

    def model(th, j, T, W):
        if not varpro:
            return U.table(th, j, t)
        # the modes from the unison's numbers, their amplitudes' covariance free (projected): only the modes are tested
        f_, r_ = U.modes(th, j)
        if not (np.all(np.isfinite(f_)) and np.all(np.isfinite(r_))):
            return np.zeros_like(T)
        r_ = np.clip(r_, 0.05, 200.0)                            # passive, as the read takes them (no growing modes)
        V = np.exp(np.outer(t - t[0], -r_ + 2j * np.pi * f_))
        try:
            Vp = np.linalg.pinv(V)
        except np.linalg.LinAlgError:
            return np.zeros_like(T)
        return V @ (Vp @ T @ Vp.conj().T) @ V.conj().T

    def res(th):
        out = []
        for j, (T, W, nr) in enumerate(zip(tables, Ws, norms)):
            M = model(th, j, T, W)
            a = max(np.real(np.vdot(W * M, W * T)) / max(np.real(np.vdot(W * M, W * M)), 1e-300), 0.0)
            d = (W * (T - a * M)).ravel() / nr
            out += [d.real, d.imag]
        r = np.concatenate(out)
        return np.where(np.isfinite(r), r, 1e3)

    rng = np.random.default_rng(seed)
    best = None
    inits = [np.asarray(x, float) for x in x0s] + [U.start(rng) for _ in range(starts)]
    for s, x0 in enumerate(inits):
        r = least_squares(res, x0, max_nfev=max_nfev if s >= len(x0s) else 2 * max_nfev, x_scale="jac")
        if log:
            log(f"      start {s + 1}: cost {r.cost:.4g}")
        if best is None or r.cost < best.cost:
            best = r
    U.last_cost = best.cost
    r = res(best.x)
    m = r.size // len(tables)
    err = [10 * np.log10(np.sum(r[j * m:(j + 1) * m] ** 2) + 1e-30) for j in range(len(tables))]
    return best.x, err


# ---------------------------------------------------------------- the statistics per band (grown_stats' energy fit and lag passes)

def key_bands(keys=KEYS, npart=NPART):
    """{(key, partial): band centre} for the keys' partials 1..npart."""
    by = {(p[0], p[1]): p[2] for p in parts()}
    fcs = band_list(keys, npart)
    return {(k, n): min(fcs, key=lambda f: abs(f - by[(k, n)])) for k in keys for n in range(1, npart + 1) if (k, n) in by}


def _ns(a, fc, **kw):
    """The arguments grown_stats' commands expect, for one band."""
    G.MAXP = NPART
    d = dict(source=a.source, which="all", bands=f"u{fc:.0f}", iters=a.iters, fcs=[fc], parts=parts(), workers=1,
             passes=a.passes, max_partial=0, min_weight=0.05, eps=a.eps, min_strikes=6.0, no_hall=True, s0=a.s0)
    d.update(kw)
    return argparse.Namespace(**d)


def cmd_energy(a):
    fcs = band_list() if a.band is None else [band_list()[a.band]]
    for fc in fcs:
        G.cmd_energy(_ns(a, fc))


def cmd_lag(a):
    fcs = band_list() if a.band is None else [band_list()[a.band]]
    for fc in fcs:
        G.cmd_lag(_ns(a, fc))


# ---------------------------------------------------------------- step 1: the unison from the music against the takes

def noise_from_halves(Ra, Rb, W=None):
    """Per entry, the variance of the full table's mean from two half tables: the level from |Ra - Rb|^2 / 4 over the
    table, its shape from the weight behind each entry (more strikes, less noise)."""
    d = np.abs(Ra - Rb) ** 2 / 4.0
    if W is None:
        return np.full(Ra.shape, np.mean(d))
    Wn = np.maximum(W, 1e-9) / np.median(W)
    return np.mean(d * Wn) / Wn


def takes_table(u, fc, t, tset="main", halves=False):
    """The takes' own lag table on the time grid t (s from the strike): every take of the set at velocities 30-112,
    each normalised by its energy over t, averaged. Returns (table, the takes as take_signals gives them, their band's
    centre)."""
    takes = G.take_signals(u, fc, tset, t[-1] + 0.05)
    zs = [np.interp(t, tau, z.real) + 1j * np.interp(t, tau, z.imag) for z, tau, _, _ in takes if tau[-1] >= t[-1]]
    P = [np.outer(q, q.conj()) / np.sum(np.abs(q) ** 2) for q in zs]
    T = sum(P) / len(P)
    if halves:
        return T, takes, takes[0][2], (sum(P[0::2]) / len(P[0::2]), sum(P[1::2]) / len(P[1::2]))
    return T, takes, takes[0][2]


def free_nls(R, t, M, rng, starts=3):
    """M free damped modes fitted by least squares to one table R (on grid t), R ~ V S V^H with S free: the
    per-partial fit of the first runs (runs/grown/stats/lab/nls_modes.txt), as the floor a structured fit must beat."""
    from scipy.optimize import least_squares
    fs = 1.0 / (t[1] - t[0])

    def res(x):
        V = np.exp(np.outer(t - t[0], -x[M:] + 2j * np.pi * x[:M]))
        Vp = np.linalg.pinv(V)
        d = (R - V @ (Vp @ R @ Vp.conj().T) @ V.conj().T).ravel()
        return np.concatenate([d.real, d.imag])
    lb = np.r_[np.full(M, -G.HALF * 0.6), np.full(M, 0.02)]
    ub = np.r_[np.full(M, G.HALF * 0.6), np.full(M, 60.0)]
    inits = []
    oe, re_ = G.valid_modes(R, fs, M)
    if len(oe):
        pad = M - len(oe)
        inits.append(np.r_[oe, rng.uniform(-1.5, 1.5, pad), re_, np.full(pad, 1.0)])
    inits += [np.r_[rng.uniform(-2, 2, M), rng.uniform(0.2, 5, M)] for _ in range(starts)]
    best = None
    for x0 in inits:
        r = least_squares(res, np.clip(x0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    return best.x[:M], best.x[M:]


FORMS = (("cents", "smooth"), ("cents+Hz", "smooth"), ("cents", "partial"))


def make(k, pn, fcs, form, N=None):
    det, adm = form
    return Unison(k, pn, fcs, N=N, adm=adm, hz=(det == "cents+Hz"))


def fit_best(U, tables, t, weights, starts, seed, warm=None, noise=None):
    """Random starts, and warm starts (other fits of the same data mapped into this form), the best kept."""
    return fit_unison(U, tables, t, weights=weights, starts=starts, seed=seed, varpro=True, max_nfev=150, noise=noise,
                      x0s=[] if warm is None else [warm])


def map_form(U1, th1, U2):
    """A solution of form U1 as a starting point of the richer form U2 that contains it: Hz offsets at 0, the
    coupling per partial at the smooth line's value. U2's solution space contains U1's, so from here it fits no
    worse."""
    N = U1.N
    c, bo, w, s1, per1 = U1.split(th1)
    shared = np.r_[th1[:3 * N - 3], s1]
    if U2.hz:
        shared = np.r_[shared, U1.hz_offsets(th1)[:N - 1]]
    per = []
    for j in range(len(U1.pn)):
        b = list(per1[j][:3])
        if U2.na:
            fl = np.log(U1.fn[j] / 200.0)
            if U1.na:
                b += list(per1[j][3:5])
            else:
                b += [s1[1] + s1[2] * fl, s1[3] + s1[4] * fl]
        per.append(b)
    return np.r_[shared, np.array(per).ravel()]


def best_free(T, t, M, rng, W=None):
    """The better (on the table) of a subspace search and a least-squares fit of M free modes: the reference a form is
    held against."""
    fs = 1.0 / (t[1] - t[0])
    o1, r1 = G.esprit_lag(np.nan_to_num(T), fs, M)
    o2, r2 = free_nls(np.nan_to_num(T), t, M, rng)
    def cost(o, r):
        V = np.exp(np.outer(t - t[0], -np.clip(r, 0.05, None) + 2j * np.pi * o))
        Vp = np.linalg.pinv(V)
        return np.sum(np.abs(T - V @ (Vp @ T @ Vp.conj().T) @ V.conj().T) ** 2)
    return (o1, r1) if cost(o1, r1) <= cost(o2, r2) else (o2, r2)


def music_tables(a, k, pn, fcs):
    """The music's tables of key k's partials on the fit's grid (24 Hz, t0..t1), with each entry's variance."""
    import grown_lagfit as L
    Tm, Vm, t = [], [], None
    for n, fc in zip(pn, fcs):
        z = np.load(os.path.join(G.OUT, a.source, f"lagfit_{fc:.1f}.npz"))
        iu = list(z["units"]).index(f"{k}:{n}:0")
        R, V, tt = L.table(z["C"][:, iu].astype(complex), z["V"][:, iu].astype(float), z["E"][iu].astype(float), a.t0, a.t1)
        Tm.append(R)
        Vm.append(np.where(np.isfinite(V) & (V > 0), V, np.inf))
        t = tt if t is None else t
    return Tm, Vm, t


def cmd_step1(a):
    """Step 1 (docs/from_music.md 5) on tables from ``grown_lagfit.py``. The unison's modes, shared over a key's
    partials, fitted with each partial's amplitude covariance projected out (only the modes are tested). Gate A (form,
    takes only): what the takes leave on the form fitted to their own tables, within 3 dB of the better of two free
    searches with as many modes, median over partials. Gate B (music): the form fitted to the music's tables, each
    entry weighted by its variance from the lag fit, leaves within 3 dB of the same form fitted to the takes, and less
    than free modes fitted per partial to the music's tables. Information check: the takes' own tables with noise of
    the music's variance added, through the same fit as the music; if this alone misses gate B, the limit is what the
    music's tables hold, not the build. Every fit logs its objective beside the read."""
    tag = f"_{a.tag}" if a.tag else ""
    G.TAKES_WET[0] = a.source in G.WET                         # through the hall: the takes go through the same hall
    log = G.logger(os.path.join(OUT, f"step1_{a.source}{tag}.txt"))
    kb = key_bands()
    keys = [int(k) for k in a.keys.split(",")] if a.keys else list(KEYS)
    log(f"== step 1, source {a.source} (lag fit), keys {keys}: {a.t0}-{a.t1} s at 24 Hz, {a.starts} starts per fit, amplitude covariance free, passive modes")
    rng = np.random.default_rng(7)
    for k in keys:
        pn = [n for n in range(1, NPART + 1) if (k, n) in kb]
        fcs = [kb[(k, n)] for n in pn]
        Tm, Vm, t = music_tables(a, k, pn, fcs)
        Tt, takes, fccs = [], [], []
        for n, fc in zip(pn, fcs):
            T, tk, fcc = takes_table((k, n), fc, t)
            Tt.append(T)
            takes.append([(zz[tau >= a.t0], tau[tau >= a.t0], c, f) for zz, tau, c, f in tk])
            fccs.append(fcc)
        N = n_strings(k)
        rd_t = lambda j, f_, r_: G.left_over(takes[j], fccs[j] + f_, np.clip(r_, 0.05, None))      # noqa: E731
        rd_m = lambda j, f_, r_: G.left_over(takes[j], fcs[j] + f_, np.clip(r_, 0.05, None))       # noqa: E731
        # the synthetic music: the takes' tables, scaled to the music's, plus noise of the music's variance
        Ts = []
        for j in range(len(pn)):
            fin = np.isfinite(Vm[j])
            sc = np.real(np.vdot(Tt[j][fin], Tm[j][fin])) / np.real(np.vdot(Tt[j][fin], Tt[j][fin]))
            noise = (rng.standard_normal(Tt[j].shape) + 1j * rng.standard_normal(Tt[j].shape)) * np.sqrt(np.where(fin, Vm[j], 0) / 2)
            noise = np.triu(noise) + np.triu(noise, 1).conj().T
            Ts.append(np.where(fin, sc * Tt[j] + noise, 0))
        snr = [10 * np.log10(np.sum(np.abs(T[np.isfinite(V)]) ** 2) / np.sum(V[np.isfinite(V)])) for T, V in zip(Tm, Vm)]
        free_t = [rd_t(j, *best_free(Tt[j], t, 2 * N, rng)) for j in range(len(pn))]
        free_m = [rd_m(j, *best_free(np.where(np.isfinite(Vm[j]), Tm[j], 0), t, 2 * N, rng)) for j in range(len(pn))]
        log(f"key {k} ({N} strings), partials {pn}: music table over its noise {np.round(snr, 1)} dB; the takes leave on free {2 * N} modes from their own"
            f" table {np.round(free_t, 1)}; from the music's {np.round(free_m, 1)}")
        res, base = [], {}
        for form in FORMS:
            U = make(k, pn, fcs, form, N)
            t0 = time.time()
            w = {}
            if form != FORMS[0]:
                w = {d: map_form(base["U"], base[d], U) for d in ("t", "m", "s")}
            th_t, e_t = fit_best(U, Tt, t, None, a.starts, 1, warm=w.get("t"))
            ct = U.last_cost
            if a.unweighted:                                   # diagnostic: each partial relative to its own size
                th_m, e_m = fit_best(U, [np.where(np.isfinite(V), T, 0) for T, V in zip(Tm, Vm)], t, None, a.starts, 1, warm=w.get("m"))
            else:
                th_m, e_m = fit_best(U, Tm, t, None, a.starts, 1, warm=w.get("m"), noise=Vm)
            cm = U.last_cost
            th_s, e_s = fit_best(U, Ts, t, None, a.starts, 1, warm=w.get("s"), noise=Vm)
            cs = U.last_cost
            if form == FORMS[0]:
                base = {"U": U, "t": th_t, "m": th_m, "s": th_s}
            lo_t = [rd_t(j, *U.modes(th_t, j)) for j in range(len(pn))]
            lo_m = [rd_m(j, *U.modes(th_m, j)) for j in range(len(pn))]
            lo_s = [rd_t(j, *U.modes(th_s, j)) for j in range(len(pn))]
            gA = float(np.median(np.array(lo_t) - np.array(free_t)))
            gB = float(np.median(np.array(lo_m) - np.array(lo_t)))
            fl = float(np.median(np.array(lo_m) - np.array(free_m)))
            gS = float(np.median(np.array(lo_s) - np.array(lo_t)))
            res.append((form, U.np_, gA, gB, fl, gS, lo_t, lo_m, lo_s))
            np.savez(os.path.join(OUT, f"step1_{a.source}{tag}_key{k}_{form[0]}_{form[1]}.npz"), th_takes=th_t, th_music=th_m, th_synth=th_s, pn=pn, fcs=fcs, N=N)
            log(f"   form {form[0]}, coupling {form[1]} ({U.np_} numbers, {time.time() - t0:.0f} s; objective takes {ct:.4g}, music {cm:.4g}, synthetic {cs:.4g}):"
                f" the takes leave on it fitted to the takes {np.round(lo_t, 1)}; to the music {np.round(lo_m, 1)}; to the synthetic music {np.round(lo_s, 1)}."
                f" Gate A gap {gA:+.1f}; music - takes {gB:+.1f}; music - free on the music {fl:+.1f}; synthetic - takes {gS:+.1f}")
        ok = [r for r in res if r[2] <= 3.0]
        ch = min(ok, key=lambda r: r[1]) if ok else min(res, key=lambda r: r[2])
        passB = ch[3] <= 3.0 and ch[4] < 0
        log(f"key {k}: gate A {'passed' if ok else 'failed'}; form {ch[0][0]}, coupling {ch[0][1]}. Gate B: music - takes {ch[3]:+.1f} dB (<= 3), music - free on"
            f" the music {ch[4]:+.1f} (< 0) -> {'PASS' if passB else 'FAIL'}; synthetic music - takes {ch[5]:+.1f} ({'within' if ch[5] <= 3 else 'outside'} 3 dB:"
            f" {'the noise alone allows it' if ch[5] <= 3 else 'the noise alone already prevents it'}). Medians: music {np.median(ch[7]):.1f},"
            f" synthetic {np.median(ch[8]):.1f}, takes' form {np.median(ch[6]):.1f}, free on the music {np.median(free_m):.1f}, free on the takes {np.median(free_t):.1f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bands", "energy", "lag", "step1"])
    ap.add_argument("--source", default=SUM)
    ap.add_argument("--band", type=int, default=None)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--s0", type=float, default=0.03)
    ap.add_argument("--keys", default="")
    ap.add_argument("--t0", type=float, default=0.1)
    ap.add_argument("--t1", type=float, default=3.0)
    ap.add_argument("--sub", type=int, default=2)
    ap.add_argument("--starts", type=int, default=12)
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--unweighted", action="store_true")
    a = ap.parse_args()
    {"bands": cmd_bands, "energy": cmd_energy, "lag": cmd_lag, "step1": cmd_step1}[a.cmd](a)

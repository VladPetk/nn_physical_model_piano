"""The grown synth (docs/grown_synth.md): a modal bank as the predictor of each sample, in innovation form.

``y_t = p_t + e_t``. Each mode follows the innovation with a gain from a decoupled Kalman filter whose covariance is
driven by the schedule alone (a burst of process noise at each strike, a floor after it), never by the signal. The
kernel is ``pianonn/csrc/grown.c`` (plain C, built on first use into ``pianonn/csrc/build``); ``reference_run`` is the
slow numpy definition the tests compare it with.

Units here: frequencies in Hz, decay rates in 1/s (amplitude e-folds per second; T60 = 6.908 / rate), bandwidths in Hz.
"""

import ctypes
import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SR = 24000
SRC = os.path.join(os.path.dirname(__file__), "csrc", "grown.c")
_LIB = None
_dp = ctypes.POINTER(ctypes.c_double)
_ip = ctypes.POINTER(ctypes.c_int)
_bp = ctypes.POINTER(ctypes.c_ubyte)


class _MP(ctypes.Structure):
    _fields_ = [("T", ctypes.c_int), ("K", ctypes.c_int), ("NC", ctypes.c_int), ("NG", ctypes.c_int),
                ("frame", ctypes.c_int), ("NF", ctypes.c_int), ("cl", _ip), ("grp", _ip),
                ("om", _dp), ("al", _dp), ("dk", _dp), ("om_d", _dp), ("al_d", _dp), ("dk_d", _dp),
                ("Q", _dp), ("qfl", _dp), ("w", _dp), ("dmp", _dp), ("act", _bp), ("cpl", _bp),
                ("R", ctypes.c_double), ("xc", _ip), ("xpos", _ip), ("xoff", _ip), ("xsz", _ip), ("QX", _dp),
                ("Rf", _dp), ("ford", _ip), ("ftol", ctypes.c_double), ("gfl", _dp)]


def lib():
    """The compiled kernel (built with MSVC's cl on first use, again when the source changes)."""
    global _LIB
    if _LIB is not None:
        return _LIB
    src = open(SRC, "rb").read()
    tag = hashlib.sha1(src).hexdigest()[:10]
    build = os.path.join(os.path.dirname(SRC), "build")
    os.makedirs(build, exist_ok=True)
    dll = os.path.join(build, f"grown_{tag}.dll")
    if not os.path.exists(dll):
        from .cuda_ext import _msvc_env

        _msvc_env()
        obj = os.path.join(build, f"grown_{tag}.obj")
        out = subprocess.run(["cl", "/nologo", "/O2", "/arch:AVX2", "/LD", SRC, f"/Fo{obj}", f"/Fe{dll}"],
                             capture_output=True, text=True, cwd=build)
        if out.returncode or not os.path.exists(dll):
            raise RuntimeError("grown.c did not build:\n" + out.stdout + out.stderr)
    L = ctypes.CDLL(dll)
    L.modal_run.argtypes = [ctypes.POINTER(_MP), _dp, ctypes.c_int, _dp, _dp, ctypes.c_int, _ip, _dp, _dp,
                            ctypes.POINTER(ctypes.c_double)]
    L.modal_run.restype = ctypes.c_int
    L.modal_grad.argtypes = [ctypes.POINTER(_MP), _dp, _dp, _dp, _dp, _dp]
    L.modal_grad.restype = ctypes.c_int
    _LIB = L
    return L


def _d(a):
    return np.ascontiguousarray(a, dtype=np.float64)


class Bank:
    """One clip's filter: the modes, their clusters and groups, and the schedule.

    f, rate [K]: frequency (Hz) and decay rate (1/s) of the states; f_d, rate_d: the design values the covariance
    uses (default: the same). cluster [K]: cluster id per mode: the modes of one cluster always share a covariance
    block (default: each mode alone). grp [K]: group (key) per mode. Q [K]: burst variance scale; qfl [K]: floor
    process noise per sample; w [NG, NF]: burst weight per sample by group and frame; R: measurement noise variance.
    cpl [NG, NF]: frames in which all of a group's modes share one block (the strike). dmp [NG, NF] with dk [K]: an
    added decay rate (1/s) times the mode's sensitivity; act [NG, NF]: activity."""

    def __init__(self, f, rate, Q, qfl, w, R, *, cluster=None, grp=None, f_d=None, rate_d=None, dk=None, dk_d=None,
                 dmp=None, act=None, cpl=None, frame=8, sr=SR, xc=None, CX=None, Rf=None, ftol=0.0, gfl=None):
        self.sr = sr
        self.K = K = len(f)
        self.f, self.rate = _d(f), _d(rate)
        self.f_d = self.f.copy() if f_d is None else _d(f_d)
        self.rate_d = self.rate.copy() if rate_d is None else _d(rate_d)
        self.Q, self.qfl = _d(Q), _d(qfl)
        self.w = _d(np.atleast_2d(w))
        self.NG, self.NF = self.w.shape
        self.frame = int(frame)
        self.R = float(R)
        self.ftol = float(ftol)     # Hz: active modes whose neighbours in (design) frequency lie within it share a block
        self.gfl = None if gfl is None else _d(gfl)  # [NF] the floor's tracking gain per frame (replaces qfl)
        assert self.gfl is None or self.gfl.shape == (self.NF,)
        self.Rf = None if Rf is None else _d(Rf)     # [NF] the measurement noise variance per frame (else R)
        assert self.Rf is None or self.Rf.shape == (self.NF,)
        cluster = np.arange(K) if cluster is None else np.asarray(cluster)
        self.cl = np.ascontiguousarray(np.unique(cluster, return_inverse=True)[1], dtype=np.int32)
        self.NC = int(self.cl.max()) + 1 if K else 0
        self.grp = np.ascontiguousarray(np.zeros(K) if grp is None else grp, dtype=np.int32)
        self.dk = np.zeros(K) if dk is None else _d(dk)
        self.dk_d = self.dk.copy() if dk_d is None else _d(dk_d)
        self.dmp = None if dmp is None else _d(np.atleast_2d(dmp))
        self.act = None if act is None else np.ascontiguousarray(np.atleast_2d(act), dtype=np.uint8)
        self.cpl = None if cpl is None else np.ascontiguousarray(np.atleast_2d(cpl), dtype=np.uint8)
        assert self.grp.max(initial=0) < self.NG
        for a in (self.dmp, self.act, self.cpl):
            assert a is None or a.shape == (self.NG, self.NF)
        for a in (self.rate, self.f_d, self.rate_d, self.Q, self.qfl, self.dk, self.dk_d):
            assert a.shape == (K,)
        # the burst's covariance inside excitation clusters: xc [K] ids (-1: none), CX {id: complex [m, m]}, the
        # covariance of the cluster's complex amplitudes (modes in index order); its diagonal must be 2 Q
        self.xc = self.xpos = self.xoff = self.xsz = self.QX = None
        if xc is not None and CX:
            xc = np.asarray(xc)
            ids = [c for c in np.unique(xc) if c >= 0 and c in CX and np.sum(xc == c) > 1]
            self.xc = np.full(K, -1, np.int32)
            self.xpos = np.zeros(K, np.int32)
            off, sz, qx = [], [], []
            for n_, c in enumerate(ids):
                k = np.nonzero(xc == c)[0]
                assert len(np.unique(self.cl[k])) == 1, "the modes of an excitation cluster must share a cluster"
                C = np.asarray(CX[c])
                assert C.shape == (len(k), len(k))
                self.xc[k] = n_
                self.xpos[k] = np.arange(len(k))
                off.append(sum(len(q) for q in qx))
                sz.append(len(k))
                qx.append(np.stack([C.real / 2, -C.imag / 2], -1).reshape(-1))
            if ids:
                self.xoff = np.ascontiguousarray(off, dtype=np.int32)
                self.xsz = np.ascontiguousarray(sz, dtype=np.int32)
                self.QX = _d(np.concatenate(qx))
            else:
                self.xc = self.xpos = None

    def _mp(self, T):
        assert T <= self.NF * self.frame + self.frame, "the schedule is shorter than the clip"
        sr = self.sr
        keep = [_d(2 * np.pi * self.f / sr), _d(self.rate / sr), _d(2 * np.pi * self.f_d / sr), _d(self.rate_d / sr),
                _d(self.dk / sr), _d(self.dk_d / sr)]
        p = lambda a: a.ctypes.data_as(_dp)
        mp = _MP(T, self.K, self.NC, self.NG, self.frame, self.NF, self.cl.ctypes.data_as(_ip),
                 self.grp.ctypes.data_as(_ip), p(keep[0]), p(keep[1]), p(keep[4]), p(keep[2]), p(keep[3]), p(keep[5]),
                 p(self.Q), p(self.qfl), p(self.w), None if self.dmp is None else p(self.dmp),
                 None if self.act is None else self.act.ctypes.data_as(_bp),
                 None if self.cpl is None else self.cpl.ctypes.data_as(_bp), self.R,
                 None if self.QX is None else self.xc.ctypes.data_as(_ip),
                 None if self.QX is None else self.xpos.ctypes.data_as(_ip),
                 None if self.QX is None else self.xoff.ctypes.data_as(_ip),
                 None if self.QX is None else self.xsz.ctypes.data_as(_ip),
                 None if self.QX is None else p(self.QX), None if self.Rf is None else p(self.Rf),
                 None, 0.0, None if self.gfl is None else p(self.gfl))
        if self.ftol > 0:
            ford = np.ascontiguousarray(np.argsort(self.f_d, kind="stable"), dtype=np.int32)
            keep.append(ford)
            mp.ford = ford.ctypes.data_as(_ip)
            mp.ftol = 2 * np.pi * self.ftol / sr
        return mp, keep

    def run(self, x, freerun=False, want_F=False, snap_t=None, want_gains=False):
        """Teacher forced: x = y -> e. Free run: x = e -> y. Returns out, or (out, extras) with F [T] and the states
        (complex [NS, K]) and gains at the samples snap_t."""
        x = _d(x)
        T = len(x)
        mp, keep = self._mp(T)
        out = np.empty(T)
        F = np.empty(T) if want_F else None
        ns, st, snap, gs = 0, None, None, None
        if snap_t is not None:
            st = np.ascontiguousarray(snap_t, dtype=np.int32)
            ns = len(st)
            snap = np.zeros(ns * 2 * self.K)
            gs = np.zeros(ns * 2 * self.K) if want_gains else None
        work = ctypes.c_double(0.0)
        rc = lib().modal_run(ctypes.byref(mp), x.ctypes.data_as(_dp), int(freerun), out.ctypes.data_as(_dp),
                             None if F is None else F.ctypes.data_as(_dp), ns,
                             None if st is None else st.ctypes.data_as(_ip),
                             None if snap is None else snap.ctypes.data_as(_dp),
                             None if gs is None else gs.ctypes.data_as(_dp), ctypes.byref(work))
        if rc:
            raise MemoryError("modal_run")
        if not want_F and snap_t is None:
            return out
        ex = {"F": F, "work": work.value}
        if snap is not None:
            s = snap.reshape(ns, 2, self.K)
            ex["states"] = s[:, 0] + 1j * s[:, 1]
            if gs is not None:
                g = gs.reshape(ns, 2, self.K)
                ex["gains"] = g[:, 0] + 1j * g[:, 1]
        return out, ex

    def grad(self, y, de):
        """dL/df (per Hz), dL/drate (per 1/s), dL/ddk for a loss with dL/de = de; the design values held fixed."""
        y, de = _d(y), _d(de)
        mp, keep = self._mp(len(y))
        g = [np.zeros(self.K) for _ in range(3)]
        rc = lib().modal_grad(ctypes.byref(mp), y.ctypes.data_as(_dp), de.ctypes.data_as(_dp),
                              *[a.ctypes.data_as(_dp) for a in g])
        if rc:
            raise MemoryError("modal_grad")
        return g[0] * 2 * np.pi / self.sr, g[1] / self.sr, g[2] / self.sr


def floor_q(bw, rate, R, sr=SR):
    """The floor process noise per sample that gives an isolated mode a steady tracking gain of 2 pi bw / sr
    (a tracking bandwidth of about bw Hz), for decay rate ``rate`` (1/s) and measurement noise R."""
    g0 = 2 * np.pi * np.asarray(bw, dtype=np.float64) / sr
    return R * (0.5 * g0 ** 2 + 2 * (np.asarray(rate) / sr) * g0)


def burst_window(NF, frame, on_samples, lead_ms=0.5, len_ms=4.0, gains=None, sr=SR):
    """[NF] burst weight per sample: a raised-cosine window of len_ms starting lead_ms before each onset (in samples),
    each with unit sum over its samples times its gain."""
    w = np.zeros(NF)
    t = (np.arange(NF) + 0.5) * frame
    n = len_ms * 1e-3 * sr
    for i, on in enumerate(np.atleast_1d(on_samples)):
        a = on - lead_ms * 1e-3 * sr
        ph = (t - a) / n
        win = np.where((ph > 0) & (ph < 1), 0.5 - 0.5 * np.cos(2 * np.pi * np.clip(ph, 0, 1)), 0.0)
        tot = win.sum() * frame
        if tot > 0:
            w += win / tot * (1.0 if gains is None else gains[i])
    return w


def frame_log_power(e, n=64):
    """The mean square of e per frame of n samples (the tail short of a frame is dropped)."""
    m = len(e) // n
    return np.mean(np.asarray(e[:m * n]).reshape(m, n) ** 2, 1)


def bits_over_floor(e, R, n=64, lo=None, hi=None):
    """Gaussian bits per sample over the noise floor, with the scale profiled per frame: mean_f 0.5 log2(m_f / R).
    0 when e is white noise of variance R. lo, hi: a sample range."""
    e = e[lo:hi]
    return float(np.mean(0.5 * np.log2(frame_log_power(e, n) / R + 1e-300)))


def frame_loss(e, n=64, eps=0.0):
    """L = sum_f 0.5 ln(m_f + eps) / NF_total... returns (sum over frames of 0.5 ln(m_f + eps), dL/de, frames)."""
    m = len(e) // n
    ee = e[:m * n].reshape(m, n)
    ms = np.mean(ee ** 2, 1) + eps
    de = np.zeros(len(e))
    de[:m * n] = (ee / (n * ms[:, None])).reshape(-1)
    return float(0.5 * np.log(ms).sum()), de, m


def band_loss(e, R, N=256, H=128, blk=4, want_grad=True):
    """The band-wise likelihood: the innovation's short-time spectrum (Hann frames of N, hop H), its power averaged
    over blocks of blk frames per bin, and the sum of 0.5 ln(block power / white floor) over blocks and bins.
    This is what a density with a short-term spectral envelope pays (the mean log spectrum is the log of the
    one-step prediction error, Kolmogorov), so each band is scored against its own level and a strong leak in one band
    does not hide a weak one in another. Returns (sum, dL/de, number of terms); 0 per term for white noise of
    variance R (apart from the profiling bias)."""
    win = np.hanning(N + 1)[:N]
    Mf = (len(e) - N) // H + 1
    Mf -= Mf % blk
    idx = np.arange(Mf)[:, None] * H + np.arange(N)[None]
    E = np.fft.rfft(e[idx] * win, axis=1)
    Pw = np.abs(E) ** 2
    nb = Mf // blk
    B = Pw.reshape(nb, blk, -1).mean(1) + 1e-300
    white = R * np.sum(win ** 2)
    L = float(0.5 * np.log(B / white).sum())
    if not want_grad:
        return L, None, B.size
    G = np.repeat(0.5 / (blk * B), blk, axis=0)                 # dL/dP per frame and bin
    Z = np.zeros((Mf, N), complex)
    Z[:, :N // 2 + 1] = G * E
    dX = 2.0 * N * np.fft.ifft(Z, axis=1).real * win
    de = np.zeros(len(e))
    np.add.at(de, idx, dX)
    return L, de, B.size


def pmap(fn, items, workers=None):
    """Map over clips in threads (the kernel releases the GIL)."""
    workers = workers or min(len(items), max(1, (os.cpu_count() or 4) - 4))
    if workers <= 1 or len(items) <= 1:
        return [fn(it) for it in items]
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def strike_coupling(NF, frame, on_samples, f0, periods=4.0, lead_ms=0.5, min_ms=4.0, sr=SR, max_ms=1e9):
    """[NF] uint8: the frames in which a key's modes are all coupled: from lead_ms before each onset (samples) for
    ``periods`` periods of its fundamental f0 (at least min_ms, at most max_ms)."""
    c = np.zeros(NF, np.uint8)
    t = (np.arange(NF) + 0.5) * frame
    n = min(max(periods / f0, min_ms * 1e-3), max_ms * 1e-3) * sr
    for on in np.atleast_1d(on_samples):
        a = on - lead_ms * 1e-3 * sr
        c[(t >= a) & (t < a + n)] = 1
    return c


def cluster_by_frequency(f, tol=3.0):
    """Cluster ids for modes: chains of modes whose neighbours in frequency lie within tol Hz."""
    f = np.asarray(f, dtype=np.float64)
    order = np.argsort(f, kind="stable")
    ids = np.empty(len(f), np.int64)
    ids[order] = np.concatenate([[0], np.cumsum(np.diff(f[order]) > tol)]) if len(f) else []
    return ids


def reference_run(bank, y, freerun=False):
    """The definition, slow (numpy, a full covariance matrix masked to the current blocks each step). Returns out, F."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    K, sr = bank.K, bank.sr
    T = len(y)
    n = 2 * K
    h = np.zeros(n)
    h[0::2] = 1.0
    s = np.zeros(n)
    P = np.zeros((n, n))
    out, Fs = np.empty(T), np.empty(T)
    on = np.zeros(K, bool)
    for t in range(T):
        f = min(t // bank.frame, bank.NF - 1)
        if t % bank.frame == 0:
            d = np.zeros(K) if bank.dmp is None else bank.dmp[bank.grp, f]
            a = np.ones(K, bool) if bank.act is None else bank.act[bank.grp, f].astype(bool)
            ch = np.repeat(a != on, 2)
            s[ch] = 0.0
            P[ch, :] = 0.0
            P[:, ch] = 0.0
            on = a
            cp = np.zeros(K, bool) if bank.cpl is None else bank.cpl[bank.grp, f].astype(bool)
            adj = (bank.cl[:, None] == bank.cl[None]) | ((bank.grp[:, None] == bank.grp[None]) & cp[:, None] & cp[None])
            if bank.ftol > 0:
                o = [k for k in np.argsort(bank.f_d, kind="stable") if on[k]]
                for a_, b_ in zip(o[:-1], o[1:]):
                    if bank.f_d[b_] - bank.f_d[a_] < bank.ftol:
                        adj[a_, b_] = adj[b_, a_] = True
            adj &= on[:, None] & on[None]
            comp = connected_components(csr_matrix(adj), directed=False)[1]
            comp = np.where(on, comp, -1 - np.arange(K))
            b2 = np.repeat(comp, 2)
            mask = (b2[:, None] == b2[None]).astype(np.float64)
            P = P * mask
            Phi, Phid = np.zeros((n, n)), np.zeros((n, n))
            for k in range(K):
                for M, ff, rr, dd in ((Phi, bank.f[k], bank.rate[k], bank.dk[k]),
                                      (Phid, bank.f_d[k], bank.rate_d[k], bank.dk_d[k])):
                    r = np.exp(-(rr + dd * d[k]) / sr)
                    c, sn = r * np.cos(2 * np.pi * ff / sr), r * np.sin(2 * np.pi * ff / sr)
                    M[2 * k:2 * k + 2, 2 * k:2 * k + 2] = [[c, -sn], [sn, c]]
            qfl = bank.qfl if bank.gfl is None else bank.R * (0.5 * bank.gfl[f] ** 2 + 2 * (bank.rate_d / sr) * bank.gfl[f])
            q = np.where(on, bank.Q * bank.w[bank.grp, f] + qfl, 0.0)
            Qm = np.diag(np.repeat(q, 2))
            if bank.QX is not None:
                for i in range(K):
                    for j in range(K):
                        if i != j and bank.xc[i] >= 0 and bank.xc[i] == bank.xc[j] and on[i] and on[j] and mask[2 * i, 2 * j]:
                            sz = bank.xsz[bank.xc[i]]
                            a, b = bank.QX[bank.xoff[bank.xc[i]] + (bank.xpos[i] * sz + bank.xpos[j]) * 2:][:2]
                            wq = bank.w[bank.grp[i], f]
                            Qm[2 * i:2 * i + 2, 2 * j:2 * j + 2] = wq * np.array([[a, b], [-b, a]])
        pred = h @ s
        v = P @ h
        F = (bank.R if bank.Rf is None else bank.Rf[f]) + h @ v
        e = y[t] if freerun else y[t] - pred
        s = Phi @ (s + v / F * e)
        P = Phid @ ((P - np.outer(v, v) / F) * mask) @ Phid.T + Qm
        out[t] = pred + e if freerun else e
        Fs[t] = F
    return out, Fs

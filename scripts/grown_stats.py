"""A piano from its music by statistics (docs/from_music.md): first tests on Pianoteq. CPU only.

    python scripts/grown_stats.py synth                      # known answer 0: the six pieces as a sum of isolated takes
    python scripts/grown_stats.py energy --source sum        # the energy fit on that sum (the answer is exact)
    python scripts/grown_stats.py energy --source pianoteq   # ... on Pianoteq's render (answer: the isolated takes, the
                                                             # pedal takes, the soft-pedal takes)
    python scripts/grown_stats.py energy --source off        # ... on the render with Sympathetic Resonance at 0
    python scripts/grown_stats.py lag --source pianoteq      # lag products by passes, the mode search on them

Nothing is cut out of the music. In a narrow band around a partial the recording is a slow complex signal z(t). Its
energy |z|^2 is, on average over the strikes' phases, the sum of each sounding note's energy, so every moment of the
music is one row of a linear system whose unknowns are tables: per (key, partial) the energy against the time since
the strike, by velocity, sustain pedal and soft pedal. The mixture (which strikes sound, since when) is the MIDI.
The fit minimises the Itakura-Saito divergence by multiplicative updates (the maximum-likelihood fit when a row
scatters in proportion to its mean, as a sum of components with random phases does); the tables stay non-negative.

What a row does not model, and how it is treated: a note's sound after its damper has fallen (rows from the damper's
fall until the bank's damper rate has taken 40 dB off get no weight); other keys' attacks (a short table per register).

Logs and tables: runs/grown/stats/<source>/.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import scipy.sparse as sp
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.bench import effective_ends  # noqa: E402

SR = 24000
TAKES = "data/pianoteq/steinway_d_dry"
MUSIC = {"pianoteq": "data/pianoteq/steinway_d_dry_music", "take2": "data/pianoteq/steinway_d_dry_music_take2", "wet": "", "wet_off": "",
         "off": "runs/grown/stats/render_off", "sum": "runs/grown/stats/sum_of_takes"}
BANK = "runs/grown/step3/bank_n54"
OUT = "runs/grown/stats"
WET = {"wet": "pianoteq", "wet_off": "off"}      # the same audio through a hall the fit does not see, note-ons scattered
HALL_T60, HALL_DR_DB, ONSET_SD = 2.0, 3.0, 0.006
HALF, TAPER, OVER = 12.0, 0.4, 2             # the band: +-12 Hz, Gaussian taper sigma 4.8 Hz, sampled at 48 Hz
KNOTS = np.array([30.0, 50.0, 70.0, 90.0, 112.0])
EDGES = np.array([-0.1, -0.03, 0.03, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 3.7, 4.5, 5.5, 7.0, 9.0, 12.0, 16.0])
EDGES_N = np.array([-0.1, 0.03, 0.2, 0.45, 0.8, 1.3, 2.0, 3.0, 4.5, 7.0, 16.0])      # nuisance partials
EDGES_K = np.array([-0.1, -0.03, 0.03, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0])                # other keys' attacks (and, in a hall, what they leave)
NT, NTN, NK, NV = len(EDGES) - 1, len(EDGES_N) - 1, len(EDGES_K) - 1, len(KNOTS)
LAST_DAMPER = 91
MAXP = 4                                   # partials up to this number get full tables (the others one table each)
# the bands: centred on these (key, partial number)
BANDS = [(33, 1), (40, 1), (45, 1), (48, 1), (57, 1), (60, 1), (69, 1), (72, 1), (76, 1), (84, 1)]


def logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, "a", encoding="utf-8")

    def log(s=""):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


# ---------------------------------------------------------------- the bank's partials, the pieces, the takes

def partials(rate_max=None):
    """Every key's partials from the grown banks: (key, partial number, centre Hz, damper rate). The centre is the
    power-weighted mean of the partial's modes; with rate_max, of its modes that decay slower than that (1/s): the fast
    ones are broad and can sit Hz away (the bank's key 33 partial 3: 160.7 Hz on all modes, 164.4 on the slow ones,
    164.5 in the takes). Over 100 partials of 15 keys the slow modes' centre is within 0.14 Hz of the takes' peak in
    the median, 1.5 at most; all modes 0.46 and 6.3 (run 2026-12-02)."""
    out = []
    for k in range(21, 109):
        z = np.load(os.path.join(BANK, f"key{k}.npz"))
        q = z["Q"].mean(0)
        f0 = 440.0 * 2 ** ((k - 69) / 12)
        for cl in np.unique(z["cluster"]):
            m = z["cluster"] == cl
            if rate_max is not None and np.any(m & (z["rate"] < rate_max)):
                m = m & (z["rate"] < rate_max)
            fc = float(np.sum(z["f"][m] * q[m]) / np.sum(q[m]))
            out.append((k, int(round(fc / f0)), fc, float(z["damp"])))
    return out


def six():
    import pickle
    ex = pickle.load(open("data/pianoteq/bench/bench.pkl", "rb"))
    ids = []
    for e in ex:
        if e["id"] not in ids:
            ids.append(e["id"])
    return ids


def piece_rows(source, which="six"):
    root = MUSIC["pianoteq"]
    idx = json.load(open(os.path.join(root, "index.json")))
    keep = set(six()) if which == "six" else None
    rows = [r for r in idx if keep is None or r["id"] in keep]
    rows.sort(key=lambda r: r["duration"])
    return rows


def load_midi(r):
    with np.load(os.path.join(MUSIC["pianoteq"], r["midi"])) as z:
        return {k: z[k] for k in z.files}


def step_at(t_, v_, t, default=0.0):
    if not len(t_):
        return np.full(len(t), default)
    k = np.searchsorted(t_, t, side="right") - 1
    return np.where(k >= 0, v_[np.clip(k, 0, None)], default)


_SO = {}


def strikes_for(r, source):
    """strikes_of, kept per piece (the notes' ends are slow to work out)."""
    if (r["id"], source) not in _SO:
        key, on, end, vel, ped, soft = strikes_of(load_midi(r), source)
        if source in WET:                                            # the fit knows the delay law, not each strike's own delay
            j = np.random.default_rng(abs(hash(r["id"])) % (2 ** 31)).normal(0.0, ONSET_SD, len(on))
            on, end = on + j, end + j
        _SO[(r["id"], source)] = (key, on, end, vel, ped, soft)
    return _SO[(r["id"], source)]


def fast_ends(n, ped_t, ped_v):
    """effective_ends: a note sounds until its key-up or, if the pedal is down then, until the pedal next goes up."""
    pt, down = np.asarray(ped_t, float), np.asarray(ped_v) >= 64
    if not len(pt):
        return n[:, 2].copy()
    ups = pt[~down]
    k = np.searchsorted(pt, n[:, 2], side="right") - 1
    held = (k >= 0) & down[np.clip(k, 0, None)]
    j = np.searchsorted(ups, n[:, 2], side="right")
    nxt = np.where(j < len(ups), ups[np.clip(j, 0, max(len(ups) - 1, 0))] if len(ups) else 0.0, n[:, 2] + 10.0)
    return np.where(held, nxt, n[:, 2])


def strikes_of(z, source):
    """key, on, end (the damper's fall), velocity, sustain pedal (0/1, shortly after the strike), soft pedal 0..1."""
    n = z["notes"]
    key, on, vel = n[:, 0].astype(int), n[:, 1].copy(), n[:, 3].copy()
    if source.startswith("sum"):                                # the sum of takes: no pedals, velocities on the takes' grid
        tv = np.array(take_index()["vels"], float)
        vel = tv[np.argmin(np.abs(vel[:, None] - tv[None, :]), 1)]
        end = np.minimum(fast_ends(n, z["sustain_t"], z["sustain_v"]), on + 6.0)
        return key, on, end, vel, np.zeros(len(on)), np.zeros(len(on))
    end = fast_ends(n, z["sustain_t"], z["sustain_v"])
    ped = (step_at(z["sustain_t"], z["sustain_v"], on + 0.25) >= 64).astype(float)
    soft = np.clip(step_at(z["soft_t"], z["soft_v"], on) / 127.0, 0.0, 1.0)
    return key, on, end, vel, ped, soft


_TI = {}


def take_index():
    if not _TI:
        idx = json.load(open(os.path.join(TAKES, "index.json")))
        by = {}
        for r in idx:
            by.setdefault((r["set"], r["key"], r["vel"]), []).append(r)
        _TI.update(by=by, vels=sorted({r["vel"] for r in idx if r["set"] == "main"}))
    return _TI


_HALL = {}


def hall_ir():
    """A delta and a noise tail from 5 ms on: T60 2 s, the direct sound 3 dB over the reverberant energy. Fixed seed."""
    if "h" not in _HALL:
        n = int(3.0 * SR)
        t = np.arange(n) / SR
        tail = np.random.default_rng(2026).standard_normal(n) * 10 ** (-3 * t / HALL_T60)
        tail[:int(0.005 * SR)] = 0
        h = tail * np.sqrt(10 ** (-HALL_DR_DB / 10) / np.sum(tail ** 2))
        h[0] = 1.0
        _HALL["h"] = h
    return _HALL["h"]


def through_hall(y):
    from scipy.signal import fftconvolve
    return fftconvolve(y, hall_ir())[:len(y)]


TAKES_WET = [False]


def take_audio(r):
    y, _ = sf.read(os.path.join(TAKES, r["file"]), start=r["start"], frames=r["length"], dtype="float64", always_2d=True)
    if TAKES_WET[0]:
        return through_hall(np.concatenate([y[:, 0], np.zeros(3 * SR)]))
    return y[:, 0]


# ---------------------------------------------------------------- the band signal

def band_signal(X, n, fc, half=HALF, taper=TAPER, over=OVER):
    """The band fc +- half of a signal (its rfft X, length n) as a complex baseband signal: the signal there is
    Re(z e^{i 2 pi fc' t}). Returns (z, its sample rate, fc' = the bin the band is centred on)."""
    df = SR / n
    k0, B = int(round(fc / df)), int(round(half / df))
    k = np.arange(-B, B)
    M = 2 * B * over
    full = np.zeros(M, complex)
    full[k % M] = X[k0 + k] * np.exp(-0.5 * (k * df / (half * taper)) ** 2)
    return np.fft.ifft(full) * (M / n) * 2, M * df, k0 * df


def piece_audio(source, r):
    if source.startswith("sum"):
        return np.load(os.path.join(MUSIC["sum"], r["id"] + ".npy")).astype(np.float64)
    if source in WET:
        return through_hall(piece_audio(WET[source], r))
    y, sr = sf.read(os.path.join(MUSIC[source], r["audio"]), dtype="float64", always_2d=True)
    assert sr == SR
    return y[:, 0]


def band_cache(source, rows, bands, log):
    """z per piece and band, cached. bands: list of fc. Returns {piece id: (list of z, fs)}."""
    d = os.path.join(OUT, "cache", source)
    os.makedirs(d, exist_ok=True)
    out = {}
    for r in rows:
        p = os.path.join(d, r["id"] + ".npz")
        have = {}
        if os.path.exists(p):
            with np.load(p) as c:
                have = {k: c[k] for k in c.files}
        need = [fc for fc in bands if f"z{fc:.3f}" not in have]
        if need:
            t0 = time.time()
            y = piece_audio(source, r)
            X = np.fft.rfft(y)
            for fc in need:
                z, fs, _ = band_signal(X, len(y), fc)
                have[f"z{fc:.3f}"] = z.astype(np.complex64)
                have[f"fs{fc:.3f}"] = np.array(fs)
            np.savez(p, **have)
            log(f"   band signals of {r['id'][-40:]}: {len(need)} bands, {time.time() - t0:.0f} s")
        out[r["id"]] = ([have[f"z{fc:.3f}"] for fc in bands], [float(have[f"fs{fc:.3f}"]) for fc in bands])
    return out


# ---------------------------------------------------------------- known answer 0: a sum of isolated takes

def cmd_synth(a):
    log = logger(os.path.join(OUT, "sum", "synth.txt"))
    os.makedirs(MUSIC["sum"], exist_ok=True)
    ti = take_index()
    damp = {k: float(np.load(os.path.join(BANK, f"key{k}.npz"))["damp"]) for k in range(21, 109)}
    rng = np.random.default_rng(0)
    cache = {}
    for r in piece_rows("sum", a.which):
        if a.which == "all" and os.path.exists(os.path.join(OUT, "cache", "sum", r["id"] + ".npz")):
            continue
        z = load_midi(r)
        key, on, end, vel, _, _ = strikes_of(z, "sum")
        y = np.zeros(int((r["duration"] + 1.0) * SR), np.float32)
        for k, t0, t1, v in zip(key, on, end, vel):
            rows = ti["by"][("main", int(k), int(v))]
            tk = rows[rng.integers(len(rows))]
            ck = (int(k), int(v), tk["take"])
            if ck not in cache:
                cache[ck] = take_audio(tk)
            x = cache[ck]
            i0 = int(round(t0 * SR)) - tk["note_on"]
            ne = tk["note_on"] + int(round((t1 - t0) * SR))             # the damper falls here
            seg = x[:min(len(x), ne + SR)].copy()
            if len(seg) > ne and k <= LAST_DAMPER:
                seg[ne:] *= np.exp(-damp[int(k)] * np.arange(len(seg) - ne) / SR)
            elif len(seg) > ne:
                seg = seg[:max(ne, 1)]                                 # keys without a damper: cut where the fit's end is
            j0, j1 = max(i0, 0), min(i0 + len(seg), len(y))
            y[j0:j1] += seg[j0 - i0:j1 - i0].astype(np.float32)
        np.save(os.path.join(MUSIC["sum"], r["id"] + ".npy"), y)
        log(f"{r['id'][-40:]}: {len(key)} strikes, {len(y) / SR:.0f} s, peak {20 * np.log10(np.max(np.abs(y)) + 1e-12):.1f} dBFS")
        if a.which == "all":                                         # 27.5 h: keep the band signals, not the audio
            band_cache("sum", [r], bands_fc(partials()), log)
            os.remove(os.path.join(MUSIC["sum"], r["id"] + ".npy"))
        if len(cache) > 3000:
            cache.clear()


# ---------------------------------------------------------------- the design of one band

class Band:
    """The unknowns of one band and the rows of the pieces. Targets: partials 1-4 of a key within 6 Hz of the centre
    (full tables: pedal 2 x soft 2 x velocity knots x time); other partials in the band: one table against time;
    all other keys: an attack table per register."""

    def __init__(self, fc, parts, no_pedal=False, hall=None):
        self.fc = fc
        self.hall = hall                                             # (share of the level at the damper's fall, energy decay rate 1/s) or None
        self.tail_only = False                                       # only the tails' entries (to read the hall's numbers)
        inb = [p for p in parts if abs(p[2] - fc) < HALF]
        self.targets = [p for p in inb if p[1] <= MAXP and abs(p[2] - fc) < 6.0]
        self.nuis = [p for p in inb if p not in self.targets]
        self.NP, self.NS = (1, 1) if no_pedal else (2, 2)
        self.tsize = self.NP * self.NS * NV * NT
        self.col_t = {(p[0], p[1]): i * self.tsize for i, p in enumerate(self.targets)}
        base = len(self.targets) * self.tsize
        self.col_n = {(p[0], p[1]): base + i * NTN for i, p in enumerate(self.nuis)}
        self.col_k = base + len(self.nuis) * NTN
        self.col_floor = self.col_k + 4 * NK
        self.ncol = self.col_floor + 1
        self.bykey = {}
        for p in inb:
            self.bykey.setdefault(p[0], []).append(p)
        self.pexp = {u: np.full(NV - 1, 3.5) for u in self.col_t}    # the velocity exponent between knots
        self.I, self.J, self.V, self.y, self.w, self.z = [], [], [], [], [], []
        self.nrow = 0
        self.meta = []                                               # per piece: (row offset, rows, fs, strikes)

    def tcol(self, u, ped, soft, vi, b):
        return self.col_t[u] + ((ped * self.NS + soft) * NV + vi) * NT + b

    def add_piece(self, z, fs, key, on, end, vel, ped, soft):
        R = len(z)
        t = np.arange(R) / fs
        drop = np.zeros(R, bool)
        I, J, V = [], [], []
        strikes = []
        reg = np.clip((key - 21) // 22, 0, 3)
        inb = np.isin(key, list(self.bykey))
        o = np.nonzero(~inb)[0]                                      # the other keys: their attacks only, all at once
        if len(o) and not self.tail_only:
            nk = int(np.ceil((EDGES_K[-1] - EDGES_K[0]) * fs)) + 1
            rr = np.ceil((on[o] + EDGES_K[0]) * fs).astype(np.int64)[:, None] + np.arange(nk)[None, :]
            tau = rr / fs - on[o][:, None]
            ok = (tau < EDGES_K[-1]) & (rr >= 0) & (rr < R)
            b = np.clip(np.searchsorted(EDGES_K, tau, side="right") - 1, 0, NK - 1)
            I.append(rr[ok]); J.append((self.col_k + reg[o][:, None] * NK + b)[ok])
            V.append(np.broadcast_to(((vel[o] / 60.0) ** 3.5)[:, None], rr.shape)[ok])
        for s in np.nonzero(inb)[0]:
            k = int(key[s])
            for p in self.bykey[k]:
                u = (p[0], p[1])
                damped = k <= LAST_DAMPER
                tmax = on[s] + EDGES[-1]
                t_end = min(end[s], tmax) if damped else tmax
                r0, r1 = max(int(np.ceil((on[s] + EDGES[0]) * fs)), 0), min(int(np.ceil(t_end * fs)) - 1, R - 1)
                tail = None
                if damped and end[s] < tmax:                         # after the damper: no weight until 40 dB down
                    d = min(1.0, 40.0 / (8.686 * max(p[3], 1.0))) + 0.1
                    if self.hall is not None:                        # ... with a hall: the tail it leaves, from the level it had
                        d = 0.15
                        q0, q1 = min(int(np.ceil((end[s] + d) * fs)), R), min(int(np.ceil((end[s] + 40.0 / (4.343 * self.hall[1])) * fs)), R)
                        if q1 > q0 and end[s] > on[s]:
                            tail = (np.arange(q0, q1), self.hall[0] * np.exp(-self.hall[1] * (t[q0:q1] - end[s])), end[s] - on[s] - 0.02)
                    drop[max(int(np.floor((end[s] - 0.04) * fs)), 0):min(int(np.ceil((end[s] + d) * fs)), R)] = True
                if r1 < r0:
                    continue
                rr = np.arange(r0, r1 + 1)
                tau = t[rr] - on[s]
                if u in self.col_t:
                    b = np.clip(np.searchsorted(EDGES, tau, side="right") - 1, 0, NT - 1)
                    v = float(np.clip(vel[s], 1, 127))
                    i = int(np.clip(np.searchsorted(KNOTS, v, side="right") - 1, 0, NV - 2))
                    a = float(np.clip((v - KNOTS[i]) / (KNOTS[i + 1] - KNOTS[i]), 0.0, 1.0))
                    pe = self.pexp[u][i]
                    vw = [(i, (1 - a) * (v / KNOTS[i]) ** pe), (i + 1, a * (v / KNOTS[i + 1]) ** pe)]
                    pd = int(ped[s]) if self.NP == 2 else 0
                    sw = [(0, 1.0 - soft[s]), (1, soft[s])] if self.NS == 2 else [(0, 1.0)]
                    for vi, wv in vw:
                        for si, ws in sw:
                            if wv * ws > 1e-6:
                                if not self.tail_only:
                                    I.append(rr); J.append(self.tcol(u, pd, si, vi, b)); V.append(np.full(len(rr), wv * ws))
                                if tail is not None:
                                    be = int(np.clip(np.searchsorted(EDGES, tail[2], side="right") - 1, 0, NT - 1))
                                    I.append(tail[0]); J.append(np.full(len(tail[0]), self.tcol(u, pd, si, vi, be))); V.append(wv * ws * tail[1])
                    strikes.append((s, u, on[s], t_end, v, pd, soft[s]))
                else:
                    b = np.clip(np.searchsorted(EDGES_N, tau, side="right") - 1, 0, NTN - 1)
                    if not self.tail_only:
                        I.append(rr); J.append(self.col_n[u] + b); V.append(np.full(len(rr), (vel[s] / 60.0) ** 3.5))
                    if tail is not None:
                        be = int(np.clip(np.searchsorted(EDGES_N, tail[2], side="right") - 1, 0, NTN - 1))
                        I.append(tail[0]); J.append(np.full(len(tail[0]), self.col_n[u] + be)); V.append((vel[s] / 60.0) ** 3.5 * tail[1])
        I.append(np.arange(R)); J.append(np.full(R, self.col_floor)); V.append(np.zeros(R) if self.tail_only else np.ones(R))
        self.I.append(np.concatenate(I) + self.nrow); self.J.append(np.concatenate(J)); self.V.append(np.concatenate(V))
        self.y.append(np.abs(z) ** 2); self.w.append(~drop); self.z.append(z)
        self.meta.append((self.nrow, R, fs, strikes))
        self.nrow += R

    def matrix(self):
        A = sp.csr_matrix((np.concatenate(self.V), (np.concatenate(self.I), np.concatenate(self.J))), shape=(self.nrow, self.ncol))
        return A, np.concatenate(self.y).astype(np.float64), np.concatenate(self.w)

    def solve(self, iters=400, log=None):
        A, y, keep = self.matrix()
        A = A[keep]
        y = y[keep]
        sup = np.asarray(A.sum(0)).ravel()
        ok = sup > 0
        A = A[:, ok]
        scale = float(np.mean(y))
        yn = y / scale
        x = np.full(A.shape[1], 1.0) * (np.mean(yn) / max(float(A.sum(1).mean()), 1e-9))
        AT = A.T.tocsr()
        eps = 1e-9
        for it in range(iters):
            pred = A @ x + eps
            x *= (AT @ (yn / pred ** 2)) / np.maximum(AT @ (1.0 / pred), 1e-300)
            x = np.maximum(x, 1e-14)
            if log and (it + 1) % 100 == 0:
                d = float(np.mean(yn / pred - np.log(yn / pred + 1e-300) - 1))
                log(f"      iteration {it + 1}: Itakura-Saito divergence per row {d:.4f}")
        full = np.full(self.ncol, np.nan)
        full[ok] = x * scale
        self.x, self.kept = full, float(np.mean(keep))
        pred = A @ x + eps
        self.div = float(np.mean(yn / pred - np.log(yn / pred + 1e-300) - 1))
        return full

    def table(self, u):
        return self.x[self.col_t[u]:self.col_t[u] + self.tsize].reshape(self.NP, self.NS, NV, NT)

    def support(self, u):
        """Strikes per cell [pedal, soft (nearest), knot (nearest)]: how many reached each time bin with weight."""
        n = np.zeros((self.NP, self.NS, NV, NT))
        for off, R, fs, strikes in self.meta:
            for s, uu, on, t_end, v, pd, soft in strikes:
                if uu != u:
                    continue
                vi = int(np.argmin(np.abs(KNOTS - v)))
                si = int(round(soft)) if self.NS == 2 else 0
                n[pd, si, vi] += (EDGES[:-1] < t_end - on)
        return n

    def refine_exponents(self):
        for u in self.col_t:
            T = np.nan_to_num(self.table(u))
            e = T[..., 2:12].sum((0, 1, 3))                           # per knot, over 0.03-2 s, every pedal state
            for i in range(NV - 1):
                if e[i] > 0 and e[i + 1] > 0:
                    self.pexp[u][i] = float(np.clip(np.log(e[i + 1] / e[i]) / np.log(KNOTS[i + 1] / KNOTS[i]), 0.5, 8.0))


def build(source, bands_fc, parts, rows, log, no_pedal=False, pexp=None, hall=None, tail_only=False):
    cache = band_cache(source, rows, bands_fc, log)
    out = []
    for bi, fc in enumerate(bands_fc):
        B = Band(fc, parts, no_pedal=no_pedal, hall=hall)
        B.tail_only = tail_only
        if pexp is not None:
            B.pexp = pexp[bi]
        for r in rows:
            key, on, end, vel, ped, soft = strikes_for(r, source)
            zs, fss = cache[r["id"]]
            B.add_piece(zs[bi], fss[bi], key, on, end, vel, ped, soft)
        out.append(B)
    return out


# ---------------------------------------------------------------- the answer from the isolated takes

def take_table(u, fc, tset, vel):
    """Energy by time bin of the takes of one (set, key, velocity) in the band: [takes, NT] (nan where the take does
    not reach)."""
    rows = take_index()["by"].get((tset, u[0], int(vel)), [])
    out = []
    for r in rows:
        x = take_audio(r)
        x = np.concatenate([x, np.zeros(SR)])
        z, fs, _ = band_signal(np.fft.rfft(x), len(x), fc, over=8)
        tau = np.arange(len(z)) / fs - r["note_on"] / SR
        reach = r["hold"] + (r["tail"] if r.get("sustain", 0) else 0.0)
        e = np.full(NT, np.nan)
        for b in range(NT):
            m = (tau >= EDGES[b]) & (tau < EDGES[b + 1])
            if EDGES[b + 1] <= reach and m.any():
                e[b] = np.mean(np.abs(z[m]) ** 2)
        out.append(e)
    return np.array(out)


def compare(B, source, log, min_strikes=10):
    """The fitted tables against the takes. Returns rows (u, pedal, soft, knot, bin, fit dB, answer dB, strikes, takes' spread dB)."""
    res = []
    for u in B.col_t:
        T, N = B.table(u), B.support(u)
        for pd, si, tset in ((0, 0, "main"), (1, 0, "pedal"), (0, 1, "soft")):
            if B.NP == 1 and (pd or si):
                continue
            for vi, v in enumerate(KNOTS):
                ans = take_table(u, B.fc, tset, v)
                if not len(ans):
                    continue
                m = np.nanmean(ans, 0)
                sp_ = np.abs(10 * np.log10(ans[0] / ans[1])) if len(ans) > 1 else np.full(NT, np.nan)
                top = np.nanmax(m)
                for b in range(2, NT):
                    if np.isfinite(m[b]) and m[b] > top * 1e-4 and N[pd, si, vi, b] >= min_strikes and np.isfinite(T[pd, si, vi, b]):
                        res.append((u[0], u[1], pd, si, v, b, 10 * np.log10(T[pd, si, vi, b] + 1e-300), 10 * np.log10(m[b]), N[pd, si, vi, b], sp_[b]))
    return np.array(res)


def summarise(res, log, title):
    if not len(res):
        log(f"{title}: no cells")
        return
    err = res[:, 6] - res[:, 7]

    def line(m, name):
        if m.sum() < 5:
            return
        log(f"   {name:<44s} n {int(m.sum()):5d}: median {np.median(err[m]):+5.2f} dB, median abs {np.median(np.abs(err[m])):4.2f}, p90 abs {np.percentile(np.abs(err[m]), 90):5.2f};"
            f" two takes differ by {np.nanmedian(res[m, 9]):4.2f}")
    log(title)
    for (pd, si, name) in ((0, 0, "pedal up, no soft pedal"), (1, 0, "pedal down"), (0, 1, "soft pedal")):
        m0 = (res[:, 2] == pd) & (res[:, 3] == si)
        line(m0, name)
        for lo, hi, nm in ((2, 6, "0.03-0.45 s"), (6, 12, "0.45-2 s"), (12, 17, "2-5.5 s"), (17, NT, "5.5 s on")):
            line(m0 & (res[:, 5] >= lo) & (res[:, 5] < hi), "      " + nm)
        for lo, hi in ((10, 30), (30, 100), (100, 1e9)):
            line(m0 & (res[:, 8] >= lo) & (res[:, 8] < hi), f"      cells with {lo}-{int(min(hi, 99999))} strikes")
    keys = np.unique(res[:, 0])
    for k in keys:
        for pn in np.unique(res[res[:, 0] == k, 1]):
            m = (res[:, 0] == k) & (res[:, 1] == pn) & (res[:, 2] == 0) & (res[:, 3] == 0)
            line(m, f"   key {int(k)} partial {int(pn)}, pedal up")
            m = (res[:, 0] == k) & (res[:, 1] == pn) & (res[:, 2] == 1)
            line(m, f"   key {int(k)} partial {int(pn)}, pedal down")


def bands_fc(parts):
    by = {(p[0], p[1]): p[2] for p in parts}
    return [by[b] for b in BANDS]


def cmd_energy(a):
    tag = ("_" + a.bands.replace(",", "_")) if a.bands else ""
    log = logger(os.path.join(OUT, a.source, f"energy_{a.which}{tag}.txt"))
    parts = getattr(a, "parts", None) or partials()
    fcs = bands_fc(parts)
    if a.bands:
        by = {(p[0], p[1]): p[2] for p in parts}
        fcs = [by[b] for b in BANDS if f"{b[0]}" in a.bands.split(",")]
    if getattr(a, "fcs", None):                                  # band centres given directly (scripts/grown_unison.py)
        fcs = list(a.fcs)
    rows = piece_rows(a.source, a.which)
    log(f"== energy fit, source {a.source}, {len(rows)} pieces ({sum(r['duration'] for r in rows) / 60:.0f} min), {len(fcs)} bands, half width {HALF} Hz")
    t0 = time.time()
    allres = []
    halls = []
    TAKES_WET[0] = a.source in WET
    for fc_ in fcs:
        hall = None
        if a.source in WET and not a.no_hall:
            # the hall's two numbers from the moments when every note of the band has been damped: there the band holds
            # only tails, each starting from the level its note had (the tables), so the level and the decay are read off
            hall = (0.15, 13.816 / 1.2)                                  # a start away from the truth
            T60S = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5)
            for rnd in range(3):
                Bh = build(a.source, [fc_], parts, rows, log, hall=hall)[0]
                xh = np.nan_to_num(Bh.solve(iters=150))
                _, y, keep = Bh.matrix()
                p_other = build(a.source, [fc_], parts, rows, log)[0].matrix()[0] @ xh
                qs = [build(a.source, [fc_], parts, rows, log, hall=(1.0, 13.816 / t60), tail_only=True)[0].matrix()[0] @ xh for t60 in T60S]
                pure = keep & (qs[4] > 10 * p_other) & (y > 0) & (qs[4] > 1e-4 * np.max(qs[4])) & (np.min(qs, 0) > 0)
                sc = [float(np.var(np.log(y[pure]) - np.log(q[pure]))) for q in qs]
                i = int(np.argmin(sc))
                c = float(np.exp(np.mean(np.log(y[pure]) - np.log(qs[i][pure])) + 0.5772))       # the mean of the log of a scattered energy lies 2.5 dB low
                hall = (c, 13.816 / T60S[i])
                log(f"band {fc_:.1f} Hz, round {rnd + 1}: {int(pure.sum())} moments hold only tails; T60 {T60S[i]:.2f} s (spread of the log error per T60: {' '.join(f'{v:.2f}' for v in sc)}),"
                    f" a tail at {c:.2f} of the level at the damper's fall")
            log(f"band {fc_:.1f} Hz: hidden: T60 {HALL_T60} s; the reverberant share of the energy {1 / (1 + 10 ** (HALL_DR_DB / 10)):.2f}")
            halls.append((fc_, hall[0], 13.816 / hall[1]))
        B = build(a.source, [fc_], parts, rows, log, no_pedal=a.source.startswith("sum"), hall=hall)[0]
        for rnd in range(2):                                         # the second round with the fitted velocity exponents
            if rnd:
                B.refine_exponents()
                B2 = build(a.source, [B.fc], parts, rows, log, no_pedal=a.source.startswith("sum"), pexp=[B.pexp], hall=hall)[0]
                B2.pexp = B.pexp
                B = B2
            B.solve(iters=a.iters)
        res = compare(B, a.source, log)
        nst = sum(len(m[3]) for m in B.meta)
        log(f"band {B.fc:7.1f} Hz: targets {[(p[0], p[1]) for p in B.targets]}, {len(B.nuis)} other partials, {B.ncol} unknowns, {B.nrow} rows ({100 * B.kept:.0f} % with weight), {nst} target strikes")
        summarise(res, log, f"  band {B.fc:.1f} Hz")
        allres.append(res)
        np.savez(os.path.join(OUT, a.source, f"band_{a.which}_{B.fc:.1f}.npz"), x=B.x, res=res, targets=np.array([(p[0], p[1]) for p in B.targets]),
                 pexp=np.array([B.pexp[u] for u in B.col_t]), T=np.array([B.table(u) for u in B.col_t]), N=np.array([B.support(u) for u in B.col_t]), fc=B.fc)
    allres = np.concatenate([r for r in allres if len(r)])
    np.save(os.path.join(OUT, a.source, f"energy_{a.which}{tag}_cells.npy"), allres)
    summarise(allres, log, f"== all bands ({time.time() - t0:.0f} s)")
    if halls:
        h = np.array(halls)
        log(f"== the hall over {len(h)} bands: T60 {' '.join(f'{v:.2f}' for v in h[:, 2])} s (hidden {HALL_T60}); tail share {' '.join(f'{v:.2f}' for v in h[:, 1])} (reverberant share {1 / (1 + 10 ** (HALL_DR_DB / 10)):.2f})")

# ---------------------------------------------------------------- Pianoteq again, a parameter changed

def _render_job(job):
    import tempfile
    from scipy.signal import resample_poly
    import pianoteq_notes as P
    import pianoteq_music as M
    r, out, params = job
    path = os.path.join(out, r["audio"])
    if os.path.exists(path):
        return r["id"], "skipped"
    z = load_midi(r)
    seconds = float(z["notes"][:, 2].max()) + 3.0
    with tempfile.TemporaryDirectory() as d:
        mid = os.path.join(d, "piece.mid")
        M.write_midi(z, mid)
        eng, pt = P.make_plugin(os.path.abspath(os.path.join(TAKES, "state.bin")))
        for i, v in params.items():
            pt.set_parameter(i, v)
        P.flush(eng, pt)
        pt.load_midi(mid, clear_previous=True, beats=False, all_events=True)
        eng.render(seconds)
        x = eng.get_audio()[:2].astype(np.float64)
    y = (resample_poly(x, 1, P.SR_RENDER // P.SR_OUT, axis=1) * P.GAIN).T
    sf.write(path + ".part", y.astype(np.float32), P.SR_OUT, subtype="PCM_24", format="FLAC")
    os.replace(path + ".part", path)
    return r["id"], f"ok {seconds:.0f} s, peak {20 * np.log10(np.abs(y).max()):.1f} dBFS"


def cmd_render(a):
    """The six pieces through Pianoteq with Sympathetic Resonance (parameter 45) at 0: source ``off``."""
    from multiprocessing import Pool
    out = MUSIC["off"]
    os.makedirs(os.path.join(out, "audio"), exist_ok=True)
    log = logger(os.path.join(out, "render.log"))
    with Pool(a.workers) as pool:
        for pid, status in pool.imap_unordered(_render_job, [(r, out, {45: 0.0}) for r in piece_rows("off", a.which)]):
            log(f"{pid}: {status}")

# ---------------------------------------------------------------- the interaction: what the pedal does to a note's own table

def cmd_inter(a):
    """The pedal's signature S = pedal take - plain take (dB, isolated takes, resonance on) per cell of a note's own
    table. Does the pedal-down table fitted from music carry it? D = fitted pedal-down table - plain take. With the
    resonance on D should follow S (slope 1); from the render with the resonance at 0 it should not (slope 0)."""
    wet = a.source in WET
    TAKES_WET[0] = wet
    son, soff = ("wet", "wet_off") if wet else ("pianoteq", "off")
    log = logger(os.path.join(OUT, "inter", f"inter_{'wet_' if wet else ''}{a.which}.txt"))
    import glob
    cells = {}
    for src in (son, soff):
        for f in sorted(glob.glob(os.path.join(OUT, src, f"band_{a.which}_*.npz"))):
            z = np.load(f)
            if "T" not in z.files:
                continue
            fc = float(z["fc"])
            for ti, (k, pn) in enumerate(z["targets"]):
                for vi in (0, 2, 4):
                    key = (int(k), int(pn), vi, fc)
                    if key not in cells:
                        m, pdl = take_table((int(k), int(pn)), fc, "main", KNOTS[vi]), take_table((int(k), int(pn)), fc, "pedal", KNOTS[vi])
                        cells[key] = {"main": np.nanmean(m, 0), "pedal": np.nanmean(pdl, 0)} if len(m) and len(pdl) else None
                    if cells[key] is not None:
                        cells[key][src] = (z["T"][ti, 1, 0, vi], z["N"][ti, 1, 0, vi], z["T"][ti, 0, 0, vi], z["N"][ti, 0, 0, vi])
    # the same without any take on the fitted side: the pedal-down table minus the pedal-up table of the same fit.
    # With the resonance off the pedal changes nothing, so this difference should not follow S at all.
    for nmin in (30, 100):
        rows = []
        for (k, pn, vi, fc), c in cells.items():
            if c is None or son not in c or soff not in c:
                continue
            top = np.nanmax(c["main"])
            for b in range(3, NT):
                if not (np.isfinite(c["main"][b]) and np.isfinite(c["pedal"][b]) and c["main"][b] > top * 1e-4):
                    continue
                v = [c[x][j][b] for x in (son, soff) for j in range(4)]          # T ped, N ped, T up, N up; on then off
                if min(v[1], v[3], v[5], v[7]) >= nmin and min(v[0], v[2], v[4], v[6]) > 0 and np.isfinite(v).all():
                    rows.append((k, pn, vi, b, 10 * np.log10(c["pedal"][b] / c["main"][b]), 10 * np.log10(v[0] / v[2]), 10 * np.log10(v[4] / v[6])))
        r = np.array(rows)
        if len(r) < 10:
            log(f"within the fit, cells with {nmin}+ strikes in both pedal states and both renders: {len(r)}, too few")
            continue
        ok = (np.abs(r[:, 5]) < 30) & (np.abs(r[:, 6]) < 30)
        r = r[ok]
        S, Don, Doff = r[:, 4], r[:, 5], r[:, 6]
        sl = lambda y: float(np.sum((S - S.mean()) * (y - y.mean())) / np.sum((S - S.mean()) ** 2))
        log(f"within the fit (pedal-down table - pedal-up table), cells with {nmin}+ strikes in both pedal states and both renders: n {len(S)} ({len(set(map(tuple, r[:, :2])))} key-partials), S rms {np.sqrt(np.mean(S ** 2)):.2f} dB")
        log(f"   resonance on : slope on S {sl(Don):+.2f}, r {np.corrcoef(S, Don)[0, 1]:+.2f}, rms of the difference {np.sqrt(np.mean(Don ** 2)):.2f} dB")
        log(f"   resonance off: slope on S {sl(Doff):+.2f}, r {np.corrcoef(S, Doff)[0, 1]:+.2f}, rms of the difference {np.sqrt(np.mean(Doff ** 2)):.2f} dB")
        big = np.abs(S) >= 2
        if big.sum() >= 5:
            log(f"   cells with |S| >= 2 dB (n {int(big.sum())}): sign right in {100 * np.mean(np.sign(Don[big]) == np.sign(S[big])):.0f} % on, {100 * np.mean(np.sign(Doff[big]) == np.sign(S[big])):.0f} % off")
        for lo, hi, nm in ((3, 6, "0.1-0.45 s"), (6, 9, "0.45-1 s"), (9, 12, "1-2 s"), (12, NT, "2 s on")):
            m = (r[:, 3] >= lo) & (r[:, 3] < hi)
            if m.sum() >= 8:
                f_ = lambda y: float(np.sum((S[m] - S[m].mean()) * (y[m] - y[m].mean())) / np.sum((S[m] - S[m].mean()) ** 2))
                log(f"      {nm}: n {int(m.sum())}, S rms {np.sqrt(np.mean(S[m] ** 2)):.2f} dB; slope on {f_(Don):+.2f}, off {f_(Doff):+.2f}; rms of the off difference {np.sqrt(np.mean(Doff[m] ** 2)):.2f} dB")
    for nmin in (30, 100):
        rows = []
        for (k, pn, vi, fc), c in cells.items():
            if c is None or son not in c or soff not in c:
                continue
            top = np.nanmax(c["main"])
            for b in range(3, NT):
                if not (np.isfinite(c["main"][b]) and np.isfinite(c["pedal"][b]) and c["main"][b] > top * 1e-4):
                    continue
                Ton, Non, Toff, Noff = c[son][0][b], c[son][1][b], c[soff][0][b], c[soff][1][b]
                if min(Non, Noff) >= nmin and np.isfinite(Ton) and np.isfinite(Toff) and Ton > 0 and Toff > 0:
                    S = 10 * np.log10(c["pedal"][b] / c["main"][b])
                    rows.append((k, pn, vi, b, S, 10 * np.log10(Ton / c["main"][b]), 10 * np.log10(Toff / c["main"][b])))
        r = np.array(rows)
        if len(r) < 10:
            log(f"cells with {nmin}+ strikes: {len(r)}, too few")
            continue
        S, Don, Doff = r[:, 4], r[:, 5], r[:, 6]
        ok = (np.abs(Don) < 30) & (np.abs(Doff) < 30)
        S, Don, Doff, r = S[ok], Don[ok], Doff[ok], r[ok]
        sl = lambda y: float(np.sum((S - S.mean()) * (y - y.mean())) / np.sum((S - S.mean()) ** 2))
        cc = lambda y: float(np.corrcoef(S, y)[0, 1])
        log(f"cells with {nmin}+ strikes under the pedal in both renders: n {len(S)} ({len(set(map(tuple, r[:, :2])))} key-partials); the pedal's signature S: rms {np.sqrt(np.mean(S ** 2)):.2f} dB, |S| >= 2 dB in {int(np.sum(np.abs(S) >= 2))}")
        log(f"   resonance on : fitted pedal-down table - plain take against S: slope {sl(Don):+.2f}, r {cc(Don):+.2f}; rms of (D - S) {np.sqrt(np.mean((Don - S) ** 2)):.2f} dB, rms of D {np.sqrt(np.mean(Don ** 2)):.2f}")
        log(f"   resonance off: the same                                      : slope {sl(Doff):+.2f}, r {cc(Doff):+.2f}; rms of (D - S) {np.sqrt(np.mean((Doff - S) ** 2)):.2f} dB, rms of D {np.sqrt(np.mean(Doff ** 2)):.2f}")
        big = np.abs(S) >= 2
        if big.sum() >= 5:
            log(f"   cells with |S| >= 2 dB (n {int(big.sum())}): the sign of D agrees with S in {100 * np.mean(np.sign(Don[big]) == np.sign(S[big])):.0f} % with the resonance on, {100 * np.mean(np.sign(Doff[big]) == np.sign(S[big])):.0f} % with it off;"
                f" median |D - S| {np.median(np.abs(Don[big] - S[big])):.2f} dB on, {np.median(np.abs(Doff[big] - S[big])):.2f} off")
        for lo, hi, nm in ((3, 6, "0.1-0.45 s"), (6, 9, "0.45-1 s"), (9, 12, "1-2 s"), (12, NT, "2 s on")):
            m = (r[:, 3] >= lo) & (r[:, 3] < hi)
            if m.sum() >= 8:
                s1 = float(np.sum((S[m] - S[m].mean()) * (Don[m] - Don[m].mean())) / np.sum((S[m] - S[m].mean()) ** 2))
                s0 = float(np.sum((S[m] - S[m].mean()) * (Doff[m] - Doff[m].mean())) / np.sum((S[m] - S[m].mean()) ** 2))
                log(f"      {nm}: n {int(m.sum())}, S rms {np.sqrt(np.mean(S[m] ** 2)):.2f} dB; slope on {s1:+.2f}, off {s0:+.2f}")

# ---------------------------------------------------------------- lag products by passes, and the mode search on them

PRE, T_TAB, T0, T_USE = 0.06, 5.0, 0.1, 3.0          # a table runs from PRE before the strike to T_TAB after it


def pooled(R):
    """The lag table summed along its diagonals over a third of its length: sum_l R[a + l, b + l]. For one strike this
    is the matrix the single-note search uses (its sliding windows' H H^H, grown_fit.esprit_modes)."""
    n = len(R)
    Lw = n // 3
    K = n - Lw + 1
    C = np.zeros((K, K), complex)
    for l in range(Lw):
        C += R[l:l + K, l:l + K]
    return (C + C.conj().T) / 2


def esprit_lag(R, fs, M):
    """Damped modes from a lag-product table (uniform grid): the shift of the M leading eigenvectors of the pooled table."""
    w, U = np.linalg.eigh(pooled(R))
    Us = U[:, ::-1][:, :M]
    lam = np.linalg.eigvals(np.linalg.lstsq(Us[:-1], Us[1:], rcond=None)[0])
    return np.angle(lam) * fs / (2 * np.pi), -np.log(np.abs(lam) + 1e-300) * fs


def captured(R, off, rate, fs):
    """The share of a lag table's trace inside the span of the modes."""
    V = np.exp(np.outer(np.arange(len(R)) / fs, -rate + 2j * np.pi * off))
    Q, _ = np.linalg.qr(V)
    return float(np.real(np.trace(Q.conj().T @ R @ Q)) / max(np.real(np.trace(R)), 1e-300))


def take_signals(u, fc_abs, tset, t1):
    """The takes' band signals over T0..t1 after the strike: list of (z, tau, the band's centre)."""
    out = []
    for (ts, k, v), rows in take_index()["by"].items():
        if ts != tset or k != u[0] or v < 30 or v > 112:
            continue
        for r in rows:
            x = np.concatenate([take_audio(r), np.zeros(4 * SR)])
            z, fs, fcc = band_signal(np.fft.rfft(x), len(x), fc_abs, over=4)
            tau = np.arange(len(z)) / fs - r["note_on"] / SR
            reach = r["hold"] + (r["tail"] if r.get("sustain", 0) else 0.0)
            m = (tau >= T0) & (tau < min(t1, reach - 0.05))
            out.append((z[m], tau[m], fcc, fs))
    return out


def left_over(takes, f_abs, rate):
    """What the takes leave outside the modes, dB (least squares per take, pooled)."""
    res = tot = 0.0
    for z, tau, fcc, fs in takes:
        V = np.exp(np.outer(tau, -rate + 2j * np.pi * (f_abs - fcc)))
        res += np.sum(np.abs(z - V @ np.linalg.lstsq(V, z, rcond=None)[0]) ** 2)
        tot += np.sum(np.abs(z) ** 2)
    return 10 * np.log10(res / tot + 1e-30)


def valid_modes(R, fs, M, max_off=HALF * 0.6):
    off, rate = esprit_lag(R, fs, M)
    ok = (np.abs(off) < max_off) & (rate > -0.05) & (rate < 80.0)         # roots outside the band or growing are dropped
    return off[ok], np.clip(rate[ok], 0.05, None)


def cv_error(Ra, Rb, fs, M, guard=2):
    """Modes searched in one half of the strikes (Ra), that half's table reduced to their span, against the other
    half's table (Rb), off the diagonal (the diagonal carries what the tables do not model). Relative squared error."""
    off, rate = valid_modes(Ra, fs, M)
    if not len(off):
        return float("nan")
    V = np.exp(np.outer(np.arange(len(Ra)) / fs, -rate + 2j * np.pi * off))
    Q, _ = np.linalg.qr(V)
    Pa = Q @ (Q.conj().T @ Ra @ Q) @ Q.conj().T
    i, j = np.indices(Ra.shape)
    m = np.abs(i - j) > guard
    return float(np.sum(np.abs((Rb - Pa)[m]) ** 2) / max(np.sum(np.abs(Rb[m]) ** 2), 1e-300))


def choose_order(Ra, Rb, fs, max_modes=8):
    """The number of modes that predicts the left-out strikes' table best (both ways, averaged)."""
    e = np.array([0.5 * (cv_error(Ra, Rb, fs, M) + cv_error(Rb, Ra, fs, M)) for M in range(1, max_modes + 1)])
    if not np.isfinite(e).any():
        return None, e
    best = float(np.nanmin(e))
    M = int(np.nonzero(e <= best * 1.01)[0][0]) + 1                      # the smallest order within 1 % of the best
    return M, e


def envelope_test(takes_by_vel, off, rate, Rf, fs, fc, Tq, rng):
    """One partial built from what the music gave, against the takes, by the envelope reading on file (the RMS
    difference of the envelopes in dB over 0.1-2.95 s). Per velocity: two takes | the energy table's own envelope
    (interpolated between its time bins) | the main pattern of the lag table on the music's modes, brought to the
    energy table | a take refitted on the music's modes (what the modes cost as a basis)."""
    te = np.arange(int(T0 * fs), int(2.95 * fs)) / fs
    V = np.exp(np.outer(np.arange(len(Rf)) / fs + T0, -rate + 2j * np.pi * off))
    Vp = np.linalg.pinv(V)
    Sm = Vp @ Rf @ Vp.conj().T
    w_, U_ = np.linalg.eigh((Sm + Sm.conj().T) / 2)
    Ve = np.exp(np.outer(te, -rate + 2j * np.pi * off))
    wid = np.diff(EDGES)
    cen = 0.5 * (EDGES[:-1] + EDGES[1:])
    sel = (EDGES[:-1] >= 0.1) & (EDGES[1:] <= 2.0)
    m2 = (te >= 0.1) & (te < 2.0)
    out = []
    for vi, tk in takes_by_vel.items():
        tab = Tq[vi]
        good = np.isfinite(tab) & (tab > 1e-200)
        if not good[(cen > 0.1) & (cen < 3.0)].all() or len(tk) < 2:
            continue
        e_tab = float(np.sum((tab * wid)[sel]) / 1.9)
        zt = [np.interp(te, tau, z.real) + 1j * np.interp(te, tau, z.imag) for z, tau, _, _ in tk if tau[-1] >= 2.9]
        if len(zt) < 2:
            continue
        et = [20 * np.log10(np.abs(z) + 1e-12) for z in zt]
        masks = [e > e.max() - 40.0 for e in et]
        rms = lambda a_, b_, mk: float(np.sqrt(np.mean((a_ - b_)[mk] ** 2)))
        mean_env = np.interp(te, cen[good], 10 * np.log10(tab[good]))
        x = Ve @ U_[:, -1]
        x *= np.sqrt(e_tab / max(float(np.mean(np.abs(x[m2]) ** 2)), 1e-300))
        main = 20 * np.log10(np.abs(x) + 1e-12)
        refit = [20 * np.log10(np.abs(Ve @ np.linalg.lstsq(Ve, z, rcond=None)[0]) + 1e-12) for z in zt]
        tt = np.mean([rms(et[i], et[j], masks[j]) for i in range(len(et)) for j in range(len(et)) if i != j])
        out.append((KNOTS[vi], tt, np.mean([rms(mean_env, e, mk) for e, mk in zip(et, masks)]), np.mean([rms(main, e, mk) for e, mk in zip(et, masks)]),
                    np.mean([rms(r_, e, mk) for r_, e, mk in zip(refit, et, masks)]), float(w_[-1] / max(np.sum(np.clip(w_, 0, None)), 1e-300))))
    return out


def cmd_lag(a):
    log = logger(os.path.join(OUT, a.source, f"lag_{a.which}{('_' + a.bands.replace(',', '_')) if a.bands else ''}.txt"))
    parts = getattr(a, "parts", None) or partials()
    by = {(p[0], p[1]): p[2] for p in parts}
    fcs = [by[b] for b in BANDS if not a.bands or f"{b[0]}" in a.bands.split(",")]
    if getattr(a, "fcs", None):
        fcs = list(a.fcs)
    rows = piece_rows(a.source, a.which)
    cache = band_cache(a.source, rows, fcs, log)
    rng = np.random.default_rng(1)
    bank = {}
    summary = []
    envs = []
    for bi, fc in enumerate(fcs):
        t0 = time.time()
        B = Band(fc, parts)
        Bx = Band(fc, parts, no_pedal=a.source.startswith("sum"))               # the columns as the energy fit had them
        E = np.load(os.path.join(OUT, a.source, f"band_{a.which}_{fc:.1f}.npz"))
        T = np.nan_to_num(E["T"])
        if T.shape[1] == 1:                                              # fitted without pedal tables (the sum of takes)
            T = np.broadcast_to(T, (T.shape[0], 2, 2) + T.shape[3:])
        x = np.nan_to_num(E["x"])
        wid = np.diff(EDGES)
        sel = (EDGES[:-1] >= 0.1) & (EDGES[1:] <= 2.0)
        # a strike's gain comes from the energy table; cells the fit left empty (no strikes there) take the nearest
        # filled cell of the same partial, moved by the velocity law, so that no strike is divided by nothing
        T = T.copy()
        for ti_ in range(T.shape[0]):
            e = np.sum((T[ti_] * wid)[..., sel], -1)                     # [pedal, soft, knot]
            okc = e > 1e-5 * e.max() if e.max() > 0 else np.zeros_like(e, bool)
            for pd_ in range(2):
                for si_ in range(2):
                    for vi_ in range(NV):
                        if okc[pd_, si_, vi_]:
                            continue
                        cand = [(abs(vi_ - v2) + 10 * (p2 != pd_) + 5 * (s2 != si_), p2, s2, v2) for p2 in range(2) for s2 in range(2) for v2 in range(NV) if okc[p2, s2, v2]]
                        if cand:
                            _, p2, s2, v2 = min(cand)
                            T[ti_, pd_, si_, vi_] = T[ti_, p2, s2, v2] * (KNOTS[vi_] / KNOTS[v2]) ** 3.5
        # units: targets x pedal (2 each), then the other partials in the band
        tl = list(B.col_t)
        units = [(u, pd) for u in tl for pd in (0, 1)] + [(u, None) for u in B.col_n]
        uid = {un: i for i, un in enumerate(units)}
        fs = cache[rows[0]["id"]][1][bi]
        pre, L = int(round(PRE * fs)), int(round((PRE + T_TAB) * fs))
        tgrid = (np.arange(L) - pre) / fs
        tbin = np.clip(np.searchsorted(EDGES, tgrid, side="right") - 1, 0, NT - 1)
        nbin = np.clip(np.searchsorted(EDGES_N, tgrid, side="right") - 1, 0, NTN - 1)
        # the strikes of every piece: unit, first sample, length, gain
        S = []
        pex = {u: E["pexp"][i] for i, u in enumerate(tl)}
        Bd = build(a.source, [fc], parts, rows, log, no_pedal=a.source.startswith("sum"), pexp=[pex])[0]
        pred = Bd.matrix()[0] @ x                                        # the energy fit's prediction of every row
        for pi, r in enumerate(rows):
            roff = Bd.meta[pi][0]
            z = cache[r["id"]][0][bi].astype(np.complex128)
            key, on, end, vel, ped, soft = strikes_for(r, a.source)
            lst = []
            for s_ in range(len(key)):
                k = int(key[s_])
                if k not in B.bykey:
                    continue
                for p in B.bykey[k]:
                    u = (p[0], p[1])
                    n0 = int(round(on[s_] * fs)) - pre
                    ln = L if k > LAST_DAMPER else min(L, int((end[s_] - on[s_]) * fs) + pre)
                    if n0 < 0 or n0 + L >= len(z) or ln < pre + 2:
                        continue
                    v = float(np.clip(vel[s_], 1, 127))
                    if u in B.col_t:
                        ti = tl.index(u)
                        i = int(np.clip(np.searchsorted(KNOTS, v, side="right") - 1, 0, NV - 2))
                        aa = float(np.clip((v - KNOTS[i]) / (KNOTS[i + 1] - KNOTS[i]), 0.0, 1.0))
                        pe = float(E["pexp"][ti][i])
                        pd = int(ped[s_])
                        g = 0.0
                        for si, ws in ((0, 1 - soft[s_]), (1, soft[s_])):
                            e0, e1 = np.sum((T[ti, pd, si, i] * wid)[sel]), np.sum((T[ti, pd, si, i + 1] * wid)[sel])
                            g += ws * ((1 - aa) * (v / KNOTS[i]) ** pe * e0 + aa * (v / KNOTS[i + 1]) ** pe * e1)
                        un = uid[(u, pd)]
                    else:
                        c = Bx.col_n[u]
                        tn = x[c:c + NTN]
                        g = (v / 60.0) ** 3.5 * float(np.sum(tn[1:6] * np.diff(EDGES_N)[1:6]))
                        un = uid[(u, None)]
                    g = g / 1.9                                          # the mean energy over 0.1-2 s
                    if g <= 0:
                        continue
                    if u in B.col_t:                                     # the energy the fit expects of this strike over its own window
                        prof = T[ti, pd, int(round(soft[s_])), int(np.argmin(np.abs(KNOTS - v)))][tbin[pre:ln]]
                        own = g * float(np.mean(prof)) / max(float(np.sum((T[ti, pd, int(round(soft[s_])), int(np.argmin(np.abs(KNOTS - v)))] * wid)[sel]) / 1.9), 1e-300)
                    else:
                        own = g * float(np.mean(tn[nbin[pre:ln]])) / max(float(np.sum(tn[1:6] * np.diff(EDGES_N)[1:6]) / 1.9), 1e-300)
                    other = max(float(np.mean(pred[roff + n0 + pre:roff + n0 + ln])) - own, 0.0)   # what the fit expects of everything else there
                    rho = other / max(own, 1e-300)
                    s0 = getattr(a, "s0", None)
                    # the weight: 1 / the variance of the strike's normalised block, s0 + 2 rho + rho^2 (s0: how much one
                    # strike's own block differs from the key's mean, 0.01-0.06 on Pianoteq's takes; 2 rho: its cross terms
                    # with the rest; rho^2: the rest's own). The first runs used 1 / (rho + rho^2 + eps), nearly the same.
                    lst.append((un, n0, ln, g, 1.0 / (s0 + 2 * rho + rho * rho) if s0 is not None else 1.0 / (rho + rho * rho + a.eps)))
            S.append((z, sorted(lst, key=lambda q: q[1])))
        nU = len(units)
        R = np.zeros((nU, L, L), complex)
        half_of = [rng.integers(2, size=len(lst)) for _, lst in S]
        TU = (3.0, 2.0)                                                  # the mode search: only strikes that sound this long
        LU = [pre + int(round(t * fs)) for t in TU]
        nT = 2 * len(tl)
        for ps in range(a.passes):
            acc = np.zeros((nU, 2, L, L), complex)
            cnt = np.zeros((nU, 2, L, L))
            accL = [np.zeros((nT, 2, l_, l_), complex) for l_ in LU]
            wL = [np.zeros((nT, 2)) for _ in LU]
            w2L = [np.zeros((nT, 2)) for _ in LU]
            for (z, lst), hb in zip(S, half_of):
                n0s = np.array([q[1] for q in lst])
                for ri, (un, n0, ln, g, w) in enumerate(lst):          # w: a strike buried under others weighs little
                    Z = z[n0:n0 + ln]
                    blk = np.outer(Z, Z.conj())
                    if ps:                                               # the others' current tables taken off
                        lo, hi = np.searchsorted(n0s, n0 - L + 1), np.searchsorted(n0s, n0 + ln)
                        for sj in range(lo, hi):
                            if sj == ri:
                                continue
                            u2, m0, l2, g2, _ = lst[sj]
                            d = n0 - m0
                            i0, i1 = max(0, -d), min(ln, l2 - d)
                            if i1 - i0 > 1:
                                blk[i0:i1, i0:i1] -= g2 * R[u2, i0 + d:i1 + d, i0 + d:i1 + d]
                    acc[un, hb[ri], :ln, :ln] += (w / g) * blk
                    cnt[un, hb[ri], :ln, :ln] += w
                    if un < nT and ps == a.passes - 1:
                        for q, l_ in enumerate(LU):
                            if ln >= l_:
                                accL[q][un, hb[ri]] += (w / g) * blk[:l_, :l_]
                                wL[q][un, hb[ri]] += w
                                w2L[q][un, hb[ri]] += w * w
            Rh = acc / np.maximum(cnt, 1e-9)
            Rn = acc.sum(1) / np.maximum(cnt.sum(1), 1e-9)
            chg = float(np.sqrt(np.sum(np.abs(Rn[:2 * len(tl)] - R[:2 * len(tl)]) ** 2) / max(np.sum(np.abs(Rn[:2 * len(tl)]) ** 2), 1e-300)))
            R = Rn if ps == 0 else 0.5 * (R + Rn)                        # damped: keys struck together trade their tables
            log(f"band {fc:.1f} Hz, pass {ps + 1}: {sum(len(l) for _, l in S)} strikes in {nU} units; the targets' tables moved by {chg:.3f} ({time.time() - t0:.0f} s)")
        np.savez(os.path.join(OUT, a.source, f"lag_{a.which}_{fc:.1f}.npz"), R=R.astype(np.complex64), units=np.array([f"{u[0]}:{u[1]}:{pd}" for u, pd in units]), fs=fs,
                 W=cnt.sum(1).astype(np.float32), pre=pre,              # W: the summed weight behind each entry
                 H=Rh[:2 * len(tl)].astype(np.complex64))               # the targets' tables from two halves of the strikes
        # the mode search per target and pedal state, against the takes
        fc_abs = int(round(fc / (SR / len(S[0][0])))) * 0 + fc            # the pieces' band centres lie within 0.004 Hz of fc
        for ti, u in enumerate(tl):
            if u[1] > a.max_partial:
                continue
            for pd, tset in ((0, "main"), (1, "pedal")):
                un = uid[(u, pd)]
                i0 = pre + int(round(T0 * fs))
                nstr = int(sum(1 for _, lst in S for q in lst if q[0] == un))
                q = None
                for qq in range(len(TU)):                                # the longest table with enough strikes in each half
                    neff = wL[qq][un] ** 2 / np.maximum(w2L[qq][un], 1e-300)
                    if neff.min() >= a.min_strikes:
                        q = qq
                        break
                if q is None:
                    log(f"  key {u[0]} partial {u[1]}, pedal {'down' if pd else 'up'}: {nstr} strikes; too few sound for 2 s (effective number per half {' / '.join(f'{v:.1f}' for v in (wL[-1][un] ** 2 / np.maximum(w2L[-1][un], 1e-300)))}); not searched")
                    continue
                i1 = LU[q]
                neff = wL[q][un] ** 2 / np.maximum(w2L[q][un], 1e-300)
                Ra, Rb = accL[q][un, 0, i0:, i0:] / wL[q][un, 0], accL[q][un, 1, i0:, i0:] / wL[q][un, 1]
                Rf = accL[q][un].sum(0)[i0:, i0:] / wL[q][un].sum()
                M, cv = choose_order(Ra, Rb, fs)
                if M is None:
                    log(f"  key {u[0]} partial {u[1]}, pedal {'down' if pd else 'up'}: {nstr} strikes, nothing found")
                    continue
                off, rate = valid_modes(Rf, fs, M)
                hist = cv
                if u[0] not in bank:
                    zb = np.load(os.path.join(BANK, f"key{u[0]}.npz"))
                    bank[u[0]] = (zb["f"], zb["rate"], zb["cluster"])
                bf, br, bc = bank[u[0]]
                cl = [c_ for c_ in np.unique(bc) if abs(np.mean(bf[bc == c_]) - by[u]) < 8.0]
                mb = np.isin(bc, cl) & (np.abs(bf - fc) < HALF)
                takes = take_signals(u, fc, tset, T_USE)
                if not takes:
                    continue
                # the same search on the takes themselves (their own lag table), with as many modes as the bank has
                tk = [np.interp(np.arange(int(T0 * fs), int(T_USE * fs)) / fs, tau, z.real) + 1j * np.interp(np.arange(int(T0 * fs), int(T_USE * fs)) / fs, tau, z.imag) for z, tau, _, _ in takes
                      if tau[-1] >= T_USE - 0.1]
                Rt = sum(np.outer(q, q.conj()) / np.sum(np.abs(q) ** 2) for q in tk)
                fcc = takes[0][2]
                lo_music = left_over(takes, fc + off, rate)
                lo_bank = left_over(takes, bf[mb], br[mb])
                ot, rt = esprit_lag(Rt, fs, len(off))
                lo_take_same = left_over(takes, fcc + ot, np.clip(rt, 0.05, None))
                ot2, rt2 = esprit_lag(Rt, fs, int(mb.sum()))
                lo_take_bank = left_over(takes, fcc + ot2, np.clip(rt2, 0.05, None))
                o = np.argsort(off)
                per = []
                for Mx in range(1, 9):                                   # a diagnostic: every order, from the whole table
                    ox, rx = valid_modes(Rf, fs, Mx)
                    oy, ry = esprit_lag(Rt, fs, Mx)
                    per.append((left_over(takes, fc + ox, rx) if len(ox) else float("nan"), left_over(takes, fcc + oy, np.clip(ry, 0.05, None))))
                log(f"  key {u[0]} partial {u[1]}, pedal {'down' if pd else 'up'}: {nstr} strikes, the table from those sounding {TU[q]} s (effective number per half {neff[0]:.1f} / {neff[1]:.1f}); {len(off)} modes chosen"
                    f" (left-out error per order: {' '.join(f'{h:.3f}' for h in hist)})")
                log(f"      music: f {' '.join(f'{fc + q:.2f}' for q in off[o])} Hz, rates {' '.join(f'{q:.2f}' for q in rate[o])} 1/s")
                ob = np.argsort(bf[mb])
                log(f"      bank : f {' '.join(f'{q:.2f}' for q in bf[mb][ob])} Hz, rates {' '.join(f'{q:.2f}' for q in br[mb][ob])} 1/s")
                log(f"      the {tset} takes ({len(takes)}) over {T0}-{T_USE} s leave: on the music's modes {lo_music:.1f} dB; on the bank's {int(mb.sum())} modes {lo_bank:.1f} dB")
                log(f"      per order 1-8, modes from the music   : {' '.join(f'{q[0]:6.1f}' for q in per)}")
                log(f"      per order 1-8, searched in the takes  : {' '.join(f'{q[1]:6.1f}' for q in per)}")
                summary.append((u[0], u[1], pd, nstr, len(off), int(mb.sum()), lo_music, lo_bank, lo_take_same, lo_take_bank))
                tbv = {}
                for (z_, tau_, fcc_, fs_), (ts_, k_, v_) in zip(takes, [(ts, k, v) for (ts, k, v), rws in take_index()["by"].items() if ts == tset and k == u[0] and 30 <= v <= 112 for _ in rws]):
                    if v_ in KNOTS:
                        tbv.setdefault(int(np.nonzero(KNOTS == v_)[0][0]), []).append((z_, tau_, fcc_, fs_))
                for (vv, tt, mt, mn, rf, share) in envelope_test(tbv, off, rate, Rf, fs, fc, T[ti, pd, 0], rng):
                    log(f"      envelope reading at velocity {int(vv)}: two takes {tt:.2f} dB | the energy table's envelope against a take {mt:.2f} | the main pattern on the music's modes {mn:.2f}"
                        f" (it holds {100 * share:.0f} % of the table) | a take refitted on the music's modes {rf:.2f}")
                    envs.append((u[0], u[1], pd, vv, tt, mt, mn, rf))
    ev = np.array(envs).reshape(-1, 8)
    np.save(os.path.join(OUT, a.source, f"lag_{a.which}_env{('_' + a.bands.replace(',', '_')) if a.bands else ''}.npy"), ev)
    for pd, nm in ((0, "pedal up"), (1, "pedal down")):
        m = ev[:, 2] == pd
        if m.sum():
            log(f"== envelope reading, {nm}, {int(m.sum())} (partial, velocity) cases: median: two takes {np.median(ev[m, 4]):.2f} dB | the energy table's envelope against a take {np.median(ev[m, 5]):.2f} |"
                f" the main pattern on the music's modes {np.median(ev[m, 6]):.2f} | a take refitted on the music's modes {np.median(ev[m, 7]):.2f}")
    sm = np.array(summary).reshape(-1, 10)
    np.save(os.path.join(OUT, a.source, f"lag_{a.which}_summary{('_' + a.bands.replace(',', '_')) if a.bands else ''}.npy"), sm)
    for pd, nm in ((0, "pedal up (plain takes)"), (1, "pedal down (pedal takes)")):
        m = sm[:, 2] == pd
        if m.sum():
            log(f"== {nm}: {int(m.sum())} partials; the takes leave, median: on the music's modes {np.median(sm[m, 6]):.1f} dB, on the bank's {np.median(sm[m, 7]):.1f} dB,"
                f" on the takes' own search with the music's number of modes {np.median(sm[m, 8]):.1f} dB; music - bank: median {np.median(sm[m, 6] - sm[m, 7]):+.1f} dB,"
                f" within 3 dB in {int(np.sum(sm[m, 6] - sm[m, 7] <= 3.0))} of {int(m.sum())}; music - own search (same number of modes): median {np.median(sm[m, 6] - sm[m, 8]):+.1f} dB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "energy", "lag", "render", "inter"])
    ap.add_argument("--source", default="pianoteq")
    ap.add_argument("--which", default="six")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--no_hall", action="store_true")
    ap.add_argument("--bands", default="")
    ap.add_argument("--max_partial", type=int, default=2)
    ap.add_argument("--min_weight", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--min_strikes", type=float, default=6.0)
    a = ap.parse_args()
    {"synth": cmd_synth, "energy": cmd_energy, "render": cmd_render, "inter": cmd_inter, "lag": cmd_lag}[a.cmd](a)

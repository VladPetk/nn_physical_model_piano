"""The night's player (docs/night_spec.md 1, 5 item 5; built 2026-12-07): forms A and B from the MIDI alone, with the
tables of scripts/night1_tables.py, the mean lag, the strike's own context and the ring; rung G's player beside it.

    .venv/Scripts/python.exe scripts/night1_player.py render --pid <piece id> --t0 60 --dur 20 --form A [--ring 1]

Per strike of key k at velocity v, per partial c (in the bank's units with the soft pedal's ratio taken off, where
the scaffold's prior is P_c and a strike's power is z^H P_c^-1 z):
- the pattern: n_c(v) u_c (u_c = sqrt(w1) e1 of P_c at (k, v); the table's n after the folds' shrinkage);
- the power: P_c(v) times exp(the context's shift: sustain pedal down, soft pedal down, re-strike);
- form A: the pattern plus Pianoteq's take at the nearest velocity scaled to the rest of the power, the sum scaled to
  exactly P_c(v) (plan D3); form B: the pattern plus a draw of the rest of the power on average, in the spread's shape
  over the partial's modes as measured (the tables' shapes; the prior's where a partial has under 10 strikes);
- a partial with no table (its key never in the store) is rung G's: the take at rung G's power;
- the onset at the MIDI's time plus the mean lag of (k, v); keys 84 and up the nearest key below's (N11);
- the ring: rung G's free-string partners driven by the strike's partials with the night's g (pianonn/ring.py);
- not in it (spec 2): Pianoteq's attack waveform; the start (a later command adds it); company shifts (N4: their
  readings (b) and (c) are not made).
Through rung G's path at gain 1, the piece's pitch from the night's scan.
"""
import argparse, math, os, sys, time
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import stage2 as st2, stage2_ctx as sc, stage2_seg as sg, ring as rg
import stage2_rung1 as r1
import stage2_loop as L
import stage2_reads as R

SR = st2.SR
F64, C128 = torch.float64, torch.complex128


def load_theta(dev, models, damp):
    th = L.init_theta_1c(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    S = torch.load("runs/two_stage/rungG/fit.pt", weights_only=False, map_location="cpu")
    for n, v in S["theta"].items():
        setattr(th, n, v.to(dev))
    return th


def principal_full(D, s):
    """(u [K], Q [K, K]) at strike s's (key, velocity): u per cluster sqrt(w1) e1 of P_c = 2 Q_c^-1."""
    Q = np.asarray(D.pinv2_orig(s))
    cl = np.asarray(D.kd[int(D.key[s])]["cluster"])
    u = np.zeros(len(cl), complex)
    for c in np.unique(cl):
        ix = np.nonzero(cl == c)[0]
        Pc = 2.0 * np.linalg.inv(Q[np.ix_(ix, ix)])
        w, V = np.linalg.eigh((Pc + Pc.conj().T) / 2)
        e = V[:, -1]
        e = e * np.exp(-1j * np.angle(e.sum() if abs(e.sum()) > 1e-9 else e[np.argmax(np.abs(e))]))
        u[ix] = np.sqrt(max(float(w[-1]), 1e-300)) * e
    return u, Q


class Tables:
    def __init__(self, path):
        d = np.load(path, allow_pickle=True).item()
        self.T, self.lags, self.ctx = d["tables"], d["lags"], d["context"]
        self.shapes = d.get("shapes", {})

    def lag_ms(self, k, v):
        L_ = self.lags.get(int(k))
        return float(L_[int(np.clip(v, 1, 127)) - 1]) if L_ is not None and np.isfinite(L_[int(np.clip(v, 1, 127)) - 1]) else 0.0


def strike_amps(D, notes, src, th, models, tabs, form, rng):
    """[N] complex: every strike's amplitudes (design order), lg0 included."""
    import grown_modal as gm
    import argparse as ap_
    tabt = {k: gm.load_table(ap_.Namespace(noise=-54.0, tag="", out=sc.ATT_TABLES), k) for k in np.unique(D.key)}
    z = src.z
    A = np.zeros(D.N, complex)
    nfall = ntab = 0
    pending = []
    for s in range(D.S):
        k, v = int(D.key[s]), int(D.vel[s])
        t = float(D.t_on[s])
        take, _ = gm.strike_for(models[k], tabt[k], float(v), take=int(rng.integers(0, 3)))
        take = take[D.kd[k]["order"]]
        u, Q = principal_full(D, s)
        mk = th.mode_kc[k].cpu().numpy()
        vb_ = np.array(sorted(vv for vv in models[k].gv if vv is not None))
        vb = int(np.argmin(np.abs(vb_ - v)))
        sus = sc.step_value(z.get("sustain_t", np.zeros(0)), z.get("sustain_v", np.zeros(0)), np.array([t]))[0]
        soft = sc.step_value(z.get("soft_t", np.zeros(0)), z.get("soft_v", np.zeros(0)), np.array([t]))[0]
        j = int(D.note_idx[s])
        prev = np.nonzero((notes[:, 0] == k) & (notes[:, 1] < notes[j, 1]))[0]
        restrike = bool(len(prev)) and src.ends[prev[np.argmax(notes[prev, 1])]] > notes[j, 1]
        xc = np.array([sus >= 64, soft >= 64, restrike], float)
        zv = np.zeros(len(mk), complex)
        for c in np.unique(mk):
            ix = np.nonzero(mk == c)[0]
            Pinv = 0.5 * Q[np.ix_(ix, ix)]
            pw = lambda x: float(np.real(np.conj(x) @ Pinv @ x))
            T = tabs.T.get((k, int(c))) if tabs is not None else None
            if T is None or not np.isfinite(T["P"][v - 1]) or T["mass"][v - 1] < 1.0:
                zv[ix] = take[ix] * math.exp(0.5 * float(th.pow_off[int(c), vb]))           # rung G's
                nfall += 1
                continue
            ntab += 1
            C = tabs.ctx.get((k, int(c)))
            P = float(T["P"][v - 1]) * (math.exp(float(C["shift"] @ xc)) if C is not None else 1.0)
            pat = complex(T["n"][v - 1]) * u[ix]
            rest = max(P - abs(complex(T["n"][v - 1])) ** 2, 0.0)
            if form == "A":
                r_ = take[ix] * math.sqrt(rest / max(pw(take[ix]), 1e-30))
                x = pat + r_
                x = x * math.sqrt(P / max(pw(x), 1e-30))
            else:
                Sh = tabs.shapes.get((k, int(c)))
                if Sh is not None:                                   # the measured shape, Mahalanobis power 1 on average
                    w_, V_ = np.linalg.eigh((Sh + Sh.conj().T) / 2)
                    Lc = V_ * np.sqrt(np.clip(w_, 0, None))[None, :]
                    xi = (rng.standard_normal(len(ix)) + 1j * rng.standard_normal(len(ix))) / math.sqrt(2)
                    x = pat + Lc @ xi * math.sqrt(rest)
                else:                                                # the prior's shape
                    Pc = np.linalg.inv(Pinv)
                    Lc = np.linalg.cholesky((Pc + Pc.conj().T) / 2 + 1e-12 * np.eye(len(ix)) * np.trace(Pc).real)
                    xi = (rng.standard_normal(len(ix)) + 1j * rng.standard_normal(len(ix))) / math.sqrt(2)
                    x = pat + Lc @ xi * math.sqrt(rest / len(ix))
            zv[ix] = x
        A[D.off[s]:D.off[s + 1]] = zv
    return A, nfall, ntab


def render(th, src, models, dev, form, tabs=None, ring=None, lag=True, seed=11):
    """The player's register signals [R, T] from src's MIDI (form 'A', 'B', or 'G' for rung G's player)."""
    notes = np.asarray(src.notes, float).copy()
    if form == "G":
        return R.player_x(th, src, models, dev)
    if lag and tabs is not None:
        notes[:, 1] += np.array([tabs.lag_ms(k, v) for k, v in zip(notes[:, 0], notes[:, 3])]) * 1e-3
    T = src.T_data
    ctl = sc.Ctl(src.z)
    D = sg.DesignLite(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    D.cont = np.zeros(D.S, bool)
    rng = np.random.default_rng(seed)
    A, nfall, ntab = strike_amps(D, notes, src, th, models, tabs, form, rng)
    dmp = {k: float(np.exp(float(th.log_damp[th.kidx[k]]))) for k in models}
    st = sc.CtxStrikes(D, notes, ctl, dev, F64, damp=dmp)
    th.attach(D, ctl)
    with torch.no_grad():
        th.apply_strikes(st)
        pc = th._pctx[id(D)]
        lg0 = th.prior_logg(D) - th.pow_off[pc.kc, pc.vb]
        a = torch.as_tensor(A, device=dev) * torch.exp(0.5 * lg0).to(C128)
        x = st.synth(a)
        if ring is not None:
            table, g = ring
            W = {"src": src, "D": D, "cont": D.cont, "w0": 0}
            rr = rg.Ring(W, th, table, g, models, dev, rg.FreeState(src, th), F64)
            if rr.active:
                rr.apply_theta(th)
                x = x + rr.synth(a).to(x.dtype)
    th._pctx.pop(id(D), None)
    return x, {"fallback": nfall, "tabled": ntab}


class Start:
    """The start per key and velocity (scripts/night1_tables.py start): a stereo waveform at the microphones added at
    the strike's time less PRE; linear between the velocity nodes, held outside them; a key not played (N11's switch,
    or no start) adds nothing."""

    def __init__(self, path, top=True):
        d = np.load(path, allow_pickle=True).item()
        self.w, self.info, self.vn = d["w"], d["info"], d["vnodes"]
        self.pre = d["span"][0]
        self.top = top

    def wave(self, k, v):
        k = int(k)
        if k not in self.w or not self.info[k]["play"] and (k < 84 or self.top):
            return None
        W = self.w[k]
        v = float(np.clip(v, self.vn[0], self.vn[-1]))
        i = int(np.clip(np.searchsorted(self.vn, v) - 1, 0, len(self.vn) - 2))
        t = (v - self.vn[i]) / (self.vn[i + 1] - self.vn[i])
        return (1 - t) * W[i].astype(np.float64) + t * W[i + 1].astype(np.float64)

    def add(self, y, notes, lag_ms):
        """y [2, T] at the microphones; notes the MIDI's (key, on, off, vel); lag_ms per note."""
        T = y.shape[1]
        n0 = int(round(self.pre * SR))
        for (k, on, off, v), lg in zip(notes, lag_ms):
            w = self.wave(k, v)
            if w is None:
                continue
            t0 = int(round((on + lg * 1e-3) * SR)) - n0
            a, b = max(t0, 0), min(t0 + w.shape[1], T)
            if b > a:
                y[:, a:b] += w[:, a - t0:b - t0]
        return y


def ring_from_state(path, th, dev):
    S = torch.load(path, weights_only=False)
    T = S["table"]
    table = rg.PartnerTable.__new__(rg.PartnerTable)
    for k, v in T.items():
        setattr(table, k, v)
    table.n = len(T["i"])
    table.by_ij, table.partners = {}, {}
    for e in range(table.n):
        table.by_ij.setdefault((int(T["i"][e]), int(T["j"][e])), []).append(e)
    for (i, j) in table.by_ij:
        table.partners.setdefault(i, []).append(j)
    g = torch.as_tensor(S["g"], dtype=C128, device=dev)
    return table, g, S


def passage_source(pid, t0, dur, warm=10.0):
    """The piece cut to [t0 - warm, t0 + dur) s with its notes struck there (times from the cut's start)."""
    z, y = L.load_maestro(pid)
    a = max(t0 - warm, 0.0)
    i0, i1 = int(a * SR), int((t0 + dur) * SR)
    n = z["notes"].astype(np.float64)
    n = n[(n[:, 1] >= a - 0.0) & (n[:, 1] < t0 + dur)].copy()
    n[:, 1:3] -= a
    zz = sg.shift_z(z, a)
    return sg.Source(pid, y[:, i0:i1], n, zz), t0 - a


def cmd_render(a):
    import soundfile as sf
    dev = torch.device(a.dev)
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    th = load_theta(dev, models, damp)
    tabs = Tables(os.path.join(a.run, a.tables))
    src, lead = passage_source(a.pid, a.t0, a.dur)
    St = torch.load(os.path.join(a.run, "state.pt"), weights_only=False)
    th.pitch = torch.as_tensor(St["pitch"].get(a.pid, {}).get("pitch", 0.0), dtype=F64, device=dev)
    ring = None
    if a.ring:
        table, g, _ = ring_from_state(os.path.join(a.run, "state.pt"), th, dev)
        ring = (table, g)
    t_ = time.perf_counter()
    x, info = render(th, src, models, dev, a.form, tabs, ring) if a.form != "G" else (render(th, src, models, dev, "G"), {})
    y = R.through_path(th.h, torch.ones(2, dtype=F64), x, src.T_data)
    if a.start and a.form != "G":
        stt = Start(os.path.join(a.run, a.start))
        notes = np.asarray(src.notes, float)
        y = stt.add(y, notes, [tabs.lag_ms(k, v) for k, v in zip(notes[:, 0], notes[:, 3])])
    i0 = int(lead * SR)
    clip = y[:, i0:i0 + int(a.dur * SR)]
    rec = src.y[:, i0:i0 + int(a.dur * SR)].astype(np.float64)
    out = a.out or os.path.join("scratch", "night1_render", f"{a.pid[-12:]}_{a.t0:.0f}_{a.form}.wav")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sf.write(out, clip.T.astype(np.float32), SR)
    lv = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-30)
    print(f"{a.form}: {out}; {time.perf_counter() - t_:.0f} s; {info}; level {lv(clip):+.1f} dB, the recording {lv(rec):+.1f} dB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--run", default="runs/player/night1")
    ap.add_argument("--tables", default="tables.npy")
    ap.add_argument("--pid", default="")
    ap.add_argument("--t0", type=float, default=60.0)
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--form", default="A")
    ap.add_argument("--ring", type=int, default=1)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--start", default="")
    a = ap.parse_args()
    {"render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()

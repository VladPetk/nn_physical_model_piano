"""Stage 0 of docs/night_spec.md 12: the build's test (12.8), a planted case run through round 1's own code.

    .venv/Scripts/python.exe scripts/round1_plant.py make [--out runs/player/round1_stage0]   # the planted case (GPU, minutes)
    .venv/Scripts/python.exe scripts/round1_plant.py run  [--out ...]                         # stage 1, the pass, step 3b (GPU)
    CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe scripts/round1_plant.py read [--out ...] # the tables, the starts, the gates (CPU)

The case (12.8, as K1a's): 10 min of MIDI in two made-up sessions of 5 min, one piece each, from 24 stretches of
25 s: 12 from rung G's four pieces at random, 12 from the other training pieces (not held out) with the most strikes
in the outer registers (keys 21-42 and 87-108; at most two a piece), dealt to the sessions in turn. Rendered by the
model the solve uses (rung G's fit: its modes, damper law, attack waveforms, rows out):
- session A through rung G's path, session B through runs/player/session_checks/path_fit_h.npy (a planted object);
- the pieces off the search's pitch by +1.2 and -0.8 c (the search's value of a planted piece is 0 by definition);
- per (key, partial): the power, nm 10^((a + b (v - 64) / 64) / 10), a in -3..3 dB, b in -2..2 dB (nm: the
  partial's modes, the prior's own power); on half of them a pattern, share s in 0.2-0.6, phase phi + psi (v - 64)
  / 64; the rest of the power drawn in the prior's shape (form B);
- company shifts: +4 dB on the power of key i's strike when key j is struck within 50 ms, for four pairs (i, j),
  the pattern unchanged (section 3: only a free key moves the pattern);
- a start for half of the keys with 20 strikes or more (keys 84 and up among both halves): a stereo noise burst
  decaying in 15 ms, scaled with the velocity (v / 64), at 10 dB under the key's strikes' median level over their
  first 40 ms;
- 5 ms of scatter in the strikes' times (normal, cut at 12 ms); the solve is given the MIDI's times. The attack
  waveforms are rendered at the MIDI's times (they are the model's own, known part);
- no context shifts (pedals, re-strike): the tables should find none;
- the noise floor's start (night 1's: the session's noise against the level), white in each band.

Gates (12.8; the sizes are mine, set before the run):
- O1: each piece's best within 0.25 c of its planted pitch;
- O2: session B's check within 0.5 dB of what the planted path leaves on it; session A's moved by 0.2 dB at most;
- the window given references 0.75 c off: caught by the second try or not stored;
- the tables (from step 3b's solve at log -5.1, and from the pass's for comparison), over (key, partial)s with 30
  strikes or more, at velocities with kernel mass 5 or more: the pattern's projection on the planted one median
  0.7-1.3 and its error median 0.35 of the planted or less; where no pattern was planted, |n|^2 / P median 0.05 or
  less; the power within 1 dB (median over (key, partial, velocity) of |error|), no register off by more than 1 dB;
  the context shifts' median size under 0.5 dB;
- the start (from step 3b's solve): on the planted keys at least half of the planted waveform explained (median
  over keys), on the others under a tenth of the planted keys' median energy;
- the company shifts: the planted pairs' coefficient (median over the partials of key i) within half of the
  planted 0.92 (log power), the fit above its shuffled floor on those keys; elsewhere the 99th percentile of |coef|
  under half the planted;
- the times: the found offsets' correlation with the planted scatter 0.7 or more (keys under 84).
"""
import argparse, json, math, os, subprocess, sys, time
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np

STRETCH = 25.0
PITCH = {"A": 1.2, "B": -0.8}
PATH_B = "runs/player/session_checks/path_fit_h.npy"
COMPANY_DB = 4.0
START_DB = -10.0
JITTER_MS, JITTER_CUT = 5.0, 12.0
PID = {"A": "plant_SessionA_MID--1", "B": "plant_SessionB_MID--1"}


def pid_session(pid):
    return pid.split("_MID")[0].split("_")[-1]


# ================================================================ the MIDI

def pick_stretches(rng):
    import night1 as N1
    import stage2_loop as L
    order, held, dur = N1.pieces()
    idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
    midi = lambda p: np.load("data/maestro24k/" + idx[p]["midi"])
    g = []
    for p in L.MAESTRO_TRAIN:
        T = dur[p]
        starts = np.arange(0.0, T - STRETCH, STRETCH)
        g += [(p, float(s)) for s in starts]
    g = [g[i] for i in rng.choice(len(g), 12, replace=False)]
    rest = [p for p in order if p not in L.MAESTRO_TRAIN]
    cand = []
    for p in rest:
        nt = midi(p)["notes"]
        k, on = nt[:, 0].astype(int), nt[:, 1]
        outer = (k <= 42) | (k >= 87)
        for s in np.arange(0.0, dur[p] - STRETCH, 20.0):
            m = (on >= s) & (on < s + STRETCH)
            cand.append((int((m & outer).sum()), p, float(s)))
    cand.sort(key=lambda t: -t[0])
    o, per = [], {}
    for c, p, s in cand:
        if per.get(p, 0) >= 2 or any(q == p and abs(s - s2) < STRETCH for q, s2 in o):
            continue
        o.append((p, s)); per[p] = per.get(p, 0) + 1
        if len(o) == 12:
            break
    return g, o, midi


def concat(stretches, midi):
    """The stretches' MIDI end to end: notes with onsets in a stretch, their offsets cut at its end; each pedal's
    value at a stretch's start written at that point."""
    from pianonn import stage2_ctx as sc
    notes, z = [], {k: ([], []) for k in ("sustain", "soft", "sostenuto")}
    t = 0.0
    src = []
    for p, s in stretches:
        d = midi(p)
        nt = d["notes"].astype(np.float64)
        m = (nt[:, 1] >= s) & (nt[:, 1] < s + STRETCH)
        n = nt[m].copy()
        n[:, 2] = np.minimum(n[:, 2], s + STRETCH)
        n[:, 1:3] += t - s
        notes.append(n)
        for ped in z:
            tt, vv = d[ped + "_t"].astype(float), d[ped + "_v"].astype(float)
            v0 = sc.step_value(tt, vv, np.array([s]))[0] if len(tt) else 0.0
            mm = (tt > s) & (tt < s + STRETCH)
            z[ped][0].extend([t] + list(tt[mm] - s + t))
            z[ped][1].extend([v0] + list(vv[mm]))
        src.append((p, s, t))
        t += STRETCH
    notes = np.concatenate(notes)
    o = np.argsort(notes[:, 1], kind="stable")
    out = {"notes": notes[o]}
    for ped, (tt, vv) in z.items():
        out[ped + "_t"] = np.asarray(tt, float)
        out[ped + "_v"] = np.asarray(vv, float)
    return out, src, t


# ================================================================ the planted numbers

class Planted:
    def __init__(self, models, th, keys, rng):
        self.models, self.th = models, th
        self.par = {}
        for k in keys:
            mk = th.mode_kc[k].cpu().numpy()
            for c in np.unique(mk):
                on = rng.random() < 0.5
                self.par[(k, int(c))] = {"a": rng.uniform(-3, 3), "b": rng.uniform(-2, 2), "s": rng.uniform(0.2, 0.6) if on else 0.0,
                                         "phi": rng.uniform(-np.pi, np.pi), "psi": rng.uniform(-1, 1)}
        self._pr = {}

    def prior(self, k, v):
        """Per partial (in th.mode_kc's labels): the modes (design order), P_c, its Cholesky factor, u = sqrt(w1) e1."""
        from pianonn import stage2 as st2, stage2_seg as sg
        if (k, v) not in self._pr:
            D = sg.DesignLite(4 * st2.BLK, np.array([[k, 0.0, 0.05, v]], float), np.array([0.05]), self.models, {}, 1e-6, attack=False)
            Q = np.asarray(D.pinv2_orig(0))
            mk = self.th.mode_kc[k].cpu().numpy()
            out = {}
            for c in np.unique(mk):
                ix = np.nonzero(mk == c)[0]
                Pc = 2.0 * np.linalg.inv(Q[np.ix_(ix, ix)])
                Pc = (Pc + Pc.conj().T) / 2
                w, V = np.linalg.eigh(Pc)
                e = V[:, -1]
                e = e * np.exp(-1j * np.angle(e.sum() if abs(e.sum()) > 1e-9 else e[np.argmax(np.abs(e))]))
                Lc = np.linalg.cholesky(Pc + 1e-12 * np.trace(Pc).real * np.eye(len(ix)))
                out[int(c)] = (ix, Lc, np.sqrt(max(float(w[-1]), 1e-300)) * e)
            self._pr[(k, v)] = out
        return self._pr[(k, v)]

    def P(self, k, c, v):
        p = self.par[(k, c)]
        nm = len(self.prior(k, 64)[c][0])
        return nm * 10 ** ((p["a"] + p["b"] * (v - 64) / 64) / 10)

    def n(self, k, c, v):
        p = self.par[(k, c)]
        return math.sqrt(p["s"] * self.P(k, c, v)) * np.exp(1j * (p["phi"] + p["psi"] * (v - 64) / 64))

    def strike(self, k, v, factor, rng):
        """[K] complex (design order): one strike's amplitudes in the bank's units (the prior's scale, no soft pedal)."""
        pr = self.prior(k, int(v))
        K = sum(len(x[0]) for x in pr.values())
        x = np.zeros(K, complex)
        for c, (ix, Lc, u) in pr.items():
            P = self.P(k, c, v)
            n = self.n(k, c, v)
            rest = max(P * factor - abs(n) ** 2, 0.0)
            xi = (rng.standard_normal(len(ix)) + 1j * rng.standard_normal(len(ix))) / math.sqrt(2)
            x[ix] = n * u + Lc @ xi * math.sqrt(rest / len(ix))
        return x


def company_pairs(pieces, n_pairs=4):
    cnt, nk = {}, {}
    for notes in pieces:
        k, on = notes[:, 0].astype(int), notes[:, 1]
        for i in range(len(k)):
            nk[k[i]] = nk.get(k[i], 0) + 1
            m = (np.abs(on - on[i]) <= 0.05) & (k != k[i])
            for j in set(k[m].tolist()):
                cnt[(k[i], j)] = cnt.get((k[i], j), 0) + 1
    out, used = [], set()
    for (i, j), c in sorted(cnt.items(), key=lambda t: -t[1]):
        if i in used or nk[i] < 40 or i >= 84:
            continue
        out.append((int(i), int(j), int(c), int(nk[i])))
        used.add(i)
        if len(out) == n_pairs:
            break
    return out


def struck_with(notes, i, j_key):
    on = notes[:, 1]
    return bool(np.any((np.abs(on - on[i]) <= 0.05) & (notes[:, 0].astype(int) == j_key)))


# ================================================================ the render

def render_piece(th, models, dev, notes_true, notes_midi, z, A_note, T, h):
    """[2, T] at the microphones: the strikes at their true times with the planted amplitudes, the attack waveforms
    at the MIDI's times, through the path h; in chunks of 40 s with a 50 s tail."""
    import torch
    from pianonn import stage2_ctx as sc, stage2_seg as sg, stage2 as st2
    import stage2_reads as R
    F64, C128 = torch.float64, torch.complex128
    y = np.zeros((2, T))
    hop, tail = 40.0, 50.0
    a = 0.0
    while a < T / 24000.0:
        m = (notes_true[:, 1] >= a) & (notes_true[:, 1] < a + hop)
        if m.any():
            i0 = int(round(a * 24000))
            Tc = min(int((hop + tail) * 24000), T - i0)
            Tc = Tc // st2.BLK * st2.BLK
            nt = notes_true[m].copy(); nt[:, 1:3] -= a
            nm = notes_midi[m].copy(); nm[:, 1:3] -= a
            zz = sg.shift_z(z, a)
            ctl = sc.Ctl(zz)
            D = sg.DesignLite(Tc, nt, nt[:, 2].copy(), models, {}, 1e-6, attack=False)
            D.cont = np.zeros(D.S, bool)
            D.cont_dt = np.zeros(D.S)
            idx = np.nonzero(m)[0]
            Av = np.zeros(D.N, complex)
            for s in range(D.S):
                Av[D.off[s]:D.off[s + 1]] = A_note[int(idx[D.note_idx[s]])]
            damp = {k: float(torch.exp(th.log_damp[th.kidx[k]])) for k in D.kd}
            st = sc.CtxStrikes(D, nt, ctl, dev, F64, damp=damp, c0=th.damp_c0.detach().cpu().numpy(),
                               w=torch.exp(th.damp_logw).detach().cpu().numpy(), delay=th.damp_delay.detach().cpu().numpy())
            th.attach(D, ctl)
            with torch.no_grad():
                th.apply_strikes(st)
                pc = th._pctx[id(D)]
                lg0 = th.prior_logg(D) - th.pow_off[pc.kc, pc.vb]
                x = st.synth(torch.as_tensor(Av, device=dev) * torch.exp(0.5 * lg0).to(C128))
            th._pctx.pop(id(D), None)
            D0 = sg.DesignLite(Tc, nm, nm[:, 2].copy(), models, {}, 1e-6, attack=False)
            D0.cont = np.zeros(D0.S, bool)
            th.attach(D0, ctl)
            att = sc.AttackWaves(D0, dev, F64)
            with torch.no_grad():
                x = x + att.synth(th.att_logg, th.kidx).to(x.dtype)
            th._pctx.pop(id(D0), None)
            yc = R.through_path(h, torch.ones(2, dtype=F64), x, Tc)
            y[:, i0:i0 + Tc] += yc[:, :Tc]
            del x, st, D, D0, att
            torch.cuda.empty_cache()
        a += hop
    return y


def cmd_make(a):
    import torch
    import night1 as N1
    from pianonn import stage2_ctx as sc, stage2 as st2
    import stage2_loop as L
    out = os.path.join(a.out, "plant")
    os.makedirs(out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "log.txt"))
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261207)
    n = N1.Night(a.out, dev, log)
    th, models = n.th, n.models
    g, o, midi = pick_stretches(rng)
    st = {"A": [], "B": []}
    for i, s in enumerate(g):
        st["AB"[i % 2]].append(s)
    for i, s in enumerate(o):
        st["AB"[i % 2]].append(s)
    for k in st:
        st[k] = [st[k][i] for i in rng.permutation(len(st[k]))]
    zs, srcs = {}, {}
    for k in st:
        zs[k], srcs[k], T = concat(st[k], midi)
    keys = sorted(set(int(x) for k in zs for x in zs[k]["notes"][:, 0]))
    pl = Planted(models, th, keys, rng)
    pairs = company_pairs([zs[k]["notes"] for k in zs])
    cnt = {}
    for k in zs:
        for x in zs[k]["notes"][:, 0].astype(int):
            cnt[x] = cnt.get(x, 0) + 1
    many = [k for k in keys if cnt[k] >= 20]
    lo, hi = [k for k in many if k < 84], [k for k in many if k >= 84]
    start_keys = lo[::2] + hi[::2]
    log(f"== stage 0's planted case ({time.strftime('%Y-%m-%d %H:%M')}): two sessions of {T:.0f} s; {len(keys)} keys, "
        f"{sum(len(zs[k]['notes']) for k in zs)} strikes; pattern planted on {sum(p['s'] > 0 for p in pl.par.values())} of {len(pl.par)} (key, partial)s; "
        f"company pairs (i, j, strikes together, strikes of i): {pairs}; a start on {len(start_keys)} of {len(many)} keys with 20 strikes or more "
        f"({start_keys}) ==")
    truth = {"par": pl.par, "pairs": pairs, "start_keys": start_keys, "pitch": PITCH, "stretches": srcs, "jitter": {}, "factor": {},
             "start": {}, "company_db": COMPANY_DB}
    hB = np.load(PATH_B)
    h_rung = th.h.detach().clone()
    Ls = int(0.63 * 24000)
    pre = int(0.03 * 24000)
    tt = np.arange(Ls - pre) / 24000.0
    for sname in ("A", "B"):
        z = zs[sname]
        notes = z["notes"]
        Nn = len(notes)
        jit = np.clip(rng.normal(0, JITTER_MS, Nn), -JITTER_CUT, JITTER_CUT)
        nt = notes.copy()
        nt[:, 1] += jit * 1e-3
        nt[:, 2] += jit * 1e-3
        fac = np.ones(Nn)
        for (i_, j_, c_, n_) in pairs:
            for q in np.nonzero(notes[:, 0].astype(int) == i_)[0]:
                if struck_with(notes, q, j_):
                    fac[q] = 10 ** (COMPANY_DB / 10)
        A_note = [pl.strike(int(k), int(v), f, rng) for (k, _, _, v), f in zip(notes, fac)]
        Tn = int(T * 24000)
        with torch.no_grad():
            th.pitch = torch.as_tensor(PITCH[sname], dtype=torch.float64, device=dev)
        h = h_rung if sname == "A" else torch.as_tensor(hB, device=dev)
        y = render_piece(th, models, dev, nt, notes, z, A_note, Tn, h)
        # the start: per key at 10 dB under its strikes' median level over their first 40 ms
        starts = {}
        for k in start_keys:
            ii = np.nonzero(notes[:, 0].astype(int) == k)[0]
            lv = []
            for q in ii:
                s0 = int(round(nt[q, 1] * 24000))
                seg = y[:, s0:s0 + 960]
                if seg.shape[1] == 960:
                    lv.append(np.mean(seg ** 2) / max(notes[q, 3] / 64.0, 1e-3) ** 2)
            if not lv:
                continue
            if k not in truth["start"]:
                w = rng.standard_normal((2, Ls - pre))
                w = np.convolve(w[0], [0.25, 0.5, 0.25], "same"), np.convolve(w[1], [0.25, 0.5, 0.25], "same")
                w = np.stack(w) * np.exp(-tt / 0.015)[None, :]
                w = w / math.sqrt(np.mean(w[:, :960] ** 2))
                truth["start"][k] = {"w0": w, "scale": math.sqrt(np.median(lv)) * 10 ** (START_DB / 20)}
            starts[k] = truth["start"][k]
        for q in range(Nn):
            k = int(notes[q, 0])
            if k in starts:
                s0 = int(round(nt[q, 1] * 24000))
                w = starts[k]["w0"] * starts[k]["scale"] * notes[q, 3] / 64.0
                b = min(s0 + w.shape[1], Tn)
                if b > s0 >= 0:
                    y[:, s0:b] += w[:, :b - s0]
        # the noise floor's start, white within each band
        Tp = -(-Tn // st2.NM) * st2.NM
        yp = np.concatenate([y, np.zeros((2, Tp - Tn))], 1)
        ln = (n.noise_rel + n.level(yp).to(torch.float64)).to(dev)
        with torch.no_grad():
            bb = n.bb
            g_ = torch.Generator(device=dev).manual_seed(11 if sname == "A" else 12)
            Zc = torch.randn((2, Tp // st2.NM, st2.NM), generator=g_, device=dev, dtype=torch.float64)
            Zc = Zc * torch.exp(0.5 * ln[:, bb])[:, None, :]
            nz = n.mdct.inv(Zc).cpu().numpy()[:, :Tn]
        y = y + nz
        pid = PID[sname]
        np.savez(os.path.join(out, pid + ".npz"), y=y.astype(np.float32), **z)
        truth["jitter"][pid] = jit
        truth["factor"][pid] = fac
        lv_ = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-30)
        log(f"   {pid}: {Nn} strikes, pitch {PITCH[sname]:+.1f} c, path {'rung G' if sname == 'A' else PATH_B}; level {lv_(y):+.1f} dB, "
            f"the noise {lv_(nz):+.1f} dB; {sum(fac > 1)} strikes with a company shift ({time.perf_counter() - t0:.0f} s)")
    with torch.no_grad():
        th.pitch = torch.zeros((), dtype=torch.float64, device=dev)
    np.save(os.path.join(a.out, "truth.npy"), truth, allow_pickle=True)
    log(f"   the planted case made ({time.perf_counter() - t0:.0f} s)")


# ================================================================ the run on it

class PlantRound:
    planted = True

    def __init__(self, d):
        self.d = d
        self.order = [PID["A"], PID["B"]]
        self.held = []
        self.search = {p: 0.0 for p in self.order}
        self.dur = {}
        for p in self.order:
            with np.load(os.path.join(d, p + ".npz")) as f:
                self.dur[p] = f["y"].shape[1] / 24000.0

    def session(self, pid):
        return pid_session(pid)

    def train_of(self, sess):
        return [p for p in self.order if self.session(p) == sess]

    def make_source(self, pid):
        from pianonn import stage2_seg as sg
        f = np.load(os.path.join(self.d, pid + ".npz"))
        z = {k: f[k] for k in f.files if k != "y"}
        return sg.Source(pid, f["y"], z["notes"].astype(np.float64), z)


def cmd_run(a):
    import torch
    import round1 as R1m
    import stage2_loop as L
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(a.out, "log.txt"))
    log(f"== stage 0's run on the planted case ({time.strftime('%Y-%m-%d %H:%M')}): round 1's own code ==")
    t0 = time.perf_counter()
    rnd = PlantRound(os.path.join(a.out, "plant"))
    a.batch_min = 0
    S = R1m.Stages(a, dev, log, rnd)
    n = S.n
    truth = np.load(os.path.join(a.out, "truth.npy"), allow_pickle=True).item()
    if S.S["offset"] is None:
        res = S.o1(rnd.order)
        for p, r in res.items():
            pt = truth["pitch"][pid_session(p)[-1]]
            log(f"   GATE O1: {_s(p)}: best {r['best']:+.2f} c against the planted {pt:+.2f}: {'pass' if abs(r['best'] - pt) <= 0.25 else 'FAIL'}")
    hB = np.load(PATH_B)
    for sname in ("A", "B"):
        sess = "Session" + sname
        if sess not in S.S["o2"]:
            S.session_path(sess, true_h=hB if sname == "B" else n.h_rung.cpu().numpy())
            r = S.S["o2"][sess]
            if sname == "B":
                ok = abs(r["after"] - r["true"]) <= 0.5
                log(f"   GATE O2 (B): the check {r['before']:+.2f} -> {r['after']:+.2f} dB against {r['true']:+.2f} under the planted path: {'pass' if ok else 'FAIL'}")
            else:
                ok = abs(r["after"] - r["before"]) <= 0.2
                log(f"   GATE O2 (A): the check {r['before']:+.2f} -> {r['after']:+.2f} dB (rung G's path is the planted one; {r['true']:+.2f} under it): "
                    f"{'pass' if ok else 'FAIL'}")
    D = S.S["done"]
    for p in rnd.order:
        if p not in D.setdefault("pass", {}):
            S.piece_pitch(p)
            pt = truth["pitch"][pid_session(p)[-1]]
            log(f"   {_s(p)}: pitch taken {n.pitch_for(p):+.2f} c, planted {pt:+.2f}")
            stale = n.windows(n.source(p))[4][0] if p == PID["B"] else None
            D["pass"][p] = n.piece_pass(p, os.path.join(a.out, "store"), "pass", stale=stale, keep_refs=True)
            S.save()
    n.with_kappa(R1m.K51)
    for p in rnd.order:
        if p not in D.setdefault("k51", {}):
            D["k51"][p] = n.piece_pass(p, os.path.join(a.out, "store_k51"), "3b", refs_from_disk=True)
            n.drop_refs_disk(p)
            S.save()
    n.with_kappa(None)
    log(f"== stage 0's GPU part done ({(time.perf_counter() - t0) / 60:.1f} min) ==")


def _s(p):
    return p[-24:]


# ================================================================ the reading

def cmd_read(a):
    """The tables and the starts (scripts/night1_tables.py, folds by 25 s stretch), then the gates."""
    py = sys.executable
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    for args in (["tables", "--store", "store_k51", "--out", "tables_k51.npy"], ["tables", "--store", "store", "--out", "tables.npy"],
                 ["start", "--store", "store_k51", "--tables", "tables_k51.npy", "--out", "start_k51.npy"],
                 ["start", "--store", "store", "--tables", "tables.npy", "--out", "start_pass.npy"]):
        if os.path.exists(os.path.join(a.out, args[-1])) and not a.again:
            continue
        subprocess.run([py, "scripts/night1_tables.py"] + args + ["--run", a.out, "--fold_sec", "25", "--first", "with"], check=True, env=env)
    gates(a)


def gates(a):
    import night1_tables as NT
    sys.path.insert(0, "scripts")
    from stage2_loop import logger
    log = logger(os.path.join(a.out, "gates_log.txt"))
    truth = np.load(os.path.join(a.out, "truth.npy"), allow_pickle=True).item()
    par = truth["par"]
    comp_keys = {i for i, j, c, n in truth["pairs"]}
    log(f"== stage 0's gates ({time.strftime('%Y-%m-%d %H:%M')}) ==")
    import re
    for ln in open(os.path.join(a.out, "log.txt"), encoding="utf-8"):
        if "GATE" in ln or "0.75 c off" in ln:
            log("   (from the run) " + ln.strip())
    allok = {}
    for lab, tf in (("step 3b, log -5.1", "tables_k51.npy"), ("the pass, rung G's kappa", "tables.npy")):
        T = np.load(os.path.join(a.out, tf), allow_pickle=True).item()
        tab = T["tables"]
        proj, err, null, perr, preg = [], [], [], [], {}
        for (k, c), t in tab.items():
            if (k, c) not in par or t["nstrikes"] < 30:
                continue
            p = par[(k, c)]
            v = np.arange(1, 128)
            m = t["mass"] >= 5
            if not m.any():
                continue
            Pv = 10 ** ((p["a"] + p["b"] * (v - 64) / 64) / 10)
            Ppl = Pv * _nm(k, c)                     # nm: the partial's modes (the tables' P: em x nm, the same units)
            npl = np.sqrt(p["s"] * Ppl) * np.exp(1j * (p["phi"] + p["psi"] * (v - 64) / 64))
            if k not in comp_keys:
                e = np.abs(10 * np.log10(np.maximum(t["P"][m], 1e-30) / Ppl[m]))
                perr += list(e)
                preg.setdefault((k - 21) // 11, []).append(float(np.median(10 * np.log10(np.maximum(t["P"][m], 1e-30) / Ppl[m]))))
            nh = t["n_raw"][m]
            if p["s"] > 0:
                proj.append(float(np.median(np.real(nh * np.conj(npl[m])) / np.abs(npl[m]) ** 2)))
                err.append(float(np.median(np.abs(nh - npl[m]) / np.abs(npl[m]))))
            else:
                null.append(float(np.median(np.abs(nh) ** 2 / np.maximum(t["P"][m], 1e-30))))
        g1 = 0.7 <= np.median(proj) <= 1.3 and np.median(err) <= 0.35
        g2 = np.median(null) <= 0.05
        g3 = np.median(perr) <= 1.0 and all(abs(np.median(v)) <= 1.0 for v in preg.values())
        log(f"   tables from {lab}: the pattern on {len(proj)} planted (key, partial)s: projection median {np.median(proj):.2f} (quartiles "
            f"{np.quantile(proj, 0.25):.2f}-{np.quantile(proj, 0.75):.2f}), |error|/|planted| median {np.median(err):.2f}: {'pass' if g1 else 'FAIL'}; "
            f"where none was planted ({len(null)}): |n|^2/P median {np.median(null):.3f} (90 % {np.quantile(null, 0.9):.3f}): {'pass' if g2 else 'FAIL'}")
        log(f"      the power: |error| median {np.median(perr):.2f} dB over {len(perr)} (key, partial, velocity)s; by register (median of the "
            f"(key, partial)s' median error): " + ", ".join(f"{r}: {np.median(v):+.2f} dB ({len(v)})" for r, v in sorted(preg.items())) +
            f": {'pass' if g3 else 'FAIL'}")
        C = T["context"]
        sh = np.array([c["shift"] for c in C.values()]) * 10 / np.log(10) if C else np.zeros((0, 3))
        g4 = len(sh) == 0 or np.median(np.abs(sh)) < 0.5
        log(f"      the context shifts (none planted): median size {np.median(np.abs(sh)) if len(sh) else float('nan'):.2f} dB over {sh.size} numbers, "
            f"90 % {np.quantile(np.abs(sh), 0.9) if len(sh) else float('nan'):.2f} dB: {'pass' if g4 else 'FAIL'}")
        # the times
        st = T["strikes"]
        jt = []
        for i in range(len(st["key"])):
            pid = T["pieces"][int(st["piece"][i])]
            jt.append(truth["jitter"][pid][int(st["note"][i])])
        jt = np.array(jt)
        m = (st["key"] < 84) & np.isfinite(T["rho"])
        r = float(np.corrcoef(T["off_ms"][m], jt[m])[0, 1])
        g5 = r >= 0.7
        log(f"      the times: the found offsets against the planted scatter, keys under 84 ({int(m.sum())} strikes): correlation {r:.2f}, "
            f"the error's sd {np.std(T['off_ms'][m] - jt[m]):.2f} ms against the scatter's {np.std(jt[m]):.2f}: {'pass' if g5 else 'FAIL'}")
        # the company shifts
        Cp = T.get("company", {})
        gc_ = None
        if Cp:
            ln_ = COMPANY_DB / 10 * math.log(10)
            res, rest = [], []
            for (i, j, c_, n_) in truth["pairs"]:
                cs = [v_["coef"].get((j, "struck"), 0.0) for (k, c), v_ in Cp.items() if k == i]
                sh_ = [(v_["share"], v_["floor"]) for (k, c), v_ in Cp.items() if k == i]
                res.append((i, j, float(np.median(cs)) if cs else float("nan"), sh_))
            for (k, c), v_ in Cp.items():
                for (j, sit), b in v_["coef"].items():
                    if any(k == i and j == jj and sit == "struck" for i, jj, _, _ in truth["pairs"]):
                        continue
                    if v_["count"].get((j, sit), 0) >= 10:
                        rest.append(abs(b))
            gc_ = all(abs(x[2] - ln_) <= ln_ / 2 for x in res) and (np.quantile(rest, 0.99) < ln_ / 2 if rest else True)
            log(f"      the company shifts (planted {ln_:.2f} in log power): " + "; ".join(
                f"{i} with {j} struck: {b:+.2f} (held-out share {np.median([s for s, f in sh]):.3f} against the shuffled floor {np.median([f for s, f in sh]):.3f})"
                for i, j, b, sh in res) + f"; elsewhere |coef| median {np.median(rest) if rest else float('nan'):.3f}, 99 % {np.quantile(rest, 0.99) if rest else float('nan'):.3f} "
                f"({len(rest)}): {'pass' if gc_ else 'FAIL'}")
        allok[lab] = (g1, g2, g3, g4, g5, gc_)
    # the starts
    for lab, sf in (("step 3b, log -5.1", "start_k51.npy"), ("the pass, rung G's kappa", "start_pass.npy")):
        if not os.path.exists(os.path.join(a.out, sf)):
            continue
        Sd = np.load(os.path.join(a.out, sf), allow_pickle=True).item()
        W, vn, info = Sd["w"], Sd["vnodes"], Sd["info"]
        pre = int(Sd["span"][0] * 24000)
        ex, null, eref = [], [], []
        for k, Wk in W.items():
            ok_v = [i for i, v in enumerate(vn) if 20 <= v <= 110]
            if k in truth["start"]:
                s = truth["start"][k]
                e1 = e0 = 0.0
                for i in ok_v:
                    wp = np.zeros_like(Wk[i], dtype=np.float64)
                    wp[:, pre:] = s["w0"][:, :Wk.shape[2] - pre] * s["scale"] * vn[i] / 64.0
                    e1 += float(((Wk[i] - wp) ** 2).sum()); e0 += float((wp ** 2).sum())
                ex.append((k, 1 - e1 / e0))
                eref.append(e0 / len(ok_v))
            else:
                null.append((k, float(sum((Wk[i].astype(np.float64) ** 2).sum() for i in ok_v)) / len(ok_v)))
        ref = np.median(eref) if eref else float("nan")
        g6 = np.median([x[1] for x in ex]) >= 0.5 and (np.median([x[1] for x in null]) / ref < 0.1 if null else True)
        log(f"   the start from {lab}: on the {len(ex)} planted keys explained median {np.median([x[1] for x in ex]):.2f} (" +
            ", ".join(f"{k}: {v:.2f}" for k, v in ex) + f"); on the {len(null)} others their energy over the planted keys' median: median "
            f"{np.median([x[1] for x in null]) / ref:.3f}, largest {max(x[1] for x in null) / ref:.3f}: {'pass' if g6 else 'FAIL'}")


_NM = {}


def _nm(k, c):
    if not _NM:
        import torch
        import stage2_rung1 as r1
        import stage2_loop as L
        models, damp = r1.load_bank()
        th = L.init_theta_1c(models, damp, torch.device("cpu"))
        for kk in models:
            m = th.mode_kc[kk].cpu().numpy()
            for cc in np.unique(m):
                _NM[(kk, int(cc))] = int((m == cc).sum())
    return _NM[(k, c)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default="runs/player/round1_stage0")
    ap.add_argument("--again", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"make": cmd_make, "run": cmd_run, "read": cmd_read, "gates": gates}[a.cmd](a)


if __name__ == "__main__":
    main()

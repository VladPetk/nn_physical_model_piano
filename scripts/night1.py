"""The first night's GPU part (docs/night_spec.md; built 2026-12-06/07): the opening, the held-out pieces, one pass over
round 1's training pieces with the ring in the model, step 3b and step 4. The tables, the starts and the player
(step 5) are built from the store this writes (scripts/night1_tables.py), on the CPU.

    .venv/Scripts/python.exe scripts/night1.py run [--out runs/player/night1] [--hours 12]     # resumable
    .venv/Scripts/python.exe scripts/night1.py plant [--out scratch/night1_plant]              # the ring's planted test

What is fixed here, beyond the spec (decisions, mine; the spec's own are cited in its sections):
- rung G's fit (runs/two_stage/rungG/fit.pt) as rung G's reads use it: the rows out of the weights, the attack part
  as fitted, the onset rise of 1 ms (sc.ATT_TABLES = rise1ms), kappa as fitted (N7);
- a piece's references (kappa's map, the blocks) are made once at the search's pitch and kept through the pitch scan
  (a stale map and preconditioner: the solve still goes to its tolerance, as the readings on record);
- windows of 25 s every 20 s, each solved from zero to 1e-4 or 3,000 iterations (the passes on record); a strike is
  stored from the window where its onset lies in the first 20 s (the last window whole);
- the pitch scan's bits are the data term with log det and the constant over all the window's frames (as
  stage2_reads.window_q), summed over the piece's first two windows;
- the guard's windows: 25 s at 20 %, 50 % and 80 % of each of the last seven training pieces of the order; the trip
  size: GUARD_TOL bits per sample unless the planted test gave one (N17 asks for the build's test);
- the never-played keys' test reads what the solve leaves within +-2 bins of the side's keys' partials, both channels,
  summed over the side's six windows.
"""
import argparse, gc, json, math, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

import stage2_level as SL
from stage2_level import L, sg, sc, st2, r1, SR, F64
import stage2_reads as R
import stage2_freq as FQ
from pianonn import ring as rg

NM = st2.NM
C128 = torch.complex128
FIT = "runs/two_stage/rungG/fit.pt"
HOP, SEG = int(20 * SR) // NM * NM, int(25 * SR) // NM * NM
MAXIT = 3000
HELD = ["Recital9-11_MID--AUDIO_09_R1_2018_wav--4", "Recital9-11_MID--AUDIO_09_R1_2018_wav--3", "Recital13-15_MID--AUDIO_14_R1_2018_wav--3",
        "Recital17-19_MID--AUDIO_18_R1_2018_wav--3", "Recital17-19_MID--AUDIO_19_R1_2018_wav--3", "Recital4_MID--AUDIO_04_R1_2018_wav--1",
        "Recital17-19_MID--AUDIO_17_R1_2018_wav--2"]
GUARD_TOL = 0.002          # bits per sample (decision, used only if the planted test gave no size)
SCAN_STEP = 0.75           # c (N14)
K51 = -5.1                 # log kappa of step 3b (N7)
COST_K51 = 35.6 / 10.2     # the solve at log -5.1 against kappa as fitted, per minute (spec 4, the cost table)
SPARE_H = 1.0              # the hour kept spare (spec 4)
STEP5_H = 0.7              # step 5's time (spec 4), kept in the clock though step 5 runs on the CPU
B100 = 100.0               # min of music in step 3b (N5, N7)
REF_WHOLE = 0.0            # s: pieces up to this long get their references from one whole-piece build (as on record); 0: all chunked (decision, 2026-12-07: a pedal-held bass column runs for minutes in a whole-piece build and goes the slow overlap-save way; a 3.4 min piece of 2,644 notes took over 13 min)
REF_CHUNK, REF_TAIL = 60.0, 30.0    # s: references in chunks (decision; a 50 dB column of a slow pedalled bass mode is under -26 dB 30 s on)
REF_CUT = float(np.log(10 ** (50 / 20)))  # the references' columns cut at 50 dB, not 80 (decision, 2026-12-07: the
                           # references cost 57 s per minute of a dense piece; past 50 dB a column holds 1e-5 of its energy)


# ================================================================ setup

def pieces():
    ix = [x for x in json.load(open("data/maestro24k/index.json")) if x["year"] == 2018 and "_R1_2018" in x["id"]]
    held = [x["id"] for x in ix if any(x["id"].endswith(h) for h in HELD)]
    assert len(held) == 7, held
    train = sorted(x["id"] for x in ix if x["id"] not in held)
    order = [train[i] for i in np.random.default_rng(20261206).permutation(len(train))]
    dur = {x["id"]: float(x["duration"]) for x in ix}
    return order, [h for h in (next(x for x in held if x.endswith(s)) for s in HELD)], dur


class Night:
    def __init__(self, out, dev, log):
        self.out, self.dev, self.log = out, dev, log
        SL.ROWS_OFF, SL.KAPPA, SL.TUNE_SEARCH, SL.OUT = True, None, False, out
        sc.ATT_TABLES = "runs/grown/modal/rise1ms"
        sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
        self.models, self.damp = r1.load_bank()
        th, rp, loop, S = SL.load_fit(FIT, [], self.models, self.damp, dev, log)
        self.th, self.rp, self.loop, self.S = th, rp, loop, S
        self.kappa_fit = th.log_kappa.detach().clone()
        self.mdct = st2.MDCT(dev)
        self.bb = torch.as_tensor(st2.band_of_bins(), device=dev)
        rel = []
        for ps in S["pieces"]:
            _, y_ = L.load_maestro(ps["pid"])
            rel.append(ps["log_noise"].to(F64) - self.level(y_).to(F64))
        self.noise_rel = torch.stack(rel).mean(0)
        self.search = np.load("runs/two_stage/rungH/freq/search.npy", allow_pickle=True).item()["pitch"]
        self.srcs = {}
        self.cont_cache = {}

    def level(self, y_):
        with torch.no_grad():
            e = (self.mdct.fwd(torch.as_tensor(y_, dtype=F64, device=self.dev)) ** 2).mean(1)
            return torch.stack([torch.stack([torch.log(e[c][self.bb == b].mean()) for b in range(len(st2.OCT))]) for c in range(2)]).cpu()

    # ---- a piece: its source, its own numbers' start, its references
    def source(self, pid):
        if pid in self.srcs:
            return self.srcs[pid]
        src = L.sources_maestro([pid])[0]
        src.pp = {"log_noise": (self.noise_rel + self.level(src.y).to(F64)).to(self.dev),
                  "gain": torch.ones(2, dtype=F64, device=self.dev),
                  "pitch": torch.as_tensor(float(self.search.get(pid, 0.0)), dtype=F64, device=self.dev)}
        src.cache_a = {}
        src.fs = None
        self.srcs[pid] = src
        return src

    def references(self, src, crop_ok=False, ranges=None):
        if (isinstance(src.E, CroppedE) or getattr(src, "partial", False)) and not crop_ok:
            src.E, src.blocks = None, {}                   # a guard piece reached by the pass: its whole references
            src.partial = False
        if src.E is not None and src.blocks:
            return 0.0
        t_ = time.perf_counter()
        self.loop.use(src)
        cut0 = sc.CUT
        sc.CUT = REF_CUT
        sg.strike_chunks_fast = _scf_big
        try:
            if src.T <= REF_WHOLE * SR:
                sg.refresh_reference(src, self.th, self.models, self.rp, self.dev, want_blocks=False)
                sg.refresh_reference(src, self.th, self.models, self.rp, self.dev)
            else:
                self.references_chunked(src, ranges)
                src.partial = ranges is not None
        finally:
            sc.CUT = cut0
            sg.strike_chunks_fast = _scf
        torch.cuda.empty_cache()
        return time.perf_counter() - t_

    def references_chunked(self, src, ranges=None):
        """A piece's references in chunks (decisions, 2026-12-07: the whole-piece build ran out of memory on a long piece
        and took over 13 min on a dense 3.4 min one; chunks that carried the strikes still sounding as continuations
        re-probed hundreds of pedal-held strikes each): each strike probed once, in a window from the start of the
        REF_CHUNK s chunk where its onset lies to REF_TAIL s past the chunk's end (no continuations). Its prior
        energy goes into kappa's map over that whole window (what it has past the window's end, 30-90 s after its
        onset and cut at 50 dB, is left out); its block from the same window. Two passes as sg.refresh_reference: the
        map, then the blocks under the weights with that map. ranges: [(s0, s1)] samples: only the chunks whose
        windows reach them (the guard's windows: the rest of the map stays zero)."""
        th, dev = self.th, self.dev
        hop, tail = int(REF_CHUNK * SR) // NM * NM, int(REF_TAIL * SR) // NM * NM
        Fp = src.T // NM + 1
        for want_blocks in (False, True):
            E_new = torch.zeros(st2.NREG, 3, Fp, NM, dtype=torch.bfloat16)   # RAM (decision, 2026-12-07: the run
            # died silently twice in a long piece's references; bfloat16 keeps float32's range at 3 digits)
            blocks = {}
            a = 0
            while a < src.T - NM:
                w1 = min(a + hop + tail, src.T)
                on_ = np.round(np.asarray(src.notes)[:, 1] * SR) if len(src.notes) else np.zeros(0)
                none = not np.any((on_ >= a) & (on_ < a + min(hop, w1 - a)))
                if none or (ranges is not None and not any(a < r1 and w1 > r0 for r0, r1 in ranges)):
                    if a + hop >= src.T:                   # no onset in this chunk (an empty design breaks the build)
                        break
                    a += hop
                    continue
                W = sg.build_window(src, a, w1, min(hop, w1 - a), 0, (w1 - a) // NM - 1, th, self.models, self.rp, dev,
                                    self.loop.dt, cont=False)
                if W["D"].S:
                    P, var = W["P"], W["var"]
                    with torch.no_grad():
                        if src.E is not None:
                            var.E = sg.window_E(src, a, P.F).to(dev)
                        sg.apply(P, th, var)
                        bl, E = sg.probe_fast(P, var, True, want_blocks)
                    f0 = a // NM
                    nf = min(E.shape[2] - 1, Fp - f0)
                    E_new[:, :, f0:f0 + nf] += E[:, :, :nf].cpu().to(torch.bfloat16)
                    if want_blocks:
                        for s_, b_ in bl.items():
                            blocks[int(W["idx"][s_])] = b_
                    del bl, E
                sg.drop_window(W, th)
                del W
                gc.collect()
                torch.cuda.empty_cache()
                if a + hop >= src.T:
                    break
                a += hop
            src.E = E_new
            if want_blocks:
                src.blocks = blocks

    def drop_refs(self, src):
        src.E, src.blocks = None, {}
        self.srcs.pop(src.pid, None)
        for k in [k for k in self.cont_cache if k[0] == "scan" and k[1] == src.pid]:
            self.cont_cache.pop(k)

    def windows(self, src):
        out, w0 = [], 0
        while w0 < src.T - NM:
            w1 = min(w0 + SEG, src.T)
            out.append((w0, w1, w1 >= src.T))
            if w1 >= src.T:
                break
            w0 += HOP
        return out

    # ---- one window
    def solve(self, src, w0, w1, ring=None, g=None, cache_key=None):
        """Build, (ring,) solve from zero. Returns W (or None if no strike), av, info."""
        W = self.build(src, w0, w1, ring, g, cache_key)
        if W is None:
            return None, None, None
        av, info = self.solve_W(W)
        return W, av, info

    def solve_W(self, W):
        """The solve from zero. With the ring: its numbers g are small (|g| << 1), so the solve goes to a fixed point
        instead of carrying the ring in its operator: solve without it (a0), take the ring made by a0 off the data,
        solve again from a0 (a1); exact to first order in g (decision, 2026-12-07: the ring inside the operator cost
        25-30 s a dense window against about 5, scratch/night1/gram_cal_log.txt)."""
        src, P = W["src"], W["P"]
        r = W.get("ring")
        on = r is not None and r.active
        if on:
            r.on = False
        src.cache_a = {}
        av, info = self.loop.solve(W, maxiter=MAXIT)
        if on and bool((r.g != 0).any()):
            Y0 = P.Y0
            Cr = rg.ring_coefs(P, r, av)
            P.Y0 = Y0 - Cr.to(Y0.dtype)
            self.loop.cache(W, av)
            av2, info2 = self.loop.solve(W, maxiter=MAXIT)
            P.Y0 = Y0
            info = {**info2, "iters": info["iters"] + info2["iters"], "iters0": info["iters"]}
            av = av2
            del Cr
        if on:
            r.on = True
        return av, info

    def build(self, src, w0, w1, ring=None, g=None, cache_key=None):
        th, dev = self.th, self.dev
        self.loop.use(src)
        Tw = w1 - w0
        W = sg.build_window(src, w0, w1, Tw, 0, Tw // NM - 1, th, self.models, self.rp, dev, self.loop.dt)
        if W["D"].S == 0:
            sg.drop_window(W, th)
            return None
        self.window_setup(W, cache_key)
        r = None
        if ring is not None:
            if src.fs is None:
                src.fs = rg.FreeState(src, th)
            r = rg.Ring(W, th, ring, g, self.models, dev, src.fs, self.loop.dt)
        rg.attach(W, r, th)
        return W

    def window_setup(self, W, key=None):
        """sg.window_setup with the continuations' blocks (probed in the window) kept per key: the guard's and the
        pitch scan's windows are solved again and again under the same weights (decision, 2026-12-07: the guard's 21
        windows took 1,122 s, most of it these probes; the ring does not enter them)."""
        th, dev = self.th, self.dev
        P, var, src = W["P"], W["var"], W["src"]
        var.E = sg.window_E(src, W["w0"], P.F).to(dev)
        D = P.D
        blocks = {s_: src.blocks[int(W["idx"][s_])].to(dev) for s_ in range(D.S) if not W["cont"][s_]}
        cl = [s_ for s_ in range(D.S) if W["cont"][s_]]
        if cl:
            want = set(int(W["idx"][s_]) for s_ in cl)
            own = self.cont_cache.get(key) if key is not None else None
            if own is None or set(own) != want:
                with torch.no_grad():
                    sg.apply(P, th, var)
                    try:
                        o_ = sg.probe_fast(P, var, want_E=False, want_blocks=True, strikes=cl)[0]
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        o_ = sg.probe_fast(P, var, want_E=False, want_blocks=True, strikes=cl)[0]
                own = {int(W["idx"][s_]): v.cpu() for s_, v in o_.items()}
                if key is not None:
                    self.cont_cache[key] = own
            blocks.update({s_: own[int(W["idx"][s_])].to(dev) for s_ in cl})
        P.blocks = blocks
        with torch.no_grad():
            sg.apply(P, th, var)
            P.precond_setup()
            sg.event_setup_batched(P)
            sg.batch_setup(P)
            sg.batch_precond_setup(P)
        P.prior_apply = lambda a, P=P: sg.prior_apply_batched(P, a)
        P.precond = lambda r, P=P: sg.precond_batched(P, r)

    def model_coefs(self, W, av):
        P = W["P"]
        with torch.no_grad():
            sg.apply(P, self.th, W["var"])
            P._add_extra = True
            try:
                M = P.A(av).to(F64)
            finally:
                P._add_extra = False
        return M

    def bits(self, W, av):
        per, _ = R.window_q(W["P"], av, self.th, W["var"])
        return float(per.sum()), len(per)

    def left_db(self, W, M, band=None):
        P = W["P"]
        Y = P.Y0.to(F64)
        Rr = (Y - M) ** 2
        if band is not None:
            m = torch.as_tensor(R_FBIN >= band, device=self.dev)
            return 10 * np.log10(float(Rr[..., m].sum()) / float((Y[..., m] ** 2).sum()))
        return 10 * np.log10(float(Rr.sum()) / float((Y ** 2).sum()))

    def release(self, W):
        if W is not None:
            sg.drop_window(W, self.th)
        gc.collect()
        torch.cuda.empty_cache()


R_FBIN = (np.arange(NM) + 0.5) * SR / (2 * NM)
_scf = sg.strike_chunks_fast


def _scf_big(P, s, cols=None, budget=2.5e9, z_budget=3.0e9):
    """sg.strike_chunks_fast with 3 GB for a strike's convolved columns, not 1.2 (decision, 2026-12-07: a pedal-held
    strike in a 90 s reference window went the slow overlap-save way, scratch/night1_dry3.out's stacks)."""
    return _scf(P, s, cols, budget, z_budget)




class CroppedE:
    """A piece's kappa map kept only on some windows' frames (zeros elsewhere): what sg.window_E reads (.shape and
    [:, :, a:b]). The guard's pieces keep theirs all night; a whole map is GBs of RAM for a long piece."""

    def __init__(self, E, ranges):
        self.shape = tuple(E.shape)
        self.segs = [(a, b, E[:, :, a:b].clone()) for a, b in ranges]

    def __getitem__(self, ix):
        sl = ix[2]
        a, b = sl.start or 0, sl.stop if sl.stop is not None else self.shape[2]
        out = torch.zeros(self.shape[0], self.shape[1], b - a, self.shape[3], dtype=torch.float32)
        for a0, b0, t in self.segs:
            lo, hi = max(a, a0), min(b, b0)
            if hi > lo:
                out[:, :, lo - a:hi - a] = t[:, :, lo - a0:hi - a0]
        return out

    def to(self, dev):
        raise RuntimeError("CroppedE is read only through sg.window_E")


def crop_refs(src, wins):
    """Keep src's map on the windows' frames and the blocks of the notes that sound in them (onsets from 60 s before)."""
    ranges = [(w0 // NM, min(w1 // NM + 2, src.E.shape[2])) for w0, w1 in wins]
    src.E = CroppedE(src.E, ranges)
    on = np.asarray(src.notes)[:, 1]
    keep = set()
    for w0, w1 in wins:
        keep |= set(np.nonzero((on >= w0 / SR - 60.0) & (on < w1 / SR))[0].tolist())
    src.blocks = {k: v for k, v in src.blocks.items() if k in keep}


# ================================================================ the store

def em_ratios(n, W, av, ss):
    """Per strike in ss: the EM's power statistic per cluster (stage2_loop.Loop.em_collect: tr(P0^-1 E[a a^H]) / m with
    the posterior block from the piece's references), as {kc: r}; None where the block is missing."""
    th, dev, src = n.th, n.dev, W["src"]
    P, D = W["P"], W["D"]
    pc = th._pctx[id(D)]
    out = {}
    with torch.no_grad():
        lg = th.prior_logg(D)
        soft = lg - th.pow_off[pc.kc, pc.vb]
        for s in ss:
            blk = src.blocks.get(int(W["idx"][s]))
            if blk is None:
                out[s] = None
                continue
            K = int(D.K[s])
            Si = torch.linalg.inv(blk.to(dev))
            Cc = (Si[:K, :K] + Si[K:, K:]) + 1j * (Si[K:, :K] - Si[:K, K:])
            ix = torch.arange(int(D.off[s]), int(D.off[s + 1]), device=dev)
            x = av[ix].to(C128)
            E = x[:, None] * x.conj()[None, :] + Cc
            Q0 = torch.as_tensor(D.pinv2(int(s)), device=dev)
            scl = torch.exp(-0.5 * soft[ix]).to(C128)
            M = 0.5 * (scl[:, None] * Q0 * scl[None, :])
            Pm = torch.real(M * E.T)
            kcs = pc.kc[ix]
            u = torch.unique(kcs)
            out[s] = {int(c): float(Pm[kcs == c][:, kcs == c].sum() / (kcs == c).sum()) for c in u}
    return out


class PieceRec:
    def __init__(self, src):
        self.d = {"pid": src.pid, "note": [], "key": [], "vel": [], "t_midi": [], "on": [], "amp": [], "em": [], "lam": {}, "cluster": {},
                  "kc": {}, "win": [], "notes": np.asarray(src.notes), "ends": np.asarray(src.ends),
                  "z": {k: np.asarray(v) for k, v in src.z.items() if k.endswith("_t") or k.endswith("_v")}}
        self.resid = np.zeros((2, src.T), np.float16)

    def add_window(self, n, W, av, M, w0, w1, last, info, lvl, dt_, ring_n):
        src, D, P = W["src"], W["D"], W["P"]
        Tw = w1 - w0
        keep = slice(0, Tw if last else HOP)
        with torch.no_grad():
            m = P.mdct.inv(M)[:, :Tw]
            y = torch.as_tensor(src.y[:, w0:w1], dtype=F64, device=n.dev)
            self.resid[:, w0:w1][:, keep] = (y - m)[:, keep].cpu().numpy().astype(np.float16)
        ac = av[:D.N].detach().to(C128).cpu().numpy()
        ss = [s for s in range(D.S) if not W["cont"][s] and (last or D.on[s] < HOP)]
        em = em_ratios(n, W, av, ss)
        for s in ss:
            k = int(D.key[s])
            j = int(W["idx"][s])
            self.d["note"].append(j); self.d["key"].append(k); self.d["vel"].append(int(D.vel[s]))
            self.d["t_midi"].append(float(src.notes[j, 1])); self.d["on"].append(int(D.on[s]) + w0)
            self.d["amp"].append(ac[int(D.off[s]):int(D.off[s + 1])].copy())
            self.d["em"].append(em[s])
            if k not in self.d["lam"]:
                self.d["lam"][k] = P.st.lam[k].detach().to(C128).cpu().numpy()
                self.d["cluster"][k] = np.asarray(D.kd[k]["cluster"]).copy()
                self.d["kc"][k] = n.th.mode_kc[k].cpu().numpy()
        self.d["win"].append((w0, w1, int(D.S), int(info["iters"]), float(info["resid"][-1]), lvl, dt_, ring_n))
        return len(ss)

    def save(self, d, extra):
        os.makedirs(d, exist_ok=True)
        self.d.update(extra)
        name = self.d["pid"].replace("MIDI-Unprocessed_", "")
        np.save(os.path.join(d, name + ".npy"), self.d, allow_pickle=True)
        np.save(os.path.join(d, name + "_resid.npy"), self.resid)


# ================================================================ the run

class Run:
    def __init__(self, a, dev, log):
        self.a, self.dev, self.log = a, dev, log
        self.out = a.out
        self.n = Night(a.out, dev, log)
        self.state_f = os.path.join(a.out, "state.pt")
        self.order, self.held, self.dur = pieces()
        self.guard_pids = self.order[-7:]
        if a.dry:                                      # a check of the flow: the shortest pieces, one guard piece, one held out
            short = sorted(self.order, key=lambda p: self.dur[p])
            self.order = short[:a.maxpieces or 2]
            self.guard_pids = self.order[-1:]
            self.held = sorted(self.held, key=lambda p: self.dur[p])[:1]
        elif a.maxpieces:
            self.order = self.order[:a.maxpieces]
        if os.path.exists(self.state_f):
            self.S = torch.load(self.state_f, weights_only=False)
            log(f"   resumed from {self.state_f}: phase {self.S['phase']}, {len(self.S['done'])} pieces done, "
                f"{self.S['min_done']:.1f} min of music")
        else:
            self.S = {"t_launch": time.time(), "phase": "opening", "done": [], "min_done": 0.0, "pass_sec": 0.0,
                      "held_at": None, "ring_hist": [], "guard": [], "shifts": {}, "pitch": {}, "proj": None,
                      "step1_sec": None, "after_hold": [], "k51_done": [], "held4_done": [], "held1_done": [],
                      "guard_tol": a.guard_tol}
        self.hours = a.hours
        self.table = None
        self.g = None
        self.acc = None

    def save_state(self):
        if self.g is not None:
            self.S["g"] = self.g.cpu().numpy()
            self.S["acc"] = (self.acc.b, self.acc.G, self.acc.nwin)
        torch.save(self.S, self.state_f + ".tmp")
        os.replace(self.state_f + ".tmp", self.state_f)

    def left_h(self):
        return self.hours - (time.time() - self.S["t_launch"]) / 3600.0

    # ---- the opening
    def opening(self):
        n, log, th = self.n, self.log, self.n.th
        t0 = time.perf_counter()
        log("== the opening ==")
        sh = self.never_played_shifts()
        self.S["shifts"] = sh
        self.apply_shifts()
        self.table = rg.PartnerTable(th)
        log(f"   the partner table (within {rg.TOL_HZ} Hz, partials up to {rg.NMAX}, the fit's frequencies after the shifts): {self.table.summary()}")
        self.S["table"] = {k: getattr(self.table, k) for k in ("i", "q", "j", "p", "fq", "fp", "nq", "np")}
        self.g = torch.zeros(self.table.n, dtype=C128, device=self.dev)
        self.acc = rg.RingAcc(self.table.n)
        self.guard_reading("opening (g = 0)")
        log(f"   (the opening: {(time.perf_counter() - t0) / 60:.1f} min)")
        self.S["phase"] = "held1"
        self.save_state()

    def apply_shifts(self):
        th = self.n.th
        with torch.no_grad():
            for side, (keys, d) in self.S["shifts"].items():
                if d is None:
                    continue
                for k in keys:
                    th.tune[th.kidx[k]] += d

    def never_played_shifts(self):
        """Each side of the keys rung G's pieces never play: the median over the side's keys of the tuning search on the
        training pieces less its reading on Pianoteq (the low side at partials 5-8, the top at 1-4); tried on the six
        windows of the training pieces with the most strikes on the side, kept if what the solve leaves at the side's
        partials is lower with it."""
        n, log, th, dev = self.n, self.log, self.n.th, self.dev
        g4 = {s.replace("MIDI-Unprocessed_", "") for s in L.MAESTRO_TRAIN}
        cnt = np.zeros(109, int)
        for pid in L.MAESTRO_TRAIN:
            z, _ = L.load_maestro(pid)
            for k in z["notes"][:, 0].astype(int):
                cnt[k] += 1
        never = [k for k in range(21, 109) if cnt[k] == 0]
        sides = {"low": ([k for k in never if k <= 32], (5, 8)), "top": ([k for k in never if k >= 91], (1, 4))}
        log(f"   never played by rung G's pieces: {len(never)} keys: low {sides['low'][0]}, top {sides['top'][0]}")
        # the search over the training pieces (stage2_freq's, against rung G's fit)
        t_ = time.perf_counter()
        PF, _ = FQ.fit_partials(FIT, dev)
        win = torch.hann_window(FQ.W1 - FQ.W0, device=dev, dtype=torch.float64)
        import soundfile as sf
        idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
        rows = {}
        train = sorted(self.order) if not self.a.maxpieces else self.order
        for j, pid in enumerate(train):
            x = idx[pid]
            y, sr = sf.read("data/maestro24k/" + x["audio"], dtype="float64")
            notes = np.load("data/maestro24k/" + x["midi"])["notes"].astype(np.float64)
            rows[pid] = FQ.piece_devs(y, notes, PF, j, 10000.0, dev, win)
        pp = {}
        for pid, r in rows.items():
            v = np.concatenate([dv[PF[k][1] <= 4.5] for k, (dv, nn) in r.items()]) if r else np.zeros(0)
            v = v[np.isfinite(v)]
            pp[pid] = float(np.median(v)) if len(v) >= 20 else np.nan
        sess = float(np.nanmedian(list(pp.values())))
        pt = np.load("runs/two_stage/rungH/freq/pianoteq.npy", allow_pickle=True).item()["res"]
        out = {}
        for side, (keys, (n0, n1)) in sides.items():
            diffs = []
            for k in keys:
                M = np.array([rows[p][k][0] - (pp[p] - sess) for p in rows if k in rows[p] and np.isfinite(pp[p])])
                if not len(M) or k not in pt:
                    continue
                nn = PF[k][1]
                sel = (nn >= n0 - 0.5) & (nn <= n1 + 0.5)
                mus = np.array([np.nanmedian(M[:, c]) if np.isfinite(M[:, c]).sum() >= 3 else np.nan for c in range(M.shape[1])])
                ptd = pt[k]["dev"]
                dd = (mus - ptd)[sel & np.isfinite(mus) & np.isfinite(ptd)]
                if len(dd):
                    diffs.append((k, float(np.median(dd)), len(dd)))
            d = float(np.median([x[1] for x in diffs])) if diffs else None
            log(f"   {side} side, partials {n0}-{n1}: the search on the training pieces less Pianoteq's, per key: " +
                ", ".join(f"{k} {v:+.1f} c ({m})" for k, v, m in diffs) + (f"; the side's candidate {d:+.2f} c" if d is not None else "; no candidate"))
            out[side] = (keys, d)
        log(f"   (the search: {time.perf_counter() - t_:.0f} s, {len(rows)} pieces)")
        # the test: six windows per side
        kept = {}
        for side, (keys, d) in out.items():
            if d is None or not keys:
                kept[side] = (keys, None)
                continue
            cand = []
            for pid in train:
                nt = np.load("data/maestro24k/" + idx[pid]["midi"])["notes"]
                on = nt[:, 1]
                ks = np.isin(nt[:, 0].astype(int), keys)
                T = self.dur.get(pid, on.max() + 5)
                w0 = 0.0
                while w0 < T - 1:
                    c_ = int(np.sum(ks & (on >= w0) & (on < w0 + 25)))
                    if c_:
                        cand.append((c_, pid, w0))
                    w0 += 20.0
            cand.sort(key=lambda t: -t[0])
            wins = cand[:6]
            res = {}
            wl = {}
            for c_, pid, ws in wins:
                wl.setdefault(pid, []).append(ws)
            for pid, ws_ in wl.items():                # the references only around the test's windows
                src = n.source(pid)
                src.E, src.blocks = None, {}           # a piece in both sides' tests: its references for this side's windows
                rr = [(int(w * SR) // NM * NM, min(int(w * SR) // NM * NM + SEG, src.T)) for w in ws_]
                n.references(src, crop_ok=True, ranges=rr)
                crop_refs(src, rr)                     # RAM: a full map is GBs for a long piece (the first launch died)
            for lab, dd in (("without", 0.0), ("with", d)):
                with torch.no_grad():
                    for k in keys:
                        th.tune[th.kidx[k]] += dd
                tot = [0.0, 0.0, 0.0, 0.0]
                for c_, pid, ws in wins:
                    src = n.srcs[pid]
                    w0 = int(ws * SR) // NM * NM
                    w1 = min(w0 + SEG, src.T)
                    W, av, info = n.solve(src, w0, w1)
                    if W is None:
                        continue
                    M = n.model_coefs(W, av)
                    rows_ = W["rows"]
                    kb = R_FBIN
                    msk = np.zeros(NM, bool)
                    for k in keys:
                        for f_ in rows_.kp_f[rows_.kp_key == k] if hasattr(rows_, "kp_f") else []:
                            b = int(f_ / (SR / (2 * NM)))
                            msk[max(b - 2, 0):b + 3] = True
                    mt = torch.as_tensor(msk, device=self.dev)
                    Y = W["P"].Y0.to(F64)
                    tot[0] += float(((Y - M)[..., mt] ** 2).sum()); tot[1] += float((Y[..., mt] ** 2).sum())
                    tot[2] += float(((Y - M) ** 2).sum()); tot[3] += float((Y ** 2).sum())
                    n.release(W)
                with torch.no_grad():
                    for k in keys:
                        th.tune[th.kidx[k]] -= dd
                res[lab] = (10 * np.log10(tot[0] / max(tot[1], 1e-300)), 10 * np.log10(tot[2] / max(tot[3], 1e-300)))
            keep = res["with"][0] < res["without"][0]
            log(f"   {side} side: its six windows ({', '.join(f'{p[-14:]}@{w:.0f}s:{c}' for c, p, w in wins)}): what the solve leaves at the "
                f"side's partials {res['without'][0]:+.2f} dB without the shift, {res['with'][0]:+.2f} with {d:+.2f} c (all bins "
                f"{res['without'][1]:+.2f}, {res['with'][1]:+.2f}): {'kept' if keep else 'not kept'}")
            kept[side] = (keys, d if keep else None)
        for src in list(n.srcs.values()):
            n.drop_refs(src)
        return kept

    # ---- a piece's own numbers: the pitch scan on its first two windows (N14)
    def piece_numbers(self, pid, ranges=None):
        n, log = self.n, self.log
        src = n.source(pid)
        t_ref = n.references(src, crop_ok=ranges is not None, ranges=ranges)
        if t_ref > 0:
            log(f"   {pid[-26:]}: references {t_ref:.0f} s ({len(src.notes)} notes, {src.T / SR / 60:.1f} min)")
        if pid in self.S["pitch"]:
            src.pp["pitch"] = torch.as_tensor(self.S["pitch"][pid]["pitch"], dtype=F64, device=self.dev)
            return src, t_ref, 0.0
        t_ = time.perf_counter()
        p0 = float(self.n.search.get(pid, 0.0))
        wins = self.n.windows(src)[:2]
        res = []
        ring_on = self.table is not None
        for p in (p0 - SCAN_STEP, p0, p0 + SCAN_STEP):
            src.pp["pitch"] = torch.as_tensor(p, dtype=F64, device=self.dev)
            b, nf, hf = 0.0, 0, [0.0, 0.0]
            for w0, w1, last in wins:
                W, av, info = n.solve(src, w0, w1, self.table if ring_on else None, self.g, cache_key=("scan", src.pid, w0))
                if W is None:
                    continue
                bb, ff = n.bits(W, av)
                b += bb; nf += ff
                M = n.model_coefs(W, av)
                Y = W["P"].Y0.to(F64)
                m = torch.as_tensor(R_FBIN >= 2000, device=self.dev)
                hf[0] += float(((Y - M)[..., m] ** 2).sum()); hf[1] += float((Y[..., m] ** 2).sum())
                n.release(W)
            res.append((p, b / max(nf * 2 * NM * math.log(2), 1), 10 * np.log10(hf[0] / max(hf[1], 1e-300))))
        best = max(res, key=lambda r: r[1])
        src.pp["pitch"] = torch.as_tensor(best[0], dtype=F64, device=self.dev)
        self.S["pitch"][pid] = {"pitch": best[0], "scan": res, "search": p0}
        dt_ = time.perf_counter() - t_
        log(f"   {pid[-26:]}: pitch scan " + "; ".join(f"{p:+.2f} c: {b:+.5f} bits, over 2 kHz {h:+.2f} dB" for p, b, h in res) +
            f" -> {best[0]:+.2f} c ({dt_:.0f} s; references {t_ref:.0f} s)")
        return src, t_ref, dt_

    # ---- the guard (N16, N17)
    def guard_windows(self):
        out = []
        for pid in self.guard_pids:
            src = self.n.srcs.get(pid)
            fresh = src is None
            if fresh:
                src = self.n.source(pid)
            ws = []
            for fr in (0.2, 0.5, 0.8):
                w0 = int(fr * (src.T - SEG)) // NM * NM
                ws.append((w0, min(w0 + SEG, src.T)))
                out.append((src, w0, min(w0 + SEG, src.T)))
            if fresh or src.E is None:
                # the references only where the guard's windows and the pitch scan's two windows need them
                self.piece_numbers(pid, ranges=ws + [(0, min(src.T, HOP + SEG))])
            if not isinstance(src.E, CroppedE):
                crop_refs(src, ws)
        return out

    def bits_on(self, wins):
        tot, nf = 0.0, 0
        for src, w0, w1 in wins:
            self.n.references(src, crop_ok=True)
            W, av, info = self.n.solve(src, w0, w1, self.table, self.g, cache_key=(src.pid, w0))
            if W is None:
                continue
            b, f = self.n.bits(W, av)
            tot += b; nf += f
            self.n.release(W)
        return tot / max(nf * 2 * NM * math.log(2), 1)

    def guard_reading(self, label):
        t_ = time.perf_counter()
        b = self.bits_on(self.guard_windows())
        G = self.S["guard"]
        msg = ""
        trip = False
        if G:
            fall = G[-1]["bits"] - b
            msg = f"; against the reading before {-fall:+.5f}"
            if fall > self.S["guard_tol"]:
                trip = True
        G.append({"label": label, "bits": b, "g": self.g.cpu().numpy().copy(), "min": self.S["min_done"], "t": time.time()})
        self.log(f"   the guard ({label}, {self.S['min_done']:.0f} min of music): {b:+.5f} bits per sample on 21 windows of the last "
                 f"seven training pieces{msg} ({time.perf_counter() - t_:.0f} s)")
        if trip:
            g_back = G[-2]["g"]
            self.g.copy_(torch.as_tensor(g_back, dtype=C128, device=self.dev))
            self.S["held_at"] = self.S["min_done"]
            self.S["guard_tripped"] = label
            self.log(f"   THE GUARD TRIPPED: bits fell by more than {self.S['guard_tol']} bits per sample; the ring's numbers go back "
                     f"to the reading before and are held from here")
        return b

    # ---- the held-out pieces (steps 1 and 4)
    def held_pieces(self, step):
        n, log = self.n, self.log
        key = "held1_done" if step == 1 else "held4_done"
        d = os.path.join(self.out, "store_held1" if step == 1 else "store_held4")
        t0 = time.perf_counter()
        ring_on = step == 4
        for pid in self.held:
            if pid in self.S[key]:
                continue
            src, t_ref, t_scan = self.piece_numbers(pid)
            self.piece_pass(src, d, ring_on=ring_on, accumulate=False, tag=f"step {step}")
            n.drop_refs(src)
            self.S[key].append(pid)
            self.save_state()
        log(f"   (step {step}, the held-out pieces: {(time.perf_counter() - t0) / 60:.1f} min)")
        return time.perf_counter() - t0

    # ---- one piece through the pass
    def piece_pass(self, src, d, ring_on, accumulate, tag, on_window=None):
        n, log = self.n, self.log
        rec = PieceRec(src)
        nw = 0
        for w0, w1, last in n.windows(src):
            t_ = time.perf_counter()
            W, av, info = n.solve(src, w0, w1, self.table if ring_on else None, self.g)
            if W is None:
                continue
            M = n.model_coefs(W, av)
            lvl = n.left_db(W, M)
            if not math.isfinite(lvl) or not bool(torch.isfinite(av).all()):
                # decision, 2026-12-07 (a window of Recital1-3 AUDIO_03 --2 at 439 s stopped the run): the window again
                # without the ring; if still not finite it is skipped, and the run stops after five such windows
                fin_a = bool(torch.isfinite(av).all())
                n.release(W)
                W, av, info = n.solve(src, w0, w1)
                ok_ = W is not None and bool(torch.isfinite(av).all())
                if ok_:
                    M = n.model_coefs(W, av)
                    lvl = n.left_db(W, M)
                    ok_ = math.isfinite(lvl)
                self.S["nonfinite"] = self.S.get("nonfinite", []) + [(src.pid, w0, fin_a, ok_)]
                log(f"      NOT FINITE: {src.pid[-24:]} [{w0 / SR:.1f}, {w1 / SR:.1f}) s with the ring (amplitudes finite: {fin_a}); "
                    f"without the ring: {'finite, kept' if ok_ else 'not finite, the window skipped'}")
                if not ok_:
                    if W is not None:
                        n.release(W)
                    if len([x for x in self.S["nonfinite"] if not x[3]]) >= 5:
                        raise RuntimeError("five windows not finite")
                    continue
            nr = 0
            if accumulate:
                nr = self.acc.add(W["P"], av, W["ring"], n.th, W["var"])
            dt_ = time.perf_counter() - t_
            r = W.get("ring")
            kept = rec.add_window(n, W, av, M, w0, w1, last, info, lvl, dt_, (r.n_fake if r is not None and r.active else 0))
            at_cap = info["iters"] >= MAXIT
            self.cap_run = (self.cap_run + 1) if at_cap else 0
            if self.cap_run >= 20:
                raise RuntimeError("20 windows in a row at the iteration cap")
            log(f"      {tag} {src.pid[-24:]} [{w0 / SR:6.1f}, {w1 / SR:6.1f}) s: {int(W['D'].S)} strikes, {kept} kept; "
                f"{info['iters']} it to {float(info['resid'][-1]):.0e}; left {lvl:+.2f} dB; "
                f"{(r.n_fake if r is not None and r.active else 0)} partner notes, {nr} entries read; {dt_:.1f} s")
            n.release(W)
            del W, av, M
            nw += 1
            if on_window is not None:
                on_window((w1 - w0 if last else HOP) / SR / 60.0)
        rec.save(d, {"pitch": float(src.pp["pitch"]), "log_noise": src.pp["log_noise"].cpu().numpy(), "tag": tag,
                     "ring_held": self.S["held_at"] is not None})
        return rec

    # ---- the clock
    def need_after_pass_h(self):
        rate = self.S["pass_sec"] / max(self.S["min_done"], 1e-9) / 3600.0           # h per min of music
        ref = self.S.get("ref_sec", 0.0) / max(self.S["min_done"], 1e-9) / 3600.0
        t3b = B100 * (ref + (rate - ref) * COST_K51)         # step 3b: references again, the solves 3.5 times as long
        t4 = (self.S["step1_sec"] or 0.0) / 3600.0
        return t3b + t4 + STEP5_H + SPARE_H, rate

    def project(self):
        need, rate = self.need_after_pass_h()
        if self.S["min_done"] < 1 or rate <= 0:
            return None
        budget = self.left_h() - need
        return self.S["min_done"] + max(budget, 0) / rate

    def refresh(self):
        (dm, dx), g1 = self.acc.refresh(self.g)
        seen = self.acc.nwin > 0
        mag = np.abs(g1[seen])
        rec = {"min": self.S["min_done"], "move_med": dm, "move_max": dx, "n_seen": int(seen.sum()),
               "size_q": np.quantile(mag, [0.5, 0.9, 1.0]).tolist() if len(mag) else [0, 0, 0]}
        self.S["ring_hist"].append(rec)
        db = lambda v: 20 * np.log10(max(v, 1e-12))
        self.log(f"   the ring's refresh at {self.S['min_done']:.0f} min: {rec['n_seen']} entries read; moved by median {dm:.2e}, max {dx:.2e}; "
                 f"|g| median {db(rec['size_q'][0]):.1f} dB, 90 % {db(rec['size_q'][1]):.1f} dB, max {db(rec['size_q'][2]):.1f} dB")
        np.save(os.path.join(self.out, "ring", f"g_{len(self.S['ring_hist']):03d}.npy"), g1)

    def the_pass(self):
        n, log = self.n, self.log
        os.makedirs(os.path.join(self.out, "ring"), exist_ok=True)
        d = os.path.join(self.out, "store")
        self.win_count = 0
        next_guard = [None]

        def on_window(mins):
            self.S["min_done"] += mins
            if self.S["held_at"] is None:
                self.win_count += 1
                if self.win_count % 10 == 0:
                    self.refresh()
                if self.a.dry and self.win_count == 12:
                    self.pending_guard = "dry"
                    self.S["held_at"] = self.S["min_done"]
                    log("   (dry: the ring held after 12 windows)")
                    return
                proj = self.project()
                if proj is not None:
                    self.S["proj"] = proj
                    if next_guard[0] is None:
                        k = int(self.S["min_done"] // (proj / 20)) + 1
                        next_guard[0] = k * proj / 20
                    if self.S["min_done"] >= next_guard[0]:
                        self.pending_guard = f"{self.S['min_done'] / proj * 20:.1f}/20 of the projected music"
                        next_guard[0] = (int(self.S["min_done"] // (proj / 20)) + 1) * proj / 20
                    if self.S["min_done"] >= proj / 3 and self.win_count >= 30:
                        self.refresh()
                        self.S["held_at"] = self.S["min_done"]
                        log(f"   THE RING IS HELD at {self.S['min_done']:.0f} min of music (a third of the {proj:.0f} min projected)")

        for pid in self.order:
            if pid in self.S["done"]:
                continue
            need, rate = self.need_after_pass_h()
            if self.S["min_done"] > 5 and self.left_h() < need + rate * self.dur[pid] / 60.0:
                log(f"   the clock: {self.left_h():.2f} h left, {need:.2f} h needed after the pass; the pass stops before {pid[-24:]}")
                break
            t_ = time.perf_counter()
            self.pending_guard = None
            src, t_ref, t_scan = self.piece_numbers(pid)
            held = self.S["held_at"] is not None
            rec = self.piece_pass(src, d, ring_on=True, accumulate=not held, tag="pass", on_window=on_window)
            if held:
                self.S["after_hold"].append((pid, self.dur[pid] / 60.0))
            if pid not in self.guard_pids:
                n.drop_refs(src)
            dt_ = time.perf_counter() - t_
            self.S["pass_sec"] += dt_
            self.S["ref_sec"] = self.S.get("ref_sec", 0.0) + t_ref + t_scan
            self.S["done"].append(pid)
            proj = self.S["proj"]
            log(f"   piece {len(self.S['done'])}/{len(self.order)} {pid[-26:]} ({self.dur[pid] / 60:.1f} min) done in {dt_:.0f} s "
                f"({dt_ / (self.dur[pid] / 60):.1f} s per min of music; references {t_ref:.0f} s, scan {t_scan:.0f} s); "
                f"{self.S['min_done']:.0f} min done, {100 * self.S['min_done'] / sum(self.dur[p] for p in self.order) * 60:.0f} % of the round; "
                f"projected {proj or 0:.0f} min; {self.left_h():.2f} h of the night left")
            if self.pending_guard and self.S["held_at"] is None:
                self.guard_reading(self.pending_guard)
            elif self.pending_guard and self.S["held_at"] is not None and len(self.S["guard"]) < 8:
                self.guard_reading("at the hold")
            self.save_state()
        self.S["phase"] = "3b"
        self.save_state()

    def step3b(self):
        """The first 100 min the pass solved after the ring was held, solved again at log kappa -5.1, the same ring;
        the blocks re-probed under that kappa (the map is the strikes' energy, kappa's own scale apart)."""
        n, log, th = self.n, self.log, self.n.th
        d = os.path.join(self.out, "store_k51")
        t0 = time.perf_counter()
        tot = 0.0
        sel = []
        ah = self.S["after_hold"] or ([(p, self.dur[p] / 60.0) for p in self.S["done"][:1]] if self.a.dry else [])
        for pid, m in ah:
            if tot >= B100:
                break
            sel.append(pid); tot += m
        log(f"== step 3b: {len(sel)} pieces, {tot:.0f} min, at log kappa {K51} with the held ring ==")
        with torch.no_grad():
            th.log_kappa = torch.full_like(self.n.kappa_fit, K51)
        for pid in sel:
            if pid in self.S["k51_done"]:
                continue
            src = n.source(pid)
            src.pp["pitch"] = torch.as_tensor(self.S["pitch"][pid]["pitch"], dtype=F64, device=self.dev)
            src.E, src.blocks = None, {}
            n.references(src)
            self.piece_pass(src, d, ring_on=True, accumulate=False, tag="3b")
            n.drop_refs(src)
            self.S["k51_done"].append(pid)
            self.save_state()
        with torch.no_grad():
            th.log_kappa = self.n.kappa_fit.clone()
        log(f"   (step 3b: {(time.perf_counter() - t0) / 60:.1f} min)")

    def run(self):
        log = self.log
        if self.S["phase"] != "opening":
            self.apply_shifts()
            T = self.S["table"]
            self.table = rg.PartnerTable.__new__(rg.PartnerTable)
            for k, v in T.items():
                setattr(self.table, k, v)
            self.table.n = len(T["i"])
            self.table.by_ij, self.table.partners = {}, {}
            for e in range(self.table.n):
                self.table.by_ij.setdefault((int(T["i"][e]), int(T["j"][e])), []).append(e)
            for (i, j) in self.table.by_ij:
                self.table.partners.setdefault(i, []).append(j)
            self.g = torch.as_tensor(rg.cap(np.asarray(self.S["g"])), dtype=C128, device=self.dev)
            if "ref_sec" not in self.S and self.S["done"]:
                import re
                tot = 0.0
                for ln in open(os.path.join(self.out, "log.txt"), encoding="utf-8"):
                    m_ = re.search(r"piece \d+/\d+ .* done in .*references (\d+) s, scan (\d+) s", ln)
                    if m_:
                        tot += float(m_.group(1)) + float(m_.group(2))
                self.S["ref_sec"] = tot
                log(f"   resumed: the references' and scans' seconds of the pieces done, from the log: {tot:.0f} s")
            self.acc = rg.RingAcc(self.table.n)
            self.acc.b, self.acc.G, self.acc.nwin = self.S["acc"]
        self.cap_run = 0
        if self.S["phase"] == "opening":
            self.opening()
        if self.S["phase"] == "held1":
            log("== step 1: the seven held-out pieces solved once, no ring ==")
            self.S["step1_sec"] = self.held_pieces(1)
            self.S["phase"] = "pass"
            self.save_state()
        if self.S["phase"] == "pass":
            log(f"== the pass: {len(self.order)} training pieces in a fixed random order; the ring refreshed every ten windows until held ==")
            self.the_pass()
        if self.S["phase"] == "3b":
            if self.S["held_at"] is None:
                self.S["held_at"] = self.S["min_done"]
                log("   the pass ended before the hold point: the ring is held where it is")
            self.step3b()
            self.S["phase"] = "held4"
            self.save_state()
        if self.S["phase"] == "held4":
            log("== step 4: the held-out pieces again, with the final ring ==")
            self.held_pieces(4)
            self.S["phase"] = "done"
            self.save_state()
        log(f"== the night's GPU part is done: {(time.time() - self.S['t_launch']) / 3600:.2f} h since the launch ==")


# ================================================================ the planted test of the ring (part of K1a)

def cmd_plant(a, dev, log):
    """The ring's known answer: rung G's four pieces, each window's data replaced by the model at its own solved
    amplitudes (ring off) with planted ring numbers on half the entries present, plus noise drawn from the model's own
    variance. The night's estimator then runs over the windows with refreshes every ten; read: how much of the
    planted g comes back per refresh, and what it gives where nothing was planted; the guard's bits on fixed planted
    windows between refreshes (N17's size)."""
    n = Night(a.out, dev, log)
    th = n.th
    table = rg.PartnerTable(th)
    log(f"   the partner table: {table.summary()}")
    rng = np.random.default_rng(7)
    planted = np.zeros(table.n, complex)
    on = rng.random(table.n) < 0.5
    mag = 10 ** (rng.uniform(-35, -20, table.n) / 20)                # -35..-20 dB: the cited ring's range and above
    planted[on] = (mag * np.exp(2j * np.pi * rng.random(table.n)))[on]
    gp = torch.as_tensor(planted, dtype=C128, device=dev)
    g = torch.zeros(table.n, dtype=C128, device=dev)
    acc = rg.RingAcc(table.n)
    sources = L.sources_maestro(L.MAESTRO_TRAIN)
    L.load_refs(sources, "runs/two_stage/rungG/refs.pt", log)
    S = n.S
    for s_, ps in zip(sources, S["pieces"]):
        s_.pp = {k: ps[k].to(dev) for k in L.PER_PIECE}
        s_.cache_a, s_.fs = {}, None
    wins = []
    for s_ in sources:
        for w0, w1, last in n.windows(s_):
            wins.append((s_, w0, w1))
    rng.shuffle(wins)
    wins = wins[:a.maxw]
    cache = {}

    def planted_window(src, w0, w1, gcur):
        W = n.build(src, w0, w1, table, torch.zeros_like(g))                    # the ring at zero: a_true
        if W is None:
            return None, None, None
        key = (src.pid, w0)
        P = W["P"]
        with torch.no_grad():
            if key not in cache:
                av, info = n.solve_W(W)
                r = W["ring"]
                gsave = r.g
                r.g = gp
                M = n.model_coefs(W, av)                                         # the model with the planted ring
                r.g = gsave
                ll, lr_, rr = P.lw.to(F64)
                gen = torch.Generator(device=dev).manual_seed(int(w0) % 100003)
                z = torch.randn((2,) + tuple(ll.shape), generator=gen, device=dev, dtype=F64)
                sd = torch.where(ll > 0, 1.0 / torch.sqrt(torch.clamp(ll, min=1e-30)), torch.zeros_like(ll))
                Yp = M + sd[None] * z * P.fmask[None, :, None]
                cache[key] = (Yp.to(P.Y0.dtype).cpu(), av.cpu())
            Yp, a_true = cache[key]
            P.Y0 = Yp.to(dev)
        n.release(None)
        # solve again on the planted data at the current g
        r = W["ring"]
        if r is not None:
            r.g = gcur
        av2, info2 = n.solve_W(W)
        return W, av2, info2

    t0 = time.perf_counter()
    guard_w = wins[:6]
    hist = []

    def guard():
        tot, nf = 0.0, 0
        for src, w0, w1 in guard_w:
            W, av, info = planted_window(src, w0, w1, g)
            if W is None:
                continue
            b, f = n.bits(W, av)
            tot += b; nf += f
            n.release(W)
        return tot / max(nf * 2 * NM * math.log(2), 1)
    b_prev = guard()
    log(f"   the guard's bits on six planted windows at g = 0: {b_prev:+.6f}")
    falls = []
    for i, (src, w0, w1) in enumerate(wins):
        W, av, info = planted_window(src, w0, w1, g)
        if W is None:
            continue
        nr = acc.add(W["P"], av, W["ring"], th, W["var"])
        log(f"      planted {src.pid[-24:]} [{w0 / SR:6.1f}, {w1 / SR:6.1f}) s: {int(W['D'].S)} strikes, {info['iters']} it; {nr} entries read; "
            f"{time.perf_counter() - t0:.0f} s")
        n.release(W)
        if (i + 1) % 10 == 0:
            (dm, dx), g1 = acc.refresh(g)
            seen = acc.nwin > 0
            pl = seen & on
            nu = seen & ~on
            rel = np.abs(g1[pl] - planted[pl]) / np.abs(planted[pl])
            proj = np.real(g1[pl] * np.conj(planted[pl])) / np.abs(planted[pl]) ** 2
            b = guard()
            falls.append(b_prev - b)
            hist.append({"i": i + 1, "seen": int(seen.sum()), "proj_med": float(np.median(proj)), "rel_med": float(np.median(rel)),
                         "null_db": float(20 * np.log10(np.median(np.abs(g1[nu])) + 1e-12)), "bits": b})
            log(f"   refresh after {i + 1} windows: {int(seen.sum())} entries read ({int(pl.sum())} planted, {int(nu.sum())} not); planted: "
                f"the share come back (projection) median {np.median(proj):.2f} (quartiles {np.quantile(proj, 0.25):.2f}-{np.quantile(proj, 0.75):.2f}), "
                f"|error|/|planted| median {np.median(rel):.2f}; nothing planted: |g| median {20 * np.log10(np.median(np.abs(g1[nu])) + 1e-12):.1f} dB, "
                f"90 % {20 * np.log10(np.quantile(np.abs(g1[nu]), 0.9) + 1e-12):.1f} dB (planted -35..-20 dB); the guard {b:+.6f} bits "
                f"({b - b_prev:+.6f}); moved median {dm:.2e}")
            b_prev = b
            np.save(os.path.join(a.out, "plant_hist.npy"), {"hist": hist, "planted": planted, "on": on, "g": g1, "nwin": acc.nwin}, allow_pickle=True)
    if falls:
        log(f"   the guard's largest fall between readings while the ring arrives: {max(falls):+.6f} bits per sample; N17's trip size: "
            f"{2 * max(max(falls), 0):.6f}")
    log(f"   (the planted test: {(time.perf_counter() - t0) / 60:.1f} min)")


def cmd_reads(a, dev, log):
    """N13's reading, after the night: bits per sample on the guard's 21 windows (training pieces the pass did not reach,
    or reached after the hold) with the ring's final numbers, with g = 0, and with the numbers dealt out among the
    entries at random (three draws)."""
    r = Run(a, dev, log)
    S = r.S
    r.apply_shifts()
    T = S["table"]
    r.table = rg.PartnerTable.__new__(rg.PartnerTable)
    for k, v in T.items():
        setattr(r.table, k, v)
    r.table.n = len(T["i"])
    r.table.by_ij, r.table.partners = {}, {}
    for e in range(r.table.n):
        r.table.by_ij.setdefault((int(T["i"][e]), int(T["j"][e])), []).append(e)
    for (i, j) in r.table.by_ij:
        r.table.partners.setdefault(i, []).append(j)
    g_fin = np.asarray(S["g"])
    wins = r.guard_windows()
    out = {}
    rng = np.random.default_rng(13)
    for lab, gv in [("the final ring", g_fin), ("g = 0", np.zeros_like(g_fin))] + [(f"dealt at random {j + 1}", rng.permutation(g_fin)) for j in range(3)]:
        r.g = torch.as_tensor(gv, dtype=C128, device=dev)
        out[lab] = r.bits_on(wins)
        log(f"   N13: bits per sample on the guard's windows, {lab}: {out[lab]:+.5f}")
    sh = [out[k] for k in out if k.startswith("dealt")]
    log(f"   N13: the final ring {out['the final ring'] - out['g = 0']:+.5f} bits over g = 0, {out['the final ring'] - max(sh):+.5f} over the best random deal: "
        f"{'played' if out['the final ring'] > max(sh) else 'not played'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default="runs/player/night1")
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--maxpieces", type=int, default=0)
    ap.add_argument("--maxw", type=int, default=60)
    ap.add_argument("--guard_tol", type=float, default=GUARD_TOL)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.environ.get("NIGHT1_STACKS"):
        import faulthandler
        faulthandler.dump_traceback_later(int(os.environ["NIGHT1_STACKS"]), repeat=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(a.out, "log.txt"))
    if a.cmd == "run":
        log(f"== night 1 ({time.strftime('%Y-%m-%d %H:%M')}): {a.hours} h; rung G's fit, kappa as fitted, rows out; out {a.out} ==")
        Run(a, dev, log).run()
    elif a.cmd == "reads":
        log(f"== the readings after the night ({time.strftime('%Y-%m-%d %H:%M')}) ==")
        cmd_reads(a, dev, log)
    elif a.cmd == "plant":
        log(f"== the ring's planted test ({time.strftime('%Y-%m-%d %H:%M')}): {a.maxw} windows of rung G's four pieces ==")
        cmd_plant(a, dev, log)
    else:
        raise SystemExit(a.cmd)


if __name__ == "__main__":
    main()

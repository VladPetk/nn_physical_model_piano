"""The next run of docs/night_spec.md, section 12 (built 2026-12-07): round 1 of 2018 in stages, under a microphone
path per recording session, each piece set up so that its solve holds, nothing chosen by bits, the ring out.

    .venv/Scripts/python.exe scripts/round1.py stage1 [--out runs/player/round1]   # O1, the four sessions' paths, O3
    .venv/Scripts/python.exe scripts/round1.py stage2 [--out runs/player/round1]   # held-out pieces, 3b's music, never-played keys
    .venv/Scripts/python.exe scripts/round1.py stage3 [--out runs/player/round1]   # one batch of about an hour of music
    .venv/Scripts/python.exe scripts/round1_plant.py run                           # stage 0: the build's test (12.8)

Each stage starts from the state, the paths and the stores on disk, ends with its reading and stops (12.7). The
tables, the starts and the readings are made from a store on the CPU (scripts/night1_tables.py).

Decisions (mine) beyond section 12, each with its reason:
- the pitch curve's best is the vertex of a parabola through its lowest point and the two beside it, kept between
  them (on the known answer what the solve leaves rises about quadratically in the pitch: 0.5 c 0.3 dB, 1 c 1.4 dB;
  the points of a 0.75 c grid alone cannot return a pitch within 0.25 c, 12.8);
- O3 runs for every session, not only one whose path moved (the sessions' tunings differ by 0.29-0.64 c between
  sessions, section 11 row 1, against O3's 0.4 c);
- the second try makes the window's references again (map and blocks, the chunks that reach the window) under the
  noise floor 6 dB up: the blocks depend on the noise floor, and references that were wrong are then not used again;
- the stage 1 rule's "solves on the second try" counts the scans' and the checks' solves that fail the first try's
  test (they are not tried again: a second try at a higher noise floor would bend the curve);
- a session's fit stretches are taken from its training pieces but the last; when the session has one training
  piece (the planted case), from that piece after its check (its first 65 s).
"""
import argparse, gc, glob, json, math, os, re, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

import night1 as N1
from night1 import L, sg, sc, st2, SR, F64, NM, HOP, SEG, PieceRec

DB = math.log(10) / 10       # natural log of energy per dB
MAXIT = 400                  # M3: not converged in 400 iterations is a failed first try
N1.MAXIT = MAXIT
NOISE_UP = 6.0               # dB: the noise floor over night 1's start (M3), and again on the second try
SCAN = (-0.75, 0.0, 0.75, 1.5, 2.25)   # c from the search's value (O1)
SCAN_STEP, SCAN_MAX = 0.75, 3.0
O3_TOL = 0.4                 # c
FLAT_DB = 0.1                # a curve flatter than this over its pitches does not set the pitch (12.11)
PITCH_FLAT = 0.7             # c over the search: rung G's four (12.11)
STRETCH_W = 3                # windows of a fit stretch: 65 s
REG_MIN, MAX_STRETCH = 30, 6
EPOCHS, PATH_MIN, PATH_DROP = 8, 25.0, 0.1    # O2 stops at a check falling less than 0.1 dB, 8 epochs or 25 min (the round after
                                             # stage 0, G1: stage 0's 12 min stopped session B while it still fell)
CURVE_ODD = 1.0              # dB: a curve point this far off both neighbours is solved again and logged (G2)
CARRY_DB = -2.0              # a session's check above this after its fit: the path did not carry (12.4)
SHIFT_DB = 0.3               # M6
K51 = -5.1
PRE_SEC = 30.0               # s: references for ranges start this long before each range
SEC_MIN_3B = 25.0            # min of each of the four sessions' music in step 3b (M9)
O1_SESSIONS = ("Recital9-11", "Recital12", "Recital13-15")
HELD_SESSIONS = ("Recital4", "Recital9-11", "Recital13-15", "Recital17-19")


def session_of(pid):
    return pid.split("_MID")[0].split("_")[-1]


# ================================================================ the pieces

class Round:
    """The pieces of a run: the training order, the held-out pieces, each piece's session, the search's pitch and its
    length; make_source(pid) for pieces that are not MAESTRO's."""

    planted = False

    def __init__(self, order, held, dur, search):
        self.order, self.held, self.dur, self.search = order, held, dur, search

    def session(self, pid):
        return session_of(pid)

    def train_of(self, sess):
        return [p for p in self.order if self.session(p) == sess]


def maestro_round(search):
    order, held, dur = N1.pieces()
    return Round(order, held, dur, {p: float(search.get(p, 0.0)) for p in order + held})


# ================================================================ the solve under a session's path

class R1(N1.Night):
    def __init__(self, out, dev, log, rnd):
        super().__init__(out, dev, log)
        L.PathStep.PER_REGISTER = True
        self.rnd = rnd
        if rnd is None:
            self.rnd = maestro_round(self.search)
        self.h_rung = self.th.h.detach().clone()
        self.paths = {}                  # session -> h (CPU)
        self.path_ver = 0                # bumped at every change of th.h: part of the references' key
        self.cur = None
        self.kappa_tag = "fit"
        self.pitch = {}                  # pid -> pitch taken (c)
        self.offset = None               # the round's offset over the search (O1)
        self.sess_off = {}               # session -> its own offset (O3), where it stands apart
        self.refdir = os.path.join(out, "refs")
        self.nfail1 = [0, 0]             # stage 1: solves failing the first try's test, solves
        self.run2 = 0                    # windows in a row on the second try
        self.odd_points = []             # curve points solved again (G2)
        self.path_skipped = 0            # path steps left out: their window's solve failed

    # ---- the set-up
    def set_session(self, sess):
        h = self.paths.get(sess)
        with torch.no_grad():
            self.th.h = (h if h is not None else self.h_rung).to(self.dev).clone()
        self.cur = sess
        self.path_ver += 1

    def pitch_for(self, pid):
        if pid in self.pitch:
            return self.pitch[pid]
        s = self.rnd.session(pid)
        off = self.sess_off.get(s, self.offset if self.offset is not None else 0.0)
        return float(self.rnd.search.get(pid, 0.0)) + off

    def source(self, pid):
        if pid in self.srcs:
            return self.srcs[pid]
        src = self.rnd.make_source(pid) if self.rnd.planted else L.sources_maestro([pid])[0]
        src.pp = {"log_noise": (self.noise_rel + self.level(src.y).to(F64)).to(self.dev) + NOISE_UP * DB,
                  "gain": torch.ones(2, dtype=F64, device=self.dev),
                  "pitch": torch.as_tensor(self.pitch_for(pid), dtype=F64, device=self.dev)}
        src.cache_a, src.fs, src.refkey, src.ref_ranges, src.partial = {}, None, None, None, False
        self.srcs[pid] = src
        return src

    def refkey(self, src):
        return (round(float(src.pp["pitch"]), 5), round(float(src.pp["log_noise"].sum()), 6), self.cur, self.path_ver, self.kappa_tag)

    def refs(self, src, ranges=None):
        """The piece's references at what it is solved under (M3): made again whenever its pitch, noise floor, path
        or kappa changed since they were made (the key), or other ranges are asked for."""
        key = self.refkey(src)
        if src.E is not None and src.blocks and src.refkey == key and src.ref_ranges == ranges:
            return 0.0
        src.E, src.blocks, src.partial = None, {}, False
        t = self.references(src, crop_ok=True, ranges=ranges)
        src.refkey, src.ref_ranges = key, ranges
        return t

    def references_chunked(self, src, ranges=None, passes=(False, True)):
        """night1's, with the passes chosen: (True,) makes only the blocks under the map src holds (step 3b: kappa's
        map depends on neither kappa nor the noise floor, read pianonn/stage2_seg.py). With ranges (scans, checks, a
        second try, a fit stretch) the chunks run only over each range from PRE_SEC before it to its end: strikes
        struck there, probed up to the range's end (decision, 2026-12-07: on the planted case the night's chunks cost
        45-139 s for two windows; what the windows read of a strike past their end or struck more than PRE_SEC before
        them is left out, as the chunks already leave out a strike's tail past 30 s)."""
        th, dev = self.th, self.dev
        hop, tail = int(N1.REF_CHUNK * SR) // NM * NM, int(N1.REF_TAIL * SR) // NM * NM
        Fp = src.T // NM + 1
        on_ = np.round(np.asarray(src.notes)[:, 1] * SR) if len(src.notes) else np.zeros(0)
        if ranges is None:
            segs = [(0, src.T)]
        else:
            segs = []
            for r0, r1 in sorted(ranges):
                lo = max(r0 - int(PRE_SEC * SR), 0) // NM * NM
                if segs and lo <= segs[-1][1]:
                    segs[-1] = (segs[-1][0], max(segs[-1][1], r1))
                else:
                    segs.append((lo, r1))
        for want_blocks in passes:
            E_new = torch.zeros(st2.NREG, 3, Fp, NM, dtype=torch.bfloat16) if not want_blocks or passes == (False, True) else None
            blocks = {}
            for lo, hi in segs:
              a = lo
              while a < hi - NM:
                w1 = min(a + hop + tail, hi)
                none = not np.any((on_ >= a) & (on_ < a + min(hop, w1 - a)))
                if none:
                    if a + hop >= hi:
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
                        bl, E = sg.probe_fast(P, var, E_new is not None, want_blocks)
                    if E_new is not None:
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
                if a + hop >= hi:
                    break
                a += hop
            if E_new is not None:
                src.E = E_new
            if want_blocks:
                src.blocks = blocks

    def blocks_again(self, src):
        """Step 3b: the blocks made again under the current kappa, the map kept."""
        t_ = time.perf_counter()
        self.loop.use(src)
        cut0 = sc.CUT
        sc.CUT = N1.REF_CUT
        sg.strike_chunks_fast = N1._scf_big
        try:
            self.references_chunked(src, None, passes=(True,))
        finally:
            sc.CUT = cut0
            sg.strike_chunks_fast = N1._scf
        src.refkey, src.ref_ranges = self.refkey(src), None
        torch.cuda.empty_cache()
        return time.perf_counter() - t_

    def save_refs(self, src):
        os.makedirs(self.refdir, exist_ok=True)
        torch.save({"E": src.E, "blocks": src.blocks, "key": src.refkey}, os.path.join(self.refdir, _name(src.pid) + ".pt"))

    def load_refs(self, src):
        f = os.path.join(self.refdir, _name(src.pid) + ".pt")
        if not os.path.exists(f):
            return False
        d = torch.load(f, weights_only=False)
        src.E, src.blocks, src.refkey, src.ref_ranges, src.partial = d["E"], d["blocks"], d["key"], None, False
        return True

    def drop_refs_disk(self, pid):
        f = os.path.join(self.refdir, _name(pid) + ".pt")
        if os.path.exists(f):
            os.remove(f)

    # ---- a window: two tries (12.5)
    def first_ok(self, info, lvl, av):
        return (bool(torch.isfinite(av).all()) and math.isfinite(lvl) and int(info["iters"]) < MAXIT
                and float(info["resid"][-1]) <= self.loop.tol and lvl <= 0.0)

    def try_window(self, src, w0, w1):
        W, av, info = self.solve(src, w0, w1)
        if W is None:
            return None
        M = self.model_coefs(W, av)
        lvl = self.left_db(W, M)
        return W, av, info, M, lvl, self.first_ok(info, lvl, av)

    def solve_window(self, src, w0, w1, use):
        """The window solved; if it has not converged in MAXIT iterations or leaves more than 0 dB, solved again with
        the noise floor NOISE_UP dB higher and its references made again. use(W, av, M, lvl, info) is called while
        the window's set-up is in place (the store reads the posterior's blocks). Returns a record."""
        r = self.try_window(src, w0, w1)
        if r is None:
            return None
        W, av, info, M, lvl, ok = r
        rec = {"it1": int(info["iters"]), "left1": lvl, "second": False, "stored": False, "it": int(info["iters"]), "left": lvl}
        if ok:
            use(W, av, M, lvl, info)
            rec["stored"] = True
            self.release(W)
            return rec
        self.release(W)
        del W, av, M
        keep = (src.E, src.blocks, src.refkey, src.ref_ranges, src.partial, src.pp["log_noise"])
        src.pp["log_noise"] = keep[5] + NOISE_UP * DB
        try:
            src.E, src.blocks, src.partial = None, {}, False
            self.references(src, crop_ok=True, ranges=[(w0, w1)])
            r = self.try_window(src, w0, w1)
            rec["second"] = True
            if r is not None:
                W, av, info, M, lvl, ok = r
                rec["it"], rec["left"] = int(info["iters"]), lvl
                if ok:
                    use(W, av, M, lvl, info)
                    rec["stored"] = True
                self.release(W)
        finally:
            src.E, src.blocks, src.refkey, src.ref_ranges, src.partial, src.pp["log_noise"] = keep
        return rec

    # ---- the left-over of windows, one try (scans and checks)
    def left_of(self, src, wins):
        er = ey = 0.0
        its = []
        for w0, w1 in wins:
            r = self.try_window(src, w0, w1)
            if r is None:
                continue
            W, av, info, M, lvl, ok = r
            Y = W["P"].Y0.to(F64)
            er += float(((Y - M) ** 2).sum()); ey += float((Y ** 2).sum())
            its.append(int(info["iters"]))
            self.nfail1[0] += int(not ok); self.nfail1[1] += 1
            self.release(W)
            del W, av, M, Y
        return 10 * np.log10(er / max(ey, 1e-300)), its

    # ---- O1 / O3: the pitch curve
    def scan(self, pid, center, offsets=SCAN, extend=True, label=""):
        """What the solve leaves over the piece's first two windows at center + each offset (c), the references made
        again at each pitch; at an end the scan goes on in SCAN_STEP up to SCAN_MAX from the search. Returns the best
        offset (the parabola's vertex), the curve, whether it is flat."""
        src = self.source(pid)
        self.set_session(self.rnd.session(pid))
        wins = [(w0, w1) for w0, w1, _ in self.windows(src)[:2]]
        search = float(self.rnd.search.get(pid, 0.0))
        curve = {}
        t_ = time.perf_counter()

        def at(o):
            src.pp["pitch"] = torch.as_tensor(center + o, dtype=F64, device=self.dev)
            self.refs(src, ranges=wins)
            curve[o] = self.left_of(src, wins)
        for o in offsets:
            at(o)
        while extend:
            os_ = sorted(curve)
            b = min(os_, key=lambda o: curve[o][0])
            if b == os_[0] and center + os_[0] - SCAN_STEP - search >= -SCAN_MAX - 1e-9:
                at(os_[0] - SCAN_STEP)
            elif b == os_[-1] and center + os_[-1] + SCAN_STEP - search <= SCAN_MAX + 1e-9:
                at(os_[-1] + SCAN_STEP)
            else:
                break
        os_ = sorted(curve)
        odd = set()
        for i in range(1, len(os_) - 1):              # a point far off both neighbours: solved again, logged (G2)
            o, y = os_[i], curve[os_[i]][0]
            yl, yr = curve[os_[i - 1]][0], curve[os_[i + 1]][0]
            if (y - yl > CURVE_ODD and y - yr > CURVE_ODD) or (yl - y > CURVE_ODD and yr - y > CURVE_ODD):
                old = curve[o]
                at(o)
                self.log(f"   {label}{_short(pid)}: {center + o:+.2f} c stood {old[0]:+.2f} dB ({'/'.join(map(str, old[1]))} it) between "
                         f"{yl:+.2f} and {yr:+.2f}: solved again, {curve[o][0]:+.2f} dB ({'/'.join(map(str, curve[o][1]))} it)")
                self.odd_points.append({"pid": pid, "pitch": center + o, "old": old[0], "new": curve[o][0], "nb": (yl, yr)})
                y = curve[o][0]
                if (y - yl > CURVE_ODD and y - yr > CURVE_ODD) or (yl - y > CURVE_ODD and yr - y > CURVE_ODD):
                    odd.add(o)                         # still off: a failed solve, left out of the vertex (decision, 2026-12-07:
                                                       # O1's AUDIO_12 --1 kept +0.66 dB at +1.02 c and its vertex went to +2.13)
        best = vertex({o: v for o, v in curve.items() if o not in odd})
        vals = [v[0] for o, v in curve.items() if o not in odd]
        flat = max(vals) - min(vals) < FLAT_DB
        self.drop_refs(src)                          # the next use makes the source again at the pitch then taken
        self.log(f"   {label}{_short(pid)}: " + "; ".join(f"{center + o:+.2f} c: {curve[o][0]:+.2f} dB ({'/'.join(map(str, curve[o][1]))} it)"
                                                  for o in sorted(curve)) +
                 f" -> best {center + best:+.2f} c (search {search:+.2f}, so {center + best - search:+.2f} over it){'; FLAT' if flat else ''} "
                 f"({time.perf_counter() - t_:.0f} s)")
        return center + best, {center + o: curve[o][0] for o in curve}, flat

    # ---- O2: a session's path
    def stretches(self, sess, pieces):
        """The fit stretches (pid, first window index) and the check (pid, three windows), from the MIDI (O2)."""
        check = pieces[-1]
        src_c = self.source(check)
        cw = [(w0, w1) for w0, w1, _ in self.windows(src_c)[:STRETCH_W]]
        pool = pieces[:-1] if len(pieces) > 1 else pieces
        cand = []
        for pid in pool:
            src = self.source(pid)
            ws = self.windows(src)
            k0 = 0 if pid != check else int(math.ceil(cw[-1][1] / HOP))
            on = np.asarray(src.notes)[:, 1]
            reg = np.array([st2.reg_of(k) for k in np.asarray(src.notes)[:, 0]])
            for k in range(k0, len(ws) - STRETCH_W + 1):
                a, b = ws[k][0] / SR, ws[k + STRETCH_W - 1][1] / SR
                m = (on >= a) & (on < b)
                cand.append((pid, k, np.bincount(reg[m], minlength=st2.NREG)))
        taken, used = [], {}
        cnt = np.zeros(st2.NREG, int)
        while cand and len(taken) < MAX_STRETCH and (cnt < REG_MIN).any():
            if not taken:
                i = int(np.argmax([c[2].sum() for c in cand]))
            else:
                r = int(np.argmin(cnt))
                i = int(np.argmax([c[2][r] * 1e6 + c[2].sum() for c in cand]))
            pid, k, c = cand.pop(i)
            taken.append((pid, k))
            cnt += c
            cand = [x for x in cand if not (x[0] == pid and abs(x[1] - k) < STRETCH_W)]
        return taken, (check, cw), cnt

    def path_step(self, src, w0, w1, n_total):
        """runs/player/session_checks/path_fit.py's step: the data's gradient at amplitudes solved afresh plus the
        path prior's, the loop's PathStep with one block per register and the late tail."""
        loop, th = self.loop, self.th
        W = self.build(src, w0, w1)
        if W is None:
            return None
        av, info = self.solve_W(W)
        M = self.model_coefs(W, av)
        lf = self.left_db(W, M)
        del M
        if not (math.isfinite(lf) and lf <= 0.0 and int(info["iters"]) < MAXIT):   # a failed solve's gradient is not used
            self.release(W)                                                       # (decision, 2026-12-07: Recital13-15's
            self.path_skipped += 1                                                # epoch 3 stepped on a window at +14 dB)
            return lf, int(info["iters"]), 0.0
        P = W["P"]
        scale = n_total / max(sg.ncoef(P) / 2, 1.0)
        with torch.no_grad():
            X, gd = loop.path_data_grad(W, av)
            loop.path.observe(P, X, scale)
        hh = th.h.detach().clone().requires_grad_(True)
        gpri = torch.autograd.grad(loop.pp.logp(hh), hh)[0].detach()
        step, alpha = loop.path.apply(th, gd * scale + gpri, [(P, X, 1.0)], scale)
        self.path_ver += 1
        del X, gd
        self.release(W)
        return lf, int(info["iters"]), step

    def check_left(self, check):
        pid, cw = check
        src = self.source(pid)
        src.pp["pitch"] = torch.as_tensor(self.pitch_for(pid), dtype=F64, device=self.dev)
        self.refs(src, ranges=cw)
        lf, its = self.left_of(src, cw)
        src.E, src.blocks, src.partial, src.refkey = None, {}, False, None
        return lf, its

    def o2(self, sess, pieces, true_h=None, h_start=None):
        """A session's path (O2): from rung G's, fitted on the fit stretches, checked on the last piece's first 65 s
        after each epoch; the path at the lowest check kept. Returns a record."""
        log = self.log
        t0 = time.perf_counter()
        self.paths.pop(sess, None)
        if h_start is not None:                        # the fit from a given path (G1), not rung G's
            self.paths[sess] = torch.as_tensor(h_start)
        self.set_session(sess)
        for pid in pieces:                             # the session's pieces at the pitch they now take
            if pid in self.srcs:
                self.drop_refs(self.srcs[pid])
        taken, check, cnt = self.stretches(sess, pieces)
        low = [r for r in range(st2.NREG) if cnt[r] < REG_MIN]
        log(f"== O2: the path of {sess}: {len(taken)} fit stretches of 65 s ({', '.join(f'{_short(p)}@{k * HOP / SR:.0f}s' for p, k in taken)}); "
            f"strikes by register {cnt.tolist()}; registers keeping rung G's path: {low or 'none'}; the check: {_short(check[0])} "
            f"[0, {check[1][-1][1] / SR:.0f}) s ==")
        fitw = {}
        for pid, k in taken:
            ws = self.windows(self.source(pid))
            fitw.setdefault(pid, []).extend((w0, w1) for w0, w1, _ in ws[k:k + STRETCH_W])
        n_total = 0.0                                  # the music counted as the fit stretches' own length (M1)
        for p, k in taken:
            ws = self.windows(self.source(p))
            n_total += ws[k + STRETCH_W - 1][1] - ws[k][0]
        before = self.check_left(check)
        rec = {"session": sess, "stretches": taken, "cnt": cnt.tolist(), "low": low, "before": before[0], "epochs": []}
        if true_h is not None:                         # the planted case: the check under the planted path
            self.paths[sess] = torch.as_tensor(true_h)
            self.set_session(sess)
            rec["true"] = self.check_left(check)[0]
            self.paths.pop(sess)
            if h_start is not None:
                self.paths[sess] = torch.as_tensor(h_start)
            self.set_session(sess)
        log(f"   the check before: {before[0]:+.2f} dB ({before[1]} it)" + (f"; under the planted path {rec['true']:+.2f} dB" if true_h is not None else ""))
        self.loop.path = L.PathStep(self.dev, self.loop.pp, eta=0.3)
        h0 = self.th.h.detach().clone()
        best = (before[0], None, 0)
        prev = before[0]
        rng = np.random.default_rng(sum(map(ord, sess)))
        allw = [(pid, w0, w1) for pid, ws in fitw.items() for w0, w1 in ws]
        for ep in range(EPOCHS):
            if (time.perf_counter() - t0) / 60.0 > PATH_MIN:
                log(f"   stopped: {PATH_MIN:.0f} min")
                rec["capped"] = True
                break
            for pid, ws in fitw.items():              # the references made again each epoch
                src = self.source(pid)
                src.E, src.blocks, src.partial = None, {}, False
                self.references(src, crop_ok=True, ranges=ws)
            ls, its, sts = [], [], []
            for j in rng.permutation(len(allw)):
                pid, w0, w1 = allw[j]
                r = self.path_step(self.source(pid), w0, w1, n_total)
                if r is None:
                    continue
                ls.append(r[0]); its.append(r[1]); sts.append(r[2])
                if low:                                # a register with too few strikes keeps rung G's path
                    with torch.no_grad():
                        h = self.th.h.clone()
                        h[:, low] = self.h_rung[:, low].to(h.device)
                        self.th.h = h
            for pid in fitw:
                s_ = self.source(pid)
                s_.E, s_.blocks, s_.partial, s_.refkey = None, {}, False, None
            self.path_ver += 1
            chk = self.check_left(check)
            dh = float(torch.linalg.norm(self.th.h - h0) / torch.linalg.norm(h0))
            rec["epochs"].append({"left_fit": float(np.mean(ls)) if ls else None, "check": chk[0], "it": [min(its or [0]), max(its or [0])], "dh": dh})
            log(f"   epoch {ep + 1}: the fit windows left before their updates {np.mean(ls):+.2f} dB ({min(ls):+.2f} to {max(ls):+.2f}); iterations "
                f"{min(its)}-{max(its)}; steps left out (failed solves) so far {self.path_skipped}; the path's change a step {np.mean(sts):.4f}, from rung G's {dh:.3f}; the check {chk[0]:+.2f} dB "
                f"({chk[1]} it); {time.perf_counter() - t0:.0f} s")
            if chk[0] < best[0]:
                best = (chk[0], self.th.h.detach().cpu().clone(), ep + 1)
            if ep == 0 and chk[0] >= before[0]:
                log(f"   the first epoch did not lower the check: {'the start' if h_start is not None else 'rung G'}'s path kept")
                break
            if prev - chk[0] < PATH_DROP:
                log(f"   stopped: the check fell {prev - chk[0]:+.2f} dB, under {PATH_DROP} dB")
                break
            prev = chk[0]
        if best[1] is not None:
            self.paths[sess] = best[1]
        elif h_start is not None:
            self.paths[sess] = torch.as_tensor(h_start)
        else:
            self.paths.pop(sess, None)
        self.set_session(sess)
        rec.update({"after": best[0], "kept_epoch": best[2], "moved": best[1] is not None or h_start is not None, "min": (time.perf_counter() - t0) / 60.0,
                    "carries": best[0] <= CARRY_DB})
        log(f"   {sess}: the check {before[0]:+.2f} -> {best[0]:+.2f} dB (the path of epoch {best[2]}{(', the start' if h_start is not None else ', rung G') if best[1] is None else ''}); "
            f"{'carries' if rec['carries'] else 'DOES NOT CARRY (above ' + str(CARRY_DB) + ' dB): reported apart'} ({rec['min']:.1f} min)")
        return rec

    # ---- a piece through the pass (12.5)
    def piece_pass(self, pid, d, tag, stale=None, keep_refs=False, refs_from_disk=False):
        """The piece solved window by window and stored. stale: a window start whose first try gets references made
        0.75 c off under the right key (the build's test). keep_refs: the references saved to disk for a later use."""
        log = self.log
        src = self.source(pid)
        self.set_session(self.rnd.session(pid))
        src.pp["pitch"] = torch.as_tensor(self.pitch_for(pid), dtype=F64, device=self.dev)
        t0 = time.perf_counter()
        t_ref = 0.0
        if refs_from_disk and self.load_refs(src):
            t_ref = self.blocks_again(src)
        else:
            t_ref = self.refs(src)
        rec = PieceRec(src)
        rec.d["win2"] = []
        wins = self.windows(src)
        n2 = nlost = 0
        for w0, w1, last in wins:
            t_ = time.perf_counter()
            good = None
            if stale is not None and w0 == stale:
                good = (src.E, src.blocks, src.refkey, src.ref_ranges, src.partial)
                k_ = src.refkey
                src.pp["pitch"] = src.pp["pitch"] + 0.75
                src.E, src.blocks, src.partial = None, {}, False
                self.references(src, crop_ok=True, ranges=[(w0, w1)])
                src.pp["pitch"] = src.pp["pitch"] - 0.75
                src.refkey = k_                                  # the wrong references under the right key
            box = {}

            def use(W, av, M, lvl, info):
                box["kept"] = rec.add_window(self, W, av, M, w0, w1, last, info, lvl, time.perf_counter() - t_, 0)
            r = self.solve_window(src, w0, w1, use)
            if good is not None:
                src.E, src.blocks, src.refkey, src.ref_ranges, src.partial = good
            if r is None:
                continue
            r.update({"w0": w0, "w1": w1, "stale": good is not None})
            rec.d["win2"].append(r)
            n2 += r["second"]; nlost += not r["stored"]
            self.run2 = (self.run2 + 1) if r["second"] else 0
            log(f"      {tag} {_short(pid)} [{w0 / SR:6.1f}, {w1 / SR:6.1f}) s: {r['it1']} it, left {r['left1']:+.2f} dB"
                + (f"; SECOND TRY {r['it']} it, left {r['left']:+.2f} dB" if r["second"] else "")
                + ("" if r["stored"] else "; NOT STORED") + (" (references 0.75 c off)" if good is not None else "")
                + f"; {box.get('kept', 0)} strikes kept; {time.perf_counter() - t_:.1f} s")
            if self.run2 >= 20:
                raise RuntimeError("20 windows in a row on the second try")
        share_lost = nlost / max(len(rec.d["win2"]), 1)
        left = [w["left"] for w in rec.d["win2"] if w["stored"]]
        out = {"pid": pid, "n": len(rec.d["win2"]), "second": n2, "lost": nlost, "left_med": float(np.median(left)) if left else None,
               "sec": time.perf_counter() - t0, "ref_sec": t_ref, "pitch": float(src.pp["pitch"])}
        if share_lost > 0.05:
            log(f"   {_short(pid)}: {nlost} of {out['n']} windows not stored: the piece left out of the store")
            out["left_out"] = True
        else:
            rec.save(d, {"pitch": float(src.pp["pitch"]), "log_noise": src.pp["log_noise"].cpu().numpy(), "tag": tag,
                         "session": self.rnd.session(pid), "path_ver": self.cur, "kappa": self.kappa_tag, "ring_held": True})
        if keep_refs:
            self.save_refs(src)
        log(f"   {tag} {_short(pid)} ({src.T / SR / 60:.1f} min, {self.rnd.session(pid)}, pitch {out['pitch']:+.2f} c): {out['n']} windows, "
            f"{n2} on the second try, {nlost} not stored; left median {out['left_med'] if out['left_med'] is not None else float('nan'):+.2f} dB; "
            f"{out['sec']:.0f} s (references {t_ref:.0f} s)")
        self.drop_refs(src)
        return out

    def with_kappa(self, k):
        with torch.no_grad():
            self.th.log_kappa = torch.full_like(self.kappa_fit, k) if k is not None else self.kappa_fit.clone()
        self.kappa_tag = "fit" if k is None else f"{k:+.1f}"


def vertex(curve):
    """The best offset: the vertex of the parabola through the lowest point and its two neighbours (equal steps or
    not), kept between them; at an end, the end."""
    os_ = sorted(curve)
    y = [curve[o][0] for o in os_]
    i = int(np.argmin(y))
    if i == 0 or i == len(os_) - 1:
        return os_[i]
    x0, x1, x2 = os_[i - 1], os_[i], os_[i + 1]
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    B = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
    if A <= 0:
        return x1
    return float(np.clip(-B / (2 * A), x0, x2))


def _name(pid):
    return pid.replace("MIDI-Unprocessed_", "")


def _short(pid):
    return pid.replace("MIDI-Unprocessed_", "")[-26:]


# ================================================================ the stages

class Stages:
    def __init__(self, a, dev, log, rnd=None):
        self.a, self.dev, self.log = a, dev, log
        self.n = R1(a.out, dev, log, rnd)
        self.rnd = self.n.rnd
        self.state_f = os.path.join(a.out, "state.pt")
        self.S = torch.load(self.state_f, weights_only=False) if os.path.exists(self.state_f) else {
            "offset": None, "sess_off": {}, "pitch": {}, "paths": {}, "o2": {}, "o1": {}, "o3": {}, "done": {}, "apart": [],
            "shifts": {}, "batches": []}
        n = self.n
        n.offset, n.sess_off, n.pitch = self.S["offset"], dict(self.S["sess_off"]), dict(self.S["pitch"])
        for s, f in self.S["paths"].items():
            n.paths[s] = torch.as_tensor(np.load(f))
        n.run2 = 0
        n.nfail1 = list(self.S.get("nfail1", [0, 0]))
        n.odd_points = list(self.S.get("odd_points", []))
        self.apply_shifts()

    def save(self):
        os.makedirs(os.path.join(self.a.out, "paths"), exist_ok=True)
        for s, h in self.n.paths.items():
            f = os.path.join(self.a.out, "paths", f"{s}.npy")
            np.save(f, h.cpu().numpy())
            self.S["paths"][s] = f
        self.S.update({"offset": self.n.offset, "sess_off": self.n.sess_off, "pitch": self.n.pitch, "nfail1": list(self.n.nfail1),
                       "odd_points": list(self.n.odd_points)})
        torch.save(self.S, self.state_f + ".tmp")
        os.replace(self.state_f + ".tmp", self.state_f)

    def apply_shifts(self):
        th = self.n.th
        with torch.no_grad():
            for side, (keys, d) in self.S["shifts"].items():
                if d is not None:
                    for k in keys:
                        th.tune[th.kidx[k]] += d

    # ---- O1
    def o1(self, pids):
        n, log = self.n, self.log
        log(f"== O1: the round's pitch offset, {len(pids)} pieces, {len(SCAN)} pitches each ==")
        res = {}
        for pid in pids:
            s = float(self.rnd.search.get(pid, 0.0))
            best, curve, flat = n.scan(pid, s, label="O1 ")
            res[pid] = {"best": best, "search": s, "curve": curve, "flat": flat}
        flat_n = sum(r["flat"] for r in res.values())
        if flat_n > len(res) / 2:
            off = PITCH_FLAT
            log(f"   most curves vary by under {FLAT_DB} dB: the pitch is not set by them; the search plus {PITCH_FLAT} c (rung G's four)")
        else:
            off = float(np.median([r["best"] - r["search"] for r in res.values() if not r["flat"]]))
        n.offset = off
        self.S["o1"] = res
        # a session whose O1 pieces stand apart takes their offset until O3 reads it again (decision: O2 then fits its
        # path near its own pitch; the planted sessions stand 2 c apart, real ones 0.29-0.64 c)
        by = {}
        for p, r in res.items():
            if not r["flat"]:
                by.setdefault(self.rnd.session(p), []).append(r["best"] - r["search"])
        for sess, v in by.items():
            if abs(float(np.median(v)) - off) > O3_TOL:
                n.sess_off[sess] = float(np.median(v))
                log(f"   {sess}: its O1 pieces stand at {np.median(v):+.2f} c, apart from the round's offset: its own until O3")
        log(f"   the round's offset: {off:+.2f} c over the search (each piece's best less its search: " +
            ", ".join(f"{_short(p)} {r['best'] - r['search']:+.2f}" for p, r in res.items()) + ")")
        self.save()
        return res

    # ---- O3
    def o3(self, sess):
        n, log = self.n, self.log
        pid = self.rnd.train_of(sess)[0]
        s = float(self.rnd.search.get(pid, 0.0))
        if not self.S["o2"][sess]["moved"] and pid in self.S["o1"]:
            r = self.S["o1"][pid]                      # the same piece under the same path: O1's curve stands
            best, curve, flat = r["best"], r["curve"], r["flat"]
            log(f"   O3 {sess}: its path did not move; O1's curve of {_short(pid)} stands")
        else:
            best, curve, flat = n.scan(pid, s, label=f"O3 {sess}: ")
        own = best - s
        apart = (not flat) and abs(own - n.offset) > O3_TOL
        if not flat:                                   # the session's pitch is O3's reading; O1 gave only the start (G2)
            n.sess_off[sess] = own
        else:
            n.sess_off.pop(sess, None)
        self.S["o3"][sess] = {"pid": pid, "best": best, "own": own, "apart": apart, "curve": curve}
        log(f"   O3 {sess}: its best {own:+.2f} c over the search against the round's {n.offset:+.2f}: "
            f"{'flat: the round offset' if flat else 'its own offset' + (', apart from the round: each of its pieces scanned over three pitches as it is reached' if apart else '')}")
        self.save()
        return apart

    def piece_pitch(self, pid):
        """A piece of a session that stands apart: scanned over three pitches around the session's offset."""
        n = self.n
        sess = self.rnd.session(pid)
        o3 = self.S["o3"].get(sess)
        if pid in n.pitch or sess not in n.sess_off or not (o3 or {}).get("apart", True):
            return
        if o3 is not None and o3["pid"] == pid:          # the piece O3 scanned under this path: its curve stands
            n.pitch[pid] = o3["best"]
            self.save()
            return
        c = float(self.rnd.search.get(pid, 0.0)) + n.sess_off[sess]
        best, curve, flat = n.scan(pid, c, offsets=(-SCAN_STEP, 0.0, SCAN_STEP), extend=False, label="O3 piece ")
        n.pitch[pid] = c if flat else best
        self.save()

    def session_path(self, sess, true_h=None):
        if sess in self.S["o2"]:
            return self.S["o2"][sess]
        pcs = self.rnd.train_of(sess)
        rec = self.n.o2(sess, pcs, true_h=true_h)
        self.S["o2"][sess] = rec
        if not rec["carries"]:
            self.S["apart"].append(sess)
        self.save()
        self.o3(sess)
        return rec

    # ---- the stages
    def stage1(self):
        """In parts of about half an hour, the log read between (G2, the owner: "maybe we do it in batches and check
        what's going on before investing to many gpu hours"): --part o1, then --part <session> for each of
        HELD_SESSIONS (its O2 and O3), then --part read; no --part runs them all."""
        log, n = self.log, self.n
        part = getattr(self.a, "part", None)
        t0 = time.perf_counter()
        if part in (None, "o1") and self.S["offset"] is None:
            pids = [p for s in O1_SESSIONS for p in self.rnd.train_of(s)[:2]]
            self.o1(pids)
        if part == "o1":
            return
        if part is not None and part != "read":
            if self.S["offset"] is None:
                raise RuntimeError("O1 first: --part o1")
            self.session_path(part)
            log(f"== stage 1, {part} done ({(time.perf_counter() - t0) / 60:.1f} min); solves failing the first try's test so far "
                f"{n.nfail1[0]} of {n.nfail1[1]}; curve points solved again so far {len(n.odd_points)} ==")
            return
        for sess in HELD_SESSIONS:
            self.session_path(sess)
        bad = [s for s in HELD_SESSIONS if not self.S["o2"][s]["carries"]]
        share2 = n.nfail1[0] / max(n.nfail1[1], 1)
        go = len(bad) <= 1 and share2 < 0.02
        log(f"== stage 1's reading ({(time.perf_counter() - t0) / 60:.1f} min): the checks " +
            "; ".join(f"{s} {self.S['o2'][s]['before']:+.2f} -> {self.S['o2'][s]['after']:+.2f} dB" for s in HELD_SESSIONS) +
            f"; solves failing the first try's test {n.nfail1[0]} of {n.nfail1[1]} ({100 * share2:.1f} %); sessions that do not carry: {bad or 'none'}. "
            f"Rule (no more than one session above {CARRY_DB} dB, under 2 % on the second try): {'GO ON' if go else 'STOP'} ==")
        self.S["stage1"] = {"go": go, "bad": bad, "share2": share2}
        self.save()

    def three_b_music(self):
        out = []
        for sess in HELD_SESSIONS:
            tot = 0.0
            for p in self.rnd.train_of(sess):
                if tot >= SEC_MIN_3B:
                    break
                out.append(p)
                tot += self.rnd.dur[p] / 60.0
        return out

    def stage2(self):
        log, n = self.log, self.n
        t0 = time.perf_counter()
        D = self.S["done"]
        log("== stage 2: the held-out pieces, step 3b's music under both kappas, the never-played keys ==")
        for pid in self.rnd.held:
            if pid not in D.setdefault("held", {}):
                self.piece_pitch(pid)
                D["held"][pid] = n.piece_pass(pid, os.path.join(self.a.out, "store_held"), "held")
                self.save()
        music = self.three_b_music()
        log(f"   step 3b's music: {len(music)} pieces, {sum(self.rnd.dur[p] for p in music) / 60:.0f} min: " + ", ".join(_short(p) for p in music))
        for pid in music:
            if pid not in D.setdefault("pass", {}):
                self.piece_pitch(pid)
                D["pass"][pid] = n.piece_pass(pid, os.path.join(self.a.out, "store"), "pass", keep_refs=True)
                self.save()
        n.with_kappa(K51)
        for pid in music:
            if pid not in D.setdefault("k51", {}):
                D["k51"][pid] = n.piece_pass(pid, os.path.join(self.a.out, "store_k51"), "3b", refs_from_disk=True)
                n.drop_refs_disk(pid)
                self.save()
        n.with_kappa(None)
        if "shifts_done" not in self.S:
            self.never_played()
        log(f"== stage 2's GPU part done ({(time.perf_counter() - t0) / 60:.1f} min); the tables, starts, players and the small blind set next, on the CPU ==")

    def never_played(self):
        """N6 as section 4 has it, on windows of the four sessions with held-out pieces under their own paths; a side
        keeps its shift only on a fall of SHIFT_DB or more at its partials (M6)."""
        n, log, th, dev = self.n, self.log, self.n.th, self.dev
        cnt = np.zeros(109, int)
        for pid in L.MAESTRO_TRAIN:
            z, _ = L.load_maestro(pid)
            for k in z["notes"][:, 0].astype(int):
                cnt[k] += 1
        never = [k for k in range(21, 109) if cnt[k] == 0]
        night = torch.load("runs/player/night1/state.pt", weights_only=False)["shifts"]     # the candidates read in night 1's opening
        idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
        pool = [p for s in HELD_SESSIONS for p in self.rnd.train_of(s)]
        for side, (keys, d0) in night.items():
            d = d0
            if d is None:
                import re as _re
                for ln in open("runs/player/night1/log.txt", encoding="utf-8"):
                    m_ = _re.search(rf"{side} side.*the side's candidate ([+-][\d.]+) c", ln)
                    if m_:
                        d = float(m_.group(1))
            if d is None:
                self.S["shifts"][side] = (keys, None)
                continue
            cand = []
            for pid in pool:
                nt = np.load("data/maestro24k/" + idx[pid]["midi"])["notes"]
                on = nt[:, 1]
                ks = np.isin(nt[:, 0].astype(int), keys)
                w0 = 0.0
                while w0 < self.rnd.dur[pid] - 1:
                    c_ = int(np.sum(ks & (on >= w0) & (on < w0 + 25)))
                    if c_:
                        cand.append((c_, pid, w0))
                    w0 += 20.0
            cand.sort(key=lambda t: -t[0])
            wins = cand[:6]
            tot = {}
            for lab, dd in (("without", 0.0), ("with", d)):
                with torch.no_grad():
                    for k in keys:
                        th.tune[th.kidx[k]] += dd
                e = [0.0, 0.0]
                for c_, pid, ws in wins:
                    src = n.source(pid)
                    n.set_session(self.rnd.session(pid))
                    w0 = int(ws * SR) // NM * NM
                    w1 = min(w0 + SEG, src.T)
                    n.refs(src, ranges=[(w0, w1)])
                    W, av, info = n.solve(src, w0, w1)
                    if W is None:
                        continue
                    M = n.model_coefs(W, av)
                    msk = np.zeros(NM, bool)
                    for k in keys:
                        lam = W["P"].st.lam[k].detach().cpu().numpy() if k in W["P"].st.lam else np.zeros(0)
                        for f_ in np.abs(lam.imag) * SR / (2 * np.pi):
                            b = int(f_ / (SR / (2 * NM)))
                            if b < NM:
                                msk[max(b - 2, 0):b + 3] = True
                    mt = torch.as_tensor(msk, device=dev)
                    Y = W["P"].Y0.to(F64)
                    e[0] += float(((Y - M)[..., mt] ** 2).sum()); e[1] += float((Y[..., mt] ** 2).sum())
                    n.release(W)
                    src.E, src.blocks, src.refkey = None, {}, None
                with torch.no_grad():
                    for k in keys:
                        th.tune[th.kidx[k]] -= dd
                tot[lab] = 10 * np.log10(e[0] / max(e[1], 1e-300))
            keep = tot["without"] - tot["with"] >= SHIFT_DB
            log(f"   never-played keys, {side} side ({keys}): what the solve leaves at the side's partials on its six windows "
                f"{tot['without']:+.2f} dB without, {tot['with']:+.2f} dB with {d:+.2f} c: {'kept' if keep else 'not kept'} (a fall of {SHIFT_DB} dB needed)")
            self.S["shifts"][side] = (keys, d if keep else None)
        for src in list(n.srcs.values()):
            n.drop_refs(src)
        self.S["shifts_done"] = True
        self.apply_shifts()
        self.save()

    def stage3(self):
        """One batch of about BATCH_MIN of music in night 1's order; a session's path fitted as its first piece comes
        up; then it stops (the tables and the readings on the CPU; the next batch by 12.9's rules)."""
        log, n = self.log, self.n
        t0 = time.perf_counter()
        D = self.S["done"]
        skip = set(D.get("pass", {})) | set(self.three_b_music())
        todo = [p for p in self.rnd.order if p not in skip and p not in D.setdefault("stage3", {})]
        todo = [p for p in todo if self.rnd.session(p) not in self.S["apart"]] + [p for p in todo if self.rnd.session(p) in self.S["apart"]]
        tot = 0.0
        bi = len(self.S["batches"]) + 1
        log(f"== stage 3, batch {bi}: up to {self.a.batch_min:.0f} min of music; {len(todo)} pieces to go ==")
        run_lost = 0
        for pid in todo:
            if tot >= self.a.batch_min:
                break
            sess = self.rnd.session(pid)
            if sess not in self.S["o2"]:
                self.session_path(sess)
                if len(self.S["apart"]) >= 3:
                    log(f"   three sessions do not carry ({self.S['apart']}): the run stops")
                    break
                if sess in self.S["apart"]:
                    continue
            self.piece_pitch(pid)
            r = n.piece_pass(pid, os.path.join(self.a.out, "store"), "pass")
            D["stage3"][pid] = r
            tot += self.rnd.dur[pid] / 60.0
            run_lost = run_lost + 1 if r.get("left_out") else 0
            self.save()
            if run_lost >= 3:
                log("   three pieces in a row left out: the run stops")
                break
        self.S["batches"].append({"pieces": [p for p in D["stage3"] if p not in sum((b["pieces"] for b in self.S["batches"]), [])], "min": tot})
        self.save()
        by = {}
        for p, r in D["stage3"].items():
            if r.get("left_med") is not None:
                by.setdefault(self.rnd.session(p), []).append(r["left_med"])
        log(f"== batch {bi} done ({(time.perf_counter() - t0) / 60:.1f} min, {tot:.0f} min of music); what the solve leaves by session, "
            f"the median of the pieces' medians: " + "; ".join(f"{s} {np.median(v):+.2f} dB ({len(v)})" for s, v in sorted(by.items())) + " ==")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default="runs/player/round1")
    ap.add_argument("--batch_min", type=float, default=120.0)
    ap.add_argument("--part", default=None, help="stage1 in parts: o1, a session's name, read")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(a.out, "log.txt"))
    log(f"== round 1, {a.cmd} ({time.strftime('%Y-%m-%d %H:%M')}): rung G's fit, kappa as fitted, rows out, the ring out; out {a.out} ==")
    st = Stages(a, dev, log)
    {"stage1": st.stage1, "stage2": st.stage2, "stage3": st.stage3}[a.cmd]()


if __name__ == "__main__":
    main()

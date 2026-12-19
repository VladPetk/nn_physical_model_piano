"""Step 5 of the loss redesign: MAESTRO's music in one channel, one session (the brief: scratch/redesign/brief_mm.txt; the model's new parts: pianonn/spec_maestro.py). runs/spec_music2/<run>/.

    python scripts/spec_maestro.py check run=mm_check     # the room in the step against the tail over every cell; the render against the expected levels
    python scripts/spec_maestro.py train run=mm1 ..       # the training (cmd_train)

The session: Recital17-19 of 2018 (recorded files 17, 18, 19), (L + R) / 2; held out: 17--3 and 18--2 (judging, listening), 19--3 (the stall)."""
import gc
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_music2 as P  # noqa: E402
from spec_music2 import C, J, M  # noqa: E402
from pianonn import spec_eval as ev, spec_gen as sg, spec_maestro as sh, spec_music2 as m2  # noqa: E402

SR, OUT, ROOT, NOTES = sg.SR, "runs/spec_music2/", "data/maestro24k/", "d_r7_modes"
DATA = OUT + "mm_data/"                                                                    # the session's floors and the windows' heads (their MIDI read, once)
BASE = "MIDI-Unprocessed_Recital17-19_MID--AUDIO_%d_R1_2018_wav--%d"
FILES = (17, 18, 19)
PIECES = [(17, 1), (17, 2), (17, 3), (17, 4), (18, 1), (18, 2), (18, 3), (19, 1), (19, 2), (19, 3), (19, 4), (19, 5), (19, 6)]
JUDGE, STALL = ((17, 3), (18, 2)), ((19, 3),)
FIRST = 1.0                                                                                # s of a piece left out of the cost
LONG, AFTER = 12.0, 2.0                                                                    # s: a split window's later part starts from the strikes struck at most LONG before it and damped at most AFTER before
SEAM = 1.5                                                                                 # s past a window's part from which strikes are still taken (the filters reach that far)
pid = lambda q: BASE % q
file_of = lambda p: FILES.index(int(p.split("AUDIO_")[1][:2]))


def duration(p):
    return sf.info(ROOT + f"audio/{p}.flac").duration


def grid_windows(qs, least=5.0):
    """[(piece, t0, from, to)] fixed windows of 30 s over the pieces, the cost on [from, to) s of each; what is left at a piece's end, if over `least` s, by a window that ends there."""
    o = []
    for q in qs:
        p, D = pid(q), duration(pid(q)) - 0.05
        n = int(D // M.DUR)
        o += [(p, float(M.DUR * i), FIRST if i == 0 else 0.0, float(M.DUR)) for i in range(n)]
        left = D - n * M.DUR
        if left > least:
            t0 = math.floor((D - M.DUR) * 100) / 100
            o.append((p, t0, n * M.DUR - t0, float(M.DUR)))
    return o


def sides(w):
    """A window that does not fit the card as two: each 15 s of the cost (the same grid), the second starting 15 s later if the piece goes on that far."""
    p, t0, a, b = w
    c = 0.5 * (a + b)
    return [(p, t0, a, c), (p, t0, c, b)]


TWO = False                      # (2026-12-18, brief_mm4.txt; switches(): two=1) the recording read in both channels: a cell's level the mean of the two channels' powers, the floor read on the same; False: (L + R) / 2


def channels(y):
    """A read's [n, 2] as the training takes it: (L + R) / 2, or with TWO both channels."""
    return y if TWO else y.mean(1)


def pauses(wait=2.5, least=1.0):
    """{file: [stretches]} of one channel ((L + R) / 2; TWO: [n, 2] both) where nothing has sounded for `wait` s (after the last damper), the pieces' starts left out."""
    f = DATA + ("pauses2.pkl" if TWO else "pauses.pkl")
    if not os.path.exists(f):
        from pianonn.spec_damper import SR as _  # noqa: F401
        o = {i: [] for i in range(len(FILES))}
        for q in PIECES:
            p = pid(q)
            z = np.load(ROOT + f"midi/{p}.npz")
            N = z["notes"][np.argsort(z["notes"][:, 1])]
            t, v, land = z["sustain_t"], z["sustain_v"], N[:, 2].copy()
            lift = t[v < 64]
            down = v[np.maximum(np.searchsorted(t, N[:, 2], side="right") - 1, 0)] >= 64
            j = np.searchsorted(lift, N[:, 2], side="right")
            land[down] = np.where(j < len(lift), lift[np.minimum(j, len(lift) - 1)], 1e9)[down]
            land[N[:, 0] >= 89] += 3.0                                                     # no damper: they ring on
            end = np.maximum.accumulate(land)
            for i in range(len(N) - 1):
                a, b = end[i] + wait, N[i + 1, 1] - 0.05
                if b - a >= least:
                    o[file_of(p)].append(channels(sf.read(ROOT + f"audio/{p}.flac", start=int(a * SR), stop=int(b * SR), dtype="float64", always_2d=True)[0]))
        os.makedirs(DATA, exist_ok=True)
        pickle.dump(o, open(f, "wb"))
    return pickle.load(open(f, "rb"))


def piece_pauses(wait=2.5, least=1.0):
    """{piece (file, number): [stretches]}: pauses() kept by piece (the same stretches)."""
    f = DATA + ("pauses_piece2.pkl" if TWO else "pauses_piece.pkl")
    if not os.path.exists(f):
        o = {}
        for q in PIECES:
            p = pid(q)
            z = np.load(ROOT + f"midi/{p}.npz")
            N = z["notes"][np.argsort(z["notes"][:, 1])]
            t, v, land = z["sustain_t"], z["sustain_v"], N[:, 2].copy()
            lift = t[v < 64]
            down = v[np.maximum(np.searchsorted(t, N[:, 2], side="right") - 1, 0)] >= 64
            j = np.searchsorted(lift, N[:, 2], side="right")
            land[down] = np.where(j < len(lift), lift[np.minimum(j, len(lift) - 1)], 1e9)[down]
            land[N[:, 0] >= 89] += 3.0
            end = np.maximum.accumulate(land)
            o[q] = []
            for i in range(len(N) - 1):
                a, b = end[i] + wait, N[i + 1, 1] - 0.05
                if b - a >= least:
                    o[q].append(channels(sf.read(ROOT + f"audio/{p}.flac", start=int(a * SR), stop=int(b * SR), dtype="float64", always_2d=True)[0]))
        pickle.dump(o, open(f, "wb"))
    return pickle.load(open(f, "rb"))


LATE_HOLD = 0.0                  # brief_room.txt 3 (switches(): late_hold=)
FLOOR_PIECE = False              # (2026-12-17, brief_faults F3, the designer's yes) the floor under 125 Hz from each piece's own pauses (above 177 Hz the file's, between them a blend); False: the file's, as mm1
FP_LO, FP_HI, FP_LEAST = 125.0, 177.0, 4.0                                                 # Hz, Hz, s of pauses a piece needs (else the file's)


_LINES = {}


def floor_lines(two):
    """[[Hz of every line] a file] of the floors as read with TWO = two."""
    if two not in _LINES:
        was = TWO
        globals()["TWO"] = two
        try:
            _LINES[two] = [[h for h, _ in sh.FloorRead(q).lines] for _, q in sorted(pauses().items())]
        finally:
            globals()["TWO"] = was
    return _LINES[two]


def other_reading(z):
    """A save made with the recording read otherwise than now (a save from before TWO reads (L + R) / 2): its h.ln (and its centre h0["ln"]), one number a floor line, moved onto this reading's
    lines by frequency: a line within 2 Hz of one of the save's takes that one's, the others their centre 0 (2026-12-18, brief_mm4.txt 2: the mean power's floor has other lines). Else z as it is."""
    if bool(z.get("two", False)) == TWO:
        return z
    old, new = floor_lines(bool(z.get("two", False))), floor_lines(TWO)
    z = dict(z, t=dict(z["t"]), h0=dict(z["h0"]))
    for name, d in (("t", "h.ln"), ("h0", "ln")):
        v = z[name][d]
        o = torch.zeros(len(new), max(len(q) for q in new), dtype=v.dtype)
        for f, (a, b) in enumerate(zip(old, new)):
            for j, h in enumerate(b):
                i = int(np.argmin(np.abs(np.array(a) - h))) if a else -1
                if i >= 0 and abs(a[i] - h) <= 2.0:
                    o[f, j] = v[f, i]
        z[name][d] = o
    z["moved_ln"] = True
    return z


def levels2(cells, y):
    """[ntot] the mean over the channels of each channel's cell levels; y [T, channels]."""
    return sum(cells.levels(y[:, c]) for c in range(y.shape[1])) / y.shape[1]


class Session:
    """The windows as songs, made from the MIDI (with the pedal's and the note-offs' delays and the pedal's shift as found), the notes' offsets off {window: [strikes] s} and the velocity mapping."""

    def __init__(self, dev, notes=NOTES):
        self.dev = dev
        P.NOTES = notes
        self.nums, self.st = P.setup(notes, dev)
        self.cells = P.Cells(dev)
        self.gr = self.cells.gr
        self.floors = [sh.FloorRead(q) for _, q in sorted(pauses().items())]
        self.like, self._w, self.heads, self.A = {}, {}, {}, {}
        self.off, self.law, self.pedal = {}, np.array([1.6e-3, -0.083e-3, -0.048e-3]), (0.0, 0.0, 0.0)      # read C's law of the onsets (scratch/maestro_reads/c.txt); pedal: delay s, shift, note-off delay s
        self.law_f = np.zeros(len(FILES))                                                  # an offset a file on the law
        f = DATA + f"coh_{notes}.pkl"                                                      # the room's tables of the notes' beats (scratch/maestro_reads/mkcoh.py); without the file each is made when first asked for
        if os.path.exists(f) and not sh._COH:
            sh._COH.update({k: torch.as_tensor(v) for k, v in pickle.load(open(f, "rb")).items()})
        self.vel = None                                                                    # the mapping the notes are made at (m.mapped, no gradient)

    def weights(self, span):
        """(weights, patches) of the cost on [from, to) s of a window."""
        a, b = span
        if span not in self._w:
            while len(self._w) > 2:                                                        # each 0.1 GB on the card: the last few spans only
                self._w.pop(next(iter(self._w)))
            t = torch.as_tensor(self.gr.t, device=self.dev)
            pt = m2.Patches(self.gr, self.cells.w)
            mid = pt.pool(t) / pt.W.clamp(min=1e-30)                                       # by whole patches, so that the two sides of a split share none
            w = self.cells.w * ((mid >= a) & (mid < b))[pt.of]
            self._w[span] = (w, m2.Patches(self.gr, w))
        return self._w[span]

    def piece_floor(self, q):
        """The file's FloorRead with its smooth part under FP_LO from piece q's own pauses (None: too few)."""
        if not hasattr(self, "_pf"):
            self._pf = {}
        if q not in self._pf:
            ys = piece_pauses().get(q, [])
            if sum(len(y) for y in ys) / SR < FP_LEAST or not any(len(y) >= 24000 for y in ys):
                self._pf[q] = None
            else:
                import copy
                Rf, Rp = self.floors[file_of(pid(q))], sh.FloorRead(ys)
                w = np.clip((np.log2(np.maximum(Rf.f, 1e-3)) - math.log2(FP_LO)) / (math.log2(FP_HI) - math.log2(FP_LO)), 0, 1)
                R = copy.copy(Rf)
                R.S = np.exp((1 - w) * np.log(np.maximum(Rp.S, 1e-300)) + w * np.log(np.maximum(Rf.S, 1e-300)))
                self._pf[q] = R
        return self._pf[q]

    def shared(self, f, q=None):
        """What the windows of file f (FLOOR_PIECE: and of piece q) share."""
        R = self.piece_floor(q) if FLOOR_PIECE and q is not None else None
        key = f if R is None else (f, q)
        if key not in self.like:
            fl = (self.floors[f] if R is None else R).level(self.gr)
            cells = np.repeat(fl, self.gr.ncell)
            self.like[key] = dict(evl=m2.WindowEvaluator(self.gr, cells, N=12, fused=3), noise=m2.NoiseOp(self.gr, fl), fl0=torch.as_tensor(fl, dtype=torch.float64, device=self.dev),
                                  resp=torch.as_tensor(sh.tone_response(self.gr, [ln[0] for ln in self.floors[f].lines]), dtype=torch.float64, device=self.dev), w=self.weights, read=R)
        return self.like[key]

    def midi(self):
        """The folder of the session's MIDI with the pedal's and the note-offs' numbers in it."""
        d, shift, off = self.pedal
        if not any(self.pedal):
            return ROOT
        tag = DATA + f"midi_{1e3 * d:+.0f}_{shift:+.0f}_{1e3 * off:+.0f}/"
        if not os.path.exists(tag + "done"):
            os.makedirs(tag + "midi", exist_ok=True)
            for q in PIECES:
                z = dict(np.load(ROOT + f"midi/{pid(q)}.npz"))
                z["notes"], v = z["notes"].copy(), z["sustain_v"].astype(float)
                N = z["notes"]
                N[:, 2] = np.maximum(N[:, 2] + off, N[:, 1] + 0.01)
                for k in np.unique(N[:, 0]):                                               # a note ends before its key's next press
                    i = np.nonzero(N[:, 0] == k)[0]
                    i = i[np.argsort(N[i, 1])]
                    N[i[:-1], 2] = np.maximum(np.minimum(N[i[:-1], 2], N[i[1:], 1] - 0.002), N[i[:-1], 1] + 0.005)
                z["sustain_t"] = np.maximum(z["sustain_t"] + d, 0.0)
                z["sustain_v"] = np.where((v > 0) & (v < 127), np.clip(v + shift, 0, 127), v)
                np.savez(tag + f"midi/{pid(q)}.npz", **z)
            open(tag + "done", "w").close()
        return tag

    def head(self, p, t0):
        k = (p, t0, self.pedal)
        if k not in self.heads:
            M.M1 = self.midi()
            P.HEADS.clear()
            self.heads[k] = P._head(self.st, p, t0, M.DUR * SR, J.BACK)
        return self.heads[k]

    def keep_heads(self, f=None):
        f = f or DATA + "heads.pkl"
        if os.path.exists(f):
            for k, v in pickle.load(open(f, "rb")).items():
                self.heads.setdefault(k, v)
        pickle.dump(self.heads, open(f + ".new", "wb"))
        os.replace(f + ".new", f)

    def expected(self, f, key, vel):
        return self.law[0] + self.law_f[f] + self.law[1] * (np.asarray(key) - 60.0) + self.law[2] * (np.asarray(vel) - 64.0)

    def levels(self, p, t0):
        if (p, t0) not in self.A:
            y = channels(sf.read(ROOT + f"audio/{p}.flac", start=int(round(t0 * SR)), frames=M.DUR * SR, dtype="float64", always_2d=True)[0])
            self.A[(p, t0)] = self.cells.levels(y).float().cpu() if y.ndim == 1 else levels2(self.cells, y).float().cpu()
        return self.A[(p, t0)]

    def song(self, w, rec=True):
        """The window w = (piece, t0, from, to) as a song, in main memory."""
        p, t0, a, b = w
        key, vel, on, up, land, press, ped, soft = self.head(p, t0)
        f = file_of(p)
        d = self.off.get((p, t0))
        if d is None:
            d = self.expected(f, key, vel)
        new = np.minimum(on + d, up - 0.005)
        press = press.copy()
        at = {(int(k), round(float(o), 6)): i for i, (k, o) in enumerate(zip(key, on))}
        for i in np.nonzero(np.isfinite(press))[0]:
            j = at.get((int(key[i]), round(float(press[i]), 6)))
            if j is not None:
                press[i] = max(new[j], new[i] + 0.005)
        k = new < b + SEAM
        if a > FIRST:                                                                      # the later part of a split window: without the strikes whose sound, and the room's after it, is over by then
            sound = np.minimum(np.where(np.asarray(key) >= 89, np.inf, land), new + LONG)
            k &= sound + AFTER > a
        k = np.nonzero(k)[0]
        v = vel if self.vel is None else np.round(np.interp(vel, np.arange(1, 128), self.vel), 2)
        W = sh.Window(self.st, sorted(set(key[k].tolist())), key[k], v[k], new[k], up[k], land[k], press[k], ped, M.DUR * SR, self.dev, soft=soft[k])
        W.file, W.vel0, W.q0, W.idx = f, vel[k], np.asarray(soft[k], float), k
        like = self.shared(f, (int(p.split("AUDIO_")[1][:2]), int(p.split("--")[-1])))
        W.floor = like["read"]                                                             # the piece's floor read (FLOOR_PIECE) for the hiss; None: the file's
        s = sh.Song(W, self.gr, self.levels(p, t0) if rec else None, like, (a, b))
        s.pid = w
        return s.to("cpu")

    def songs(self, ws, rec=True, log=None):
        t, o = time.perf_counter(), []
        for w in ws:
            o.append(self.song(w, rec))
        if log:
            log(f"   {len(o)} windows made in {time.perf_counter() - t:.0f} s")
        return o

    def numbers(self, start="m1", log=None):
        """The numbers at their start: the notes' own, and from run `start` the contact, the pedal's rows, the soft pedal, the ring and the context networks."""
        s = self.song((pid(PIECES[0]), 60.0, 0.0, 30.0), rec=False).to(self.dev)
        m = sh.Numbers(self.nums, sorted(self.st), P.ring_numbers(s.ring, self.dev), self.dev, self.floors, soft_late=True)
        P.from_music(m)
        if start:
            t = torch.load(OUT + start + "/nums.pt", weights_only=False, map_location=self.dev)["t"]
            R, n = s.ring, 0
            with torch.no_grad():
                for k in list(m.t):
                    if k.split(".")[0] in ("sf", "ped", "net") or k in ("x.z", "x.tilt", "x.key", "x.delay", "x.ham", "ring.rg", "ring.rk", "ring.rw", "ring.kg", "ring.ks", "ring.kk", "ring.kp"):
                        if k in t:                                                     # (the soft pedal's own late part is not in m1)
                            m.t[k].copy_(t[k].to(m.t[k].dtype))
                        n += 1
                old, m2.RING_CENTS = m2.RING_CENTS, 0.0                                    # that run kept only the pairs within reach of each other: its pairs found among these
                A, B, kp, kpi = R._pairs()
                m2.RING_CENTS = old
                assert len(A) == len(t["ring.rp"]) and len(kp) == len(t["ring.rkp"]), "the pairs are not that run's"
                N = len(R.f0)
                at = {int(q): i for i, q in enumerate(R.cA * N + R.cB)}
                m.t["ring.rp"].zero_()
                m.t["ring.rp"][torch.as_tensor([at[int(q)] for q in A * N + B], device=self.dev)] = t["ring.rp"].to(torch.float64)
                A2, B2, kp2, _ = m2._PAIRS[(id(self.st), m2.RING_CENTS, m2.GAP)][0]
                w = {int(q): i for i, q in enumerate(kp2)}
                m.t["ring.rkp"].zero_()
                m.t["ring.rkp"][torch.as_tensor([w[int(q)] for q in kp], device=self.dev)] = t["ring.rkp"].to(torch.float64)
            log and log(f"   from {start}: {n + 2} groups of numbers (the contact, the pedal's rows, the soft pedal, the ring, the networks)")
        return m.start()


def switches(o, log=None):
    """The mends of brief_faults.txt (2026-12-17), each off unless asked for: jitter=SD (s; spec_maestro.JITTER), neighbours=SN,FAR (spec_maestro.NEIGHBOURS), sd_dec=X (the room's decay prior, sh.SD;
    0.05 as mm1)."""
    sh.JITTER = float(o.get("jitter", 0.0))
    sh.NEIGHBOURS = tuple(float(x) for x in o["neighbours"].split(",")) if o.get("neighbours") else None
    sh.FREE_LAW = o.get("law", "0") == "1"
    sh.RING_HOLD = float(o.get("ring_hold", 0.0))
    sh.GAP_GRAD = o.get("gap_grad", "0") == "1"
    sh.RING_TUNING = o.get("ring_tuning") or None
    sh.RING_DECAY = o.get("ring_decay") or None
    globals()["FLOOR_PIECE"] = o.get("floor_piece", "0") == "1"
    if "tune_lr" in o:                                                                     # the tuning's steps times this (2026-12-17: mm1's wandered over the ring's lines)
        for k in ("x.cents", "x.strc"):
            P.LR[k] = P.LR[k] * float(o["tune_lr"])
    if "sd_dec" in o:
        sh.SD["h.dec"] = float(o["sd_dec"])
    sh.ROOM_FADES = tuple(float(x) for x in o["room_fades"].split(",")) if o.get("room_fades") else None      # brief_room.txt 1: the room a bank of fades
    globals()["LATE_HOLD"] = float(o.get("late_hold", 0.0))                                   # brief_room.txt 3: what all keys' late strike noise 10 dB up costs a cell (0: off); its sd set in cmd_more
    globals()["TWO"] = o.get("two", "0") == "1"                                               # brief_mm4.txt: the recording's cells the mean of the two channels' powers, the floor read on it, the bias for two microphones
    sh.sc.MICS = 2 if TWO else 1
    sh.KEYPLACE = o.get("keyplace", "0") == "1"                                              # brief_even.txt D1: h.kd and x.kl (spec_maestro.KEYPLACE)
    if sh.KEYPLACE:
        sh.SD["h.kd"], m2.PRIOR_SD["x.kl"] = sh.SD_KD, sh.SD_KL
        P.LR.setdefault("x.kl", 0.05)                                                      # as x.key and h.rk (mine)
        P.LR["h.kd"] = 0.0                                                                  # the designer, 2026-12-19: h.kd takes no step; only the levelling moves it (its prior lives in level_solve)
    globals()["KEYLEVEL"] = int(o.get("keylevel", 0))                                         # brief_even.txt D2: the keys levelled every N steps of a leg and at a run's end (0: never; needs keyplace=1)
    assert not KEYLEVEL or sh.KEYPLACE, "keylevel= needs keyplace=1"
    sh.NOISE_NB = float(o.get("noise_nb", 0.0))                                               # brief_even.txt D4: the noise network's outputs held at their neighbours' line by this sd (dB; 0: off)
    if log and (sh.KEYPLACE or KEYLEVEL or sh.NOISE_NB):
        log(f"   the keys' evenness (brief_even.txt): the place's level by key {sh.KEYPLACE} (h.kd sd {sh.SD_KD} dB, x.kl sd {sh.SD_KL} dB), levelled every {KEYLEVEL or 'no'} steps, the noise's neighbour prior sd {sh.NOISE_NB or 'off'}")
    if log:
        log(f"   the room's fades {sh.ROOM_FADES or 'one, as mm2'} (s of T60), the late strike noise held {LATE_HOLD or 'no'} (a cell for 10 dB up); the recording {'the mean of the two channels powers' if TWO else '(L + R) / 2'}")
    if log:
        log(f"   the switches: the note times' uncertainty {1e3 * sh.JITTER:.1f} ms, the neighbours' prior {sh.NEIGHBOURS}, the room's decay prior sd {sh.SD['h.dec']}, the damper's law free {sh.FREE_LAW} (sd {sh.SD['l.law']} dB), the ring held {sh.RING_HOLD}, its gap with a gradient {sh.GAP_GRAD}, its pairs from the tuning {sh.RING_TUNING or 'as tuned'}, its free decay {sh.RING_DECAY or 'its own numbers'}, the floor by piece {FLOOR_PIECE}, the tuning's steps {P.LR['x.cents']} cents, {P.LR['x.strc']} log")


def begin():
    import msvcrt
    os.makedirs(DATA, exist_ok=True)
    global _LOCK                                                                           # one process of this script on the card at a time: a second one stops here
    _LOCK = open(DATA + "card.lock", "a+")
    try:
        _LOCK.seek(0)
        msvcrt.locking(_LOCK.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise SystemExit("another process of spec_maestro.py has the card: stopped")
    torch.cuda.set_per_process_memory_fraction(0.6)
    m2.RING_CENTS = 60.0
    return Session(torch.device("cuda"))


# ---------------------------------------------------------------- the checks before the training

def octave(gr):
    return np.clip(np.floor(np.log2(gr.fc / 62.5)), 0, 6).astype(int)


def fine_grid(gr, most=256):
    """The same filters with a cell every `most` samples at least (a tail cannot be summed on cells 0.7 s apart)."""
    g = ev.Grid.__new__(ev.Grid)
    g.__dict__.update({k: v for k, v in gr.__dict__.items() if not k.startswith("_")})
    g.hop = np.minimum(gr.hop, most)
    g.ncell = -(-gr.T // g.hop)
    g.base = np.concatenate([[0], np.cumsum(g.ncell)])[:-1]
    g.ntot = int(g.ncell.sum())
    T_ = lambda q, d=torch.float64: torch.as_tensor(np.asarray(q), dtype=d, device=gr.dev)
    g.hop_t, g.base_t, g.ncell_t = T_(g.hop), T_(g.base, torch.int64), T_(g.ncell, torch.int64)
    g.fi = np.repeat(np.arange(g.nf), g.ncell)
    g.ci = np.arange(g.ntot) - g.base[g.fi]
    g.t = g.ci * g.hop[g.fi] / SR
    return g


def exact_room(s, m):
    """([ntot] the dry level, the tail run over every cell of it on a fine grid, read at the song's cells)."""
    gr, g = s.gr, fine_grid(s.gr)
    with torch.no_grad():
        p, Q, noise, x = s.rows(m)
        e = m2.WindowEvaluator(g, s.evl.fl_f, N=12, fused=3)
        pl = e.plan(p)
        E = torch.zeros(g.ntot, dtype=torch.float64, device=gr.dev)
        nt = (g.ncell + 63) // 64
        t0 = np.concatenate([[0], np.cumsum(nt)])[:-1]
        lab = np.random.default_rng(0).permutation(int(nt.sum())) % 12
        for j in range(12):
            E += m2.strikes_parts(e, p, m2.by_tile(pl, g, (lab == j, t0, 64)), False, tiny=1.0, under=E + 1.0)[0]
        E += m2.NoiseOp(g, s.evl.fl_f).levels(noise)
        Er = s.ring.energy(m.ring, x, m.nums, Q, p, ctx=s.ctx.ringing(m) if s.ctx else None)
        R = s.ring
        had, R.gr = R.gr, g
        E += R.levels(Er)
        R.gr = had
        H = s.hall
        Y = sh.tail_of(g, E, *sh.room_fades(m, g.fc))
        at = torch.as_tensor(g.base[gr.fi] + gr.ci * (gr.hop // g.hop)[gr.fi], device=gr.dev)
        return E[at], Y[at]


def cmd_check(o, log):
    """The hall against the exact tail, and the render against the expected levels, on two windows."""
    switches(o, log)
    S, dev = begin(), torch.device("cuda")
    log(f"== check ({J.F.now()}) ==")
    for i, f in enumerate(S.floors):
        log(f"   file {FILES[i]}: {f.frames} frames of 1 s of pauses; lines (Hz, dBFS): " + ", ".join(f"{q:.0f} {10 * math.log10(ms):.0f}" for q, ms in f.lines))
    m = S.numbers(log=log)
    R3 = dict(col=np.interp(np.log2(sh.COL_F), np.log2([62, 187, 375, 750, 1500, 3000, 6000]), [-11, -7, -1, -2, 0, 2, 1]))      # about what R3 read: levels like the recording's
    with torch.no_grad():
        m.h["col"][:] = torch.as_tensor(R3["col"], device=dev)
        if "bank" in m.h:                                                                  # the bank nearest a run's one fade (room_from=RUN/FILE), as cmd_more starts it
            z = torch.load(OUT + o["room_from"] + ".pt", weights_only=False)
            m.h["bank"][:] = torch.as_tensor(sh.bank_start(z["t"]["h.lev"].numpy(), z["t"]["h.dec"].numpy(), sh.ROOM_FADES), device=dev)
            log(f"   the bank from {o['room_from']}: " + room_line(m))
        else:
            m.h["lev"][:] = float(o.get("lev", 0.0))
    ws = [(pid((17, 4)), 600.0, 0.0, 30.0), (pid((19, 4)), 300.0, 0.0, 30.0)]
    for w in ws:
        s = S.song(w).to(dev).place(m)
        part = {}
        E, b = s.whole(m, parts=part)
        dry, Y = exact_room(s, m)
        gr, oc = S.gr, octave(S.gr)
        oct_ = torch.as_tensor(oc[gr.fi], device=dev)
        tot = lambda y: dry + y + s.fl
        d = 10 * torch.log10(tot(part["room"]) / tot(Y))
        r = 10 * torch.log10(part["room"] / Y.clamp(min=1e-30))
        k = s.w > 0
        pc = lambda x: [round(float(q), 2) for q in torch.quantile(x[torch.randperm(len(x), device=dev)[:2_000_000]].float(), torch.tensor([.05, .25, .5, .75, .95], device=dev))]
        log(f"   {w[0][-12:]} {w[1]:g} s, {s.win.S} strikes: the whole level with the grid's room over it with the exact tail, dB 5/25/50/75/95 %: {pc(d[k])}; the cost a cell with the two rooms: "
            + " / ".join(f"{float(m2.patch_cost(s.full, s.A, tot(y), b)) / float(s.w.sum()):.4f}" for y in (part["room"], Y)))
        for q in range(7):
            j = k & (oct_ == q)
            t_ = j & (Y > 0.1 * (dry + s.fl))
            log(f"      octave {q}: whole {pc(d[j])}; the room alone where it counts (over a tenth of the rest, {100 * float(t_.sum()) / float(j.sum()):.0f} % of cells): {pc(r[t_]) if int(t_.sum()) > 50 else '-'}")
        on = np.sort(s.win.on)
        u = gr.t - on[np.maximum(np.searchsorted(on, gr.t, side="right") - 1, 0)]
        for a, c in ((0, .01), (.01, .04), (.04, .15), (.15, .6), (.6, 99)):
            j = k & torch.as_tensor((u >= a) & (u < c), device=dev)
            log(f"      {1e3 * a:.0f}-{1e3 * c:.0f} ms after a strike: whole {pc(d[j])}")
        del part, E, b, dry, Y, d, r, tot
        if o.get("draws", "0") != "0":
            render_check(S, s, m, int(o["draws"]), log)
        s.to("cpu")
        torch.cuda.empty_cache()


def render_check(S, s, m, n, log):
    """The window drawn n times as sound (its own chance, room and floor each time) against the expected levels."""
    gr, dev = S.gr, S.dev
    E, b = s.whole(m)
    E, pt = E + s.fl, s.full
    D, L = 0.0, 0.0
    e = pt.pool(E)
    for i in range(n):
        a = pt.pool(S.cells.levels(s.draw(m, np.random.default_rng([i, 11]))))
        D, L = D + a / n, L + torch.log(a.clamp(min=1e-300)) / n
    ok, W = pt.ok, pt.W
    oc = torch.as_tensor(octave(gr), device=dev)[pt.pf]
    mid = pt.pool(torch.as_tensor(gr.t, device=dev)) / W.clamp(min=1e-30)
    on = torch.as_tensor(np.sort(s.win.on), device=dev)
    u = mid - on[(torch.searchsorted(on, mid.contiguous(), right=True) - 1).clamp(min=0)]
    mean = lambda k: (10 * math.log10(float(D[k].sum() / e[k].sum())), 4.343 * float((W[k] * (L[k] - torch.log(e[k]) - b[k])).sum() / W[k].sum()))
    log(f"      the render, {n} draws, against the expected levels, dB: the levels' sum, and the mean log with the cost's bias: all %+.2f %+.2f; " % mean(ok)
        + "by octave " + " ".join("%+.2f/%+.2f" % mean(ok & (oc == q)) for q in range(7)) + "; by time after a strike 0-10, 10-40, 40-150, 150-600 ms, later: "
        + " ".join("%+.2f/%+.2f" % mean(ok & (u >= a) & (u < c)) for a, c in ((0, .01), (.01, .04), (.04, .15), (.15, .6), (.6, 99))))


# ---------------------------------------------------------------- the training

LRH = {"h.bank": 0.1, "l.": 0.2, "h.gain": 0.2, "h.col": 0.15, "h.fl": 0.03, "h.ln": 0.05, "h.lev": 0.1, "h.rk": 0.05, "h.dec": 2e-3, "h.cents": 0.03, "h.vel": 0.2, "h.sq": 0.02, "h.damp": 0.02, "sf.late": 0.2, "n.gain": 0.0}      # n.gain: the files' gains in its place
SHARED = ("h.bank", "h.gain", "h.col", "h.lev", "h.fl", "h.ln", "h.vel", "h.sq", "h.dec", "x.spd")
P.LR.update(LRH)
clock = lambda: time.strftime("%H:%M")


def _head_start(pedal):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    torch.set_num_threads(1)
    global _H
    _H = Session.__new__(Session)
    _H.st = P.setup(NOTES, torch.device("cpu"))[1]
    _H.pedal, _H.heads = pedal, {}


def _head_one(w):
    return (w[0], w[1], _H.pedal), _H.head(w[0], w[1])


def make_heads(S, ws, log, jobs=8):
    """The windows' MIDI read on the CPU by `jobs` processes (what is there already is kept)."""
    S.keep_heads()
    S.midi()
    todo = sorted({(w[0], w[1]) for w in ws if (w[0], w[1], S.pedal) not in S.heads})
    if todo:
        t = time.perf_counter()
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(jobs, len(todo)), initializer=_head_start, initargs=(S.pedal,)) as p:
            for k, v in p.imap_unordered(_head_one, todo, chunksize=2):
                S.heads[k] = v
        S.keep_heads()
        log(f"   {len(todo)} windows' MIDI read in {time.perf_counter() - t:.0f} s")


def let_go(m):
    """What the notes' network keeps of its last pass: it holds that window's graph."""
    m.nums.cache, m.nums.kcache, m.nums.rows_out = {}, {}, None


class Split(Exception):
    pass


def one(s, m, q, seed, scale):
    """One window's part of a step, its knots and the networks' inputs made at the present numbers: (the cost, its weight); Split when it does not fit the card (the gradient as it was)."""
    had = {k: None if v.grad is None else v.grad.clone() for k, v in m.t.items()}
    if s.busy_at and s.busy_at > 4 * m2.BIG:
        q = q / 2
    bad = False
    try:
        s.to(s.gr.dev).place(m)
        s.busy_at = s.busy()
        c, w = s.cost(m, q=q, seed=seed)[:2]
        ((c + s.ctx.prior()) * scale).backward()
        out = float(c.detach()), w
    except torch.OutOfMemoryError:
        bad = True
    let_go(m)
    if bad:
        c = None
    s.to("cpu")
    if bad:
        for k, v in m.t.items():
            v.grad = had[k]
        gc.collect()
        torch.cuda.empty_cache()
        raise Split
    return out


sh.Song.busy_at = None


class Run:
    """The training's state: what a restart needs is in save()'s file."""

    def __init__(self, S, m, log, o):
        self.S, self.m, self.log, self.o = S, m, log, o
        self.train, self.stall = grid_windows([q for q in PIECES if q not in JUDGE + STALL]), grid_windows(STALL)
        self.step, self.stage, self.spent, self.hist, self.reads = 0, 0, 0.0, [], []
        self.t0, self.opt, self.songs, self.stalls = time.perf_counter(), None, [], []
        self.seed, self.W1 = 0, {}
        self.extra = {}                                                                    # what the scans and sweeps found: plants {number: comes back}, sweep (kept, share it lowered the stall windows by)
        self.doing = None                                                                  # the leg under way (leg()): a restart goes on inside it
        self.lr = 1.0

    # ------------------------------------------------ state
    def state(self):
        m, S = self.m, self.S
        c = lambda d: {k: v.detach().cpu() for k, v in d.items()}
        return dict(t=c(m.t), at0=c(m.at0), h0=c(m.h0), sf0=c(m.sf0), net0=m.net0.cpu(), tunable=m.tunable, opt=self.opt.state_dict() if self.opt else None, off=S.off, law=S.law, law_f=S.law_f, pedal=S.pedal,
                    vel=S.vel, two=TWO, train=self.train, stall_ws=self.stall, step=self.step, stage=self.stage, spent=self.spent + time.perf_counter() - self.t0, hist=self.hist, reads=self.reads, notes=NOTES, lr=self.lr, doing=self.doing, extra=dict(self.extra))

    def save(self, name="last"):
        f = f"{OUT}{RUN}/{name}.pt"
        torch.save(self.state(), f + ".new")
        os.replace(f + ".new", f)

    def load(self, z):
        z = other_reading(z)
        m, S, dev = self.m, self.S, self.S.dev
        with torch.no_grad():
            for k, v in z["t"].items():
                if k in m.t:                                                               # (h.lev and h.dec of a save from before the bank: brief_room.txt)
                    m.t[k].copy_(v.to(dev))
        for q in ("at0", "h0", "sf0"):                                                     # (a number that the save does not know yet stays at its start)
            setattr(m, q, getattr(m, q) | {k: v.to(dev) for k, v in z[q].items()})
        m.net0, m.tunable = z["net0"].to(dev), z["tunable"]
        S.off, S.law, S.law_f, S.pedal, S.vel = (z[q] for q in ("off", "law", "law_f", "pedal", "vel"))
        self.train, self.stall = z["train"], z["stall_ws"]
        self.step, self.stage, self.spent, self.hist, self.reads, self.lr = z["step"], z["stage"], z["spent"], z["hist"], z["reads"], z.get("lr", 1.0)
        self.doing, self.extra = z.get("doing"), dict(z.get("extra") or {})
        self.t0 = time.perf_counter()
        self.optimizer()
        if z["opt"]:                                                                       # by the numbers' names: a save from before a number was added still loads
            was = {g["name"]: z["opt"]["state"].get(g["params"][0]) for g in z["opt"]["param_groups"]}
            now = self.opt.state_dict()
            now["state"] = {g["params"][0]: was[g["name"]] for g in now["param_groups"] if was.get(g["name"]) is not None and not (z.get("moved_ln") and g["name"] == "h.ln")}
            self.opt.load_state_dict(now)

    def optimizer(self, only=None):
        self.opt = P.optimizer(self.m)
        for g in self.opt.param_groups:
            g["base"] = g["lr"]

    def rates(self, only=None):
        for g in self.opt.param_groups:
            g["lr"] = 0.0 if only and not any(g["name"].startswith(a) for a in only) else g["base"] * self.lr

    # ------------------------------------------------ the windows
    def make(self, remap=True):
        """Every window's song anew, at the present times, pedal and (remap) velocity mapping."""
        t = time.perf_counter()
        make_heads(self.S, self.train + self.stall, self.log)
        if remap:
            with torch.no_grad():
                self.S.vel = self.m.mapped(np.arange(1, 128)).cpu().numpy()
        self.songs, self.stalls = [], []
        gc.collect()
        self.songs, self.stalls = self.S.songs(self.train), self.S.songs(self.stall)
        torch.cuda.empty_cache()
        self.log(f"   {len(self.songs)} + {len(self.stalls)} windows made in {time.perf_counter() - t:.0f} s ({clock()})")

    def split(self, i, stall=False):
        ws, ss = (self.stall, self.stalls) if stall else (self.train, self.songs)
        w = ws[i]
        new = sides(w)
        assert new[0][3] - new[0][2] > 3.0, f"a window that does not fit at {new}"
        self.log(f"      {w[0][-12:]} at {w[1]:g} s ({ss[i].win.S} strikes) does not fit ({torch.cuda.memory_allocated() / 1e9:.1f} GB on the card without it): two parts of {new[0][3] - new[0][2]:g} s from here on")
        ws[i:i + 1] = new
        ss[i:i + 1] = self.S.songs(new)

    # ------------------------------------------------ reads
    def value(self, shares=None):
        """(the stall windows' cost a cell on every cell, by octave and time after a strike [7, 3])."""
        m, c, w, i = self.m, np.zeros(21), np.zeros(21), 0
        while i < len(self.stalls):
            s, bad = self.stalls[i], False
            try:
                with torch.no_grad():
                    s.to(self.S.dev).place(m)
                    part = {}
                    E, b = s.whole(m, parts=part)
                    E = E + s.fl
                    pt, g = s.full, P.regions(s)
                    r = torch.log(pt.pool(s.A)[pt.ok]) - torch.log(pt.pool(E)[pt.ok])
                    z = torch.zeros(21, dtype=torch.float64, device=r.device)
                    c_, w_ = z.index_add(0, g[pt.ok], pt.W[pt.ok] * (r - b[pt.ok]) ** 2 / 2).cpu().numpy(), z.index_add(0, g[pt.ok], pt.W[pt.ok]).cpu().numpy()
                    if shares is not None:
                        for k, v in part.items():
                            shares[k] = shares.get(k, 0.0) + 100 * float((s.w * v / E).sum() / s.w.sum()) / len(self.stalls)
                        if s.ctx is not None:                                              # the context network's mean factor on the ring's intake and decay, dB (2026-12-17)
                            cr = s.ctx.ringing(m, m.net["rnet"].detach())
                            for q in ("intake", "decay"):
                                v = 10 * torch.log10(cr[q]).reshape(-1)
                                v = v[::max(1, len(v) // 4000000)].float()
                                for lab, x in (("", v.mean()), (" 5%", torch.quantile(v, 0.05)), (" 95%", torch.quantile(v, 0.95))):
                                    shares["net " + q + lab + " dB"] = shares.get("net " + q + lab + " dB", 0.0) + float(x) / len(self.stalls)
                    del part, E, b, r
            except torch.OutOfMemoryError:
                bad = True
            let_go(m)
            s.reg = None
            del s.reg
            s.to("cpu")
            if bad:
                gc.collect()
                torch.cuda.empty_cache()
                self.split(i, stall=True)
                continue
            c, w, i = c + c_, w + w_, i + 1
        return c.sum() / w.sum(), (c / np.maximum(w, 1e-9)).reshape(7, 3)

    def numbers_line(self):
        m, r = self.m, lambda v, n=1: np.round(v.detach().cpu().numpy(), n).tolist()
        d = lambda k: (m.t[k] - m.at0[k]).detach()
        d4 = 10 / math.log(10)
        room = room_line(m) if "bank" in m.h else f"room {r(m.h['lev'])} dB, its decay x {r(torch.exp(m.h['dec']), 2)}"
        return (f"gain {r(m.h['gain'])}; colour {r(m.h['col'])}; {room}; the room by key sd {float(m.h['rk'].std()):.2f}; velocity {r(m.h['vel'])}; soft depth to the power "
                f"{math.exp(float(m.h['sq'])):.2f}, soft by key sd {float((m.sf['key'] - m.sf0['sf.key']).std()):.2f}, by partial {float((m.sf['part'] - m.sf0['sf.part']).std()):.2f} dB, its late part {float(m.sf['late'].mean()):+.2f} (sd {float(m.sf['late'].std()):.2f}) dB; damper x {math.exp(float(m.x['spd'])):.2f}; "
                f"the ring's pairs {d4 * float(d('ring.rg') + d('ring.rk').mean()):+.1f} dB, knock {d4 * float(d('ring.kg') + d('ring.kk').mean()):+.1f}, free decay x {math.exp(float(m.ring['rdg'][0])):.2f}; on damped strings intake x {math.exp(float(m.h['damp'][0])):.2f}, decay x {math.exp(float(m.h['damp'][1])):.2f}")

    def read(self, tr):
        sh_ = {}
        v, by = self.value(sh_)
        with torch.no_grad():
            pr = float(self.m.prior(SD_T)) / self.wall()
        self.hist.append((self.step, float(np.mean(tr)) if tr else float("nan"), v, pr))
        self.log(f"      step {self.step} ({clock()}): the steps' cost {self.hist[-1][1]:.5f}, the stall windows' {v:.5f}, the prior {pr:.5f}; by octave from under 125 Hz ({' / '.join(P.REG)}): "
                 + "; ".join("/".join(f"{x:.3f}" for x in b) for b in by) + "; shares, %: " + ", ".join(f"{k} {x:.1f}" for k, x in sh_.items()) + f"; peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        self.log("         " + self.numbers_line())
        if self.m.tunable.any():
            dc, ds = ((self.m.t["x." + q] - self.m.at0["x." + q]).detach().cpu().numpy() for q in ("cents", "strc"))
            t, K = self.m.tunable, np.array(self.m.keys)
            self.log(f"         the tuning from its start: median |{np.median(np.abs(dc[t])):.2f}| cents, |{np.median(np.abs(ds[t])):.3f}| log; most " + ", ".join(f"{K[i]} {dc[i]:+.1f}" for i in np.argsort(-np.abs(dc))[:6]) + " cents; "
                     + ", ".join(f"{K[i]} {ds[i]:+.2f}" for i in np.argsort(-np.abs(ds))[:6]) + f" log; at the bound: {K[np.abs(dc) > 5.99].tolist()} cents, {K[np.abs(ds) > 0.199].tolist()} log; files {np.round(self.m.h['cents'].detach().cpu().numpy(), 2).tolist()} cents")
        if not math.isfinite(v):
            raise RuntimeError("the cost is not finite")
        return v

    def wall(self):
        for w in self.train:
            if w[2:] not in self.W1:
                self.W1[w[2:]] = float(self.S.weights(w[2:])[0].sum())
        return sum(self.W1[w[2:]] for w in self.train)

    # ------------------------------------------------ steps
    def leg(self, steps, what, only=None, every=50, per=4, q=0.2, until=None, stall=False, least=0.01, after=0):
        """`steps` steps of `per` windows each, the windows in shuffled passes over all; a read of the stall windows and a save every `every`. stall: ends when the last 100
        steps have lowered the stall windows by less than `least` of their value or than twice the reads' wobble; the best numbers kept in best.pt. until: a clock (s of time.time()).
        what: its name; a restart (the save's `doing`) goes on inside the leg of that name to the same end, or passes over it when it was over."""
        m, log = self.m, self.log
        if "scale" in self.o and steps < 1e4:                                              # a smoke test: shorter legs
            steps, every = max(int(steps * float(self.o["scale"])), 2), max(int(every * float(self.o["scale"])), 2)
        was = self.doing if self.doing and self.doing["what"] == what else None
        if was and was["over"]:
            return "steps"
        Wall, rng, tr = self.wall(), np.random.default_rng([self.seed, self.step]), []
        if was:
            end, vs, cut = was["end"], was["vs"], was["cut"]
            todo = [w for w in was["todo"] if w in self.train]
            log(f"      goes on inside {what}: step {self.step} of {end}")
        else:
            end, vs, cut, todo = self.step + steps, [self.hist[-1][2]] if self.hist else [], False, []
        self.rates(only)
        mark = lambda over=False: setattr(self, "doing", dict(what=what, end=end, vs=list(vs), cut=cut, todo=list(todo), over=over))
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        while self.step < end:
            self.opt.zero_grad()
            tot = W = 0.0
            n = 0
            while n < per:
                if not todo:
                    todo = [w for w in (self.train[i] for i in rng.permutation(len(self.train)))]
                w = todo.pop()
                i = self.train.index(w)
                try:
                    c, w_ = one(self.songs[i], m, q, self.step * 1000 + i, len(self.train) / per / Wall)
                except Split:
                    if w[3] - w[2] > 6:
                        self.split(i)
                        todo += sides(w)
                        continue
                    c, w_ = one(self.songs[i], m, q / 4, self.step * 1000 + i, len(self.train) / per / Wall)      # a part as short as that: on a quarter of the cells
                tot, W, n = tot + c, W + w_, n + 1
            (m.prior(SD_T) / Wall).backward()
            m.hold()
            if not m.tunable.any() and not self.extra.get("pitch_free"):
                m.h["cents"].grad = None
            if not self.extra.get("late_soft", self.stage >= 6):                                                             # the soft pedal's own late part: from leg 2 on
                m.sf["late"].grad = None
            for k, v in m.t.items():                                                       # a number that is not finite costs a step its share, not the run
                if v.grad is not None and not torch.isfinite(v.grad).all():
                    log(f"      step {self.step}: the gradient of {k} not finite in {int((~torch.isfinite(v.grad)).sum())} numbers: left out")
                    v.grad[~torch.isfinite(v.grad)] = 0
            fz = self.extra.get("frozen")                                                  # (names, until step): those take no step before it, by step number, so a restart keeps it
            if fz:
                for g in self.opt.param_groups:
                    if g["name"] in fz[0]:
                        g["lr"] = 0.0 if self.step < fz[1] else g["base"] * self.lr
            for g in self.opt.param_groups:                                                # never a step (tuning=fixed: the keys' tuning)
                if g["name"] in self.extra.get("fixed", ()):
                    g["lr"] = 0.0
            self.opt.step()
            if m.tunable.any():                                                            # the tuning within two sd of its place: over a partial that is wrong the cost pays for more than the prior holds (the scan's false places gained 90 to 1,500)
                with torch.no_grad():
                    for k in ("x.cents", "x.strc"):
                        m.t[k].copy_(torch.minimum(torch.maximum(m.t[k], m.at0[k] - 2 * SD_T[k]), m.at0[k] + 2 * SD_T[k]))
            tr.append(tot / max(W, 1e-9))
            self.step += 1
            if KEYLEVEL and self.step % KEYLEVEL == 0:                                     # brief_even.txt D2: the keys levelled along what the data cannot see
                level(self.S, m, log)
            if self.step % every == 0 or self.step == end or (until and time.time() > until):
                v = self.read(tr)
                log(f"         {(time.perf_counter() - t) / len(tr):.1f} s a step with the read")
                tr, t = [], time.perf_counter()
                vs.append(v)
                self.reads.append(v)
                mark(self.step >= end)
                if v <= min(self.reads):
                    self.save("best")
                self.save()
                self.save(f"read{self.step}")                                              # every read's numbers are kept, to look back at
                if until and time.time() > until:
                    mark(True)
                    self.save()
                    log("      stopped at the clock, not at a stall")
                    return "clock"
                k = max(int(round(100 / every)), 1)
                if stall and len(vs) > k and self.step >= after:
                    gain, wob = min(vs[:-k]) - min(vs[-k:]), wobble(vs)
                    if gain < max(least * min(vs[:-k]), 2 * wob):
                        mark(True)
                        self.save()
                        log(f"      stalled: the last {k * every} steps lowered the stall windows by {gain:.5f}, {100 * gain / min(vs[:-k]):.1f} % (the reads' wobble {wob:.5f}): the leg ends")
                        return "stall"
        return "steps"


def room_line(m):
    """The bank's levels by fade (dB at ROOM_F) and its total and T30-ish by knot."""
    b = m.h["bank"].detach().cpu().numpy()
    tot = 10 * np.log10((10 ** (b / 10)).sum(0))
    return (f"the room's fades {list(sh.ROOM_FADES)} s, dB at {sh.ROOM_F.astype(int).tolist()} Hz: " + " | ".join(" ".join(f"{x:+.1f}" for x in q) for q in b) + "; their sum " + " ".join(f"{x:+.1f}" for x in tot))


def reset_room(R, z, z1, log):
    """brief_room.txt 1-3 at the start of a run (from z, the save it goes on from; z1: mm1/stage1's): the bank nearest z's one fade; the dampers at z1's (the contact, the clock, the law's per-partial
    scale, the law's tables at the Steinway's, the context network's output on the damper's clock); the notes' noise at z1's (the strike head's noise rows and the tables' noise part at z1's, the tables taking what the key vectors' move leaves); the late noise's centre; their optimiser state let go."""
    m, S = R.m, R.S
    new = []
    with torch.no_grad():
        if "bank" in m.h:
            b = sh.bank_start(z["t"]["h.lev"].cpu().numpy(), z["t"]["h.dec"].cpu().numpy(), sh.ROOM_FADES)
            m.h["bank"].copy_(torch.as_tensor(b, device=S.dev))
            m.h0["bank"] = m.h["bank"].detach().clone()
            new.append("h.bank")
            log(f"   the bank nearest {z['t']['h.lev'].numpy().round(2).tolist()} dB, decay x {np.exp(z['t']['h.dec'].numpy()).round(2).tolist()}: " + room_line(m))
        if z1 is None:
            return
        for q in ("x.z", "x.tilt", "x.key", "x.spd", "x.spk", "pp.dmp"):
            m.t[q].copy_(z1["t"][q].to(m.t[q]))
            new.append(q)
        for q, v in getattr(m, "law0", {}).items():                                       # the Steinway's law (stage1 had it fixed)
            m.t[q].copy_(v)
            new.append(q)
        H, o = sh.m2.HID, None
        a = len(m.t["net.net"]) - 3 * H - 3                                                # the last layer: [3, HID] then 3; its third row and bias the damper's clock (psi)
        m.t["net.net"][a + 2 * H:a + 3 * H].copy_(z1["t"]["net.net"][a + 2 * H:a + 3 * H].to(m.t["net.net"]))
        m.t["net.net"][a + 3 * H + 2].copy_(z1["t"]["net.net"][a + 3 * H + 2].to(m.t["net.net"]))
        new.append("net.net")
        keys = m.keys
        O2 = sh.noise_out(m.nums, keys)
        names = [q for q in m.t if q.startswith("n.") or q.startswith("r.s")]
        was = {q: m.t[q].detach().clone() for q in names}
        for q in names:
            m.t[q].copy_(z1["t"][q].to(m.t[q]))
        O1 = sh.noise_out(m.nums, keys)
        L1 = sh.noise_out(m.nums, keys, late=True)
        for q in names:
            m.t[q].copy_(was[q])
        M = m.nums.M
        a0, b0 = 2 + 2 * M, 2 + 2 * M + O1.shape[2]
        for q in ("n.strike_w", "n.strike_b"):                                             # the strike head's noise rows at stage1's (they make nothing else; the tables' prior is about 0, so the
            m.t[q][a0:b0].copy_(z1["t"][q][a0:b0].to(m.t[q]))                             # tables alone would cost it 637,321 against 19,639 so: scratch/room/noise_reset.py)
            new.append(q)
        for k in keys:
            m.nums.r["s" + str(k)][:, a0:b0] = z1["t"]["r.s" + str(k)][:, a0:b0].to(m.nums.r["s" + str(k)])
        O3 = sh.noise_out(m.nums, keys)
        for i, k in enumerate(keys):                                                       # what the key vectors' move leaves: the tables
            m.nums.r["s" + str(k)][:, a0:b0] += (O1[i] - O3[i])
            new.append("r.s" + str(k))
        d = float((sh.noise_out(m.nums, keys) - O1).abs().max())
        m.at0["late.ns"] = L1.detach().clone()
        log(f"   reset to {z1['step']} of mm1/stage1: the dampers {[q for q in new if not q.startswith(('r.', 'l.'))]}, the law's {sum(q.startswith('l.') for q in new)} tables, "
            f"the noise of {len(keys)} keys through the strike head's noise rows and the tables (moved by {10 * float((O1 - O2).abs().mean()):.2f} dB on average, {10 * float((O1 - O2).abs().max()):.1f} at most; the tables take {10 * float((O1 - O3).abs().mean()):.2f} dB of it; "
            f"after it {10 * d:.4f} dB from stage1's at the tables' velocities)")
    for q in new:
        R.opt.state.pop(m.t[q], None)


def wobble(v):
    """The reads' noise (spec_music2.wobble) from this leg's own reads, evenly spaced, without the bend of a falling curve (the middle of the second differences taken off); 0 with under five reads."""
    d = np.diff(np.asarray(v[-8:], float), 2)
    return float(np.median(np.abs(d - np.median(d)))) / (math.sqrt(6) * 0.6745) if len(d) >= 3 else 0.0


def start_levels(R, n=8):
    """The gain, the colour by octave and the room's level from the cost on n training windows, nothing else moved: for every octave the room's level is the one that the cells with the pedal up after a
    key-up ask for, the octave's gain made again on all its cells at each."""
    S, m, log = R.S, R.m, R.log
    ws = [R.train[i] for i in np.random.default_rng(7).choice(len(R.train), min(n, len(R.train)), replace=False)]
    oc_f, L = octave(S.gr), []
    with torch.no_grad():
        m.h["lev"][:] = 0.0
    for w in ws:
        s = S.song(w).to(S.dev).place(m)
        part = {}
        E, b = s.whole(m, parts=part)
        pt, gr = s.full, S.gr
        ok = pt.ok
        mid = (pt.pool(torch.as_tensor(gr.t, device=S.dev)) / pt.W.clamp(min=1e-30)).cpu().numpy()
        W = s.win
        land = np.sort(np.minimum(W.land, W.up + 1e9)[np.isfinite(W.land)])
        last = land[np.maximum(np.searchsorted(land, mid, side="right") - 1, 0)]
        on = np.sort(W.on)
        j = np.searchsorted(on, mid, side="right") - 1
        since = mid - on[np.maximum(j, 0)]
        pv = np.asarray(W.pv)[np.clip(np.searchsorted(W.pt, mid, side="right") - 1, 0, None)]
        a, u = np.sort(W.on), np.sort(W.up)
        held = np.searchsorted(a, mid, side="right") - np.searchsorted(u, mid, side="right")        # keys down now
        k = (pv < 40) & (mid - last < 0.6) & (mid > last + 0.03) & (since > 0.05) & (held <= 0)
        c = lambda x: pt.pool(x)[ok]
        L.append(dict(D=c(E - part["room"]), Y=c(part["room"]), A=c(s.A), F=c(s.fl), b=b[ok], W=pt.W[ok], o=torch.as_tensor(oc_f, device=S.dev)[pt.pf][ok], k=torch.as_tensor(k, device=S.dev)[ok]))
        let_go(m)
        s.to("cpu")
        del E, b, part
    Z = {q: torch.cat([x[q] for x in L]) for q in L[0]}
    gs, ks = np.arange(-26, 26.1, 0.5), np.arange(-12, 9.1, 1.0)
    gain, lev, share = np.zeros(7), np.zeros(7), []
    for q in range(7):
        i = Z["o"] == q
        z = {n_: v[i] for n_, v in Z.items()}
        cost = lambda g, k, j: float((z["W"][j] * (torch.log(z["A"][j]) - torch.log(10 ** (g / 10) * (z["D"][j] + 10 ** (k / 10) * z["Y"][j]) + z["F"][j]) - z["b"][j]) ** 2).sum() / 2 / z["W"][j].sum())
        al = torch.ones(len(z["W"]), dtype=torch.bool, device=S.dev)
        best = []
        for k in ks:
            g = min(gs, key=lambda g: cost(g, k, al))
            best.append((cost(g, k, z["k"]) if int(z["k"].sum()) > 200 else math.inf, g, k, cost(g, k, al)))
        j = int(np.argmin([x[0] for x in best]))
        if not math.isfinite(best[j][0]):
            j = int(np.argmin(np.abs(ks + 3)))
        gain[q], lev[q] = best[j][1], best[j][2]
        log(f"   octave {q}: gain {gain[q]:+.1f} dB, the room {lev[q]:+.0f} dB by the {int(z['k'].sum())} patches with the pedal up after a landing (cost there {best[j][0]:.3f}; at the ends of the scan "
            f"{best[0][0]:.3f}, {best[-1][0]:.3f}); all its patches ask for {ks[int(np.argmin([x[3] for x in best]))]:+.0f}")
    mids = 93.75 * 2.0 ** np.arange(7)
    with torch.no_grad():
        g0 = float(np.mean(gain[1:]))
        m.h["gain"][:] = g0
        m.h["col"][:] = torch.as_tensor(np.interp(np.log2(sh.COL_F), np.log2(mids), gain - g0), device=S.dev)
        m.h["lev"][:] = torch.as_tensor(np.interp(np.log2(sh.ROOM_F), np.log2(mids[1:]), lev[1:]), device=S.dev)
        m.h0["lev"], m.h0["col"], m.h0["gain"] = (m.h[q].detach().clone() for q in ("lev", "col", "gain"))
    log(f"   the start: gain {g0:+.1f} dB, colour {np.round(gain - g0, 1).tolist()}, the room {np.round(m.h['lev'].detach().cpu().numpy(), 1).tolist()} dB at {sh.ROOM_F.astype(int).tolist()} Hz; the priors hold to it")


SD_T = P.ANOTHER_SD | {"x.cents": 3.0, "x.strc": 0.1}                                     # a tuned piano's keys about their places (the designer, 2026-12-16, from read I's spread: |shift| median 0.9, at most 3.4 cents, log B mostly within 0.15)
KEPT = {95: -6.5}                                                                          # the first scan's (19:30) places at key 88 and up that the recording bears out (scratch/maestro_reads/i_top2.py: -6.8 cents on 7 strikes)
TOP = {91: -0.3, 92: -0.6, 93: -2.3, 94: -2.5, 95: -6.8, 96: -0.6, 97: -1.1, 98: -7.9, 99: -1.5, 100: -8.0}        # that read, cents (MAESTRO less Pianoteq's side): a later scan's place must agree with it to 3 cents. Only a veto: it never enters as a number
FREE_TOP = (88, 89, 90, 91, 95, 96)                                                        # there the scan found its place (0, or KEPT): the gradient tunes them; the others of 88 and up stay at 0


def tuning_start(R):
    """The keys at the Steinway's own tuning (KEPT apart), the prior about that, everything under 88 free to the gradient. The recording's own shift a key (read I) does not enter: numbers measured on MAESTRO's notes
    one by one are no start (the brief); it says that 0 is the right place to begin, within a cent or so."""
    m = R.m
    with torch.no_grad():
        for q in ("cents", "strc"):
            v = torch.zeros_like(m.t["x." + q])
            if q == "cents":
                for k, c in KEPT.items():
                    v[m.keys.index(k)] = c
            m.t["x." + q].copy_(v)
            m.at0["x." + q] = v.clone()
    m.tunable = np.array([k < 88 or k in FREE_TOP for k in m.keys])
    for q in ("x.cents", "x.strc"):
        R.opt.state.pop(m.t[q], None)
    R.log(f"   the tuning starts at 0 for every key (but {KEPT}), the prior about that 3 cents and 0.1 log; the gradient tunes {int(m.tunable.sum())} keys, held within two sd")


def scan_top(R):
    """The tuning's scan on the keys 88 and up only; a place counts when the recording's own read (TOP) agrees to 3 cents, the others go back."""
    m, was, c0, s0 = R.m, R.m.tunable.copy(), R.m.t["x.cents"].detach().clone(), R.m.t["x.strc"].detach().clone()
    P.tune(R.songs, m, R.log, keys=set(range(88, 109)))
    moved, out = [], []
    with torch.no_grad():
        for i, k in enumerate(m.keys):
            c = float(m.t["x.cents"][i])
            if k >= 88 and abs(c - float(c0[i])) > 1e-6 and k in TOP and abs(c - TOP[k]) <= 3.0:
                moved.append(k)
                was[i] = True
                m.at0["x.cents"][i], m.at0["x.strc"][i] = m.t["x.cents"][i], m.t["x.strc"][i]
            else:
                if k >= 88 and abs(c - float(c0[i])) > 1e-6:
                    out.append(f"{k} ({c:+.1f}, the recording {TOP.get(k, 'not read')})")
                m.t["x.cents"][i], m.t["x.strc"][i] = c0[i], s0[i]
    m.tunable = was
    R.log(f"   of the top keys' places the recording bears out {moved or 'none'}; put back: {', '.join(out) or 'none'}")


PEDAL = (("the pedal's delay", "ms", np.array([-30, -15, 0, 15, 30, 45]) / 1e3, 1e3, 0.020), ("the pedal's shift", "of 127", np.array([-16.0, -8, 0, 8, 16]), 1, 10.0),
         ("the note-offs' delay", "ms", np.array([-30, -15, 0, 15, 30, 45]) / 1e3, 1e3, 0.020))      # name, unit, the scan's places, their factor to the unit, what is planted


def scan_one(R, ws, j, at, rec=None):
    """The cost of the windows ws (each its own) [windows, places] with the pedal's number j at every place of its scan, the others as in `at`. rec: the windows' recordings in place of MAESTRO's."""
    S, m, o, had = R.S, R.m, np.zeros((len(ws), len(PEDAL[j][2]))), R.S.pedal
    with torch.no_grad():
        for i, g in enumerate(PEDAL[j][2]):
            S.pedal = tuple(list(at[:j]) + [float(g)] + list(at[j + 1:]))
            for k, q in enumerate(ws):
                s = S.song(q, rec=rec is None)
                if rec is not None:
                    s.A = rec[k]
                c, w = s.to(S.dev).place(m).cost(m, grad=False)[:2]
                o[k, i] = float(c) / w
                let_go(m)
                s.to("cpu")
    S.pedal = had
    return o


def scan_read(j, c, log, what):
    """(the place, whether it stands) of scan_one's costs c: the least of the windows' mean by a parabola; it stands only inside the scan and when it gains over staying at 0 by more than twice that gain's own
    error from window to window."""
    _, unit, g, u, _ = PEDAL[j]
    v, i, z = c.mean(0), int(c.mean(0).argmin()), int(np.nonzero(g == 0)[0][0])
    x, edge = float(g[i]), i in (0, len(g) - 1)
    if not edge:
        x += 0.5 * (v[i - 1] - v[i + 1]) / max(v[i - 1] - 2 * v[i] + v[i + 1], 1e-12) * (g[1] - g[0])
    D = c[:, z] - c[:, i]
    gain, noise = float(D.mean()), float(D.std(ddof=1) / math.sqrt(len(D)))
    ok = i != z and not edge and gain > 2 * noise
    log(f"      {what}: " + ", ".join(f"{a * u:+.0f} {b:.5f}" for a, b in zip(g, v)) + f"; least at {x * u:+.1f} {unit}, {gain:.5f} under 0 (its error {noise:.5f})" + (", at the scan's edge" if edge else ""))
    return x, ok, i == z


def scan_pedal(R, n=6, plant=True, which=(0, 1, 2), light=False):
    """The pedal's delay, the shift of its scale, the note-offs' delay (S.pedal), each by a scan of the cost on n windows. plant: first each on the model's own draws with that number planted: what does not come back
    within half a step of its scan stays at 0: it cannot be read. which: only these numbers (the others as they are). light: n windows of 100 to 300 strikes with 12 turns of the pedal or more (more of them for the same time). Then on the recording, one after another; a number moves only when scan_read says so."""
    S, m, log = R.S, R.m, R.log
    of = R.train
    if light:
        turns = {}
        for w in R.train:
            z = np.load(ROOT + f"midi/{w[0]}.npz") if w[0] not in turns else None
            if z is not None:
                d = z["sustain_v"] >= 64
                turns[w[0]] = z["sustain_t"][1:][d[1:] != d[:-1]]
        of = [w for w, s in zip(R.train, R.songs) if 100 <= s.win.S <= 300 and ((turns[w[0]] >= w[1] + w[2]) & (turns[w[0]] < w[1] + w[3])).sum() >= 12]
    ws = [of[i] for i in np.random.default_rng(3).choice(len(of), min(n, len(of)), replace=False)]
    had, t, PLANTS = S.pedal, time.perf_counter(), R.extra.setdefault("plants", {})
    if plant:
        for j, (nm, unit, g, u, p) in enumerate(PEDAL):
            if j not in which:
                continue
            S.pedal = tuple(p if i == j else 0.0 for i in range(3))
            rec = []
            for k, q in enumerate(ws):
                s = S.song(q, rec=False).to(S.dev).place(m)
                rec.append(S.cells.levels(s.draw(m, np.random.default_rng([k, j, 23]))).float().cpu())
                let_go(m)
                s.to("cpu")
            S.pedal = (0.0, 0.0, 0.0)
            x, ok, _ = scan_read(j, scan_one(R, ws, j, [0.0, 0.0, 0.0], rec), log, f"planted: {nm} {p * u:+.0f} {unit}, on the model's own draws")
            PLANTS[j] = bool(ok and abs(x - p) <= 0.5 * (g[1] - g[0]))
            log(f"         it {'comes back' if PLANTS[j] else 'does not come back: this number cannot be read and stays at 0'}")
    at = [0.0 if j in which else had[j] for j in range(3)]
    for j, (nm, unit, g, u, _) in enumerate(PEDAL):
        if j not in which or not PLANTS.get(j, False):
            continue
        x, ok, _ = scan_read(j, scan_one(R, ws, j, at), log, f"{nm} on the recording")
        at[j] = round(x * u) / u if ok else 0.0
        log(f"         {nm}: {'taken ' + format(at[j] * u, '+.0f') + ' ' + unit if ok else 'stays at 0: no gain clear of the windows noise'}")
    S.pedal = tuple(at)
    log(f"   the pedal's delay, its shift, the note-offs' delay: {[round(a * q[3], 1) for a, q in zip(had, PEDAL)]} before, {[round(a * q[3], 1) for a, q in zip(at, PEDAL)]} now; {time.perf_counter() - t:.0f} s")
    return S.pedal != had


def sweep(R, songs, reach=0.020, temper=None):
    """Every note's time found anew in the songs (given the law by key and velocity and the file's offset): S.off. Returns the strikes' moves."""
    S, m, o = R.S, R.m, []
    for s in songs:
        p, t0, a, b = s.pid
        key, vel, on = S.head(p, t0)[:3]
        f = file_of(p)
        s.to(S.dev).place(m)
        had = S.off.get((p, t0))
        had = S.expected(f, key, vel) if had is None else had.copy()
        k, w = s.win.idx, s.win
        torch.cuda.empty_cache()
        try:
            d = m2.sweep_times(s, m, sd=0.0042, reach=reach, mean=S.expected(f, w.key, w.vel0) - had[k], **({} if temper is None else dict(temper=temper)))
            inside = (w.on >= a) & (w.on < b)
            had[k[inside]] += d[inside]
            S.off[(p, t0)] = had
            o.append(np.stack([np.full(inside.sum(), f), w.key[inside], w.vel0[inside], had[k[inside]], d[inside]], 1))
        except torch.OutOfMemoryError:
            R.log(f"      {p[-12:]} at {t0:g} s: not swept, the card too small ({w.S} strikes)")
        let_go(m)
        s.to("cpu")
        torch.cuda.empty_cache()
    return np.concatenate(o)


def read_law(X):
    """(the law [3], the files' offsets, the moves about them at 5/25/50/75/95 %) of sweep()'s moves: least absolute error."""
    y = X[:, 3]
    A = np.concatenate([np.stack([X[:, 0] == f for f in range(len(FILES))], 1).astype(float), X[:, 1:2] - 60, X[:, 2:3] - 64], 1)
    w = np.ones(len(y))
    for _ in range(40):
        c = np.linalg.lstsq(np.concatenate([A * w[:, None], 1e-3 * np.eye(A.shape[1])]), np.concatenate([y * w, np.zeros(A.shape[1])]), rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(np.abs(y - A @ c), 2e-4))
    g = float(c[:len(FILES)].mean())
    return np.array([g, c[-2], c[-1]]), c[:len(FILES)] - g, np.percentile(y - A @ c, [5, 25, 50, 75, 95])


def ready(R, n=14):
    """Whether the times can be found at these numbers: the moves found in n windows about their law lie within P.SPREAD (5 to 95 %); nothing is kept."""
    S, t = R.S, time.perf_counter()
    had = dict(S.off)
    q = [R.songs[i] for i in np.random.default_rng(R.step).choice(len(R.songs), min(n, len(R.songs)), replace=False)]
    c, f, r = read_law(sweep(R, q, temper=(30, 20, 10)))
    S.off = had
    wide = 1e3 * (r[4] - r[0])
    R.log(f"   the times on {n} windows: the law {1e3 * c[0]:+.2f} {1e3 * c[1]:+.3f} (key - 60) {1e3 * c[2]:+.3f} (velocity - 64) ms, files {np.round(1e3 * f, 2).tolist()}; about it 5/25/50/75/95 % {np.round(1e3 * r, 1).tolist()}, "
          f"{wide:.1f} ms wide (to sweep: under {P.SPREAD:g}); {time.perf_counter() - t:.0f} s")
    return wide < P.SPREAD


def copy_state(R):
    """Everything that a scan or a sweep and the leg after it move."""
    import copy
    z = R.state()
    z["opt"] = copy.deepcopy(z["opt"])
    z["off"] = {k: v.copy() for k, v in z["off"].items()}
    z["train"], z["stall_ws"], z["hist"], z["reads"] = list(z["train"]), list(z["stall_ws"]), list(z["hist"]), list(z["reads"])
    return z


def guarded(R, what, f, steps=30):
    """f() and a leg of `steps` in which the levels follow; kept if the stall windows are lower right after it and stay so, or are then lower than before it by more than half of what
    the last steps gained in as many; else everything as it was."""
    key, zf = "after " + what, f"{OUT}{RUN}/before.pt"
    if R.doing and R.doing["what"] == key:                                                 # a restart inside its leg
        z = torch.load(zf, weights_only=False)
        v0, v1, trend = z["guard"]
        return judged(R, what, z, v0, v1, trend, steps, key)
    h = [x for x in R.hist if np.isfinite(x[2])][-3:]
    trend = max((h[0][2] - h[-1][2]) / max(h[-1][0] - h[0][0], 1), 0.0) * steps if len(h) > 1 else 0.0
    v0 = R.hist[-1][2]
    z = copy_state(R)
    f()
    v1 = R.value()[0]
    z["guard"] = (v0, v1, trend)
    torch.save(z, zf)
    return judged(R, what, z, v0, v1, trend, steps, key)


def judged(R, what, z, v0, v1, trend, steps, key):
    """guarded()'s leg and its verdict."""
    R.leg(steps, key, every=steps)
    v2 = R.hist[-1][2]
    keep = v1 < v0 and v2 < v0 or v2 < v0 - 0.5 * trend
    R.log(f"   {what}: the stall windows {v0:.5f} before, {v1:.5f} right after, {v2:.5f} after {steps} steps (the steps alone were gaining {trend:.5f} in as many): {'kept' if keep else 'UNDONE'}")
    extra = R.extra | {what: (bool(keep), float((v0 - v1) / v0))}
    if not keep:
        s, n = R.step, R.spent
        off_was = {k: v.copy() for k, v in z["off"].items()}
        R.load(z)
        R.S.off, R.step, R.doing = off_was, s, None
        R.t0, R.spent = time.perf_counter(), n
        R.make()
    R.extra = extra
    return keep


def verify(R, n=2, k=3):
    """Two short cuts against the exact thing at the present numbers (the designer, 2026-12-16): the room with a table of the notes' beats for every 4 velocities (n windows: against a table a velocity, and against
    the tail run over every cell), and the pedal's points thinned for windows too big for the card (the k smallest of those, against the usual 0.25 dB). What they move: a window's cost a cell, its level by octave."""
    S, m, log, dev = R.S, R.m, R.log, R.S.dev
    oc = torch.as_tensor(octave(S.gr)[S.gr.fi], device=dev)
    wob, bad = P.wobble(R.reads), False

    def told(what, s, A, B, b1, b0):
        """The level A and bias b1 of the short cut against the exact B, b0."""
        nonlocal bad
        W = float(s.w.sum())
        c1, c0 = (float(m2.patch_cost(s.full, s.A, x, y)) / W for x, y in ((A, b1), (B, b0)))
        d = 10 * torch.log10(A / B)
        by = [float((s.w * d)[oc == q].sum() / s.w[oc == q].sum()) for q in range(7)]
        rms = [math.sqrt(float((s.w * d ** 2)[oc == q].sum() / s.w[oc == q].sum())) for q in range(7)]
        over = abs(c1 - c0) > wob or max(map(abs, by)) > 0.1
        bad |= over
        log(f"   {'!! ' if over else ''}{what}, {s.pid[0][-12:]} {s.pid[1]:g} s ({s.win.S} strikes): the cost a cell {c1:.5f}, exactly {c0:.5f} ({c1 - c0:+.5f}; the stall reads' wobble {wob:.5f}); the level by octave, mean dB "
            + " ".join(f"{x:+.3f}" for x in by) + ", rms " + " ".join(f"{x:.2f}" for x in rms))
    near = [s for s in R.songs if 150 < s.win.S < 500 and s.win.tol == 0.25]
    for s in [near[i] for i in np.linspace(0, len(near) - 1, n).astype(int)]:
        s.to(dev).place(m)
        part = {}
        E, b = s.whole(m, parts=part)
        with torch.no_grad():
            dry, Y = exact_room(s, m)
            told("the room on the grid against the tail over every cell", s, E + s.fl, dry + Y + s.fl, b, b)
            del dry, Y
            s.hall._c = torch.cat([torch.as_tensor(sh.coherence(s.win.st[q], v, s.taus[(q, v)])) for q, v in s.win.pairs]).to(dev)
            E0, b0 = s.whole(m)
            told("a table for 4 velocities against one for each", s, E + s.fl, E0 + s.fl, b, b0)
        let_go(m)
        s.to("cpu")
        del E, b, E0, b0, part
        torch.cuda.empty_cache()
    thin = sorted((s for s in R.songs + R.stalls if s.win.tol > 0.25), key=lambda s: s.busy_at or 1e12)
    log(f"   windows with the pedal's points thinned so far: {len(thin)} of {len(R.songs) + len(R.stalls)} (tolerances {sorted({round(s.win.tol, 2) for s in thin})} dB)")
    done = 0
    for s in thin:
        if done == k:
            break
        s.to(dev).place(m)
        E, b = s.whole(m)
        E, b, tol, most, n1 = E.cpu(), b.cpu(), s.win.tol, sh.MOST, s.busy()
        try:
            s.win.tol, sh.MOST = 0.25, math.inf
            s.place(m)
            E0, b0 = s.whole(m)
            told(f"the pedal's points at {tol:.2f} dB ({n1 / 1e6:.0f}e6) against 0.25 ({s.busy() / 1e6:.0f}e6)", s, E.to(dev) + s.fl, E0 + s.fl, b.to(dev), b0)
            done += 1
            del E0, b0
        except torch.OutOfMemoryError:
            log(f"      {s.pid[0][-12:]} {s.pid[1]:g} s does not fit at 0.25 dB even for a read: passed over")
        finally:
            s.win.tol, sh.MOST = tol, most
        let_go(m)
        s.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
    log("   the short cuts: " + ("!! OVER THE LIMITS (a cost moved by more than the wobble, or an octave's level by more than 0.1 dB)" if bad else "within the limits (a cost moved by no more than the wobble, no octave's level by 0.1 dB)"))


def late_cells(s, m):
    """A placed window's patches later than 0.5 s after a strike at 125-250 and 250-500 Hz, by the sustain pedal down (64 or more) at their middle: {(octave 1 or 2, down): [cells, weight, weighted sum of the model
    over the recording in dB (log, the bias off), the cost's sum, the model's power, the recording's]}, the parts' shares of the model there {(octave, down): {part: weighted sum}}, and the window's (cost, weight)."""
    part = {}
    with torch.no_grad():
        E, b = s.whole(m, parts=part)
        pt, g = s.full, P.regions(s)
        A_, E_ = pt.pool(s.A), pt.pool(E + s.fl)
        d = torch.zeros_like(A_)
        d[pt.ok] = torch.log(E_[pt.ok]) - torch.log(A_[pt.ok]) + b[pt.ok]
        c = pt.W * d ** 2 / 2
        t = (pt.pool(torch.as_tensor(s.gr.t, device=A_.device)) / pt.W.clamp(min=1e-30)).cpu().numpy()
        v = np.concatenate([[0.0], s.win.pv])[np.searchsorted(s.win.pt, t, side="right")]
        down = torch.as_tensor(v >= 64, device=A_.device)
        n = torch.zeros_like(pt.W).index_add(0, pt.of[pt.on], torch.ones(int(pt.on.sum()), dtype=pt.W.dtype, device=A_.device))
        o, sh_ = {}, {}
        for q in (1, 2):
            for dn in (True, False):
                k = pt.ok & (g == 3 * q + 2) & (down == dn)
                o[(q, dn)] = np.array([float(x) for x in (n[k].sum(), pt.W[k].sum(), 4.343 * (pt.W[k] * d[k]).sum(), c[k].sum(), E_[k].sum(), A_[k].sum())])
                sh_[(q, dn)] = {nm: float(pt.pool(x)[k].sum()) for nm, x in (part | {"floor": s.fl}).items() if torch.is_tensor(x) and x.shape == s.fl.shape}
        tot = (float(c[pt.ok].sum()), float(pt.W[pt.ok].sum()))
    s.reg = None
    del s.reg
    return o, sh_, tot


def read_set(R, n=8):
    """n training windows, each of another piece, of 100 to 700 strikes."""
    rng, tr = np.random.default_rng(17), []
    ps = sorted({w[0] for w in R.train})
    for p in [ps[i] for i in rng.permutation(len(ps))][:n]:
        of = [i for i, w in enumerate(R.train) if w[0] == p and w[3] - w[2] > 29 and 100 <= R.songs[i].win.S <= 700]
        if of:
            tr.append(R.songs[of[rng.integers(len(of))]])
    return tr


def late_read(R, n=8):
    """What makes the late cells at 125-500 Hz worse (the designer, 2026-12-16)? No training. The stall windows and n training windows of other pieces: the signed level by the pedal; the cost with the damped strings'
    two factors put back to 1, both and each alone; the same at the kept states of step 60 and 210 (step 100's was not kept)."""
    S, m, log = R.S, R.m, R.log
    t0, tr = time.perf_counter(), read_set(R, n)
    sets = {"the stall windows": list(R.stalls), "training windows": tr}
    log("   the late cells at 125-500 Hz: " + "; ".join(f"{k}: " + ", ".join(f"{s.pid[0][-12:]} {s.pid[1]:g} s" for s in v) for k, v in sets.items()))
    z0 = copy_state(R)
    now = m.h["damp"].detach().clone()

    def state(what, damp=None, shares=False):
        with torch.no_grad():
            if damp is not None:
                m.h["damp"].copy_(torch.as_tensor(damp, dtype=now.dtype, device=now.device))
        for k, v in sets.items():
            O, H, C, per = {}, {}, np.zeros(2), []
            for s in v:
                s.to(S.dev).place(m)
                o, h, c = late_cells(s, m)
                let_go(m)
                s.to("cpu")
                C += c
                per.append(sum(o[q][3] for q in o) / max(sum(o[q][1] for q in o), 1e-9))
                for q in o:
                    O[q] = O.get(q, 0.0) + o[q]
                    for nm, x in h[q].items():
                        H.setdefault(q, {})[nm] = H.setdefault(q, {}).get(nm, 0.0) + x
            log(f"      {what}, {k}: the cost a cell {C[0] / C[1]:.5f}; " + "; ".join(
                f"{('125-250', '250-500')[q - 1]} Hz late {sum(O[(q, d)][3] for d in (True, False)) / max(sum(O[(q, d)][1] for d in (True, False)), 1e-9):.3f} ("
                + ", ".join(f"pedal {'down' if d else 'up'} {O[(q, d)][3] / max(O[(q, d)][1], 1e-9):.3f}, the model {O[(q, d)][2] / max(O[(q, d)][1], 1e-9):+.2f} dB in the log and {10 * math.log10(max(O[(q, d)][4], 1e-30) / max(O[(q, d)][5], 1e-30)):+.2f} in power, {O[(q, d)][0]:.0f} cells"
                            for d in (True, False)) + ")" for q in (1, 2)) + "; late cost by window " + " ".join(f"{x:.2f}" for x in per))
            if shares:
                for q in H:
                    a = sum(H[q].values())
                    log(f"         the model's power there, {('125-250', '250-500')[q[0] - 1]} Hz, pedal {'down' if q[1] else 'up'}, %: " + ", ".join(f"{nm} {100 * x / max(a, 1e-30):.0f}" for nm, x in H[q].items()))
    try:
        a, b = [float(x) for x in now]
        state(f"as it is (step {R.step}; intake x {math.exp(a):.2f}, decay x {math.exp(b):.2f})", shares=True)
        state("both factors at 1", [0.0, 0.0])
        state("the decay at 1", [a, 0.0])
        state("the intake at 1", [0.0, b])
        for f in ("stage2", "stage4"):
            z = torch.load(f"{OUT}{RUN}/{f}.pt", weights_only=False)
            set_state(S, m, z)
            state(f"the state of step {z['step']}, the notes' times as now")
    finally:
        set_state(S, m, z0)
    log(f"   the late cells are read, {time.perf_counter() - t0:.0f} s")


STR = ((0.0, 0.06), (0.06, 0.25), (0.25, 0.8))                                             # s after the strike
WAYS = ("loudest", "own 1-3", "own 1")
HEARD = ((56, 1), (57, 1), (59, 1), (64, 1), (58, 0), (58, 1), (63, 0), (64, 0), (65, 0), (66, 0), (68, 0), (63, 1), (65, 1), (66, 1), (68, 1))       # key, soft pedal: the early set's, as the designer read them


def note_cells(s, m, n=4):
    """A placed window's cost note by note: [ways, 88 keys, soft pedal up/down at the strike, STR, (weight, the cost, the cost of the model's own draws (n), the model over the recording in dB (log, the bias off), a
    draw's, cells)] and the strikes [88, 2]. ways: the cells where the strike is the loudest (loudest(), as in the judge); the cells in the strike's own partials 1-3 (and 1 alone) where no other sounding key has a
    partial within two widths of the filter: a note far too quiet loses its cells in the first way, not here."""
    w, gr, dev = s.win, s.gr, s.gr.dev
    with torch.no_grad():
        E, b = s.whole(m)
        pt = s.full
        lE, ok = torch.log(pt.pool(E + s.fl).clamp(min=1e-300)) + b, pt.ok
        del E
        torch.cuda.empty_cache()
        d = lambda A: torch.where(ok, torch.log(pt.pool(A).clamp(min=1e-300)) - lE, torch.zeros_like(lE))
        r = d(s.A)
        X = [torch.ones_like(r), r ** 2 / 2, torch.zeros_like(r), -4.343 * r, torch.zeros_like(r)]
        for i in range(n):
            q = d(s.S_cells.levels(s.draw(m, np.random.default_rng([i, 41]))))
            X[2], X[4] = X[2] + q ** 2 / 2 / n, X[4] - 4.343 * q / n
        X = torch.stack(X)                                                                 # a cell's, patch by patch
        who = loudest(s, m)
    T = lambda a: torch.as_tensor(np.minimum(np.asarray(a, float), 1e9), device=dev)
    end = np.minimum(np.asarray(w.land, float), np.asarray(w.press, float))
    end = np.where([bool(w.st[int(k)].has_law) for k in w.key], end, np.minimum(np.asarray(w.press, float), 1e9))
    soft = (np.asarray(w.q0) >= 0.5).astype(int)
    O, t, on_ = np.zeros((3, 88, 2, 3, 6)), torch.as_tensor(gr.t, device=dev), (s.w > 0) & ok[pt.of]

    def add(way, cells, code):
        """cells: their numbers; code: key, soft, stretch as one number."""
        v = torch.cat([X[:, pt.of[cells]] * s.w[cells], torch.ones(1, len(cells), dtype=X.dtype, device=dev)])
        O[way] += torch.zeros(6, 88 * 6, dtype=X.dtype, device=dev).index_add_(1, code, v).T.reshape(88, 2, 3, 6).cpu().numpy()
    i = who.clamp(min=0)
    u, key = t - T(w.on)[i], torch.as_tensor(np.asarray(w.key, int) - 21, device=dev)[i]
    for j, (a, c) in enumerate(STR):
        k = torch.nonzero(on_ & (who >= 0) & (u >= a) & (u < c) & (t < T(end)[i]))[:, 0]
        add(0, k, key[k] * 6 + torch.as_tensor(soft, device=dev)[i[k]] * 3 + j)
    R, at = s.ring, {int(k): j for j, k in enumerate(s.ring.keys)}
    kof, pn, f0 = (np.asarray(x.cpu() if torch.is_tensor(x) else x, float) for x in (R.kof, R.pn, R.f0))
    P_ = {k: (pn[kof == j], f0[kof == j]) for k, j in at.items()}
    onc, base, nc, fc, sf, tc = on_.cpu().numpy(), np.asarray(gr.base), np.asarray(gr.ncell), np.asarray(gr.fc), np.asarray(gr.sf), np.asarray(gr.t)
    N, got = np.zeros((88, 2), int), {1: [], 2: []}
    for a in range(w.S):
        k, o = int(w.key[a]), float(w.on[a])
        if o < 0 or o >= w.T / SR:
            continue
        N[k - 21, soft[a]] += 1
        for j, (x, y) in enumerate(STR):
            t0, t1 = o + x, min(o + y, float(end[a]))
            if t1 <= t0:
                continue
            q = [int(w.key[c]) for c in np.nonzero((w.on < t1) & (np.minimum(end + 0.3, w.on + 6) > t0) & (w.key != k))[0]]
            oth = np.concatenate([P_[c][1] for c in set(q)]) if q else np.zeros(1)
            for num, f in zip(*P_[k]):
                if num > 3:
                    continue
                for h in np.nonzero((np.abs(fc - f) < 0.7 * sf) & (sf < 0.2 * fc))[0]:
                    if np.abs(oth - fc[h]).min() < 2 * sf[h]:
                        continue
                    c = np.arange(base[h], base[h] + nc[h])
                    c = c[(tc[c] >= t0) & (tc[c] < t1) & onc[c]]
                    for way in (1, 2) if num == 1 else (1,):
                        got[way].append((c, np.full(len(c), (k - 21) * 6 + soft[a] * 3 + j)))
    for way, g in got.items():
        if g:
            c, z = (torch.as_tensor(np.concatenate([q[e] for q in g]), dtype=torch.int64, device=dev) for e in (0, 1))
            add(way, c, z)
    return O, N


def note_read(R, sets, name="notes_read"):
    """The loss note by note (the designer, 2026-12-16: the owner hears notes in the early set as not right): sets {name: songs}; every key with 5 strikes or more to runs/.../<name>.txt, the 15 worst of each way to the
    log, and the keys heard."""
    S, m, log, tab = R.S, R.m, R.log, {}
    for nm, ss in sets.items():
        O, N = np.zeros((3, 88, 2, 3, 6)), np.zeros((88, 2), int)
        for s in ss:
            s.S_cells = S.cells
            s.to(S.dev).place(m)
            o, n = note_cells(s, m)
            O, N = O + o, N + n
            let_go(m)
            s.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
        tab[nm] = (O, N)
    np.savez(f"{OUT}{RUN}/{name}.npz", **{f"{nm}/{q}": v for nm, (O, N) in tab.items() for q, v in (("O", O), ("N", N))})
    ex = lambda o: (o[..., 1] - o[..., 2]) / np.maximum(o[..., 0], 1e-12)

    def line(O, N, k, f):
        o = O[:, k - 21, f]
        return f"key {k} soft {'down' if f else 'up  '} {N[k - 21, f]:3d} strikes | " + " | ".join(f"{WAYS[y]}: " + ", ".join(
            f"{o[y, j, 1] / o[y, j, 0]:.2f}/{o[y, j, 2] / o[y, j, 0]:.2f} {(o[y, j, 3] - o[y, j, 4]) / o[y, j, 0]:+.1f} dB ({o[y, j, 5]:.0f})" if o[y, j, 5] >= 8 else "-" for j in range(3)) for y in range(3))
    out = [f"{RUN}, step {R.step}. A cell's cost / that of the model's own draws, the model over the recording in dB (a draw's taken off), (cells); at {', '.join(f'{1e3 * a:.0f}-{1e3 * c:.0f}' for a, c in STR)} ms after the strike"]
    say = lambda x: (out.append(x), log("   " + x))
    for nm, (O, N) in tab.items():
        al = [(k, f) for k in range(21, 109) if N[k - 21].sum() >= 5 for f in (0, 1) if N[k - 21, f]]
        out.append(f"== {nm}: every key with 5 strikes or more")
        out += [line(O, N, k, f) for k, f in al]
        al = [q for q in al if N[q[0] - 21, q[1]] >= 3]
        for y in (0, 1):
            T_ = O[y].sum(2)                                                               # over the stretches
            rank = sorted((q for q in al if T_[q[0] - 21, q[1], 5] >= 24), key=lambda q: -float(ex(T_[q[0] - 21, q[1]])))
            say(f"== {nm}, {WAYS[y]}: the 15 worst of {len(rank)} (key and soft pedal, 3 strikes or more), the cost over the draws' a cell")
            for q in rank[:15]:
                say(f"   {float(ex(T_[q[0] - 21, q[1]])):+.3f} " + line(O, N, *q))
            say("   the keys heard, their place: " + "; ".join(f"{k} soft {'down' if f else 'up'} " + (f"{rank.index((k, f)) + 1} of {len(rank)} ({float(ex(T_[k - 21, f])):+.3f})" if (k, f) in rank else f"not ranked ({N[k - 21, f]} strikes)")
                                                                 for k, f in HEARD))
        say(f"   {nm}, the keys heard, partial 1 alone, the model over the recording at {', '.join(f'{1e3 * a:.0f}-{1e3 * c:.0f}' for a, c in STR)} ms (cells; - under 8):")
        for k, f in HEARD:
            o = O[2, k - 21, f]
            say(f"      key {k} soft {'down' if f else 'up'}, {N[k - 21, f]} strikes: " + ", ".join(f"{(o[j, 3] - o[j, 4]) / o[j, 0]:+.1f} dB ({o[j, 5]:.0f})" if o[j, 5] >= 8 else "-" for j in range(3)))
        for y in range(3):
            o = O[y][45 - 21:71 - 21].sum(0)
            say(f"   {nm}, {WAYS[y]}, keys 45-70: " + "; ".join(f"soft {'down' if f else 'up'} " + ", ".join(f"{o[f, j, 1] / max(o[f, j, 0], 1e-12):.2f}/{o[f, j, 2] / max(o[f, j, 0], 1e-12):.2f} {(o[f, j, 3] - o[f, j, 4]) / max(o[f, j, 0], 1e-12):+.1f} dB" for j in range(3)) for f in (0, 1)))
    open(f"{OUT}{RUN}/{name}.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")


def late_plant(R, n=3, draws=4, plant=5.0):
    """Does a planted late part of `plant` dB under the soft pedal (sf.late, every partial) come back on the model's own draws of the n training windows with the most softened strikes? A reading, not a
    gate (the designer, 2026-12-16): the number is held at 0 only when the plant comes back with the wrong sign or over twice as large by more than twice its own error: a fault in the build."""
    S, m, log, at = R.S, R.m, R.log, np.array([0.0, 2.5, 5.0, 7.5, 10.0])
    of = sorted((i for i, s in enumerate(R.songs) if s.win.S <= 700 and R.train[i][3] - R.train[i][2] > 29), key=lambda i: -int((np.asarray(R.songs[i].win.q0) >= 0.5).sum()))[:n]
    had, c = m.sf["late"].detach().clone(), np.zeros((n, draws, len(at)))
    with torch.no_grad():
        for a, i in enumerate(of):
            s = R.songs[i].to(S.dev)
            m.sf["late"][:] = plant
            s.place(m)
            Y = [S.cells.levels(s.draw(m, np.random.default_rng([j, 59]))) for j in range(draws)]
            for g, v in enumerate(at):
                m.sf["late"][:] = v
                E, b = s.place(m).whole(m)
                c[a, :, g] = [float(m2.patch_cost(s.full, y, E + s.fl, b)) for y in Y]
                del E, b
            let_go(m)
            s.to("cpu")
            torch.cuda.empty_cache()
        m.sf["late"].copy_(had)

    def least(v):
        j = int(np.clip(v.argmin(), 1, len(at) - 2))
        return float(at[j] + 0.5 * (v[j - 1] - v[j + 1]) / max(v[j - 1] - 2 * v[j] + v[j + 1], 1e-12) * (at[1] - at[0]))
    x, one_ = least(c.sum((0, 1))), [least(c[:, j].sum(0)) for j in range(draws)]
    err = float(np.std(one_, ddof=1) / math.sqrt(draws))
    ok = x + 2 * err > 0 and x - 2 * err < 2 * plant
    log(f"   the soft pedal's own late part, {plant:+.0f} dB planted in the model's draws of " + ", ".join(f"{R.train[i][0][-12:]} {R.train[i][1]:g} s ({int((np.asarray(R.songs[i].win.q0) >= 0.5).sum())} softened strikes)" for i in of)
        + f": found at {x:+.1f} dB (a draw of each alone: " + ", ".join(f"{q:+.1f}" for q in one_) + f"; its error {err:.1f}): {'free from leg 2 on' if ok else '!! the wrong sign or far too large: a fault; held at 0'}")
    R.extra["late_soft"] = bool(ok)


def read_notes_now(R):
    """note_read on the five excerpts (their times found by a sweep of their own, not kept) and on late_read's training windows."""
    ws, keep = [x[0] for x in excerpts().values()], dict(R.S.off)
    find_times(R.S, R.m, ws, R.log)
    ex = R.S.songs(ws)
    R.S.off = keep
    note_read(R, {"the excerpts": ex, "training windows": read_set(R)})


def cmd_train(o, log):
    """The stages of brief_mm.txt 4; every stage ends in stage<k>.pt and last.pt, every 50 steps in last.pt: started again it goes on from last.pt. until=YYYY-MM-DDTHH:MM: the clock the last leg ends at. windows=N, scale=X: only N of them, the legs X as long (a smoke test)."""
    S = begin()
    dev = S.dev
    P.RUN = RUN
    m = S.numbers(log=log)
    m.tunable = np.zeros(len(m.keys), bool)
    R = Run(S, m, log, o)
    if "windows" in o:
        i = np.linspace(0, len(R.train) - 1, int(o["windows"])).astype(int)
        R.train, R.stall = [R.train[j] for j in i], R.stall[:2]
    z = f"{OUT}{RUN}/last.pt"
    import datetime
    until = datetime.datetime.fromisoformat(o.get("until", "2026-12-17T05:15")).timestamp()      # with its day: a restart after it ends at once
    if os.path.exists(z):
        R.load(torch.load(z, weights_only=False))
        log(f"== goes on ({J.F.now()}) from stage {R.stage}, step {R.step} ==")
        log("   (this run trains on 17--2 and 18--3, of MAESTRO's test split, and 19--5, of its validation split: it must not be scored on them)")
    else:
        log(f"== train ({J.F.now()}): {json.dumps(o)}; {len(R.train)} windows of the ten pieces, {len(R.stall)} for the stall; priors {m2.PRIOR_SD | SD_T | sh.SD}; steps {P.LR} ==")
    R.make(remap=R.stage > 0)

    def done(k, what):
        R.stage, R.doing = k, None
        R.save()
        R.save(f"stage{k}")
        log(f"   -- stage {k}: {what} ({clock()}, {(R.spent + time.perf_counter() - R.t0) / 3600:.1f} h so far)")
    left = lambda: until - time.time()
    if R.stage < 1:
        key = np.concatenate([s.win.key[(s.win.on >= s.pid[2]) & (s.win.on < s.pid[3])] for s in R.songs])
        n = np.bincount(key, minlength=109)[21:109]
        log(f"   strikes in the training windows {len(key)}; a key: " + " ".join(f"{k + 21}:{v}" for k, v in enumerate(n)) + f"; under 8: {[k + 21 for k, v in enumerate(n) if v < 8]}")
        start_levels(R)
        R.optimizer()
        done(1, "gain, colour and room set on the cost")
    if R.stage < 2:                                                                        # the fork
        ends = {}
        for side in "AB":
            f = f"{OUT}{RUN}/fork{side}.pt"
            if os.path.exists(f):
                ends[side] = torch.load(f, weights_only=False)["hist"][-1][2]
                continue
            inside = R.doing and R.doing["what"].startswith("fork" + side)
            if not inside:
                R.load(torch.load(f"{OUT}{RUN}/stage1.pt", weights_only=False))
                log(f"   fork {side}: " + ("the shared parts for 30 steps, then everything for 30" if side == "A" else "everything for 60 steps"))
                R.songs, R.stalls = [], []
                R.make(remap=False)
            if not (inside and R.doing["what"].endswith("2")):
                R.leg(30, f"fork{side}1", only=SHARED if side == "A" else None, every=30)
            R.leg(30, f"fork{side}2", every=15)
            R.save(f"fork{side}")
            ends[side] = R.hist[-1][2]
        y = [torch.load(f"{OUT}{RUN}/fork{q}.pt", weights_only=False) for q in "AB"]
        wob = max(P.wobble([h[2] for h in q["hist"]]) for q in y)
        take = "B" if ends["A"] > ends["B"] - wob else "A"
        log(f"   the fork: A {ends['A']:.5f}, B {ends['B']:.5f} (the wobble {wob:.5f}): {take} goes on")
        R.load(y["AB".index(take)])
        R.make()
        done(2, f"the fork, {take}")
    if R.stage < 3:
        if scan_pedal(R):
            R.make()
            R.read([])
        done(3, "the pedal's and the note-offs' numbers")
    if R.stage < 4:
        R.leg(150, "leg 1", stall=True)
        done(4, "leg 1")
    if not R.extra.get("early"):
        had = S.vel, dict(S.off)
        try:
            listen(S, m, torch.load(f"{OUT}{RUN}/stage4.pt", weights_only=False), log, f"samples/{RUN}_early/", "EARLY: after the first leg only, before the keys' tuning and the notes' times were looked for (the notes stand at a common law of "
                   "the key and the velocity).")
        except Exception as e:                                                             # the training does not stop for it
            log(f"   the early listening set was not made: {e!r}")
        S.vel, S.off = had
        let_go(m)
        torch.cuda.empty_cache()
        try:
            verify(R)
        except Exception as e:
            log(f"   !! the short cuts' check did not run: {e!r}")
            let_go(m)
        gc.collect()
        torch.cuda.empty_cache()
        log("   the early set and the check are done")
        R.extra["early"] = True
        R.save()
    if R.stage < 4.5:                                                                      # once more, the damper and the levels no longer the Steinway's
        log("   the pedal's shift and the note-offs' delay once more, on 12 lighter windows: planted, they came back to their places on 6 but not clear of the noise; the pedal's delay did not (30 ms for 20): it stays at 0")
        if scan_pedal(R, n=12, which=(1, 2), light=True):
            R.make()
            R.read([])
        done(4.5, "the pedal's and the note-offs' numbers again")
    if R.stage < 5:
        tuning_start(R)
        R.make()
        R.read([])
        R.leg(30, "the tuning by gradient", every=30)
        done(5, "the tuning")

    def times():
        t = time.perf_counter()
        X = sweep(R, R.songs)
        sweep(R, R.stalls)
        c, g, r = read_law(X)
        S.law, S.law_f = c, g
        log(f"   every note's time found: the law {1e3 * c[0]:+.2f} {1e3 * c[1]:+.3f} (key - 60) {1e3 * c[2]:+.3f} (velocity - 64) ms, files {np.round(1e3 * g, 2).tolist()}; about it 5/25/50/75/95 % {np.round(1e3 * r, 1).tolist()}; "
            f"{time.perf_counter() - t:.0f} s")
        R.make()
    if R.stage < 6:
        n = 0
        while not ready(R) and n < 4 and left() > 4 * 3600 and "scale" not in o:
            R.leg(100, f"before the sweep {n}")
            n += 1
        if n < 4:
            guarded(R, "the times' sweep", times)
        else:
            log("   the times were never found well enough: the law's stay")
        done(6, "the first sweep of the times")
    if R.stage < 7:
        if not R.extra.get("late"):
            try:
                late_read(R)
            except Exception as e:
                log(f"   !! the late cells were not read: {e!r}")
            let_go(m)
            gc.collect()
            torch.cuda.empty_cache()
            try:
                late_plant(R)
            except Exception as e:
                log(f"   !! the planted late part was not tried: {e!r}")
            let_go(m)
            gc.collect()
            torch.cuda.empty_cache()
            try:
                read_notes_now(R)
            except Exception as e:
                log(f"   !! the notes were not read: {e!r}")
            let_go(m)
            gc.collect()
            torch.cuda.empty_cache()
            f, t = f"{OUT}{RUN}/go.txt", time.time()                                       # 'go': on; 'wait': no limit; nothing: on after 45 min
            log("   waiting for go.txt")
            while True:
                w = open(f).read().strip() if os.path.exists(f) else ""
                if w == "go" or w != "wait" and time.time() - t > 45 * 60:
                    break
                time.sleep(5)
            log(f"   on to leg 2 ({'go.txt' if w == 'go' else 'nothing heard in 45 min'})")
            R.extra["late"] = True
            R.save()
        R.leg(150, "leg 2", stall=True)
        done(7, "leg 2")
    if R.stage < 8:
        def f():
            scan_top(R)
            R.make()
        guarded(R, "the second tuning scan", f)
        done(8, "the second tuning scan")
    if R.stage < 9:
        kept, gain = R.extra.get("the times' sweep", (False, 0.0))
        if not (kept and gain > 0.01) and "scale" not in o:
            log(f"   no second sweep: the first {'lowered the stall windows by ' + format(100 * gain, '.1f') + ' % only' if kept else 'was not kept'}")
        elif left() > 2.5 * 3600 and ready(R) or "scale" in o:
            guarded(R, "the second sweep", times)
        done(9, "the second sweep of the times")
    if R.stage < 10:
        why = R.leg(100000, "the last leg", until=until, stall=True)
        y = torch.load(f"{OUT}{RUN}/best.pt", weights_only=False)
        log(f"== ended ({J.F.now()}) by the {why}: step {R.step}, the best read {min(R.reads):.5f} (best.pt, step {y['step']}) ==")
        done(10, "the last leg")


def cmd_more(o, log):
    """Step 5b (brief_faults.txt 4): train on from another run's numbers (from=mm1/best) with the mends (switches()), everything free under its priors, the windows and their found times as
    that run had them: legs of at most 150 steps, each ending at a stall of the stall windows (the last 100 steps lowering them by under 1 %); the run ends at the first leg that stalls, or at the
    clock (until=, a ceiling). check=X: if the stall windows are not under X after the first 100 steps, the run stops and says so. Restarts go on from last.pt."""
    import datetime
    switches(o, log)
    S = begin()
    P.RUN = RUN
    m = S.numbers(log=log)
    m.tunable = np.zeros(len(m.keys), bool)
    R = Run(S, m, log, o)
    until = datetime.datetime.fromisoformat(o["until"]).timestamp()
    z = f"{OUT}{RUN}/last.pt"
    small = None
    if "windows" in o:                                                                     # a smoke test: N of the windows, two for the stall
        small = np.linspace(0, len(R.train) - 1, int(o["windows"])).astype(int)
    if os.path.exists(z):
        R.load(torch.load(z, weights_only=False))
        log(f"== goes on ({J.F.now()}) from step {R.step} ==")
    else:
        y = torch.load(f"{OUT}{o['from']}.pt", weights_only=False)
        R.load(y)
        R.step, R.stage, R.hist, R.reads, R.doing, R.extra = 0, 0, [], [], None, dict(R.extra, late=True, early=True, late_soft=True)
        for q in ("frozen", "leg", "checked"):                                             # the other run's own legs and freeze (by its step numbers) are not this run's
            R.extra.pop(q, None)
        with torch.no_grad():
            if o.get("ring_from"):                                                         # the ring's numbers and h.damp from another save (the designer: mm1's stage4.pt, the ring learnt while its
                y4 = torch.load(f"{OUT}{o['ring_from']}.pt", weights_only=False)          # coincidences were intact), which are also their priors' centres; frozen for the first ring_freeze steps
                names = [k for k in m.t if k.startswith("ring.")] + ["h.damp"]
                for k in names:
                    m.t[k].copy_(y4["t"][k].to(m.t[k]))
                    if k.startswith("ring."):
                        m.at0[k] = y4["t"][k].to(m.t[k]).clone()
                m.h0["damp"] = y4["t"]["h.damp"].to(m.t["h.damp"]).clone()
                log(f"   the ring's numbers and h.damp from {o['ring_from']}.pt (step {y4['step']}), their centres there")
            if o.get("ring0") == "1":                                                      # the ring's numbers and h.damp back at that run's start (the Steinway's and m1's)
                for k in m.t:
                    if k.startswith("ring.") and k in m.at0:
                        m.t[k].copy_(m.at0[k])
                m.t["h.damp"].copy_(m.h0["damp"])
                log(f"   the ring's numbers and h.damp at their start (h.damp {m.h0['damp'].tolist()})")
            if "ring_freeze" in o:                                                         # no step for them before step ring_freeze, by step number (kept in the save)
                R.extra["frozen"] = ([k for k in m.t if k.startswith("ring.")] + ["h.damp"], int(o["ring_freeze"]))
                log(f"   no step for {R.extra['frozen'][0]} before step {R.extra['frozen'][1]}")
            if o.get("tuning") == "fixed":                                                 # the owner: a concert piano's tuning is the Steinway's; every key's cents and log B at 0, no step;
                m.t["x.cents"].zero_()                                                     # each recording's pitch (h.cents) stays free
                m.t["x.strc"].zero_()
                m.tunable = np.zeros(len(m.keys), bool)
                R.extra["fixed"], R.extra["pitch_free"] = ["x.cents", "x.strc"], True
                log("   the keys' tuning fixed at 0 (the Steinway's); the files' pitch free")
            if o.get("tune0"):                                                             # the tuning at the mean of that run's reads from step tune0 on, its prior's centre as it was
                fs = sorted(f for f in os.listdir(f"{OUT}{o['from'].split('/')[0]}") if f.startswith("read") and int(f[4:-3]) >= int(o["tune0"]))
                for k in ("x.cents", "x.strc"):
                    m.t[k].copy_(torch.stack([torch.load(f"{OUT}{o['from'].split('/')[0]}/{f}", weights_only=False, map_location="cpu")["t"][k] for f in fs]).mean(0).to(m.t[k]))
                log(f"   the tuning at the mean of {len(fs)} reads ({fs[0]} .. {fs[-1]})")
        if o.get("reset") or (sh.ROOM_FADES and "h.bank" not in y["t"]):                  # (2026-12-18: a save that has its bank keeps it)
            reset_room(R, y, torch.load(f"{OUT}{o['reset']}.pt", weights_only=False) if o.get("reset") else None, log)
        if small is not None:
            R.train, R.stall = [R.train[j] for j in small], R.stall[:2]
        log(f"== more ({J.F.now()}): {json.dumps(o)}; from {o['from']}.pt (its step {y['step']}); {len(R.train)} windows, {len(R.stall)} for the stall; priors {m2.PRIOR_SD | SD_T | sh.SD} ==")
    if LATE_HOLD:                                                                          # the late noise's sd: all its knots 10 dB up cost LATE_HOLD a cell
        n = int(m.at0["late.ns"].numel())
        sh.LATE_SD = math.sqrt(n * 100 / 2 / (LATE_HOLD * R.wall()))
        log(f"   the late strike noise held: {n} numbers, sd {sh.LATE_SD:.3f} dB (10 dB up on all costs {LATE_HOLD} a cell; the weight of the training windows {R.wall():.4g})")
    R.make(remap=True)
    if not R.reads:
        v0 = R.read([])
        R.reads.append(v0)
        R.save("best")
        R.save()
        R.save("read0")
        log(f"   the stall windows at the start, the mends on: {v0:.5f}")
    k = int(R.extra.get("leg", 0))
    while True:
        if time.time() > until:
            log("   stopped at the clock (the ceiling)")
            break
        if "check" in o and R.step >= 200 and not R.extra.get("checked"):             # the designer, 2026-12-17: not under it by step 200: say so (check200.txt) and go on
            R.extra["checked"] = True
            R.save()
            best = min([v for st_, _, v, _ in R.hist if 0 < st_ <= 200] or [9.0])
            if best >= float(o["check"]):
                log(f"!! the stall windows not under {float(o['check']):.4f} by step 200 (best {best:.5f}): going on, as the designer asks")
                open(f"{OUT}{RUN}/check200.txt", "w").write(f"not under {o['check']} by step 200: best {best:.5f}\n")
        why = R.leg(50 if k == 0 else 150, f"leg {k}", stall=True, until=until, after=int(o.get("stall_after", 0)), every=int(o.get("every", 50)),
                    only=tuple(o["only"].split(",")) if o.get("only") else None)        # only=h.gain,h.col,..: no step for the other numbers (brief_mm4.txt's baseline)       # (the first 50 steps so that a leg ends at step 200, where check is read)
        k += 1
        R.extra["leg"] = k
        R.doing = None
        R.save()
        log(f"   -- leg {k - 1} ended by {why} at step {R.step} ({clock()}, {(R.spent + time.perf_counter() - R.t0) / 3600:.1f} h so far); the best read {min(R.reads):.5f}")
        if why in ("stall", "clock"):
            break
    y = torch.load(f"{OUT}{RUN}/best.pt", weights_only=False)
    if KEYLEVEL:                                                                           # brief_even.txt D2, at the end: best.pt levelled, as best_level.pt
        R.load(y)
        level(R.S, R.m, log)
        R.save("best_level")
    log(f"== ended ({J.F.now()}): step {R.step}, the best read {min(R.reads):.5f} (best.pt, step {y['step']}) ==")
    open(f"{OUT}{RUN}/done.txt", "w").write("ended\n")


# ---------------------------------------------------------------- the keys' evenness (brief_even.txt D2, D3; switches keyplace=1, keylevel=N)

KEYLEVEL = 0
F64 = torch.float64
EVEN_VELS = (40, 70, 100)                                                                 # MIDI velocities and the three windows after the hammer, as scratch/keys_even/level_solve.py
EVEN_WIN = ((0.0, 0.1, False), (0.0, 1.0, True), (1.0, 1.9, False))                        # (from, to s, A-weighted)
EVEN_HOLD, EVEN_GAP = 2.0, 1.0                                                             # each key held 2 s, the next 1 s after its key-up, ten keys a window: as render.py strikes them
EVEN_S = np.array([[1.207, 1.111, 1.046], [1.339, 1.190, 1.105], [2.701, 2.388, 2.222]])   # [window, velocity] dB: Pianoteq's Steinway's rms distance to its neighbours' line (run: scratch/even/ref.out)


def a_weight(f):
    """A-weighting as a power factor, 0 dB at 1 kHz (scratch/keys_even/measure.py's)."""
    f2 = np.maximum(np.asarray(f, float), 1.0) ** 2
    ra = (12194.0 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2))
    return ra ** 2 / (10 ** (-2.0 / 10))


def made_song(S, notes, name):
    """The song of MIDI notes [n, 4] (key, on, off s, MIDI velocity), the pedals up, in a window of M.DUR s from 0, nothing recorded (its head made as stereo_play.midi_windows makes one)."""
    import tempfile
    d = tempfile.mkdtemp(prefix="keylevel_")
    os.makedirs(d + "/midi")
    pid_ = f"SCENE--AUDIO_18_{name}--1"                                                   # file 18's gain, colour and pitch (set to nothing by key_levels but the pitch)
    z = dict(notes=np.asarray(notes, float))
    for q in ("sustain", "sostenuto", "soft"):
        z[q + "_t"], z[q + "_v"] = np.zeros(1), np.zeros(1)
    np.savez(d + f"/midi/{pid_}.npz", **z)
    was = M.M1
    M.M1 = d + "/"
    P.HEADS.clear()
    try:
        h = S.heads[(pid_, 0.0, S.pedal)] = P._head(S.st, pid_, 0.0, M.DUR * SR, J.BACK)
    finally:
        M.M1 = was
    S.off[(pid_, 0.0)] = np.zeros(len(h[0]))
    return S.song((pid_, 0.0, 0.0, float(M.DUR)), rec=False)


def _struck_power(s, m, p, tau):
    """([rows, len(tau)] each struck row's expected power tau s after its hammer, [rows] its A-weighting): Hall.struck's (members by weight, the modes' beats, under the curve) without the room's send."""
    R, w = s.ring, s.win
    kdb = p["kdb"][R.first, :w.Ut.shape[1]].double()
    h = torch.tensor([0.0, 0.25, 0.5, 0.75], dtype=F64, device=R.dev)
    fine = lambda a: torch.cat([(a[:, :-1, None] + (a[:, 1:] - a[:, :-1])[:, :, None] * h).reshape(len(a), -1), a[:, -1:]], 1)
    rs = w.r_s
    U, kdb = fine(w.Ut[rs]), fine(kdb)
    r0 = R.r0 * torch.exp(m.pp["dec"])[R.r_p][:, None]
    e0 = R.e0 * torch.exp(2 * m.pp["shp"][R.r_p][:, None] * w.tilt[w.r_part])
    L = m2.log_modes(e0, r0, U) + kdb * (sh.LN10 / 10)
    last = 4 * (w.nUt[rs] - 1)[:, None]
    rm = torch.where(e0 > 0, r0, torch.full_like(r0, 1e9)).min(1).values[:, None]
    C = s.hall.coh()
    t = tau[None].expand(len(L), -1).contiguous()
    j = torch.minimum(torch.clamp(torch.searchsorted(U.contiguous(), t, right=True) - 1, min=0), last)
    j1 = torch.minimum(j + 1, last)
    a, b = torch.gather(U, 1, j), torch.gather(U, 1, j1)
    u = torch.where(b > a, (t - a) / torch.where(b > a, b - a, torch.ones_like(a)), torch.zeros_like(a))
    v = torch.gather(L, 1, j) * (1 - u) + torch.gather(L, 1, j1) * u - 2 * rm * torch.clamp(t - a, min=0) * (j == last)
    bi = torch.where(t < 4.0, t / 0.010, 400 + (t - 4.0) / 0.040).long().clamp(max=C.shape[1] - 1)
    return torch.exp(v + torch.gather(C[w.r_curve], 1, bi)), torch.as_tensor(a_weight(R.f[R.r_p.cpu().numpy()]), dtype=F64, device=R.dev)


def _body_power(s, tau):
    """([strikes, len(tau)], the same A-weighted): each strike's body pulse's mean power tau s after its hammer (the evaluator's events: spectrum by its modes, the rise, the strike's gain curve)."""
    w, e = s.win, s.win.ev_src
    dev = tau.device
    a = torch.polar(10 ** (e["db"][:w.S] / 20), e["ph"][:w.S])                              # [strikes, M]
    tb = tau[None] + torch.as_tensor(w.ham_s - (e["t"][:w.S] - w.on), dtype=F64, device=dev)[:, None]     # the body's own time: hammer + tau less its event's time
    out, outA = [], []
    wa = torch.as_tensor(np.sqrt(a_weight(np.abs(e["f"].cpu().numpy()))), dtype=F64, device=dev)
    for i in range(w.S):
        t = tb[i].clamp(min=0)
        E = torch.exp(torch.complex(-e["rate"][:, None] * t[None], ev.TWO_PI * e["f"][:, None] * t[None]))         # [M, nt]
        g = (1 - torch.exp(-t / e["tau"][i])) ** max(sg.FORM["rise"], 0)
        if e["bc"] is not None:
            kt = torch.as_tensor(sg.BODY_KT, dtype=F64, device=dev)
            jj = torch.clamp(torch.searchsorted(kt, t, right=True) - 1, 0, len(kt) - 2)
            uu = torch.clamp((t - kt[jj]) / (kt[jj + 1] - kt[jj]), 0, 1)
            g = g * 10 ** ((e["bc"][i, jj] * (1 - uu) + e["bc"][i, jj + 1] * uu) / 20)
        on = (tb[i] >= 0).double()
        out.append((a[i] @ E).abs() ** 2 / 2 * g ** 2 * on)
        outA.append(((a[i] * wa) @ E).abs() ** 2 / 2 * g ** 2 * on)
    return torch.stack(out), torch.stack(outA)


def key_levels(S, m, vels=EVEN_VELS, log=None, only=None, colour=True, noise=True, wins=None, noise_only=False):
    """[window, velocity, key] dB, brief_even.txt D3 as corrected (the designer, 2026-12-19, after C1: the audio judges, and it passes with them): every key alone as the player plays it, with
    the colour the player plays (file 18's h.gain and h.col) and the strike's noise; colour=False, noise=False: D3 as first written (its velocity map; no h.gain, h.col, h.kd, floor, room or ring; the undamped keys' ring of other
    strings left out), the expected power of its partials and its body in each of EVEN_WIN after the hammer, no gradient. With colour=False it depends on no h number but h.vel (the map) and h.cents (the pitch); with it, also on h.gain and h.col.
    Not D3 (checks): colour, file 18's gain and colour on (as the engine plays them today); noise, the strike's noise's expected power added (its variances times each band's share of white noise);
    noise_only: that noise alone; wins: other windows than EVEN_WIN, [(from, to s, A-weighted)]."""
    wins = EVEN_WIN if wins is None else wins
    noise = noise or noise_only
    dev, keys = S.dev, sorted(S.st)
    out = np.zeros((len(wins), len(vels), len(keys)))
    tau = torch.arange(0.0, max(b for _, b, _ in wins), 0.0005, dtype=F64, device=dev)
    was = {q: m.h[q].detach().clone() for q in (("kd",) if colour else ("gain", "col", "kd")) if q in m.h}
    if noise:
        n_ = 1 << 15
        G2 = sg.band_gains(np.fft.rfftfreq(n_, 1 / SR)) ** 2
        sh_n = torch.as_tensor(G2.mean(1), dtype=F64, device=dev)
        sh_nA = torch.as_tensor((G2 * a_weight(np.fft.rfftfreq(n_, 1 / SR))[None]).mean(1), dtype=F64, device=dev)
    vel_was = S.vel
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            for q in was:
                m.h[q].zero_()
            S.vel = m.mapped(np.arange(1, 128)).cpu().numpy()
            for j, v in enumerate(vels):
                for g0 in range(0, len(keys), 10):
                    ks = keys[g0:g0 + 10]
                    if only is not None and not set(ks) & set(only):                       # (a check's few keys: only their groups; the rest stay 0)
                        continue
                    s = made_song(S, [(k, 0.5 + (EVEN_HOLD + EVEN_GAP) * i, 0.5 + (EVEN_HOLD + EVEN_GAP) * i + EVEN_HOLD, v) for i, k in enumerate(ks)], f"keylevel_{v}_{g0}").to(dev).place(m)
                    p, _, nz, _ = s.rows(m)
                    w = s.win
                    Pr, A = _struck_power(s, m, p, tau)
                    Ps = torch.zeros(w.S, len(tau), dtype=F64, device=dev).index_add_(0, w.r_s, Pr)
                    PsA = torch.zeros(w.S, len(tau), dtype=F64, device=dev).index_add_(0, w.r_s, Pr * A[:, None])
                    B, BA = _body_power(s, tau)
                    if noise_only:
                        Ps, PsA, B, BA = Ps * 0, PsA * 0, B * 0, BA * 0
                    if noise:                                                              # the strikes' noise events (the first list): its variance at tau after the hammer
                        te, var, kn = nz[0]
                        k = torch.as_tensor(kn, dtype=F64, device=dev)
                        full = torch.nn.functional.pad(var.double(), (1, 1))                # [S, NB, knots]
                        sn = tau[None] - torch.as_tensor(np.asarray(te) - (w.on + w.ham_s), dtype=F64, device=dev)[:, None]
                        jj = torch.clamp(torch.searchsorted(k, sn.contiguous(), right=True) - 1, 0, len(k) - 2)
                        uu = ((sn - k[jj]) / (k[jj + 1] - k[jj])).clamp(0, 1)
                        inside = ((sn >= k[0]) & (sn <= k[-1])).double()
                        V = (torch.gather(full, 2, jj[:, None].expand(-1, full.shape[1], -1)) * (1 - uu[:, None]) + torch.gather(full, 2, (jj + 1)[:, None].expand(-1, full.shape[1], -1)) * uu[:, None]) * inside[:, None]
                        B, BA = B + torch.einsum("sbt,b->st", V, sh_n), BA + torch.einsum("sbt,b->st", V, sh_nA)
                    for n, (a, b, aw) in enumerate(wins):
                        k_ = (tau >= a) & (tau < b)
                        x = ((PsA + BA) if aw else (Ps + B))[:, k_].mean(1).cpu().numpy()
                        for i in range(w.S):
                            out[n, j, keys.index(int(w.key[i]))] = 10 * np.log10(max(x[i], 1e-300))
                    let_go(m)
                    s.to("cpu")
                    for q in [q for q in S.heads if q[0].startswith("SCENE--AUDIO_18_keylevel")]:
                        del S.heads[q]
    finally:
        with torch.no_grad():
            for q, v in was.items():
                m.h[q].copy_(v)
        S.vel = vel_was
    if log:
        log(f"   the keys alone: {len(vels)} velocities x {len(keys)} keys in {time.perf_counter() - t0:.0f} s")
    return out


def level_solve(L, s=None, kl=None, kd=None, kl0=None, kd0=None, sd_kl=None, sd_kd=None, knee=2.0):
    """[keys] dB, brief_even.txt D2: the shift c minimising (1 / n_terms) sum rho(d / s) + the priors' cost of the move, d = (L + c) less the line through each key's six nearest (line_w), rho quadratic to
    `knee` and linear beyond, s [window, velocity] the scales (EVEN_S); the move x.kl + c, h.kd - c, each under its prior about kl0, kd0 (sd None: none). The arithmetic of level_solve.py."""
    from scipy.optimize import minimize
    s = EVEN_S if s is None else np.asarray(s, float)
    n = L.shape[-1]
    A = np.eye(n) - sh.line_w(n)
    NT = L.shape[0] * L.shape[1]
    z = np.zeros(n)
    kl, kd, kl0, kd0 = (z if q is None else np.asarray(q, float) for q in (kl, kd, kl0, kd0))

    def f(c):
        r = (L + c) @ A.T / s[:, :, None]
        a = np.abs(r)
        val = np.where(a <= knee, r ** 2 / 2, knee * a - knee ** 2 / 2).sum() / NT
        g = (np.clip(r, -knee, knee) / s[:, :, None]).reshape(-1, n).sum(0) @ A / NT
        if sd_kl:
            val, g = val + (((kl + c - kl0) / sd_kl) ** 2).sum() / 2, g + (kl + c - kl0) / sd_kl ** 2
        if sd_kd:
            val, g = val + (((kd - c - kd0) / sd_kd) ** 2).sum() / 2, g - (kd - c - kd0) / sd_kd ** 2
        return val, g
    r = minimize(f, z, jac=True, method="L-BFGS-B", options=dict(maxiter=1000))
    return r.x, f(z)[0], r.fun


def level(S, m, log=None, s=None):
    """brief_even.txt D2 at the present numbers: the keys alone (key_levels), the solve, then x.kl + c and h.kd - c (the recording hears the same). (c [keys] dB, L [window, velocity, key] before.)"""
    t = time.perf_counter()
    L = key_levels(S, m, log=log)
    T = lambda q: q.detach().cpu().numpy()
    c, f0, f1 = level_solve(L, s, kl=T(m.x["kl"]), kd=T(m.h["kd"]), kl0=T(m.at0["x.kl"]) if "x.kl" in getattr(m, "at0", {}) else None, kd0=T(m.h0["kd"]),
                            sd_kl=None if math.isinf(m2.PRIOR_SD.get("x.kl", math.inf)) else m2.PRIOR_SD["x.kl"], sd_kd=sh.SD["h.kd"])
    with torch.no_grad():
        m.x["kl"] += torch.as_tensor(c, dtype=F64, device=m.dev)
        m.h["kd"] -= torch.as_tensor(c, dtype=F64, device=m.dev)
    if log:
        log(f"   the keys levelled: the solve's cost {f0:.3f} -> {f1:.3f}; the shift sd {c.std():.2f} dB ({c.min():+.1f} .. {c.max():+.1f}); {time.perf_counter() - t:.0f} s")
    return c, L


# ---------------------------------------------------------------- afterwards: the judge and the listening set

STATES = ("before its strike", "held, pedal up", "held, pedal down", "a string struck again", "after the key-up", "after the pedal's lift", "nothing followed")
TAU = (0, .01, .02, .04, .08, .16, .32, .64, 1.28, 99)


def set_state(S, m, z):
    """The session and the numbers as a saved state has them (the times of the held-out windows aside)."""
    z = other_reading(z)
    with torch.no_grad():
        for k, v in z["t"].items():
            if k in m.t:
                m.t[k].copy_(v.to(S.dev))
        for k, v in getattr(m, "law0", {}).items():                                       # a save without the freed law (FREE_LAW): the Steinway's
            if k not in z["t"] and k in m.t:
                m.t[k].copy_(v)
    for q in ("at0", "h0", "sf0"):
        setattr(m, q, getattr(m, q) | {k: v.to(S.dev) for k, v in z[q].items()})
    m.net0, m.tunable = z["net0"].to(S.dev), z["tunable"]
    S.law, S.law_f, S.pedal = z["law"], z["law_f"], z["pedal"]
    with torch.no_grad():
        S.vel = m.mapped(np.arange(1, 128)).cpu().numpy()


def loudest(s, m):
    """[ntot] the loudest strike of every cell (the window's number; -1: none)."""
    w, dev = s.win, s.gr.dev
    p = s.rows(m)[0]
    pl = s.evl.plan(p)
    par = torch.cat([w.ev_parent, w.ev_parent.new_tensor([0])])
    best, who = torch.zeros(s.gr.ntot, device=dev), torch.full((s.gr.ntot,), -1, dtype=torch.int64, device=dev)
    for g in m2._groups(p, pl, 6e6, s.gr.nf):
        _, a, f, Z = m2.strikes_out(s.evl, *m2._group(p, pl, g), False)
        v = (Z.real ** 2 + Z.imag ** 2).to(best.dtype)
        b = best.clone().scatter_reduce_(0, f, v, "amax")
        k = (v >= b[f]) & (v > best[f])
        q = par[a[k]]
        ok = q < w.S
        who[f[k][ok]] = q[ok]
        best = b
    return who


def places(s, who):
    """(what each place is, su): a place is a filter, the loudest strike there, its state and the stretch of time after it; su(v) the weighted sum of v [ntot] over every place."""
    w, dev = s.win, s.gr.dev
    t, T = torch.as_tensor(s.gr.t, device=dev), lambda a: torch.as_tensor(np.minimum(np.asarray(a, float), 1e9), device=dev)
    B = lambda a: torch.as_tensor(a, device=dev)
    i = who.clamp(min=0)
    u, rel = t - T(w.on)[i], t - T(w.land)[i]
    again = np.array([bool(((w.key == w.key[a]) & (np.abs(np.minimum(w.press, 1e9) - w.on[a]) < 0.02)).any()) for a in range(w.S)])
    pd = B(np.asarray(w.pv)[np.clip(np.searchsorted(w.pt, s.gr.t, side="right") - 1, 0, None)] >= 64)
    lift = np.asarray(w.land) > np.asarray(w.up) + 0.02
    q = torch.where(pd, 2, 1)
    q = torch.where(B(again)[i] & (u < 0.15), 3, q)
    q = torch.where(rel >= 0, torch.where(B(lift)[i], 5, 4), q)
    q = torch.where(u < 0, 0, q)
    q = torch.where(who < 0, 6, q)
    tau = torch.where((rel >= 0) & (q != 6), rel, u)
    j = torch.bucketize(tau, torch.tensor(TAU[1:-1], dtype=torch.float64, device=dev), right=True)
    k = ((torch.as_tensor(s.gr.fi, device=dev) * w.S + i) * 7 + q) * 9 + j
    on = s.w > 0
    uq, b = torch.unique(k[on], return_inverse=True)

    wt = s.w[on]                                                                           # (the song lets its weights go with the card)

    def su(v):
        return torch.zeros(len(uq), dtype=torch.float64, device=dev).index_add_(0, b, wt * v[on]).cpu().numpy()
    uq = uq.cpu().numpy()
    n = uq // 63 % w.S
    return dict(st=uq // 9 % 7, j=uq % 9, key=w.key[n], vel=w.vel0[n], soft=w.q0[n], fc=s.gr.fc[uq // 63 // w.S], W=su(torch.ones_like(s.w))), su


def judge_windows():
    """Ten windows of 30 s of the two held-out pieces, five a piece, evenly along them."""
    o = []
    for q in JUDGE:
        g = [w for w in grid_windows([q]) if w[2] == 0.0 and w[3] == M.DUR]
        o += [g[i] for i in np.linspace(0, len(g) - 1, 5).round().astype(int)]
    return o


def find_times(S, m, ws, log):
    """The held-out windows' note times by the training's sweep at the numbers m."""
    R = Run(S, m, log, {})
    for w in ws:
        S.off.pop((w[0], w[1]), None)
        s = S.song(w)
        sweep(R, [s])


def cmd_judge(o, log):
    """The ten windows by the numbers untrained (the start: stage1.pt's gain, colour and room, the law's times), trained (from=best) at the law's times and at the times found, each beside its own draw.
    start=RUN/FILE: the untrained numbers from there (another run's stage1.pt); the switches (switches()) as given."""
    switches(o, log)
    S = begin()
    dev = S.dev
    m = S.numbers()
    m.tunable = np.zeros(len(m.keys), bool)
    d = OUT + RUN + "/"
    z1, z = torch.load(OUT + o["start"] + ".pt" if "start" in o else d + "stage1.pt", weights_only=False), torch.load(d + o.get("from", "best") + ".pt", weights_only=False)
    ws = judge_windows()[:int(o.get("n", 10))]
    con = lambda r: r - torch.log(r) - 1
    log(f"== judge ({J.F.now()}): {o.get('from', 'best')}.pt (step {z['step']}, stage {z['stage']}); {len(ws)} windows of 17--3 and 18--2 ==")
    P_ = [None] * len(ws)
    for nm in ("found", "given", "start"):
        set_state(S, m, z1 if nm == "start" else z)
        S.off = {}
        if nm == "found" and o.get("times"):                                              # times=RUN: that run's found times (its times_judge.npz), not found again (brief_mm4.txt 4)
            y = np.load(OUT + o["times"] + "/times_judge.npz")
            S.off = {(k.rsplit("@", 1)[0], float(k.rsplit("@", 1)[1])): y[k] for k in y.files}
            assert all((w[0], w[1]) in S.off for w in ws), "that run's times do not cover these windows"
            log(f"   the found times: {o['times']}'s")
        elif nm == "found":
            find_times(S, m, ws, log)
            np.savez(d + "times_judge.npz", **{f"{p}@{t}": v for (p, t), v in S.off.items()})
        for i, w in enumerate(ws):
            s = S.song(w).to(dev).place(m)
            part = {}
            with torch.no_grad():
                E, b = s.whole(m, parts=part)
                E = E + s.fl
                if P_[i] is None:                                                          # the places are the trained model's, the same for all three
                    pl, su = places(s, loudest(s, m))
                    P_[i] = (dict(pl, A=su(s.A)), su)
                r, su = P_[i]
                D = S.cells.levels(s.draw(m, np.random.default_rng([i, 0, 7])))
                W = float(s.w.sum())
                r.update({f"E_{nm}": su(E), f"D_{nm}": su(D), f"N_{nm}": su(part["noise"] + s.fl), f"R_{nm}": su(part["room"]), f"cA_{nm}": su(con(s.A / E)), f"cD_{nm}": su(con(D / E)),
                          f"c_{nm}": float(m2.patch_cost(s.full, s.A, E, b)) / W, f"cd_{nm}": float(m2.patch_cost(s.full, D, E, b)) / W})
            let_go(m)
            s.to("cpu")
            log(f"   {nm}, window {i} ({w[0][-12:]} {w[1]:g} s, {s.win.S} strikes): the cost {r['c_' + nm]:.4f} (its draw {r['cd_' + nm]:.4f})")
            del E, b, D, part
            torch.cuda.empty_cache()
    for i, (r, _) in enumerate(P_):
        np.savez(d + f"judge_{i}.npz", **r)
    R = [r for r, _ in P_]
    C_ = {k: np.concatenate([r[k] for r in R]) for k in R[0] if np.ndim(R[0][k])}
    dB = lambda x: 10 * np.log10(np.maximum(x, 1e-300))
    oc = np.clip(np.floor(np.log2(C_["fc"] / 62.5)), 0, 6)
    for nm in ("start", "given", "found"):
        E, A, D, W = C_[f"E_{nm}"], C_["A"], C_[f"D_{nm}"], C_["W"]
        snd = C_[f"N_{nm}"] / E < 0.2

        def bey(k):
            k = k & snd
            return f"{math.sqrt(max(((dB(A / E)[k] ** 2 - dB(D / E)[k] ** 2) * W[k]).sum() / W[k].sum(), 0)):.2f} ({(dB(A / E)[k] * W[k]).sum() / W[k].sum() - (dB(D / E)[k] * W[k]).sum() / W[k].sum():+.1f})" if k.sum() > 30 else "-"
        al = np.ones(len(W), bool)
        log(f"== {nm}: the cost {np.mean([r['c_' + nm] for r in R]):.4f} (its draws {np.mean([r['cd_' + nm] for r in R]):.4f}); IS a cell {C_['cA_' + nm].sum() / W.sum():.3f} ({C_['cD_' + nm].sum() / W.sum():.3f}); dB beyond a draw "
            f"(recording less model, against a draw's): {bey(al)}; the room's share of the level {100 * C_['R_' + nm].sum() / E.sum():.0f} %")
        log("   by state: " + "; ".join(f"{STATES[q]} {bey(C_['st'] == q)}" for q in range(7)))
        log("   by octave from under 125 Hz: " + "; ".join(bey(oc == q) for q in range(7)))
        log("   by key 21-39 / 40-51 / 52-63 / 64-75 / 76-87 / 88-108: " + "; ".join(bey((C_["key"] >= a) & (C_["key"] < c)) for a, c in ((21, 40), (40, 52), (52, 64), (64, 76), (76, 88), (88, 109))))
        hd = np.isin(C_["st"], (1, 2, 3))
        log(f"   by time after the strike {[1e3 * t for t in TAU[:-1]]} ms on: " + "; ".join(bey(hd & (C_["j"] == q)) for q in range(9)))
        log(f"   the soft pedal up / 1-63 / down: {bey(C_['soft'] == 0)}; {bey((C_['soft'] > 0) & (C_['soft'] < 0.5))}; {bey(C_['soft'] >= 0.5)}")


def excerpts():
    """Five windows of the held-out pieces from their MIDI: the driest with the pedal up, the most pedalled, the most under the soft pedal, the loudest of 17--3, the loudest of both, each with 60 strikes or more and none twice."""
    o, take = [], {}
    for q in JUDGE:
        z = np.load(ROOT + f"midi/{pid(q)}.npz")
        N, t = z["notes"], np.arange(0, duration(pid(q)), 0.02)
        at = lambda a, b: np.where(np.searchsorted(a, t, side="right") > 0, b[np.maximum(np.searchsorted(a, t, side="right") - 1, 0)], 0) if len(a) else np.zeros(len(t))
        su, so = at(z["sustain_t"], z["sustain_v"]), at(z["soft_t"], z["soft_v"])
        for w in grid_windows([q]):
            k, n = (t >= w[1]) & (t < w[1] + 30), (N[:, 1] >= w[1]) & (N[:, 1] < w[1] + 30)
            if w[2] == 0 and n.sum() >= 60:
                o.append((w, (su[k] >= 40).mean(), (so[k] >= 64).mean(), np.sort(N[n, 3])[-40:].mean(), int(n.sum())))
    for nm, f in (("dry, the pedal up", lambda x: -x[1]), ("heavily pedalled", lambda x: x[1] - x[2]), ("the soft pedal down", lambda x: x[2]), ("loud, for the Mozart", lambda x: x[3] - 1000 * (x[0][0] != pid((17, 3)))), ("the loudest", lambda x: x[3])):
        take[nm] = max((x for x in o if x[0] not in [y[0] for y in take.values()]), key=f)
    return take


def cmd_listen(o, log):
    """samples/<out>/ from runs/spec_music2/<run>/<from>.pt (listen()); the switches (switches()) as given."""
    switches(o, log)
    S = begin()
    m = S.numbers()
    m.tunable = np.zeros(len(m.keys), bool)
    listen(S, m, torch.load(f"{OUT}{RUN}/{o.get('from', 'best')}.pt", weights_only=False), log, f"samples/{o.get('out', RUN)}/")


def listen(S, m, z, log, D, note="", sweep_=None, even=None):
    """Five excerpts, the recording's (L + R) / 2 and the model's one draw with its room and floor; the notes at the times found (z's numbers; before the run has looked for times: at its law); one common gain; then
    every file as written against the recording by band and by time around the strikes, with a known bad one beside them."""
    set_state(S, m, z)
    even = os.path.exists(f"{OUT}{RUN}/even.txt") if even is None else even                # the room evened in playback (spec_maestro.Even): put on by hand once its checks have passed
    sweep_ = z["stage"] >= 6 if sweep_ is None else sweep_
    S.off = {}
    os.makedirs(D, exist_ok=True)
    E = excerpts()
    if sweep_:
        find_times(S, m, [x[0] for x in E.values()], log)
    Y, key = [], []
    for i, (nm, (w, su, so, v, n)) in enumerate(E.items()):
        s = S.song(w).to(S.dev).place(m)
        rec = channels(sf.read(ROOT + f"audio/{w[0]}.flac", start=int(round(w[1] * SR)), frames=M.DUR * SR, dtype="float64", always_2d=True)[0])      # TWO: both, read as the mean of their powers
        Y.append((rec, s.draw(m, np.random.default_rng([i, 17]), even=even), np.sort(s.win.on[(s.win.on > 0) & (s.win.on < 29.5)])))
        let_go(m)
        s.to("cpu")
        key.append(f"excerpt{i + 1}: {nm}: {w[0].split('AUDIO_')[1]}, {w[1]:.0f}-{w[1] + 30:.0f} s; {n} strikes, the forty hardest of velocity {v:.0f} on average, the sustain down {100 * su:.0f} % of the time, the soft pedal {100 * so:.0f} %")
    a = 10 ** (-1 / 20) / max(max(np.abs(x).max(), np.abs(y).max()) for x, y, _ in Y)
    pw = lambda x: x ** 2 if x.ndim == 1 else (x ** 2).mean(1)                             # a two-channel file read as the mean of its channels' powers
    edges, tw = (0, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 12001), ((-30, 0), (0, 40), (40, 150), (150, 600), (600, 2000))

    def band(x, lo, hi):
        f = np.fft.rfftfreq(len(x), 1 / SR)
        k = (f >= lo) & (f < hi)
        return np.fft.irfft(np.where(k if x.ndim == 1 else k[:, None], np.fft.rfft(x, axis=0), 0), len(x), axis=0)

    def read(x, on):
        r = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            y = pw(band(x, lo, hi))
            row = [y.sum()]
            for p, q in tw:
                i = np.concatenate([np.arange(int(t * SR) + int(p * SR / 1000), int(t * SR) + int(q * SR / 1000)) for t in on])
                row.append(y[i[(i >= 0) & (i < len(y))]].sum() + 1e-300)
            r.append(row)
        return np.array(r)
    for i, (rec, y, on) in enumerate(Y):
        for nm, v in (("recording", rec), ("model", y)):
            sf.write(D + f"excerpt{i + 1}_{nm}.wav", v * a, SR, subtype="PCM_24")
        r, g = (sf.read(D + f"excerpt{i + 1}_{nm}.wav")[0] for nm in ("recording", "model"))
        F_ = {"model": g}
        if i == 0:
            h = band(np.random.default_rng(5).standard_normal(len(g)), 4000, 8000)
            F_["known bad (a hiss 9 dB over its own 4-8 kHz)"] = g + h * np.sqrt(np.mean(band(g, 4000, 8000) ** 2) / np.mean(h ** 2)) * 10 ** (9 / 20)
        for nm, v in F_.items():
            d = 10 * np.log10(read(v, on) / read(r, on))
            log(f"   excerpt{i + 1} {nm} over the recording, dB: whole {10 * np.log10(pw(v).sum() / pw(r).sum()):+.1f}, the peak {20 * np.log10(np.abs(v).max() / np.abs(r).max()):+.1f}; by band (whole | around the strikes {tw} ms): "
                + "; ".join(f"{e} {x[0]:+.1f} | " + " ".join(f"{q:+.1f}" for q in x[1:]) for e, x in zip(edges[:-1], d)))
    open(D + "what.txt", "w", encoding="utf-8").write(
        "MAESTRO's Yamaha (Recital17-19 of 2018) in one channel, pieces the model never trained on. excerptN_recording.wav: the recording, (L + R) / 2. excerptN_model.wav: the model: its keys started from the Steinway's\n"
        "single notes and were taught by ten other pieces of this session; one random draw, with the room and the floor it learnt" + (", the room without a chance colour of its own" if even else "") + ", nothing recorded replayed; " + ("its notes at the times it found." if sweep_ else "its notes at the law's times.") + "\n" + (note + "\n" if note else "") +
        f"One gain for all the files ({20 * np.log10(a):+.1f} dB). Run {RUN}, step {z['step']}.\n\n" + "\n".join(key) + "\n")
    log("   " + D + ": " + "; ".join(key))


if __name__ == "__main__":
    cmd, opt_ = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    RUN = opt_.get("run", "mm_scratch")
    os.makedirs(OUT + RUN, exist_ok=True)
    globals()["cmd_" + cmd](opt_, C.logger(OUT + RUN + "/log.txt"))

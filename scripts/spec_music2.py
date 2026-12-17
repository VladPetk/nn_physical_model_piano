"""Step 3 of the loss redesign: the Steinway's music from generated notes (pianonn/spec_music2.py, pianonn/spec_cost.py). runs/spec_music2/<run>/.

    python scripts/spec_music2.py time notes=d_r7 run=time1        # 20 training steps timed on the card, with the parts' shares and the memory; nothing is kept
    python scripts/spec_music2.py plant notes=d_r7 run=plant1 [table=0.3]   # the planted piano through the same loop (it sets the tables' prior)
    python scripts/spec_music2.py train notes=d_r7 run=m1 [minutes=180] [hold=net]   # step D: until the stall windows' cost stalls
    python scripts/spec_music2.py judge notes=d_r7 run=untrained   # the ten test windows by the model as it stands (from=FILE: trained numbers): judge_<i>.npz on the old judge's places
    python scripts/spec_music2.py report run=untrained             # the tables beside today's model and N2b_on (CPU)

The windows: spec_music.windows() (ten, test), spec_judge.training(46): the first forty train, the last six are for the stall read. The render with the resonance.
"""
import gc
import json
import math
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_gen as S_  # noqa: E402
import spec_judge as J  # noqa: E402
import spec_music as M  # noqa: E402
from spec_notes import C  # noqa: E402
from pianonn import spec_cost as sc, spec_damper as sd, spec_eval as ev, spec_gen as sg, spec_loss as sl, spec_model as sm, spec_music2 as m2  # noqa: E402

SR, OUT, LOOKS = sg.SR, "runs/spec_music2/", ("quarter", "erb", "coarse")
OLD = "runs/spec_music/net/on3/"                                                           # the old judge's reads on the same windows and places: today_L, N2b_on ..
REF = "runs/spec_music/runA/"                                                              # the places' own arrays (class, weight, the recording)


def settings(o):
    """What another piano's music changes, from the command's options; the defaults are the Steinway's. music=FOLDER: audio/ and midi/ as steinway_d_dry_music; windows_file=FILE.json: {"train": [[piece, s], ..],
    "stall": .., "test": ..} in place of the Steinway's own; gain=X: the recording times X before the floor's noise
    (the Bluethner's music was rendered at half the notes' gain: 2). floor=dB re full scale: the cost's floor (white; a real recording's own spectrum is not built)."""
    global WINDOWS, GAIN
    if "music" in o:
        M.M1 = o["music"].rstrip("/") + "/"
    if "windows_file" in o:
        WINDOWS = json.load(open(o["windows_file"]))
    if "gain" in o:
        GAIN = float(o["gain"])
    if "floor" in o:
        S_.FLOOR = m2.FLOOR_DB = float(o["floor"])


WINDOWS, GAIN = None, 1.0


def windows(which):
    if WINDOWS is not None:
        return [(str(p), float(t)) for p, t in WINDOWS[which]]
    return [(p, t) for p, t, _ in M.windows()] if which == "test" else J.training(46)[:40] if which == "train" else J.training(46)[40:]


def setup(notes, dev):
    S_.setup_scaffold()
    nums, st, _ = S_.load_any(f"{notes}/nums.pt" if "/" in notes else f"runs/spec_gen/{notes}/nums.pt", dev)
    return nums, st


class Cells:
    """A window's grid with the old engine's weights and its place in that engine's flat order (e2g: every grid cell's number there)."""

    def __init__(self, dev, T=M.DUR * SR):
        self.dev, self.T, self.looks = dev, T, [sl.Look(n) for n in LOOKS]
        self.E, self.gr = sl.Engine(self.looks, T, dev), ev.Grid(self.looks, T, dev)
        o, off = [], 0
        meta = self.E.cell_meta()
        for l in self.looks:
            for g in l.groups:
                n, nc = self.E.n // g["hop"], -(-T // g["hop"])
                for r in range(len(g["ix"])):
                    o.append(off + r * n + np.arange(nc))
                off += len(g["ix"]) * n
        self.e2g = torch.as_tensor(np.concatenate(o), device=dev)
        w = torch.as_tensor(np.concatenate([meta[i][2] for i in range(len(self.looks))]), dtype=torch.float64, device=dev)[self.e2g]
        win = np.concatenate([np.repeat(l.win[g["ix"]], -(-T // g["hop"])) for l in self.looks for g in l.groups])
        keep = (self.gr.t - win >= 0.020) & (self.gr.t + win <= T / SR - 0.020)             # spec_notes.Setup's rule
        self.w = w * torch.as_tensor(keep, device=dev)

    def levels(self, y):
        a = self.E.audio(np.asarray(y)[None])
        return torch.cat([v.reshape(-1) for li in sorted(a) for v in a[li]])[self.e2g].double()


HEADS = {}                       # what window() reads of a piece before its notes are moved: the same whenever the window is made again


def _head(st, pid, t0, T, back):
    _, S = J.strikes(pid, t0, True, back=back)
    z = np.load(M.M1 + f"midi/{pid}.npz")
    c = sd.controls(z, t0, S, T)
    sd.latch(z, t0, S, c)
    sd.snap(S, c)
    keep = np.zeros(len(S), bool)
    for i in range(len(S)):
        kd = st[int(S.key[i])].kd
        end = int(min(S.end[i], 1 << 30))
        keep[i] = S.on[i] < T and S.on[i] + kd.life(float(kd.rate.min()), end, tuple(t for t in S.after(i) if S.on[i] + t < T)) > 0
    f = lambda a: np.asarray(a, float)[keep]
    on, end, pr = f(S.on) / SR, f(S.end), np.asarray(c["press"], float)[keep, 0, 0]
    far = float(1 << 39)
    key = np.asarray(S.key)[keep].astype(int)
    up, land, press = on + f(c["up"]) / SR, np.where(end < far, on + end / SR, np.inf), np.where(pr < far, pr / SR, np.inf)
    return key, f(S.vel), on, up, land, press, (c["t"] / SR, c["v"]), f(S.soft)


def window(cells, st, pid, t0, dev, back=J.BACK, offset=None, rec=True):
    """(spec_music2.Window, the recording [T]) of piece pid from t0 s on: the strikes of the last `back` s that the old model does not call 90 dB down by the window's start. A note's time is the MIDI's
    plus its own offset: offset(pid, t0, key, on) -> [strikes] s (None: zeros); only the strike moves, its key-up and the pedal stay (at least 5 ms after it), and the same string's strike before it
    ends where the moved one lands."""
    T = cells.T
    if (pid, t0, back) not in HEADS:
        HEADS[(pid, t0, back)] = _head(st, pid, t0, T, back)
    key, vel, on, up, land, press, ped, soft = HEADS[(pid, t0, back)]
    press = press.copy()
    if offset is not None:
        d = np.asarray(offset(pid, t0, key, on), float)
        new = np.minimum(on + d, up - 0.005)
        for i in np.nonzero(np.isfinite(press))[0]:
            j = np.nonzero((key == key[i]) & (np.abs(on - press[i]) < 1e-6))[0]
            if len(j):
                press[i] = max(new[j[0]], new[i] + 0.005)
        on = new
    w = m2.Window(st, sorted(set(key.tolist())), key, vel, on, up, land, press, ped, T, dev, soft=soft)
    if not rec:
        return w, None
    y = M.audio(None, M.M1, pid, t0, 0)
    if GAIN != 1:                                                                          # the recording only: audio() has put the floor's noise on it
        x = sf.read(M.M1 + f"audio/{pid}.flac", start=int(round(t0 * SR)), frames=M.DUR * SR, dtype="float64", always_2d=True)[0][:, 0]
        y = y + (GAIN - 1) * x
    return w, y


def ring_numbers(R, dev, below=10.0):
    """The ring at its start: the knock's intake of the undamped strings as read on the single notes (scratch/spec_music2/knock_start_<notes>.npz) less `below` dB; the damped strings' and the
    pairs' at nothing: from_music() sets them."""
    n, c = m2.ring_start(R.npair, R.nkp, len(R.keys), dev), math.log(10) / 10
    f = f"scratch/spec_music2/knock_start_{NOTES.replace(chr(47), chr(95))}.npz"
    if os.path.exists(f):
        z = np.load(f)
        assert list(z["keys"]) == list(R.keys)
        T = lambda a: torch.as_tensor(np.atleast_1d(a), dtype=torch.float64, device=dev)
        low = np.array([0.0 if k > sm.LAST_DAMPER else -60.0 * c for k in R.keys])
        n.update(kg=T(z["kg"] - below * c), ks=T(z["ks"]), kk=T(z["kk"] + low), kp=T(z["kp"]))
    return n


STARTS = "scratch/spec_music2/starts/sizes.npz"                                            # what scratch/spec_music2/starts_read.py and starts_solve.py read from the training music


def from_music(m, below=10.0, path=None, log=None):
    """The silent parts at the sizes read from the music less `below` dB, per receiving key (the pairs' ring; the damped strings' knock intake, the undamped strings' stays the single notes') and per
    band and knot or body mode (the pedal's rows); nothing (-60 dB of ring, -300 of a row) where the read left nothing. No file: m as it is."""
    path = path or STARTS
    if not os.path.exists(path):
        log and log(f"   no starts read from the music ({path}): the pairs' ring, the damped strings' knock and the pedal's rows at nothing")
        return m
    z, c = np.load(path), math.log(10) / 10
    x = {n: 10 * math.log10(v) - below if v > 0 else None for n, v in zip(z["names"].tolist(), z["on"])}
    with torch.no_grad():
        m.t["ring.rg"][:] = 0.0
        for i, k in enumerate(m.keys):
            a, b = x[str(("pairs", k))], x[str(("knock", k))]
            m.t["ring.rk"][i] = (-60.0 if a is None else a) * c
            if k <= sm.LAST_DAMPER:
                m.t["ring.kk"][i] = -60.0 * c if b is None else b * c - float(m.t["ring.kg"])
        for d in (0, 1):
            for b in range(sg.NB):
                for j in range(sg.NKU):
                    v = x[str(("noise", d, b, j))]
                    m.t["ped.noise"][d, b, j] = -300.0 if v is None else v
            for b in range(m.nums.M):
                v = x[str(("body", d, b, 0))]
                m.t["ped.body"][d, b] = -300.0 if v is None else v
    log and log(f"   the starts read from the music, {below:g} dB under ({path}): {sum(v is not None for v in x.values())} of {len(x)} sizes")
    return m


def song(cells, nums, st, pid, t0, dev, rec=True, offset=None):
    w, y = window(cells, st, pid, t0, dev, offset=offset, rec=rec)
    s = m2.Song(w, cells.gr, cells.levels(y) if rec else None, cells.w, st, like=getattr(cells, "first", None))
    if not hasattr(cells, "first"):
        cells.first = m2.Song.__new__(m2.Song)                                             # what every window shares, without this window
        cells.first.__dict__.update({k: s.__dict__[k] for k in ("w", "fl", "evl", "noise", "full")})
    return s, y


NOTES = "d_r5"
LR = {"x.z": 0.1, "x.tilt": 0.05, "x.key": 0.05, "x.delay": 1e-3, "x.ham": 0.05, "x.sp": 0.03, "x.cents": 0.4, "x.strc": 0.02, "pp.dec": 0.01, "pp.dmp": 0.01, "pp.shp": 0.02, "sf.key": 0.02, "sf.part": 0.2, "sf.band": 0.2,
      "ped.body": 0.3, "ped.phase": 0.03, "ped.noise": 0.3, "ring": 0.1, "r.": 0.02, "net.": 1e-3, "n.gain": 0.3, "n.ek": 3e-3, "n.curve_w": 5e-3, "n.strike_w": 1e-3, "n.keyh_w": 1e-3, "n.curve_b": 0.01, "n.strike_b": 0.01, "n.keyh_b": 0.01, "n.bfl": 2e-3, "n.blr": 0.01}


def optimizer(m):
    g = [dict(params=[v], lr=next(LR[k] for k in sorted(LR, key=len, reverse=True) if n.startswith(k)), name=n) for n, v in m.t.items()]
    return torch.optim.Adam(g, betas=(0.9, 0.99))


def cmd_time(o, log):
    """20 steps of `per` training windows on a share q of the tiles, after two that are not counted."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    per, q, n = int(o.get("per", 4)), float(o.get("q", 0.2)), int(o.get("steps", 20))
    nums, st = setup(NOTES, dev)
    cells, sync = Cells(dev), lambda: (torch.cuda.synchronize(), time.perf_counter())[1]
    ws, t = windows("train")[:int(o.get("windows", 8))], sync()
    songs = [song(cells, nums, st, p, t0, dev)[0].to("cpu") for p, t0 in ws]
    m = m2.Numbers(nums, sorted(st), ring_numbers(songs[0].ring, dev), dev)
    log(f"== time ({J.F.now()}): notes {NOTES}, {len(songs)} windows made in {sync() - t:.0f} s; {per} windows a step, {q:g} of the tiles; free numbers {sum(v.numel() for v in m.t.values())}; "
        f"both networks in; no priors in the cost; the pairs' ring and the pedal rows at nothing ==")
    for s in songs:
        s.to(dev).place(m).to("cpu")
    s = songs[0]
    log(f"   window 0: strikes {s.win.S}, members {len(s.win.member_w)}, rows {len(s.win.row)}, knots a strike median {int(np.median(s.win.nU))}; memory {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    for s in songs[:int(o.get("each", 3))]:                                               # one window's parts, every cell and the share
        ev.PROF, ti = None, []
        a = sync()
        s.to(dev)
        ti.append(f"to the card {sync() - a:.2f} s")
        torch.cuda.reset_peak_memory_stats()
        a = sync()
        s.whole(m)
        ti.append(f"read on every cell, no gradient: {sync() - a:.2f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        for share in (q,):
            torch.cuda.reset_peak_memory_stats()
            a = sync()
            p, Q, noise, x = s.rows(m)
            b = sync()
            det = {k: v.detach() for k, v in p.items()}
            pl = s.evl.plan(det)
            tiles = None
            if share:
                mask, up, tiles = ev.sample_tiles(s.gr, share, 0)
                pl = m2.by_tile(pl, s.gr, tiles)
            c = sync()
            En = s.noise.levels(noise)
            E, si, fl, Z = m2.strikes_parts(s.evl, p, pl, True, tiny=m2.TINY, under=En.detach() + s.fl)
            d = sync()
            e = sync()
            Er = s.ring.levels(s.ring.energy(m.ring, x, m.nums, Q, p, ctx=s.ctx.ringing(m)))
            f = sync()
            pt = s.full if not share else m2.Patches(s.gr, s.w * up)
            with torch.no_grad():
                bi = s.bias(pt, (si, fl, Z, En.detach() + m2.rest(E, fl, Z), Er.detach()))
            g = sync()
            cost = m2.patch_cost(pt, s.A, E.double() + En + Er + s.fl, bi)
            cost.backward()
            h = sync()
            ti.append(f"{'every cell' if not share else f'{share:g} of the tiles'}: rows {b - a:.2f}, plan {c - b:.2f}, strikes with the noise {d - c:.2f}, ring {f - e:.2f}, bias {g - f:.2f}, "
                      f"backward {h - g:.2f}, in all {h - a:.2f} s (terms {int((pl[3] - pl[2] + 1).sum()) / 1e6:.0f} M, outputs {len(Z) / 1e6:.0f} M, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)")
            del p, Q, E, si, fl, Z, En, Er, cost, bi, pl, noise, x, det, pt
            m.nums.cache, m.nums.kcache = {}, {}                                          # they hold the graph
        s.to("cpu")
        log(f"   window {songs.index(s)} ({s.win.S} strikes): " + "; ".join(ti))
    opt, rng, tt = optimizer(m), np.random.default_rng(0), []
    for it in range(n + 2):
        a = sync()
        opt.zero_grad()
        tot, W = 0.0, 0.0
        for i in rng.choice(len(songs), size=min(per, len(songs)), replace=False):
            c, w = songs[i].to(dev).cost(m, q=q, seed=it * 100 + int(i))[:2]
            c.backward()
            tot, W = tot + float(c), W + w
            songs[i].to("cpu")
        for v in m.t.values():
            if v.grad is not None:
                v.grad /= W
        m.hold()
        bad = [k for k, v in m.t.items() if v.grad is not None and not torch.isfinite(v.grad).all()]
        assert not bad, bad
        opt.step()
        tt.append(sync() - a)
        log(f"      step {it}: the cost a cell {tot / W:.5f}, {tt[-1]:.2f} s")
    tt = np.array(tt[2:])
    log(f"   a step: mean {tt.mean():.2f} s, largest {tt.max():.2f} (n {len(tt)}); 600 steps {600 * tt.mean() / 3600:.2f} GPU-h, 1000 steps {1000 * tt.mean() / 3600:.2f}, the reads not in; peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


REG = ("to 0.1 s after a strike", "0.1 to 0.5 s", "later")


def regions(s):
    """[patches] a patch's region: its filter's octave (0: under 125 Hz .. 6: over 4 kHz) x 3 + how long after the last strike its middle is (REG)."""
    if not hasattr(s, "reg"):
        gr = s.gr
        on = np.sort(s.win.on)
        j = np.searchsorted(on, gr.t, side="right") - 1
        u = torch.as_tensor(np.where(j >= 0, gr.t - on[np.maximum(j, 0)], 9.0), device=gr.dev)
        since = s.full.pool(u) / s.full.W.clamp(min=1e-30)
        o = torch.clamp(torch.floor(torch.log2(gr.fc_t[s.full.pf] / 62.5)), 0, 6).long()
        s.reg = o * 3 + (since > 0.1).long() + (since > 0.5).long()
    return s.reg


def stall_read(songs, m, shares=None):
    """(the cost a cell on every cell of the songs, the same by region [7, 3], the weights [7, 3]). shares: a dict to add each part's mean share of the level to (%)."""
    c, w = np.zeros(21), np.zeros(21)
    for s in songs:
        s.to(s.gr.dev)
        with torch.no_grad():
            part = {}
            E, b = s.whole(m, parts=part)
            if shares is not None:
                for k, v in part.items():
                    shares[k] = shares.get(k, 0.0) + 100 * float((s.w * v / (E + s.fl)).sum() / s.w.sum()) / len(songs)
            pt, g = s.full, regions(s)
            r = torch.log(pt.pool(s.A)[pt.ok]) - torch.log(pt.pool(E + s.fl)[pt.ok])
            z = torch.zeros(21, dtype=torch.float64, device=r.device)
            c += z.index_add(0, g[pt.ok], pt.W[pt.ok] * (r - b[pt.ok]) ** 2 / 2).cpu().numpy()
            w += z.index_add(0, g[pt.ok], pt.W[pt.ok]).cpu().numpy()
        s.to("cpu")
    return c.sum() / w.sum(), (c / np.maximum(w, 1e-9)).reshape(7, 3), w.reshape(7, 3)


READS = []                       # the stall windows' cost at every read of the run, the first of a leg left out (it repeats the last one's numbers)


def risen(v):
    """Whether the last three reads each rose over the one before."""
    return len(v) > 3 and all(b > a for a, b in zip(v[-4:-1], v[-3:]))


OUTS = []                        # the strikes of every window that ran out of memory and was taken again on half the tiles


def one(s, m, q, seed, scale):
    """One window's part of a step: its cost and the networks' prior x scale, the gradient added to m's numbers; (the cost, its weight). Nothing of it stays on the card."""
    big = s.win.S > 600
    if s.busy() > 4 * m2.BIG:                                                              # on half the tiles from the start: the whole share does not fit
        q = q / 2
    if big:
        torch.cuda.empty_cache()
        had = {k: None if v.grad is None else v.grad.clone() for k, v in m.t.items()}

    def go(q):
        c, w = s.to(s.gr.dev).cost(m, q=q, seed=seed)[:2]
        z = c + s.ctx.prior() if s.ctx is not None else c
        (z * scale).backward()
        return float(c.detach()), w
    try:
        c, w = go(q)
    except torch.OutOfMemoryError:
        if not big:
            raise
        c = None
    if c is None:                                                                          # a window at the card's limit: the gradient as it was, the window again on half the tiles; then left out of the step
        def back():
            for k, v in m.t.items():
                v.grad = None if had[k] is None else had[k].clone()
            m.nums.cache, m.nums.kcache = {}, {}
            s.ctx.u = s.ctx.v = None
            gc.collect()
            torch.cuda.empty_cache()
        OUTS.append(s.win.S)
        back()
        try:
            c, w = go(q / 2)
        except torch.OutOfMemoryError:
            c = None
        if c is None:
            OUTS[-1] = f"{s.win.S} left out"
            back()
            c, w = 0.0, 0.0
    if s.ctx is not None:
        s.ctx.u = s.ctx.v = None
    m.nums.cache, m.nums.kcache = {}, {}                                                  # they hold the window's graph
    s.to("cpu")
    return c, w


def wobble(v):
    """The sd of a read about a line through its neighbours, from the last reads v (0 with under four): the middle of the second differences' sizes over sqrt(6) x 0.6745."""
    d = np.abs(np.diff(np.asarray(v[-8:], float), 2))
    return float(np.median(d)) / (math.sqrt(6) * 0.6745) if len(d) >= 2 else 0.0


def fit(songs, stall, m, log, per=4, q=0.2, every=50, plateau=3, halvings=2, steps=100000, budget=None, sd=None, lr=1.0, save=None, freeze=(), seed=0, state=None, only=None, need=None):
    """Adam on the piano's numbers m.t: each step `per` windows at random on a share q of their tiles, standing for all the windows, with the priors (Numbers.prior, Context.prior). Every `every` steps
    the cost a cell of the stall windows on every cell; no fall over `plateau` reads: the step halved, after `halvings` of them stopped, the best numbers put back. The knots and the networks' inputs are
    made again at every read (place()). save(m, state) at every best. budget: s. only: the groups that move, the others still. need: a fall counts only
    when it is over max(need, twice the reads' own wobble) (m1 ran 250 steps past its last real fall on falls of 1e-4). state: save()'s dict of an earlier run: its optimizer and step are gone on with."""
    sync = lambda: (torch.cuda.synchronize() if songs[0].gr.dev.type == "cuda" else None, time.perf_counter())[1]
    opt, rng, t0 = optimizer(m), np.random.default_rng(seed), sync()
    for g in opt.param_groups:
        g["lr"] = 0.0 if any(g["name"].startswith(f) for f in freeze) or (only and not any(g["name"].startswith(f) for f in only)) else g["lr"] * lr
    Wall = sum(float(s.w.sum()) for s in songs)
    it0 = 0
    if state is not None:
        opt.load_state_dict(state["opt"])
        it0 = state["step"]
        rng = np.random.default_rng([seed, it0])
    best, cuts, last, tr, hist, ref = (math.inf, None, it0), 0, it0, [], [], (math.inf, it0)
    for it in range(it0, steps + 1):
        if it % every == 0 or it == steps:
            for s in songs + stall:
                s.to(s.gr.dev).place(m).to("cpu")
            sh = {}
            v, by, _ = stall_read(stall, m, sh)
            with torch.no_grad():
                pr = float(m.prior(sd)) / Wall
            hist.append((it, np.mean(tr) if tr else float("nan"), v, pr, by))
            log(f"      step {it}: the steps' cost a cell {hist[-1][1]:.5f}, the stall windows' {v:.5f}, the prior {pr:.5f}; {sync() - t0:.0f} s; by octave from under 125 Hz ({' / '.join(REG)}): "
                + "; ".join("/".join(f"{x:.3f}" for x in b) for b in by) + "; shares of the level, %: " + ", ".join(f"{k} {x:.1f}" for k, x in sh.items())
                + (f"; taken again on half the tiles: {OUTS}" if OUTS else ""))
            OUTS.clear()
            tr = []
            if not math.isfinite(v):
                log("      not finite: stopped")
                break
            if v < best[0] - 1e-6:
                best = (v, {k: x.detach().clone() for k, x in m.t.items()}, it)
                if save:
                    save(m, dict(step=it, stall=v, opt=opt.state_dict()))
            if it > it0:
                READS.append(v)
                if risen(READS):
                    log("      the stall windows' cost has risen over three reads in a row: stopped")
                    break
            over = 1e-6 if need is None else max(need, 2 * wobble([h[2] for h in hist]))
            if v < ref[0] - over:
                ref = (v, it)
            elif it - ref[1] >= plateau * every and it - last >= plateau * every:
                if cuts >= halvings:
                    log(f"      stalled: no fall over {over:.1e} since step {ref[1]} after {cuts} halvings")
                    break
                cuts, last = cuts + 1, it
                for g in opt.param_groups:
                    g["lr"] *= 0.5
                log(f"      no fall over {over:.1e} since step {ref[1]}: the step halved ({cuts})")
            if it == steps or (budget and sync() - t0 > budget):
                log("      stopped at the budget, not at a stall")
                break
        opt.zero_grad()
        tot, W, n = 0.0, 0.0, min(per, len(songs))
        for i in rng.choice(len(songs), size=n, replace=False):
            c, w = one(songs[i], m, q, it * 100 + int(i), len(songs) / n / Wall)
            tot, W = tot + c, W + w
        (m.prior(sd) / Wall).backward()
        m.hold()
        bad = [k for k, v in m.t.items() if v.grad is not None and not torch.isfinite(v.grad).all()]
        assert not bad, bad
        opt.step()
        tr.append(tot / max(W, 1e-9))
    with torch.no_grad():
        for k, x in (best[1] or {}).items():
            m.t[k].copy_(x)
    return hist


def heard(songs, m):
    """What the struck notes' curves are worth at the current numbers, for every (key, velocity, partial) the songs play: db, the curve's mean level over its knots to 0.25 s (what a table moves), the
    key, and w, the partial's power over the cost's floor (its share of the key's sounding partials in dB over the floor; nothing under it)."""
    o = {}
    with torch.no_grad():
        for s in songs:
            m.nums.begin(s.win.pairs)
            e = (s.win.kt <= 0.25).astype(float)
            for k, v in s.win.pairs:
                if (k, v) not in o:
                    ks, c = m.nums.st[k], m.nums.at(k, v)["cdb"].cpu().numpy()
                    a, w = ks.members(v)
                    pw = np.array([(np.abs(a[:, q]) ** 2).sum(1) @ w for q in ks.modes])
                    db = c[:, :len(e)] @ e / e.sum()
                    o[(k, v)] = (db, np.maximum(10 * np.log10(pw + 1e-30) + db - m2.FLOOR_DB, 0))
    p = list(o)
    return dict(db=np.concatenate([o[q][0] for q in p]), w=np.concatenate([o[q][1] for q in p]), key=np.concatenate([[q[0]] * len(o[q][0]) for q in p]),
                vel=np.concatenate([[q[1]] * len(o[q][0]) for q in p]), partial=np.concatenate([np.arange(len(o[q][0])) for q in p]))


def cmd_train(o, log):
    """Step D: the forty training windows until the six stall windows' cost stalls; runs/spec_music2/<run>/nums.pt at every best. from=FILE: numbers to start from; hold=net,ped: groups kept still."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    nums, st = setup(NOTES, dev)
    cells = Cells(dev)
    songs, stall = ([song(cells, nums, st, p, t0, dev)[0].to("cpu") for p, t0 in windows(k)] for k in ("train", "stall"))
    m = m2.Numbers(nums, sorted(st), ring_numbers(songs[0].ring, dev), dev)
    from_music(m, log=log)
    m.prior()                                                                              # what the numbers are held at: their start
    state = None
    if "from" in o:
        state = torch.load(o["from"], weights_only=False)
        for k, v in state["t"].items():
            m.t[k].data.copy_(v.to(dev))
        state = state if o.get("resume") == "1" else None
    log(f"== train ({J.F.now()}): notes {NOTES}, {len(songs)} windows, stall on {len(stall)}; {json.dumps(o)}; priors {m2.PRIOR_SD}, networks' means {m2.NET_SD}; steps {LR} ==")
    log("   the tables' prior is my choice, not set by a plant (none is run: the owner, 2026-12-15): sd 3 dB a number and 1.5 dB from one table velocity to the next. Its ground: the notes are this piano's own, so the "
        "music should need little of them (the untrained model is 1.96 dB beyond a draw on unseen windows, releases and pedal in); another piano's needs a wider one")
    sv = lambda m, d: torch.save(dict(d, t={k: v.detach().cpu() for k, v in m.t.items()}, notes=NOTES), OUT + RUN + "/nums.pt")
    fit(songs, stall, m, log, per=int(o.get("per", 4)), q=float(o.get("q", 0.2)), every=int(o.get("every", 50)), budget=float(o["minutes"]) * 60 if "minutes" in o else None,
        lr=float(o.get("lr", 1.0)), save=sv, freeze=tuple(x for x in o.get("hold", "").split(",") if x), state=state)


ANOTHER_SD = {"table": 0.6, "step": 0.3, "pp.dec": 0.5, "pp.shp": 1.0, "x.strc": 0.7}                      # what another piano's numbers may move by (decisions: 6 dB a number of a table, the decay rates a factor e^0.5)


class Pieces:
    """The windows of another piano with their notes' times as found so far: off {(piece, t0): [strikes] s} on the given ones, law: the move expected of a note by its key and velocity (a constant,
    per key from 60, per velocity step from 64, in s): the part of a move that the piano's own hammer would explain as well."""

    def __init__(self, cells, nums, st, dev):
        self.a, self.off, self.law, self.gv, self.A = (cells, nums, st), {}, np.zeros(3), {}, {}
        self.left = []                                                                     # windows that did not fit the card in a sweep
        self.dev = dev

    def make(self, ws):
        o = []
        for w in ws:
            s = song(*self.a, *w, self.dev, rec=w not in self.A, offset=(lambda pid, t0, key, on: self.off[(pid, t0)]) if w in self.off else None)[0]
            s.pid = w
            if w in self.A:
                s.A = self.A[w]
            s.to("cpu")
            self.A[w] = s.A                                                                # the recording's levels: made once
            o.append(s)
        return o

    def expected(self, w):
        return self.law[0] + self.law[1] * (w.key - 60.0) + self.law[2] * (w.vel - 64.0)

    def sweep(self, songs, m, sd, reach=0.020, **kw):
        """Every note's time of the songs found anew (they are to be made again: make())."""
        for s in songs:
            s.to(self.dev).place(m)
            had = self.off.get(s.pid, np.zeros(s.win.S))
            if s.pid not in self.gv:
                self.gv[s.pid] = s.win.on.copy()                                           # the given times
            torch.cuda.empty_cache()
            try:
                d = m2.sweep_times(s, m, sd=sd, reach=reach, mean=self.expected(s.win) - had, **kw)
            except torch.OutOfMemoryError:                                                 # its notes stay where they are
                self.left.append((s.pid, s.win.S))
                d = np.zeros(s.win.S)
                m.nums.cache, m.nums.kcache = {}, {}
                s.to("cpu")
                torch.cuda.empty_cache()
                if s.pid not in self.off:
                    continue
            self.off[s.pid] = np.where(d == 0, had, had + d)
            s.to("cpu")

    def read_law(self, songs):
        """The law by the moves found (least absolute error by reweighting)."""
        K, V, D = (np.concatenate([f(s) for s in songs]) for f in (lambda s: s.win.key - 60.0, lambda s: s.win.vel - 64.0, lambda s: self.off.get(s.pid, np.zeros(s.win.S))))
        k = D != 0
        A, y, w = np.stack([np.ones(k.sum()), K[k], V[k]], 1), D[k], np.ones(k.sum())
        for _ in range(30):
            c = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
            w = 1 / np.sqrt(np.maximum(np.abs(y - A @ c), 2e-4))
        self.law = c
        return c, np.percentile(y - A @ c, [5, 25, 50, 75, 95])


TUNE = dict(cents=np.arange(-40, 41, 10.0), strs=np.arange(-0.9, 0.91, 0.3).round(2))       # the grid of a key's shift and stretch, about where it is
SPREAD = 18.0                    # ms: the sweep of the times is taken only when the moves it finds about their law lie this near together (5 to 95 %): the scatter of MAESTRO's note times is 14.3, and what the sweep
                                 # found with a right model was no wider (runs/spec_music2/sweep_m1); a wrong model's moves were 25 to 33


def enough(songs, least=40):
    """The fewest songs (taken greedily) in which every key is struck at least `least` times, or as often as in all of them."""
    K = np.array([np.bincount(s.win.key[s.win.on > 0].astype(int), minlength=128) for s in songs])
    need, o = np.minimum(K.sum(0), least), []
    while (need > 0).any():
        i = int(np.argmax([-1 if j in o else np.minimum(K[j], need).sum() for j in range(len(songs))]))
        o.append(i)
        need = np.maximum(need - K[i], 0)
    return [songs[i] for i in sorted(o)]


def tune(songs, m, log, sds=(15.0, 0.7), at0=None, strikes=8, keys=None, **kw):
    """Every key's shift and stretch scanned together on all its strikes in the songs (spec_music2.TuneScan, the partials' levels refitted at each point): a key moves only to a place inside the grid that gains clearly
    more than the scan's own noise with the prior in (sds: cents, log stretch), and only with `strikes` strikes or more; the others stay and are listed. keys: only these are scanned. While a piano's levels are still wrong its bass
    has no place: partials are charged least where they fill the gaps between the recording's (scratch/spec_music2/bl/edge_why.py)."""
    t = time.perf_counter()
    songs = enough(songs)
    T = m2.TuneScan(m, TUNE["cents"], TUNE["strs"], **kw)
    for s in songs:
        s.to(s.gr.dev).place(m)
        torch.cuda.empty_cache()
        try:
            T.add(s, keys=keys)
        except torch.OutOfMemoryError:
            log(f"      a window of {s.win.S} strikes left out of the scan, the card too small")
            m.nums.cache, m.nums.kcache = {}, {}
        s.to("cpu")
    z = np.zeros(len(m.keys))
    o = T.read(sds, at0 or (z, z))
    clear = {k: q["ok"] and q["why"] == "" and T.strikes[m.keys.index(k)] >= strikes for k, q in o.items()}      # a clear new place with the levels refitted
    for k, q in o.items():                                                                 # the place must gain with the levels as they are as well: a place that needs other levels waits for them
        if q["ok"] and q["why"] == "" and q["now"] <= 0:
            q.update(ok=False, why=f"only with other levels: {q['dc']:+.0f}/{q['ds']:+.2f}")
    mv = {k: q for k, q in o.items() if q["ok"] and T.strikes[m.keys.index(k)] >= strikes}
    still = {k for k, q in mv.items() if q["why"] == "already there"}                      # its place is where it is, to the grid: tuned on by the gradient only
    for k in still:
        mv[k] = dict(mv[k], dc=0.0, ds=0.0)
    np.savez(f"{OUT}{RUN}/scan_{time.strftime('%H%M')}.npz", **{f"{k}": np.array([q["dc"], q["ds"], q["gain"], q["noise"], q.get("now", 0.0), k in mv, clear[k], "edge" in q["why"]]) for k, q in o.items()})
    m.tunable = np.array([k in mv for k in m.keys])                                        # the gradient tunes only the keys that have a place (Numbers.hold)
    with torch.no_grad():
        for k, q in mv.items():
            m.t["x.cents"][m.keys.index(k)] += q["dc"]
            m.t["x.strc"][m.keys.index(k)] += q["ds"]
    c, v = (m.t["x." + n].detach().cpu().numpy() for n in ("cents", "strc"))
    log(f"   the tuning's scan ({T.strikes.sum()} strikes of {len(songs)} windows, {time.perf_counter() - t:.0f} s): {len(mv)} keys moved, by rms {np.sqrt(np.mean([q['dc'] ** 2 for q in mv.values()] or [0])):.1f} cents and "
        f"{np.sqrt(np.mean([q['ds'] ** 2 for q in mv.values()] or [0])):.2f} of log inharmonicity; now, cents/stretch (gain, its noise): " + "; ".join(f"{k} {c[m.keys.index(k)]:+.1f}/{v[m.keys.index(k)]:+.2f} ({q['gain']:.0f}, {q['noise']:.0f})" for k, q in mv.items()))
    log("      left where they were: " + "; ".join(f"{k} ({q['why'] or 'under ' + str(strikes) + ' strikes'}, {T.strikes[m.keys.index(k)]} strikes, gain {q['gain']:.0f}, noise {q['noise']:.0f})" for k, q in o.items() if k not in mv and (keys is None or k in keys)) + ("" if keys is None else f"; not scanned: the keys outside {min(keys)}-{max(keys)}"))
    return T, o


def cmd_another(o, log):
    """Another piano's music from these notes (brief_bl, the plan of 2026-12-15): the whole-piano numbers, a tuning scan, everything by gradient, the notes' times, a second scan, everything until the stall with one more
    sweep of the times on the way. After every stage runs/spec_music2/<run>/stage<k>.pt; from=K goes on after stage K. minutes=: the cap."""
    dev, T0 = torch.device("cuda"), time.perf_counter()
    torch.cuda.set_per_process_memory_fraction(0.6)
    m2.RING_CENTS = 60.0
    nums, st = setup(NOTES, dev)
    cells = Cells(dev)
    P_ = Pieces(cells, nums, st, dev)
    tr, sl_ = windows("train")[:int(o.get("windows", 1000))], windows("stall")
    n0, at, spent, hist = 0, 0, 0.0, []
    z = None
    if "from" in o:
        z = torch.load(f"{OUT}{RUN}/" + (f"stage{o['from']}.pt" if o["from"].isdigit() else f"{o['from']}.pt"), weights_only=False)      # from=nums: the best numbers of the stage under way
        P_.off, P_.law, at, spent, hist = z["off"], z["law"], z["stage"], z["spent"], z["hist"]
    songs, stall = P_.make(tr), P_.make(sl_)
    m = m2.Numbers(nums, sorted(st), ring_numbers(songs[0].ring, dev), dev, another=True)
    from_music(m, log=log)
    m.prior()
    m.tunable = np.zeros(len(m.keys), bool) if z is None or z.get("tunable") is None else z["tunable"]
    if z is not None:
        with torch.no_grad():
            for k, v in z["t"].items():
                m.t[k].copy_(v.to(dev))
    cap = float(o.get("minutes", 240)) * 60 - spent
    if "until" in o:                                                                       # until=HH:MM: the clock in place of minutes=, the next time it shows that
        import datetime
        a = datetime.datetime.now()
        b = a.replace(hour=int(o["until"][:2]), minute=int(o["until"][3:]), second=0)
        cap = (b + datetime.timedelta(days=b <= a) - a).total_seconds() + time.perf_counter() - T0
    used = lambda: time.perf_counter() - T0
    log(f"== another piano ({J.F.now()}): notes {NOTES}, {len(songs)} windows, stall on {len(stall)}; {json.dumps(o)}; made in {used():.0f} s; priors {m2.PRIOR_SD | ANOTHER_SD}, networks' means {m2.NET_SD}; steps {LR}; "
        f"free numbers {sum(v.numel() for v in m.t.values())} ==")
    kw = dict(per=int(o.get("per", 4)), q=float(o.get("q", 0.2)), sd=ANOTHER_SD)
    blob = lambda m, d: dict(d, t={k: v.detach().cpu() for k, v in m.t.items()}, notes=NOTES, off=P_.off, law=P_.law, another=True, tunable=m.tunable)
    cur = [at, int(z.get("leg", 0)) if z is not None else 0]
    sv = lambda m, d: torch.save(blob(m, dict(stage=cur[0], leg=cur[1], spent=spent + used(), hist=hist, stall=d["stall"], step=d["step"])), OUT + RUN + "/nums.pt")

    def done(k, what):
        cur[0] = k
        torch.save(blob(m, dict(stage=k, leg=cur[1], spent=spent + used(), hist=hist)), f"{OUT}{RUN}/stage{k}.pt")
        log(f"   -- stage {k} done ({what}): {(spent + used()) / 60:.0f} min so far")

    def times():
        nonlocal songs, stall
        t = time.perf_counter()
        P_.sweep(songs + stall, m, 0.0042)
        c, r = P_.read_law(songs)
        log(f"   every note's time found: the law {1e3 * c[0]:+.2f} {1e3 * c[1]:+.3f} (key - 60) {1e3 * c[2]:+.3f} (velocity - 64) ms; about it 5/25/50/75/95 %: {np.round(1e3 * r, 1).tolist()}; {time.perf_counter() - t:.0f} s")
        if P_.left:
            log(f"   not swept, the card too small (strikes): {P_.left}")
            P_.left.clear()
        songs, stall = [], []                                                              # let go first: both sets at once are too much for main memory
        songs, stall = P_.make(tr), P_.make(sl_)
        log(f"   the windows made again: {time.perf_counter() - t:.0f} s in all")
    n1, n3 = int(o.get("first", 30)), int(o.get("second", 150))

    def attack():
        """The stall windows' cost a cell in the first 40 ms after a strike (a patch by the last strike before its middle)."""
        c = w = 0.0
        for s in stall:
            s.to(dev).place(m)
            with torch.no_grad():
                E, b = s.whole(m)
                pt = s.full
                mid = pt.pool(torch.as_tensor(s.gr.t, device=dev)) / pt.W.clamp(min=1e-30)
                on = torch.as_tensor(np.sort(s.win.on), device=dev)
                j = torch.searchsorted(on, mid.contiguous(), right=True) - 1
                k = pt.ok & (j >= 0) & (mid - on[j.clamp(min=0)] < 0.04)
                r = torch.log(pt.pool(s.A)[k]) - torch.log(pt.pool(E + s.fl)[k]) - b[k]
                c, w = c + float((pt.W[k] * r ** 2).sum()) / 2, w + float(pt.W[k].sum())
            s.to("cpu")
        return c / w

    def ready():
        """Whether the times can be found at these numbers: the moves found on a quarter of the windows, about their law, within SPREAD (5 to 95 %)."""
        t, q = time.perf_counter(), songs[::4]
        had = {s.pid: P_.off.get(s.pid) for s in q}
        P_.sweep(q, m, 0.006 if not P_.law.any() else 0.0042, temper=(30, 20, 10))
        c, r = P_.read_law(q)
        for s in q:
            P_.off.pop(s.pid, None)
            if had[s.pid] is not None:
                P_.off[s.pid] = had[s.pid]
        log(f"   the moves found on {len(q)} windows: their law {1e3 * c[0]:+.2f} {1e3 * c[1]:+.3f} (key - 60) {1e3 * c[2]:+.3f} (velocity - 64) ms; about it 5/25/50/75/95 %: {np.round(1e3 * r, 1).tolist()}, "
            f"{1e3 * (r[4] - r[0]):.1f} ms wide (to sweep: under {SPREAD:g}); the stall windows' cost in the first 40 ms after a strike {attack():.3f}; {time.perf_counter() - t:.0f} s")
        return 1e3 * (r[4] - r[0]) < SPREAD
    if at < 1:
        hist.append(fit(songs, stall, m, log, steps=n1, every=n1, only=("n.gain", "x.spd"), lr=2.0, **(kw | dict(per=2))))
        log(f"   the gain {float(m.t['n.gain'].detach()):+.2f} dB, the damper's speed x {math.exp(float(m.t['x.spd'].detach())):.2f}")
        done(1, "gain and damper")
    k, swept, full = max(at, 1), bool(P_.off), o.get("tune", "1") == "1"
    if at < 2:                                                                             # the keys that have a place now; the rest after the first steps
        if full:
            tune(songs, m, log, keys=range(69, 109))
        done(2, "tuning scan")
        k = 2
    n, leg = cur[1], int(o.get("leg", 100))
    undone = int(o.get("undone", 0))                                                       # undone=1: one was undone before this start

    def value():
        for s in stall:
            s.to(dev).place(m).to("cpu")
        return stall_read(stall, m)[0]

    def guarded(what, f, back):
        """f(), undone by back() when the stall windows are worse after it than before (counted and logged; the run goes on: the levels have not followed the move yet when it is read); whether it stands."""
        nonlocal undone
        a = value()
        f()
        b = value()
        log(f"   {what}: the stall windows' cost {a:.5f} before it, {b:.5f} after" + ("" if b <= a else ": worse, undone"))
        if b > a:
            back()
            undone += 1
        return b <= a

    def one_tune():
        w = m.x["cents"].detach().clone(), m.x["strc"].detach().clone(), m.tunable.copy()

        def back():
            with torch.no_grad():
                m.x["cents"].copy_(w[0])
                m.x["strc"].copy_(w[1])
            m.tunable = w[2]
        guarded("the tuning's scan", lambda: tune(songs, m, log), back)

    def one_sweep():
        w = {k: v.copy() for k, v in P_.off.items()}, P_.law.copy()

        def back():
            nonlocal songs, stall
            P_.off, P_.law = w
            songs, stall = [], []
            songs, stall = P_.make(tr), P_.make(sl_)
        return guarded("the times' sweep", times, back)
    while used() < cap:                                                                    # legs of steps; after each the tuning once more, and the times once they can be found
        resumed, at = at >= 3 and at % 2 == 1, 0                                           # gone on from the end of a leg: first what follows it
        last = n >= 3 and swept or n >= 5                                                  # the last leg goes on until the stall
        if not resumed:
            hist.append(fit(songs, stall, m, log, steps=n3 if n == 0 else leg if not last else 100000, save=sv, seed=n + 1, budget=cap - used(), need=4e-4 if last else None, plateau=2 if last else 3, halvings=1 if last else 2, lr=float(o.get("lr", 1.0)), **kw))
            n, k = n + 1, k + 1
            cur[1] = n
            done(k, f"everything, leg {n}")
        if not resumed and (last or used() > cap - 2400 or risen(READS)):
            break
        if n <= 3 and not (resumed and o.get("scan") == "0"):                              # scan=0: go on after the scan
            one_tune()
        if not (resumed and o.get("sweep") == "0") and (not swept or n == 3) and (resumed and o.get("ready") == "1" or ready()):                               # once as soon as they can be found, once more before the last leg
            swept = one_sweep() or swept
        k += 1
        done(k, "tuning and times")
    log(f"== scans and sweeps undone for making the stall windows worse: {undone}")
    log(f"== ended: {'the notes were timed' if swept else 'the times were never found well enough: given ones throughout'}; {(spent + used()) / 60:.0f} min")


def plant_truth(m, rng):
    """Sets the planted piano's numbers in m (from its start) and says what is planted: colours +-3 dB per key and octave on the curves (under the late knots, which are held); the contact's numbers at pedal
    56-72 moved by 0.3 of contact's range; the pairs' ring 30 dB under its source with 4 dB from key to key; the damped strings' knock intake at the single notes' undamped level less 10 dB; a pedal-down
    row (noise 12 dB over the floor's variance at the first knots, six body modes at -45 dB); nothing for the pedal up: the absent part."""
    c, col = math.log(10) / 10, {}
    with torch.no_grad():
        for k, ks in m.nums.st.items():
            v = torch.as_tensor(rng.choice([-3.0, 3.0], 8), device=m.dev)
            col[k] = v
            o = torch.as_tensor(np.clip(np.floor(np.log2(np.maximum(ks.fbar, 1) / 62.5)), 0, 7).astype(int), device=m.dev)
            early = torch.as_tensor(ks.kt[0] < m2.LATE_HELD, device=m.dev)
            m.t[f"r.c{k}"][:, :, :len(early)][:, :, early] = (v[o] / 10)[:, None, None].expand(-1, m.t[f"r.c{k}"].shape[1], int(early.sum()))
        at = (m2.KNOTS >= 56) & (m2.KNOTS <= 72)
        m.t["x.z"][torch.as_tensor(at, device=m.dev)] += torch.as_tensor(np.where(m2.KNOTS[at] < 64, 2.0, -2.0), device=m.dev)      # the switch less sharp: 0.95 to 0.73, 0.05 to 0.27
        m.t["ring.rg"][:] = -30 * c
        m.t["ring.rk"][:] = torch.as_tensor(rng.normal(0, 4, len(m.keys)) * c, device=m.dev)
        low = torch.as_tensor([k <= sm.LAST_DAMPER for k in m.keys], device=m.dev)
        m.t["ring.kk"][low] = 0.0
        m.t["ped.noise"][0, 6:20, :5] = 12.0
        m.t["ped.body"][0, 5:30:5] = -45.0
    return col


def short_tails(songs, m):
    """[n] dB over the cost's floor at the first three partials of every note held under 0.15 s and let go with the pedal up, 20-100 ms after its key-up, the string not struck again by then: the model's
    expected level summed over the quarter-tone cells there (what a term that charges a sound for being there would take first: d_r5 .. d_r7's damper law, 2026-12-15)."""
    out = []
    for s in songs:
        s.to(s.gr.dev)
        w, gr = s.win, s.gr
        E, _ = s.whole(m, bias=False)
        E = E.cpu().numpy()
        for i in np.nonzero((w.up - w.on < 0.15) & (np.abs(w.land - w.up) < 2e-3) & (w.up > 0.1) & (w.up < w.T / SR - 0.2) & (w.press > w.up + 0.12) & w.damped)[0]:
            f = m.nums.st[int(w.key[i])].fbar[:3]
            fs = [int(np.argmin(np.abs(gr.fc - q))) for q in f]
            e = 0.0
            for q in set(fs):
                c = np.arange(int(np.ceil((w.up[i] + 0.02) * SR / gr.hop[q])), int((w.up[i] + 0.1) * SR / gr.hop[q]) + 1)
                e += E[gr.base[q] + np.clip(c, 0, gr.ncell[q] - 1)].mean() / float(s.fl[gr.base[q]]) if len(c) else 0.0
            out.append(10 * math.log10(e + 1e-12))
        s.to("cpu")
    return np.array(out)


def cmd_plant(o, log):
    """The planted piano through the same loop (the plan, 5.5): training windows' MIDI, the recordings replaced by the planted model's own draws (one member a strike, chance phases and noise); what comes
    back, under the tables' prior table=SD (in 10 dB: 0.3 is 3 dB). The ring and the pedal rows start 10 dB under the truth where it has them (as the music's read starts them), the absent part 10 dB
    under the planted one: it must fall. windows=8 stall=2 minutes=30."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    nums, st = setup(NOTES, dev)
    cells, n, k2 = Cells(dev), int(o.get("windows", 8)), int(o.get("stall", 2))
    tr = windows("train")
    W = ([tr[12]] + [q for i, q in enumerate(tr[::max(40 // n, 1)])])[:n] + windows("stall")[:k2]      # 12: fast staccato, notes held 30-47 ms: the release that must outlive the training
    songs = [song(cells, nums, st, p, t0, dev, rec=False)[0].to("cpu") for p, t0 in W]
    m = m2.Numbers(nums, sorted(st), ring_numbers(songs[0].ring, dev), dev)
    start, h0 = {k: v.detach().clone() for k, v in m.t.items()}, heard(songs, m)
    plant_truth(m, np.random.default_rng(5))
    truth, h1 = {k: v.detach().clone() for k, v in m.t.items()}, heard(songs, m)
    for i, s in enumerate(songs):
        s.A = cells.levels(s.to(dev).place(m).draw(m, np.random.default_rng([i, 5]), S_.FLOOR))
        s.to("cpu")
    vt, tail = stall_read(songs[n:], m)[0], short_tails(songs[:n], m)
    with torch.no_grad():
        for k, v in m.t.items():
            v.copy_(start[k])
        c = math.log(10) / 10
        m.t["ring.rg"].copy_(truth["ring.rg"] - 10 * c)
        low = torch.as_tensor([k <= sm.LAST_DAMPER for k in m.keys], device=dev)
        m.t["ring.kk"][low] = truth["ring.kk"][low] - 10 * c
        for q in ("ped.noise", "ped.body"):
            m.t[q][0] = truth[q][0] - 10.0
            m.t[q][1] = truth[q][0] - 10.0
    m.prior()
    sd = {"table": float(o.get("table", 0.3)), "step": float(o.get("table", 0.3)) / 2}
    log(f"== plant ({J.F.now()}): notes {NOTES}, {n} windows, stall on {k2}; {json.dumps(o)}; the stall windows' cost at the truth {vt:.5f} ==")
    fit(songs[:n], songs[n:], m, log, per=int(o.get("per", 4)), every=int(o.get("every", 25)), budget=float(o.get("minutes", 30)) * 60, sd=sd)
    torch.save(dict(t={k: v.detach().cpu() for k, v in m.t.items()}, truth={k: v.cpu() for k, v in truth.items()}), OUT + RUN + "/plant.pt")
    h2, d = heard(songs, m), 10 / math.log(10)
    a, b, w = h1["db"] - h0["db"], h2["db"] - h0["db"], h0["w"]
    for lo, hi in ((0, 10), (10, 30), (30, 200)):
        q = (w > lo) & (w <= hi)
        log(f"   colours, partials {lo}-{hi} dB over the floor (n {int(q.sum())}): planted {np.sqrt((a[q] ** 2).mean()):.2f} dB rms, come back {100 * (a[q] @ b[q]) / (a[q] @ a[q]):.0f} %, left wrong {np.sqrt(((a - b)[q] ** 2).mean()):.2f} dB rms")
    d_ = short_tails(songs[:n], m) - tail
    log(f"   the tails of the notes held under 0.15 s, 20-100 ms after the key-up, first three partials, fitted less the truth (n {len(d_)}): median {np.median(d_):+.1f} dB, 10-90 % {np.percentile(d_, 10):+.1f} .. {np.percentile(d_, 90):+.1f}; under by over 6 dB: {int((d_ < -6).sum())}")
    used = {k for s in songs for k in s.win.keys}
    still = [float(m.t[f"r.c{k}"].detach().abs().max()) * 10 for k in st if k not in used]
    log(f"   keys never struck: {len(still)}, the largest change {max(still, default=0):.4f} dB")
    g = torch.tensor([48.0, 56.0, 60.0, 64.0, 68.0, 72.0, 80.0])
    con = lambda t: m2.contact(dict(z=t["x.z"], tilt=t["x.tilt"], key=t["x.key"][:1] * 0), g.numpy(), torch.zeros(1, dtype=torch.long, device=dev), torch.tensor([1000.0], dtype=torch.float64, device=dev)).detach().cpu().numpy().ravel().round(2).tolist()
    log(f"   contact at pedal 48/56/60/64/68/72/80: start {con(start)}, truth {con(truth)}, fitted {con(m.t)}")
    e = lambda q: float((m.t[q] - truth[q]).mean()) * d
    rk = ((m.t["ring.rg"] + m.t["ring.rk"]) - (truth["ring.rg"] + truth["ring.rk"])).detach().cpu().numpy() * d
    log(f"   the pairs' ring by key less the truth (started 10 dB under): median {np.median(rk):+.1f} dB, rms {np.sqrt((rk ** 2).mean()):.1f}; the damped strings' knock intake {float((m.t['ring.kg'] + m.t['ring.kk'] - truth['ring.kg'] - truth['ring.kk'])[low].median()) * d:+.1f} dB")
    on = truth["ped.noise"][0] > -100
    log(f"   the pedal down's noise less the truth (started 10 under): median {float((m.t['ped.noise'][0] - truth['ped.noise'][0])[on].median()):+.1f} dB; the absent pedal-up noise against where it started: median "
        f"{float((m.t['ped.noise'][1] - truth['ped.noise'][0] + 10)[on].median()):+.1f} dB (it should fall)")


def under_floor(y, r):
    """[(band, second)] what the cost cannot see: in each second and octave band where the recording r is under the cost's floor, the render's level over the recording's (dB)."""
    o, n, h = [], SR, np.hanning(SR)
    fr, nrm = np.fft.rfftfreq(n, 1 / SR), n * (h ** 2).sum()
    for s in range(len(r) // SR):
        Y, R = (2 * np.abs(np.fft.rfft(a[s * SR:(s + 1) * SR] * h)) ** 2 / nrm for a in (y, r))
        for b in range(8):
            lo, hi = 62.5 * 2 ** b, min(125 * 2 ** b, SR / 2)
            q = (fr >= lo) & (fr < hi)
            pr = 10 * np.log10(R[q].sum() + 1e-30)
            if pr < S_.FLOOR + 10 * np.log10((hi - lo) / (SR / 2)):
                o.append((b, s, 10 * np.log10(Y[q].sum() + 1e-30) - pr, 10 * np.log10(Y[q].sum() + 1e-30)))
    return np.array(o).reshape(-1, 4)


def cmd_judge(o, log):
    """The old judge's reads for this model: per place (spec_judge.places' by today's model) the recording, the expected level, a draw's level and the IS costs; the cost that trains a window."""
    dev = torch.device(o.get("dev", "cuda"))
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    import soundfile as sf
    nums, st = setup(NOTES, dev)
    cells, name = Cells(dev), o.get("name", "gen")
    con = lambda r: r - torch.log(r) - 1
    m = None
    log(f"== judge ({J.F.now()}): {name}, notes {NOTES}, numbers {o.get('from', 'at their start')}; the ten test windows on the old judge's places; a draw: one member a strike, seed [i, 0, 7] ==")
    for i, (pid, t0) in enumerate(windows("test")):
        if "only" in o and str(i) not in o["only"].split(","):
            continue
        t = time.time()
        s, y = song(cells, nums, st, pid, t0, dev)
        if m is None:
            m = from_music(m2.Numbers(nums, sorted(st), ring_numbers(s.ring, dev), dev), log=log)
            if "from" in o:
                for k, v in torch.load(o["from"], weights_only=False)["t"].items():
                    m.t[k].data.copy_(v.to(dev))
        s.place(m)
        part = {}
        E, bi = s.whole(m, parts=part)
        with torch.no_grad():
            E = E + s.fl
            D = [cells.levels(s.draw(m, np.random.default_rng([i, k, 7]), S_.FLOOR)) for k in range(int(o.get("draws", 1)))]
            z = torch.load(J.STORE + f"places_test_{i}.pt", weights_only=False)["m"].to(dev)[cells.e2g].long()
            r, on, w = np.load(REF + f"judge_test_{i}.npz"), z >= 0, s.w
            su = lambda v: torch.zeros(len(r["W"]), dtype=torch.float64, device=dev).index_add_(0, z[on], (w * v)[on]).cpu().numpy()
            assert np.allclose(su(torch.ones_like(w)), r["W"], rtol=1e-4), "the places' weights are not the old judge's"
            assert np.allclose(su(s.A), r["A"], rtol=1e-2), "the recording is not the old judge's"
            W = float(w.sum())
            sf_ = (part["noise"] + s.fl) / E
            k4 = lambda A: float(sg.pooled_cost(A[None], E[None], w[None], torch.as_tensor(s.gr.fi, device=dev), torch.as_tensor(s.gr.ci, device=dev), "logsqk", 4, sf_[None])[0]) / W
            d = {f"E_{name}": su(E), f"D_{name}": su(D[0]), f"cA_{name}": su(con(s.A / E)), f"cD_{name}": su(con(D[0] / E)), f"l_{name}": float((w * con(s.A / E)).sum()) / W,
                 f"c_{name}": float(m2.patch_cost(s.full, s.A, E, bi)) / W, f"cd_{name}": float(np.mean([float(m2.patch_cost(s.full, q, E, bi)) for q in D])) / W, f"k_{name}": k4(s.A), f"kd_{name}": k4(D[0]),
                 f"R_{name}": su(part["ring"]), f"N_{name}": su(part["noise"])}
            yd = s.draw(m, np.random.default_rng([i, 0, 7]))
            clean = sf.read(M.M1 + f"audio/{pid}.flac", start=int(round(t0 * SR)), frames=M.DUR * SR, dtype="float64", always_2d=True)[0][:, 0]
            d[f"u_{name}"] = under_floor(yd, clean)
        f = OUT + RUN + f"/judge_{i}.npz"
        np.savez(f, **((dict(np.load(f)) if os.path.exists(f) else {}) | d))
        log(f"   window {i} ({s.win.S} strikes): IS a cell {d['l_' + name]:.4f} (its draw {d['cD_' + name].sum() / r['W'].sum():.4f}); the cost that trains {d['c_' + name]:.5f} (draws {d['cd_' + name]:.5f}); logsqk "
            f"{d['k_' + name]:.5f} ({d['kd_' + name]:.5f}); under the floor {len(d['u_' + name])} entries, {int((d['u_' + name][:, 2] > 6).sum())} over the recording by 6 dB; {time.time() - t:.0f} s")
        del s, E, D, part, bi
        gc.collect()
        torch.cuda.empty_cache() if dev.type == "cuda" else None


def cmd_onsets(o, log):
    """What the cost sees of notes whose times are off (the designer, 2026-12-15): from=FILE's numbers on the ten test windows at the MIDI's times and with every note-on moved by a draw of sd ms=4.2 (the
    scatter of MAESTRO's first rise about its pitch-velocity law, docs/likelihood.md 4), by the cells' time from the last strike and after the key-ups; then scan=I: in that window one note's time at
    a time over -10..+10 ms in 1 ms steps, the others at theirs, notes=N of them."""
    dev, sd_ = torch.device("cuda"), float(o.get("ms", 4.2)) / 1000
    torch.cuda.set_per_process_memory_fraction(0.6)
    nums, st = setup(NOTES, dev)
    cells, m = Cells(dev), None
    RG = ("0-10 ms after a strike", "10-40 ms", "40-600 ms", "later", "to 150 ms after a key-up")

    def regs(s, w0):                                                                       # by the MIDI's own times, the same patches for both
        on, up = np.sort(w0[0]), np.sort(w0[1])
        u = lambda a: s.gr.t - np.where(np.searchsorted(a, s.gr.t, side="right") > 0, a[np.maximum(np.searchsorted(a, s.gr.t, side="right") - 1, 0)], -99.0)
        mid = lambda x: (s.full.pool(torch.as_tensor(x, device=dev)) / s.full.W.clamp(min=1e-30)).cpu().numpy()
        a, b = mid(u(on)), mid(u(up))
        r = np.where(a < 0.01, 0, np.where(a < 0.04, 1, np.where(a < 0.6, 2, 3)))
        return torch.as_tensor(np.where((b < 0.15) & (b < a) & (a >= 0.04), 4, r), device=dev)

    def by(s, g):
        E, b = s.whole(m)
        pt = s.full
        z = lambda v: torch.zeros(5, dtype=torch.float64, device=dev).index_add_(0, g[pt.ok], v[pt.ok]).cpu().numpy()
        r = torch.log(pt.pool(s.A).clamp(min=1e-300)) - torch.log(pt.pool(E + s.fl).clamp(min=1e-300))
        return z(pt.W * (r - b) ** 2 / 2), z(pt.W)
    moved = lambda pid, t0, key, on: np.random.default_rng([int(t0), len(on), 42]).normal(0, sd_, len(on))
    T = np.zeros((2, 5)), np.zeros((2, 5))
    for i, (pid, t0) in enumerate(windows("test")):
        g = None
        for j, off in enumerate((None, moved)):
            s, _ = song(cells, nums, st, pid, t0, dev, offset=off)
            if m is None:
                m = from_music(m2.Numbers(nums, sorted(st), ring_numbers(s.ring, dev), dev))
                if "from" in o:
                    for k, v in torch.load(o["from"], weights_only=False)["t"].items():
                        m.t[k].data.copy_(v.to(dev))
            s.place(m)
            if g is None:
                g = regs(s, (s.win.on, s.win.up[np.isfinite(s.win.up)]))
            c, w = by(s, g)
            T[0][j] += c
            T[1][j] += w
        log(f"   window {i}: done")
    q = T[0] / T[1]
    log(f"== onsets ({J.F.now()}): {o.get('from', 'untrained')}; note-ons moved by sd {1000 * sd_:g} ms, the cost a cell, MIDI's times / moved: all {T[0][0].sum() / T[1][0].sum():.5f} / {T[0][1].sum() / T[1][1].sum():.5f}; "
        + "; ".join(f"{RG[k]} {q[0][k]:.4f} / {q[1][k]:.4f} ({100 * T[1][0][k] / T[1][0].sum():.1f} % of the weight)" for k in range(5)))
    i = int(o.get("scan", 5))
    pid, t0 = windows("test")[i]
    s, _ = song(cells, nums, st, pid, t0, dev)
    ok = np.nonzero((s.win.on > 1) & (s.win.on < M.DUR - 2) & (s.win.up - s.win.on > 0.03))[0]
    for n in np.random.default_rng(0).choice(ok, int(o.get("n", 12)), replace=False):
        c = []
        for d in range(-10, 11):
            a, _ = song(cells, nums, st, pid, t0, dev, offset=lambda p, t, key, on: np.where(np.arange(len(on)) == n, d / 1000, 0.0))
            a.A = s.A
            a.place(m)
            c.append(float(a.cost(m, grad=False)[0]))
        c = np.array(c)
        k = int(c.argmin())
        near = int((np.abs(s.win.on - s.win.on[n]) < 0.03).sum()) - 1
        log(f"   window {i}, key {s.win.key[n]} v{s.win.vel[n]:.0f} at {s.win.on[n]:.2f} s ({near} others within 30 ms): the least cost at {k - 10:+d} ms; over it at 0 ms {c[10] - c[k]:.1f}, at -10 / -5 / +5 / +10 ms from the least "
            + " / ".join(f"{c[np.clip(k + e, 0, 20)] - c[k]:.1f}" for e in (-10, -5, 5, 10)) + " nats")


def cmd_report(o, log):
    """The tables, by the old judge's formulas (scratch/net/readN2.py): IS a cell, dB beyond a draw by class and weight, loudness against a draw; beside today's model and N2b_on."""
    R = []
    for i in range(10):
        f = OUT + RUN + f"/judge_{i}.npz"
        if os.path.exists(f):
            e = OUT + f"ends/judge_test_{i}.npz"                                            # today's with its replays off (scratch/spec_music2/judge_off.py)
            R.append(dict(np.load(REF + f"judge_test_{i}.npz")) | dict(np.load(OLD + f"judge_test_{i}.npz")) | (dict(np.load(e)) if os.path.exists(e) else {}) | dict(np.load(f)))
    names = [k for k in ("today_L", "N2b_on", "today_off", "N2b_off") if all("E_" + k in r for r in R)] + sorted(k[2:] for k in R[0] if k.startswith("c_"))
    n = [len(r["W"]) for r in R]
    c = {k: np.concatenate([r[k] for r in R]) for k in R[0] if all(np.ndim(r[k]) == 1 and len(r[k]) == q for r, q in zip(R, n))}
    dB = lambda x: 10 * np.log10(np.maximum(x, 1e-30))
    v0, W = 1 - c["fl"] / c["E0"] > 0.8, c["W"]
    log(f"== report ({J.F.now()}): {len(R)} test windows; places over 80 % sound by today's model ({int(v0.sum())}); today_L, N2b_on: the old judge's files ({OLD}), their starts and releases replayed ==")
    CL = [("all", np.ones(len(W), bool))] + [(M.STATES[s], c["st"] == s) for s in range(6)]
    for k in names:
        m_, d_ = dB(c["A"] / c["E_" + k]), dB(c["D_" + k] / c["E_" + k])
        by = lambda q: np.sqrt(max(((m_ ** 2 - d_ ** 2)[q & v0] @ W[q & v0]) / W[q & v0].sum(), 0))
        log(f"   {k}: IS a cell {np.mean([float(r['l_' + k]) for r in R]):.4f} (its draw {np.mean([r['cD_' + k].sum() / r['W'].sum() for r in R]):.4f}); "
            + (f"the cost that trains {np.mean([r['c_' + k] for r in R]):.5f} (draws {np.mean([r['cd_' + k] for r in R]):.5f}), logsqk {np.mean([r['k_' + k] for r in R]):.5f} ({np.mean([r['kd_' + k] for r in R]):.5f}); " if f"c_{k}" in R[0] else "")
            + f"loudness against a draw {np.median(d_[v0]) - np.median(m_[v0]):+.2f} dB (+: the model too loud); beyond a draw, dB: " + ", ".join(f"{nm} {by(q):.2f}" for nm, q in CL))
        if f"u_{k}" in R[0]:
            u = np.concatenate([r["u_" + k] for r in R])
            log(f"      under the cost's floor ({len(u)} seconds x octave bands): the render over the recording by 6 dB in {int((u[:, 2] > 6).sum())}, median {np.median(u[:, 2]):+.1f} dB, 90 % {np.percentile(u[:, 2], 90):+.1f}; by band from 62 Hz: "
                + " ".join(f"{int((u[u[:, 0] == b][:, 2] > 6).sum())}/{int((u[:, 0] == b).sum())}" for b in range(8)))


if __name__ == "__main__":
    cmd, opt_ = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    NOTES, RUN = opt_.get("notes", NOTES), opt_.get("run", "scratch")
    os.makedirs(OUT + RUN, exist_ok=True)
    settings(opt_)
    globals()["cmd_" + cmd](opt_, C.logger(OUT + RUN + "/log.txt"))

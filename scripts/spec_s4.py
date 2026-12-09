"""Stage 4 of the spectral-loss brief (2026-12-09): one short training on the Yamaha, the loudness test of 2026-12-08
(runs/player/round1_loud) repeated with the new loss. Runs in runs/spec_loss/s4_<run>/.

As there: learn on 300 s of Recital9-11 (AUDIO_11 --5 at 860-1020 s, AUDIO_09 --6 at 20-160 s), read on AUDIO_09 --2
(here 0-120 s: six windows of 20 s; the run on record read 0-125 s); the session's path and each piece's pitch from
runs/player/round1 (its state, as loud.py loads it); the per-key numbers of rung G's fit as round 1 holds them (each
mode's frequency and rate, the strike powers per partial and velocity step, the start's band gains, the soft pedal's
exponent). Trained: one level per partial for the keys with 20+ strikes in the learning music, on top of those numbers;
decays and starts fixed. Planted: one in five of the learned numbers (seed 20261208, as loud.py draws them), half +3 dB,
half -3 dB.

What is this build's own and not round 1's (decisions): the dampers are the bank's (the key's damper rate from the
effective end: the key-up, or the pedal's lift), not rung G's fitted pedal law and landing delays; kappa and the rows
are not in the expected level; the floor is per channel and octave band, the quietest 1 s of the piece; the timing
smear is 5.9 ms (sd) for keys under 84 and 3.8 ms from 84 up (docs/interactions.md 3: 5.7-6.1 and 3.3-4.3 ms), and the
coarse look's windows are at least the larger smear's FWHM.

    python scripts/spec_s4.py time
    python scripts/spec_s4.py train [--iters N]
"""
import argparse
import math
import os
import shutil
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import spec_common as C  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402

OUT = "runs/spec_loss"
DB = 10 / math.log(10)
LEARN = (("MIDI-Unprocessed_Recital9-11_MID--AUDIO_11_R1_2018_wav--5", 860.0, 1020.0),
         ("MIDI-Unprocessed_Recital9-11_MID--AUDIO_09_R1_2018_wav--6", 20.0, 160.0))
READ = ("MIDI-Unprocessed_Recital9-11_MID--AUDIO_09_R1_2018_wav--2", 0.0, 120.0)
WIN = 20.0
PAD = 10.0
MIN_STRIKES = 20
SEED = 20261208
SMEAR_LOW, SMEAR_TOP, TOP_KEY = 0.0059, 0.0038, 84
PRIOR_LVL = 6.0 / DB
BANDS = ((0, 500), (500, 2000), (2000, 6000), (6000, 1e9))


def dev_():
    d = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    return d


def round1_numbers(out, dev, log):
    """The session's path, each piece's pitch and rung G's per-key numbers, as runs/player/round1_loud/loud.py loads
    them (round 1's state copied into out/r1state; nothing under runs/player is written)."""
    import round1 as R1m
    st_dir = os.path.join(out, "r1state")
    os.makedirs(st_dir, exist_ok=True)
    if not os.path.exists(os.path.join(st_dir, "state.pt")):
        shutil.copy("runs/player/round1/state.pt", os.path.join(st_dir, "state.pt"))
    a = argparse.Namespace(out=st_dir, batch_min=0, part=None)
    St = R1m.Stages(a, dev, log)
    for s_, f_ in St.S["paths"].items():
        St.n.paths[s_] = torch.as_tensor(np.load(f_.replace("\\", "/").replace(st_dir, "runs/player/round1")))
    n = St.n
    n.set_session("Recital9-11")
    th = n.th
    h = th.h.detach().to(torch.float32)
    pitch = {p: float(n.pitch_for(p)) for p in [x[0] for x in LEARN] + [READ[0]]}
    lam = {k: v.detach().cpu().numpy() for k, v in th.lam().items()}
    num = {"h": h, "pitch": pitch, "lam": {}, "lvl_vb": {}, "att": {}, "gamma": {}, "kc": list(th.kc)}
    for k in th.keys:
        kd = sm.key_data(k)
        o = np.argsort(kd.m.rate, kind="stable")
        lb = np.zeros(len(o), complex)
        lb[o] = lam[k]
        num["lam"][k] = lb
        rows = [th.kc.index((k, int(c))) for c in kd.clusters]
        nvb = len([v for v in kd.m.gv if v is not None])
        num["lvl_vb"][k] = th.pow_off[rows, :nvb].detach().cpu().numpy()
        num["att"][k] = th.att_logg[th.kidx[k]].detach().cpu().numpy()
        num["gamma"][k] = float(torch.exp(th.soft_loggamma[sm.st2.reg_of(k)]))
    del St, n, th
    torch.cuda.empty_cache()
    return num


def quiet_floor(y, sec=1.0):
    """[C, 7]: per channel and octave band (stage2.OCT), the band's power per sample over the quietest 1 s of the piece."""
    out = []
    n = int(sec * SR)
    for c in range(y.shape[1]):
        x = y[:, c]
        L = len(x) // n * n
        X = np.fft.rfft(x[:L].reshape(-1, n), axis=1)
        f = np.fft.rfftfreq(n, 1 / SR)
        edges = np.array([125, 250, 500, 1000, 2000, 4000, 8000])[1:] / np.sqrt(2)
        b = np.searchsorted(edges, f)
        p = np.stack([(np.abs(X[:, b == i]) ** 2).sum(1) for i in range(7)], 1) * 2 / n ** 2      # per frame, per band
        tot = p.sum(1)
        q = int(np.argmin(np.where(tot > 0, tot, np.inf)))
        out.append(np.maximum(p[q], 1e-16))
    return np.array(out)


class MWindow:
    def __init__(self, pid, t0, dur, looks, dev, num, floor):
        self.pid, self.t0 = pid, t0
        z = dict(np.load(os.path.join("data/maestro24k/midi", pid + ".npz")))
        S = sm.Strikes.from_midi(z, t0, t0 + dur, pad=PAD)
        self.S = S
        self.T = int(round(dur * SR))
        a = int(round(t0 * SR))
        import json
        idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
        y = sf.read("data/maestro24k/" + idx[pid]["audio"], start=a, frames=self.T, dtype="float64", always_2d=True)[0]
        self.y = y
        self.E = sl.Engine(looks, self.T, dev)
        self.sc = C.Scorer(self.E)
        self.floor = floor
        self.fl = [self.sc.flat(self.E.floor(floor[c])) for c in range(2)]
        self.A = [self.sc.flat(self.E.audio(y[:, c])) for c in range(2)]
        self.smear = np.where(S.key >= TOP_KEY, SMEAR_TOP, SMEAR_LOW)
        self.h = num["h"]
        self.onsets = (S.on / SR)[S.on >= 0]

    def model(self, P):
        with torch.no_grad():
            Ems = sm.expected(self.E, P, self.S, None, smear=self.smear, path=self.h)
        return [{li: sl.Engine.flat(v) + self.fl[c][li] for li, v in Em.items()} for c, Em in enumerate(Ems)]

    def score(self, Ems):
        return sum(sum(self.sc.score(self.A[c], Ems[c]).values()) for c in range(2))

    def grad(self, P, Ems, keys, chunk=8):
        G = [{li: torch.where(self.sc.v[li], self.sc.w[li] * (1.0 / Em[li] - self.A[c][li] / Em[li] ** 2), torch.zeros_like(Em[li]))
              for li in Em} for c, Em in enumerate(Ems)]
        S = self.S
        for k in keys:
            ix = np.nonzero(S.key == k)[0]
            for c0 in range(0, len(ix), chunk):
                sub = ix[c0:c0 + chunk]
                Ss = sm.Strikes(S.key[sub], S.vel[sub], S.on[sub], S.end[sub], S.soft[sub])
                lvs = sm.expected(self.E, P, Ss, None, smear=self.smear[sub], path=self.h, parts=("modes",))
                tot = sum((G[c][li] * sl.Engine.flat(v)).sum() for c, lv in enumerate(lvs) for li, v in lv.items())
                if tot.requires_grad:
                    tot.backward()

    def bands(self, Ems):
        """Per band of BANDS: (model, recording) power summed over valid cells of the first look, both channels."""
        li = 0
        fc = self.sc.meta[li][0]
        v = self.sc.meta[li][3]
        out = []
        for lo, hi in BANDS:
            m = torch.as_tensor(v & (fc >= lo) & (fc < hi), device=self.E.dev)
            out.append((sum(float(Ems[c][li][m].sum()) for c in range(2)), sum(float(self.A[c][li][m].sum()) for c in range(2))))
        return out


def params_from(num, keys, dev, pid):
    P = sm.Params(keys, dev, cents=num["pitch"][pid])
    for k in keys:
        P.lam_override[k] = num["lam"][k]
        P.lvl_vb[k] = num["lvl_vb"][k]
        P.soft_gamma[k] = num["gamma"][k]
        with torch.no_grad():
            P.att[k][:] = torch.as_tensor(num["att"][k], device=dev)
    return P


def windows(span):
    pid, a, b = span
    return [(pid, t) for t in np.arange(a, b - 1e-6, WIN)]


def setup(a, dev, log, out):
    looks = [sl.Look(n, smear_sd=SMEAR_LOW) for n in C.SETS[a.set]]
    num = round1_numbers(out, dev, log)
    floors = {}
    import json
    idx = {x["id"]: x for x in json.load(open("data/maestro24k/index.json"))}
    for pid in [x[0] for x in LEARN] + [READ[0]]:
        y = sf.read("data/maestro24k/" + idx[pid]["audio"], dtype="float64", always_2d=True)[0]
        floors[pid] = quiet_floor(y)
    return looks, num, floors


def cmd_time(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s4_time")
    log = C.logger(os.path.join(out, "log.txt"))
    looks, num, floors = setup(a, dev, log, out)
    pid, t0 = windows(LEARN[0])[0]
    W = MWindow(pid, t0, WIN, looks, dev, num, floors[pid])
    keys = sorted(set(W.S.key.tolist()))
    P = params_from(num, keys, dev, pid)
    torch.cuda.synchronize(); t_ = time.perf_counter()
    Ems = W.model(P)
    torch.cuda.synchronize(); tf = time.perf_counter() - t_
    for k in keys:
        P.lvl[k].requires_grad_(True)
    t_ = time.perf_counter()
    W.grad(P, Ems, keys)
    torch.cuda.synchronize(); tg = time.perf_counter() - t_
    log(f"== one window timed: {pid[-26:]} {t0:.0f}+{WIN:.0f} s, {len(W.S)} strikes; set {a.set}: forward {tf:.1f} s, gradient {tg:.1f} s; "
        f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB; loss {W.score(Ems):.0f}; per band (model, recording) dB: "
        + ", ".join(f"{10 * np.log10(m_):.1f}/{10 * np.log10(r_):.1f}" for m_, r_ in W.bands(Ems)) + " ==")


def cmd_train(a):
    dev = dev_()
    out = os.path.join(OUT, a.tag or "s4_train")
    log = C.logger(os.path.join(out, "log.txt"))
    looks, num, floors = setup(a, dev, log, out)
    Wl = [MWindow(p, t, WIN, looks, dev, num, floors[p]) for span in LEARN for p, t in windows(span)]
    Wr = [MWindow(p, t, WIN, looks, dev, num, floors[p]) for p, t in windows(READ)]
    cnt = {}
    for W in Wl:
        for k in W.S.key[(W.S.on >= 0) & (W.S.on < W.T)]:
            cnt[int(k)] = cnt.get(int(k), 0) + 1
    keys_l = sorted(k for k, c in cnt.items() if c >= MIN_STRIKES)
    allkeys = sorted(set().union(*[set(W.S.key.tolist()) for W in Wl + Wr]))
    learned = sorted(num["kc"].index((k, int(c))) for k in keys_l for c in sm.key_data(k).clusters)
    rng = np.random.default_rng(SEED)
    pl = rng.choice(len(learned), len(learned) // 5, replace=False)
    sign = np.zeros(len(learned))
    sign[pl[:len(pl) // 2]] = 1.0
    sign[pl[len(pl) // 2:]] = -1.0
    plant = {num["kc"][g]: s for g, s in zip(learned, sign)}
    Ps = {}

    def P_for(pid):
        if pid not in Ps:
            Ps[pid] = params_from(num, allkeys, dev, pid)
        return Ps[pid]
    # one set of learned leaves shared by the pieces' params (only the pitch differs between them)
    base = params_from(num, allkeys, dev, LEARN[0][0])
    with torch.no_grad():
        for k in keys_l:
            kd = sm.key_data(k)
            for ci, c in enumerate(kd.clusters):
                base.lvl[k][ci] = plant[(k, int(c))] * 3.0 / DB
    for k in keys_l:
        base.lvl[k].requires_grad_(True)
    for pid in set(p for p, _ in [(w.pid, 0) for w in Wl + Wr]):
        P = params_from(num, allkeys, dev, pid)
        P.lvl = base.lvl
        Ps[pid] = P
    log(f"== stage 4 ({time.strftime('%Y-%m-%d %H:%M')}): set {a.set}; learning {len(Wl)} windows ({len(Wl) * WIN:.0f} s), reading {len(Wr)} "
        f"({len(Wr) * WIN:.0f} s); learned: {len(learned)} partials of {len(keys_l)} keys (keys {keys_l[0]}-{keys_l[-1]}; strikes per key median "
        f"{int(np.median([cnt[k] for k in keys_l]))}); planted {int((sign > 0).sum())} at +3 dB, {int((sign < 0).sum())} at -3 dB; pitch "
        + ", ".join(f"{p[-8:]} {v:+.2f} c" for p, v in num["pitch"].items()) + "; no prior on the learned numbers; L-BFGS ==")

    def read(label):
        tot = 0.0
        bands = np.zeros((len(BANDS), 2))
        for W in Wr:
            Ems = W.model(Ps[W.pid])
            tot += W.score(Ems)
            bands += np.array(W.bands(Ems))
        bl = np.zeros((len(BANDS), 2))
        for W in Wl:
            bl += np.array(W.bands(W.model(Ps[W.pid])))
        log(f"   {label}: the read-on loss {tot:.1f}; the model's level re the recording by band (<0.5 / 0.5-2 / 2-6 / >6 kHz), read-on music: "
            + " / ".join(f"{10 * np.log10(m_ / r_):+.1f}" for m_, r_ in bands) + " dB; learning music: " + " / ".join(f"{10 * np.log10(m_ / r_):+.1f}" for m_, r_ in bl))
        return tot

    def numbers(label):
        lv = {(k, int(c)): float(base.lvl[k][ci]) * DB for k in keys_l for ci, c in enumerate(sm.key_data(k).clusters)}
        v = np.array([lv[num["kc"][g]] for g in learned])
        und = v[sign == 0]
        drift = np.median(und)
        rows = []
        for sg_, nm in ((1.0, "+3 dB"), (-1.0, "-3 dB")):
            x = v[sign == sg_]
            undone_med = 1 - (np.median(x) - drift) / (3 * sg_)
            undone_mean = 1 - (np.mean(x) - np.mean(und)) / (3 * sg_)
            rows.append(f"{nm} group undone {100 * undone_med:.0f} % (median, against the untouched numbers' median {drift:+.2f} dB) / "
                        f"{100 * undone_mean:.0f} % (means)")
        moved = np.abs(v - sign * 3.0) > 6.0
        log(f"   {label}: " + "; ".join(rows) + f"; untouched numbers |move| median {np.median(np.abs(und)):.2f} dB, signed mean {np.mean(und):+.2f}; "
            f"numbers moved over 6 dB from their start: {int(moved.sum())} ({int((moved & (v - sign * 3 > 0)).sum())} up)")
        return v
    l0 = read("before (planted)")
    numbers("before")
    opt = torch.optim.LBFGS([base.lvl[k] for k in keys_l], lr=1.0, max_iter=a.iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-10, tolerance_change=1e-12)
    t0 = time.perf_counter()
    st = {"n": 0, "hist": []}

    def closure():
        opt.zero_grad()
        tot = 0.0
        for W in Wl:
            P = Ps[W.pid]
            Ems = W.model(P)
            tot += W.score(Ems)
            W.grad(P, Ems, [k for k in keys_l if k in set(W.S.key.tolist())])
        st["n"] += 1
        st["hist"].append(tot)
        log(f"   evaluation {st['n']}: loss {tot:.1f} ({(time.perf_counter() - t0) / 60:.1f} min)")
        return torch.tensor(tot, dtype=torch.float64)
    for rnd in range(a.rounds):
        opt.step(closure)
        v = numbers(f"after round {rnd + 1} ({st['n']} evaluations)")
        read(f"after round {rnd + 1}")
        np.savez(os.path.join(out, "numbers.npz"), v=v, sign=sign, learned=np.array(learned), hist=np.array(st["hist"]))
        if (time.perf_counter() - t0) / 60 > a.minutes:
            log(f"   stopped: {a.minutes} min")
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--set", default="A semi+erb+coarse")
    ap.add_argument("--tag", default="")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=60.0)
    a = ap.parse_args()
    {"time": cmd_time, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()

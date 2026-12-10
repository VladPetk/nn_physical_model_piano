"""Shared parts of the single-note fits with the loudness loss (runs/spec_notes/, 2026-12-09): the keys, the split of the
takes, the clips, the bins of the calibration check.

A clip is one take: PRE_S of silence (the file holds 0.1 s before the note-on; before that Pianoteq was rendered until it
was under -120 dBFS, so zeros are put there), the 6 s held, the 2 s after the key-up. White noise at a known level is added.
The split: take 2 of every velocity and the whole of velocities 50 and 90 (the two the bank was grown without) are never
fitted. The start's table is made again from the fitted takes only (the bank's own averages all three takes of every
velocity); the bank's modes and patterns have seen all takes of the ten other velocities.
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec_common as C  # noqa: E402
from spec_common import sl, sm, SR  # noqa: E402
from pianonn import spec_fast as fa  # noqa: E402

RUNS = "runs/spec_notes/"
KEYS12 = (21, 29, 37, 45, 53, 60, 68, 76, 84, 92, 100, 108)
VELS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 112, 127)
HELD_V = (50, 90)
FIT_V = tuple(v for v in VELS if v not in HELD_V)
FIT_T, HELD_T = (0, 1), 2
PRE = 2 * SR
HOLD = 6 * SR
T = PRE + HOLD + 2 * SR
LOOKS = ("quarter", "erb", "coarse")
REGIONS = ("before", "0-40 ms", "40-600 ms", "0.6-6 s", "after key-up")
CLASSES = ("model on", "floor only")
NR, NO, NC = len(REGIONS), 8, len(CLASSES)


def dev_():
    torch.cuda.set_per_process_memory_fraction(0.6)
    return torch.device("cuda")


def cat(v):
    return torch.cat([v[li] for li in sorted(v)])


_REC = None


def records(set_="main"):
    global _REC
    if _REC is None:
        _REC = {}
        for d in C.take_index():
            _REC[(d["set"], d["key"], d["vel"], d["take"], d["hold"])] = d
    return _REC


def load(set_, key, vel, take, hold, T_):
    """One take, left channel, the note-on at PRE, zeros before the file's own 0.1 s and after its end: float64 [T_]."""
    d = records()[(set_, key, vel, take, hold)]
    x = sf.read(os.path.join(C.TAKES, d["file"]), start=d["start"], frames=d["length"], dtype="float64", always_2d=True)[0][:, 0]
    y = np.zeros(T_)
    a = PRE - d["note_on"]
    n = min(len(x), T_ - a)
    y[a:a + n] = x[:n]
    return y


def main_takes(key, vel, align=True):
    """The three takes; with a scaffold set, each carried to the takes' common time (the table's lag: the hammer's own jitter)."""
    y = [load("main", key, vel, t, 6.0, T) for t in range(3)]
    if sm.SCAFFOLD is None or not align:
        return y
    z = np.load(os.path.join(sm.SCAFFOLD, "table", f"key{key}.npz"))
    return list(sm.shifted(np.stack(y), z["lag"][list(z["vels"]).index(vel)] * SR))


def key_setup(key):
    """The key's data with the start's table from the fitted takes only (velocities and takes held out left out)."""
    kd = sm.key_data(key)
    if not getattr(kd, "_split", False):
        import argparse
        tab = kd._gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=sm.ATT), key, drop=HELD_V)
        tab["resid"] = tab["resid"][:, list(FIT_T)]
        tab["A"] = tab["A"][:, list(FIT_T)]
        kd.tab = tab
        kd._start = {}
        kd._split = True
    return kd


class Setup:
    """The grid for clips of T_ samples: engine, weights of the cells kept, floors."""

    def __init__(self, dev, T_=T):
        self.dev, self.T = dev, T_
        self.looks = [sl.Look(n) for n in LOOKS]
        self.E = sl.Engine(self.looks, T_, dev)
        self.sc = C.Scorer(self.E)
        m = self.sc.meta
        self.fc, self.t = (np.concatenate([m[li][i] for li in range(len(LOOKS))]) for i in (0, 1))
        self.li = np.concatenate([np.full(len(m[li][0]), li) for li in range(len(LOOKS))])
        self.oct = np.concatenate([self.sc.oct[li] for li in range(len(LOOKS))])
        keep = np.concatenate([self._kept(li) for li in range(len(LOOKS))]) & np.concatenate([m[li][3] for li in range(len(LOOKS))])
        self.keep = keep
        self.wk = cat(self.sc.w) * torch.as_tensor(keep, device=dev)

    def _kept(self, li):
        """Cells at least one window of their filter and 20 ms from the clip's ends (as spec_h1.kept)."""
        l, out = self.looks[li], []
        for g in l.groups:
            t = np.arange(self.E.n // g["hop"]) * g["hop"] / SR
            for w in l.win[g["ix"]]:
                out.append((t - w >= 0.020) & (t + w <= self.T / SR - 0.020))
        return np.concatenate(out)

    def floor(self, db):
        return cat(self.sc.flat(self.E.floor(10 ** (db / 10))))

    def levels(self, ys):
        """[C, ntot] the levels of the clips ys [C, T]."""
        a = self.E.audio(np.asarray(ys))
        n = len(ys)
        return torch.cat([v.reshape(n, -1) for li in sorted(a) for v in a[li]], 1)

    def regions(self, on=PRE, up=PRE + HOLD):
        t = self.t * SR
        return np.where(t < on, 0, np.where(t < on + 0.040 * SR, 1, np.where(t < on + 0.6 * SR, 2, np.where(t < up, 3, 4))))


def noise(shape, db, seed):
    return np.random.default_rng(seed).standard_normal(shape) * 10 ** (db / 20)

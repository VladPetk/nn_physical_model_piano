"""Shared helpers for the spectral-loss runs (scripts/spec_s1.py ...; pianonn/spec_loss.py, pianonn/spec_model.py)."""
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn import spec_loss as sl, spec_model as sm  # noqa: E402

SR = sl.SR
TAKES = os.environ.get("PIANONN_TAKES", "data/pianoteq/steinway_d_dry")
FLOORS = (-90.0, -54.0)
LOOK_NAMES = ("semi", "quarter", "eighth", "erb", "coarse")
# the sets of looks tried (the brief: up to six; the three fine widths, and one without the coarse look)
SETS = {
    "A semi+erb+coarse": ("semi", "erb", "coarse"),
    "B quarter+erb+coarse": ("quarter", "erb", "coarse"),
    "C eighth+erb+coarse": ("eighth", "erb", "coarse"),
    "D semi+erb (no coarse)": ("semi", "erb"),
    "E erb+coarse (no fine)": ("erb", "coarse"),
    "F quarter alone": ("quarter",),
}


def logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, "a", encoding="utf-8")

    def log(s=""):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


_IDX = None


def take_index():
    global _IDX
    if _IDX is None:
        _IDX = json.load(open(os.path.join(TAKES, "index.json")))
    return _IDX


def load_takes(key, vel, T, pre=2400):
    """The three takes of (key, vel), left channel (the bank's), from `pre` samples before the note-on, T samples."""
    out = []
    for d in take_index():
        if d["set"] == "main" and d["key"] == key and d["vel"] == vel:
            st = d["start"] + d["note_on"] - pre
            out.append(sf.read(os.path.join(TAKES, d["file"]), start=st, frames=T, dtype="float64", always_2d=True)[0][:, 0])
    return out


def add_floor(y, floor_db, seed):
    """White noise at floor_db (rms re full scale) added (the same seed gives the same noise)."""
    rng = np.random.default_rng(seed)
    return y + rng.standard_normal(y.shape) * 10 ** (floor_db / 20)


class Scorer:
    """Per look: the cells' metadata on the device; scores and tables."""

    def __init__(self, E):
        self.E = E
        meta = E.cell_meta()
        dev = E.dev
        self.meta = meta
        self.w = {li: torch.as_tensor(m[2], dtype=torch.float32, device=dev) for li, m in meta.items()}
        self.v = {li: torch.as_tensor(m[3], device=dev) for li, m in meta.items()}
        self.oct = {li: np.searchsorted(sl.OCTAVES, m[0], side="right") - 1 for li, m in meta.items()}

    def flat(self, lv):
        return {li: sl.Engine.flat(v) for li, v in lv.items()}

    def add(self, a, b):
        return {li: [x + y for x, y in zip(a[li], b[li])] for li in a}

    def cells(self, A, Em):
        """{li: weighted IS per cell (valid cells only; zero elsewhere)} from flat audio and flat model levels."""
        return {li: torch.where(self.v[li], sl.is_div(A[li], Em[li], self.w[li]), torch.zeros_like(A[li])) for li in A}

    def score(self, A, Em):
        """{li: total weighted IS}."""
        return {li: float(d.sum()) for li, d in self.cells(A, Em).items()}

    def tbin(self, li, onsets_s, ends_s=None):
        """Per cell: index into sl.TBIN_NAMES by the time since the latest onset before the cell (5: nothing sounds:
        before the first onset, or after every strike's end + 1 s when ends are given)."""
        t = self.meta[li][1]
        on = np.sort(np.asarray(onsets_s, float))
        j = np.searchsorted(on, t, side="right") - 1
        dt = np.where(j >= 0, t - on[np.clip(j, 0, None)], np.inf)
        b = np.searchsorted(sl.TBINS, dt, side="right") - 1
        b = np.where(j < 0, 5, np.clip(b, 0, 4))
        if ends_s is not None:
            so = np.zeros(len(t), bool)
            on_a, en_a = np.asarray(onsets_s, float), np.asarray(ends_s, float) + 1.0
            order = np.argsort(on_a)
            for a, e in zip(on_a[order], en_a[order]):
                so |= (t >= a) & (t < e)
            b = np.where(so, b, 5)
        return b


def share_table(log, sc, D, tb, title, looks):
    """Cells and loss shares by octave and by time after the strike, per look. D: {li: per-cell loss (numpy)};
    tb: {li: time bin per cell}."""
    log(f"   {title}")
    for li, l in enumerate(looks):
        v = sc.meta[li][3]
        d = D[li]
        oc = sc.oct[li]
        tot_c, tot_d = v.sum(), d[v].sum()
        oc_c = [100 * ((oc == o) & v).sum() / tot_c for o in range(8)]
        oc_d = [100 * d[(oc == o) & v].sum() / max(tot_d, 1e-30) for o in range(8)]
        t_c = [100 * ((tb[li] == b) & v).sum() / tot_c for b in range(6)]
        t_d = [100 * d[(tb[li] == b) & v].sum() / max(tot_d, 1e-30) for b in range(6)]
        log(f"      {l.name:8s} cells % by octave " + " ".join(f"{n}:{x:.1f}" for n, x in zip(sl.OCT_NAMES, oc_c)))
        log(f"      {'':8s} loss  % by octave " + " ".join(f"{n}:{x:.1f}" for n, x in zip(sl.OCT_NAMES, oc_d)))
        log(f"      {'':8s} cells % by time   " + " ".join(f"{n}:{x:.1f}" for n, x in zip(sl.TBIN_NAMES, t_c)))
        log(f"      {'':8s} loss  % by time   " + " ".join(f"{n}:{x:.1f}" for n, x in zip(sl.TBIN_NAMES, t_d)))

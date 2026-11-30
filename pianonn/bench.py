"""The evaluation instrument (docs/pianoteq.md 15): a model's render of Pianoteq music against Pianoteq's own render,
facet by facet, in units of Pianoteq against itself.

Excerpts (``data/pianoteq/bench``, scripts/bench_build.py): 8 s windows of the music set's test pieces, picked to span
pedal, register, density, loudness and repeated notes; each held as Pianoteq's first render (``take1``) and a second
render of the same MIDI (``take2``). Pianoteq varies every strike, so take2 vs take1 is the zero line: a difference no
larger than it is one Pianoteq makes itself.

Facets: every 2.5 ms frame is labelled from the MIDI: ``onset`` (0-50 ms after a note-on), ``release`` (0-300 ms after
a note stops sounding, pedal included), ``sustain`` (notes sounding, neither of the above; split by the sustain pedal),
``silence`` (nothing sounding, past any release). Per facet and frequency range (< 0.5, 0.5-2, 2-6, > 6 kHz) the mean
absolute difference of ERB-band levels (36 bands, dB, floored 70 dB below the excerpt's loudest frame; only band-frames
where either signal is 3 dB or more above that floor), plus for onsets a fine one (64-point STFT log magnitudes, 2.7 ms
frames, same rule). Reported in dB, next to take2 vs take1 (Pianoteq's own variation: a floor of sameness, ~0.3-0.6 dB,
not a threshold of hearing) and known changes (scripts/bench_score.py --refs). Not a training loss.
"""

import numpy as np
import torch

from pianonn.analysis import band_power, erb_bands

SR, HOP = 24000, 60
GROUPS = (("<0.5k", 0, 500), ("0.5-2k", 500, 2000), ("2-6k", 2000, 6000), (">6k", 6000, 1e9))
FACETS = ("onset", "sustain, pedal down", "sustain, pedal up", "release", "silence")


def effective_ends(notes, ped_t, ped_v):
    """A note sounds until its key-up or, if the sustain pedal is down then, until the pedal goes up."""
    down = np.asarray(ped_v) >= 64
    pt = np.asarray(ped_t)
    ends = []
    for p, t0, t1, v in notes:
        e = t1
        k = np.searchsorted(pt, t1, side="right") - 1
        if k >= 0 and down[k]:
            ups = np.nonzero((pt > t1) & ~down)[0]
            e = pt[ups[0]] if len(ups) else t1 + 10.0
        ends.append(e)
    return np.array(ends)


def label_frames(notes, ped_t, ped_v, t_start, n_frames):
    """notes [N, 4] (pitch, t0, t1, vel) in seconds of the piece -> per frame an index into FACETS (-1: none)."""
    t = t_start + (np.arange(n_frames) + 0.5) * HOP / SR
    ends = effective_ends(notes, ped_t, ped_v)
    on = np.zeros(n_frames, bool)
    rel = np.zeros(n_frames, bool)
    sounding = np.zeros(n_frames, bool)
    for (p, t0, t1, v), e in zip(notes, ends):
        if e < t[0] - 1 or t0 > t[-1] + 1:
            continue
        on |= (t >= t0) & (t < t0 + 0.05)
        rel |= (t >= e) & (t < e + 0.3)
        sounding |= (t >= t0) & (t < e)
    pt, pv = np.asarray(ped_t), np.asarray(ped_v)
    idx = np.searchsorted(pt, t, side="right") - 1
    ped = np.where(idx >= 0, pv[np.clip(idx, 0, None)] >= 64, False) if len(pt) else np.zeros(n_frames, bool)
    lab = np.full(n_frames, -1)
    lab[sounding & ped] = 1
    lab[sounding & ~ped] = 2
    lab[rel & ~on] = 3
    lab[~sounding & ~rel & ~on] = 4
    lab[on] = 0
    return lab


@torch.no_grad()
def band_db(x, floor_db=70.0, ref=None):
    """x [2, T] numpy -> ([2, nb, T // HOP] dB floored floor_db below ``ref`` (default: x's loudest frame, all bands
    summed), the floor in dB)."""
    P = band_power(torch.tensor(x, dtype=torch.float32, device="cuda"))
    ref = P.sum(1).amax() if ref is None else torch.tensor(ref, device="cuda")
    fl = ref * 10 ** (-floor_db / 10)
    return (10 * torch.log10(P + fl)).cpu().numpy(), float(10 * torch.log10(fl))


@torch.no_grad()
def fine_db(x, floor_db=70.0, ref=None):
    """64-point STFT (hop 16) magnitudes in dB [2, 33, frames], floored floor_db below ``ref`` (default x's peak); frame
    k centred at 16 k + 32. Returns (dB, floor dB)."""
    t = torch.tensor(x, dtype=torch.float32, device="cuda")
    w = torch.hann_window(64, device="cuda")
    S = torch.stft(t, 64, 16, window=w, center=False, return_complex=True).abs()
    ref = S.amax() if ref is None else torch.tensor(ref, device="cuda")
    fl = ref * 10 ** (-floor_db / 20)
    return (20 * torch.log10(S + fl)).cpu().numpy(), float(20 * torch.log10(fl))


def _smooth(L, k):
    """Power-average dB levels over k frames (centred), per band."""
    if k <= 1:
        return L
    P = 10 ** (L / 10)
    ker = np.ones(k) / k
    return 10 * np.log10(np.apply_along_axis(lambda v: np.convolve(v, ker, mode="same"), -1, P))


def facet_diffs(y, x, lab, smooth=1):
    """y, x [2, T] (same length); lab per 2.5 ms frame -> {(facet, group): mean |dB diff|} and {"onset fine": ...}."""
    Lx, flx = band_db(x)
    ref = float(10 ** ((flx + 70.0) / 10))
    Ly, _ = band_db(y, ref=ref)  # the same floor for both: the reference's
    Lx, Ly = _smooth(Lx, smooth), _smooth(Ly, smooth)
    F = min(Ly.shape[-1], len(lab))
    D = np.abs(Ly[..., :F] - Lx[..., :F])  # [2, nb, F]
    live = np.maximum(Ly[..., :F], Lx[..., :F]) > flx + 3.0
    c = erb_bands()
    out = {}
    for fi, fname in enumerate(FACETS):
        m = lab[:F] == fi
        if m.sum() < 8:
            continue
        for gname, lo, hi in GROUPS:
            b = (c >= lo) & (c < hi)
            sel = live[:, b][:, :, m]
            if sel.sum() >= 16:
                out[(fname, gname)] = float(D[:, b][:, :, m][sel].mean())
    if smooth > 1:
        return out
    Fx, ffl = fine_db(x)
    Fy, _ = fine_db(y, ref=float(10 ** ((ffl + 70.0) / 20)))
    centres = (np.arange(Fx.shape[-1]) * 16 + 32) // HOP
    m = lab[np.clip(centres, 0, len(lab) - 1)] == 0
    live = np.maximum(Fy, Fx) > ffl + 3.0
    if m.sum() >= 8:
        sel = live[..., m]
        out[("onset fine", "all")] = float(np.abs(Fy - Fx)[..., m][sel].mean())
    return out


def score(y, ex, smooth=1):
    """A render y [2, T] of excerpt ``ex`` (dict with take1, lab) -> {(facet, range): mean |dB difference|}.
    ``smooth`` frames (2.5 ms each) of power averaging first: 40 (100 ms) leaves out beating and texture and keeps the
    spectral balance and envelopes."""
    return facet_diffs(y, ex["take1"], ex["lab"], smooth)

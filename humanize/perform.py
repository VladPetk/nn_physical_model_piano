"""Humanize a quantized passage with Pianist Transformer while the grid stays the clock, and render it.

The humanizer plays the passage freely (its own tempo, rubato, chord spread, velocities, note lengths, pedal).
Its timing is then warped back onto the grid at anchor points: every anchor (a barline, or every fourth barline,
or every onset) lands exactly where the quantized score puts it; between anchors the performance's own relative
timing is kept. Notes map one to one (the performance keeps the score's note order, token by token), so
velocities, lengths and pedal carry over directly.

modes: "grid"  onsets exactly on the grid; velocity, length and pedal humanized
       "bar"   every barline on the grid; rubato and micro-timing inside the bar
       "barsN" every N-th barline (and the given extra anchors) on the grid; rubato over N bars
               (the sweep audio uses bars2, the owner's choice by ear, 2026-10-06)
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "PianistTransformer"))
from miditoolkit import Instrument, MidiFile, Note, TempoChange  # noqa: E402
from src.utils.midi import ids_to_midi, midi_to_ids, normalize_midi  # noqa: E402

EXE = os.path.join(ROOT, "vst", "build", "Release", "pianorender.exe")
BUNDLE = os.path.join(ROOT, "vst", "bundle", "piano.bin")


def to_midi(notes, tpq, bpm):
    """[[pitch, start, end, vel]] in ticks -> a one-track MidiFile at a constant tempo."""
    m = MidiFile(ticks_per_beat=tpq)
    m.tempo_changes = [TempoChange(bpm, 0)]
    inst = Instrument(program=0, is_drum=False, name="Piano")
    inst.notes = [Note(int(v), int(p), int(s), int(e)) for p, s, e, v in notes]
    m.instruments.append(inst)
    m.max_tick = max(int(e) for _, _, e, _ in notes) + tpq  # sizes the tick -> time map
    return m


def _warp(A, TA):
    """Piecewise-linear map from performance time to grid time through the anchors (A grid, TA performance),
    extrapolated with the end segments' scales."""
    TA = np.maximum.accumulate(TA.astype(np.float64))
    TA = TA + np.arange(len(TA)) * 1e-6  # strictly increasing
    A = A.astype(np.float64)

    def W(p):
        p = np.asarray(p, dtype=np.float64)
        k = np.clip(np.searchsorted(TA, p, side="right") - 1, 0, len(A) - 2)
        return A[k] + (p - TA[k]) * (A[k + 1] - A[k]) / np.maximum(TA[k + 1] - TA[k], 1e-6)
    return W


def humanize(fp, notes, tpq, bpm, bars, end_tick, mode="bars2", seed=0, extra_anchors=(), temperature=1.0, top_p=0.95):
    """Humanize ``notes`` ([[pitch, start, end, vel]] ticks, on the grid) at ``bpm``.

    ``bars``: barline ticks (bar starts), ``end_tick``: the passage's end. Returns ``rows`` (array [N, 5]: pitch,
    onset s, offset s, velocity, score onset tick), in the passage's own timeline at ``bpm``, and ``pedal``
    (array [M, 2]: time s, CC64 value). Exact duplicates (same pitch and onset) are merged, as the humanizer does.
    """
    ms_per_tick = 60000.0 / bpm / tpq
    score = to_midi(notes, tpq, bpm)
    ids = midi_to_ids(fp.config, score)
    norm = normalize_midi(score).instruments[0].notes  # token order; 1 tick = 1 ms
    s_on = np.array([n.start for n in norm], dtype=np.float64)
    out = fp.render_ids(ids, temperature=temperature, top_p=top_p, seed=seed)
    perf = ids_to_midi(fp.config, out, ref=ids).instruments[0]
    p_on = np.array([n.start for n in perf.notes], dtype=np.float64)
    p_end = np.array([n.end for n in perf.notes], dtype=np.float64)
    vel = np.array([n.velocity for n in perf.notes], dtype=np.float64)
    cc = np.array([(c.time, c.value) for c in perf.control_changes if c.number == 64], dtype=np.float64).reshape(-1, 2)
    assert len(p_on) == len(s_on), (len(p_on), len(s_on))

    # score -> performance time through the onset groups (median performed onset of each score onset)
    g_s, inv = np.unique(s_on, return_inverse=True)
    g_p = np.array([np.median(p_on[inv == k]) for k in range(len(g_s))])
    g_p = np.maximum.accumulate(g_p)
    slope = (g_p[-1] - g_p[0]) / max(g_s[-1] - g_s[0], 1.0) if len(g_s) > 1 else 1.0

    def T(s):
        s = np.asarray(s, dtype=np.float64)
        return np.where(s < g_s[0], g_p[0] + (s - g_s[0]) * slope,
                        np.where(s > g_s[-1], g_p[-1] + (s - g_s[-1]) * slope, np.interp(s, g_s, g_p)))

    bars_ms = np.asarray(bars, dtype=np.float64) * ms_per_tick
    end_ms = end_tick * ms_per_tick
    extra = np.asarray(extra_anchors, dtype=np.float64) * ms_per_tick
    if mode == "grid":
        A = np.unique(np.concatenate([g_s, bars_ms, [end_ms]]))
    elif mode == "bar":
        A = np.unique(np.concatenate([bars_ms, extra, [end_ms]]))
    elif mode.startswith("bars"):
        A = np.unique(np.concatenate([bars_ms[::int(mode[4:])], extra, [end_ms]]))
    else:
        raise ValueError(mode)
    W = _warp(A, T(A))
    on = s_on.copy() if mode == "grid" else W(p_on)
    off = np.maximum(W(p_end), on + 10.0)
    ped = np.c_[W(cc[:, 0]), cc[:, 1]] if len(cc) else np.zeros((0, 2))
    s_tick = np.round(s_on / ms_per_tick)
    rows = np.c_[[n.pitch for n in perf.notes], on / 1000.0, off / 1000.0, vel, s_tick]
    order = np.argsort(rows[:, 1], kind="stable")
    return rows[order], np.c_[ped[:, 0] / 1000.0, ped[:, 1]]


def cut(rows, pedal, tick0, sec0):
    """The part from score tick ``tick0`` on (notes that start there or later), shifted so ``sec0`` is time 0;
    the pedal state at the cut becomes the initial value."""
    keep = rows[:, 4] >= tick0
    r = rows[keep].copy()
    r[:, 1:3] -= sec0
    before = pedal[pedal[:, 0] <= sec0]
    p0 = before[-1, 1] if len(before) else 0.0
    after = pedal[pedal[:, 0] > sec0].copy()
    after[:, 0] -= sec0
    return r, np.r_[[[0.0, p0]], after]


def grid_rows(notes, tpq, bpm, tick0=0):
    """The quantized notes as rows (pitch, onset s, offset s, velocity, score tick), from ``tick0``."""
    spt = 60.0 / bpm / tpq
    return np.array([[p, (s - tick0) * spt, (e - tick0) * spt, v, s] for p, s, e, v in notes], dtype=np.float64)


ENGINE = ("--variation", "1", "--corrector", "1", "--hall", "1")  # as vst/render_midi.py's defaults


def render(rows, pedal, out_wav, rate=1.0, lead=0.2, extra=ENGINE):
    """Render rows/pedal through the C++ engine (pianorender, live scheduling as the plugin): a 24 kHz signal
    (written to ``out_wav`` unless None) that starts at the passage's time 0 (the engine's lead-in is cut off).
    ``rate`` speeds playback up."""
    import soundfile as sf

    with tempfile.TemporaryDirectory() as d:
        ev, wav = os.path.join(d, "events.txt"), os.path.join(d, "out.wav")
        lines = []
        for p, on, off, v, _ in rows:
            lines.append((on / rate + lead, f"on {on / rate + lead:.6f} {int(p)} {int(np.clip(v, 1, 127))}"))
            lines.append((off / rate + lead, f"off {off / rate + lead:.6f} {int(p)}"))
        for t, v in pedal:
            t = max(t, 0.0) / rate + lead
            lines.append((t, f"cc {t:.6f} 64 {int(v)}"))
        lines.sort(key=lambda e: e[0])
        with open(ev, "w") as f:
            f.write("\n".join(e[1] for e in lines) + "\n")
        cmd = [EXE, BUNDLE, ev, wav, "--live", f"{121 / 24000}", "--threads", "3", *extra]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr or r.stdout)
        x, sr = sf.read(wav, always_2d=True)
    x = x[int(round(lead * sr)):]
    if out_wav:
        sf.write(out_wav, x.astype(np.float32), sr)
    return x, sr

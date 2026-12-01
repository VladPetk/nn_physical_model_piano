"""Grown synth: Pianoteq rendered again to see what a passage is made of (docs/grown_synth.md 14.3). CPU; needs the
Pianoteq 6 VST2 that scripts/pianoteq_notes.py hosts.

    python scripts/grown_passage_checks.py notes         # single notes: the soft pedal by velocity, value, sustain pedal
    python scripts/grown_passage_checks.py soft          # each excerpt without the soft-pedal messages / with it full
    python scripts/grown_passage_checks.py half          # the sustain pedal made on / off at 64
    python scripts/grown_passage_checks.py sum           # the notes one at a time, summed; the modal render against it
    python scripts/grown_passage_checks.py sum --pedal   # ... a note that the pedal carries: pedal down from its strike
    python scripts/grown_passage_checks.py tracks        # each note alone under the excerpt's own pedal messages
    python scripts/grown_passage_checks.py keys          # each key's notes together, alone, under the same messages
    python scripts/grown_passage_checks.py restrike      # one key struck twice: the pair against its two strikes alone
    python scripts/grown_passage_checks.py vary          # the same renders from other random states of Pianoteq
    python scripts/grown_passage_checks.py overlaps      # the excerpts' MIDI: strikes on a key that still sounds
    python scripts/grown_passage_checks.py pair          # two keys: the pair against each alone, held and pedalled
    python scripts/grown_passage_checks.py chord         # keys together under the pedal against each alone and summed,
                                                         # both sides from four random states
    python scripts/grown_passage_checks.py sum --set 45 0    # any command with a Pianoteq parameter changed (45: Sympathetic
                                                             # Resonance, 0.5 as rendered); the log gets _set45_0

``tracks`` and ``keys`` sum M renders that each carry Pianoteq's pedal noise (the pedals with no notes sound at about
-85 to -91 dBFS, nearly the same waveform every time), so the pedals' own render is taken off M - 1 times; without that
the sums read several dB too high (as the first runs of these two did).

The excerpts are the 12 of scripts/grown_step3.py (8 s each); a passage is rendered from ``--lead`` s before it. Levels
are of the clean left channel over the 8 s. ``sum``: every note alone, the key held to the note's sounding end (the
pedal on / off at 64, as the modal renders take it), the soft pedal as at its note-on; this is a sum of notes with
Pianoteq's own notes. Logs: ``runs/grown/passages/<cmd>.txt``. Pianoteq varies every strike (level within about
1 dB), so the numbers repeat to a few tenths of a dB.
"""
import argparse
import json
import os
import pickle
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pianoteq_music as M
import pianoteq_notes as P
from pianonn.bench import effective_ends

MUSIC = "data/pianoteq/steinway_d_dry_music"
STATE = os.path.abspath("data/pianoteq/steinway_d_dry/state.bin")
SR = P.SR_OUT
R_FLOOR = 10 ** (-5.4)                                                     # the -54 dBFS floor the modal renders carry
EXTRA = {}                                                                 # --set: Pianoteq parameter index -> value, for every render


def plugin():
    eng, pt = P.make_plugin(STATE)
    for i, v in EXTRA.items():
        pt.set_parameter(i, v)
    return eng, pt


def lv(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-30)


def load(i):
    ex = pickle.load(open("data/pianoteq/bench/bench.pkl", "rb"))
    idx = {r["id"]: r for r in json.load(open(os.path.join(MUSIC, "index.json")))}
    e = ex[i]
    with np.load(os.path.join(MUSIC, idx[e["id"]]["midi"])) as z:
        z = {k: z[k] for k in z.files}
    return e, z, os.path.join(MUSIC, idx[e["id"]]["audio"])


def cut(z, a, b, soft="as"):
    """The MIDI between a and b with times from a; every pedal starts at its value at a. soft: "as", "none", "full"."""
    n = z["notes"]
    m = (n[:, 2] > a) & (n[:, 1] < b)
    nn = n[m].copy()
    nn[:, 1] = np.maximum(nn[:, 1] - a, 0.0)
    nn[:, 2] = np.minimum(nn[:, 2], b) - a
    out = {"notes": nn}
    for name in ("sustain", "sostenuto", "soft"):
        t, v = z[name + "_t"], z[name + "_v"]
        k = int(np.searchsorted(t, a, side="right")) - 1
        mm = (t > a) & (t < b)
        tt, vv = np.concatenate([[0.0], t[mm] - a]), np.concatenate([[float(v[k]) if k >= 0 else 0.0], v[mm]])
        if name == "soft" and soft != "as":
            tt, vv = np.array([0.0]), np.array([0.0 if soft == "none" else 127.0])
        out[name + "_t"], out[name + "_v"] = tt, vv
    return out


def render(z, seconds, jitter=0):
    """jitter: that many short strikes before the render, which moves Pianoteq's strike-to-strike variation on."""
    with tempfile.TemporaryDirectory() as d:
        mid = os.path.join(d, "x.mid")
        M.write_midi(z, mid)
        eng, pt = plugin()
        P.flush(eng, pt)
        for _ in range(jitter):
            P.strike(eng, pt, 60, 40, 0.05, 0.05)
            P.flush(eng, pt)
        pt.load_midi(mid, clear_previous=True, beats=False, all_events=True)
        eng.render(seconds)
        x = eng.get_audio()[:2].astype(np.float64)
    return (resample_poly(x, 1, P.SR_RENDER // P.SR_OUT, axis=1) * P.GAIN)[0]


def window(a_, i):
    e, z, audio = load(i)
    ts = e["ts"]
    a, b = max(ts - a_.lead, 0.0), ts + 8.5
    return e, z, audio, ts, a, b, int((ts - a) * SR)


def by_second(x, y, f=lv):
    return " ".join(f"{f(x[s * SR:(s + 1) * SR]) - lv(y[s * SR:(s + 1) * SR]):+5.1f}" for s in range(8))


def cmd_notes(a, log):
    eng, pt = plugin()
    P.flush(eng, pt)
    on = int(round(P.PRE * SR))
    first = lambda y: 10 * np.log10(np.mean(y[0, on:on + SR].astype(np.float64) ** 2) + 1e-30)
    log("single notes, level over the first second (3 takes each): the soft pedal at 0.5 and 1 against none, the sustain pedal up and down")
    for key in (45, 57):
        for vel in (11, 23, 35, 55):
            row = []
            for sustain in (0.0, 1.0):
                base = None
                for soft in (0.0, 0.5, 1.0):
                    ls = []
                    for _ in range(3):
                        ls.append(first(P.strike(eng, pt, key, vel, 1.2, 0.2, sustain, soft)))
                        P.flush(eng, pt)
                    m = float(np.mean(ls))
                    if soft == 0.0:
                        base = m
                        row.append(f"sustain {sustain:g}: {m:6.1f} dBFS (takes within {max(ls) - min(ls):.1f})")
                    else:
                        row.append(f"soft {soft:g}: {m - base:+5.1f}")
            log(f"   key {key} velocity {vel}: " + " | ".join(row))


def cmd_soft(a, log):
    log("each excerpt rendered again: as it is, without the soft-pedal messages, with the soft pedal at 127 throughout")
    for i in a.excerpts:
        e, z, audio, ts, t0, t1, w0 = window(a, i)
        if float(np.max(cut(z, t0, t1)["soft_v"])) <= 0:
            log(f"   excerpt {i}: the soft pedal is up throughout")
            continue
        ref = sf.read(audio, start=int(ts * SR), frames=8 * SR, dtype="float64", always_2d=True)[0][:, 0]
        res = {k: render(cut(z, t0, t1, k), t1 - t0)[w0:w0 + 8 * SR] for k in ("as", "none", "full")}
        log(f"   excerpt {i}: the set's own audio {lv(ref):6.1f} dBFS | again as it is {lv(res['as']):6.1f} | without the soft pedal {lv(res['none']) - lv(res['as']):+5.1f} dB "
            f"(by second {by_second(res['none'], res['as'])}) | the soft pedal full {lv(res['full']) - lv(res['as']):+5.1f} dB")


def cmd_half(a, log):
    log("each excerpt rendered as it is and with the sustain pedal made on / off at 64")
    for i in a.excerpts:
        e, z, audio, ts, t0, t1, w0 = window(a, i)
        zc = cut(z, t0, t1)
        y0 = render(zc, t1 - t0)[w0:w0 + 8 * SR]
        zb = dict(zc)
        zb["sustain_v"] = np.where(zc["sustain_v"] >= 64, 127.0, 0.0)
        y1 = render(zb, t1 - t0)[w0:w0 + 8 * SR]
        sv = zc["sustain_v"]
        log(f"   excerpt {i}: as it is {lv(y0):6.1f} dBFS | the pedal on / off at 64: {lv(y1) - lv(y0):+5.1f} dB (by second {by_second(y1, y0)}) | "
            f"pedal values between 10 and 110: {100 * np.mean((sv > 10) & (sv < 110)):.0f} %")


def cmd_sum(a, log):
    lvn = lambda x: 10 * np.log10(max(np.mean(x ** 2) - R_FLOOR, 1e-12))
    log("the passage against its notes rendered one at a time in Pianoteq and summed" + (" (a note that the pedal carries: the pedal down from its strike)" if a.pedal else "")
        + f"; and the modal render ({a.modal}) against that sum")
    rows, secs = [], []
    for i in a.excerpts:
        t_start = time.time()
        e, z, audio, ts, t0, t1, w0 = window(a, i)
        whole = render(cut(z, t0, t1), t1 - t0)[w0:w0 + 8 * SR]
        notes = z["notes"]
        ends = effective_ends(notes, z["sustain_t"], z["sustain_v"])
        sel = [j for j in range(len(notes)) if ends[j] + 1.5 > ts and notes[j, 1] < ts + 8.0]
        eng, pt = plugin()
        P.flush(eng, pt)
        mix = np.zeros(8 * SR)
        for j in sel:
            p, on, off, v = notes[j]
            k = int(np.searchsorted(z["soft_t"], on, side="right")) - 1
            w = float(np.clip(z["soft_v"][k] / 127.0, 0, 1)) if k >= 0 else 0.0
            vel = int(max(1, min(127, v)))
            if a.pedal and ends[j] > off + 0.05:
                y = P.strike(eng, pt, int(p), vel, float(max(off - on, 0.02)), float(min(ends[j] - off, 60.0)) + 0.1, 1.0, w)[0].astype(np.float64)
                n1, fade = int((P.PRE + ends[j] - on) * SR), int(0.05 * SR)
                if n1 < len(y):
                    m = min(fade, len(y) - n1)
                    y[n1:n1 + m] *= np.linspace(1.0, 0.0, fade)[:m]
                    y[n1 + m:] = 0.0
            else:
                y = P.strike(eng, pt, int(p), vel, float(min(max(ends[j] - on, 0.02), 60.0)), 1.5, 0.0, w)[0].astype(np.float64)
            P.flush(eng, pt)
            s0 = int(round((on - P.PRE - ts) * SR))
            a0, b0 = max(s0, 0), min(s0 + len(y), len(mix))
            if b0 > a0:
                mix[a0:b0] += y[a0 - s0:b0 - s0]
        line = f"   excerpt {i}: {len(sel)} notes; the passage {lv(whole):6.1f} dBFS | Pianoteq's notes summed {lv(mix) - lv(whole):+5.1f} dB re the passage (by second {by_second(mix, whole)})"
        mp = os.path.join(a.modal, f"excerpt{i:02d}_modal.wav")
        d_mod = np.nan
        if os.path.exists(mp):
            mod = sf.read(mp)[0][:8 * SR]
            d_mod = lvn(mod) - lv(mix)
            secs += [lvn(mod[k * SR:(k + 1) * SR]) - lv(mix[k * SR:(k + 1) * SR]) for k in range(8) if lv(mix[k * SR:(k + 1) * SR]) > -70.0]
            line += f" | the modal render {d_mod:+5.1f} dB re that sum (by second {by_second(mod, mix, lvn)})"
        log(line + f"; {time.time() - t_start:.0f} s")
        rows.append((lv(mix) - lv(whole), d_mod))
    if secs:
        b = np.array(secs)
        log(f"   the modal render re that sum, second by second ({len(b)} seconds in which the sum is over -70 dBFS): within 1 dB in {100 * np.mean(np.abs(b) <= 1):.0f} %, "
            f"within 2 dB in {100 * np.mean(np.abs(b) <= 2):.0f} %; the largest {b[np.argmax(np.abs(b))]:+.1f} dB")
    if len(rows) > 1:
        r = np.array(rows)
        log(f"   over {len(rows)} excerpts: Pianoteq's notes summed re the passage, median {np.median(r[:, 0]):+.2f} dB ({r[:, 0].min():+.1f} to {r[:, 0].max():+.1f}); "
            f"the modal render re that sum, median {np.nanmedian(r[:, 1]):+.2f} dB ({np.nanmin(r[:, 1]):+.1f} to {np.nanmax(r[:, 1]):+.1f})")


def cmd_tracks(a, log):
    log("the passage against its notes rendered one at a time, each under the excerpt's own pedal messages, and summed")
    for i in a.excerpts:
        t_start = time.time()
        e, z, audio, ts, t0, t1, w0 = window(a, i)
        zc = cut(z, t0, t1)
        whole = render(zc, t1 - t0)[w0:w0 + 8 * SR]
        ends = effective_ends(zc["notes"], zc["sustain_t"], zc["sustain_v"])
        n = zc["notes"][ends + 1.5 > ts - t0]                                # the notes that can still sound in the 8 s
        z0 = dict(zc)
        z0["notes"] = zc["notes"][:0]
        ped = render(z0, t1 - t0)[w0:w0 + 8 * SR]                            # the pedals with no notes
        mix = np.zeros(8 * SR)
        for j in range(len(n)):
            z1 = dict(zc)
            z1["notes"] = n[j:j + 1]
            mix += render(z1, t1 - t0)[w0:w0 + 8 * SR]
        cor = mix - (len(n) - 1) * ped
        log(f"   excerpt {i}: {len(n)} notes; the passage {lv(whole):6.1f} dBFS, the pedals alone {lv(ped):6.1f} | each note alone under the excerpt's pedals, summed {lv(cor) - lv(whole):+5.1f} dB "
            f"(by second {by_second(cor, whole)}); with the pedals' sound left in every render {lv(mix) - lv(whole):+5.1f} dB; {time.time() - t_start:.0f} s")


def cmd_keys(a, log):
    log("the passage against its keys rendered one at a time (all of a key's notes together, under the excerpt's own pedal messages) and summed")
    rows = []
    for i in a.excerpts:
        t_start = time.time()
        e, z, audio, ts, t0, t1, w0 = window(a, i)
        zc = cut(z, t0, t1)
        whole = render(zc, t1 - t0)[w0:w0 + 8 * SR]
        mix = np.zeros(8 * SR)
        keys = sorted({int(p) for p in zc["notes"][:, 0]})
        z0 = dict(zc)
        z0["notes"] = zc["notes"][:0]
        ped = render(z0, t1 - t0)[w0:w0 + 8 * SR]                            # the pedals with no notes
        for k in keys:
            z1 = dict(zc)
            z1["notes"] = zc["notes"][zc["notes"][:, 0] == k]
            mix += render(z1, t1 - t0)[w0:w0 + 8 * SR]
        cor = mix - (len(keys) - 1) * ped
        rows.append(lv(cor) - lv(whole))
        log(f"   excerpt {i}: {len(zc['notes'])} notes on {len(keys)} keys; the passage {lv(whole):6.1f} dBFS, the pedals alone {lv(ped):6.1f} | the keys one at a time, summed {rows[-1]:+5.1f} dB "
            f"(by second {by_second(cor, whole)}); with the pedals' sound left in every render {lv(mix) - lv(whole):+5.1f} dB; {time.time() - t_start:.0f} s")
    if len(rows) > 1:
        log(f"   over {len(rows)} excerpts: median {np.median(rows):+.2f} dB ({np.min(rows):+.1f} to {np.max(rows):+.1f})")


def cmd_restrike(a, log):
    """One key struck twice, 1.5 s apart, the key up between: the pair rendered together against its two strikes
    rendered alone and summed, and against the second strike alone. First strike velocity 70, second 30, so a second
    strike that takes the string over shows as a drop."""
    log("one key struck twice (velocities 70 then 30, 1.5 s apart, each key-down 0.3 s): level after the second strike, dB re the two strikes alone summed")

    def piece(key, strikes, pedal):
        return {"notes": np.array([[key, t, t + 0.3, v] for t, v in strikes], float).reshape(-1, 4), "sustain_t": np.array([0.0]), "sustain_v": np.array([float(pedal)]),
                "sostenuto_t": np.array([0.0]), "sostenuto_v": np.array([0.0]), "soft_t": np.array([0.0]), "soft_v": np.array([0.0])}

    w = lambda x, a0, b0: lv(x[int(a0 * SR):int(b0 * SR)])
    for pedal in (127, 50, 0):
        for key in (45, 57, 33):
            both = render(piece(key, [(0.5, 70), (2.0, 30)], pedal), 5.0)
            first = render(piece(key, [(0.5, 70)], pedal), 5.0)
            second = render(piece(key, [(2.0, 30)], pedal), 5.0)
            tot = first + second - render(piece(key, [], pedal), 5.0)       # the pedal's own sound once, not twice
            log(f"   pedal {pedal:3d}, key {key}: 2.05-3 s: the pair {w(both, 2.05, 3.0) - w(tot, 2.05, 3.0):+5.1f}, the second alone {w(second, 2.05, 3.0) - w(tot, 2.05, 3.0):+5.1f} | "
                f"3-4.5 s: the pair {w(both, 3.0, 4.5) - w(tot, 3.0, 4.5):+5.1f}, the second alone {w(second, 3.0, 4.5) - w(tot, 3.0, 4.5):+5.1f} | "
                f"the first alone at 2.05-3 s {w(first, 2.05, 3.0):6.1f} dBFS, the second alone {w(second, 2.05, 3.0):6.1f} dBFS")


def cmd_vary(a, log):
    """How far Pianoteq's own variation moves a passage's level: the same excerpt from four random states."""
    log("each excerpt rendered from four random states of Pianoteq (0 to 3 short strikes before the render): level over the 8 s")
    sp = []
    for i in a.excerpts:
        e, z, audio, ts, t0, t1, w0 = window(a, i)
        zc = cut(z, t0, t1)
        whole = [lv(render(zc, t1 - t0, jitter=j)[w0:w0 + 8 * SR]) for j in range(4)]
        sp.append(max(whole) - min(whole))
        log(f"   excerpt {i}: " + " ".join(f"{x:6.1f}" for x in whole) + f" dBFS; spread {sp[-1]:.1f} dB")
    log(f"   spread over {len(sp)} excerpts: median {np.median(sp):.1f} dB, largest {np.max(sp):.1f} dB")


def cmd_pair(a, log):
    """Two keys, the first held for 4 s from 0.5 s, the second struck at 1.5 s for 0.3 s: the pair against the two
    rendered alone and summed, with no pedal (the first key's strings are free only while it is held) and with the
    pedal down. Three random states of the pair give the variation."""
    log("two keys (velocity 60; the first held 0.5-4.5 s, the second struck at 1.5 s for 0.3 s): the pair re the two alone summed, dB, from three random states; then the same with the first key not held (0.3 s)")

    def piece(notes, pedal):
        return {"notes": np.array(notes, float).reshape(-1, 4), "sustain_t": np.array([0.0]), "sustain_v": np.array([float(pedal)]),
                "sostenuto_t": np.array([0.0]), "sostenuto_v": np.array([0.0]), "soft_t": np.array([0.0]), "soft_v": np.array([0.0])}

    w = lambda x, a0, b0: lv(x[int(a0 * SR):int(b0 * SR)])
    for pedal in (0, 127):
        for k1, k2, what in ((45, 57, "an octave"), (45, 52, "a fifth"), (57, 45, "an octave below"), (45, 50, "a fourth"), (45, 47, "a tone")):
            row = []
            for hold in (4.0, 0.3):
                n1, n2 = [k1, 0.5, 0.5 + hold, 60], [k2, 1.5, 1.8, 60]
                tot = render(piece([n1], pedal), 5.5) + render(piece([n2], pedal), 5.5) - render(piece([], pedal), 5.5)
                pairs = [render(piece([n1, n2], pedal), 5.5, jitter=j) for j in range(3)]
                row.append(f"{'held' if hold > 1 else 'not held'}: 1.55-2.5 s " + " ".join(f"{w(x, 1.55, 2.5) - w(tot, 1.55, 2.5):+5.1f}" for x in pairs)
                           + " | 2.5-4.5 s " + " ".join(f"{w(x, 2.5, 4.5) - w(tot, 2.5, 4.5):+5.1f}" for x in pairs))
            log(f"   pedal {pedal:3d}, keys {k1} and {k2} ({what}): " + " || ".join(row))


def cmd_chord(a, log):
    """Keys struck under the pedal, together and one at a time: the level of the notes together against the sum of the
    notes alone, each side from four random states (mean and range of the level in dB), so that Pianoteq's variation
    of a note's tail from strike to strike is on both sides. Pairs as in `pair`, and the seven keys excerpt 11
    strikes in its third second at its velocities, with and without the soft pedal."""
    log("keys under the pedal, together re each alone summed: mean over four random states of each side (ranges of the two sides), dB")

    def piece(notes, soft):
        return {"notes": np.array(notes, float).reshape(-1, 4), "sustain_t": np.array([0.0]), "sustain_v": np.array([127.0]),
                "sostenuto_t": np.array([0.0]), "sostenuto_v": np.array([0.0]), "soft_t": np.array([0.0]), "soft_v": np.array([float(soft)])}

    def run(name, notes, soft, wins):
        ped = render(piece([], soft), 5.5)
        tog = [render(piece(notes, soft), 5.5, jitter=j) for j in range(4)]
        alone = [sum(render(piece([n], soft), 5.5, jitter=j) for n in notes) - (len(notes) - 1) * ped for j in range(4)]
        row = []
        for a0, b0 in wins:
            w = lambda x: lv(x[int(a0 * SR):int(b0 * SR)])
            t, u = np.array([w(x) for x in tog]), np.array([w(x) for x in alone])
            row.append(f"{a0:g}-{b0:g} s: {t.mean() - u.mean():+5.1f} (together {t.max() - t.min():.1f}, alone summed {u.max() - u.min():.1f})")
        log(f"   {name}: " + " | ".join(row))

    for k1, k2, what in ((45, 57, "an octave"), (45, 52, "a fifth"), (45, 50, "a fourth"), (45, 47, "a tone")):
        run(f"keys {k1} and {k2} ({what}), velocity 60, 1 s apart", [[k1, 0.5, 0.8, 60], [k2, 1.5, 1.8, 60]], 0, [(1.55, 2.5), (2.5, 4.5)])
    ch = [(33, 23), (45, 11), (57, 23), (40, 26), (52, 29), (49, 14), (61, 35)]
    for soft in (127, 0):
        run(f"seven keys {[k for k, _ in ch]} at velocities {[v for _, v in ch]}, 20 ms apart, soft pedal {soft}",
            [[k, 0.5 + 0.02 * i, 1.0 + 0.02 * i, v] for i, (k, v) in enumerate(ch)], soft, [(0.7, 1.5), (1.5, 3.0), (3.0, 5.0)])


def cmd_overlaps(a, log):
    log("the excerpts' MIDI from --lead s before: strikes on a key whose earlier note still sounds (pedal on / off at 64), and notes of one key that overlap as written")
    for i in a.excerpts:
        e, z, audio, ts, t0, t1, w0 = window(a, i)
        n = z["notes"]
        ends = effective_ends(n, z["sustain_t"], z["sustain_v"])
        m = (n[:, 2] > t0) & (n[:, 1] < t1)
        idx = np.nonzero(m)[0]
        re = ov = 0
        for j in idx:
            same = idx[(n[idx, 0] == n[j, 0]) & (n[idx, 1] < n[j, 1])]
            re += bool(np.any(ends[same] > n[j, 1]))
            ov += bool(np.any(n[same, 2] > n[j, 1]))
        log(f"   excerpt {i}: {len(idx)} notes on {len(set(n[idx, 0]))} keys; {re} strikes ({100 * re / max(len(idx), 1):.0f} %) on a key that still sounds; {ov} overlap an earlier note of the key as written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["notes", "soft", "half", "sum", "tracks", "keys", "restrike", "vary", "overlaps", "pair", "chord"])
    ap.add_argument("--set", type=float, nargs="*", default=[], help="Pianoteq parameters for every render: index value [index value ...]")
    ap.add_argument("--excerpts", type=int, nargs="*", default=list(range(12)))
    ap.add_argument("--lead", type=float, default=40.0, help="seconds of the piece rendered before the excerpt")
    ap.add_argument("--pedal", action="store_true")
    ap.add_argument("--modal", default="samples/grown_modal", help="sum: the modal renders to compare (excerptNN_modal.wav)")
    ap.add_argument("--out", default="runs/grown/passages")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    EXTRA.update({int(i): float(v) for i, v in zip(a.set[::2], a.set[1::2])})
    fh = open(os.path.join(a.out, a.cmd + ("_pedal" if a.pedal else "") + "".join(f"_set{i}_{v:g}" for i, v in EXTRA.items()) + ".txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    {"notes": cmd_notes, "soft": cmd_soft, "half": cmd_half, "sum": cmd_sum, "tracks": cmd_tracks, "keys": cmd_keys, "restrike": cmd_restrike, "vary": cmd_vary, "overlaps": cmd_overlaps, "pair": cmd_pair, "chord": cmd_chord}[a.cmd](a, log)

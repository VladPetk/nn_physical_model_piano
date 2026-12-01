"""Grown synth: notes and passages from the MIDI alone (docs/grown_synth.md). CPU only.

    python scripts/grown_play.py burst --excerpts 2 5 10 11 0      # the strikes' mean unit innovations, per key
    python scripts/grown_play.py play --excerpts 2 5 10 11 0       # the passages rendered from the MIDI
    python scripts/grown_play.py check                             # single notes at the held-out velocities

No network: each key's grown bank (scripts/grown_step3.py bank) is run free, driven by an innovation built from the
key and the velocity alone. ``burst``: per key and recorded velocity, the mean over the takes of the innovation
divided by the level the filter predicts, from 2 ms before the note-on for 500 ms, and the share the takes do not
have in common. The takes are averaged where they lie: a unit innovation means its sound only at the place it holds in
the filter's gain schedule, and moved by 2 samples at the strike it becomes a broadband burst (docs/grown_synth.md
14.6; tables built before 2026-12-01 were shifted and carry that burst). ``play``: every note of a passage rendered
alone (the two neighbouring velocities' bursts each played through the filter of its own velocity, the sounds brought
to one delay and mixed; after it white noise at the predicted level over the floor; the
damper's decay once the key and the pedal are up), the notes summed, and the floor's white noise added once. This is a sum of single notes: no sympathetic strings, no re-strike interaction.
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import soundfile as sf

from pianonn import grown, grown_fit as gf, grown_music as gm

import grown_step2 as s2
import grown_step3 as s3

SR = grown.SR
LEAD = 48                      # samples before the note-on
NB = int(0.5 * SR)             # the burst table's length


def note_bank(key, vel, dur, end, models, damp, R, bw, T, pad, tail):
    """The filter of one note alone (note-on pad s into a buffer of T samples). The burst tables are measured with
    this filter and played back through it: an innovation means the same sound only under the same gains."""
    notes = np.array([[key, 0.0, dur, vel]], dtype=np.float64)
    return gm.assemble(np.zeros(T), R, -pad, notes, np.array([end]), models, damp, bw, ftol=0.0, tail=tail)[0]


def cmd_burst(a):
    src = os.path.join(a.out, f"bank_n{int(-a.noise)}")
    keys = a.keys or s3.keys_of(s3.excerpts(a.excerpts))
    for key in keys:
        p = os.path.join(src, f"key{key}.npz")
        q = os.path.join(src, f"key{key}_burst{'_clean' if a.clean_takes else ''}.npz")
        if not os.path.exists(p) or os.path.exists(q):
            continue
        t0 = time.perf_counter()
        m = gf.load_model(p)
        # --clean_takes: the takes without the added floor (the filter keeps the floor it was built for)
        train, held, _ = s2.load_key(key, -200.0 if a.clean_takes else a.noise, 3.0)
        allc = train + held
        Rd = 10 ** (a.noise / 10)
        vels = sorted({c.vel for c in allc})

        dk = {key: float(np.load(p)["damp"])}

        def unit(c):
            b = note_bank(key, c.vel, 3.0, 3.0, {key: m}, dk, Rd, a.bw, len(c.y), c.on / SR, 0.0)
            e, ex = b.run(c.y, want_F=True)
            return e / np.sqrt(ex["F"])

        us = dict(zip([(c.vel, c.take) for c in allc], grown.pmap(unit, allc)))
        mean, resid, share = [], [], []
        for v in vels:
            cs = sorted([c for c in allc if c.vel == v], key=lambda c: c.take)
            on = cs[0].on
            # not shifted onto one another (the takes of a velocity arrive within a few samples): see the header
            seg = np.stack([us[(c.vel, c.take)][c.on - LEAD:c.on + NB] for c in cs])
            mu = seg.mean(0)
            n = len(seg)
            # the unshared variance per sample (smoothed over 2 ms), unbiased for n takes
            var = np.convolve(np.sum((seg - mu) ** 2, 0) / max(n - 1, 1), np.ones(48) / 48, "same")
            mean.append(mu)
            resid.append(np.sqrt(np.clip(var, 0.02, 4.0)))
            share.append(float(1 - np.sum((seg - mu) ** 2) / (n - 1) * n / np.sum(seg ** 2)))
        np.savez(q, vels=np.array(vels), mean=np.stack(mean), resid=np.stack(resid), share=np.array(share))
        print(f"key {key}: {len(vels)} velocities; the takes' shared part of the unit innovation over the first 500 ms: "
              f"median {np.median(share):.2f} (min {min(share):.2f}); {time.perf_counter() - t0:.0f} s", flush=True)


def _shift(x, s):
    """x delayed by s samples (s < 0: advanced), zeros shifted in."""
    if s == 0:
        return x
    y = np.zeros_like(x)
    if s > 0:
        y[s:] = x[:-s]
    else:
        y[:s] = x[-s:]
    return y


def burst_layers(tab, vel, align=True, span=96):
    """The two recorded velocities around vel, as [(weight, delay, velocity, mean row, residual row)]: each row is to
    be played through the filter of its own velocity as it is, and its SOUND then delayed by `delay` samples and
    weighted. The strike arrives later at lower velocities (from a few samples to a millisecond or more between
    neighbouring velocities), so the two sounds are brought to the delay the target velocity would have (the rows' lag
    by cross-correlation over the first 50 ms, searched over +-4 ms; none if they correlate under 0.5)."""
    v = tab["vels"]
    i = int(np.clip(np.searchsorted(v, vel) - 1, 0, len(v) - 2))
    w = float(np.clip((vel - v[i]) / (v[i + 1] - v[i]), 0.0, 1.0))
    a, b = tab["mean"][i], tab["mean"][i + 1]
    lag = 0
    if align:
        n = 1200
        cc = [np.dot(a[span:n - span], b[span + s:n - span + s]) for s in range(-span, span + 1)]
        k = int(np.argmax(cc))
        if cc[k] > 0.5 * np.sqrt(np.dot(a[span:n - span], a[span:n - span]) * np.dot(b[span:n - span], b[span:n - span])):
            lag = k - span                           # b(t + lag) ~ a(t): b lies lag samples later than a
    sa, sb = int(round(w * lag)), int(round(w * lag)) - lag
    return [o for o in ((1 - w, sa, int(v[i]), a, tab["resid"][i]), (w, sb, int(v[i + 1]), b, tab["resid"][i + 1])) if o[0] > 0]


def burst_for(tab, vel, align=True, span=24):
    """The mean unit innovation at a velocity between two recorded ones, the two rows shifted to one delay and mixed.
    A model of the innovation for a code length (scripts/grown_net.py) only: NOT to be played, a shifted row no longer
    fits the filter's gains at the strike (see the header; play uses burst_layers)."""
    v = tab["vels"]
    i = int(np.clip(np.searchsorted(v, vel) - 1, 0, len(v) - 2))
    w = float(np.clip((vel - v[i]) / (v[i + 1] - v[i]), 0.0, 1.0))
    a, b = tab["mean"][i], tab["mean"][i + 1]
    lag = 0
    if align:
        n = 1200
        cc = [np.dot(a[span:n - span], b[span + s:n - span + s]) for s in range(-span, span + 1)]
        k = int(np.argmax(cc))
        if cc[k] > 0.5 * np.sqrt(np.dot(a[span:n - span], a[span:n - span]) * np.dot(b[span:n - span], b[span:n - span])):
            lag = k - span                           # b(t + lag) ~ a(t): b lies lag samples later than a
    sa, sb = int(round(w * lag)), int(round(w * lag)) - lag
    return ((1 - w) * _shift(a, sa) + w * _shift(b, sb),
            (1 - w) * _shift(tab["resid"][i], sa) + w * _shift(tab["resid"][i + 1], sb))


def render_note(key, vel, dur, end, models, damp, bursts, R, bw, rng, tail=0.6, pad=0.01, burst_ms=500.0, resid=False,
                after=True, own=False):
    """One note alone, from 10 ms before its note-on to tail after its sound ends. dur: key down (s); end: when the
    sound stops being held (the pedal). burst_ms: how long the mean strike innovation drives the bank; resid: add
    white noise for the takes' unshared share during it (this moves the note's level by +-1-2 dB between draws, which
    takes do not do); after: white noise at the predicted level over the floor after the burst. own: the note's own
    part only, the free run less the share R / F of its innovation that is floor."""
    T = int((pad + end + tail) * SR)
    on = int(pad * SR)
    a, z = on - LEAD, min(on + min(int(burst_ms * 1e-3 * SR), NB), T)
    n = z - a
    g = np.ones(n)
    k = min(96, n // 2)
    g[-k:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)

    def run(v, make):
        bank = note_bank(key, v, dur, end, models, damp, R, bw, T, pad, tail)
        F = bank.run(np.zeros(T), want_F=True)[1]["F"]
        e = make(F)
        x = bank.run(e, freerun=True)
        return x - e * R / F if own else x

    def noise(F):
        e = np.sqrt(np.maximum(F - R, 0.0)) * rng.normal(size=T)
        e[a:z] *= np.sqrt(1 - g ** 2)
        return e

    y = run(vel, noise) if after else np.zeros(T)
    for w, sh, vl, mu, rs in burst_layers(bursts[key], vel):
        def burst(F):
            e = np.zeros(T)
            e[a:z] = np.sqrt(F[a:z]) * g * (mu[:n] + (rs[:n] * rng.normal(size=n) if resid else 0.0))
            return e
        # each velocity through the filter of that velocity (the gains its innovation was measured with), then the sounds mixed
        y += w * _shift(run(vl, burst), sh)
    return y


def cmd_play(a):
    exs = s3.excerpts(a.excerpts)
    R = 10 ** (a.noise / 10)
    dst = a.samples + ("_clean" if a.clean else "")
    os.makedirs(dst, exist_ok=True)
    sub = "FLOAT" if a.clean else "PCM_16"
    src = os.path.join(a.out, f"bank_n{int(-a.noise)}")
    lines = []
    for e in exs:
        t0 = time.perf_counter()
        need = s3.keys_of([e])
        models, damp = s3.load_bank(a, need)
        bt = "_burst_clean.npz" if a.clean_takes else "_burst.npz"
        bursts = {k: np.load(os.path.join(src, f"key{k}{bt}")) for k in models if os.path.exists(os.path.join(src, f"key{k}{bt}"))}
        keys = [k for k in need if k in models and k in bursts]
        T = len(e["x"])
        t1 = e["t0"] + T / SR
        sel = [i for i, ((p, on, off, v), en) in enumerate(zip(e["notes"], e["ends"])) if int(p) in keys and on < t1 and en + 0.6 > e["t0"]]
        rng = np.random.default_rng([3, e["i"]])
        seeds = rng.integers(0, 2 ** 31, len(sel))

        def one(j):
            p, on, off, v = e["notes"][sel[j]]
            y = render_note(int(p), int(round(v)), off - on, e["ends"][sel[j]] - on, models, damp, bursts, R, a.bw, np.random.default_rng(seeds[j]),
                            burst_ms=a.burst_ms, own=a.clean and not a.clean_takes, after=not a.no_after)
            return (on - 0.01 - e["t0"]) * SR, y

        mix = np.zeros(T)
        for s0, y in grown.pmap(one, list(range(len(sel)))):
            s0 = int(round(s0))
            a0, b0 = max(s0, 0), min(s0 + len(y), T)
            if b0 > a0:
                mix[a0:b0] += y[a0 - s0:b0 - s0]
        ref = e["x"].copy()
        if not a.clean:                                                    # --clean: no floor on either
            mix += rng.normal(0, np.sqrt(R), T)
            ref += np.random.default_rng([7, e["i"]]).normal(0, np.sqrt(R), T)
        pre = e["pre"]
        tag = f"excerpt{e['i']:02d}"
        sf.write(os.path.join(dst, f"{tag}_pianoteq.wav"), ref[pre:], SR, subtype=sub)
        sf.write(os.path.join(dst, f"{tag}_grown_from_midi.wav"), np.clip(mix[pre:], -1, 1), SR, subtype=sub)
        lv = lambda x: 10 * np.log10(np.mean(x[pre:] ** 2))
        line = (f"excerpt {e['i']} ({e['id'][16:46]}): {len(sel)} notes on {len(keys)} of {len(need)} keys; level Pianoteq {lv(ref):.1f} dBFS, "
                f"from the MIDI {lv(mix):.1f} dBFS; {time.perf_counter() - t0:.0f} s")
        print(line, flush=True)
        lines.append(line)
    open(os.path.join(dst, "README.txt"), "w").write(
        "Grown synth: passages rendered from the MIDI alone (docs/grown_synth.md), against Pianoteq's render of the same MIDI\n"
        "(left channel, white noise at %g dBFS added to both). No network: the grown banks driven by each key's mean strike\n"
        "innovation; a sum of single notes (no sympathetic strings, no re-strike interaction).\n" % a.noise + "\n".join(lines) + "\n")


def cmd_check(a):
    """Single notes at the held-out velocities (50, 90) from the key and the velocity alone: the burst interpolated
    from the neighbouring velocities' tables (the held-out rows removed). Per key: the RMS difference of the partial
    envelopes against each of the three takes (as scripts/grown_step2.py render) and the level over the first second,
    for a burst of 100 or 500 ms, with white noise at the predicted level after it or with nothing; against what two
    takes differ by, and against a take of a neighbouring velocity brought to the right level (what a sampler with
    these velocity layers would play)."""
    mined = json.load(open("runs/pianoteq/measure/mined.json"))
    from pianonn.music_analysis import key_partials
    P = key_partials(mined, 10000.0)
    R = 10 ** (a.noise / 10)
    src = os.path.join(a.out, f"bank_n{int(-a.noise)}")
    keys = a.keys or [24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96]
    variants = [(500.0, False), (500.0, True), (100.0, False), (100.0, True)]
    os.makedirs(os.path.join(a.out, "from_midi"), exist_ok=True)
    fh = open(os.path.join(a.out, "from_midi", "check.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    log(f"notes from the MIDI alone at the held-out velocities, noise {a.noise:g} dBFS: envelope error (dB) / level over the first 1 s re the takes (dB); "
        "variants: burst ms, then + = white noise at the predicted level after it, - = nothing")
    rows = []
    for key in keys:
        if not (os.path.exists(os.path.join(src, f"key{key}.npz")) and os.path.exists(os.path.join(src, f"key{key}_burst.npz"))):
            continue
        models, damp = s3.load_bank(a, [key])
        tab = np.load(os.path.join(src, f"key{key}_burst.npz"))
        keep = ~np.isin(tab["vels"], s2.HELD)
        bursts = {key: {"vels": tab["vels"][keep], "mean": tab["mean"][keep], "resid": tab["resid"][keep]}}
        train, held, clean = s2.load_key(key, a.noise, 3.0)
        on = held[0].on
        f_tab = P[key]
        peaks = s2.spectral_peaks(clean, {c.vel for c in train}, on, f_tab, half=min(0.3 * f_tab[0], 25.0))
        fcs = f_tab[:12][peaks[:12, 1] > 15][:10]
        half = min(25.0, 0.45 * f_tab[0])
        nenv = s2.partial_env(np.random.default_rng(1).normal(0, np.sqrt(R), len(held[0].y)), on, fcs, half)
        nlev = 10 * np.log10(np.mean(10 ** (nenv / 10), 1))
        rng = np.random.default_rng([11, key])
        lv = lambda x: 10 * np.log10(np.mean(x[on:on + SR] ** 2))
        out = {"another": [], "level_takes": [], "layer": []}
        vs = sorted({c.vel for c in train})
        for vel in s2.HELD:
            takes = sorted([c for c in held if c.vel == vel], key=lambda c: c.take)
            envs = [s2.partial_env(c.y, on, fcs, half) for c in takes]
            masks = [e > (nlev[:, None] + 10.0) for e in envs]
            err = lambda x: float(np.mean([np.sqrt(np.mean((s2.partial_env(x, on, fcs, half) - e)[m] ** 2)) for e, m in zip(envs, masks) if m.any()]))
            out["another"] += [float(np.sqrt(np.mean((envs[i] - envs[j])[masks[j]] ** 2))) for i in range(3) for j in range(3) if i != j and masks[j].any()]
            ref = float(np.mean([lv(c.y) for c in takes]))
            out["level_takes"].append(float(np.std([lv(c.y) for c in takes])))
            # a sampler's answer: the clean takes of the two neighbouring velocities, brought to the takes' level
            for vn in (max(v for v in vs if v < vel), min(v for v in vs if v > vel)):
                for tk in range(3):
                    x = clean[(vn, tk)][:len(takes[0].y)]
                    g = 10 ** ((ref - 10 * np.log10(np.mean(x[on:on + SR] ** 2) + R)) / 20)
                    out["layer"].append(err(g * x + rng.normal(0, np.sqrt(R), len(x))))
            for bm, after in variants:
                y = render_note(key, vel, 3.0, 3.0, models, damp, bursts, R, a.bw, rng, tail=0.0, pad=on / SR, burst_ms=bm, after=after)
                y = y[:len(takes[0].y)] + rng.normal(0, np.sqrt(R), len(takes[0].y))
                out.setdefault((bm, after), []).append((err(y), lv(y) - ref))
        rows.append((key, out))
        log(f"   key {key:3d}: two takes {np.mean(out['another']):5.2f} | a neighbouring velocity's take {np.mean(out['layer']):5.2f} | " + " | ".join(
            f"{bm:g}{'+' if after else '-'}: {np.mean([v[0] for v in out[(bm, after)]]):5.2f} / {np.mean([v[1] for v in out[(bm, after)]]):+5.2f}" for bm, after in variants))
    log(f"   medians over {len(rows)} keys: two takes {np.median([np.mean(o['another']) for _, o in rows]):.2f} | a neighbouring velocity's take "
        f"{np.median([np.mean(o['layer']) for _, o in rows]):.2f} | " + " | ".join(
        f"{bm:g}{'+' if after else '-'}: {np.median([np.mean([v[0] for v in o[(bm, after)]]) for _, o in rows]):.2f} / "
        f"{np.median([np.mean([v[1] for v in o[(bm, after)]]) for _, o in rows]):+.2f} (|level| max {np.max([np.abs(np.mean([v[1] for v in o[(bm, after)]])) for _, o in rows]):.2f})"
        for bm, after in variants))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["burst", "play", "check"])
    ap.add_argument("--excerpts", type=int, nargs="*", default=[2, 5, 10, 11, 0])
    ap.add_argument("--keys", type=int, nargs="*", default=None)
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--bw", type=float, default=1.0)
    ap.add_argument("--burst_ms", type=float, default=500.0)
    ap.add_argument("--out", default="runs/grown/step3")
    ap.add_argument("--samples", default="samples/grown_from_midi")
    ap.add_argument("--clean_takes", action="store_true", help="burst: tables from the takes without the added floor; play: use those tables")
    ap.add_argument("--no_after", action="store_true", help="play: no white noise after the burst (the mean innovation alone, nothing random)")
    ap.add_argument("--clean", action="store_true", help="play: no noise floor on the render or on Pianoteq's; float WAV into <samples>_clean")
    a = ap.parse_args()
    {"burst": cmd_burst, "play": cmd_play, "check": cmd_check}[a.cmd](a)

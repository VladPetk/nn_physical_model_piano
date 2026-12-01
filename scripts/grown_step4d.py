"""Grown synth, step 4d (docs/grown_synth.md 11): what the modes leave on an isolated MAESTRO note. CPU only.

    python scripts/grown_step4d.py --dur 2 --max_modes 8 --wav

Step 4c: modes of a note's own, up to eight per partial, leave 24 dB under the partial on MAESTRO where they reach
the noise on Pianoteq. Three readings of that remainder on the same notes and bands, each next to known answers: the
note's Pianoteq twin dry, through the stand-in room, and with a pitch glide put on it.
  carries on : modes and amplitudes fitted on the first 65 % of the note; the error over the rest. Modes carry on.
  repeats    : two strikes of one key in one piece: one strike's modes (frequencies, rates) with their amplitudes
               refitted on the other strike. A piano's modes belong to the key, so they repeat.
  where      : the remainder by quarter of the note, and its share within 1 and 3 Hz of the partial's peak.
  channels   : ``--stereo``: what the modes leave in the left and in the right channel (each fitted on its own): how
               much of one is the other times one complex number per partial (their coherence). What the piano itself
               sends out reaches both microphones; a room's diffuse field differs between them.
  before     : the same bands' level before the note-on (``--pre`` s of lead, read from 50 ms in to 100 ms before
               the note-on): was the remainder there already?
``--wav`` writes each MAESTRO note, its modal part (the first 60 ms are the note's own) and the rest, de-whitened,
to ``--samples``, and the same for the dry twins.
"""
import argparse
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly
from scipy.interpolate import CubicSpline

from pianonn import grown, grown_fit as gf
from pianonn.music_analysis import key_partials

import grown_step4c as s4c

SR = grown.SR
T0 = 0.06
TAPER = 0.25


def glide(cents, tau):
    """A known change: every frequency starts ``cents`` above its value and settles with time constant tau (s)."""
    g = 2 ** (cents / 1200) - 1

    def f(x):
        on = int(s4c.PRE * SR)
        up = 4
        xu = resample_poly(x, up, 1)
        t = (np.arange(len(x)) - on) / SR
        warp = np.where(t > 0, t + g * tau * (1 - np.exp(-np.maximum(t, 0) / tau)), t)
        return CubicSpline((np.arange(len(xu)) - up * on) / (up * SR), xu)(np.minimum(warp, t[-1]))
    return f


def bands(note, P, fmax):
    """The partials that stand 10 dB over their band's noise, as in step 4c: {partial index: band}."""
    y, R = note["y"], note["R"]
    n, on = len(y), int(s4c.PRE * SR)
    f_tab = P[note["key"]]
    f_tab = f_tab[f_tab < fmax]
    X = np.fft.fft(y)
    df = SR / n
    out = {}
    for i, fc in enumerate(f_tab):
        gap = np.min(np.abs(np.delete(f_tab, i) - fc)) if len(f_tab) > 1 else 100.0
        half = min(25.0, 0.45 * gap)
        z, fs, f_c = gf._baseband(X, n, fc, half, on / SR + T0, n / SR - 0.02, taper=TAPER)
        kk = np.arange(-int(round(half / df)), int(round(half / df)))
        npw = 4.0 * R * np.sum(np.exp(-0.5 * (kk * df / (half * TAPER)) ** 2) ** 2) / n * len(z)
        pw = float(np.sum(np.abs(z) ** 2))
        if pw >= 10.0 * npw:
            zp = gf._baseband(X, n, fc, half, 0.05, on / SR - 0.1, taper=TAPER)[0] if on / SR >= 0.3 else np.zeros(0, complex)
            out[i] = {"z": z, "fs": fs, "f_c": f_c, "half": half, "pw": pw, "npw": npw, "pre": float(np.mean(np.abs(zp) ** 2)) * len(z) if len(zp) else np.nan}
    return out


def esprit(z, fs, M):
    L = len(z) // 3
    H = np.lib.stride_tricks.sliding_window_view(z, L)
    _, U = np.linalg.eigh(H @ H.conj().T)
    U = U[:, ::-1]
    lam = np.linalg.eigvals(np.linalg.lstsq(U[:-1, :M], U[1:, :M], rcond=None)[0])
    return np.angle(lam) * fs / (2 * np.pi), np.clip(-np.log(np.abs(lam) + 1e-300) * fs, 0.05, 80.0)


def basis(N, off, rate, fs):
    return np.exp(np.outer(np.arange(N), (-rate + 2j * np.pi * off) / fs))


def best_fit(z, fs, max_modes, n_fit=None):
    """Modes (1..max_modes, the order with the least residual on the fitted part) and their amplitudes, from the
    first n_fit samples. Returns (off, rate, amplitudes)."""
    n_fit = len(z) if n_fit is None else n_fit
    best = None
    for M in range(1, max_modes + 1):
        if 3 * M > n_fit // 3:                                            # the subspace has to be larger than the order
            break
        off, rate = esprit(z[:n_fit], fs, M)
        V = basis(n_fit, off, rate, fs)
        a = np.linalg.lstsq(V, z[:n_fit], rcond=None)[0]
        r = float(np.sum(np.abs(z[:n_fit] - V @ a) ** 2))
        if best is None or r < best[0]:
            best = (r, off, rate, a)
    return best[1], best[2], best[3]


def readings(note, B, max_modes):
    """One note's sums over its bands (energies), for the three readings; and each band's full fit."""
    o = {"pw": 0.0, "npw": 0.0, "res": 0.0, "in_num": 0.0, "in_den": 0.0, "out_num": 0.0, "out_den": 0.0, "out_noise": 0.0,
         "q_num": np.zeros(4), "q_den": np.zeros(4), "q_noise": np.zeros(4), "r1": 0.0, "r3": 0.0, "n1": 0.0, "n3": 0.0, "pre": 0.0, "by_f": []}
    for i, b in B.items():
        z, fs = b["z"], b["fs"]
        N = len(z)
        off, rate, a = best_fit(z, fs, max_modes)
        b["fit"] = (off, rate, a)
        r = z - basis(N, off, rate, fs) @ a
        o["pw"] += b["pw"]
        o["npw"] += b["npw"]
        o["pre"] += b["pre"]                                               # as a sum over the note's length, like pw and npw
        o["res"] += float(np.sum(np.abs(r) ** 2))
        o["by_f"].append((float(b["f_c"]), float(np.sum(np.abs(r) ** 2)) / b["pw"], b["npw"] / b["pw"]))
        # carries on
        N1 = int(0.65 * N)
        off1, rate1, a1 = best_fit(z, fs, max_modes, N1)
        r1 = z - basis(N, off1, rate1, fs) @ a1
        o["in_num"] += float(np.sum(np.abs(r1[:N1]) ** 2))
        o["in_den"] += float(np.sum(np.abs(z[:N1]) ** 2))
        o["out_num"] += float(np.sum(np.abs(r1[N1:]) ** 2))
        o["out_den"] += float(np.sum(np.abs(z[N1:]) ** 2))
        o["out_noise"] += b["npw"] * (N - N1) / N
        # where: by quarter, and around the partial's peak
        ed = np.linspace(0, N, 5).astype(int)
        for q in range(4):
            o["q_num"][q] += float(np.sum(np.abs(r[ed[q]:ed[q + 1]]) ** 2))
            o["q_den"][q] += float(np.sum(np.abs(z[ed[q]:ed[q + 1]]) ** 2))
            o["q_noise"][q] += b["npw"] * (ed[q + 1] - ed[q]) / N
        w = np.hanning(N)
        fr = np.fft.fftfreq(N, 1 / fs)
        Z = np.abs(np.fft.fft(z * w)) ** 2
        Rr = np.abs(np.fft.fft(r * w)) ** 2
        d = np.abs(fr - fr[int(np.argmax(Z))])
        tap2 = np.exp(-(fr / (b["half"] * TAPER)) ** 2)                   # the band's noise has the taper's shape
        res = float(np.sum(np.abs(r) ** 2))
        o["r1"] += res * float(Rr[d <= 1.0].sum() / Rr.sum())
        o["r3"] += res * float(Rr[d <= 3.0].sum() / Rr.sum())
        o["n1"] += res * float(tap2[d <= 1.0].sum() / tap2.sum())
        o["n3"] += res * float(tap2[d <= 3.0].sum() / tap2.sum())
    return o


def cross(Ba, Bb):
    """Strike a's modes with amplitudes refitted on strike b: (what they leave, what b's own leave, b's noise), each
    over the power of b's bands; the partials that stand in both."""
    num = own = pw = npw = 0.0
    for i in set(Ba) & set(Bb):
        off, rate, _ = Ba[i]["fit"]
        z, fs = Bb[i]["z"], Bb[i]["fs"]
        V = basis(len(z), off, rate, fs)
        num += float(np.sum(np.abs(z - V @ np.linalg.lstsq(V, z, rcond=None)[0]) ** 2))
        offb, rateb, ab = Bb[i]["fit"]
        own += float(np.sum(np.abs(z - basis(len(z), offb, rateb, fs) @ ab) ** 2))
        pw += Bb[i]["pw"]
        npw += Bb[i]["npw"]
    return None if pw == 0 else (num / pw, own / pw, npw / pw)


def coherence(B1, B2):
    """Between two channels' bands, the coherence of what the modes leave and of the bands themselves, each weighted by
    the bands' energies."""
    num = den = znum = zden = 0.0
    for i in set(B1) & set(B2):
        r = []
        for b in (B1[i], B2[i]):
            off, rate, a = b["fit"]
            r.append(b["z"] - basis(len(b["z"]), off, rate, b["fs"]) @ a)
        w = float(np.sqrt(np.sum(np.abs(r[0]) ** 2) * np.sum(np.abs(r[1]) ** 2)))
        num += float(np.abs(np.vdot(r[1], r[0])) ** 2) / w
        den += w
        zw = float(np.sqrt(B1[i]["pw"] * B2[i]["pw"]))
        znum += float(np.abs(np.vdot(B2[i]["z"], B1[i]["z"])) ** 2) / zw
        zden += zw
    return None if den == 0 else (num / den, znum / zden)


def modal_audio(note, B):
    """The fitted modes of every band at the full rate, from 60 ms after the note-on (zero before)."""
    n, on = len(note["y"]), int(s4c.PRE * SR)
    t_a = on / SR + T0
    t = np.arange(n) / SR
    k0 = int(t_a * SR)
    out = np.zeros(n)
    for b in B.values():
        off, rate, a = b["fit"]
        ta = int(t_a * b["fs"]) / b["fs"]                                  # the baseband's first sample
        g = np.maximum(np.exp(-0.5 * (off / (b["half"] * TAPER)) ** 2), 0.1)   # the taper's gain at each mode
        for m in range(len(off)):
            out[k0:] += np.real(a[m] / g[m] * np.exp((-rate[m] + 2j * np.pi * off[m]) * (t[k0:] - ta)) * np.exp(2j * np.pi * b["f_c"] * t[k0:]))
    return out, k0


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=float, default=2.0)
    ap.add_argument("--quiet", type=float, default=0.5)
    ap.add_argument("--fmax", type=float, default=8000.0)
    ap.add_argument("--max_modes", type=int, default=8)
    ap.add_argument("--room", type=float, nargs="*", default=[0.8, 0.0], help="stand-in rooms: RT60 (s) and direct-to-reverberant ratio (dB), in pairs")
    ap.add_argument("--glides", type=float, nargs="*", default=[1.0, 3.0], help="cents above at the note-on")
    ap.add_argument("--glide_tau", type=float, default=0.3)
    ap.add_argument("--pre", type=float, default=0.15, help="lead before the note-on (s); 0.3 or more gives the reading 'before'")
    ap.add_argument("--pedal", choices=["any", "up", "down"], default="any", help="MAESTRO notes with the pedal under 20 throughout, or 64 and over at some point")
    ap.add_argument("--stereo", action="store_true", help="the reading 'channels'")
    ap.add_argument("--tag", default="")
    ap.add_argument("--wav", action="store_true")
    ap.add_argument("--samples", default="samples/grown_step4d")
    ap.add_argument("--out", default="runs/grown/step4d")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s4c.PRE = a.pre
    tag = f"dur{a.dur:g}_m{a.max_modes}" + ("" if a.pre == 0.15 else f"_pre{a.pre:g}") + ("" if a.quiet == 0.5 else f"_quiet{a.quiet:g}") + ("" if a.pedal == "any" else f"_pedal{a.pedal}") + a.tag
    fh = open(os.path.join(a.out, f"log_{tag}.txt"), "w")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    Pm = key_partials(json.load(open("runs/measurements/mined_2018.json")), fmax=a.fmax)
    Pp = key_partials(json.load(open("runs/pianoteq/measure/mined.json")), fmax=a.fmax)
    notes = [n for n in s4c.maestro_notes(a.dur, a.quiet, stereo=a.stereo) if n["key"] in Pm and n["key"] in Pp]
    notes = [n for n in notes if a.pedal == "any" or (a.pedal == "up" and n["pedal"] < 20) or (a.pedal == "down" and n["pedal"] >= 64)]
    groups = {}
    for j, n in enumerate(notes):
        groups.setdefault((n["piece"], n["key"]), []).append(j)
    take = {j: r % 3 for g in groups.values() for r, j in enumerate(g)}
    pairs = [(i, j) for g in groups.values() for i in g for j in g if i != j]
    log(f"MAESTRO 2018: {len(notes)} notes alone for {a.dur:g} s on {len({n['key'] for n in notes})} keys, {len({n['piece'] for n in notes})} pieces; "
        f"{len(pairs)} ordered pairs of strikes of one key in one piece; {a.quiet:g} s of quiet before, pedal {a.pedal}; up to {a.max_modes} modes per partial, from {1e3 * T0:.0f} ms after the note-on")
    conds = [("MAESTRO", None)] + [("Pianoteq twin, dry", {})] + [(f"twin, room RT60 {rt:g} s at {drr:g} dB", {"reverb": (rt, drr)}) for rt, drr in zip(a.room[::2], a.room[1::2])] + [
        (f"twin, glide {c:g} cents, tau {a.glide_tau:g} s", {"change": glide(c, a.glide_tau)}) for c in a.glides]
    results = {}
    for name, kw in conds:
        if kw is None:
            ns, P = notes, Pm
        else:
            ns, P = [s4c.pianoteq_twin(n, a.dur, take=take[j], stereo=a.stereo, **kw) for j, n in enumerate(notes)], Pp
        Bs = [bands(n, P, a.fmax) for n in ns]
        rs = [readings(n, B, a.max_modes) if B else None for n, B in zip(ns, Bs)]
        ok = [r for r in rs if r is not None]
        med = lambda f: float(np.median([f(r) for r in ok]))
        log(f"{name} ({len(ok)} notes):")
        log(f"   left by the modes {med(lambda r: db(r['res'] / r['pw'])):6.1f} dB re the bands' power (their noise {med(lambda r: db(r['npw'] / r['pw'])):6.1f})")
        log(f"   carries on: fitted on the first 65 %: left there {med(lambda r: db(r['in_num'] / r['in_den'])):6.1f} dB; over the rest {med(lambda r: db(r['out_num'] / r['out_den'])):6.1f} dB "
            f"re the bands' power in the rest (the noise there {med(lambda r: db(r['out_noise'] / r['out_den'])):6.1f})")
        log("   the bands' power by quarter " + " ".join(f"{med(lambda r, q=q: db(4 * r['q_den'][q] / r['pw'])):6.1f}" for q in range(4))
            + " dB re their mean power over the note; what the modes leave, by quarter, on that scale " + " ".join(f"{med(lambda r, q=q: db(4 * r['q_num'][q] / r['pw'])):6.1f}" for q in range(4))
            + f" (the noise {med(lambda r: db(r['npw'] / r['pw'])):6.1f})")
        edges = [0, 800, 1600, 3200, 1e9]
        bf = [x for r in ok for x in r["by_f"]]
        log("   by the partial's frequency (under 0.8 / 0.8-1.6 / 1.6-3.2 / over 3.2 kHz): left " + " ".join(
            f"{np.median([db(x[1]) for x in bf if lo <= x[0] < hi]):6.1f}" if any(lo <= x[0] < hi for x in bf) else "     -" for lo, hi in zip(edges[:-1], edges[1:]))
            + " dB (the noise " + " ".join(f"{np.median([db(x[2]) for x in bf if lo <= x[0] < hi]):6.1f}" if any(lo <= x[0] < hi for x in bf) else "     -" for lo, hi in zip(edges[:-1], edges[1:]))
            + "; partials " + " ".join(str(sum(lo <= x[0] < hi for x in bf)) for lo, hi in zip(edges[:-1], edges[1:])) + ")")
        if np.isfinite(ok[0]["pre"]):
            log(f"   before: the bands' level before the note-on {med(lambda r: db(r['pre'] / r['pw'])):6.1f} dB on the same scale; over the noise {med(lambda r: db(r['pre'] / r['npw'])):+5.1f} dB; "
                f"what the modes leave, over the level before {med(lambda r: db(r['res'] / r['pre'])):+5.1f} dB")
        log("   where: by quarter of the note " + " ".join(f"{med(lambda r, q=q: db(r['q_num'][q] / r['q_den'][q])):6.1f}" for q in range(4))
            + " dB re the bands' power in the quarter (the noise " + " ".join(f"{med(lambda r, q=q: db(r['q_noise'][q] / r['q_den'][q])):6.1f}" for q in range(4))
            + f"); within 1 Hz of the partial's peak {100 * med(lambda r: r['r1'] / r['res']):3.0f} % of it, within 3 Hz {100 * med(lambda r: r['r3'] / r['res']):3.0f} % "
            f"(the band's noise would have {100 * med(lambda r: r['n1'] / r['res']):3.0f} % and {100 * med(lambda r: r['n3'] / r['res']):3.0f} %)")
        cr = []
        for i, j in pairs:
            if rs[i] is None or rs[j] is None or (kw is not None and ns[i]["vel"] == ns[j]["vel"] and ns[i]["take"] == ns[j]["take"]):
                continue
            c = cross(Bs[i], Bs[j])
            if c is not None:
                cr.append(c)
        if cr:
            log(f"   repeats ({len(cr)} ordered pairs): another strike's modes leave {np.median([db(c[0]) for c in cr]):6.1f} dB, the strike's own {np.median([db(c[1]) for c in cr]):6.1f} dB "
                f"(the noise {np.median([db(c[2]) for c in cr]):6.1f}); the worst pair {np.max([db(c[0]) for c in cr]):6.1f}, the best {np.min([db(c[0]) for c in cr]):6.1f}")
        if a.stereo:
            co = []
            for n, B in zip(ns, Bs):
                B2 = bands({"y": n["y2"], "R": n["R2"], "key": n["key"]}, P, a.fmax)
                if B and B2:
                    readings(n, B2, a.max_modes)
                    c = coherence(B, B2)
                    if c is not None:
                        co.append(c)
            log(f"   channels ({len(co)} notes): what the modes leave on the left and on the right, coherence {np.median([c[0] for c in co]):.2f} "
                f"(lowest {np.min([c[0] for c in co]):.2f}, highest {np.max([c[0] for c in co]):.2f}); the bands themselves {np.median([c[1] for c in co]):.2f}")
        results[name] = {"notes": [None if r is None else {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rs],
                         "pairs": cr}
        if a.wav and (kw is None or kw == {}):
            os.makedirs(a.samples, exist_ok=True)
            pre = "maestro" if kw is None else "twin"
            for j, (n, B) in enumerate(zip(ns, Bs)):
                if not B:
                    continue
                A = notes[j]["A"] if kw is None else np.array([1.0])
                mod, k0 = modal_audio(n, B)
                y = lfilter([1.0], A, n["y"])
                m = lfilter([1.0], A, mod)
                w = np.clip((np.arange(len(y)) - k0) / (0.005 * SR), 0.0, 1.0)
                g = 0.5 / np.max(np.abs(y))
                stem = os.path.join(a.samples, f"{pre}_k{n['key']:03d}_v{notes[j]['vel']:03d}_{j:02d}")
                sf.write(stem + "_note.wav", g * y, SR, subtype="PCM_16")
                sf.write(stem + "_modal.wav", g * (y * (1 - w) + m * w), SR, subtype="PCM_16")
                sf.write(stem + "_rest.wav", g * (y - m) * w, SR, subtype="PCM_16")
    json.dump(results, open(os.path.join(a.out, f"results_{tag}.json"), "w"))
    if a.wav:
        open(os.path.join(a.samples, "README.txt"), "w").write(
            "Grown synth, step 4d (docs/grown_synth.md 11): isolated MAESTRO 2018 notes and their Pianoteq twins.\n"
            "*_note.wav: the note (left channel, 24 kHz). *_modal.wav: its first 60 ms, then only the modes fitted to that\n"
            f"note (up to {a.max_modes} per partial, the partials that stand 10 dB over the noise). *_rest.wav: the note less its\n"
            "modal part, at the same gain. The twins carry white noise at the MAESTRO note's level over its floor.\n")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()

"""Grown synth, step 0 (docs/grown_synth.md): the filter's own checks, on the CPU.

A. Time domain, the synthetic C4 of the earlier check (16 partials, T60 3 s, noise 60 dB under the first 100 ms,
   onset 3 ms after the MIDI time): the innovation re the planted noise by window, for the exact table, a table
   1 cent sharp, and 0.4 Hz pairs under one mode each or two modes in a block, by floor bandwidth.
B. Stability and lock in dense banks: white noise in (the innovation must stay near it), and a new note struck into
   a ringing chord.
C. What the decoupling costs: the same note through one block holding every mode (the exact Kalman filter).
D. Speed: forward, and loss + gradient.
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

from pianonn import grown

SR = grown.SR
TAB = json.load(open("runs/pianoteq/measure/mined.json"))["per_key"]
WINS = [(0, 0.02), (0.02, 0.1), (0.1, 0.5), (0.5, 2.0)]


def partials(midi, fmax=11500.0):
    k = TAB[str(midi)]
    f0 = 440.0 * 2 ** ((midi - 69) / 12) * 2 ** (k["cents"] / 1200)
    n = np.arange(1, 3000)
    f = n * f0 * np.sqrt(1 + k["B"] * n ** 2)
    return f[f < fmax]


def make_note(freqs, n, onset, rate, rng, amps=None):
    t = np.arange(n) - onset
    y = np.zeros(n)
    on = t >= 0
    for i, f in enumerate(freqs):
        a = 1.0 / (1 + i) if amps is None else amps[i]
        y[on] += a * np.exp(-rate * t[on] / SR) * np.cos(2 * np.pi * f * t[on] / SR + rng.uniform(0, 2 * np.pi))
    return y


def levels(e, onset, R):
    return "  ".join(f"{10 * np.log10(np.mean(e[onset + int(a * SR):onset + int(b * SR)] ** 2) / R):6.1f}" for a, b in WINS)


def bank_for(f, rate, R, bw, n, midi_on, Q, blocks=None, lead_ms=8.0, len_ms=16.0, frame=8, periods=4.0):
    """One key. periods: how long the key's modes stay coupled after the strike window opens, in periods of the lowest
    mode (0: never)."""
    NF = n // frame + 1
    w = grown.burst_window(NF, frame, [midi_on], lead_ms=lead_ms, len_ms=len_ms)
    rate = np.full(len(f), rate) if np.isscalar(rate) else rate
    cpl = None
    if periods > 0:
        cpl = grown.strike_coupling(NF, frame, [midi_on], f0=float(np.min(f)), periods=periods, lead_ms=lead_ms,
                                    min_ms=len_ms)
    return grown.Bank(f, rate, Q, grown.floor_q(bw, rate, R), w, R, cluster=blocks, frame=frame, cpl=cpl)


def part_a(log):
    log("A. synthetic C4 (16 partials, T60 3 s, amplitudes 1/n), white noise 60 dB under the note's first 100 ms;")
    log("   onset 3 ms after the MIDI time, burst window 16 ms from 8 ms before it; the key's modes coupled for the")
    log("   window + 4 periods of its fundamental, clusters after. Innovation re the noise, dB:")
    rng = np.random.default_rng(1)
    f = partials(60)[:16]
    n, midi_on = int(2.2 * SR), int(0.2 * SR)
    onset = midi_on + 72
    rate = 6.908 / 3.0
    pair = np.sort(np.concatenate([f - 0.2, f + 0.2]))
    cases = [
        ("exact table", make_note(f, n, onset, rate, rng), f, None),
        ("table 1 cent sharp", make_note(f, n, onset, rate, rng), f * 2 ** (1 / 1200), None),
        ("0.4 Hz pairs, one mode each", make_note(pair, n, onset, rate, rng, np.repeat(1 / np.arange(1, 17), 2)), f, None),
        ("0.4 Hz pairs, two modes in a cluster", None, pair, np.repeat(np.arange(16), 2)),
        ("0.4 Hz pairs, two modes, no clusters", None, pair, None),
    ]
    log("   " + " " * 48 + "  ".join(f"{int(a * 1000)}-{int(b * 1000)} ms".rjust(6) for a, b in WINS))
    prev = None
    for name, clean, fm, blocks in cases:
        if clean is None:
            clean = prev
        prev = clean
        P = np.mean(clean[onset:onset + int(0.1 * SR)] ** 2)
        R = P * 1e-6
        y = clean + np.random.default_rng(11).normal(0, np.sqrt(R), n)
        Q = np.full(len(fm), P / len(fm))
        for bw in (0.0, 1.0, 10.0, 100.0):
            b = bank_for(fm, rate, R, bw, n, midi_on, Q, blocks)
            e = b.run(y)
            if name == "exact table" and bw == 1.0:
                log(f"   (free run from the teacher-forced e reproduces y: max error {np.abs(b.run(e, freerun=True) - y).max():.1e})")
            log(f"   {name:36s} floor {bw:5.1f} Hz   {levels(e, onset, R)}")
        tail = clean[onset + int(0.5 * SR):onset + int(2.0 * SR)]
        log(f"   {'':36s} (the note itself in 500-2000 ms: {10 * np.log10(np.mean(tail ** 2) / R):.1f} dB)")
    # lock: the first time the 2.67 ms frame level falls within 3 dB of the noise
    log("   lock time (first 64-sample frame within 3 dB of the noise) of the exact table, floor 1 Hz, by burst window:")
    clean = cases[0][1]
    P = np.mean(clean[onset:onset + int(0.1 * SR)] ** 2)
    R = P * 1e-6
    y = clean + np.random.default_rng(11).normal(0, np.sqrt(R), n)
    for lead, ln in ((8.0, 16.0), (2.0, 8.0), (0.5, 4.0)):
        for per in (0.0, 2.0, 4.0, 8.0):
            b = bank_for(f, rate, R, 1.0, n, midi_on, np.full(16, P / 16), lead_ms=lead, len_ms=ln, periods=per)
            e = b.run(y)
            m = grown.frame_log_power(e[onset:], 64) / R
            first = np.nonzero(m < 2.0)[0]
            log(f"     window {ln:4.1f} ms from {lead:3.1f} ms before the MIDI time, coupled {per:3.0f} periods: "
                f"{'never' if not len(first) else f'{first[0] * 64 / SR * 1000:6.1f} ms'}   by window: {levels(e, onset, R)}")


def part_b(log):
    log("\nB. dense banks. (1) white noise of variance R in, no strike: the innovation's power re the input (0 dB = the")
    log("   filter adds nothing), and the free run's output power from that white noise.")
    rng = np.random.default_rng(2)
    n = int(2.0 * SR)
    banks = {
        "C4 (36 modes)": partials(60),
        "C4 E4 G4 C5 (107)": np.sort(np.concatenate([partials(m) for m in (60, 64, 67, 72)])),
        "A0 (190)": partials(21),
        "10 notes C2..A5 (511)": np.sort(np.concatenate([partials(m) for m in (36, 43, 48, 52, 55, 60, 64, 67, 72, 81)])),
    }
    R = 1e-6
    x = rng.normal(0, np.sqrt(R), n)
    for name, f in banks.items():
        row = []
        for bw in (1.0, 10.0, 100.0, 1000.0):
            rate = np.full(len(f), 6.908 / 5.0)
            b = grown.Bank(f, rate, np.zeros(len(f)), grown.floor_q(bw, rate, R), np.zeros(n // 8 + 1), R)
            e, ex = b.run(x, snap_t=[n - 1], want_gains=True)
            yf = b.run(x, freerun=True)
            g = ex["gains"][0]
            row.append(f"bw {bw:6.1f}: e {10 * np.log10(np.mean(e[n // 2:] ** 2) / R):5.2f} dB, free {10 * np.log10(np.mean(yf[n // 2:] ** 2) / R):5.1f} dB, "
                       f"sum g {g.real.sum():.3f}")
        log(f"   {name:24s} " + " | ".join(row))
    log("   (2) a C4 struck into a ringing chord (C3 E3 G3 C5 E5, struck 1 s earlier): innovation re the noise by window after")
    log("   the C4's onset; the chord's and the C4's tables exact; noise 60 dB under the C4's first 100 ms")
    rng = np.random.default_rng(4)
    chord = [48, 52, 55, 72, 76]
    n, on1, on2 = int(3.2 * SR), int(0.1 * SR), int(1.1 * SR)
    rate = 6.908 / 4.0
    y = np.zeros(n)
    fs, grp, ons = [], [], []
    for gi, m in enumerate(chord):
        f = partials(m)
        y += make_note(f, n, on1, rate, rng) * 0.7
        fs.append(f)
        grp.append(np.full(len(f), gi))
    f4 = partials(60)
    c4 = make_note(f4, n, on2, rate, rng)
    y += c4
    fs.append(f4)
    grp.append(np.full(len(f4), len(chord)))
    P = np.mean(c4[on2:on2 + int(0.1 * SR)] ** 2)
    R = P * 1e-6
    y = y + rng.normal(0, np.sqrt(R), n)
    f = np.concatenate(fs)
    grp = np.concatenate(grp)
    frame = 8
    NF = n // frame + 1
    w = np.stack([grown.burst_window(NF, frame, [on1], 0.5, 4.0)] * len(chord) + [grown.burst_window(NF, frame, [on2], 0.5, 4.0)])
    order = np.argsort(f, kind="stable")
    f, grp = f[order], grp[order]
    f0s = [float(partials(m)[0]) for m in chord] + [float(f4[0])]
    cpl = np.stack([grown.strike_coupling(NF, frame, [on1 if g < len(chord) else on2], f0s[g], 4.0, 0.5, 4.0) for g in range(len(f0s))])
    rates = np.full(len(f), rate)
    Q = np.full(len(f), P / 36)
    b4 = grown.Bank(f4, np.full(len(f4), rate), np.full(len(f4), P / 36), grown.floor_q(1.0, np.full(len(f4), rate), R), w[-1], R,
                    cpl=cpl[-1])
    e4 = b4.run(c4 + rng.normal(0, np.sqrt(R), n))
    log(f"   the C4 alone (coupled at the strike), floor 1 Hz: {levels(e4, on2, R)}")
    for bw in (1.0, 10.0):
        for label, cl, cp in (("decoupled", None, None), ("clusters 1 Hz", grown.cluster_by_frequency(f, 1.0), None),
                              ("clusters 3 Hz", grown.cluster_by_frequency(f, 3.0), None),
                              ("clusters 3 Hz + strike", grown.cluster_by_frequency(f, 3.0), cpl),
                              ("clusters 10 Hz + strike", grown.cluster_by_frequency(f, 10.0), cpl),
                              ("one block (exact)", np.zeros(len(f), int), None)):
            t0 = time.perf_counter()
            b = grown.Bank(f, rates, Q, grown.floor_q(bw, rates, R), w, R, grp=grp, cluster=cl, cpl=cp)
            e, ex = b.run(y, want_F=True)
            big = np.bincount(b.cl).max()
            log(f"   floor {bw:4.1f} Hz, {len(f)} modes, {label:24s} (largest cluster {big:3d}): after the C4 {levels(e, on2, R)}"
                f"   | chord 0.5-1 s after its strike: {10 * np.log10(np.mean(e[on1 + 12000:on2 - 240] ** 2) / R):5.1f}"
                f"   ({time.perf_counter() - t0:.2f} s)")
    near = np.array([np.min(np.abs(np.delete(f, i) - f[i])) for i in range(len(f))])
    log(f"   (partials within 3 Hz of another: {np.mean(near < 3.0) * 100:.0f} %, within 1 Hz: {np.mean(near < 1.0) * 100:.0f} %, "
        f"within 0.1 Hz: {np.mean(near < 0.1) * 100:.0f} %)")


def part_c(log):
    log("\nC. the decoupling's cost: the C4 of A (exact table) and the 0.4 Hz pairs: every mode alone, the key coupled at")
    log("   its strike, and one block holding every mode throughout (the exact Kalman filter); floor 1 Hz")
    rng = np.random.default_rng(1)
    f = partials(60)[:16]
    n, midi_on = int(2.2 * SR), int(0.2 * SR)
    onset = midi_on + 72
    rate = 6.908 / 3.0
    pair = np.sort(np.concatenate([f - 0.2, f + 0.2]))
    for name, fm, amps in (("exact table", f, None), ("0.4 Hz pairs, two modes each", pair, np.repeat(1 / np.arange(1, 17), 2))):
        clean = make_note(fm, n, onset, rate, rng, amps)
        P = np.mean(clean[onset:onset + int(0.1 * SR)] ** 2)
        R = P * 1e-6
        y = clean + np.random.default_rng(11).normal(0, np.sqrt(R), n)
        Q = np.full(len(fm), P / len(fm))
        for lead, ln in ((8.0, 16.0), (0.5, 4.0)):
            for label, blocks, per in (("decoupled", None, 0.0), ("strike 4 periods", None, 4.0),
                                       ("pair clusters", np.arange(len(fm)) // 2 if len(fm) == 32 else None, 0.0),
                                       ("pair clusters + strike", np.arange(len(fm)) // 2 if len(fm) == 32 else None, 4.0),
                                       ("one block (exact)", np.zeros(len(fm), int), 0.0)):
                if label.startswith("pair") and blocks is None:
                    continue
                t0 = time.perf_counter()
                e = bank_for(fm, rate, R, 1.0, n, midi_on, Q, blocks, lead, ln, periods=per).run(y)
                log(f"   {name:30s} window {ln:4.1f} ms  {label:24s} {levels(e, onset, R)}   ({time.perf_counter() - t0:.2f} s)")


def part_d(log):
    log("\nD. speed on this CPU (one thread per clip)")
    rng = np.random.default_rng(3)
    for K, T in ((36, 72000), (72, 72000), (190, 72000), (1000, 24000)):
        f = np.sort(rng.uniform(30, 11000, K))
        rate = np.full(K, 2.0)
        y = rng.normal(size=T)
        b = grown.Bank(f, rate, np.full(K, 1.0), grown.floor_q(1.0, rate, 1.0), grown.burst_window(T // 8 + 1, 8, [2400]), 1.0)
        t0 = time.perf_counter()
        e = b.run(y)
        t1 = time.perf_counter()
        L, de, _ = grown.frame_loss(e)
        b.grad(y, de)
        t2 = time.perf_counter()
        log(f"   {K:5d} modes x {T} samples: forward {t1 - t0:.3f} s, loss + gradient {t2 - t1:.3f} s "
            f"({(t1 - t0) / (K * T) * 1e9:.1f} ns per mode-sample forward)")
    K, T, B = 72, 72000, 36
    f = np.sort(rng.uniform(30, 11000, K))
    rate = np.full(K, 2.0)
    ys = [rng.normal(size=T) for _ in range(B)]
    b = grown.Bank(f, rate, np.full(K, 1.0), grown.floor_q(1.0, rate, 1.0), grown.burst_window(T // 8 + 1, 8, [2400]), 1.0)

    def one(y):
        e = b.run(y)
        L, de, _ = grown.frame_loss(e)
        return L, b.grad(y, de)

    t0 = time.perf_counter()
    grown.pmap(one, ys)
    log(f"   36 clips x 72 modes x 3 s in threads: loss + gradient {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=["a", "b", "c", "d"])
    ap.add_argument("--out", default="runs/grown/step0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fh = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    for p in a.parts:
        {"a": part_a, "b": part_b, "c": part_c, "d": part_d}[p](log)

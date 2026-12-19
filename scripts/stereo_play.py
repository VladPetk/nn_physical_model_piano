"""mm3 in two microphones and a room that can be changed (pianonn/stereo_play.py; the brief: scratch/redesign/brief_stereo.txt). Nothing is trained.

    python scripts/stereo_play.py render excerpt=2 room=small out=x.wav            # one of the five unseen windows (scripts/spec_maestro.py excerpts()), notes at the times found
    python scripts/stereo_play.py render piece=17,3 t0=120 room=hall out=x.wav      # any 30 s window of the session's pieces, notes at the times found
    python scripts/stereo_play.py render midi=samples/demo.mid out=x.wav            # a MIDI file at its own times, in 30 s windows joined by 2 s crossfades
    python scripts/stereo_play.py set                                             # the listening set samples/stereo1/
    python scripts/stereo_play.py check                                           # the checks against their known answers (no files written but the log)

Arguments: run=mm3/best; place=audience or "x,y,z;x,y,z" (m in the board's frame: x bass -> treble, y keyboard -> tail, z up); spacing=D (m: the pair moved apart or together about its middle);
room=as_recorded | small | hall | none; t60=125:0.6,8000:0.35 and level=-4 (dB: replace the preset's fade times and level); even=1 (each microphone's room evened, spec_maestro.Even); hiss=0 (the
recording's floor); seed=0; gain=DB (the file's gain; default: its peak at -1 dBFS)."""
import math
import os
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import spec_maestro as SM  # noqa: E402
from pianonn import spec_gen as sg, stereo, stereo_play as SP  # noqa: E402

SR = SM.SR
SWITCHES = dict(neighbours="1,3.3", law="1", ring_tuning="start", ring_decay="own", room_fades="0.25,0.5,1,2,4")      # mm3's (scratch/stereo/mm.py)
OCT = (31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 12000)


def load(run="mm3/best", player=False):
    """run: RUN/FILE under runs/spec_music2/, or a file ending .pt (brief_even.txt: scratch/even/mm4_level.pt, played with mm4's switches). A save with the keys' levels (x.kl, h.kd) loads with
    keyplace=1. player (player=1; brief_even.txt D5): the place not played, h.kd at 0 and the room's send by key (h.rk) on its line through each key's six nearest (spec_maestro.line_w)."""
    path = run if run.endswith(".pt") else f"{SM.OUT}{run}.pt"
    SM.RUN = "mm4" if run.endswith(".pt") else run.split("/")[0]
    z = torch.load(path, weights_only=False)
    sw = dict(SWITCHES, **({"two": "1"} if SM.RUN == "mm4" else {})) if SM.RUN in ("mm3", "mm4") else {}       # mm4: as scratch/mm4/render2.py rendered samples/stereo2
    SM.switches(dict(sw, **({"keyplace": "1"} if "x.kl" in z["t"] else {})), None)
    S = SM.begin()
    m = S.numbers()
    m.tunable = np.zeros(len(m.keys), bool)
    SM.set_state(S, m, z)
    S.off = dict(z["off"])
    if player:
        with torch.no_grad():
            if "kd" in m.h:
                m.h["kd"].zero_()
            m.h["rk"].copy_(torch.as_tensor(SM.sh.line_w(len(m.keys)), dtype=m.h["rk"].dtype, device=m.h["rk"].device) @ m.h["rk"])
    return S, m, z


def times(S, m, ws, run, log=print):
    """The windows' note times found by the training's sweep (spec_maestro.find_times), kept in runs/spec_music2/mm_data/ for the next call."""
    import pickle
    f = SM.DATA + f"times_{run.replace('/', '_')}.pkl"
    got = pickle.load(open(f, "rb")) if os.path.exists(f) else {}
    for w in ws:
        k = (w[0], w[1])
        if k not in got:
            t = time.time()
            SM.find_times(S, m, [w], lambda *a: None)
            got[k] = S.off[k]
            pickle.dump(got, open(f, "wb"))
            log(f"   times found for {w[0].split('AUDIO_')[1]} @ {w[1]:.0f} s in {time.time() - t:.0f} s")
        S.off[k] = got[k]


def place(o):
    p = o.get("place", "audience")
    pos = np.array(SP.AUDIENCE if p == "audience" else [[float(v) for v in q.split(",")] for q in p.split(";")], float)
    if "spacing" in o:
        mid, u = pos.mean(0), (pos[1] - pos[0]) / np.linalg.norm(pos[1] - pos[0])
        d = float(o["spacing"])
        pos = np.stack([mid - u * d / 2, mid + u * d / 2])
    return SP.Mics(pos)


def room(o, m):
    r = o.get("room", "as_recorded")
    if r == "none":
        return None
    if r == "as_recorded":
        if "t60" in o or "level" in o:
            raise SystemExit("the recorded room's fades are mm3's own: t60= and level= are for a made room")
        return SP.Room.as_recorded(m)
    t60, lev = {"small": (SP.SMALL, -4.0), "hall": (SP.HALL, -3.0)}[r]
    if "t60" in o:
        t60 = {float(a): float(b) for a, b in (q.split(":") for q in o["t60"].split(","))}
    return SP.Room.made(t60, float(o.get("level", lev)), r)


def song(S, m, w):
    return S.song(w).to(S.dev).place(m)


def done(s, m):
    SM.let_go(m)
    s.to("cpu")
    torch.cuda.empty_cache()


def midi_windows(S, path, hop=28.0):
    """(pid, [t0 ...], length s): a MIDI file made a scene of the session (its pedal events as given, its own note times), cut in windows of 30 s every `hop` s."""
    from pianonn.data import load_midi
    notes, ped = load_midi(path)
    d = tempfile.mkdtemp(prefix="stereo_play_")
    os.makedirs(d + "/midi")
    pid = "SCENE--AUDIO_18_" + os.path.splitext(os.path.basename(path))[0].replace("--", "_") + "--1"
    z = {k: (v if len(v) else np.zeros(1)) for k, v in ped.items()}
    for q in ("sustain", "sostenuto", "soft"):
        t, v = z[q + "_t"], z[q + "_v"]
        if len(t) and t[0] > 0:
            z[q + "_t"], z[q + "_v"] = np.r_[0.0, t], np.r_[0.0, v]
    np.savez(d + f"/midi/{pid}.npz", notes=notes, **z)
    SM.M.M1 = d + "/"
    old = SM.file_of
    SM.file_of = lambda p: 1 if p.startswith("SCENE") else old(p)                          # the scene's gain, colour and floor: file 18's, as the demonstrations (scratch/room/demos_mm3.py)
    end = float(notes[:, 2].max()) + 3.0
    t0s = list(np.arange(0.0, max(end - SM.M.DUR, 0.0) + hop, hop))
    for t0 in t0s:
        SM.P.HEADS.clear()
        h = S.heads[(pid, t0, S.pedal)] = SM.P._head(S.st, pid, t0, SM.M.DUR * SR, SM.J.BACK)
        S.off[(pid, t0)] = np.zeros(len(h[0]))
    return pid, t0s, end


def render(S, m, o, log=print):
    mics, rm = place(o), room(o, m)
    kw = dict(room=rm, even=o.get("even", "1") == "1", hiss=o.get("hiss", "0") == "1")
    seed = int(o.get("seed", 0))
    t = time.time()
    if "midi" in o:
        pid, t0s, end = midi_windows(S, o["midi"])
        n, X = int(SM.M.DUR * SR), int(2.0 * SR)
        out = np.zeros((len(mics.pos), int(t0s[-1] * SR) + n))
        fade = np.sin(np.linspace(0, np.pi / 2, X)) ** 2
        for i, t0 in enumerate(t0s):
            s = S.song((pid, t0, 0.0, float(SM.M.DUR)), rec=False).to(S.dev).place(m)
            y = SP.play(s, m, np.random.default_rng([seed, i]), mics, **kw)
            done(s, m)
            a = int(t0 * SR)
            if i:
                y[:, :X] *= np.sqrt(fade)                                                  # equal power: the windows' draws are independent
                out[:, a:a + X] *= np.sqrt(1 - fade)
                out[:, a + X:a + n] = 0
            out[:, a:a + n] += y
            log(f"   window {i + 1}/{len(t0s)} at {t0:.0f} s: {time.time() - t:.0f} s")
        y = out[:, :int(end * SR)]
    else:
        if "excerpt" in o:
            w = list(SM.excerpts().values())[int(o["excerpt"]) - 1][0]
        else:
            q = tuple(int(v) for v in o["piece"].split(","))
            w = (SM.pid(q), float(o.get("t0", 0.0)), 0.0, float(SM.M.DUR))
        if (w[0], w[1]) not in S.off or o.get("times", "found") == "found" and q_unseen(w):
            times(S, m, [w], o.get("run", "mm3/best"), log)
        s = song(S, m, w)
        y = SP.play(s, m, np.random.default_rng([seed, 17]), mics, **kw)
        done(s, m)
    log(f"   rendered {y.shape[1] / SR:.1f} s in {time.time() - t:.0f} s")
    g = 10 ** (float(o["gain"]) / 20) if "gain" in o else 10 ** (-1 / 20) / np.abs(y).max()
    sf.write(o.get("out", "stereo.wav"), (y * g).T, SR, subtype="PCM_24")
    log(f"   {o.get('out', 'stereo.wav')}: gain {20 * math.log10(g):+.1f} dB, peak {20 * math.log10(np.abs(y * g).max()):+.1f} dBFS")


def q_unseen(w):
    """A window of a piece the training did not see (its times are not in the save)."""
    return tuple(int(v) for v in (w[0].split("AUDIO_")[1][:2], w[0].split("--")[-1])) in SM.JUDGE + SM.STALL


# ---------------------------------------------------------------- reading files

def octaves(x):
    """[channels, octaves] dB: each channel's power by octave (OCT's edges) through Kaiser band filters of about 120 dB stopband (a transition of half the lower edge, at most 150 Hz), the first 1 s and the last
    0.5 s left out. The top octave is 60-90 dB under the main ones: a read through an FFT window (Hann, Blackman-Harris, Tukey) takes the main octaves' leakage for it, and that leakage moves with
    any change of timing (2026-12-18: up to +4-8 dB of a difference that is not there)."""
    from scipy.signal import fftconvolve, firwin
    x = np.atleast_2d(x)
    o = []
    for a, b in zip(OCT[:-1], OCT[1:]):
        n = int(187000 / min(a / 2, 150.0)) | 1
        h = firwin(n, [a, min(b, SR / 2 - 100)], pass_zero=False, fs=SR, window=("kaiser", 12.0))
        y = fftconvolve(x, h[None], mode="same", axes=-1)[:, SR:-SR // 2]
        o.append((y ** 2).sum(1))
    return 10 * np.log10(np.array(o).T + 1e-300)


def coherence(x):
    """[octaves 125 Hz .. 8 kHz] the left/right magnitude-squared coherence (pianonn/stereo.band_stereo over 0.5 s segments, power-weighted)."""
    b = tuple(zip(OCT[2:-1], OCT[3:]))
    r = stereo.band_stereo(x.T, SR, bands=b)
    return (r["msc"] * r["power"]).sum(0) / r["power"].sum(0)


# ---------------------------------------------------------------- the listening set

WHAT = """MAESTRO's Yamaha (Recital17-19 of 2018) as mm3 learnt it from the music in one channel, now played in two microphones and a room made by us (scripts/stereo_play.py, pianonn/stereo_play.py). Pieces the
model never trained on; one random draw each, notes at the times the model found; the same draw of the piano in every version of an excerpt (only the room differs). Nothing recorded is replayed. No
recording hiss in the model's files. One gain for all the files ({gain:+.1f} dB), 30 s each (the last 0.3 s faded). Nothing blind: the recording is the open reference.

The piano at a pair of microphones 2 m out from the piano's curved (treble) side, 1.3 m up, 0.5 m apart, the lid open: every partial, body mode and ringing string split between the two by a simulated
soundboard, each keeping the level mm3 learnt as the mean of the two powers; each key's sound reaches each microphone at its own time (0-3.3 ms).

  excerptN_recording.wav    the recording's own two channels
  excerptN_as_recorded.wav  the room mm3 learnt (its five fades and level per frequency, each key's send), now in two channels alike as a diffuse field is at 0.5 m
  excerptN_small.wav        a small room as a smooth tail: T60 0.6 s at 125 Hz falling to 0.35 s at 8 kHz, its energy -4 dB re the direct sound (the smooth room heard on 2026-12-18)
  excerptN_hall.wav         a hall as a smooth tail: T60 2.2 s at 125 Hz falling to 0.9 s at 8 kHz, -3 dB
  excerpt2_as_recorded_pair_0.3m.wav   as excerpt2_as_recorded, the two microphones 0.3 m apart instead of 0.5 m (the same middle)

{key}
"""


def make_set(S, m, z, o, log=print):
    D = o.get("out", "samples/stereo1/")
    os.makedirs(D, exist_ok=True)
    E = SM.excerpts()
    times(S, m, [x[0] for x in E.values()], o.get("run", "mm3/best"), log)
    A = SP.Mics()
    N = place(dict(spacing="0.3"))
    rooms = {"as_recorded": SP.Room.as_recorded(m), "small": SP.Room.made(SP.SMALL, -4.0, "small"), "hall": SP.Room.made(SP.HALL, -3.0, "hall")}
    Y, key, took = {}, [], []
    for i, (nm, (w, su, so, v, n)) in enumerate(E.items()):
        s = song(S, m, w)
        Y[i, "recording"] = sf.read(SM.ROOT + f"audio/{w[0]}.flac", start=int(round(w[1] * SR)), frames=SM.M.DUR * SR, dtype="float64", always_2d=True)[0].T
        for r, R in rooms.items():
            t = time.time()
            Y[i, r] = SP.play(s, m, np.random.default_rng([i, 17]), A, R)
            took.append(time.time() - t)
            log(f"   excerpt{i + 1} {r}: {took[-1]:.0f} s")
        if i == 1:
            Y[i, "as_recorded_pair_0.3m"] = SP.play(s, m, np.random.default_rng([i, 17]), N, rooms["as_recorded"])
        done(s, m)
        key.append(f"excerpt{i + 1}: {nm}: {w[0].split('AUDIO_')[1]}, {w[1]:.0f}-{w[1] + 30:.0f} s; {n} strikes, the forty hardest of velocity {v:.0f} on average, the sustain down {100 * su:.0f} % of the time, the soft pedal {100 * so:.0f} %")
    g = 10 ** (-1 / 20) / max(np.abs(y).max() for y in Y.values())
    for f in os.listdir(D):
        if f.endswith(".wav"):
            os.remove(D + f)
    for (i, k), y in Y.items():
        n = y.shape[1]
        sf.write(D + f"excerpt{i + 1}_{k}.wav", (y * g * np.minimum(1, (n - np.arange(n)) / (0.3 * SR))).T, SR, subtype="PCM_24")
    open(D + "what.txt", "w", encoding="utf-8").write(WHAT.format(gain=20 * math.log10(g), key="\n".join(key)))
    log(f"   {D}: {len(Y)} files, gain {20 * math.log10(g):+.1f} dB; a render of 30 s took {np.median(took):.0f} s (median of {len(took)}; {min(took):.0f}-{max(took):.0f})")
    read_set(D, log)


def read_set(D, log=print):
    """Every file: finite, its peak, its level by octave and its left/right balance by octave next to the recording's; the left/right coherence by octave (for the report, not a mark)."""
    fs = sorted(f for f in os.listdir(D) if f.endswith(".wav"))
    log("   per file: peak dBFS; level by octave re the recording's (the mean of the channels' powers), dB, " + " ".join(str(a) for a in OCT[:-1]) + " Hz; L - R by octave, dB; L/R coherence 125-8k Hz")
    for i in sorted({f.split("_")[0] for f in fs}):
        x0 = sf.read(D + f"{i}_recording.wav")[0].T
        o0 = octaves(x0)
        for f in [q for q in fs if q.startswith(i + "_")]:
            x = sf.read(D + f)[0].T
            assert np.isfinite(x).all(), f
            o = octaves(x)
            lev = 10 * np.log10((10 ** (o / 10)).mean(0)) - 10 * np.log10((10 ** (o0 / 10)).mean(0))
            log(f"   {f:38s} peak {20 * np.log10(np.abs(x).max()):+5.1f} | level " + " ".join(f"{v:+5.1f}" for v in lev) + " | L-R " + " ".join(f"{v:+5.1f}" for v in o[0] - o[1])
                + " | coh " + " ".join(f"{v:.2f}" for v in coherence(x)))


# ---------------------------------------------------------------- the checks

def check(S, m, z, o, log=print):
    from pianonn import spec_music2 as m2
    E = list(SM.excerpts().values())
    w = E[0][0]
    times(S, m, [w], o.get("run", "mm3/best"), log)
    s = song(S, m, w)
    U, A = SP.Unit(), SP.Mics()
    R = SP.Room.as_recorded(m)
    db = lambda a: 10 * np.log10(np.mean(a ** 2) + 1e-300)
    no_noise = ("strikes", "body", "ring")

    log("1. One microphone of unit gains against the one-channel draw (excerpt 1, the noises apart: their draws are made a key at a time here)")
    t = time.time()
    a = SP.play(s, m, np.random.default_rng(5), U, None, only=no_noise)[0]
    b = m2.Song.draw(s, m, np.random.default_rng(np.random.default_rng(5).integers(1 << 31)), only=no_noise)
    log(f"   dry: {db(a):.2f} against {db(b):.2f} dB; the largest difference {20 * np.log10(np.abs(a - b).max() / np.sqrt(np.mean(b ** 2))):.0f} dB re its rms ({time.time() - t:.0f} s)")
    t = time.time()
    a = SP.play(s, m, np.random.default_rng(5), U, R, even=True, hiss=True, only=no_noise)[0]
    b = s.draw(m, np.random.default_rng(5), floor=True, even=True, only=no_noise)
    log(f"   with the recorded room evened and the hiss: {db(a):.2f} against {db(b):.2f} dB; the largest difference {20 * np.log10(np.abs(a - b).max() / np.sqrt(np.mean(b ** 2))):.0f} dB re its rms ({time.time() - t:.0f} s)")
    a = SP.play(s, m, np.random.default_rng(5), U, R, even=False, only=no_noise)[0]
    b = s.draw(m, np.random.default_rng(5), floor=False, even=False, only=no_noise)
    log(f"   with the recorded room not evened: the largest difference {20 * np.log10(np.abs(a - b).max() / np.sqrt(np.mean(b ** 2))):.0f} dB re its rms")
    P0, P1 = [], []
    for q in range(4):
        P0.append(octaves(m2.Song.draw(s, m, np.random.default_rng([q, 1]), only=("noise",))[None])[0])
        P1.append(octaves(SP.play(s, m, np.random.default_rng([q, 2]), U, None, only=("noise",)))[0])
    log("   the noises alone, a key at a time against all at once, 4 draws each, dB by octave " + " ".join(str(a) for a in OCT[:-1]) + ": "
        + " ".join(f"{v:+.2f}" for v in 10 * np.log10(np.mean(10 ** (np.array(P1) / 10), 0) / np.mean(10 ** (np.array(P0) / 10), 0))))

    log("2. The parts at the pair against one microphone (excerpt 1, the same draws): the mean of the pair's powers over the one channel's, dB by octave " + " ".join(str(a) for a in OCT[:-1]))
    lv = {}
    for part in ("strikes", "body", "noise", "ring"):
        x1 = SP.play(s, m, np.random.default_rng(7), U, None, only=(part,))
        x2 = SP.play(s, m, np.random.default_rng(7), A, None, only=(part,))
        o1, o2 = octaves(x1)[0], 10 * np.log10((10 ** (octaves(x2) / 10)).mean(0))
        log(f"   {part:8s} one channel by octave re its loudest, dB: " + " ".join(f"{v:+5.1f}" for v in o1 - o1.max()))
        lv[part] = (o1, o2)
        log(f"   {part:8s} " + " ".join(f"{v:+5.2f}" for v in o2 - o1) + "   (L - R " + " ".join(f"{v:+5.1f}" for v in octaves(x2)[0] - octaves(x2)[1]) + ")")
    for part in ("body", "noise"):
        d = (lv[part][1] - lv["strikes"][1]) - (lv[part][0] - lv["strikes"][0])
        log(f"   {part} against the strings, the pair less one channel, dB by octave: " + " ".join(f"{v:+5.2f}" for v in d))
    done(s, m)

    log("3. The noises' filters a microphone: a band's own filter (spec_gen.band_gains, zero phase, the one-channel draw's) times a gain and a pure delay; energy over time of the whole filter, key 30 / 60 / 90")
    n = 1 << 15
    fr = np.fft.rfftfreq(n, 1 / SR)
    G = sg.band_gains(fr)
    for k in (30, 60, 90):
        row = []
        for c in range(2):
            H = (G * A.band_gains(k)[c][:, None]).sum(0) * np.exp(-2j * np.pi * fr * A.delay[c, k - 21] / SR)
            h = np.fft.irfft(H, n)
            e = h ** 2 / (h ** 2).sum()
            tt = (np.arange(n) + n // 2) % n - n // 2                                       # samples, the second half before 0
            at = A.delay[c, k - 21]
            row.append(f"mic {c}: delay {at / SR * 1e3:.2f} ms, energy within 1 ms of it {e[np.abs(tt - at) <= 24].sum():.3f}, more than 5 ms before it {e[tt < at - 120].sum():.1e}, more than 50 ms after it {e[tt > at + 1200].sum():.1e}")
        log(f"   key {k}: " + "; ".join(row))

    log("4. Single held notes (a made MIDI: keys 33 45 57 69 81 93, velocity 80, each held 3.5 s, 5 s apart, the pedal up), the strings only: each partial's mean power over the pair against one channel")
    import pickle
    notes = np.array([(k, 1 + 5 * i, 4.5 + 5 * i, 80) for i, k in enumerate((33, 45, 57, 69, 81, 93))], float)
    d = tempfile.mkdtemp(prefix="stereo_check_")
    mid = d + "/held.mid"
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    ins = pretty_midi.Instrument(0)
    ins.notes = [pretty_midi.Note(int(v), int(k), a, b) for k, a, b, v in notes]
    pm.instruments.append(ins)
    pm.write(mid)
    pid, t0s, end = midi_windows(S, mid)
    s = S.song((pid, 0.0, 0.0, float(SM.M.DUR)), rec=False).to(S.dev).place(m)
    x1 = SP.play(s, m, np.random.default_rng(3), U, None, only=("strikes",))[0]
    x2 = SP.play(s, m, np.random.default_rng(3), A, None, only=("strikes",))
    done(s, m)
    ratio = []
    for i, (k, a, b, v) in enumerate(notes):
        i0, i1 = int((a + 0.05) * SR), int((a + 3.05) * SR)
        win = np.hanning(i1 - i0)
        X1 = np.abs(np.fft.rfft(x1[i0:i1] * win)) ** 2
        X2 = np.abs(np.fft.rfft(x2[:, i0:i1] * win, axis=1)) ** 2
        pk = [j for j in range(3, len(X1) - 3) if X1[j] == X1[j - 3:j + 4].max() and X1[j] > X1.max() * 1e-5]
        for j in pk:
            ratio.append((k, j / 3.0, 10 * np.log10(X2[:, j - 2:j + 3].sum(1).mean() / X1[j - 2:j + 3].sum())))
        on1 = np.argmax(np.abs(x1[int(a * SR) - 2400:]) > 1e-3 * np.abs(x1[int(a * SR):int(a * SR) + 4800]).max())
        on2 = [np.argmax(np.abs(x2[c, int(a * SR) - 2400:]) > 1e-3 * np.abs(x2[c, int(a * SR):int(a * SR) + 4800]).max()) for c in range(2)]
        log(f"   key {int(k)}: arrival at the microphones after the one channel's, samples {on2[0] - on1} {on2[1] - on1} (geometry: {A.delay[0, int(k) - 21]} {A.delay[1, int(k) - 21]})")
    r = np.array([q[2] for q in ratio])
    log(f"   {len(r)} partials (peaks within 50 dB of each note's loudest): the pair's mean power over the one channel's, dB: median {np.median(r):+.3f}, sd {r.std():.3f}, 2.5-97.5 % {np.percentile(r, 2.5):+.2f} .. {np.percentile(r, 97.5):+.2f}")

    log("5. The rooms' tails: T60 a band read by backward integration (-5 to -35 dB) on the band's filter of each channel, against the same read on the expected decay; energy a band against the setting; coherence against sinc(2 f d / c)")
    fr = np.fft.rfftfreq(1 << 18, 1 / SR)
    for nm, rm in (("as recorded", R), ("small", SP.Room.made(SP.SMALL, -4.0)), ("hall", SP.Room.made(SP.HALL, -3.0))):
        H = [rm.tails(np.random.default_rng([j, 1]), np.random.default_rng([j, 2]), 0.5) for j in range(16)]
        n = max(h.shape[1] for h in H)
        H = np.stack([np.pad(h, ((0, 0), (0, n - h.shape[1]))) for h in H])               # [16, 2, n]
        N = 1 << int(math.ceil(math.log2(n)))
        f_ = np.fft.rfftfreq(N, 1 / SR)
        Gb = sg.band_gains(f_)
        X = np.fft.rfft(H, N, axis=-1)
        sh_ = SP.band_shares(N)
        line = []
        for b, c in enumerate(SP.band_centres()):
            if c < 100 or c > 9000 or b % 3:
                continue
            y = np.fft.irfft(X * Gb[b], N, axis=-1)[..., :n]
            e = (y ** 2).sum(-1)                                                           # [16, 2]
            edc = np.cumsum(((y ** 2).mean((0, 1)))[::-1])[::-1]
            tt = np.arange(n) / SR
            ov = (Gb[b] ** 2 * Gb ** 2).mean(1)                                            # [NB] what each band's tail gives through band b's filter
            exp_ = sum((rm.levels[q][None] * np.exp(-rm.rates[q][None] * tt[:, None])) for q in range(len(rm.rates))) @ ov      # the expected energy still to come
            rd = lambda q: (lambda L: -60 / np.polyfit(tt[(L < -5) & (L > -35)], L[(L < -5) & (L > -35)], 1)[0])(10 * np.log10(q / q[0]))
            lev = 10 * np.log10(e.mean() / sh_[b])
            coh = (y[:, 0] * y[:, 1]).sum() / np.sqrt((y[:, 0] ** 2).sum() * (y[:, 1] ** 2).sum())
            want = (Gb[b] ** 2 @ np.sinc(2 * f_ * 0.5 / SP.C_AIR)) / (Gb[b] ** 2).sum()
            line.append(f"{c:.0f} Hz: T60 {rd(edc):.2f} (expected {rd(exp_):.2f}, setting {rm.t60()[b]:.2f}) s, level {lev:+.1f} (expected {10 * np.log10(exp_[0] / sh_[b]):+.1f}, setting {10 * np.log10(rm.levels[:, b].sum()):+.1f}) dB, coherence {coh:+.2f} (sinc {want:+.2f})")
        log(f"   {nm}: " + "; ".join(line))
    hh = SP.Room.as_recorded(m).tails(np.random.default_rng(9), np.random.default_rng(10), 0.5)
    h0 = SM.sh.Song.tail(None, m, np.random.default_rng(9))
    log(f"   as recorded, channel 0 against spec_maestro.Song.tail at mm3's numbers (same draws): largest difference {np.abs(hh[0] - h0).max():.1e} (its rms {np.sqrt(np.mean(h0 ** 2)):.1e}); "
        f"channel 1's energy over channel 0's {10 * np.log10((hh[1] ** 2).sum() / (hh[0] ** 2).sum()):+.2f} dB")
    log("   the per-key send of the recorded room (h.rk), dB: " + " ".join(f"{v:+.1f}" for v in np.percentile(m.h['rk'].detach().cpu().numpy(), (0, 10, 50, 90, 100))) + " (min, 10, 50, 90 %, max)")


if __name__ == "__main__":
    cmd, o = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    S, m, z = load(o.get("run", "mm3/best"), o.get("player", "0") == "1")
    if cmd == "render":
        render(S, m, o)
    elif cmd == "set":
        make_set(S, m, z, o)
    elif cmd == "check":
        check(S, m, z, o)
    else:
        raise SystemExit(__doc__)

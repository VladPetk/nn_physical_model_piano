"""Single Pianoteq notes under a moving or part-way sustain pedal: the yardstick for a damper's law learnt from music (2026-12-11; the owner's yes). They train nothing.

    python scripts/pianoteq_pedal.py plan                       # what is played, from the 93 pieces' pedalling: scratch/pp/plan.json
    python scripts/pianoteq_pedal.py render --workers 12        # data/pianoteq/steinway_d_dry_partpedal
    python scripts/pianoteq_pedal.py check                      # the notes with the pedal fully up and fully down against the existing takes

As scripts/pianoteq_notes.py renders (its plugin, the old set's state.bin, flush between strikes, gain, rate), but the pedal is played as the music set plays it
(scripts/pianoteq_music.py): as CC64 messages in a MIDI file. index.json: pianoteq_notes' fields and `cc` [[s after the note-on, value], ..] of every strike.

The sets, every value a quantile of the 93 pieces' MIDI (873,158 notes), none a round number by hand:
  steady  the pedal at one value from before the strike on: the values are the 5, 15 .. 95 % quantiles of where the pedal stands (1-126) in the 2 s after a key-up
  dip     a note the pedal holds (key up), the pedal under 64 for a moment and back: real stretches of pedal messages, those nearest to the 25, 50, 75 % quantiles of the
          time under 64, once among the dips to 0 (62 % of them) and once among those that end at the others' middle lowest value
  catch   the key up while the pedal is under 64, the pedal down soon after: real stretches, nearest to the 25, 50, 75 % quantiles of the time to its return among
          those within 0.3 s (29 % of such key-ups), once with the pedal at 0 at the key-up, once at the others' middle value
  lift    the pedal let go for good: real falls nearest to the 25, 50, 75 % quantiles of the fall's time from 100 to its lowest
  known   the pedal at 0 (held 0.3 s, velocities 40 and 90) and at 127 (held 1 s, velocities 30 and 70): conditions the existing sets hold with two takes each
Keys: the 5, 20, 35, 50, 65, 80, 95 % quantiles of the notes played (under the last damper); velocities: 25 and 75 %; the key held: the median for catch (the key alone holds the
note), 75 % for steady; for dip and lift the note's age at the lift is its median.
"""
import argparse
import glob
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pianoteq_notes as P  # noqa: E402

OUT, PLAN = "data/pianoteq/steinway_d_dry_partpedal", "scratch/pp/plan.json"
STATE = "data/pianoteq/steinway_d_dry/state.bin"
MIDI = "data/pianoteq/steinway_d_dry_music/midi/*.npz"
TAIL = 4.0                       # s recorded after the last thing that happens
SEED = 20261213
AHEAD = 3.0                      # s: the pedal goes to its first value so long before the recording starts, so that its own noise and what it sets ringing are over


def plan():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from pianonn.bench import effective_ends
    key, vel, hold, age, hist = [], [], [], [], np.zeros(128)
    dips, catches, lifts = [], [], []
    for pi, f in enumerate(sorted(glob.glob(MIDI))):
        z = np.load(f)
        n, t, v = z["notes"], z["sustain_t"], z["sustain_v"].astype(float)
        k = n[:, 0] <= 91
        key += n[k, 0].tolist()
        vel += n[k, 3].tolist()
        hold += (n[k, 2] - n[k, 1]).tolist()
        if len(t) < 3:
            continue
        val = lambda x: v[np.maximum(np.searchsorted(t, x, side="right") - 1, 0)]
        for a in n[k][::7, 2]:
            np.add.at(hist, val(np.arange(a, a + 2, 0.02)).astype(int), 1)
        e = effective_ends(n, t, v)
        lifted = k & (e > n[:, 2] + 1e-3)
        age += (e[lifted] - n[lifted, 1]).tolist()
        down = v >= 64
        c = np.nonzero(down[1:] != down[:-1])[0] + 1
        stay = lambda i, s, ok: ok(v[i:np.searchsorted(t, t[i] + s)]).all()          # what the pedal does in the s seconds from message i on
        for a, b in zip(c, c[1:]):
            if down[a] or t[a] < 1:
                continue
            h = a
            while h > 0 and v[h] < 100 and t[a] - t[h] < 2:
                h -= 1
            clean = v[h] >= 100 and val(t[h] - 0.1) >= 100                                # it comes from a full pedal
            low = a + int(np.argmin(v[a:b]))
            if clean and t[b] - t[a] < 1.0 and stay(b, 1.5, lambda x: x >= 64) and val(t[b] + 0.5) >= 100:
                dips.append((t[b] - t[a], v[low], pi, t[a], t[h], t[b]))
            if clean and v[low] <= 5 and stay(low, 1.5, lambda x: x < 20):
                lifts.append((t[low] - t[h], v[low], pi, t[a], t[h], t[low]))
        up = n[k & (val(n[:, 2]) < 64), 2]
        dn = c[down[c]]
        for a in up[::3]:
            j = np.searchsorted(t[dn], a)
            if j < len(dn) and t[dn[j]] - a < 0.3 and stay(dn[j], 1.5, lambda x: x >= 64) and val(t[dn[j]] + 0.5) >= 100:
                catches.append((t[dn[j]] - a, val(a), pi, a, a - 0.3, t[dn[j]]))
    q = lambda x, p: np.quantile(np.asarray(x, float), p)
    part = hist[1:127] / hist[1:127].sum()
    steady = [int(1 + np.searchsorted(np.cumsum(part), p)) for p in np.arange(0.05, 1, 0.1)]
    files = sorted(glob.glob(MIDI))

    def curve(d):
        """The messages round a stretch, s after its first crossing (for catch: the key-up), one before it and up to 0.5 s after it, then nothing."""
        z = np.load(files[d[2]])
        t, v = z["sustain_t"], z["sustain_v"]
        a, b = max(np.searchsorted(t, d[4], side="right") - 1, 0), np.searchsorted(t, d[5] + 0.5)
        o = [[round(float(x - d[3]), 4), int(y)] for x, y in zip(t[a:b], v[a:b])]
        o[0][0] = max(o[0][0], float(d[4] - d[3]) - 0.02)
        return o

    def pick(D, what):
        x = np.array([d[0] for d in D])
        o = []
        for p in (0.25, 0.5, 0.75):
            want = np.quantile(x, p)
            d = D[int(np.argmin(np.abs(x - want)))]
            o.append(dict(what=what, q=p, time=round(float(d[0]), 4), value=float(d[1]), piece=os.path.basename(files[d[2]])[:-4], at=round(float(d[3]), 3), cc=curve(d)))
        return o

    def near(D):
        """The stretches whose value is within 3 of the middle one of those not at 0."""
        m = np.median([d[1] for d in D if d[1] > 0])
        return [d for d in D if abs(d[1] - m) <= 3], m
    d0, (d1, dm), (c1, cm) = [d for d in dips if d[1] == 0], near(dips), near(catches)
    c0 = [d for d in catches if d[1] == 0]
    o = dict(keys=[int(x) for x in q(key, (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95))], vels=[int(x) for x in q(vel, (0.25, 0.75))], hold=round(float(q(hold, 0.5)), 3), hold_long=round(float(q(hold, 0.75)), 3),
             age=round(float(q(age, 0.5)), 3), steady=steady, curves=pick(d0, "dip to 0") + pick(d1, f"dip to about {dm:.0f}") + pick(c0, "catch from 0") + pick(c1, f"catch from about {cm:.0f}") + pick(lifts, "lift"),
             n=dict(dips=len(dips), to0=len(d0), others=len(d1), catches=len(catches), from0=len(c0), from_others=len(c1), lifts=len(lifts)))
    os.makedirs(os.path.dirname(PLAN), exist_ok=True)
    json.dump(o, open(PLAN, "w"), indent=1)
    print(json.dumps({k: v for k, v in o.items() if k != "curves"}))
    for c in o["curves"]:
        print(c["what"], c["q"], "time", c["time"], "value", c["value"], "messages", len(c["cc"]), c["cc"][:3], "..", c["cc"][-2:])
    print("strikes", sum(len(v) for v in strikes(o).values()))


def strikes(o):
    """{key: [dict(set, vel, hold, tail, cc (s after the note-on), ..)]} in an order drawn for every key, so that no condition stands where the old sets had it."""
    out = {}
    for k in o["keys"]:
        L = [dict(set="steady", vel=v, hold=o["hold_long"], tail=TAIL, cc=[[-0.1, s]], value=s) for v in o["vels"] for s in o["steady"]]
        for c in o["curves"]:
            for v in o["vels"]:
                if c["what"].startswith("catch"):
                    L.append(dict(set="catch", vel=v, hold=o["hold"], cc=[[t + o["hold"], x] for t, x in c["cc"]], tail=TAIL, what=c["what"], time=c["time"]))
                else:
                    L.append(dict(set="dip" if c["what"].startswith("dip") else "lift", vel=v, hold=o["hold_long"], cc=[[t + o["age"], x] for t, x in c["cc"]], tail=TAIL + o["age"] - o["hold_long"] + (max(0, c["cc"][-1][0])), what=c["what"], time=c["time"]))
        L += [dict(set="known", vel=v, hold=0.3, tail=2.0, cc=[[-0.1, 0]], value=0) for v in (40, 90)] + [dict(set="known", vel=v, hold=1.0, tail=10.0, cc=[[-0.1, 127]], value=127) for v in (30, 70)]
        for s in L:                                                                # nothing before the recording's 0.1 s: what the pedal was then, at its start
            pre = [x for x in s["cc"] if x[0] <= -0.1]
            s["cc"] = [[-0.1, pre[-1][1] if pre else s["cc"][0][1]]] + [x for x in s["cc"] if x[0] > -0.1]
        rng = np.random.default_rng([SEED, k])
        out[k] = [L[i] for i in rng.permutation(len(L))]
    return out


def job(a):
    import mido
    import soundfile as sf
    from scipy.signal import resample_poly
    key, L, state = a
    path = os.path.join(OUT, "audio", f"partpedal_{key:03d}.flac")
    eng, pt = P.make_plugin(state)
    P.flush(eng, pt)
    rows, chunks, pos, quiet = [], [], 0, []
    for s in L:
        dur, lead = P.PRE + s["hold"] + s["tail"], P.PRE + AHEAD
        ev = [(0.0 if t <= -P.PRE else t + lead, 0, mido.Message("control_change", control=64, value=int(v))) for t, v in s["cc"]]
        ev += [(lead, 1, mido.Message("note_on", note=key, velocity=s["vel"])), (lead + s["hold"], 1, mido.Message("note_off", note=key, velocity=0)), (AHEAD + dur + 0.05, 2, mido.Message("control_change", control=64, value=0))]
        m = mido.MidiFile(ticks_per_beat=960)
        tr = mido.MidiTrack()
        m.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        now = 0
        for t, _, msg in sorted(ev, key=lambda e: (e[0], e[1])):
            tick = int(round(max(t, 0) * 1920))
            tr.append(msg.copy(time=tick - now))
            now = tick
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "n.mid")
            m.save(f)
            pt.load_midi(f, clear_previous=True, beats=False, all_events=True)
            eng.render(AHEAD + dur + 0.1)
        x = eng.get_audio()[:2, int(AHEAD * P.SR_RENDER):int(AHEAD * P.SR_RENDER) + int(round(dur * P.SR_RENDER))].astype(np.float64)
        y = (resample_poly(x, 1, P.SR_RENDER // P.SR_OUT, axis=1) * P.GAIN).astype(np.float32)
        quiet.append(20 * np.log10(np.abs(y[:, :int(0.09 * P.SR_OUT)]).max() + 1e-30))
        P.flush(eng, pt)
        rows.append(dict(set=s["set"], key=key, vel=s["vel"], take=0, hold=s["hold"], tail=s["tail"], soft=0.0, file=f"audio/partpedal_{key:03d}.flac", start=pos, length=y.shape[1], note_on=int(round(P.PRE * P.SR_OUT)),
                         cc=[[round(t, 4), int(v)] for t, v in s["cc"]], **{q: s[q] for q in ("value", "what", "time") if q in s}))
        chunks.append(y)
        pos += y.shape[1]
    a = np.concatenate(chunks, 1).T
    assert np.abs(a).max() < 1
    sf.write(path, a, P.SR_OUT, subtype="PCM_24", format="FLAC")
    return key, rows, max(quiet)


def render(a):
    o = json.load(open(PLAN))
    os.makedirs(OUT + "/audio", exist_ok=True)
    t0, S, rows, q = time.time(), strikes(o), [], []
    with Pool(a.workers) as pool:
        for key, r, quiet in pool.imap(job, [(k, L, os.path.abspath(STATE)) for k, L in S.items()]):
            rows += r
            q.append(quiet)
    json.dump(rows, open(OUT + "/index.json", "w"))
    json.dump(dict(made="scripts/pianoteq_pedal.py, 2026-12-11", state=STATE, plan=o, keys=list(S), gain=P.GAIN, sr=P.SR_OUT, pedal="CC64 messages, as scripts/pianoteq_music.py", note="a yardstick: trains nothing", ahead=AHEAD), open(OUT + "/config.json", "w"), indent=1)
    print(f"{len(rows)} strikes, {sum(r['length'] for r in rows) / P.SR_OUT / 60:.0f} min of audio, {time.time() - t0:.0f} s; loudest sample in the 0.09 s before a strike {max(q):.0f} dBFS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    plan() if a.cmd == "plan" else render(a)

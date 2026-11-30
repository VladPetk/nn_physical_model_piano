"""MAESTRO's MIDI played through Pianoteq (dry): a music set where the target is a known piano (2026-11-11).

    python scripts/pianoteq_music.py data/maestro24k data/pianoteq/steinway_d_dry_music \\
        --state data/pianoteq/steinway_d_dry/state.bin --years 2018 --workers 8

Every piece's cached MIDI (notes, sustain / sostenuto / soft as recorded, continuous) is written to a MIDI file and
rendered by the Pianoteq plugin with the note set's settings (``pianoteq_notes.make_plugin``: the same preset, dry, the
same -6 dB), 3 s past the last release, at 48 kHz, stored at 24 kHz, 24-bit FLAC. The output has the layout of
``data/maestro24k`` (``index.json`` with id, split, year, duration, audio, midi; the MIDI caches copied), so
``data.MaestroSegments`` reads it as it reads MAESTRO.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(__file__))

TPB, TEMPO = 960, 500000  # 1920 ticks per second


def write_midi(z, path):
    import mido

    ev = []
    for p, t0, t1, v in z["notes"]:
        ev.append((float(t0), 1, mido.Message("note_on", note=int(p), velocity=int(max(1, min(127, v))))))
        ev.append((float(t1), 0, mido.Message("note_off", note=int(p), velocity=0)))
    for name, cc in (("sustain", 64), ("sostenuto", 66), ("soft", 67)):
        for t, v in zip(z[name + "_t"], z[name + "_v"]):
            ev.append((max(float(t), 0.0), 2, mido.Message("control_change", control=cc, value=int(round(min(127, max(0, v)))))))
    ev.sort(key=lambda e: (e[0], e[1]))
    m = mido.MidiFile(ticks_per_beat=TPB)
    tr = mido.MidiTrack()
    m.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=TEMPO, time=0))
    now = 0
    for t, _, msg in ev:
        tick = int(round(t * TPB * 1e6 / TEMPO))
        tr.append(msg.copy(time=max(0, tick - now)))
        now = max(now, tick)
    m.save(path)


def render(job):
    import pianoteq_notes as P

    src, out, row, state = job
    path = os.path.join(out, row["audio"])
    if os.path.exists(path):
        return row["id"], 0.0, "skipped"
    t0 = time.time()
    with np.load(os.path.join(src, row["midi"])) as z:
        z = {k: z[k] for k in z.files}
    seconds = float(z["notes"][:, 2].max()) + 3.0
    with tempfile.TemporaryDirectory() as d:
        mid = os.path.join(d, "piece.mid")
        write_midi(z, mid)
        eng, pt = P.make_plugin(state)
        P.flush(eng, pt)
        pt.load_midi(mid, clear_previous=True, beats=False, all_events=True)
        eng.render(seconds)
        x = eng.get_audio()[:2].astype(np.float64)
    y = (resample_poly(x, 1, P.SR_RENDER // P.SR_OUT, axis=1) * P.GAIN).T
    peak = np.abs(y).max()
    if peak >= 1.0:
        raise RuntimeError(f"{row['id']}: clipped ({peak:.3f})")
    sf.write(path + ".part", y.astype(np.float32), P.SR_OUT, subtype="PCM_24", format="FLAC")
    os.replace(path + ".part", path)
    return row["id"], time.time() - t0, f"ok {seconds:.0f} s, peak {20 * np.log10(peak):.1f} dBFS"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="data/maestro24k (its index and MIDI caches)")
    ap.add_argument("out")
    ap.add_argument("--state", required=True)
    ap.add_argument("--years", type=int, nargs="*", default=[2018])
    ap.add_argument("--splits", nargs="*", default=["train", "validation", "test"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = [r for r in json.load(open(os.path.join(a.src, "index.json")))
            if r["year"] in a.years and r["split"] in a.splits]
    os.makedirs(os.path.join(a.out, "audio"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "midi"), exist_ok=True)
    out_rows = []
    for r in rows:
        shutil.copyfile(os.path.join(a.src, r["midi"]), os.path.join(a.out, r["midi"]))
        out_rows.append({**r, "audio": f"audio/{r['id']}.flac", "source": "pianoteq"})
    rows_sorted = sorted(out_rows, key=lambda r: -r["duration"])
    t0 = time.time()
    with Pool(a.workers) as pool:
        for k, (pid, dt, status) in enumerate(pool.imap_unordered(
                render, [(a.src, a.out, r, os.path.abspath(a.state)) for r in rows_sorted]), 1):
            print(f"[{k}/{len(rows)}] {pid}: {status} ({dt:.0f} s, elapsed {time.time() - t0:.0f} s)", flush=True)
    for r in out_rows:
        r["duration"] = sf.info(os.path.join(a.out, r["audio"])).duration
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(out_rows, f, indent=1)
    print(f"{len(out_rows)} pieces, {sum(r['duration'] for r in out_rows) / 3600:.2f} h, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

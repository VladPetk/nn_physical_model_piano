"""Audio for an AR_enc_dec judging batch (group layout, e.g. rank_v1): every prime and take through our piano,
plain (the quantized notes) and humanized (Pianist Transformer, the grid kept as the clock), at each playback
rate, as mp3 in <batch>/audio/<group>/.

Only reads the batch (meta.json, groups.jsonl, judgments.jsonl); writes nothing outside <out>. A take is
humanized with its whole prime as context (prime + continuation, one passage), then its lead-in (the prime's
last bars, as the judging page plays it) and continuation are cut out. The prime alone is humanized on its own.
Seeds are crc32("<group>/<slot>") and crc32("<group>/prime"), so a re-run gives the same performances.
Files are written atomically; <group>/done.json marks a finished group, so the run resumes.

    humanize/.venv/Scripts/python.exe humanize/sweep_audio.py C:/Users/Vlad/AR_enc_dec/preference_ranking/batches/rank_v1 --mode bars2
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perform as P  # noqa: E402
from fast_pt import PT, FastPT  # noqa: E402

TPQ_DEFAULT, BPM = 96, 100  # the judging page plays the quantized grid at PREVIEW_BPM = 100


def sha256(path, cap=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(root):
    try:
        rev = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "humanize", "vst"], capture_output=True,
                               text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except OSError:
        return None


def write_mp3(path, x, sr, quality):
    tmp = path + ".tmp"
    sf.write(tmp, np.clip(x, -1.0, 1.0).astype(np.float32), sr, format="MP3", bitrate_mode="VARIABLE",
             compression_level=quality)
    os.replace(tmp, path)


def render_job(rows, pedal, rate, path, quality):
    x, sr = P.render(rows, pedal, None, rate=rate)
    write_mp3(path, x, sr, quality)
    return os.path.basename(path), len(x) / sr, float(np.abs(x).max())


def group_passages(fp, g, mode):
    """-> {name: (rows, pedal)} for the prime and every slot, plain and humanized, at rate 1."""
    tpq = TPQ_DEFAULT
    gid, pt = g["group_id"], g["prime_ticks"]
    out = {}
    out["prime_plain"] = (P.grid_rows(g["prime_notes"], tpq, BPM), np.zeros((0, 2)))
    out["prime_human"] = P.humanize(fp, g["prime_notes"], tpq, BPM, g["prime_bars"], pt, mode=mode,
                                    seed=zlib.crc32(f"{gid}/prime".encode()))
    for it in g["items"]:
        s = it["slot"]
        lo = it["lead_ticks"] - it["cont_ticks"]
        cut = pt - lo
        full = [list(n) for n in g["prime_notes"]] + [[p, a + pt, e + pt, v] for p, a, e, v in it["cont_notes"]]
        bars = list(g["prime_bars"]) + [pt + b for b in it["cont_bars"]]
        rows, ped = P.humanize(fp, full, tpq, BPM, bars, pt + it["cont_ticks"], mode=mode,
                               seed=zlib.crc32(f"{gid}/{s}".encode()), extra_anchors=[cut, pt])
        out[f"s{s}_human"] = P.cut(rows, ped, cut, cut * 60.0 / BPM / tpq)
        out[f"s{s}_plain"] = (P.grid_rows(it["leadin_notes"], tpq, BPM), np.zeros((0, 2)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch")
    ap.add_argument("--out", default=None, help="default <batch>/audio")
    ap.add_argument("--mode", default="bars2", help="grid, bar or barsN (humanize/perform.py)")
    ap.add_argument("--rates", default="1,2")
    ap.add_argument("--quality", type=float, default=0.4, help="mp3 VBR compression level (0 best .. 1 smallest)")
    ap.add_argument("--workers", type=int, default=6, help="render processes in parallel")
    ap.add_argument("--threads", type=int, default=8, help="torch threads for the humanizer")
    ap.add_argument("--limit", type=int, default=0, help="only the first N groups (unjudged first)")
    ap.add_argument("--groups", default="", help="comma-separated group ids (overrides the order)")
    args = ap.parse_args()

    batch = os.path.abspath(args.batch)
    out = os.path.abspath(args.out or os.path.join(batch, "audio"))
    os.makedirs(out, exist_ok=True)
    rates = [float(r) for r in args.rates.split(",")]
    meta = json.load(open(os.path.join(batch, "meta.json"), encoding="utf-8"))
    assert int(meta.get("tpq", TPQ_DEFAULT)) == TPQ_DEFAULT, meta.get("tpq")
    groups = [json.loads(l) for l in open(os.path.join(batch, "groups.jsonl"), encoding="utf-8")]
    groups.sort(key=lambda g: g.get("order", 0))
    judged = set()
    jp = os.path.join(batch, "judgments.jsonl")
    if os.path.exists(jp):
        judged = {json.loads(l)["group_id"] for l in open(jp, encoding="utf-8")}
    if args.groups:
        want = args.groups.split(",")
        by = {g["group_id"]: g for g in groups}
        groups = [by[w] for w in want]
    else:
        groups = [g for g in groups if g["group_id"] not in judged] + [g for g in groups if g["group_id"] in judged]
    if args.limit:
        groups = groups[: args.limit]

    root = os.path.dirname(HERE)
    manifest = {
        "schema": "pianonn.sweep_audio.v1",
        "batch": os.path.basename(batch), "mode": args.mode, "rates": rates, "tempo_bpm": BPM,
        "format": {"codec": "mp3", "vbr_level": args.quality, "sample_rate": 24000, "channels": 2,
                   "t0": "the passage's first beat at time 0 (the engine's lead-in is cut off)"},
        "files": "<group>/{prime,s<slot>}_{plain,human}_r<rate>.mp3; takes include the lead-in",
        "seed_rule": "crc32('<group>/<slot>'), crc32('<group>/prime')",
        "humanizer": {"model": "yhj137/pianist-transformer-rendering",
                      "weights_sha256": sha256(os.path.join(PT, "models", "sft", "model.safetensors")),
                      "temperature": 1.0, "top_p": 0.95, "decoder": "humanize/fast_pt.py (cpp)"},
        "engine": {"pianorender_sha256": sha256(P.EXE), "bundle_sha256": sha256(P.BUNDLE),
                   "options": list(P.ENGINE)},
        "code": git_head(root),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    mpath = os.path.join(out, "manifest.json")
    if os.path.exists(mpath):
        old = json.load(open(mpath, encoding="utf-8"))
        same = all(old.get(k) == manifest[k] for k in ("mode", "rates", "humanizer", "engine", "format"))
        if not same:
            raise SystemExit(f"{mpath} was made with other settings; use another --out")
    else:
        with open(mpath + ".tmp", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
        os.replace(mpath + ".tmp", mpath)

    torch.set_num_threads(args.threads)
    fp = FastPT()
    pool = ThreadPoolExecutor(args.workers)
    t0, n_done = time.time(), 0
    pending = []  # (gid, dir, futures, notes)

    def finish(item):
        gid, d, futs, notes = item
        files = {}
        for f in futs:
            name, dur, peak = f.result()
            files[name] = {"seconds": round(dur, 3), "peak": round(peak, 4)}
        with open(os.path.join(d, "notes.json.tmp"), "w", encoding="utf-8") as fh:
            json.dump(notes, fh)
        os.replace(os.path.join(d, "notes.json.tmp"), os.path.join(d, "notes.json"))
        with open(os.path.join(d, "done.json.tmp"), "w", encoding="utf-8") as fh:
            json.dump({"group_id": gid, "files": files}, fh, indent=1)
        os.replace(os.path.join(d, "done.json.tmp"), os.path.join(d, "done.json"))

    for g in groups:
        gid = g["group_id"]
        d = os.path.join(out, gid)
        if os.path.exists(os.path.join(d, "done.json")):
            continue
        os.makedirs(d, exist_ok=True)
        with torch.inference_mode():
            passages = group_passages(fp, g, args.mode)
        futs = []
        for name, (rows, ped) in passages.items():
            for r in rates:
                path = os.path.join(d, f"{name}_r{r:g}.mp3")
                futs.append(pool.submit(render_job, rows, ped, r, path, args.quality))
        notes = {name: {"rows": np.round(rows, 4).tolist(), "pedal": np.round(ped, 4).tolist()}
                 for name, (rows, ped) in passages.items() if name.endswith("_human")}
        pending.append((gid, d, futs, notes))
        while len(pending) > 2:  # keep the humanizer ahead of the renders, but bounded
            finish(pending.pop(0))
            n_done += 1
            el = time.time() - t0
            print(f"{n_done}/{len(groups)} groups, {el / 60:.1f} min, {el / n_done:.1f} s/group", flush=True)
    for item in pending:
        finish(item)
        n_done += 1
    pool.shutdown()
    print(f"done: {n_done} groups in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()

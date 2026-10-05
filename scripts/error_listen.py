"""Listening to the physics' error (docs/physics_revamp.md 15.2): what the recording has that the render lacks, and the
other way round, on the listening excerpts of ``samples/physics_revamp/main`` (manifest.json).

    python scripts/error_listen.py data/maestro24k --model phys=runs/physics_revamp/stereo/train/last.pt:physics \\
        --manifest samples/physics_revamp/main/manifest.json --out samples/physics_revamp/error

Per excerpt (the manifest's piece and start, ``--seconds`` long), the render of the physics (no residual, no per-strike
variation, as ``scripts/error_predict.py``) scaled to the recording's energy over the excerpt, and per channel on a
2048-point Hann STFT (hop 512):
- ``rec_excess``: the recording's magnitude minus the render's, kept where positive, with the recording's phase: what
  the recording has more of than the render, bin by bin;
- ``render_excess``: the render's magnitude minus the recording's, kept where positive, with the render's phase;
- ``waveform_diff``: recording minus render as waveforms: the two pianos at once, since phases, beat timings and noise
  never line up (for comparison only).
Written at their true levels (``README.md`` gives each one's level re the recording); ``<i>_ab.wav`` plays recording,
render, rec_excess, render_excess with half a second between.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

NF, HOP = 2048, 512


def stft(x):
    w = np.hanning(NF)
    idx = np.arange(0, len(x) - NF + 1, HOP)
    return np.stack([np.fft.rfft(x[i: i + NF] * w) for i in idx]), w


def istft(S, n, w):
    out, norm = np.zeros(n), np.zeros(n)
    for k, i in enumerate(range(0, n - NF + 1, HOP)):
        out[i: i + NF] += np.fft.irfft(S[k], NF) * w
        norm[i: i + NF] += w ** 2
    return out / np.maximum(norm, 1e-8)


def excess(a, b):
    """``a``'s magnitude minus ``b``'s where positive, with ``a``'s phase, per channel of ``[T, ch]``."""
    out = np.zeros((len(a), a.shape[1]))
    pad = ((NF, NF), (0, 0))  # so every sample is covered by full windows (the edges' window sum is ~0)
    a, b = np.pad(a, pad), np.pad(b, pad)
    for c in range(a.shape[1]):
        A, w = stft(a[:, c])
        Bm, _ = stft(b[:, c])
        mag = np.maximum(np.abs(A) - np.abs(Bm), 0)
        out[:, c] = istft(mag * np.exp(1j * np.angle(A)), len(a), w)[NF: -NF]
    return out


def db(x, ref):
    return 10 * np.log10(np.sum(x ** 2) / np.sum(ref ** 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=12.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import soundfile as sf
    import torch

    from pianonn import measures as M
    from pianonn.render import load_variant

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    lab, model, _ = load_variant(args.model, device=dev)
    model.strike_on = False
    with open(args.manifest) as f:
        man = json.load(f)
    ev = [{"piece": e["piece"], "onset": float(e["start_s"])} for e in man["excerpts"]]
    clips = M.render_clips(args.data, ev, [(lab, model, False)], model.cfg, dev, pre=0.0, post=args.seconds, batch=2)
    sr = model.cfg.sample_rate
    gap = np.zeros((sr // 2, 2))
    L = [f"# The physics' error, by ear: {len(ev)} excerpts of {args.seconds:g} s", "",
         f"Model `{args.model}` (no residual, no per-strike variation), scaled to the recording's energy per excerpt. "
         f"`<i>_ab.wav`: recording, render, rec_excess, render_excess (0.5 s between). Levels re the recording:", "",
         "| excerpt | piece, start | render (before scaling) | rec_excess | render_excess | waveform_diff |", "|---|---|---|---|---|---|"]
    for i, e in enumerate(man["excerpts"]):
        rec, ren = clips["recording"][i], clips[lab][i]
        g = np.sqrt(np.sum(rec ** 2) / np.sum(ren ** 2))
        ren_s = ren * g
        rx, mx, wd = excess(rec, ren_s), excess(ren_s, rec), rec - ren_s
        files = {"recording": rec, "render": ren_s, "rec_excess": rx, "render_excess": mx, "waveform_diff": wd}
        for k, v in files.items():
            sf.write(os.path.join(args.out, f"{i}_{k}.wav"), v.astype(np.float32), sr, subtype="FLOAT")
        sf.write(os.path.join(args.out, f"{i}_ab.wav"),
                 np.concatenate([rec, gap, ren_s, gap, rx, gap, mx]).astype(np.float32), sr, subtype="FLOAT")
        L.append(f"| {i} | `{e['piece']}` at {e['start_s']:.1f} s | {-20 * np.log10(g):+.1f} dB | {db(rx, rec):+.1f} dB | "
                 f"{db(mx, rec):+.1f} dB | {db(wd, rec):+.1f} dB |")
        print(L[-1], flush=True)
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

"""Per strike (key, velocity): the spread of Pianoteq's three takes in ERB-band dB per 2.5 ms frame, the scale of the
vocoder's take-normalised loss (pianonn/vocoder.py aud_*; docs/pianoteq.md 14). Writes sigma.npy [strikes, 2, bands,
frames] (dB / 20, float16, smoothed over 5 frames) and sigma_index.json ((key, vel) -> row) into the cache.

    python scripts/vocoder_sigma.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianonn.analysis import band_power  # noqa: E402

c = "data/pianoteq/vocoder_cache"
meta = json.load(open(os.path.join(c, "meta.json")))
rows = meta["rows"]
T = np.load(os.path.join(c, "take.npy"), mmap_mode="r")
V1 = np.load(os.path.join(c, "v1.npy"), mmap_mode="r")
strikes = sorted({(r["key"], r["vel"]) for r in rows})
by = {}
for r in rows:
    by.setdefault((r["key"], r["vel"]), []).append(r["i"])
nf = T.shape[-1] // 60
out = np.lib.format.open_memmap(os.path.join(c, "sigma.npy"), "w+", np.float16, (len(strikes), 2, 36, nf))
with torch.no_grad():
    for s, kv in enumerate(strikes):
        ii = sorted(by[kv])
        g = 1 / np.sqrt((np.asarray(V1[ii[0]]).reshape(2, -1, 60) ** 2).mean((0, 2))).max()
        x = torch.tensor(np.stack([np.asarray(T[i]) for i in ii]) * g).float().cuda()
        L = 10 * torch.log10(band_power(x) + 1e-7) / 20  # [3, 2, nb, nf], floor -70 dB re the reference
        S = L.std(0, unbiased=True)
        S = torch.nn.functional.avg_pool1d(S.reshape(-1, 1, nf), 5, 1, 2, count_include_pad=False).reshape(S.shape)
        out[s] = S.cpu().numpy()
out.flush()
json.dump({f"{k}:{v}": s for s, (k, v) in enumerate(strikes)}, open(os.path.join(c, "sigma_index.json"), "w"))
print("done", len(strikes))

"""What a Wave2Midi2Wave-class teacher would cost to train on this GPU (docs/likelihood.md 16, 2026-11-30).

Wave2Midi2Wave (arXiv 1810.12247, sec. 6): a WaveNet of 6 stacks x 10 dilated layers (dilations 1..512), a 2 x 6 context
stack on an onset piano roll at 250 Hz, 16-bit mixture-of-logistics output, 1M training steps. Not reported: channel
widths, batch, sample rate, hardware. So this times a grid of widths, each with the batch that runs fastest within the
scripts' 0.6 memory share, as one full training step: forward, backward, Adam, bf16 autocast. Teacher-forced forward
alone is timed too, which is what scoring a student's samples would cost in distillation.

Per layer: a kernel-2 dilated conv C -> 2C, plus the conditioning (128 channels at sample rate, standing in for the
context stack's upsampled output) by a 1x1 conv to 2C; a gated tanh x sigmoid; 1x1 residual C -> C and skip C -> S.
Output: relu, 1x1 S -> S, relu, 1x1 S -> 30 (10 logistics); the discretized-logistic NLL on 16 bits. The context stack
itself runs at 250 Hz and is left out (negligible next to the audio stack). Crops: ``--out`` output samples per row,
plus the receptive field (stacks x 1023 samples) of input; "useful" samples/s counts only the outputs.

A cuDNN GRU of the same mono task is timed for comparison (hidden N, 256-way softmax head, fp16; batch 96 x 3600 steps,
T3's shape; cuDNN has no bf16 GRU).

    python scripts/teacher_throughput.py --log runs/likelihood/teacher_throughput/log.jsonl
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Layer(nn.Module):
    def __init__(self, C, S, d, cond):
        super().__init__()
        self.d = d
        self.conv = nn.Conv1d(C, 2 * C, 2, dilation=d)
        self.cond = nn.Conv1d(cond, 2 * C, 1)
        self.res = nn.Conv1d(C, C, 1)
        self.skip = nn.Conv1d(C, S, 1)

    def forward(self, x, c):
        h = self.conv(x) + self.cond(c[..., self.d:])
        a, b = h.chunk(2, 1)
        z = torch.tanh(a) * torch.sigmoid(b)
        return x[..., self.d:] + self.res(z), c[..., self.d:], self.skip(z)


class WaveNet(nn.Module):
    def __init__(self, C, S, stacks, layers=10, cond=128, mix=10):
        super().__init__()
        self.inp = nn.Conv1d(1, C, 1)
        self.layers = nn.ModuleList([Layer(C, S, 2 ** i, cond) for _ in range(stacks) for i in range(layers)])
        self.out1 = nn.Conv1d(S, S, 1)
        self.out2 = nn.Conv1d(S, 3 * mix, 1)
        self.rf = stacks * (2 ** layers - 1)

    def forward(self, x, c, n_out):
        h = self.inp(x)
        s = 0
        for layer in self.layers:
            h, c, k = layer(h, c)
            s = s + k[..., -n_out:]
        return self.out2(F.relu(self.out1(F.relu(s))))


def dmol_nll(p, y, nbins=65536):
    """Discretized mixture of logistics (PixelCNN++), y in [-1, 1] on nbins levels; mean nats."""
    lp, mu, ls = p.float().chunk(3, 1)
    ls = ls.clamp(min=-14.0)
    y = y[:, None]
    c = y - mu
    inv = torch.exp(-ls)
    half = 1.0 / (nbins - 1)
    plus, minus = inv * (c + half), inv * (c - half)
    delta = torch.sigmoid(plus) - torch.sigmoid(minus)
    mid = inv * c
    inner = torch.where(delta > 1e-5, torch.log(delta.clamp(min=1e-12)),
                        mid - ls - 2 * F.softplus(mid) - math.log((nbins - 1) / 2))
    lpx = torch.where(y < -0.999, plus - F.softplus(plus), torch.where(y > 0.999, -F.softplus(minus), inner))
    return -torch.logsumexp(lpx + F.log_softmax(lp, 1), 1).mean()


def time_steps(fn, n=6, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n


def bench_wavenet(C, S, stacks, n_out, batches, dev="cuda"):
    m = WaveNet(C, S, stacks).to(dev)
    opt = torch.optim.Adam(m.parameters(), 2e-4)
    n_in = n_out + m.rf
    params = sum(p.numel() for p in m.parameters())
    best = None
    rows = []
    for B in batches:
        x = torch.rand(B, 1, n_in, device=dev) * 2 - 1
        c = torch.randn(B, 128, n_in, device=dev)
        y = torch.rand(B, n_out, device=dev) * 2 - 1

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = m(x, c, n_out)
            loss = dmol_nll(p, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        try:
            torch.cuda.reset_peak_memory_stats()
            dt = time_steps(step)
            r = {"B": B, "s_per_step": dt, "useful_Msps": B * n_out / dt / 1e6,
                 "mem_GB": torch.cuda.max_memory_allocated() / 1e9}
        except torch.OutOfMemoryError:
            r = {"B": B, "oom": True}
        rows.append(r)
        opt.zero_grad(set_to_none=True)
        del x, c, y
        torch.cuda.empty_cache()
        if r.get("oom"):
            break
        if best is None or r["useful_Msps"] > best["useful_Msps"]:
            best = r
    fwd = None
    if best is not None:
        B = best["B"]
        x = torch.rand(B, 1, n_in, device=dev) * 2 - 1
        c = torch.randn(B, 128, n_in, device=dev)

        @torch.no_grad()
        def fstep():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                m(x, c, n_out)

        fwd = B * n_out / time_steps(fstep) / 1e6
        del x, c
    del m, opt
    torch.cuda.empty_cache()
    return {"kind": "wavenet", "C": C, "S": S, "layers": stacks * 10, "rf": stacks * 1023, "n_out": n_out,
            "params_M": params / 1e6, "rows": rows, "best": best, "fwd_Msps": fwd,
            "mac_per_sample_M": stacks * 10 * (2 * C * 2 * C + 128 * 2 * C + C * C + C * S) / 1e6 + (S * S + S * 30) / 1e6}


def bench_gru(N, B=96, T=3600, dev="cuda"):
    gru = nn.GRU(256, N, batch_first=True).to(dev)
    head = nn.Linear(N, 256).to(dev)
    emb = nn.Embedding(256, 256).to(dev)
    ps = list(gru.parameters()) + list(head.parameters()) + list(emb.parameters())
    opt = torch.optim.Adam(ps, 1e-3)
    scaler = torch.amp.GradScaler("cuda")
    idx = torch.randint(0, 256, (B, T), device=dev)
    tgt = torch.randint(0, 256, (B, T), device=dev)

    def step():
        with torch.autocast("cuda", dtype=torch.float16):
            h, _ = gru(emb(idx))
            lg = head(h)
        loss = F.cross_entropy(lg.float().reshape(-1, 256), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    try:
        torch.cuda.reset_peak_memory_stats()
        dt = time_steps(step, n=4, warm=2)
        r = {"kind": "gru", "N": N, "B": B, "T": T, "s_per_step": dt, "useful_Msps": B * T / dt / 1e6,
             "mem_GB": torch.cuda.max_memory_allocated() / 1e9, "params_M": sum(p.numel() for p in ps) / 1e6}
    except torch.OutOfMemoryError:
        r = {"kind": "gru", "N": N, "B": B, "T": T, "oom": True}
    del gru, head, emb, opt, idx, tgt
    torch.cuda.empty_cache()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", type=int, default=7680, help="output samples per row (Parallel WaveNet's teacher: 7680)")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    log = open(args.log, "a")
    meta = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cudnn": torch.backends.cudnn.version(),
            "time": time.strftime("%Y-%m-%d %H:%M")}
    log.write(json.dumps({"meta": meta}) + "\n")
    batches = [1, 2, 4, 8, 16, 32, 64]
    for stacks, C, S in [(6, 64, 256), (6, 128, 256), (6, 256, 256), (6, 512, 512), (3, 256, 256), (3, 512, 512)]:
        r = bench_wavenet(C, S, stacks, args.out, batches)
        log.write(json.dumps(r) + "\n")
        log.flush()
        b = r["best"]
        print(f"wavenet L{r['layers']} C{C} S{S}: {r['params_M']:.1f} M params, {r['mac_per_sample_M']:.1f} M MAC/sample; "
              + (f"best B{b['B']}: {b['useful_Msps']:.3f} M useful samples/s ({b['mem_GB']:.1f} GB), forward only "
                 f"{r['fwd_Msps']:.3f}" if b else "OOM at B1"), flush=True)
    for N in (512, 1024, 1536, 2048):
        r = bench_gru(N)
        log.write(json.dumps(r) + "\n")
        log.flush()
        print(f"gru N{N}: " + ("OOM" if r.get("oom") else f"{r['useful_Msps']:.3f} M samples/s ({r['mem_GB']:.1f} GB, "
                                                          f"{r['s_per_step']:.2f} s/step)"), flush=True)


if __name__ == "__main__":
    main()

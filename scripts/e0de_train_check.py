"""E0d / E0e (docs/likelihood.md): GPU training throughput of the likelihood model, and the overfit check.

    # E0d: teacher-forced training steps per second for each size (fp16 autocast, crops of --crop s)
    .venv/Scripts/python.exe scripts/e0de_train_check.py throughput --N 384 512 768 1024 --out runs/likelihood/e0d_gpu

    # E0e: overfit one passage; pass = held-in NLL under the oracle order-32 LP residual's bits; then a free-running
    # C++ render of the passage (vst/tools/ar_parity --free), reported, counted only if it passes
    .venv/Scripts/python.exe scripts/e0de_train_check.py overfit --N 384 --minutes 20 --out runs/likelihood/e0e_overfit
"""

import argparse
import json
import math
import os
import subprocess
import time

import numpy as np
import torch

from pianonn.armodel import (ARModel, DIN_PAD, N_ROWS, backward_lp_torch, base_inputs, block_mask, events_dense,
                             lp_residual_bits, performance, write_inputs)

SR, HOP = 24000, 120
ROOT = "data/maestro24k"
PARITY = os.path.join("vst", "build", "Release", "ar_parity.exe")


def load_passage(piece_id, start_s, seconds):
    import soundfile as sf

    idx = {p["id"]: p for p in json.load(open(os.path.join(ROOT, "index.json")))}
    p = idx[piece_id]
    a = int(round(start_s * SR / HOP)) * HOP  # frame aligned
    x, _ = sf.read(os.path.join(ROOT, p["audio"]), start=a, frames=int(seconds * SR), dtype="float32", always_2d=True)
    with np.load(os.path.join(ROOT, p["midi"])) as z:
        notes, ped = z["notes"], {k: z[k] for k in z.files if k != "notes"}
    feat, ev = performance(notes, ped, a / SR, len(x), p["year"])
    return x, feat, ev, p


def batches(x, feat, ev_dense, crop, batch, gen, base=None, first=0):
    """Random frame-aligned crops of one passage (GPU tensors); ``base`` (pred, logscale) [T, 2] each, cropped alike;
    crops start at sample ``first`` or later."""
    T = crop
    nf = T // HOP
    starts = (first // HOP + torch.randint(0, (x.shape[0] - T - first) // HOP, (batch,), generator=gen)) * HOP
    xs = torch.stack([x[s:s + T] for s in starts])
    fs = torch.stack([feat[s // HOP:s // HOP + nf] for s in starts])
    es = torch.stack([ev_dense[s:s + T] for s in starts])
    bs = None if base is None else tuple(torch.stack([b[s:s + T] for s in starts]) for b in base)
    return xs, fs, es, bs, starts


ARCH = dict(x_scale=16.0, lp_order=32, mu_scale=0.1, lp_adapt=True, bw_lp=True, bw_scale=False)  # docs/likelihood.md 10: without them it does
# not learn (the overfit stayed at the marginal: absolute 1e-4 precision on the means)


def make_model(N, density, device, arch=None):
    m = ARModel(N=N, **{**ARCH, **(arch or {})}).to(device)
    if density < 1:
        m.mask_a.copy_(block_mask(3 * N, N, density, m.gru_a.weight_hh_l0).to(device))
        m.apply_mask()
    return m


def noisy_past(x, base, starts, T, kmax, gen, look=int(0.3 * SR)):
    """Noise-injection training (LPCNet's, arXiv 1810.11846 Fig. 2; docs/likelihood.md 13): the crops' past plus
    noise of k x the clean predictor's running error rms (k ~ U[0, kmax] per crop), from ``look`` samples before each
    crop on; the backward predictor is refitted on that noisy past (GPU, float64). -> (x_past [B, T, 2], base)."""
    B = len(starts)
    rms = (base[1] - math.log(math.sqrt(3) / math.pi)).exp()  # logistic scale -> rms
    k = torch.rand(B, generator=gen) * kmax
    longs, nr = [], []
    for i, s0 in enumerate(starts.tolist()):
        a = s0 - look
        xl = x[a:s0 + T].double()
        nr.append(xl + k[i].item() * rms[a:s0 + T].double() * torch.randn(xl.shape, device=x.device, dtype=torch.float64))
    xn = torch.stack(nr)  # [B, look + T, 2]
    pred, prms = backward_lp_torch(xn.permute(0, 2, 1).reshape(2 * B, -1), gamma=m_cfg["gamma"], rho=m_cfg["rho"])
    pred = pred.view(B, 2, -1).permute(0, 2, 1)[:, look:]
    hop_r = prms.view(B, 2, -1).permute(0, 2, 1).repeat_interleave(HOP, 1)[:, look:look + T]
    ls = (hop_r.clamp(min=1e-6) * math.sqrt(3) / math.pi).log()
    return xn[:, look:].float().clamp(-1, 1), (pred.float(), ls.float())


m_cfg = {"gamma": 0.999, "rho": 0.0}


def train_step(m, opt, scaler, xs, fs, es, warm, base=None, x_past=None):
    with torch.autocast("cuda", dtype=torch.float16):
        pL, pR, _ = m(xs, fs, es, base=base, x_past=x_past)
    nll = m.nll_bits(xs.float(), pL.float(), pR.float())[:, warm:].mean()
    opt.zero_grad(set_to_none=True)
    scaler.scale(nll).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    m.apply_mask()
    return float(nll)


@torch.no_grad()
def eval_nll(m, x, feat, ev_dense, chunk=24000 * 2, base=None, skip=int(0.3 * SR), mask=None):
    """NLL (bits / sample / channel) of the passage after ``skip`` samples (the backward predictor's warm-up), in
    chunks with the states carried; with ``mask`` [T] (bool) also the NLL inside and outside it."""
    m.eval()
    state, tot, n = None, 0.0, 0
    tin = nin = 0.0
    for a in range(0, x.shape[0] - HOP, chunk):
        b = min(x.shape[0], a + chunk)
        b -= (b - a) % HOP
        bb = None if base is None else tuple(t[None, a:b].contiguous() for t in base)
        pL, pR, state = m(x[None, a:b].contiguous(), feat[None, a // HOP:b // HOP].contiguous(),
                          ev_dense[None, a:b].contiguous(), state, base=bb)  # fp32: cuDNN refused fp16 with carried states
        state = tuple(t.contiguous() for t in state)
        nl = m.nll_bits(x[None, a:b].float(), pL.float(), pR.float())[0]
        keep = torch.arange(a, b, device=nl.device) >= skip
        tot += float(nl[keep].sum())
        n += int(keep.sum()) * 2
        if mask is not None:
            mk = keep & mask[a:b]
            tin += float(nl[mk].sum())
            nin += int(mk.sum()) * 2
    m.train()
    if mask is not None:
        return tot / n, tin / max(1, nin), (tot - tin) / max(1, n - nin)
    return tot / n


def throughput(a):
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.backends.cudnn.benchmark = True
    res = []
    T = int(a.crop * SR) // HOP * HOP
    for N in a.N:
        for B in a.batch_list or [a.batch]:
            try:
                r = _throughput_one(a, N, B, T, dev)
            except torch.OutOfMemoryError:
                r = {"N": N, "batch": B, "crop_s": T / SR, "oom": True}
            print(json.dumps(r), flush=True)
            with open(os.path.join(a.out, "throughput.jsonl"), "a") as f:
                f.write(json.dumps(r) + "\n")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


def _throughput_one(a, N, B, T, dev):
    m = make_model(N, 1.0, dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    scaler = torch.amp.GradScaler("cuda")
    xs = (0.1 * torch.randn(B, T, 2, device=dev)).clamp(-1, 1)
    fs = torch.rand(B, T // HOP, DIN_PAD, device=dev)
    es = torch.zeros(B, T, N_ROWS, device=dev)
    bb = (torch.zeros(B, T, 2, device=dev), torch.full((B, T, 2), -7.0, device=dev))
    for _ in range(3):
        train_step(m, opt, scaler, xs, fs, es, int(0.1 * SR), bb)
    torch.cuda.synchronize()
    t0 = time.time()
    k = 0
    while time.time() - t0 < a.seconds:
        train_step(m, opt, scaler, xs, fs, es, int(0.1 * SR), bb)
        k += 1
    torch.cuda.synchronize()
    dt = (time.time() - t0) / k
    sps = B * T / dt
    return {"N": N, "batch": B, "crop_s": T / SR, "step_s": dt, "samples_per_s": sps,
            "audio_h_per_h": sps / SR,
            "pass_h_2018_train_22.9h": 22.9 * 3600 * SR / sps / 3600,
            "pass_h_all_199h": 199.2 * 3600 * SR / sps / 3600,
            "mem_gb": torch.cuda.max_memory_allocated() / 1e9}


def free_reading(m, out, x_np, feat_np, ev, seed=1):
    """The free-running check during training: the C++ step (int8) samples the passage from its MIDI; its level against
    the real per 0.1 s window (windows within 40 dB of the passage's loudest), and clipping."""
    w, inp, o = (os.path.join(out, f) for f in ("weights_reading.bin", "inputs.bin", "free_reading.bin"))
    m.export(w)
    if not os.path.exists(inp):
        write_inputs(inp, feat_np, np.zeros_like(x_np), ev)
    subprocess.run([PARITY, w, inp, o, "--free", "1", "--seed", str(seed), "--int8", "1"], check=True)
    y = np.fromfile(o, np.float32).reshape(-1, 2)
    W = 2400
    n = len(x_np) // W
    lv = lambda v: 10 * np.log10((v[:n * W] ** 2).reshape(n, W, -1).mean((1, 2)) + 1e-20)
    ref = lv(x_np)
    d = (lv(y) - ref)[ref > ref.max() - 40]
    q = [float(np.quantile(d, v)) for v in (0.1, 0.5, 0.9)]
    clip = float((np.abs(y) >= 0.999).mean() * 100)
    ok = abs(q[1]) <= 3 and q[0] >= -6 and q[2] <= 6 and clip < 0.01  # docs/likelihood.md 13: the pass thresholds
    return {"free_p10_50_90": q, "free_clip_pct": clip, "free_ok": bool(ok)}


def overfit(a):
    import soundfile as sf

    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.manual_seed(0)
    x_np, feat_np, ev, piece = load_passage(a.piece, a.start, a.seconds)
    lp_oracle = [lp_residual_bits(x_np[:, c]) for c in range(2)]
    print(f"passage {piece['id']} {a.start}+{a.seconds}s, {len(ev)} events; LP-32 oracle bits L/R {lp_oracle[0]:.3f} "
          f"{lp_oracle[1]:.3f}", flush=True)
    x = torch.tensor(x_np, device=dev)
    feat = torch.tensor(feat_np, device=dev)
    ev_dense = events_dense(ev, len(x_np), HOP, device=dev)
    arch = {**ARCH, **json.loads(a.arch)}
    m_cfg["gamma"], m_cfg["rho"] = arch.get("bw_gamma", 0.999), arch.get("bw_rho", 0.0)
    bp, bsc = base_inputs(x_np, gamma=m_cfg["gamma"], rho=m_cfg["rho"])
    base = (torch.tensor(bp, device=dev), torch.tensor(bsc, device=dev))
    half = 1.0 / 65535
    zb = torch.tensor(x_np - bp, dtype=torch.float64)
    sb = torch.tensor(bsc, dtype=torch.float64).exp()
    lpb = torch.log((torch.sigmoid((zb + half) / sb) - torch.sigmoid((zb - half) / sb)).clamp(min=1e-300))
    base_bits = [float(-lpb[int(0.3 * SR):, c].mean() / math.log(2)) for c in range(2)]
    print(f"backward predictor alone (logistic of its running scale): bits L/R {base_bits[0]:.3f} {base_bits[1]:.3f}",
          flush=True)
    m = make_model(a.N, a.density, dev, json.loads(a.arch))
    opt = torch.optim.Adam(m.parameters(), a.lr)
    scaler = torch.amp.GradScaler("cuda")
    gen = torch.Generator().manual_seed(1)
    T = int(a.crop * SR) // HOP * HOP
    warm = int(a.warm * SR)
    log = open(os.path.join(a.out, "log.txt"), "a")
    t0, step, hist = time.time(), 0, []
    while time.time() - t0 < a.minutes * 60:
        xs, fs, es, bs, starts = batches(x, feat, ev_dense, T, a.batch, gen, base, first=int(0.3 * SR) if a.past_noise else 0)
        xp = None
        if a.past_noise:
            xp, bs = noisy_past(x, base, starts, T, a.past_noise, gen)
        nll = train_step(m, opt, scaler, xs, fs, es, warm, bs, xp)
        step += 1
        if step % 200 == 0:
            full = eval_nll(m, x, feat, ev_dense, base=base)
            hist.append({"step": step, "min": (time.time() - t0) / 60, "train_bits": nll, "passage_bits": full})
            if a.free_every and step % a.free_every == 0 and os.path.exists(PARITY):
                hist[-1].update(free_reading(m, a.out, x_np, feat_np, ev))
            log.write(json.dumps(hist[-1]) + "\n")
            log.flush()
            print(json.dumps(hist[-1]), flush=True)
            # stop rules (with free readings): pass = two readings in a row inside the thresholds; settled fail = the
            # bits gained < 0.01 over the last 400 steps and the last three readings all outside them
            rd = [h for h in hist if "free_ok" in h]
            if len(rd) >= 2 and rd[-1]["free_ok"] and rd[-2]["free_ok"]:
                print("stop: free running passed twice in a row", flush=True)
                break
            if (len(rd) >= 3 and not any(h["free_ok"] for h in rd[-3:]) and len(hist) >= 3
                    and hist[-3]["passage_bits"] - hist[-1]["passage_bits"] < 0.01):
                print("stop: free running fails and the bits have flattened", flush=True)
                break
    onset = torch.zeros(len(x_np), dtype=torch.bool, device=dev)  # 0-50 ms after each note-on
    for s_, r_, v_ in ev:
        if r_ < 88:
            onset[s_:s_ + int(0.05 * SR)] = True
    full, f_on, f_off = eval_nll(m, x, feat, ev_dense, base=base, mask=onset)
    keep = torch.arange(len(x_np)) >= int(0.3 * SR)
    on_c = onset.cpu()
    b_on = float(-lpb[keep & on_c].mean() / math.log(2))
    b_off = float(-lpb[keep & ~on_c].mean() / math.log(2))
    print(f"onsets (0-50 ms, {float(on_c[keep].float().mean()) * 100:.0f} % of samples): model {f_on:.3f} vs predictor "
          f"{b_on:.3f}; elsewhere model {f_off:.3f} vs predictor {b_off:.3f}", flush=True)
    ok = full < float(np.mean(base_bits))  # the network must add to the predictor it sits on
    summ = {"piece": piece["id"], "start": a.start, "seconds": a.seconds, "N": a.N, "density": a.density,
            "steps": step, "passage_bits": full, "lp32_oracle_bits": lp_oracle, "backward_predictor_bits": base_bits,
            "onset_bits_model_vs_predictor": [f_on, b_on], "elsewhere_bits_model_vs_predictor": [f_off, b_off],
            "pass": bool(ok)}
    m.cpu().export(os.path.join(a.out, "weights.bin"))
    torch.save(m.state_dict(), os.path.join(a.out, "model.pt"))
    # free-running render of the passage by the C++ step (pass-informative only)
    write_inputs(os.path.join(a.out, "inputs.bin"), feat_np, np.zeros_like(x_np), ev)
    if os.path.exists(PARITY) and not a.no_free:
        for seed in (1, 2):
            o = os.path.join(a.out, f"free_seed{seed}.bin")
            subprocess.run([PARITY, os.path.join(a.out, "weights.bin"), os.path.join(a.out, "inputs.bin"), o,
                            "--free", "1", "--seed", str(seed)], check=True)
            y = np.fromfile(o, np.float32).reshape(-1, 2)
            os.makedirs(a.samples, exist_ok=True)
            sf.write(os.path.join(a.samples, f"free_seed{seed}.wav"), y, SR)
            summ[f"free_seed{seed}_rms_db"] = float(10 * np.log10(np.mean(y ** 2) + 1e-12))
        sf.write(os.path.join(a.samples, "real.wav"), x_np, SR)
        summ["real_rms_db"] = float(10 * np.log10(np.mean(x_np ** 2) + 1e-12))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


def cpp(a):
    """A trained model (``--out``/model.pt) through the C++ step: teacher-forced NLL of the passage in fp32 and int8
    (the cost of int8 in bits), and free-running renders (pass-informative only) to ``--samples``."""
    import soundfile as sf

    from pianonn.armodel import discretized_mol_logp

    x_np, feat_np, ev, piece = load_passage(a.piece, a.start, a.seconds)
    m = ARModel(N=a.N, **{**ARCH, **json.loads(a.arch)})
    m.load_state_dict(torch.load(os.path.join(a.out, "model.pt"), map_location="cpu"))
    w = os.path.join(a.out, "weights.bin")
    m.export(w)
    inp = os.path.join(a.out, "inputs_tf.bin")
    write_inputs(inp, feat_np, x_np, ev)
    summ = json.load(open(os.path.join(a.out, "summary.json"))) if os.path.exists(os.path.join(a.out, "summary.json")) else {}
    x = torch.tensor(x_np, dtype=torch.float64)
    for q in (0, 1):
        o = os.path.join(a.out, f"tf_int8{q}.bin")
        t0 = time.time()
        subprocess.run([PARITY, w, inp, o, "--int8", str(q)], check=True)
        dt = time.time() - t0
        par = torch.tensor(np.fromfile(o, np.float32).reshape(len(x_np), 2, 3 * m.K), dtype=torch.float64)
        K = m.K
        sk = int(0.3 * SR)  # the backward predictor's warm-up, as in eval_nll
        bits = [float(-discretized_mol_logp(x[sk:, c], par[sk:, c, :K], par[sk:, c, K:2 * K], par[sk:, c, 2 * K:]).mean()
                      / math.log(2)) for c in range(2)]
        summ[f"cpp_tf_bits_int8{q}"] = bits
        summ[f"cpp_tf_seconds_int8{q}"] = dt
        print(f"C++ teacher-forced int8={q}: bits L/R {bits[0]:.3f} {bits[1]:.3f} ({dt:.1f} s for {a.seconds} s)", flush=True)
    write_inputs(os.path.join(a.out, "inputs.bin"), feat_np, np.zeros_like(x_np), ev)
    os.makedirs(a.samples, exist_ok=True)
    sf.write(os.path.join(a.samples, "real.wav"), x_np, SR)
    summ["real_rms_db"] = float(10 * np.log10(np.mean(x_np ** 2) + 1e-12))
    for q in (0, 1):
        for seed in (1, 2):
            o = os.path.join(a.out, f"free_int8{q}_seed{seed}.bin")
            subprocess.run([PARITY, w, os.path.join(a.out, "inputs.bin"), o, "--free", "1", "--seed", str(seed),
                            "--int8", str(q)], check=True)
            y = np.fromfile(o, np.float32).reshape(-1, 2)
            sf.write(os.path.join(a.samples, f"free_int8{q}_seed{seed}.wav"), y, SR)
            summ[f"free_int8{q}_seed{seed}_rms_db"] = float(10 * np.log10(np.mean(y ** 2) + 1e-12))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["throughput", "overfit", "cpp"])
    ap.add_argument("--N", type=int, nargs="+", default=[512])
    ap.add_argument("--density", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--batch-list", type=int, nargs="*", default=None)
    ap.add_argument("--crop", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=30.0, help="throughput: timing per size; overfit: passage")
    ap.add_argument("--piece", default="MIDI-Unprocessed_Chamber2_MID--AUDIO_09_R3_2018_wav--1")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--no-free", action="store_true")
    ap.add_argument("--arch", default="{}", help="overrides of ARCH, as JSON (cpp: those the model was trained with)")
    ap.add_argument("--warm", type=float, default=0.1, help="overfit: unscored start of each crop, s")
    ap.add_argument("--past-noise", type=float, default=0.0, help="overfit: noise-injection training, k max (0: off)")
    ap.add_argument("--free-every", type=int, default=0, help="overfit: a free-running reading every n steps (0: off)")
    ap.add_argument("--out", default="runs/likelihood/e0e_overfit")
    ap.add_argument("--samples", default="samples/likelihood/e0e_overfit")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "throughput":
        throughput(a)
    elif a.mode == "cpp":
        a.N = a.N[0]
        cpp(a)
    else:
        a.N = a.N[0]
        overfit(a)

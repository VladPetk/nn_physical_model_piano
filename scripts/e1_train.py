"""E1 (docs/likelihood.md 14): the likelihood model of the budget size, trained on all MAESTRO years by teacher-forced
likelihood with noise injection, checked by held-out likelihood and free-running renders through the C++ step.

    .venv/Scripts/python.exe scripts/e1_train.py --hours 10 --out runs/likelihood/e1

- data: the train split of every year in data/maestro24k (the validation split held out), random 0.5 s crops
  (frame aligned) weighted by piece duration, each with 0.3 s of audio before it for the backward predictor's warm-up;
  the GRUs start every crop from a zero state, and all of it is scored (a plugin starts from zero);
- note-ons retimed by the first-rise law minus the margin M = 2 ms (docs/likelihood.md 8; per-year laws if given);
- noise injection (docs/likelihood.md 13): the past feeding the predictor and the network is the crop plus noise of k
  x the clean predictor's running error rms, k ~ U[0, kmax] per crop; the target is the clean audio;
- GRU_A's recurrent matrix pruned to 8x4 blocks: dense, then the density falls (cubic) to its final value;
- every --eval-min: the held-out NLL of fixed validation crops (clean, teacher forced; all / 0-50 ms after note-ons,
  and the predictor alone on the same samples), a checkpoint, and every --free-min free-running C++ renders of fixed
  validation excerpts with their level against the real (0.1 s windows) and clipping.

The crops' predictor runs in the data workers (numpy, the reference ``backward_lp``), so the GPU does only the network.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pianonn.armodel import (ARModel, N_ROWS, backward_lp_batch, block_mask, performance,  # noqa: E402
                             write_inputs)

SR, HOP = 24000, 120
ROOT = "data/maestro24k"
PARITY = os.path.abspath(os.path.join("vst", "build", "Release", "ar_parity.exe"))
LAW_2018 = (1.618, -0.08375, -0.04773)  # ms: first rise = a + b (pitch - 60) + c (velocity - 64) (e0b, 2018)
ARCH = dict(x_scale=16.0, lp_order=0, bw_lp=True, bw_scale=False, mu_rel=True, mu_bound=3.0, x_noise=0.0,
            bw_gamma=1.0, bw_rho=0.9999)


def retime(notes, law, margin_ms):
    """Note-ons moved to MIDI + law - margin (s); note-offs kept, but never before the new onset + 1 ms."""
    out = notes.copy()
    p, v = notes[:, 0], notes[:, 3]
    out[:, 1] = notes[:, 1] + (law[0] + law[1] * (p - 60) + law[2] * (v - 64) - margin_ms) / 1e3
    out[:, 2] = np.maximum(notes[:, 2], out[:, 1] + 1e-3)
    return out[np.argsort(out[:, 1], kind="stable")]


def window_notes(notes, t0, t1, keep_s=20.0):
    """The notes that can matter to a window [t0, t1): started before t1 and released after t0 - keep_s, plus every
    key's last strike before t0 (its velocity feature persists, as in a stream)."""
    on, off = notes[:, 1], notes[:, 2]
    m = (on < t1) & (off > t0 - keep_s)
    before = np.flatnonzero(on < t0)
    if len(before):
        keys = notes[before, 0].astype(int)
        last = {}
        for i, k in zip(before, keys):
            last[k] = i
        m[list(last.values())] = True
    return notes[m]


class Pieces:
    def __init__(self, split, law_by_year, margin_ms):
        idx = json.load(open(os.path.join(ROOT, "index.json")))
        self.pieces = [p for p in idx if p["split"] == split]
        self.law_by_year, self.margin = law_by_year, margin_ms
        self._midi = {}

    def midi(self, p):
        if p["id"] not in self._midi:
            with np.load(os.path.join(ROOT, p["midi"])) as z:
                notes, ped = z["notes"], {k: z[k] for k in z.files if k != "notes"}
            law = self.law_by_year.get(str(p["year"]), LAW_2018)
            self._midi[p["id"]] = (retime(notes, law, self.margin), ped)
        return self._midi[p["id"]]

    def crop(self, p, s0, T, look):
        """Audio [s0 - look, s0 + T) (stereo float32), features and events of [s0, s0 + T)."""
        import soundfile as sf
        x, _ = sf.read(os.path.join(ROOT, p["audio"]), start=s0 - look, frames=look + T, dtype="float32",
                       always_2d=True)
        if x.shape[0] < look + T:
            return None
        notes, ped = self.midi(p)
        t0 = s0 / SR
        feat, ev = performance(window_notes(notes, t0, t0 + T / SR), ped, t0, T, p["year"])
        return x[:, :2], feat, ev


def predictor(xl, gamma, rho):
    """Per channel backward_lp of ``xl[n, 2]`` -> pred [n, 2], running error rms per sample [n, 2]."""
    pred, rms = backward_lp_batch(np.ascontiguousarray(xl.T, np.float64), gamma=gamma, rho=rho)
    return pred.T, np.repeat(rms, HOP, 1)[:, :xl.shape[0]].T


def logscale(rms):
    return np.log(np.maximum(rms, 1e-6) * math.sqrt(3) / math.pi).astype(np.float32)


class Crops(IterableDataset):
    def __init__(self, pieces, T, look, kmax, gamma, rho, seed):
        self.P, self.T, self.look, self.kmax, self.gamma, self.rho, self.seed = pieces, T, look, kmax, gamma, rho, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0, int(time.time() * 1e3) % 100000])
        dur = np.array([p["duration"] for p in self.P.pieces])
        prob = dur / dur.sum()
        while True:
            p = self.P.pieces[rng.choice(len(prob), p=prob)]
            n = int(p["duration"] * SR)
            lo, hi = self.look // HOP + 1, (n - self.T) // HOP - 1
            if hi <= lo:
                continue
            s0 = int(rng.integers(lo, hi)) * HOP
            c = self.P.crop(p, s0, self.T, self.look)
            if c is None:
                continue
            xl, feat, ev = c
            _, rms = predictor(xl, self.gamma, self.rho)  # the clean predictor's running error sets the noise level
            k = rng.uniform(0, self.kmax)
            xn = (xl.astype(np.float64) + k * rms * rng.standard_normal(xl.shape)).clip(-1, 1)
            pn, rn = predictor(xn, self.gamma, self.rho)
            L = self.look
            ev = np.array(ev, np.float64).reshape(-1, 3)
            yield (xl[L:], xn[L:].astype(np.float32), pn[L:].astype(np.float32), logscale(rn[L:]), feat, ev)


def collate(batch):
    x, xp, bp, bs, feat, ev = zip(*batch)
    st = lambda a: torch.from_numpy(np.stack(a))
    # events -> sparse entries of the dense [B, T, N_ROWS] input (each value held from its sample to its frame end)
    bi, ti, ri, vi = [], [], [], []
    T = x[0].shape[0]
    for b, e in enumerate(ev):
        for s, r, v in e:
            s = int(s)
            end = min(T, (s // HOP + 1) * HOP)
            ts = np.arange(s, end)
            bi.append(np.full(len(ts), b)), ti.append(ts), ri.append(np.full(len(ts), int(r))), vi.append(np.full(len(ts), v))
    cat = lambda l, dt: torch.from_numpy(np.concatenate(l).astype(dt)) if l else torch.zeros(0, dtype=getattr(torch, dt))
    return (st(x), st(xp), st(bp), st(bs), st(feat), cat(bi, "int64"), cat(ti, "int64"), cat(ri, "int64"),
            cat(vi, "float32"))


def dense_events(B, T, bi, ti, ri, vi, dev):
    E = torch.zeros(B, T, N_ROWS, device=dev)
    if len(bi):
        E.index_put_((bi.to(dev), ti.to(dev), ri.to(dev)), vi.to(dev), accumulate=True)
    return E


def density_at(frac, final, start=0.1, end=0.6):
    """LPCNet's cubic schedule over the fraction of the run: dense until ``start``, ``final`` from ``end``."""
    if frac <= start:
        return 1.0
    u = min(1.0, (frac - start) / (end - start))
    return 1.0 - (1.0 - final) * (1.0 - (1.0 - u) ** 3)


def validation_set(P, n, T, look, gamma, rho, seed=12345):
    """Fixed held-out crops (clean): x, base, features, events, onset mask (0-50 ms after a note-on)."""
    rng = np.random.default_rng(seed)
    dur = np.array([p["duration"] for p in P.pieces])
    out = []
    while len(out) < n:
        p = P.pieces[rng.choice(len(dur), p=dur / dur.sum())]
        s0 = int(rng.integers(look // HOP + 1, (int(p["duration"] * SR) - T) // HOP - 1)) * HOP
        c = P.crop(p, s0, T, look)
        if c is None:
            continue
        xl, feat, ev = c
        pr, rms = predictor(xl, gamma, rho)
        on = np.zeros(T, bool)
        for s, r, v in ev:
            if r < 88:
                on[s:s + int(0.05 * SR)] = True
        out.append((xl[look:], pr[look:].astype(np.float32), logscale(rms[look:]), feat, ev, on, p["id"], s0))
    return out


@torch.no_grad()
def evaluate(m, val, dev, bsz=8):
    """Teacher-forced NLL (bits / sample / channel) on the validation crops: all, onsets; the predictor alone."""
    m.eval()
    half = 1.0 / 65535
    tot = {"model": [0.0, 0.0], "pred": [0.0, 0.0], "model_on": [0.0, 0.0], "pred_on": [0.0, 0.0]}
    for i in range(0, len(val), bsz):
        ch = val[i:i + bsz]
        B, T = len(ch), ch[0][0].shape[0]
        x = torch.tensor(np.stack([c[0] for c in ch]), device=dev)
        bp = torch.tensor(np.stack([c[1] for c in ch]), device=dev)
        bs = torch.tensor(np.stack([c[2] for c in ch]), device=dev)
        feat = torch.tensor(np.stack([c[3] for c in ch]), device=dev)
        E = torch.zeros(B, T, N_ROWS, device=dev)
        for b, c in enumerate(ch):
            for s, r, v in c[4]:
                E[b, s:min(T, (s // HOP + 1) * HOP), r] += v
        on = torch.tensor(np.stack([c[5] for c in ch]), device=dev)
        pL, pR, _ = m(x, feat, E, base=(bp, bs))
        nl = m.nll_bits(x, pL.float(), pR.float())  # [B, T, 2]
        z = (x.double() - bp.double())
        s = bs.double().exp()
        pb = -torch.log2((torch.sigmoid((z + half) / s) - torch.sigmoid((z - half) / s)).clamp(min=1e-300))
        for key, v in (("model", nl), ("pred", pb)):
            tot[key][0] += float(v.sum()); tot[key][1] += v.numel()
            tot[key + "_on"][0] += float(v[on].sum()); tot[key + "_on"][1] += int(on.sum()) * 2
    m.train()
    return {k: v[0] / max(1, v[1]) for k, v in tot.items()}


def free_check(m, out, step, excerpts, int8=1):
    """Free-running C++ renders of the validation excerpts: level vs the real per 0.1 s window, clipping."""
    w = os.path.join(out, "weights_free.bin")
    m.export(w)
    res = []
    W = 2400
    for j, (x, feat, ev) in enumerate(excerpts):
        inp = os.path.join(out, f"free_in{j}.bin")
        if not os.path.exists(inp):
            write_inputs(inp, feat, np.zeros_like(x), ev)
        o = os.path.join(out, f"free_out{j}.bin")
        subprocess.run([PARITY, w, inp, o, "--free", "1", "--seed", "1", "--int8", str(int8)], check=True)
        y = np.fromfile(o, np.float32).reshape(-1, 2)
        n = len(x) // W
        lv = lambda a: 10 * np.log10((a[:n * W] ** 2).reshape(n, W, -1).mean((1, 2)) + 1e-20)
        ref = lv(x)
        loud = ref > ref.max() - 40  # windows within 40 dB of the excerpt's loudest (not the silences)
        d = (lv(y) - ref)[loud]
        res.append({"excerpt": j, "real_db": float(10 * np.log10(np.mean(x ** 2))), "free_db": float(10 * np.log10(np.mean(y ** 2) + 1e-20)),
                    "win_diff_p10_50_90": [float(np.quantile(d, q)) for q in (.1, .5, .9)],
                    "clip_pct": float((np.abs(y) >= 0.999).mean() * 100)})
        np.save(os.path.join(out, f"free_{step}_{j}.npy"), y)
    return res


def main(a):
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    arch = {**ARCH, **json.loads(a.arch)}
    laws = json.load(open(a.laws)) if a.laws else {}
    T, look = int(a.crop * SR) // HOP * HOP, int(0.3 * SR) // HOP * HOP
    train_p = Pieces("train", laws, a.margin)
    val_p = Pieces("validation", laws, a.margin)
    t_v = time.time()
    val = validation_set(val_p, a.val_crops, int(a.val_seconds * SR) // HOP * HOP, look, arch["bw_gamma"], arch["bw_rho"])
    exc = []
    for x, _, _, feat, ev, _, pid, s0 in validation_set(val_p, a.free_excerpts, int(a.free_seconds * SR) // HOP * HOP,
                                                        look, arch["bw_gamma"], arch["bw_rho"], seed=777):
        exc.append((x, feat, ev))
    print(f"validation: {len(val)} crops of {a.val_seconds} s, {len(exc)} free-run excerpts of {a.free_seconds} s "
          f"({time.time() - t_v:.0f} s)", flush=True)
    m = ARModel(N=a.N, **arch).to(dev)
    start_step, t_used = 0, 0.0
    opt = torch.optim.Adam(m.parameters(), a.lr)
    if a.resume:
        ck = torch.load(os.path.join(a.out, "ckpt.pt"), map_location=dev)
        m.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"])
        start_step, t_used = ck["step"], ck["t_used"]
    scaler = torch.amp.GradScaler("cuda")
    dl = DataLoader(Crops(train_p, T, look, a.past_noise, arch["bw_gamma"], arch["bw_rho"], a.seed), batch_size=a.batch,
                    num_workers=a.workers, collate_fn=collate, prefetch_factor=4, persistent_workers=True)
    json.dump({**vars(a), "arch": arch, "laws": laws}, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    total = a.hours * 3600
    t0 = time.time() - t_used
    step, last_eval, last_free = start_step, time.time(), time.time()
    run_nll, run_n, t_data, t_gpu = 0.0, 0, 0.0, 0.0
    dens = 1.0
    ta = time.time()
    for batch in dl:
        tb = time.time()
        t_data += tb - ta
        frac = (time.time() - t0) / total
        if frac >= 1:
            break
        x, xp, bp, bs, feat, bi, ti, ri, vi = batch
        B = x.shape[0]
        x, xp, bp, bs, feat = (t.to(dev, non_blocking=True) for t in (x, xp, bp, bs, feat))
        E = dense_events(B, T, bi, ti, ri, vi, dev)
        lr = a.lr if frac < 0.8 else a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.8) / 0.2)))
        for g in opt.param_groups:
            g["lr"] = lr
        d_new = density_at(frac, a.density)
        if a.density < 1 and step % 200 == 0 and d_new < 1:
            m.mask_a.copy_(block_mask(3 * a.N, a.N, d_new, m.gru_a.weight_hh_l0).to(dev))
            dens = d_new
        with torch.autocast("cuda", dtype=torch.float16):
            pL, pR, _ = m(x, feat, E, base=(bp, bs), x_past=xp)
        nll = m.nll_bits(x.float(), pL.float(), pR.float()).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(nll).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        scaler.step(opt)
        scaler.update()
        m.apply_mask()
        step += 1
        nv = float(nll)
        if math.isfinite(nv):
            run_nll += nv; run_n += 1
        torch.cuda.synchronize()
        ta = time.time()
        t_gpu += ta - tb
        if time.time() - last_eval >= a.eval_min * 60 or frac + 1e-9 >= 1:
            ev_ = evaluate(m, val, dev)
            rec = {"step": step, "hours": (time.time() - t0) / 3600, "train_bits": run_nll / max(1, run_n),
                   "val_bits": ev_["model"], "val_pred_bits": ev_["pred"], "val_onset_bits": ev_["model_on"],
                   "val_onset_pred_bits": ev_["pred_on"], "density": dens, "lr": lr, "grad_norm": gn,
                   "s_per_step_data_wait": t_data / max(1, run_n), "s_per_step_gpu": t_gpu / max(1, run_n)}
            if time.time() - last_free >= a.free_min * 60:
                rec["free"] = free_check(m, a.out, step, exc)
                last_free = time.time()
            log.write(json.dumps(rec) + "\n"), log.flush()
            print(json.dumps(rec), flush=True)
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step, "t_used": time.time() - t0},
                       os.path.join(a.out, "ckpt.pt"))
            run_nll, run_n, t_data, t_gpu = 0.0, 0, 0.0, 0.0
            last_eval = time.time()
            ta = time.time()
    # the end: final mask at the final density, evaluation, free renders, export
    if a.density < 1:
        m.mask_a.copy_(block_mask(3 * a.N, a.N, a.density, m.gru_a.weight_hh_l0).to(dev))
        m.apply_mask()
    ev_ = evaluate(m, val, dev)
    rec = {"step": step, "final": True, "val_bits": ev_["model"], "val_pred_bits": ev_["pred"],
           "val_onset_bits": ev_["model_on"], "val_onset_pred_bits": ev_["pred_on"], "density": a.density}
    rec["free"] = free_check(m, a.out, step, exc)
    log.write(json.dumps(rec) + "\n"), log.flush()
    print(json.dumps(rec), flush=True)
    torch.save(m.state_dict(), os.path.join(a.out, "model.pt"))
    m.export(os.path.join(a.out, "weights.bin"))
    os._exit(0)  # the persistent workers' endless iterators


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--density", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--past-noise", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=2.0, help="M, ms (the owner's choice, docs/likelihood.md 8)")
    ap.add_argument("--laws", default="", help="JSON {year: [a, b, c]} first-rise laws (ms); default the 2018 law")
    ap.add_argument("--arch", default="{}")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--val-crops", type=int, default=64)
    ap.add_argument("--val-seconds", type=float, default=2.0)
    ap.add_argument("--free-excerpts", type=int, default=4)
    ap.add_argument("--free-seconds", type=float, default=10.0)
    ap.add_argument("--eval-min", type=float, default=20.0)
    ap.add_argument("--free-min", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="runs/likelihood/e1")
    main(ap.parse_args())

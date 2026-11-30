"""T2 / T3 (docs/likelihood.md 14): train the LPCNet-style piano vocoder (pianonn/lpcvoc*.py) by teacher-forced
likelihood, with readings during training.

    # T2: pipeline sanity, one 30 s passage
    .venv/Scripts/python.exe scripts/lpcvoc_train.py overfit --minutes 15 --out runs/likelihood/t2_overfit

Each crop (in the data workers): the audio with 480 samples before it -> pre-emphasis, band features, the forward
predictor and excitation scale per frame -> the training closed loop (Laplace noise of k ~ U[0, kmax] index steps on
the excitation inside the loop; target = the clean excitation re the loop's past) -> the network's index inputs.
Readings: the teacher-forced bits of the whole passage (clean loop, no noise) against the marginal entropy of its
target indices, and a free-running render (Python sampler, true band features) with its level per 0.1 s window
against the real.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from pianonn.armodel import N_ROWS, performance  # noqa: E402
from pianonn.lpcvoc import (HOP, ORDER, SR, analyse, closed_loop, deemph, marginal_bits)  # noqa: E402
from pianonn.lpcvoc_model import LPCVoc, free_run  # noqa: E402
from e1_train import Pieces, window_notes  # noqa: E402

PAST = 480  # audio before each crop: the first frames' windows (360) and the loop's initial samples (ORDER)


def prepare(x_long, notes, ped, t0, year, kmax, rng):
    """``x_long[PAST + T, 2]`` -> one training item (see the module docstring)."""
    past, x = x_long[:PAST], x_long[PAST:]
    T = len(x)
    s, fb, a, g, sp = analyse(x, past)
    k = rng.uniform(0, kmax) if kmax > 0 else 0.0
    tgt, used, sidx, pidx, s_hat, _ = closed_loop(s.T, a.transpose(1, 0, 2), g.T, sp[-ORDER:].T,
                                                  noise=np.full(2, k) if k > 0 else None, rng=rng)
    from pianonn.lpcvoc import mulaw_index
    s0 = mulaw_index(sp[-1])  # [2]: the loop's s^_{-1}
    idx = np.zeros((T, 7), np.int64)
    idx[:, 0] = np.concatenate([[s0[0]], sidx[0, :-1]])
    idx[:, 1] = np.concatenate([[s0[1]], sidx[1, :-1]])
    idx[:, 2], idx[:, 3] = pidx[0], pidx[1]
    idx[:, 4] = np.concatenate([[128], used[0, :-1]])
    idx[:, 5] = np.concatenate([[128], used[1, :-1]])
    idx[:, 6] = used[0]
    fm, ev = performance(window_notes(notes, t0, t0 + T / SR), ped, t0, T, year)
    cond = np.concatenate([fb.reshape(len(fb), -1), fm], 1).astype(np.float32)
    return idx, tgt.T.copy(), cond, np.array(ev, np.float64).reshape(-1, 3), (a, g, sp[-ORDER:], s, s_hat.T, used.T)


class PassageCrops(IterableDataset):
    """Random frame-aligned crops of one passage (T2)."""

    def __init__(self, x_full, notes, ped, t_first, year, T, kmax, seed):
        self.x, self.notes, self.ped, self.t_first, self.year = x_full, notes, ped, t_first, year
        self.T, self.kmax, self.seed = T, kmax, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0, int(time.time() * 1e3) % 100000])
        nmax = (len(self.x) - PAST - self.T) // HOP
        while True:
            s0 = PAST + int(rng.integers(0, nmax)) * HOP  # index into x of the crop start
            item = prepare(self.x[s0 - PAST:s0 + self.T], self.notes, self.ped, self.t_first + s0 / SR, self.year,
                           self.kmax, rng)
            yield item[:4]


def sparse_events(evs, T):
    """Events of each crop -> sparse entries (b, t, row, value) of the dense [B, T, N_ROWS] input (each value held
    from its sample to its frame's end)."""
    bi, ti, ri, vi = [], [], [], []
    for b, e in enumerate(evs):
        for s, r, v in e:
            s = int(s)
            ts = np.arange(s, min(T, (s // HOP + 1) * HOP))
            bi.append(np.full(len(ts), b)), ti.append(ts), ri.append(np.full(len(ts), int(r))), vi.append(np.full(len(ts), v))
    cat = lambda l, dt: torch.from_numpy(np.concatenate(l).astype(dt)) if l else torch.zeros(0, dtype=getattr(torch, dt))
    return cat(bi, "int64"), cat(ti, "int64"), cat(ri, "int64"), cat(vi, "float32")


def collate(batch):
    idx, tgt, cond, ev = zip(*batch)
    st = lambda a: torch.from_numpy(np.stack(a))
    return (st(idx), st(tgt), st(cond)) + sparse_events(ev, idx[0].shape[0])


def load_passage(P, piece_id, start, seconds):
    import soundfile as sf
    p = next(q for q in P.pieces if q["id"] == piece_id)
    a = int(round(start * SR / HOP)) * HOP
    x, _ = sf.read(os.path.join("data/maestro24k", p["audio"]), start=a - PAST, frames=PAST + int(seconds * SR) // HOP * HOP,
                   dtype="float64", always_2d=True)
    notes, ped = P.midi(p)
    return x[:, :2], notes, ped, (a - PAST) / SR, p["year"]


@torch.no_grad()
def tf_bits(m, item, dev, chunk=48000):
    """Teacher-forced bits per sample per channel over a prepared passage (clean loop), states carried."""
    idx, tgt, cond, ev = item[:4]
    T = len(idx)
    E = torch.zeros(T, N_ROWS, device=dev)
    for s, r, v in ev:
        s = int(s)
        E[s:min(T, (s // HOP + 1) * HOP), int(r)] += v
    I, Tg, C = (torch.tensor(v, device=dev) for v in (idx, tgt, cond))
    m.eval()
    state, tot, n = None, 0.0, 0
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        lL, lR, state = m(I[None, a:b], C[None, a // HOP:b // HOP], E[None, a:b], state)
        state = tuple(s.contiguous() for s in state)
        bits = m.bits(lL.float(), lR.float(), Tg[None, a:b, 0], Tg[None, a:b, 1])
        tot += float(bits.sum()); n += bits.numel()
    m.train()
    return tot / n


def flatness_db(x, n=2048, hop=1200):
    """Spectral flatness (geometric / arithmetic mean of the power, 50 Hz - 8 kHz) per 50 ms, in dB, of ``x[T, C]``
    summed over channels: about 0 dB for white noise, far below for a spectrum of partials. With the level pinned by
    the features (T2: the excitation scale and the predictor come from them), this is what still tells content."""
    w = np.hanning(n)
    m = x.mean(1) if x.ndim == 2 else x
    fr = np.stack([m[i:i + n] * w for i in range(0, len(m) - n, hop)])
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-20
    k = slice(int(50 * n / SR), int(8000 * n / SR))
    return 10 * np.log10(np.exp(np.log(P[:, k]).mean(1)) / P[:, k].mean(1))


def free_reading(m, item, x_real, seconds, dev, seed=1):
    """Free-running render of the passage's first ``seconds`` from its true band features: level vs the real."""
    idx, tgt, cond, ev, (a, g, s_init, s, s_hat, used) = item
    T = int(seconds * SR) // HOP * HOP
    nf = T // HOP
    E = np.zeros((T, N_ROWS), np.float32)
    for s_, r, v in ev:
        s_ = int(s_)
        if s_ < T:
            E[s_:min(T, (s_ // HOP + 1) * HOP), int(r)] += v
    t0 = time.time()
    y = free_run(m, cond[None, :nf], E[None], a[None, :nf], g[None, :nf], s_init[None], seed=seed)[0]
    y = deemph(y, axis=0)
    xr = x_real[:T]
    W = 2400
    n = T // W
    lv = lambda v: 10 * np.log10((v[:n * W] ** 2).reshape(n, W, -1).mean((1, 2)) + 1e-20)
    ref = lv(xr)
    d = (lv(y) - ref)[ref > ref.max() - 40]
    fr, fy = flatness_db(xr), flatness_db(y)
    return {"free_p10_50_90": [float(np.quantile(d, q)) for q in (0.1, 0.5, 0.9)],
            "free_clip_pct": float((np.abs(y) >= 0.999).mean() * 100), "free_s": time.time() - t0,
            "flatness_real_free_db": [float(np.median(fr)), float(np.median(fy))]}, y


def overfit(a):
    import soundfile as sf
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    laws = json.load(open(a.laws)) if a.laws else {}
    P = Pieces("train" if a.split == "train" else a.split, laws, a.margin)
    x, notes, ped, t_first, year = load_passage(P, a.piece, a.start, a.seconds)
    T = int(a.crop * SR) // HOP * HOP
    # the whole passage, prepared once with a clean loop: the teacher-forced reading and the free run's inputs
    full = prepare(x, notes, ped, t_first + PAST / SR, year, 0.0, np.random.default_rng(0))
    marg = marginal_bits(full[1])
    print(f"passage {a.piece} {a.start}+{a.seconds} s; marginal entropy of the target indices {marg:.3f} bits", flush=True)
    m = LPCVoc(N=a.N, NB=a.NB).to(dev)
    opt = torch.optim.Adam(m.parameters(), a.lr, amsgrad=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda b: 1.0 / (1.0 + 5e-5 * b))  # LPCNet's decay
    scaler = torch.amp.GradScaler("cuda")
    dl = DataLoader(PassageCrops(x, notes, ped, t_first, year, T, a.noise, a.seed), batch_size=a.batch,
                    num_workers=a.workers, collate_fn=collate, prefetch_factor=4, persistent_workers=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    t0, step, hist = time.time(), 0, []
    td = tg = 0.0
    ta = time.time()
    for batch in dl:
        tb = time.time(); td += tb - ta
        if time.time() - t0 > a.minutes * 60:
            break
        idx, tgt, cond, bi, ti, ri, vi = batch
        B = idx.shape[0]
        idx, tgt, cond = idx.to(dev), tgt.to(dev), cond.to(dev)
        E = dense_events(B, T, bi, ti, ri, vi, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lL, lR, _ = m(idx, cond, E)
        loss = m.bits(lL.float(), lR.float(), tgt[..., 0], tgt[..., 1]).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        step += 1
        torch.cuda.synchronize()
        ta = time.time(); tg += ta - tb
        if step % a.eval_every == 0:
            rec = {"step": step, "min": (time.time() - t0) / 60, "train_bits": float(loss),
                   "passage_bits": tf_bits(m, full, dev), "marginal_bits": marg,
                   "s_per_step_gpu": tg / a.eval_every, "s_per_step_data_wait": td / a.eval_every}
            td = tg = 0.0
            if a.free_every and step % a.free_every == 0:
                fr, y = free_reading(m, full, x[PAST:], a.free_seconds, dev)
                rec.update(fr)
                os.makedirs(a.samples, exist_ok=True)
                sf.write(os.path.join(a.samples, f"free_step{step}.wav"), y.astype(np.float32), SR)
            hist.append(rec)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
            torch.save(m.state_dict(), os.path.join(a.out, "model.pt"))
            ta = time.time()
            # stop rules (T2: does it learn): pass = the passage bits 1 bit under the marginal; fail = less than 0.1
            # under it after 1000 steps
            if rec["passage_bits"] < marg - 1.0:
                print("stop: learns (passage bits 1 bit under the marginal)", flush=True)
                break
            if step >= 1000 and rec["passage_bits"] > marg - 0.1:
                print("stop: does not learn (within 0.1 bit of the marginal after 1000 steps)", flush=True)
                break
    if a.samples:
        os.makedirs(a.samples, exist_ok=True)
        sf.write(os.path.join(a.samples, "real.wav"), x[PAST:PAST + int(a.free_seconds * SR)].astype(np.float32), SR)
    os._exit(0)


# ---------------------------------------------------------------------------------------------- T3: the full data


def make_slot(x_long, notes, ped, t0, year, L, T, k):
    """A segment of L crops of T samples: ``x_long[PAST + L T, 2]``, ``t0`` the time (s) of its first sample after
    the past. Analysis and MIDI features once for the whole segment (frame f's window ends at its frame's end, so a
    crop's features are those it would get on its own with its real past)."""
    from pianonn.lpcvoc import mulaw_index
    s, fb, a, g, sp = analyse(x_long[PAST:], x_long[:PAST])
    fm, ev = performance(window_notes(notes, t0, t0 + L * T / SR), ped, t0, L * T, year)
    return {"s": s, "a": a, "g": g, "cond": np.concatenate([fb.reshape(len(fb), -1), fm], 1).astype(np.float32),
            "ev": np.array(ev, np.float64).reshape(-1, 3), "tail": sp[-ORDER:].T.copy(),  # [2, ORDER]
            "s_prev": mulaw_index(sp[-1]), "e_prev": np.array([128, 128]), "j": 0, "L": L, "k": k}


def slot_step(slots, T, rng):
    """The next crop of every slot: the closed loop over all rows at once, continuing each slot's loop; advances the
    slots. -> idx[B, T, 7], tgt[B, T, 2], cond[B, T / HOP, n_cond], events per slot (sample, row, value)."""
    B, nfc = len(slots), T // HOP
    S = np.stack([sl["s"][sl["j"] * T:(sl["j"] + 1) * T].T for sl in slots]).reshape(2 * B, T)
    A = np.stack([sl["a"][sl["j"] * nfc:(sl["j"] + 1) * nfc].transpose(1, 0, 2) for sl in slots]).reshape(2 * B, nfc, ORDER)
    G = np.stack([sl["g"][sl["j"] * nfc:(sl["j"] + 1) * nfc].T for sl in slots]).reshape(2 * B, nfc)
    init = np.stack([sl["tail"] for sl in slots]).reshape(2 * B, ORDER)
    noise = np.repeat([sl["k"] for sl in slots], 2)
    tgt, used, sidx, pidx, s_hat, _ = closed_loop(S, A, G, init, noise=noise if noise.max() > 0 else None, rng=rng)
    tgt, used, sidx, pidx = (v.reshape(B, 2, T) for v in (tgt, used, sidx, pidx))
    idx = np.zeros((B, T, 7), np.int64)
    idx[:, 0, 0:2] = np.stack([sl["s_prev"] for sl in slots])
    idx[:, 1:, 0:2] = sidx[:, :, :-1].transpose(0, 2, 1)
    idx[:, :, 2:4] = pidx.transpose(0, 2, 1)
    idx[:, 0, 4:6] = np.stack([sl["e_prev"] for sl in slots])
    idx[:, 1:, 4:6] = used[:, :, :-1].transpose(0, 2, 1)
    idx[:, :, 6] = used[:, 0]
    cond = np.stack([sl["cond"][sl["j"] * nfc:(sl["j"] + 1) * nfc] for sl in slots])
    evs = []
    sh = s_hat.reshape(B, 2, T)
    for b, sl in enumerate(slots):
        e, a0 = sl["ev"], sl["j"] * T
        evs.append(np.stack([e[:, 0] - a0, e[:, 1], e[:, 2]], 1)[(e[:, 0] >= a0) & (e[:, 0] < a0 + T)])
        sl["tail"] = sh[b, :, -ORDER:].copy()
        sl["s_prev"] = sidx[b, :, -1].copy()
        sl["e_prev"] = used[b, :, -1].copy()
        sl["j"] += 1
    return idx, tgt.transpose(0, 2, 1).copy(), cond, evs


class Segments(IterableDataset):
    """Whole batches of ``B`` slots (T3). Each slot plays through a segment of one piece (``lmin``..``lmax`` crops of T
    samples) in consecutive batches of the same worker: the closed loop's tail and the index history carry over, and
    the trainer carries the network's states (truncated backpropagation; LPCNet carries states between sequences,
    1903.12087 Sec. 5). A slot that starts a new segment is flagged ``reset`` (states from zero). The loop runs
    vectorised over all 2 B rows (its cost is per time step, not per row). Yields ``(idx[B, T, 7], tgt[B, T, 2],
    cond[B, T / HOP, n_cond], bi, ti, ri, vi, reset[B], (worker, counter))``."""

    def __init__(self, P, B, T, kmax, lmin, lmax, seed):
        self.P, self.B, self.T, self.kmax, self.lmin, self.lmax, self.seed = P, B, T, kmax, lmin, lmax, seed

    def _new(self, rng):
        import soundfile as sf
        dur = np.array([p["duration"] for p in self.P.pieces])
        while True:
            p = self.P.pieces[rng.choice(len(dur), p=dur / dur.sum())]
            L = int(rng.integers(self.lmin, self.lmax + 1))
            n = int(p["duration"] * SR)
            lo, hi = PAST // HOP + 1, (n - L * self.T) // HOP - 1
            if hi <= lo:
                continue
            s0 = int(rng.integers(lo, hi)) * HOP
            x, _ = sf.read(os.path.join("data/maestro24k", p["audio"]), start=s0 - PAST, frames=PAST + L * self.T,
                           dtype="float64", always_2d=True)
            if len(x) < PAST + L * self.T:
                continue
            notes, ped = self.P.midi(p)
            k = float(rng.uniform(0, self.kmax)) if self.kmax > 0 else 0.0
            return make_slot(x[:, :2], notes, ped, s0 / SR, p["year"], L, self.T, k)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, wid, int(time.time() * 1e3) % 100000])
        B, T = self.B, self.T
        slots = [None] * B
        counter = 0
        while True:
            reset = np.zeros(B, np.float32)
            for b in range(B):
                if slots[b] is None or slots[b]["j"] == slots[b]["L"]:
                    slots[b] = self._new(rng)
                    reset[b] = 1.0
            idx, tgt, cond, evs = slot_step(slots, T, rng)
            yield (torch.from_numpy(idx), torch.from_numpy(tgt), torch.from_numpy(cond)) \
                + sparse_events(evs, T) + (torch.from_numpy(reset), (wid, counter))
            counter += 1


def held_out(P, n, seconds, seed):
    """Fixed held-out crops (clean loop): the prepared items and their audio (``x[PAST + T, 2]``)."""
    import soundfile as sf
    rng = np.random.default_rng(seed)
    dur = np.array([p["duration"] for p in P.pieces])
    T = int(seconds * SR) // HOP * HOP
    out = []
    while len(out) < n:
        p = P.pieces[rng.choice(len(dur), p=dur / dur.sum())]
        s0 = int(rng.integers(PAST // HOP + 1, (int(p["duration"] * SR) - T) // HOP - 1)) * HOP
        x, _ = sf.read(os.path.join("data/maestro24k", p["audio"]), start=s0 - PAST, frames=PAST + T, dtype="float64",
                       always_2d=True)
        if len(x) < PAST + T or np.sqrt((x[PAST:, :2] ** 2).mean()) < 1e-3:  # skip near-silent crops (-60 dBFS)
            continue
        notes, ped = P.midi(p)
        item = prepare(x[:, :2], notes, ped, s0 / SR, p["year"], 0.0, rng)
        out.append({"item": item, "x": x[:, :2], "piece": p["id"], "s0": s0})
    return out


def onset_mask(ev, T):
    on = np.zeros(T, bool)
    for s, r, v in ev:
        if r < 88:  # note-on rows (as scripts/e1_train.py)
            on[int(s):int(s) + int(0.05 * SR)] = True
    return on


def oracle_bits(item):
    """Bits of the target indices under a Laplace of each frame's own excitation size (knows the scale, nothing of
    the sample structure; scratch/t2_baselines.py) -> per sample per channel ``[T, 2]``."""
    from pianonn.lpcvoc import LOG1P_MU, MU, mulaw_value
    idx, tgt, cond, ev, (a, g, s_init, s, s_hat, used) = item
    T = len(tgt)
    gr = np.repeat(g, HOP, 0)[:T]
    u = (s - (s_hat - gr * mulaw_value(used))) / gr
    yk = np.arange(257) / 127.5 - 1 - 1 / 255.0
    ue = np.sign(yk) * np.expm1(np.abs(np.clip(yk, -1, 1)) * LOG1P_MU) / MU
    ue[0], ue[-1] = -np.inf, np.inf
    lo, hi = ue[tgt], ue[tgt + 1]
    b = np.repeat(np.maximum(np.abs(u[:T // HOP * HOP]).reshape(-1, HOP, 2).mean(1), 1e-9), HOP, 0)
    cdf = lambda v: np.where(v < 0, 0.5 * np.exp(np.clip(v / b, -700, 0)), 1 - 0.5 * np.exp(-np.clip(v / b, 0, 700)))
    return -np.log2(np.maximum(cdf(hi) - cdf(lo), 1e-300))


@torch.no_grad()
def tf_eval(m, val, dev, chunk=3600):
    """Teacher-forced bits per sample per channel on the held-out crops, all at once (states carried over chunks):
    all samples and the onset samples (0-50 ms after a note-on)."""
    items = [v["item"] for v in val]
    T = len(items[0][0])
    B = len(items)
    I = torch.tensor(np.stack([it[0] for it in items]), device=dev)
    Tg = torch.tensor(np.stack([it[1] for it in items]), device=dev)
    C = torch.tensor(np.stack([it[2] for it in items]), device=dev)
    bi, ti, ri, vi = sparse_events([it[3] for it in items], T)
    on = torch.tensor(np.stack([onset_mask(it[3], T) for it in items]), device=dev)
    m.eval()
    state, tot, n, tot_on, n_on = None, 0.0, 0, 0.0, 0
    for a0 in range(0, T, chunk):
        b0 = min(T, a0 + chunk)
        sel = (ti >= a0) & (ti < b0)
        E = dense_events(B, b0 - a0, bi[sel], ti[sel] - a0, ri[sel], vi[sel], dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lL, lR, state = m(I[:, a0:b0], C[:, a0 // HOP:b0 // HOP], E, state)
        bits = m.bits(lL.float(), lR.float(), Tg[:, a0:b0, 0], Tg[:, a0:b0, 1])
        tot += float(bits.sum()); n += bits.numel()
        o = on[:, a0:b0]
        tot_on += float(bits[o].sum()); n_on += int(o.sum()) * 2
    m.train()
    return tot / n, tot_on / max(1, n_on)


def rebuild(a, g, s_init, iu):
    """The synthesis with given excitation indices ``iu[T, 2]`` (a[nf, 2, P], g[nf, 2], s_init[P, 2]) -> s[T, 2]."""
    from pianonn.lpcvoc import mulaw_value
    T = len(iu)
    sh = np.zeros((2, T + ORDER))
    sh[:, :ORDER] = s_init.T
    lv = mulaw_value(np.arange(256))
    aa, gg = a.transpose(1, 0, 2), g.T
    for t in range(T):
        f = t // HOP
        sh[:, t + ORDER] = np.einsum("rk,rk->r", aa[:, f, ::-1], sh[:, t:t + ORDER]) + gg[:, f] * lv[iu[t]]
    return sh[:, ORDER:].T


def free_prepare(exc):
    """Per excerpt, once: the real's flatness per half, and the white baseline (Laplace excitation of each frame's
    true size through the same predictor: scale right, no sample structure) - its flatness per half."""
    from pianonn.lpcvoc import mulaw_index, mulaw_value
    rng = np.random.default_rng(5)
    for e in exc:
        idx, tgt, cond, ev, (a, g, s_init, s, s_hat, used) = e["item"]
        T = len(tgt)
        gr = np.repeat(g, HOP, 0)[:T]
        u = (s - (s_hat - gr * mulaw_value(used))) / gr
        b = np.repeat(np.abs(u[:T // HOP * HOP]).reshape(-1, HOP, 2).mean(1), HOP, 0)
        yw = deemph(rebuild(a, g, s_init, mulaw_index(rng.laplace(0, 1, (T, 2)) * b)), axis=0)
        xr = e["x"][PAST:]
        h = T // 2
        e["flat_real"] = [float(np.median(flatness_db(xr[:h]))), float(np.median(flatness_db(xr[h:])))]
        e["flat_white"] = [float(np.median(flatness_db(yw[:h]))), float(np.median(flatness_db(yw[h:])))]
    return exc


@torch.no_grad()
def free_eval(m, exc, dev, thresh=0.002, seed=1):
    """Free-running renders of the held-out excerpts from their true features: per excerpt three rows (two
    independent draws with plain sampling, one with LPCNet's threshold) in one batched run. Per row: flatness per
    half vs the real's and the white baseline's, level per 0.1 s window vs the real (p10/50/90, windows within 40 dB
    of the excerpt's loudest), clipping, the mean entropy of the sampled distributions; per excerpt the teacher-forced
    entropy on the real (exposure diagnostic: free >> teacher-forced = the model is in states it never trained in)."""
    rows = [(j, th) for j in range(len(exc)) for th in (0.0, 0.0, thresh)]
    it = lambda j: exc[j]["item"]
    T = len(it(0)[0])
    nf = T // HOP
    feat = np.stack([it(j)[2] for j, _ in rows])
    a = np.stack([it(j)[4][0] for j, _ in rows])
    g = np.stack([it(j)[4][1] for j, _ in rows])
    s_init = np.stack([it(j)[4][2] for j, _ in rows])
    evs = [it(j)[3] for j, _ in rows]
    t0 = time.time()
    y, H = free_run(m, feat, evs, a, g, s_init, seed=seed, thresh=np.array([th for _, th in rows]), T=T, entropy=True)
    t_free = time.time() - t0
    # teacher-forced entropy on the real (same states as tf_eval, one excerpt per row)
    I = torch.tensor(np.stack([e["item"][0] for e in exc]), device=dev)
    C = torch.tensor(np.stack([e["item"][2] for e in exc]), device=dev)
    bi, ti, ri, vi = sparse_events([e["item"][3] for e in exc], T)
    m.eval()
    state, Hs = None, torch.zeros(len(exc), 2, dtype=torch.float64, device=dev)
    for a0 in range(0, T, 3600):
        b0 = min(T, a0 + 3600)
        sel = (ti >= a0) & (ti < b0)
        E = dense_events(len(exc), b0 - a0, bi[sel], ti[sel] - a0, ri[sel], vi[sel], dev)
        lL, lR, state = m(I[:, a0:b0], C[:, a0 // HOP:b0 // HOP], E, state)
        from pianonn.lpcvoc_model import _entropy_bits
        Hs[:, 0] += _entropy_bits(lL).double().sum(1)
        Hs[:, 1] += _entropy_bits(lR).double().sum(1)
    m.train()
    H_tf = (Hs / T).cpu().numpy()
    W, h = 2400, T // 2
    per = []
    ys = []
    for r, (j, th) in enumerate(rows):
        yr = deemph(y[r], axis=0)
        ys.append(yr)
        xr = exc[j]["x"][PAST:]
        n = T // W
        lv = lambda v: 10 * np.log10((v[:n * W] ** 2).reshape(n, W, -1).mean((1, 2)) + 1e-20)
        ref = lv(xr)
        d = (lv(yr) - ref)[ref > ref.max() - 40]
        ff = [float(np.median(flatness_db(yr[:h]))), float(np.median(flatness_db(yr[h:])))]
        fr, fw = exc[j]["flat_real"], exc[j]["flat_white"]
        mean = lambda v: 0.5 * (v[0] + v[1])
        per.append({"excerpt": j, "thresh": th, "flat_free": ff, "level_p50": float(np.median(d)),
                    "level_p10_90": [float(np.quantile(d, 0.1)), float(np.quantile(d, 0.9))],
                    "clip_pct": float((np.abs(yr) >= 0.999).mean() * 100),
                    "closure": (mean(fw) - mean(ff)) / (mean(fw) - mean(fr)),
                    "H_free": [float(v) for v in H[r]], "H_tf": [float(v) for v in H_tf[j]]})
    plain = [p for p in per if p["thresh"] == 0]
    thr = [p for p in per if p["thresh"] > 0]
    mean = lambda v: 0.5 * (v[0] + v[1])
    summ = {
        "free_s": t_free,
        "flat_real": float(np.median([mean(e["flat_real"]) for e in exc])),
        "flat_white": float(np.median([mean(e["flat_white"]) for e in exc])),
        "flat_free": float(np.median([mean(p["flat_free"]) for p in plain])),
        "flat_free_thresh": float(np.median([mean(p["flat_free"]) for p in thr])),
        "closure": float(np.median([p["closure"] for p in plain])),
        "closure_thresh": float(np.median([p["closure"] for p in thr])),
        "draw_spread_db": float(np.median([abs(mean(per[3 * j]["flat_free"]) - mean(per[3 * j + 1]["flat_free"]))
                                           for j in range(len(exc))])),
        "drift_db": float(np.median([(p["flat_free"][1] - p["flat_free"][0]) - (exc[p["excerpt"]]["flat_real"][1] - exc[p["excerpt"]]["flat_real"][0]) for p in plain])),
        "level_p50": float(np.median([p["level_p50"] for p in plain])),
        "clip_pct": float(max(p["clip_pct"] for p in per)),
        "H_free": float(np.median([np.mean(p["H_free"]) for p in plain])),
        "H_free_thresh": float(np.median([np.mean(p["H_free"]) for p in thr])),
        "H_tf": float(np.median([np.mean(h_) for h_ in H_tf])),
    }
    return summ, per, ys, rows


def train(a):
    import soundfile as sf
    from pianonn.armodel import block_mask
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    laws = json.load(open(a.laws)) if a.laws else {}
    T = int(a.crop * SR) // HOP * HOP
    t_v = time.time()
    vp = Pieces("validation", laws, a.margin)
    val = held_out(vp, a.val_crops, a.val_seconds, 12345)
    exc = free_prepare(held_out(vp, a.free_excerpts, a.free_seconds, 777))
    on_all = np.concatenate([onset_mask(v["item"][3], len(v["item"][1])) for v in val])
    ob = np.concatenate([oracle_bits(v["item"]) for v in val])
    base = {"marginal_bits": marginal_bits(np.concatenate([v["item"][1] for v in val])),
            "oracle_bits": float(ob.mean()), "oracle_onset_bits": float(ob[on_all].mean()),
            "flat_real": float(np.median([0.5 * sum(e["flat_real"]) for e in exc])),
            "flat_white": float(np.median([0.5 * sum(e["flat_white"]) for e in exc]))}
    print(f"held out: {len(val)} crops x {a.val_seconds} s, {len(exc)} free excerpts x {a.free_seconds} s "
          f"({time.time() - t_v:.0f} s); baselines {json.dumps(base)}", flush=True)
    m = LPCVoc(N=a.N, NB=a.NB).to(dev)
    if a.init:
        m.load_state_dict(torch.load(a.init, map_location=dev))
    tp = Pieces("train", laws, a.margin)
    if not a.init:  # the output bias at the log of the training marginal per channel (DualFC's docstring)
        g0 = iter(Segments(tp, a.batch, T, a.noise, a.lmin, a.lmax, a.seed + 99))
        cnt = np.ones((2, 256))
        for _ in range(3):
            tg_ = next(g0)[1].numpy()
            for c in range(2):
                cnt[c] += np.bincount(tg_[..., c].ravel(), minlength=256)
        lp = np.log(cnt / cnt.sum(1, keepdims=True))
        with torch.no_grad():
            m.out_l.b.copy_(torch.tensor(lp[0], dtype=torch.float32))
            m.out_r.b.copy_(torch.tensor(lp[1], dtype=torch.float32))
        print(f"output bias at the training marginal ({int(cnt.sum() - 512)} samples): "
              f"{-(np.exp(lp) * lp).sum(1).mean() / math.log(2):.3f} bits", flush=True)
    lr_mult = {"v": 1.0}  # halved at each recovery from a skip storm

    def make_opt():
        o = torch.optim.Adam(m.parameters(), a.lr, betas=(0.9, a.beta2), amsgrad=a.optim == "amsgrad")
        # LPCNet's decay, counted from the run's start (``step``), times the recoveries' halving
        sc = torch.optim.lr_scheduler.LambdaLR(o, lambda b: lr_mult["v"] / (1.0 + a.decay * (b + step_at_opt["v"])))
        return o, sc
    step_at_opt = {"v": 0}
    opt, sched = make_opt()
    scaler = torch.amp.GradScaler("cuda")
    dl = DataLoader(Segments(tp, a.batch, T, a.noise, a.lmin, a.lmax, a.seed), batch_size=None,
                    num_workers=a.workers, prefetch_factor=2, persistent_workers=True)
    json.dump({**vars(a), "baselines": base}, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    os.makedirs(a.samples, exist_ok=True)
    for j, e in enumerate(exc):
        sf.write(os.path.join(a.samples, f"real_{j}.wav"), e["x"][PAST:].astype(np.float32), SR)
    t0 = time.time()
    end = t0 + a.hours * 3600
    states, last_cnt = {}, {}
    step, best, best_step, worse, level_bad, nonfinite = 0, float("inf"), 0, 0, 0, 0
    hist = []
    run_bits, run_n, td, tg = 0.0, 0, 0.0, 0.0
    last_tf, last_free = 0.0, 0.0  # times; 0 = a reading at the start
    dens = 1.0
    stop = None
    ta = time.time()
    health = open(os.path.join(a.out, "health.jsonl"), "a")
    sat = {}
    want = {"on": False}

    def hook(name):
        def f(mod, inp, out):
            if want["on"]:
                o = out[0].detach()
                sat[name] = float((o.abs() > 0.99).float().mean())
                sat[name + "_sd_t"] = float(o.float().std(1).mean())
        return f
    m.gru_a.register_forward_hook(hook("a")); m.gru_b.register_forward_hook(hook("b"))
    h_bits, g_hist, skips = [], [], []
    recoveries = 0
    it_dl = iter(dl)
    for batch in it_dl:
        tb = time.time(); td += tb - ta
        # readings (at the start, then every eval_min / free_min minutes)
        if time.time() - last_tf >= a.eval_min * 60 or time.time() >= end:
            vb, vb_on = tf_eval(m, val, dev)
            rec = {"step": step, "hours": (time.time() - t0) / 3600, "train_bits": run_bits / max(1, run_n),
                   "val_bits": vb, "val_onset_bits": vb_on, **{k: base[k] for k in ("marginal_bits", "oracle_bits", "oracle_onset_bits")},
                   "lr": opt.param_groups[0]["lr"], "density": dens,
                   "s_per_step_gpu": tg / max(1, run_n), "s_per_step_data_wait": td / max(1, run_n), "nonfinite": nonfinite}
            last_tf = time.time()
            if time.time() - last_free >= a.free_min * 60 or time.time() >= end:
                summ, per, ys, rows = free_eval(m, exc, dev)
                rec["free"] = summ
                for r, (j, th) in enumerate(rows):
                    if r % 3 == 0:
                        sf.write(os.path.join(a.samples, f"free_{j}_step{step}.wav"), ys[r].astype(np.float32), SR)
                json.dump(per, open(os.path.join(a.out, f"free_step{step}.json"), "w"))
                last_free = time.time()
                level_bad = level_bad + 1 if abs(summ["level_p50"]) > 6 else 0
            rec["t_reading_s"] = time.time() - tb
            last_tf = time.time()  # the next reading counts from the end of this one
            hist.append(rec)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
            if not [k for k in skips if k > step - 200]:  # a healthy checkpoint (no skip in the last 200 steps)
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step}, os.path.join(a.out, "ckpt.pt"))
            pruning = a.density < 1 and step < a.prune_end  # bits rise by design while the mask tightens
            if pruning:
                worse = 0
            elif vb < best:
                best, best_step, worse = vb, step, 0
                torch.save(m.state_dict(), os.path.join(a.out, "best.pt"))
            elif vb > best + 0.05:
                worse += 1
            else:
                worse = 0
            run_bits, run_n, td, tg = 0.0, 0, 0.0, 0.0
            # stop rules (scratch/t3/reason_design.md S9)
            if worse >= 2:
                stop = "held-out bits 0.05 above the best at two readings in a row"
            elif step >= 3000 and vb > base["marginal_bits"] - 0.02:
                stop = "collapsed: held-out bits within 0.02 of the marginal after 3000 steps (the first T3 run's failure)"
            elif level_bad >= 2:
                stop = "free-run level beyond 6 dB at two readings in a row (pinned by construction: a bug)"
            elif a.plateau > 0 and rec["hours"] >= 2.0:
                old = [h["val_bits"] for h in hist if h["hours"] <= rec["hours"] - 1.5]
                if old and min(old) - best < a.plateau:
                    stop = f"plateau: less than {a.plateau} bits gained in the last 90 min"
            if time.time() >= end:
                stop = stop or "time"
            if stop:
                break
            ta = time.time()
            tb = ta
        idx, tgt, cond, bi, ti, ri, vi, reset, (wid, cnt) = batch
        if wid in last_cnt and cnt != last_cnt[wid] + 1:
            raise RuntimeError(f"worker {wid}: batch {cnt} after {last_cnt[wid]} (states would not match)")
        last_cnt[wid] = cnt
        B = idx.shape[0]
        idx, tgt, cond = idx.to(dev), tgt.to(dev), cond.to(dev)
        E = dense_events(B, T, bi, ti, ri, vi, dev, torch.float16)
        keep = (1.0 - reset).to(dev)
        st = states.get(wid)
        st = None if st is None else tuple(s * keep[None, :, None] for s in st)
        want["on"] = a.log_every > 0 and step % a.log_every == 0
        with torch.autocast("cuda", dtype=torch.float16):
            lL, lR, new = m(idx, cond, E, st, tbptt=a.tbptt or None)
        states[wid] = tuple(s.detach().float() for s in new)
        loss = m.bits(lL.float(), lR.float(), tgt[..., 0], tgt[..., 1]).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        # spike guard (docs 15, the second run's collapse): a step whose gradient norm is non-finite or above
        # ``spike`` x the median of the last 200 is skipped, so it moves neither the weights nor Adam's moments
        med = float(np.median(g_hist)) if len(g_hist) >= 50 else float("inf")
        if not math.isfinite(gnorm) or gnorm > a.spike * med:
            skips.append(step)
            health.write(json.dumps({"skip": step, "grad_norm_preclip": gnorm, "median": med, "worker": int(wid),
                                     "scale": float(scaler.get_scale()), "loss": float(loss)}) + "\n"); health.flush()
            opt.zero_grad(set_to_none=True)
            scaler.update()  # halves the scale if there was an inf
            if scaler.get_scale() < 2.0 ** 8:
                scaler.update(new_scale=2.0 ** 8)  # floor: below it ordinary gradients underflow in fp16
            if len([k for k in skips if k > step - 500]) > 50:
                # recovery (docs 15, the third run): the weights are where every backward explodes; back to the last
                # healthy checkpoint, fresh optimiser moments, half the learning rate
                if recoveries >= a.max_recover or not os.path.exists(os.path.join(a.out, "ckpt.pt")):
                    stop = "skip storm: more than 50 spikes in 500 steps, no recovery left"
                    break
                recoveries += 1
                ck = torch.load(os.path.join(a.out, "ckpt.pt"), map_location=dev)
                m.load_state_dict(ck["model"])
                lr_mult["v"] *= 0.5
                step_at_opt["v"] = step
                opt, sched = make_opt()
                scaler = torch.amp.GradScaler("cuda")
                g_hist.clear(); skips.clear()
                states.clear()  # the states came from the exploded weights
                rr = {"recovery": recoveries, "at_step": step, "from_step": ck["step"], "lr": opt.param_groups[0]["lr"]}
                health.write(json.dumps(rr) + "\n"); health.flush()
                log.write(json.dumps(rr) + "\n"); log.flush()
                print(json.dumps(rr), flush=True)
        else:
            g_hist.append(gnorm)
            if len(g_hist) > 200:
                g_hist.pop(0)
            scaler.step(opt); scaler.update(); sched.step()
        h_bits.append(float(loss))
        if a.ckpt_every and step % a.ckpt_every == 0 and step > 0 and not [k for k in skips if k > step - 200]:
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": step}, os.path.join(a.out, "ckpt.pt"))
        if want["on"]:  # training health, every log_every steps (the collapse of 2026-11-29: docs 15)
            hr = {"step": step, "min": (time.time() - t0) / 60, "train_bits_mean": float(np.mean(h_bits)),
                  "grad_norm_preclip": gnorm, "scale": float(scaler.get_scale()), "lr": opt.param_groups[0]["lr"],
                  "logit_sd_t": float(lL.detach().float().std(1).mean()), "skips_total": len(skips), **sat}
            h_bits = []
            want["on"] = False  # the readings' forwards must not overwrite it
            health.write(json.dumps(hr) + "\n"); health.flush()
            if a.print_health:
                print(json.dumps(hr), flush=True)
        if a.density < 1:
            u = min(1.0, max(0.0, (step - a.prune_start) / max(1, a.prune_end - a.prune_start)))
            d_new = 1.0 - (1.0 - a.density) * (1.0 - (1.0 - u) ** 3)  # LPCNet / WaveRNN cubic schedule
            if step >= a.prune_start and (step % 200 == 0 or u >= 1) and d_new < dens - 1e-4:
                m.mask_a.copy_(block_mask(3 * a.N, a.N, d_new, m.gru_a.weight_hh_l0).to(dev))
                dens = d_new
            if dens < 1:
                m.apply_mask()
        step += 1
        lv_ = float(loss)
        if math.isfinite(lv_):
            run_bits += lv_; run_n += 1; nonfinite = 0
        else:
            nonfinite += 1
            if nonfinite > 100:
                stop = "loss non-finite for 100 steps"
                break
        torch.cuda.synchronize()
        ta = time.time(); tg += ta - tb
    rec = {"stop": stop, "skips": len(skips), "step": step, "best_val_bits": best, "best_step": best_step, "hours": (time.time() - t0) / 3600}
    log.write(json.dumps(rec) + "\n"); log.flush()
    print(json.dumps(rec), flush=True)
    torch.save(m.state_dict(), os.path.join(a.out, "model.pt"))
    it_dl._shutdown_workers()  # on Windows os._exit alone leaves the workers running
    os._exit(0)


def dense_events(B, T, bi, ti, ri, vi, dev, dtype=torch.float32):
    E = torch.zeros(B, T, N_ROWS, device=dev, dtype=dtype)
    if len(bi):
        E.index_put_((bi.to(dev), ti.to(dev), ri.to(dev)), vi.to(dev, dtype), accumulate=True)
    return E


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["overfit", "train"])
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--NB", type=int, default=32)
    ap.add_argument("--batch", type=int, default=None, help="overfit 16, train 96 (measured: 96 x 0.15 s fits, 128 not)")
    ap.add_argument("--crop", type=float, default=None, help="s; overfit 0.5, train 0.15 (LPCNet's 150 ms)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--decay", type=float, default=5e-5, help="lr / (1 + decay b) (LPCNet)")
    ap.add_argument("--noise", type=float, default=2.0, help="Laplace scale max, mu-law index steps (0: grid only)")
    ap.add_argument("--minutes", type=float, default=15, help="overfit")
    ap.add_argument("--hours", type=float, default=8.0, help="train")
    ap.add_argument("--eval-every", type=int, default=100, help="overfit, steps")
    ap.add_argument("--free-every", type=int, default=300, help="overfit, steps")
    ap.add_argument("--eval-min", type=float, default=10.0, help="train: teacher-forced reading, minutes")
    ap.add_argument("--free-min", type=float, default=30.0, help="train: free-run reading, minutes")
    ap.add_argument("--val-crops", type=int, default=48)
    ap.add_argument("--val-seconds", type=float, default=3.0)
    ap.add_argument("--free-excerpts", type=int, default=8)
    ap.add_argument("--free-seconds", type=float, default=3.0)
    ap.add_argument("--lmin", type=int, default=7, help="train: crops per segment, min (7 x 0.15 s ~ 1 s)")
    ap.add_argument("--lmax", type=int, default=40, help="train: crops per segment, max (~6 s)")
    ap.add_argument("--init", default="", help="train: start from these weights (the pruned fine-tune)")
    ap.add_argument("--density", type=float, default=1.0, help="train: final GRU_A recurrent density (1: dense)")
    ap.add_argument("--prune-start", type=int, default=2000)
    ap.add_argument("--prune-end", type=int, default=20000)
    ap.add_argument("--log-every", type=int, default=50, help="train: health log (bits, grad norm, saturation), steps")
    ap.add_argument("--print-health", action="store_true")
    ap.add_argument("--spike", type=float, default=10.0, help="train: skip steps with grad norm > this x the running median")
    ap.add_argument("--optim", default="adam", choices=["amsgrad", "adam"])
    ap.add_argument("--ckpt-every", type=int, default=500, help="train: healthy checkpoint every this many steps")
    ap.add_argument("--tbptt", type=int, default=0, help="train: gradient window through the sample GRUs (samples; 0: the crop)")
    ap.add_argument("--beta2", type=float, default=0.99, help="Adam's beta2 (LPCNet 2202.11169: 0.99)")
    ap.add_argument("--max-recover", type=int, default=4, help="train: recoveries from skip storms")
    ap.add_argument("--plateau", type=float, default=0.0, help="train: stop when < this many bits gained in 90 min")
    ap.add_argument("--workers", type=int, default=None, help="overfit 8, train 12")
    ap.add_argument("--piece", default="MIDI-Unprocessed_Chamber2_MID--AUDIO_09_R3_2018_wav--1")
    ap.add_argument("--split", default="train")
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--laws", default="runs/likelihood/e0b_onset_years/laws.json")
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--samples", default=None)
    main_a = ap.parse_args()
    tr = main_a.mode == "train"
    for k, v_over, v_train in (("batch", 16, 96), ("crop", 0.5, 0.15), ("workers", 8, 12),
                               ("out", "runs/likelihood/t2_overfit", "runs/likelihood/t3"),
                               ("samples", "samples/likelihood/t2_overfit", "samples/likelihood/t3")):
        if getattr(main_a, k) is None:
            setattr(main_a, k, v_train if tr else v_over)
    train(main_a) if tr else overfit(main_a)

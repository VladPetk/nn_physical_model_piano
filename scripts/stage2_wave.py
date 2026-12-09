"""The attack waveform rebuilt (the overnight plan, 2026-12-04; the owner: "if we are adjusting waveform, it should be
very granular"; "proceed with the overnight run").

One waveform per key and velocity node, free per sample: the waveform the model already has (piano A's residual
under the seven band gains att_logg, now frozen: they only set the start) plus a free correction, with
  - nodes every 8 units of velocity from 16 to 104 (12; linear between, held outside: decision) instead of 4;
  - no prior on the correction (no pull toward the start), only a smoothness term over velocity: the second
    difference across nodes ~ N(0, SMOOTH^2) per sample in the correction's units (decision);
  - the correction's unit per key and frequency bin from the recording (scripts/stage2_wave_units.py: the shape of
    the recording's spectrum around the key's strikes, through the path's inverse; overall level A's rms), with Adam
    holding one second moment per bin (not per octave band);
  - no tying across keys; times held at rung H's (the phases'); the means and the strike powers held; the per-piece
    numbers free; length 152 ms as before.
The stop: the held-out piece's three windows (its per-piece numbers fitted on its first 60 s, the means off, the
MIDI's times) read every --chunk minutes; the correction with the best held-out bits is kept (best.pt).

    PIANONN_NM=1024 python scripts/stage2_wave.py train --fit runs/two_stage/grid/nm1024/fit.pt --out runs/two_stage/wave/nm1024
    PIANONN_NM=1024 python scripts/stage2_wave.py reads --out runs/two_stage/wave/nm1024
"""
import os, sys, gc, math, time, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import numpy as np
import torch

from pianonn import stage2_sig as ss
ss.VNODES = np.arange(16.0, 104.1, 8.0)
ss.NV = len(ss.VNODES)

import stage2_h as H
import stage2_loop as L
import stage2_reads as R
import stage2_rung6 as r6
import stage2_grid as GR
from pianonn import stage2 as st2, stage2_seg as sg, stage2_ctx as sc

SR, NM, F64 = st2.SR, st2.NM, torch.float64
LW = ss.LW
SMOOTH = 0.25
UNITS = np.load("runs/two_stage/wave/units.npy", allow_pickle=True).item()


def fill_units(th, D, keys):
    """The correction's unit per bin: the recording's (UNITS); keys without one get none (no correction)."""
    for k in keys:
        k = int(k)
        if k in th._sigma_done:
            continue
        u = UNITS.get(k)
        if u is not None:
            th.att_gain[th.kidx[k]] = torch.as_tensor(u, dtype=F64, device=th.att_gain.device)[None, :]
        th._sigma_done.add(k)


ss.fill_sigma = fill_units
_extra_base = ss._extra_prev


def extra_smooth(self, widths):
    d2 = self.att_w[:, 2:] - 2 * self.att_w[:, 1:-1] + self.att_w[:, :-2]
    return _extra_base(self, widths) - 0.5 * torch.sum(d2 ** 2) / SMOOTH ** 2


sc.CtxTheta.extra_logprior = extra_smooth


class AdamBin(r6.Adam):
    """Adam with the correction stepped in the frequency domain, one second moment per (key, node, bin); only the
    keys struck in the step's windows move, with their own step counts; a full step has rms lr in every bin."""

    def step(self, params, grads):
        g = grads.get("att_w")
        super().step(params, {n: v for n, v in grads.items() if n != "att_w"})
        if g is None or "att_w" not in self.lr:
            return
        nk, nv, N = g.shape
        Fq = N // 2 + 1
        if "att_w" not in self.m or self.m["att_w"].shape != g.shape:
            self.m["att_w"] = torch.zeros_like(g)
            self.v["att_w"] = torch.zeros(nk, nv, Fq, dtype=g.dtype, device=g.device)
            self.v["att_w_n"] = torch.zeros(nk, nv, 1, dtype=g.dtype, device=g.device)
        act = torch.zeros(nk, dtype=torch.bool, device=g.device)
        loop = getattr(self, "loop", None)
        if loop is None:
            act[:] = True
        elif loop._act:
            act[torch.as_tensor(sorted(loop._act), device=g.device)] = True
        if loop is not None:
            loop._act = set()
        nz = (g.abs().amax(-1, keepdim=True) > 0) & act[:, None, None]
        self.v["att_w_n"] += nz
        b1, b2 = 0.9, 0.99
        m, v = self.m["att_w"], self.v["att_w"]
        m.copy_(torch.where(nz, b1 * m + (1 - b1) * g, m))
        v.copy_(torch.where(nz, b2 * v + (1 - b2) * torch.fft.rfft(g).abs() ** 2, v))
        t = torch.clamp(self.v["att_w_n"], min=1.0)
        den = torch.sqrt(v / (1 - b2 ** t))
        step = math.sqrt(N) * torch.fft.irfft(torch.fft.rfft(m / (1 - b1 ** t)) / (den + 1e-300), N)
        params["att_w"].add_(self.lr["att_w"] * torch.where(nz, step, torch.zeros_like(step)))


def reset_att(th):
    with torch.no_grad():
        th.att_w = torch.zeros(len(th.keys), ss.NV, LW, dtype=F64, device=th.dev)
        th.att_gain = torch.zeros(len(th.keys), ss.NV, LW // 2 + 1, dtype=F64, device=th.dev)
        th._sigma_done = set()


def corr_line(th):
    aw = th.att_w.detach()
    sh = torch.stack([ss.shaped(th, torch.as_tensor([i], device=aw.device))[0] for i in range(len(th.keys))])   # [keys, NV, LW]
    rms = torch.sqrt((sh ** 2).mean(-1)).cpu().numpy()
    seen = (aw.abs().amax(-1) > 0).cpu().numpy()
    rA = np.array([np.sqrt(np.mean(UNITS[k] ** 2)) if k in UNITS else np.nan for k in th.keys])
    rel = (rms / rA[:, None])[seen]
    return (f"the correction: {int(seen.sum())} (key, node)s moved; its rms re A's: median {np.median(rel) if len(rel) else 0:.3f}, "
            f"90 % {np.percentile(rel, 90) if len(rel) else 0:.3f}")


def held_setup(a, dev, log, start):
    models, src, th, rp, loop = H.held_loop(a, dev, log, start, a.held_minutes)
    with torch.no_grad():
        th.sig_m = torch.zeros_like(th.sig_m)
    reset_att(th)
    loop.sweep_on, loop.store_on, loop.window = False, False, None
    q = lambda t: int(t * SR) // NM * NM
    wins = [(src, L.lead_w0(src, q(t) - L.LEAD, q(t)), q(t), q(t + 25.0)) for t in R.HELD_AT]
    return loop, wins


def held_bits(hloop, wins, att_w, maxiter, log, label):
    with torch.no_grad():
        hloop.th.att_w = att_w.detach().clone().to(hloop.th.dev)
    r = GR.read_set(hloop, wins, maxiter, log, label)
    return sum(r["tot"].values()) / math.log(2), r


def cmd_train(a):
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(a.out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "log.txt"))
    ha = argparse.Namespace(out=a.out, init_from=a.fit, minutes=a.minutes, seg_lo=20.0, seg_hi=30.0, seed=a.seed, eta=0.0, em_every=10 ** 9,
                            ref_every=10 ** 9, tol=1e-4, kcap=200, eval_every=10 ** 9, resume=False, held_minutes=a.held_minutes)
    models, sources, th, rp, loop, S0 = H.make_loop(ha, dev, log, a.out, fit=a.fit, train=True)
    reset_att(th)
    log(f"== the attack waveform rebuilt: hop {NM}; from {a.fit} ({S0['step']} steps); nodes {ss.VNODES.tolist()}; smoothness {SMOOTH}; "
        f"rate {a.lr}; the step's unit per bin from the recording; budget {a.minutes:.0f} min in chunks of {a.chunk:.0f}; {len(sources)} pieces ==")
    loop.sweep_on, loop.store_on = False, False
    loop.fit_path, loop.fit_em = False, False
    loop.shared = ["att_w"]
    loop.lr["att_w"] = a.lr
    old = loop.opt
    loop.opt = AdamBin(loop.lr)
    loop.opt.m = {k: v for k, v in old.m.items() if k != "att_w"}
    loop.opt.v = {k: v for k, v in old.v.items() if not k.startswith("att_w")}
    loop.opt.t = old.t
    loop.opt.loop = loop
    loop.step_n, loop.hist = 0, []
    loop.rng = np.random.default_rng(a.seed + 5000)
    loop.save("start.pt")
    # the held-out piece first (its per-piece numbers under the start, the correction off)
    hloop, wins = held_setup(ha, dev, log, os.path.join(a.out, "start.pt"))
    b0, r0 = held_bits(hloop, wins, th.att_w, a.maxiter, log, "held out, no correction (the start)")
    ns = r0["ns"]
    best = (b0, 0, th.att_w.detach().clone())
    t_ = time.perf_counter()
    for src in sources:
        loop.use(src)
        sg.refresh_reference(src, th, models, rp, dev)
    log(f"   the training pieces' references under the start: {time.perf_counter() - t_:.0f} s")
    evals = L.eval_windows(sources)
    hist = [(0, b0)]
    t_all = time.perf_counter()
    while time.perf_counter() - t_all < a.minutes * 60:
        left = a.minutes - (time.perf_counter() - t_all) / 60
        L.train(loop, min(a.chunk, left), [], eval_every=10 ** 9, min_steps=10 ** 9)
        b, _ = held_bits(hloop, wins, th.att_w, a.maxiter, log, f"held out at step {loop.step_n}")
        hist.append((loop.step_n, b))
        log(f"      held out: {(b - b0) / ns:+.2f} bits per strike against no correction ({ns} strikes); " + corr_line(th))
        if b > best[0]:
            best = (b, loop.step_n, th.att_w.detach().clone())
            torch.save({"att_w": best[2].cpu(), "step": loop.step_n, "bits": b, "b0": b0, "ns": ns, "vnodes": ss.VNODES}, os.path.join(a.out, "best.pt"))
        elif len(hist) >= 3 and hist[-1][1] < hist[-2][1] < hist[-3][1]:
            log("   stopped: the held-out bits fell twice in a row")
            break
    ev = L.evaluate(loop, evals)
    log(f"   the training evaluation windows at the end: " + " ".join(f"{v:+.4f}" for v in ev) + f" (mean {np.mean(ev):+.4f})")
    loop.save("fit.pt")
    log(f"   the best held-out point: step {best[1]}, {(best[0] - b0) / ns:+.2f} bits per strike against no correction -> best.pt; "
        f"history (step: bits per strike) " + ", ".join(f"{s}: {(b - b0) / ns:+.2f}" for s, b in hist))
    if best[1] == 0:
        torch.save({"att_w": best[2].cpu(), "step": 0, "bits": b0, "b0": b0, "ns": ns, "vnodes": ss.VNODES}, os.path.join(a.out, "best.pt"))


def cmd_reads(a):
    """The displacement reading of stage2_grid on the training windows, with the best correction and without."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(a.out, "reads_log.txt"))
    ha = argparse.Namespace(out=a.out, init_from=a.fit, minutes=0, seg_lo=20.0, seg_hi=30.0, seed=0, eta=0.0, em_every=10 ** 9,
                            ref_every=10 ** 9, tol=1e-4, kcap=200, eval_every=10 ** 9, resume=False)
    fit = os.path.join(a.out, "fit.pt")
    models, sources, th, rp, loop, S0 = H.make_loop(ha, dev, log, a.out, fit=fit, train=False)
    B = torch.load(os.path.join(a.out, "best.pt"), weights_only=False)
    reset_att(th)
    loop.sweep_on, loop.store_on = False, False
    t_ = time.perf_counter()
    for src in sources:
        loop.use(src)
        sg.refresh_reference(src, th, models, rp, dev)
    log(f"== the displacement reading (stage2_grid) with the rebuilt waveform (best.pt: step {B['step']}) and without; hop {NM}; "
        f"references {time.perf_counter() - t_:.0f} s ==")
    evals = L.eval_windows(sources)
    base_notes = [s.notes.copy() for s in sources]
    for label, aw in (("without the correction", torch.zeros_like(th.att_w)), ("with the best correction", B["att_w"].to(dev))):
        with torch.no_grad():
            th.att_w = aw.to(F64).clone()
        base = GR.read_set(loop, evals, a.maxiter, log, f"{label}, the trained times")
        for sd in (1.5, 5.0):
            GR.move(sources, base_notes, sd, 77)
            r = GR.read_set(loop, evals, a.maxiter, log, f"{label}, moved sd {sd} ms")
            GR.loss_line(base, r, log, f"{label}: moved by {sd} ms against the trained times")
        GR.move(sources, base_notes, 0.0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--fit", default="runs/two_stage/grid/nm1024/fit.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--chunk", type=float, default=4.0)
    ap.add_argument("--held_minutes", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--maxiter", type=int, default=1500)
    a = ap.parse_args()
    {"train": cmd_train, "reads": cmd_reads}[a.cmd](a)


if __name__ == "__main__":
    main()

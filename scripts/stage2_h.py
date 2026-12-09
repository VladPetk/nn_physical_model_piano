"""Rung H (the owner's go, 2026-12-04): each key's strike and each strike's time learned together from the music.

From rung G's fit on its four pieces, the three random rows off (decision 1 of the plan in chat), everything free:
  - the amplitudes' prior mean per key-partial and velocity bin (pianonn/stage2_sig.py), set by an EM step from every
    strike's coordinate along the partial's pattern at its current time (kernel over velocity, width 12; shrunk by
    n0 = 4; cells with a weight under 4 keep no mean: decisions);
  - the attack waveform's correction per key and velocity node (Adam with one second moment per key and node);
  - each strike's time: after each step's solve one pass over the window's strikes; per strike, over offsets d
    within +-12.5 ms of the MIDI, the least of
        1/2 (a(d) - mu)^H Q (a(d) - mu),   a(d) = a exp(i Im(lam) d)                     (the phases against the key's)
      + 1/2 ((offset from the MIDI) / 4 ms)^2                    (the width from the literature's 3.8 ms: decision)
    The data's own term is left out (decision, from a run of 2026-12-04, scratch/h_sweepcheck_log.txt: the window's
    objective after a new solve changed by -0.002 to +0.001 bits/sample when 95 % of two windows' 153 strikes moved by
    a median 1.0-1.6 ms: with a free complex amplitude per mode a shift is a rotation, and the objective does not see
    the time; a white time-domain term with the residual's own level (--data_w 1) then walks the times at random).
  - the start: the offsets and the means from the pass at the MIDI's times (scripts/stage2_sig.py pass, align) for
    keys below 84 (above, the phases do not place a strike: pass0/log.txt);
  - optionally the partials' frequencies from the spectral search (scripts/stage2_freq.py).

    python scripts/stage2_h.py train --minutes 30
    python scripts/stage2_h.py level            # the residual by cell at the MIDI's and the found times
"""
import argparse, gc, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, "scripts")
import stage2_level as SL
from stage2_level import L, sg, sc, st2, r1, R, SR, F64
from pianonn import stage2_sig as ss, stage2_rows as rw
from pianonn.bench import effective_ends
import stage2_rung6 as r6
import stage2_onsets as ON

NM = st2.NM
C128 = torch.complex128
OUT = "runs/two_stage/rungH"
TOP_KEY = 84                       # from here up the phases do not place a strike (pass0/log.txt)


class AdamG(r6.Adam):
    """Adam, with the attack waveform's correction stepped in the frequency domain: per (key, node) one second moment
    per octave band (the mean of |rfft(g)|^2 over the band's bins), so every band moves at its own scale (the
    curvature differs by e^12 between the low and the high bands); only the keys struck in the step's windows
    (self.loop._act) move, with their own step counts; a full step has rms lr in every band."""

    def step(self, params, grads):
        g = grads.get("att_w")
        super().step(params, {n: v for n, v in grads.items() if n != "att_w"})
        if g is None or "att_w" not in self.lr:
            return
        nk, nv, N = g.shape
        if getattr(self, "_masks", None) is None:
            self._masks = torch.as_tensor(sc._band_masks(N), dtype=g.dtype, device=g.device)      # [B, F]
        B = self._masks.shape[0]
        if "att_w" not in self.m:
            self.m["att_w"] = torch.zeros_like(g)
        if "att_w" not in self.v or self.v["att_w"].shape[-1] != B:
            self.v["att_w"] = torch.zeros(nk, nv, B, dtype=g.dtype, device=g.device)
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
        G2 = torch.fft.rfft(g).abs() ** 2 @ self._masks.T / self._masks.sum(1)                    # [nk, nv, B]
        m.copy_(torch.where(nz, b1 * m + (1 - b1) * g, m))
        v.copy_(torch.where(nz, b2 * v + (1 - b2) * G2, v))
        t = torch.clamp(self.v["att_w_n"], min=1.0)
        den = torch.sqrt(v / (1 - b2 ** t)) @ self._masks                                         # [nk, nv, F]
        step = math.sqrt(N) * torch.fft.irfft(torch.fft.rfft(m / (1 - b1 ** t)) / (den + 1e-300), N)
        params["att_w"].add_(self.lr["att_w"] * torch.where(nz, step, torch.zeros_like(step)))


class LoopH(L.Loop):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.maxlag = int(round(0.0125 * SR))
        self.after = int(round(0.080 * SR))
        self.sig_t = 0.004 * SR
        self.sweep_on, self.use_phase, self.store_on = True, True, True
        self.data_w = 0.0                  # the data term's weight in the sweep's objective (see post)
        self._act = set()
        self.em_mean = lambda P: ss.mean_amp(P, self.th)
        self.off_hist = []
        for s in self.sources:
            s.midi = s.notes.copy()
            s.sig_n = {}
        self._binvel = None

    # ---- the solve with the prior's mean on the right side
    def solve(self, W, tol=None, maxiter=None):
        P = W["P"]
        sg.lvl_load(W)
        with torch.no_grad():
            sg.apply(P, self.th, W["var"])
            ss.ctx(P, W)
            self._act |= {self.th.kidx[int(k)] for k in np.unique(P.D.key[~np.asarray(W["cont"])])}
            b = P.rhs()
            ex = ss.rhs_mean(P, self.th)
            if ex is not None:
                b = b + ex.to(b.dtype)
            x0 = self.warm(W, b)
            a, info = sg.solve_graph(P, x0, b, tol=tol or self.tol, maxiter=maxiter or self.kmax, alarm=self.kcap)
        return a, info

    # ---- after a step: the sweep over the window's strikes, the strikes' coordinates kept
    def post(self, W, a, src, w0, t0, w1):
        th, dev = self.th, self.dev
        P, D = W["P"], W["P"].D
        Tw = w1 - w0
        ml, after, lead = self.maxlag, self.after, sc.ATT_LEAD
        idx = np.asarray(W["idx"])
        t_ = time.perf_counter()
        a_rot = a.detach().clone()
        nmoved, mv = 0, []
        with torch.no_grad():
            sg.apply(P, th, W["var"])
            P.att._th = th
            ok = np.array([(not W["cont"][s]) and D.on[s] - ml - lead >= 0 and D.on[s] + after <= Tw - 2 * NM for s in range(D.S)], bool)
            order = [int(s) for s in np.argsort(D.on, kind="stable") if ok[s]]
            if self.sweep_on and order:
                use_data = self.data_w > 0
                if use_data:
                    P._add_extra = True
                    try:
                        M = P.A(a).to(F64)
                    finally:
                        P._add_extra = False
                    e = torch.as_tensor(src.y[:, w0:w1], dtype=F64, device=dev) - P.mdct.inv(M)[:, :Tw]
                    del M
                    Wall = P.att.waves(th.att_logg, th.kidx)
                mu = ss.mean_amp(P, th)
                Sg = torch.exp(-0.5 * P.prior.logg).to(C128)
                d = torch.arange(-ml, ml + 1, dtype=torch.float64, device=dev)
                midi_on = np.round(src.midi[idx, 1] * SR).astype(np.int64) - w0
                RN = int(P.st.RISE_N)
                for s in order:
                    o, K = int(D.off[s]), int(D.K[s])
                    J = torch.zeros(2 * ml + 1, dtype=torch.float64, device=dev)
                    if use_data:
                        Lc = ON.Local(P, th, a, s, ml, after, Wall[s])
                        seg = slice(Lc.lo, Lc.lo + Lc.n)
                        r = e[:, seg] + Lc.M[ml]
                        J = J + self.data_w * ((r[None] - Lc.M) ** 2).sum((1, 2)) / (2 * (float((e[:, seg] ** 2).mean()) + 1e-20))
                        lam = Lc.lam
                    else:
                        cols = P.st.columns(s)[:, RN:RN + 2].to(C128)
                        okc = (cols[:, 0].abs() > 0) & (cols[:, 1].abs() > 0)
                        one = torch.ones_like(cols[:, 0])
                        lam = torch.where(okc, torch.log(torch.where(okc, cols[:, 1], one) / torch.where(okc, cols[:, 0], one)), torch.zeros_like(one))
                    if self.use_phase:
                        X = Sg[o:o + K, None] * (a[o:o + K].to(C128)[:, None] * torch.exp(1j * lam.imag[:, None] * d[None, :]) - mu[o:o + K, None])
                        J = J + 0.5 * torch.real((torch.conj(X) * (P._bQ[s, :K, :K].to(C128) @ X)).sum(0))
                    tot = float(D.on[s] - midi_on[s]) + d
                    J = J + 0.5 * (tot / self.sig_t) ** 2
                    J = torch.where(tot.abs() <= ml, J, torch.full_like(J, float("inf")))
                    b = int(torch.argmin(J))
                    if use_data:
                        e[:, seg] = r - Lc.M[b]
                        del Lc
                    dd = b - ml
                    if dd:
                        nmoved += 1
                        a_rot[o:o + K] = (a[o:o + K].to(C128) * torch.exp(lam * dd)).to(a.dtype)
                        j = int(idx[s])
                        new_t = (w0 + int(D.on[s]) + dd) / SR
                        src.notes[j, 2] += new_t - src.notes[j, 1]
                        src.notes[j, 1] = new_t
                        src.cache_a[j] = a_rot[o:o + K].detach().cpu().clone()
                    mv.append(dd / SR * 1e3)
                if nmoved:
                    src.ends = effective_ends(src.notes, np.asarray(src.z.get("sustain_t", np.zeros(0)), float),
                                              np.asarray(src.z.get("sustain_v", np.zeros(0)), float))
            if self.store_on:
                self.store(W, a_rot, t0 - w0)
        if not order or not self.sweep_on:
            return None
        mv = np.array(mv)
        off = (src.notes[idx[order], 1] - src.midi[idx[order], 1]) * 1e3
        self.off_hist.append((self.step_n, len(order), nmoved, float(np.median(np.abs(mv)))))
        return (f"sweep: {len(order)} strikes, {nmoved} moved (|move| median {np.median(np.abs(mv)):.2f} ms, 90 % {np.quantile(np.abs(mv), 0.9):.2f}); "
                f"their offsets from the MIDI now: sd {np.std(off):.2f} ms, at the edge {100 * np.mean(np.abs(off) >= 12.4):.0f} %; {time.perf_counter() - t_:.1f} s")

    def phase_search(self, W, a, src, w0, rand=None):
        """A reading (nothing moved): per searched strike the offset the phases' term and the time prior choose for
        the amplitudes a, and at it the strike's coordinates along its partials' patterns beside the cells' means.
        rand (a generator): each partial's phase replaced by a random one first (the floor). Returns a list of
        (key, velocity, offset in samples, kc [C], f [C] Hz, c [C], n [C])."""
        th, dev = self.th, self.dev
        P, D = W["P"], W["P"].D
        Tw = W["w1"] - W["w0"] if "w1" in W else D.T
        ml, after, lead = self.maxlag, self.after, sc.ATT_LEAD
        idx = np.asarray(W["idx"])
        out = []
        with torch.no_grad():
            sg.apply(P, th, W["var"])
            pc = th._pctx[id(D)]
            sx = ss.ctx(P, W)
            mu = ss.mean_amp(P, th)
            Sg = torch.exp(-0.5 * P.prior.logg).to(C128)
            cs = torch.conj(sx.du) * torch.exp(-0.5 * ss.lg0(P, th))
            nn = torch.complex(th.sig_m[..., 0], th.sig_m[..., 1])
            d = torch.arange(-ml, ml + 1, dtype=torch.float64, device=dev)
            midi_on = np.round(src.midi[idx, 1] * SR).astype(np.int64) - w0
            RN = int(P.st.RISE_N)
            for s in range(D.S):
                if W["cont"][s] or D.on[s] - ml - lead < 0 or D.on[s] + after > D.T - 2 * NM or int(D.key[s]) >= TOP_KEY:
                    continue
                o, K = int(D.off[s]), int(D.K[s])
                cols = P.st.columns(s)[:, RN:RN + 2].to(C128)
                okc = (cols[:, 0].abs() > 0) & (cols[:, 1].abs() > 0)
                one = torch.ones_like(cols[:, 0])
                lam = torch.where(okc, torch.log(torch.where(okc, cols[:, 1], one) / torch.where(okc, cols[:, 0], one)), torch.zeros_like(one))
                uq, inv = torch.unique(pc.kc[o:o + K], return_inverse=True)
                av = a[o:o + K].to(C128)
                if rand is not None:
                    ph = torch.exp(2j * math.pi * torch.rand(len(uq), generator=rand, device=dev, dtype=torch.float64))
                    av = av * ph[inv]
                A = av[:, None] * torch.exp(1j * lam.imag[:, None] * d[None, :])
                X = Sg[o:o + K, None] * (A - mu[o:o + K, None])
                J = 0.5 * torch.real((torch.conj(X) * (P._bQ[s, :K, :K].to(C128) @ X)).sum(0))
                tot = float(D.on[s] - midi_on[s]) + d
                J = J + 0.5 * (tot / self.sig_t) ** 2
                J = torch.where(tot.abs() <= ml, J, torch.full_like(J, float("inf")))
                b = int(torch.argmin(J))
                c = torch.zeros(len(uq), dtype=C128, device=dev).index_add_(0, inv, cs[o:o + K] * A[:, b])
                cnt = torch.zeros(len(uq), dtype=torch.float64, device=dev).index_add_(0, inv, torch.ones(K, dtype=torch.float64, device=dev))
                f = torch.zeros(len(uq), dtype=torch.float64, device=dev).index_add_(0, inv, lam.imag.abs()) / cnt * SR / (2 * math.pi)
                vb = int(pc.vb[o])
                out.append((int(D.key[s]), int(D.vel[s]), b - ml, uq.cpu().numpy(), f.cpu().numpy(), c.cpu().numpy(), nn[uq, vb].cpu().numpy()))
        return out

    def store(self, W, a, lead_len):
        """Each kept strike's coordinates along its partials' patterns (a at the strike's current time)."""
        th = self.th
        P, D, src = W["P"], W["P"].D, W["src"]
        pc = th._pctx[id(D)]
        c = ss.coords(P, th, a)
        nk = len(th.kc)
        key = pc.sid * nk + pc.kc
        uq, inv = torch.unique(key, return_inverse=True)
        val = torch.zeros(len(uq), dtype=C128, device=c.device).index_add_(0, inv, c).cpu().numpy()
        uq = uq.cpu().numpy()
        s_of, kc_of = uq // nk, uq % nk
        vb = pc.vb[torch.as_tensor(D.off[:-1], device=pc.vb.device)].cpu().numpy() if D.S else np.zeros(0, int)
        keep = (~np.asarray(W["cont"])) & (D.on >= lead_len) & (D.on <= D.T - 2 * SR)
        bounds = np.searchsorted(s_of, np.arange(D.S + 1))
        for s in np.nonzero(keep)[0]:
            lo, hi = bounds[s], bounds[s + 1]
            src.sig_n[int(W["idx"][s])] = (kc_of[lo:hi].copy(), int(vb[s]), int(D.vel[s]), int(D.key[s]), val[lo:hi].copy())

    def binvel(self):
        """[n_kc, 16]: each key-partial's bank velocities per bin (nan where the key has fewer)."""
        if self._binvel is None:
            th = self.th
            B = np.full((len(th.kc), ss.NVB), np.nan)
            for i, (k, c) in enumerate(th.kc):
                v = np.array(sorted(x for x in self.models[k].gv if x is not None), float)
                B[i, :len(v)] = v
            self._binvel = B
        return self._binvel

    def em_sig(self, n0=4.0, vw=12.0, nmin=4.0):
        """The means from every stored strike: per (key-partial, bin) the kernel-weighted mean of the coordinates."""
        th = self.th
        kc, vel, val = [], [], []
        for src in self.sources:
            for j, (k_, vb_, v_, key_, x_) in src.sig_n.items():
                kc.append(k_); vel.append(np.full(len(k_), v_)); val.append(x_)
        if not kc:
            return 0, 0.0
        kc, vel, val = np.concatenate(kc), np.concatenate(vel).astype(float), np.concatenate(val)
        B = self.binvel()
        nk = len(th.kc)
        new = np.zeros((nk, ss.NVB), complex)
        cnt = np.zeros((nk, ss.NVB))
        for b in range(ss.NVB):
            bv = B[kc, b]
            okb = np.isfinite(bv)
            if not okb.any():
                continue
            w = np.exp(-0.5 * ((vel[okb] - bv[okb]) / vw) ** 2)
            cnt[:, b] = np.bincount(kc[okb], w, nk)
            new[:, b] = np.bincount(kc[okb], w * val[okb].real, nk) + 1j * np.bincount(kc[okb], w * val[okb].imag, nk)
        m = np.where(cnt >= nmin, new / (cnt + n0), 0.0)
        old = torch.complex(th.sig_m[..., 0], th.sig_m[..., 1]).cpu().numpy()
        with torch.no_grad():
            th.sig_m = torch.as_tensor(np.stack([m.real, m.imag], -1), dtype=F64, device=th.dev)
        on = cnt >= nmin
        return int(on.sum()), float(np.sqrt(np.mean(np.abs(m[on] - old[on]) ** 2))) if on.any() else 0.0

    def sig_line(self):
        th = self.th
        m = torch.complex(th.sig_m[..., 0], th.sig_m[..., 1]).abs().cpu().numpy()
        on = m > 0
        offs = np.concatenate([(s.notes[:, 1] - s.midi[:, 1]) * 1e3 for s in self.sources])
        keys = np.concatenate([s.notes[:, 0] for s in self.sources])
        mv = offs != 0
        aw = th.att_w.detach()
        rms = torch.sqrt((aw ** 2).mean(-1)).cpu().numpy()
        seen = rms > 0
        return (f"means: {int(on.sum())} cells, |n| median {np.median(m[on]) if on.any() else 0:.2f} (90 % {np.percentile(m[on], 90) if on.any() else 0:.2f}); "
                f"the notes' offsets from the MIDI: {100 * np.mean(mv):.0f} % moved, sd {np.std(offs[mv]) if mv.any() else 0:.2f} ms, "
                f"median {np.median(offs[mv]) if mv.any() else 0:+.2f}, at the edge {100 * np.mean(np.abs(offs) >= 12.4):.1f} %; by key under 48 / 48-59 / 60-71 / 72 up: " +
                " / ".join(f"{np.median(offs[mv & (keys >= lo) & (keys < hi)]) if (mv & (keys >= lo) & (keys < hi)).any() else 0:+.2f}"
                           for lo, hi in ((0, 48), (48, 60), (60, 72), (72, 128))) +
                f" ms; the waveform's correction (rms re A's): {int(seen.sum())} (key, node)s, median {np.median(rms[seen]) if seen.any() else 0:.3f}, "
                f"90 % {np.percentile(rms[seen], 90) if seen.any() else 0:.3f}")

    def state(self):
        S = super().state()
        S["notes"] = [s.notes.copy() for s in self.sources]
        S["midi"] = [s.midi.copy() for s in self.sources]
        return S

    def load_state(self, S):
        super().load_state(S)
        if "notes" in S:
            for s, n, m in zip(self.sources, S["notes"], S["midi"]):
                s.notes, s.midi = n.copy(), m.copy()
                s.ends = effective_ends(s.notes, np.asarray(s.z.get("sustain_t", np.zeros(0)), float), np.asarray(s.z.get("sustain_v", np.zeros(0)), float))
                s.cache_a = {}

    # ---- the start from the pass at the MIDI's times
    def bootstrap(self, log, pass_dir=os.path.join(OUT, "pass0"), align="align_soft.npy"):
        th = self.th
        al = np.load(os.path.join(pass_dir, align), allow_pickle=True).item()
        off = {}
        for k, r in al.items():
            if k >= TOP_KEY:
                continue
            for p_, n_, o_ in zip(r["piece"], r["note"], r["off_ms"]):
                off[(int(p_), int(n_))] = float(o_)
        nset = 0
        for pi, src in enumerate(self.sources):
            rec = np.load(os.path.join(pass_dir, f"piece{pi}.npy"), allow_pickle=True).item()
            assert rec["pid"] == src.pid
            notes = src.notes
            D = sg.DesignLite(src.T, notes, notes[:, 2].copy(), self.models, {}, 1e-6, attack=False)
            self.use(src)
            th.attach(D, sc.Ctl(src.z))
            pc = th._pctx[id(D)]
            lg0 = (th.prior_logg(D) - th.pow_off[pc.kc, pc.vb]).detach().cpu().numpy()
            kcm = pc.kc.cpu().numpy()
            vbm = pc.vb.cpu().numpy()
            s_of_note = {int(n): s for s, n in enumerate(D.note_idx)}
            for i, j in enumerate(rec["note"]):
                o_ms = off.get((pi, int(j)))
                if o_ms is None:
                    continue
                s = s_of_note[int(j)]
                k = int(rec["key"][i])
                dq = int(round(o_ms * 1e-3 * SR))
                a = rec["amp"][i] * np.exp(rec["lam"][k] * dq)
                u, du = ss.principal(D, s)
                sl = slice(int(D.off[s]), int(D.off[s + 1]))
                c = np.conj(du) * np.exp(-0.5 * lg0[sl]) * a
                kk = kcm[sl]
                uq = np.unique(kk)
                src.sig_n[int(j)] = (uq, int(vbm[sl][0]), int(D.vel[s]), k, np.array([c[kk == q].sum() for q in uq]))
                src.notes[int(j), 1:3] += dq / SR
                src.cache_a[int(j)] = torch.as_tensor(a).to(torch.complex64)
                nset += 1
            th._pctx.pop(id(D), None)
            src.ends = effective_ends(src.notes, np.asarray(src.z.get("sustain_t", np.zeros(0)), float), np.asarray(src.z.get("sustain_v", np.zeros(0)), float))
        ncell, _ = self.em_sig()
        log(f"   the start from the pass at the MIDI's times: {nset} strikes of keys under {TOP_KEY} placed by their phases; the means set in "
            f"{ncell} (key-partial, velocity bin) cells")
        log("   " + self.sig_line())


def freq_start(th, log, max_net=15.0, max_mad=1.5):
    """The partials' frequencies from the spectral search: per (key, partial) MAESTRO's deviation from rung G's fit
    less the measure's own on Pianoteq against the scaffold, where both are kept with a scatter over pieces under
    max_mad c and the net under max_net c (a larger one is taken for another peak: decision); less the frame (the
    median net at partials 1-4 of keys 48-83: the session's pitch is the pieces' own number); added to the shifts."""
    A = np.load(os.path.join(OUT, "freq", "search.npy"), allow_pickle=True).item()["res"]
    B = np.load(os.path.join(OUT, "freq", "pianoteq.npy"), allow_pickle=True).item()["res"]
    cells, frame = [], []
    for k in A:
        if k not in B:
            continue
        a, b = A[k], B[k]
        ib = {int(c): i for i, c in enumerate(b["kc"])}
        for i, c in enumerate(a["kc"]):
            j = ib.get(int(c))
            if j is None or not (np.isfinite(a["dev"][i]) and np.isfinite(b["dev"][j])):
                continue
            if a["mad"][i] > max_mad or b["mad"][j] > max_mad:
                continue
            net = a["dev"][i] - b["dev"][j]
            cells.append((int(c), net, a["n"][i], k))
            if a["n"][i] <= 4.5 and 48 <= k < 84:
                frame.append(net)
    fr = float(np.median(frame))
    use = [(c, net - fr, n, k) for c, net, n, k in cells if abs(net - fr) <= max_net]
    with torch.no_grad():
        for c, v, n, k in use:
            th.shift[c] += v
    v = np.array([u[1] for u in use]); n = np.array([u[2] for u in use])
    log(f"   the partials' frequencies from the spectral search: {len(use)} of {len(cells)} measured (key, partial)s moved (the frame "
        f"{fr:+.2f} c taken off; nets over {max_net:.0f} c left); |move| median {np.median(np.abs(v)):.2f} c, 90 % {np.percentile(np.abs(v), 90):.2f}; "
        f"partials 1-8: {np.median(np.abs(v[n <= 8])):.2f}, 9-16: {np.median(np.abs(v[(n > 8) & (n <= 16)])):.2f}, 17 up: {np.median(np.abs(v[n > 16])):.2f}")


def make_loop(a, dev, log, out, fit=None, train=True):
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    sources = L.sources_maestro(L.MAESTRO_TRAIN)
    th = L.init_theta_1c(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    rp = rw.RowParams(dev)
    sg.ROWS_USE = ()
    loop = LoopH(sources, th, rp, models, dev, log, out, freeze=not train, seg=(a.seg_lo, a.seg_hi), seed=a.seed, eta=a.eta,
                 em_every=a.em_every, ref_every=a.ref_every, tol=a.tol, kcap=a.kcap)
    drop = L.rows_drop((), False)
    loop.shared = [n for n in loop.shared if n not in drop]
    S0 = torch.load(fit or a.init_from, weights_only=False)
    meta = S0.get("meta") or {}
    L.PathStep.PER_REGISTER = {"register": True, "split": "split"}.get(meta.get("path_blocks", "joint"), False)
    loop.load_state(S0)
    loop.meta = {"rung": "H", "rows_use": (), "no_phi": bool(meta.get("no_phi", False)), "init_from": a.init_from,
                 "path_blocks": meta.get("path_blocks", "joint"), "inner": "own"}
    return models, sources, th, rp, loop, S0


def cmd_train(a):
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    out = a.out
    os.makedirs(out, exist_ok=True)
    log = L.logger(os.path.join(out, "log.txt"))
    models, sources, th, rp, loop, S0 = make_loop(a, dev, log, out)
    loop.step_n, loop.hist = 0, []
    loop.rng = np.random.default_rng(a.seed + 2000)
    log(f"== rung H: the strike's signature and its time, from {a.init_from} ({S0['step']} steps); {len(sources)} pieces, "
        f"{loop.n_total / SR / 60:.1f} min; rows none; segments {a.seg_lo:.0f}-{a.seg_hi:.0f} s; the sweep {'on' if a.times else 'off'}, the phases' "
        f"term {'on' if a.phase else 'off'}, the waveform's correction {'on' if a.wave else 'off'} (rate {a.lr_w}); the frequencies' start "
        f"{'on' if a.freq else 'off'}; budget {a.minutes:.0f} min ==")
    if a.resume and os.path.exists(os.path.join(out, "ckpt.pt")):
        loop.load(os.path.join(out, "ckpt.pt"))
        log(f"   resumed at step {loop.step_n}")
    else:
        if a.freq:
            freq_start(th, log)
        if a.boot:
            loop.bootstrap(log)
    L.load_refs(sources, os.path.join(os.path.dirname(a.init_from), "refs.pt"), log)
    if a.refresh:
        # the references under the start's numbers: the blocks at the new frequencies and times (rung G's left the
        # solves at 300-480 iterations), kappa's map with the means' energy
        t_ = time.perf_counter()
        for src in sources:
            loop.use(src)
            sg.refresh_reference(src, th, models, rp, dev, want_E=True, want_blocks=True)
        log(f"   the references refreshed under the start's numbers: {time.perf_counter() - t_:.0f} s")
    loop.sweep_on, loop.use_phase = bool(a.times), bool(a.phase)
    loop.data_w = a.data_w
    if a.wave:
        loop.lr["att_w"] = a.lr_w
        loop.shared.append("att_w")
    old = loop.opt
    loop.opt = AdamG(loop.lr)
    loop.opt.m, loop.opt.v, loop.opt.t = old.m, old.v, old.t
    loop.opt.loop = loop
    extra = lambda lp: L.report_1c(lp.th).replace("from the truth", "from the scaffold") + "\n      " + lp.sig_line()
    evals = L.eval_windows(sources)
    ev0 = L.evaluate(loop, evals)
    log(f"   evaluation windows (25 s at 40 % of each piece): " + " ".join(f"{v:+.4f}" for v in ev0) + f" bits/sample (mean {np.mean(ev0):+.4f})")
    # the EM of the means rides on the strike powers' (every em_every steps)
    em_prev = loop.em_update

    def em_both(n0=3.0):
        r = em_prev(n0)
        nc, mvd = loop.em_sig()
        log(f"      EM of the means: {nc} cells, rms move {mvd:.3f} (units of the prior's deviation)")
        return r
    loop.em_update = em_both
    L.train(loop, a.minutes, evals, stop_rel=0.0, stop_steps=50, eval_every=a.eval_every, extra=extra, min_steps=10 ** 9)
    log("   " + L.summary_line(loop))
    log("   " + extra(loop))
    loop.save("fit.pt")
    L.save_refs(sources, os.path.join(out, "refs.pt"))
    np.save(os.path.join(out, "times.npy"), {s.pid: {"midi": s.midi, "notes": s.notes} for s in sources}, allow_pickle=True)
    log(f"   saved {os.path.join(out, 'fit.pt')}, refs.pt and times.npy")


def cmd_level(a):
    """The residual by cell (stage2_level's table) on the training pieces' evaluation windows, the rows out of the
    weights, log kappa as given: G = rung G's fit at the MIDI's times (the reading on record), Gfreq = the same with
    the partials' frequencies from the spectral search, H = this run's fit at its times."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    os.makedirs(a.out, exist_ok=True)
    log = L.logger(os.path.join(a.out, "level_log.txt"))
    for cfg in a.configs.split(","):
        fit = os.path.join(a.out, "fit.pt") if cfg == "H" else a.init_from
        label = {"G": "rung G's fit, the MIDI's times", "Gfreq": "rung G's fit with the searched frequencies, the MIDI's times",
                 "H": "rung H's fit, its times"}[cfg]
        models, sources, th, rp, loop, S0 = make_loop(a, dev, log, a.out, fit=fit, train=False)
        L.load_refs(sources, os.path.join(os.path.dirname(fit), "refs.pt"), log)
        log(f"== {label}: rows none, log kappa {'the fit' + chr(39) + 's' if a.kappa is None else a.kappa} ==")
        if cfg == "Gfreq":
            freq_start(th, log)
        if a.kappa is not None:
            th.log_kappa = torch.full_like(th.log_kappa, a.kappa)
        loop.sweep_on = False
        SL.run_set(loop, L.eval_windows(sources), log, label, maxw=a.maxw)
        del loop, th, rp, sources
        gc.collect()
        torch.cuda.empty_cache()


def win_bits(loop, src, w0, t0, w1, sweep=False, search=None):
    """The window's objective (bits per sample of the segment given its lead) at the solved amplitudes; sweep: the
    pass over its strikes after (the notes moved); search: a list that gets the phase_search of the full window's
    solve (and of the same with random phases)."""
    th, dev = loop.th, loop.dev
    loop.use(src)
    full, lead = loop.build_pair(src, w0, t0, w1)
    sg.window_setup(full, th, dev)
    af, inf = loop.solve(full)
    with torch.no_grad():
        v = float(sum(sg.wparts(full["P"], af, th, full["var"]).values()))
        n = sg.ncoef(full["P"])
        if lead is not None:
            sg.window_setup(lead, th, dev)
            al, _ = loop.solve(lead)
            v -= float(sum(sg.wparts(lead["P"], al, th, lead["var"]).values()))
            n -= sg.ncoef(lead["P"])
    loop.cache(full, af)
    if search is not None:
        sm = search["sig_m"]
        keep, th.sig_m = th.sig_m, sm
        search["real"] += loop.phase_search(full, af, src, w0)
        search["rand"] += loop.phase_search(full, af, src, w0, rand=search["gen"])
        th.sig_m = keep
    info = loop.post(full, af, src, w0, t0, w1) if sweep else None
    sg.drop_window(full, th)
    if lead is not None:
        sg.drop_window(lead, th)
    gc.collect()
    torch.cuda.empty_cache()
    return v / (n * math.log(2)), info


def share_table(recs, log, label):
    """Of the strikes' power along their partials' patterns, the part the cells' means account for:
    1 - sum |c - n|^2 / sum |c|^2 over (strike, partial) with a mean, by the partial's frequency and the key."""
    if not recs:
        return
    key = np.concatenate([np.full(len(r[3]), r[0]) for r in recs])
    f = np.concatenate([r[4] for r in recs])
    c = np.concatenate([r[5] for r in recs])
    n = np.concatenate([r[6] for r in recs])
    has = np.abs(n) > 0
    sh = lambda m: 100 * (1 - np.sum(np.abs(c[m] - n[m]) ** 2) / max(np.sum(np.abs(c[m]) ** 2), 1e-300)) if m.any() else float("nan")
    off = np.array([r[2] for r in recs]) / SR * 1e3
    log(f"      {label}: {len(recs)} strikes, {int(has.sum())} (strike, partial)s with a mean of {len(has)}; the share of their power the "
        f"means account for: all {sh(has):+.0f} %; partials under 1 kHz {sh(has & (f < 1000)):+.0f} %, 1-3 kHz {sh(has & (f >= 1000) & (f < 3000)):+.0f} %, "
        f"over 3 kHz {sh(has & (f >= 3000)):+.0f} %; keys under 48 {sh(has & (key < 48)):+.0f} %, 48-59 {sh(has & (key >= 48) & (key < 60)):+.0f} %, "
        f"60-71 {sh(has & (key >= 60) & (key < 72)):+.0f} %, 72-83 {sh(has & (key >= 72)):+.0f} %; the offsets chosen: sd {np.std(off):.2f} ms")


def held_loop(a, dev, log, fit, minutes):
    """The held-out piece (stage2_reads.held_source: the first 150 s) under a fit: its per-piece numbers (noise,
    gains, pitch) warm from rung G's held-out reading, fitted for `minutes` on segments of its first 60 s with
    everything else fixed (the means and the waveform's correction off: they are what is read after), then its
    references under them."""
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    sc.CtxStrikes.RISE_N = int(round(1e-3 * SR))
    models, damp = r1.load_bank()
    src = R.held_source()
    th = L.init_theta_1c(models, damp, dev)
    th.pitch = torch.zeros((), dtype=F64, device=dev)
    rp = rw.RowParams(dev)
    S = R.load_state(fit, th, rp, [], dev)
    sg.ROWS_USE = ()
    loop = LoopH([src], th, rp, models, dev, log, a.out, freeze=True)
    ps = torch.load("runs/two_stage/rungG/heldout/ckpt.pt", weights_only=False)["pieces"][0]
    assert ps["pid"] == src.pid, (ps["pid"], src.pid)
    src.pp = {n: ps[n].to(dev) for n in L.PER_PIECE}
    sig_m, att_w = th.sig_m, th.att_w
    th.sig_m, th.att_w = torch.zeros_like(sig_m), torch.zeros_like(att_w)
    t_ = time.perf_counter()
    loop.use(src)
    sg.refresh_reference(src, th, models, rp, dev, want_blocks=False)
    sg.refresh_reference(src, th, models, rp, dev)
    loop.shared = []
    loop.fit_path, loop.fit_em = False, False
    loop.sweep_on, loop.store_on = False, False
    loop.window = {src.pid: (0, int(R.HELD_FIT * SR) // NM * NM)}
    if minutes > 0:
        quiet = L.logger(os.path.join(a.out, "held_fit_log.txt"))
        loop.log = quiet
        L.train(loop, minutes, [], eval_every=10 ** 9, min_steps=10 ** 9)
        loop.log = log
        loop.use(src)
        sg.refresh_reference(src, th, models, rp, dev)
    pp = src.pp
    log(f"   held out {src.pid[-24:]} (first {R.HELD_CROP:.0f} s, {len(src.notes)} strikes) under {fit}: per-piece numbers warm from rung G's "
        f"held-out reading, fitted {loop.step_n} steps on [0, {R.HELD_FIT:.0f}) s; gains {20 * np.log10(float(pp['gain'][0])):+.2f}/"
        f"{20 * np.log10(float(pp['gain'][1])):+.2f} dB, pitch {float(pp['pitch']):+.2f} c; with its references {time.perf_counter() - t_:.0f} s")
    th.sig_m, th.att_w = sig_m, att_w
    return models, src, th, rp, loop


def cmd_reads(a):
    """What each part buys, at the run's fit. On the training pieces' evaluation windows: the objective as trained,
    with the means off, with the waveform's correction off, and with the means on at the MIDI's times. On the
    held-out piece (three windows after the slice its per-piece numbers are fitted on): the objective with neither,
    with the means at the MIDI's times, with the means after the strikes are placed by their phases (one pass from
    amplitudes solved without the means, one with), and with the waveform's correction too; and of the held-out
    strikes' power along the partials' patterns the share the means account for (amplitudes solved without the means,
    each strike at the offset its phases choose), beside the same with every partial's phase random."""
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(a.out, "reads_log.txt"))
    fit = os.path.join(a.out, "fit.pt")
    zero = lambda t: torch.zeros_like(t)
    if "train" in a.what:
        models, sources, th, rp, loop, S0 = make_loop(a, dev, log, a.out, fit=fit, train=False)
        L.load_refs(sources, os.path.join(a.out, "refs.pt"), log)
        loop.store_on = False
        evals = L.eval_windows(sources)
        sig_m, att_w = th.sig_m, th.att_w
        found = [s.notes.copy() for s in sources]
        fends = [s.ends.copy() for s in sources]
        log(f"== the training pieces' evaluation windows under {fit} ({S0['step']} steps): bits per sample ==")
        def run(label, sm, aw, midi=False, search=None):
            th.sig_m, th.att_w = sm, aw
            for s, n_, e_ in zip(sources, found, fends):
                s.cache_a = {}
                if midi:
                    s.notes = s.midi.copy()
                    s.ends = effective_ends(s.notes, np.asarray(s.z.get("sustain_t", np.zeros(0)), float), np.asarray(s.z.get("sustain_v", np.zeros(0)), float))
                else:
                    s.notes, s.ends = n_.copy(), e_.copy()
            v = [win_bits(loop, *w, search=search)[0] for w in evals]
            log(f"   {label:58s} " + " ".join(f"{x:+.4f}" for x in v) + f"  (mean {np.mean(v):+.4f})")
            return v
        run("as trained (means, found times, the waveform's correction)", sig_m, att_w)
        run("the waveform's correction off", sig_m, zero(att_w))
        run("the means on, the MIDI's times, the correction off", sig_m, zero(att_w), midi=True)
        srch = {"sig_m": sig_m, "real": [], "rand": [], "gen": torch.Generator(device=dev).manual_seed(5)}
        run("the means off, the correction off (found times)", zero(sig_m), zero(att_w), search=srch)
        share_table(srch["real"], log, "the training windows' strikes (their own means: optimistic)")
        share_table(srch["rand"], log, "the same with every partial's phase random (the floor)")
        th.sig_m, th.att_w = sig_m, att_w
        del loop, th, rp, sources
        gc.collect()
        torch.cuda.empty_cache()
    if "held" in a.what:
        models, src, th, rp, loop = held_loop(a, dev, log, fit, a.held_minutes)
        loop.store_on, loop.sweep_on = False, True
        loop.window = None
        q = lambda t: int(t * SR) // NM * NM
        wins = [(src, L.lead_w0(src, q(t) - L.LEAD, q(t)), q(t), q(t + 25.0)) for t in R.HELD_AT]
        sig_m, att_w = th.sig_m, th.att_w
        midi, mends = src.notes.copy(), src.ends.copy()
        log(f"== the held-out piece's windows at " + ", ".join(f"{t:.0f}" for t in R.HELD_AT) + " s (25 s each): bits per sample ==")
        def line(label, v):
            log(f"   {label:58s} " + " ".join(f"{x:+.4f}" for x in v) + f"  (mean {np.mean(v):+.4f})")
        th.sig_m, th.att_w = zero(sig_m), zero(att_w)
        srch = {"sig_m": sig_m, "real": [], "rand": [], "gen": torch.Generator(device=dev).manual_seed(5)}
        base = [win_bits(loop, *w, search=srch)[0] for w in wins]
        line("the means off, the correction off, the MIDI's times", base)
        share_table(srch["real"], log, "the held-out strikes against the trained means")
        share_table(srch["rand"], log, "the same with every partial's phase random (the floor)")
        th.sig_m = sig_m
        src.cache_a = {}
        line("the means on, the MIDI's times", [win_bits(loop, *w)[0] for w in wins])
        # the strikes placed by their phases: a pass from the amplitudes solved without the means, then one with
        infos = []
        for w in wins:
            src.cache_a = {}
            th.sig_m = zero(sig_m)
            loop.use(src)
            full, lead = loop.build_pair(*w)
            sg.window_setup(full, th, dev)
            af, _ = loop.solve(full)
            th.sig_m = sig_m
            infos.append(loop.post(full, af, *w))
            sg.drop_window(full, th)
            if lead is not None:
                sg.drop_window(lead, th)
            gc.collect()
            torch.cuda.empty_cache()
            _, i2 = win_bits(loop, *w, sweep=True)
            infos.append(i2)
        for i_ in infos:
            log(f"      {i_}")
        src.cache_a = {}
        line("the means on, the strikes placed by their phases", [win_bits(loop, *w)[0] for w in wins])
        th.att_w = att_w
        src.cache_a = {}
        line("the same with the waveform's correction", [win_bits(loop, *w)[0] for w in wins])
        th.sig_m = zero(sig_m)
        src.cache_a = {}
        line("the correction alone (the means off)", [win_bits(loop, *w)[0] for w in wins])
        th.sig_m = sig_m
        torch.save({"pp": {n: v.cpu() for n, v in src.pp.items()}, "notes": src.notes, "midi": midi}, os.path.join(a.out, "held.pt"))
        log(f"   saved the held-out piece's numbers and times: {os.path.join(a.out, 'held.pt')}")


def player_h(th, src, notes, models, dev, mean=True, seed=91):
    """stage2_reads.player_x with the strike's mean: per strike the table's take at the nearest recorded velocity
    scaled per partial by the strike prior's power (now the power about the mean) plus the mean (decision: the take
    stands for the prior's draw about the mean); the attack residual with its band gains and the learned correction.
    notes: the notes played (the MIDI's)."""
    import grown_modal as gm
    notes = np.asarray(notes, float)
    T = src.T_data
    ctl = sc.Ctl(src.z)
    D = sg.DesignLite(T, notes, notes[:, 2].copy(), models, {}, 1e-6, attack=False)
    tabs = {k: gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=sc.ATT_TABLES), k) for k in np.unique(D.key)}
    rng = np.random.default_rng(seed)
    A = np.zeros(D.N, complex)
    U = np.zeros(D.N, complex)
    for s_ in range(D.S):
        k = int(D.key[s_])
        a_, _ = gm.strike_for(models[k], tabs[k], float(D.vel[s_]), take=int(rng.integers(0, 3)))
        A[D.off[s_]:D.off[s_ + 1]] = a_[D.kd[k]["order"]]
        U[D.off[s_]:D.off[s_ + 1]] = ss.principal(D, s_)[0]
    dmp = {k: float(np.exp(float(th.log_damp[th.kidx[k]]))) for k in models}
    st = sc.CtxStrikes(D, notes, ctl, dev, F64, damp=dmp)
    th.attach(D, ctl)
    att = sg.AttackWavesCached(D, dev, F64)
    att._th = th
    with torch.no_grad():
        th.apply_strikes(st)
        pc = th._pctx[id(D)]
        lg = th.prior_logg(D)
        amp = torch.as_tensor(A, device=dev) * torch.exp(0.5 * lg).to(C128)
        if mean:
            n = th.sig_m[pc.kc, pc.vb]
            amp = amp + torch.exp(0.5 * (lg - th.pow_off[pc.kc, pc.vb])) * torch.as_tensor(U, device=dev) * torch.complex(n[:, 0], n[:, 1])
        x = st.synth(amp)
        x = x + att.synth(th.att_logg, th.kidx).to(x.dtype)
    th._pctx.pop(id(D), None)
    return x


def cmd_listen(a):
    """The listening set: per passage the recording, the resynthesis (rung H's fit, the amplitudes solved from the
    data), rung G's player and rung H's player (both from the MIDI alone, at the MIDI's times), under shuffled
    letters, one common gain per passage."""
    import itertools
    import soundfile as sf
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    log = L.logger(os.path.join(a.out, "listen_log.txt"))
    outdir = "samples/rungH_strike"
    os.makedirs(outdir, exist_ok=True)
    n_clip = int(20 * SR)
    fit = os.path.join(a.out, "fit.pt")
    out = []

    damp0 = r1.load_bank()[1]

    def players(th, src, gain, t0, models):
        # rung G's player: its theta and path, the piece's gain and pitch as rung G fitted them
        thG = L.init_theta_1c(models, damp0, dev)
        SG = R.load_state(a.init_from, thG, rw.RowParams(dev), [], dev)
        psG = [ps for ps in SG["pieces"] if ps["pid"] == src.pid]
        psG = psG[0] if psG else torch.load("runs/two_stage/rungG/heldout/ckpt.pt", weights_only=False)["pieces"][0]
        assert psG["pid"] == src.pid
        thG.log_noise, thG.gain, thG.pitch = psG["log_noise"].to(dev), psG["gain"].to(dev), psG["pitch"].to(dev)
        xg = player_h(thG, src, src.midi, models, dev, mean=False)
        pg = R.through_path(thG.h, thG.gain, xg, src.T_data)[:, t0:t0 + n_clip].astype(np.float64)
        del xg, thG
        torch.cuda.empty_cache()
        xh = player_h(th, src, src.midi, models, dev, mean=True)
        phc = R.through_path(th.h, gain, xh, src.T_data)[:, t0:t0 + n_clip].astype(np.float64)
        del xh
        torch.cuda.empty_cache()
        aw = th.att_w                                      # the same without the waveform's correction
        th.att_w = torch.zeros_like(aw)
        try:
            xh = player_h(th, src, src.midi, models, dev, mean=True)
        finally:
            th.att_w = aw
        ph = R.through_path(th.h, gain, xh, src.T_data)[:, t0:t0 + n_clip].astype(np.float64)
        del xh
        torch.cuda.empty_cache()
        return pg, ph, phc

    models, sources, th, rp, loop, S0 = make_loop(a, dev, log, a.out, fit=fit, train=False)
    L.load_refs(sources, os.path.join(a.out, "refs.pt"), log)
    loop.store_on = False
    log(f"== the listening set -> {outdir} ({fit}, {S0['step']} steps) ==")
    evals = L.eval_windows(sources)
    for i in (1, 3):
        src, w0, t0, w1 = evals[i]
        loop.use(src)
        m, y, lvl = SL.solved_clip(loop, src, w0, t0, w1, n_clip, log, maxiter=1500)
        pg, ph, phc = players(th, src, src.pp["gain"], t0, models)
        out.append((f"train{i}", f"MAESTRO {src.pid}, {t0 / SR:.1f}-{t0 / SR + 20:.1f} s (a training piece); the resynthesis leaves "
                    f"{lvl:+.1f} dB re the recording", {"recording": y, "resynthesis": m, "player G": pg, "player H": ph, "player H+c": phc}))
    del loop, th, rp, sources
    gc.collect()
    torch.cuda.empty_cache()
    hp = os.path.join(a.out, "held.pt")
    if os.path.exists(hp):
        models, src, th, rp, loop = held_loop(a, dev, log, fit, 0.0)
        Hs = torch.load(hp, weights_only=False)
        src.pp = {n: v.to(dev) for n, v in Hs["pp"].items()}
        src.notes = Hs["notes"].copy()
        src.midi = Hs["midi"].copy()
        src.ends = effective_ends(src.notes, np.asarray(src.z.get("sustain_t", np.zeros(0)), float), np.asarray(src.z.get("sustain_v", np.zeros(0)), float))
        loop.use(src)
        sg.refresh_reference(src, th, models, rp, dev)
        loop.store_on, loop.window = False, None
        q = lambda t: int(t * SR) // NM * NM
        t0 = q(R.HELD_AT[1])
        w0, w1 = L.lead_w0(src, t0 - L.LEAD, t0), q(R.HELD_AT[1] + 25.0)
        m, y, lvl = SL.solved_clip(loop, src, w0, t0, w1, n_clip, log, maxiter=1500)
        pg, ph, phc = players(th, src, src.pp["gain"], t0, models)
        out.append(("held", f"MAESTRO {src.pid}, {t0 / SR:.1f}-{t0 / SR + 20:.1f} s (held out: only its noise, gains and pitch fitted, on its "
                    f"first 60 s); the resynthesis leaves {lvl:+.1f} dB re the recording", {"recording": y, "resynthesis": m, "player G": pg, "player H": ph, "player H+c": phc}))
    names = ("recording", "resynthesis", "player G", "player H", "player H+c")
    perms = list(itertools.permutations(range(5)))
    np.random.default_rng(int.from_bytes(os.urandom(4), "little")).shuffle(perms)
    key = []
    lv = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-30)
    for q_, (stem, desc, clips) in enumerate(out):
        g = 10 ** (-1 / 20) / max(np.abs(c).max() for c in clips.values())
        key.append(f"{stem}: {desc}")
        for letter, j in zip("ABCDE", perms[q_]):
            n = names[j]
            fn = f"{stem}_{letter}.wav"
            sf.write(os.path.join(outdir, fn), (clips[n] * g).T, SR, subtype="PCM_16")
            line = f"   {fn}: {n}; level {lv(clips[n]) - lv(clips['recording']):+.1f} dB re the recording"
            key.append(line)
            log(line + f"; the passage's gain {20 * np.log10(g):+.1f} dB")
    open(os.path.join(outdir, "key.txt"), "w").write(
        "Rung H's listening set (2026-12-04): per passage five versions under shuffled letters; one common gain per passage (its "
        "loudest clip's peak at -1 dBFS); no added floor; 24 kHz 16-bit WAV, stereo, 20 s.\n"
        "recording: MAESTRO's audio.\n"
        "resynthesis: rung H's model at the amplitudes solved from the data itself (not a player).\n"
        "player G: from the MIDI alone under rung G's numbers (the table's takes scaled by the session's strike powers).\n"
        "player H: from the MIDI alone under rung H's numbers: each strike the key's mean learned from the music plus the "
        "table's take scaled to the power about it, the attack waveform without the learned correction; at the MIDI's times.\n"
        "player H+c: player H with the attack waveform's learned correction.\n\n" + "\n".join(key) + "\n")
    log(f"   written: {len(out) * 5} clips in {outdir} and key.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--init_from", default="runs/two_stage/rungG/fit.pt")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--seg_lo", type=float, default=20.0)
    ap.add_argument("--seg_hi", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eta", type=float, default=0.3)
    ap.add_argument("--em_every", type=int, default=40)
    ap.add_argument("--ref_every", type=int, default=60)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--kcap", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--times", type=int, default=1)
    ap.add_argument("--phase", type=int, default=1)
    ap.add_argument("--wave", type=int, default=1)
    ap.add_argument("--boot", type=int, default=1)
    ap.add_argument("--freq", type=int, default=1)
    ap.add_argument("--refresh", type=int, default=1)
    ap.add_argument("--lr_w", type=float, default=0.02)
    ap.add_argument("--data_w", type=float, default=0.0)
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--configs", default="G,H")
    ap.add_argument("--maxw", type=int, default=0)
    ap.add_argument("--what", default="train,held")
    ap.add_argument("--held_minutes", type=float, default=3.0)
    a = ap.parse_args()
    {"train": cmd_train, "level": cmd_level, "reads": cmd_reads, "listen": cmd_listen}[a.cmd](a)


if __name__ == "__main__":
    main()

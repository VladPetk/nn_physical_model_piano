"""Stage 2's context rows (the plan's 2, "Context"; the night brief's rung 5), on top of pianonn/stage2.py.

The strikes' columns with the dampers and the pedal (CtxStrikes): every strike has one run of rows (blocks of 1024
from its onset). Per row b: the sustain pedal's value c_b (CC64 at the row's middle), the sostenuto latch, the
damper's rate delta_b, and whether the generic pedal decay applies. A mode's column is

    phi_j(tau) = exp(lam_j tau - (phi_kc - 1) rate_j n_ped(tau) - D(tau)),   D(tau) = int_er^tau delta(t) dt

with n_ped the samples spent under the pedal before tau, er the key's release plus the register's landing delay, and
delta piecewise constant per row:

    delta_b = damp_k d_r(c_b) (1 - latch_b) + level_r lvl_b 4 d_r(c_b) (1 - d_r(c_b))     (after er)
    d_r(c) = 1 - sigmoid((c - c0_r) / w_r)                     (1 with the pedal up, 0 with it down)

lvl_b the strike's own level in the row from the previous solve (fixed within a step: the plan's fixed-point step).
Within a row, delta enters as an envelope exp(-delta_b max(t - s_b, 0)) on the synthesized block (it is the same for
every mode of a key), and the pedal's factor through a second basis. The cuts (80 dB) follow the cumulative decay at
the layout's parameters; the layout is rebuilt between steps, not differentiated.
"""

import math
import numpy as np
import torch

from . import grown_ctx as gc, stage2 as st2

SR = st2.SR
BLK = st2.BLK
NREG = st2.NREG
CUT = gc.CUT


def step_value(ev_t, ev_v, t):
    """A controller's value at times t (seconds): the last event's value at or before t, 0 before the first."""
    ev_t, ev_v = np.asarray(ev_t, float), np.asarray(ev_v, float)
    if len(ev_t) == 0:
        return np.zeros_like(np.asarray(t, float))
    i = np.searchsorted(ev_t, t, side="right") - 1
    return np.where(i >= 0, ev_v[np.clip(i, 0, None)], 0.0)


def sostenuto_latch(notes, sos_t, sos_v):
    """Per note, the intervals (s) during which its damper is latched up: the key held when CC66 goes to 64 or more,
    until it goes under."""
    sos_t, sos_v = np.asarray(sos_t, float), np.asarray(sos_v, float)
    down = sos_v >= 64
    iv = []
    i = 0
    while i < len(sos_t):
        if down[i] and (i == 0 or not down[i - 1]):
            j = i + 1
            while j < len(sos_t) and down[j]:
                j += 1
            iv.append((sos_t[i], sos_t[j] if j < len(sos_t) else np.inf))
            i = j
        else:
            i += 1
    out = []
    for k, a, b, v in notes:
        out.append([(s, e) for s, e in iv if a <= s < b])
    return out


class Ctl:
    """A piece's controllers: CC64, CC66, CC67 as event lists (seconds), from a MIDI npz (or zeros)."""

    def __init__(self, z=None):
        g = (lambda k: np.asarray(z[k], float)) if z is not None else (lambda k: np.zeros(0))
        self.sus_t, self.sus_v = g("sustain_t"), g("sustain_v")
        self.sos_t, self.sos_v = g("sostenuto_t"), g("sostenuto_v")
        self.soft_t, self.soft_v = g("soft_t"), g("soft_v")


NCHEB = 20
XCHEB = 8.0          # rows damped throughout whose x = delta psi BLK exceeds this are made per mode directly


def cheb_exp(x, M=NCHEB, nterms=24):
    """[M, ...]: the Chebyshev coefficients of exp(-x u) on u in [0, 1) (v = 2u - 1): c_m = exp(-x/2) e_m (-1)^m
    I_m(x/2), e_0 = 1, e_m = 2 (the generating function of the modified Bessel functions); float64, differentiable.
    Truncation at M = 20: see XCHEB (checked in scripts/stage2_rung5_dampers.py psi)."""
    z = x / 2
    q = z / 2
    q2 = q * q
    out = []
    qm = torch.ones_like(z)
    fm = 1.0
    for m in range(M):
        if m > 0:
            qm = qm * q
            fm *= m
        term = qm / fm
        acc = term
        for k in range(1, nterms):
            term = term * q2 / (k * (k + m))
            acc = acc + term
        out.append(torch.exp(-z) * (1.0 if m == 0 else 2.0) * (-1.0) ** m * acc)
    return torch.stack(out)


class CtxStrikes(st2.Strikes):
    """The strikes' columns with the damper row and the generic pedal decay. Built from a grown_ctx.Design made with
    no damping (its te = BIG; its own cuts are replaced here). notes [N, 4] seconds (as given to the Design, the
    same order), ctl: Ctl. dparams: the layout's damper parameters {key: damp 1/s}, c0 [8], w [8], delay [8] s."""

    def __init__(self, D, notes, ctl, dev, dtype=torch.float32, damp=None, c0=None, w=None, delay=None, phi=None, psi=None):
        self.D, self.dev, self.dtype = D, dev, dtype
        self.cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.T, self.S, self.N = D.T, D.S, D.N
        self.keys = sorted(D.kd)
        self.reg = np.array([st2.reg_of(k) for k in D.key])
        self.ar = torch.arange(BLK, dtype=torch.float64, device=dev)
        notes = np.asarray(notes, float)[D.note_idx]
        self.notes = notes
        self.ctl = ctl
        self.off_s = np.round(notes[:, 2] * SR).astype(np.int64) - D.on                 # key release, samples after onset
        self.latch = sostenuto_latch(notes, ctl.sos_t, ctl.sos_v)
        self.base = {k: (D.kd[k]["f"].copy(), D.kd[k]["rate"].copy(), D.kd[k]["cluster"].copy()) for k in self.keys}
        self.lay = {"damp": dict(damp or {}), "c0": np.full(NREG, 64.0) if c0 is None else np.asarray(c0, float),
                    "w": np.full(NREG, 4.0) if w is None else np.asarray(w, float),
                    "delay": np.zeros(NREG) if delay is None else np.asarray(delay, float),
                    "phi": phi or {}, "psi": psi or {}}
        self.lvl = None
        self.build_layout()
        self._p = None
        self.set_lam({k: torch.as_tensor(D.kd[k]["lam"], device=dev) for k in self.keys})

    # ---- the layout
    def row_controls(self, s, nb):
        """Per row of strike s (nb rows): CC64 at the middle, the latch flag."""
        on = int(self.D.on[s])
        tm = (on + (np.arange(nb) + 0.5) * BLK) / SR
        c = step_value(self.ctl.sus_t, self.ctl.sus_v, tm)
        la = np.zeros(nb, bool)
        for a, b in self.latch[s]:
            la |= (tm >= a) & (tm < b)
        return c, la

    @staticmethod
    def d_of(c, c0, w):
        return 1.0 - 1.0 / (1.0 + np.exp(-(c - c0) / w))

    def build_layout(self):
        D, lay = self.D, self.lay
        self.rows = []                                       # per strike: dict of per-row numpy arrays
        L = np.zeros(D.N, np.int64)
        for s in range(D.S):
            k = int(D.key[s])
            r = int(self.reg[s])
            d = D.kd[k]
            rate = d["rate"]                                 # 1/s, sorted order
            room = max(D.T - int(D.on[s]), 0)
            er = float(self.off_s[s]) + lay["delay"][r] * SR
            dk = float(lay["damp"].get(k, 0.0)) / SR
            phi = lay["phi"].get(k)
            phi = np.ones(len(rate)) if phi is None else np.asarray(phi, float)
            psi = lay.get("psi", {}).get(k)
            psi = np.ones(len(rate)) if psi is None else np.asarray(psi, float)
            # grow rows until every mode is cut or the piece ends
            nb_max = -(-room // BLK)
            nb = min(nb_max, 64)
            while True:
                c, la = self.row_controls(s, nb)
                tau = np.arange(nb) * BLK
                sb = np.clip(er - tau, 0.0, BLK)
                dl = dk * self.d_of(c, lay["c0"][r], lay["w"][r]) * (~la)
                ped = c >= 64
                x = dl * (BLK - sb)
                Dcum = np.concatenate([[0.0], np.cumsum(x)])           # D at the start of each row, and after the last
                nped = np.concatenate([[0.0], np.cumsum(ped * BLK)])
                # cumulative decay (nepers) at the end of each row, per mode
                ends = (rate[None, :] / SR) * ((np.arange(nb) + 1)[:, None] * BLK + (phi - 1)[None, :] * nped[1:, None]) + Dcum[1:, None] * psi[None, :]
                done = ends >= CUT
                if done[-1].all() or nb >= nb_max:
                    break
                nb = min(nb_max, nb * 2)
            first = np.where(done.any(0), np.argmax(done, 0), nb - 1)
            Ls = np.minimum((first + 1) * BLK, room)
            L[D.off[s]:D.off[s + 1]] = Ls
            nbs = int(-(-Ls.max() // BLK)) if len(Ls) else 0
            self.rows.append({"nb": nbs, "c": c[:nbs], "latch": la[:nbs], "sb": sb[:nbs], "ped": ped[:nbs], "er": er,
                              "er_rel": (er - tau)[:nbs]})
        self.L = L
        self._batches()

    def _batches(self):
        D, dev = self.D, self.dev
        T_ = lambda v, dt=torch.int64: torch.as_tensor(np.ascontiguousarray(v), dtype=dt, device=dev)
        self.batches = []
        for k in self.keys:
            sk = np.nonzero(D.key == k)[0]
            sk = np.array([s for s in sk if self.rows[s]["nb"] > 0], np.int64)
            if not len(sk):
                continue
            K = D.kd[k]["K"]
            nb = np.array([self.rows[s]["nb"] for s in sk])
            roff = np.concatenate([[0], np.cumsum(nb)])
            rstrike = np.repeat(np.arange(len(sk)), nb)
            rb = np.arange(roff[-1]) - roff[:-1][rstrike]
            rtau = rb * BLK
            Lg = np.stack([self.L[D.off[x]:D.off[x] + K] for x in sk])
            mask = Lg[rstrike] > rtau[:, None]
            n = Lg.max(1)
            valid = np.clip(n[rstrike] - rb * BLK, 0, BLK)
            cat = lambda key: np.concatenate([self.rows[s][key] for s in sk])
            self.batches.append({
                "key": k, "reg": st2.reg_of(k), "nrows": int(roff[-1]), "ns": len(sk), "strikes": T_(sk),
                "cols": T_(D.off[sk][:, None] + np.arange(K)[None, :]), "rs": T_(rstrike), "first": T_(roff[:-1][rstrike]),
                "rtau": T_(rtau, torch.float64), "mask": T_(mask, torch.bool), "valid": T_(valid),
                "rstart": T_(D.on[sk][rstrike] + rtau), "c": T_(cat("c"), torch.float64), "latch": T_(cat("latch"), torch.bool),
                "sb": T_(cat("sb"), torch.float64), "er_rel": T_(cat("er_rel"), torch.float64), "ped": T_(cat("ped"), torch.bool),
                "ped_idx": T_(np.nonzero(cat("ped"))[0]), "up_idx": T_(np.nonzero(~cat("ped"))[0]),
                "lvl": torch.zeros(int(roff[-1]), dtype=torch.float64, device=dev)})

    # ---- the parameters
    def set_params(self, lam, damp, c0, w, delay, level, phi_m, psi_m=None):
        """lam {key: [K] complex}; damp {key: 1/s tensor}; c0, w, delay (s), level: [8] tensors; phi_m {key: [K] the
        generic pedal factor per mode}. Builds per batch F (float64, cast), the two bases and the row envelopes."""
        self.lam = lam
        for bt in self.batches:
            k, r = bt["key"], bt["reg"]
            lk = lam[k]
            rate = -lk.real                                                       # per sample
            ph = phi_m[k]
            # sb of the first damped row moves with the delay: er = off + delay
            s0 = self.lay["delay"][r] * SR
            sb = torch.clamp(bt["er_rel"] + (delay[r] * SR - s0), 0.0, BLK)
            dfac = 1.0 - torch.sigmoid((bt["c"] - c0[r]) / w[r])
            dl = (damp[k] / SR) * dfac * (~bt["latch"]) + (level[r] / SR) * bt["lvl"] * 4 * dfac * (1 - dfac)
            dl = torch.where(sb < BLK, dl, torch.zeros_like(dl))
            x = dl * (BLK - sb)
            pe = bt["ped"].to(torch.float64) * BLK
            cx, cp = torch.cumsum(x, 0), torch.cumsum(pe, 0)
            f = bt["first"]
            Dc = cx - x - (cx[f] - x[f])                                          # exclusive, per strike
            Np = cp - pe - (cp[f] - pe[f])
            psi = psi_m[k] if psi_m is not None else None
            Dm = Dc[:, None] if psi is None else Dc[:, None] * psi[None, :]      # the damper per partial (psi)
            X = lk[None, :] * bt["rtau"][:, None] - (ph - 1)[None, :] * rate[None, :] * Np[:, None] - Dm
            F = torch.where(bt["mask"], torch.exp(X), torch.zeros((), dtype=X.dtype, device=X.device))
            E = torch.exp(self.ar[:, None] * lk[None, :])
            Ep = torch.exp(self.ar[:, None] * (lk - (ph - 1) * rate)[None, :])
            bt["F"] = F.to(self.cdtype)
            bt["Er"] = torch.cat([E.real.T, E.imag.T], 0).to(self.dtype)
            bt["Ea"] = torch.cat([E.real, -E.imag], 1).to(self.dtype)
            bt["Erp"] = torch.cat([Ep.real.T, Ep.imag.T], 0).to(self.dtype)
            bt["Eap"] = torch.cat([Ep.real, -Ep.imag], 1).to(self.dtype)
            bt["dl"], bt["sbv"] = dl, sb                      # the row envelope is made on the fly (memory)
            bt["psi"] = psi
            bt["E"], bt["Ep"] = E.to(self.cdtype), Ep.to(self.cdtype)
        self._p = {"damp": damp, "c0": c0, "w": w, "delay": delay, "level": level, "phi_m": phi_m, "psi_m": psi_m}

    def set_lam(self, lam, dl=None):
        p = getattr(self, "_p", None)
        if p is None:
            dev = self.dev
            z = lambda v: torch.as_tensor(np.asarray(v, float), dtype=torch.float64, device=dev)
            p = {"damp": {k: z(self.lay["damp"].get(k, 0.0)) for k in self.keys}, "c0": z(self.lay["c0"]),
                 "w": z(self.lay["w"]), "delay": z(self.lay["delay"]), "level": z(np.zeros(NREG)),
                 "phi_m": {k: z(self.lay["phi"].get(k, np.ones(self.D.kd[k]["K"]))) for k in self.keys}}
        self.set_params(lam, p["damp"], p["c0"], p["w"], p["delay"], p["level"], p["phi_m"], p.get("psi_m"))

    # ---- the operator
    def env(self, bt):
        """[nrows, BLK] the damper's envelope within each row: exp(-delta_b max(t - s_b, 0))."""
        return torch.exp(-bt["dl"][:, None] * torch.clamp(self.ar[None, :] - bt["sbv"][:, None], min=0.0)).to(self.dtype)

    # the modal sum's onset rise (runs/two_stage/attack_rise: grown_fit.onset_rise, a raised cosine from 0 at the
    # strike's first sample over RISE_N samples, the same for every mode); 0: none (the first night's form). Set it
    # with the table whose residual was taken under the same rise (stage2_ctx.ATT_TABLES).
    RISE_N = 0

    def _rise(self):
        n = int(self.RISE_N)
        t = torch.arange(BLK, dtype=torch.float64, device=self.dev)
        return torch.where(t < n, 0.5 * (1 - torch.cos(math.pi * torch.clamp(t, max=float(n)) / max(n, 1))),
                           torch.ones_like(t)).to(self.dtype)

    def _prep(self, bt):
        """Per batch, once: the rows' destinations (int32, into a buffer padded by BLK so that nothing is masked but
        the strikes' partial last rows) and those rows' valid-sample masks; the strikes' first rows (the onset rise)."""
        if "dst32" not in bt:
            bt["dst32"] = (bt["rstart"] + bt["reg"] * (self.T + BLK)).to(torch.int32)
            part = torch.nonzero(bt["valid"] < BLK)[:, 0]
            bt["part"] = part
            bt["part_mask"] = (torch.arange(BLK, device=self.dev)[None, :] < bt["valid"][part][:, None]).to(self.dtype)
            bt["rise_rows"] = torch.nonzero(bt["rtau"] == 0)[:, 0] if self.RISE_N > 0 else bt["part"][:0]
            bt["rise_w"] = self._rise()
            # the rows' sample destinations, kept (rebuilding them cost more than the synthesis)
            bt["idx2"] = bt["dst32"][:, None] + torch.arange(BLK, device=self.dev, dtype=torch.int32)[None, :]
        return bt

    def _damped(self, bt):
        return torch.nonzero(bt["dl"] > 0)[:, 0]

    def _rows_synth(self, bt, a):
        C = bt["F"] * a[bt["cols"]][bt["rs"]]
        Cr = torch.cat([C.real, -C.imag], 1)
        nu, npd = len(bt["up_idx"]), len(bt["ped_idx"])
        if npd == 0:
            Y = Cr @ bt["Er"]
        elif nu == 0:
            Y = Cr @ bt["Erp"]
        else:
            Y = torch.where(bt["ped"][:, None], Cr @ bt["Erp"], Cr @ bt["Er"])
        if bt.get("psi") is not None:
            di = self._damped(bt)
            if len(di):
                return self._damped_synth(bt, C, Y, di)
            return Y
        # the damper's envelope on every row (1 where the row has no damper): the same as on the damped rows alone,
        # without their gathers and the host synchronisation of finding them (2026-12-03: 154 ms per apply -> see the log)
        return Y * self.env(bt)

    # ---- the damper per partial: rows with a per-mode envelope exp(-delta_b psi_j max(t - s_b, 0))
    def _cheb(self):
        if not hasattr(self, "_Tm"):
            v = 2 * self.ar / BLK - 1
            T = [torch.ones_like(v), v]
            for m in range(2, NCHEB):
                T.append(2 * v * T[-1] - T[-2])
            self._Tm = torch.stack(T[:NCHEB])                                      # [M, BLK] float64
        return self._Tm

    def _rows_parts(self, bt, di):
        """The damped rows split: those the damper reaches in mid-row (s_b > 0, made per mode directly) and those it
        damps throughout (s_b = 0, the Chebyshev expansion)."""
        sb = bt["sbv"][di]
        xm = bt["dl"][di].detach() * float(torch.max(bt["psi"].detach())) * BLK
        thr = (sb == 0) & (xm <= XCHEB)
        return di[~thr], di[thr]

    def _damped_synth(self, bt, C, Y, di):
        psi = bt["psi"]
        fi, ci = self._rows_parts(bt, di)
        out = Y.clone() if (Y.requires_grad or C.requires_grad or psi.requires_grad) else Y
        Tm = self._cheb()
        for rows in (ci,):
            if not len(rows):
                continue
            x = bt["dl"][rows][:, None] * psi[None, :] * BLK                      # [n, K]
            cm = cheb_exp(x)                                                       # [M, n, K]
            ped = bt["ped"][rows]
            acc = torch.zeros(len(rows), BLK, dtype=self.dtype, device=self.dev)
            for m in range(NCHEB):
                Cm = C[rows] * cm[m].to(C.real.dtype)
                Crm = torch.cat([Cm.real, -Cm.imag], 1)
                Ym = torch.where(ped[:, None], Crm @ bt["Erp"], Crm @ bt["Er"])
                acc = acc + Ym * Tm[m].to(self.dtype)[None, :]
            out = out.index_copy(0, rows, acc)
        if len(fi):
            for j0 in range(0, len(fi), 128):
                rows = fi[j0:j0 + 128]
                env = torch.exp(-bt["dl"][rows][:, None, None] * psi[None, None, :] *
                                torch.clamp(self.ar[None, :] - bt["sbv"][rows][:, None], min=0.0)[:, :, None])    # [n, BLK, K]
                Eb = torch.where(bt["ped"][rows][:, None, None], bt["Ep"][None], bt["E"][None])
                Yf = torch.real(torch.einsum("nk,ntk->nt", C[rows], Eb * env.to(Eb.real.dtype)))
                out = out.index_copy(0, rows, Yf.to(self.dtype))
        return out

    def _damped_analyse(self, bt, Gb, Q, di):
        """Q [nrows, K] complex (the undamped projection) with the damped rows' replaced."""
        psi = bt["psi"]
        fi, ci = self._rows_parts(bt, di)
        Tm = self._cheb()
        K = Q.shape[1]
        if len(ci):
            x = bt["dl"][ci][:, None] * psi[None, :] * BLK
            cm = cheb_exp(x)
            ped = bt["ped"][ci]
            Qc = torch.zeros(len(ci), K, dtype=self.cdtype, device=self.dev)
            for m in range(NCHEB):
                G2 = Gb[ci] * Tm[m].to(self.dtype)[None, :]
                Q2 = torch.where(ped[:, None], G2 @ bt["Eap"], G2 @ bt["Ea"])
                Qc = Qc + cm[m].to(G2.dtype) * torch.complex(Q2[:, :K], Q2[:, K:])
            Q[ci] = Qc
        for j0 in range(0, len(fi), 128):
            rows = fi[j0:j0 + 128]
            env = torch.exp(-bt["dl"][rows][:, None, None] * psi[None, None, :] *
                            torch.clamp(self.ar[None, :] - bt["sbv"][rows][:, None], min=0.0)[:, :, None])
            Eb = torch.where(bt["ped"][rows][:, None, None], bt["Ep"][None], bt["E"][None])
            Q[rows] = torch.einsum("nt,ntk->nk", Gb[rows].to(Eb.dtype), torch.conj(Eb) * env.to(Eb.real.dtype)).to(self.cdtype)
        return Q

    def synth(self, a, keep_level=False):
        T = self.T
        y = torch.zeros(NREG * (T + BLK) + BLK, dtype=self.dtype, device=self.dev)
        ar = torch.arange(BLK, device=self.dev, dtype=torch.int32)
        grad = torch.is_grad_enabled()
        for bt in self.batches:
            self._prep(bt)
            if grad:
                # the rows recomputed in the backward pass instead of kept (memory: a whole piece's rows are GBs)
                from torch.utils.checkpoint import checkpoint
                Y = checkpoint(lambda a_, bt=bt: self._rows_masked(bt, a_), a, use_reentrant=False)
            else:
                Y = self._rows_masked(bt, a)
            if keep_level:
                bt["lvl"] = torch.sqrt(torch.mean(Y.detach().to(torch.float64) ** 2, 1))
            idx = bt["idx2"].reshape(-1)
            y = y.index_add(0, idx, Y.reshape(-1)) if grad else y.index_add_(0, idx, Y.reshape(-1))
        return y[:NREG * (T + BLK)].view(NREG, T + BLK)[:, :T]

    def _rows_masked(self, bt, a):
        Y = self._rows_synth(bt, a)
        pi = bt["part"]
        if len(pi):
            Y = Y.index_copy(0, pi, Y[pi] * bt["part_mask"]) if Y.requires_grad else Y.index_copy_(0, pi, Y[pi] * bt["part_mask"])
        ri = bt.get("rise_rows")
        if ri is not None and len(ri):
            Y = Y.index_copy(0, ri, Y[ri] * bt["rise_w"]) if Y.requires_grad else Y.index_copy_(0, ri, Y[ri] * bt["rise_w"])
        return Y

    def analyse(self, g):
        T = self.T
        gp = torch.cat([torch.cat([g, torch.zeros(NREG, BLK, dtype=g.dtype, device=g.device)], 1).reshape(-1),
                        torch.zeros(BLK, dtype=g.dtype, device=g.device)])
        # the samples beyond the piece's end count nothing
        gp.view(-1)[:NREG * (T + BLK)].view(NREG, T + BLK)[:, T:] = 0
        p = torch.zeros(self.N, dtype=self.cdtype, device=self.dev)
        ar = torch.arange(BLK, device=self.dev, dtype=torch.int32)
        for bt in self.batches:
            self._prep(bt)
            Gb = gp[bt["idx2"]]
            pi = bt["part"]
            if len(pi):
                Gb[pi] *= bt["part_mask"]
            ri = bt.get("rise_rows")
            if ri is not None and len(ri):
                Gb[ri] *= bt["rise_w"]
            pp_ = bt.get("psi") is not None
            di = self._damped(bt) if pp_ else None
            pp_ = pp_ and len(di) > 0
            if not pp_:
                Gb = Gb * self.env(bt)                       # every row (1 where no damper): see _rows_synth
            K = bt["Ea"].shape[1] // 2
            nu, npd = len(bt["up_idx"]), len(bt["ped_idx"])
            if npd == 0:
                Q2 = Gb @ bt["Ea"]
            elif nu == 0:
                Q2 = Gb @ bt["Eap"]
            else:
                Q2 = torch.where(bt["ped"][:, None], Gb @ bt["Eap"], Gb @ bt["Ea"])
            Q = torch.complex(Q2[:, :K], Q2[:, K:])
            if pp_:
                Q = self._damped_analyse(bt, Gb, Q, di)
            S = torch.zeros(bt["ns"], K, dtype=self.cdtype, device=self.dev).index_add_(0, bt["rs"], torch.conj(bt["F"]) * Q)
            p.index_add_(0, bt["cols"].reshape(-1), S.reshape(-1))
        return p

    def columns(self, s, lam=None, dl=None):
        """Strike s's columns over its support (complex [K, Lm], the working precision; the phase at each row's start
        in float64), built from its rows in chunks (the same values synth uses)."""
        for bt in self.batches:
            if bt["key"] == int(self.D.key[s]):
                break
        i = int(torch.nonzero(bt["strikes"] == s)[0, 0])
        rows = torch.nonzero(bt["rs"] == i)[:, 0]
        cdt = self.cdtype
        F = bt["F"][rows].to(cdt)                                                  # [nb, K]
        lk = self.lam[bt["key"]]
        ph = self._p["phi_m"][bt["key"]]
        E = torch.exp(self.ar[:, None] * lk[None, :]).to(cdt)
        Ep = torch.exp(self.ar[:, None] * (lk - (ph - 1) * (-lk.real))[None, :]).to(cdt)
        ped = bt["ped"][rows]
        env = self.env(bt)[rows]
        L = torch.as_tensor(self.L[self.D.off[s]:self.D.off[s + 1]], device=self.dev)
        Lm = int(L.max())
        nb, K = F.shape
        out = torch.zeros(K, nb * BLK, dtype=cdt, device=self.dev)
        cs = 8 if bt.get("psi") is not None else 32                              # rows per chunk (memory)
        for j0 in range(0, nb, cs):
            j1 = min(nb, j0 + cs)
            Eb = torch.where(ped[j0:j1, None, None], Ep[None], E[None])            # [c, BLK, K]
            if bt.get("psi") is not None:
                rr = rows[j0:j1]
                envm = torch.exp(-bt["dl"][rr][:, None, None] * bt["psi"][None, None, :] *
                                 torch.clamp(self.ar[None, :] - bt["sbv"][rr][:, None], min=0.0)[:, :, None])
                V = F[j0:j1, None, :] * Eb * envm.to(Eb.real.dtype)
            else:
                V = F[j0:j1, None, :] * Eb * env[j0:j1, :, None].to(Eb.real.dtype)
            alive = (bt["rtau"][rows][j0:j1, None] < L[None, :].to(torch.float64))  # [c, K]: the mode not yet cut
            V = V * alive[:, None, :]
            out[:, j0 * BLK:j1 * BLK] = V.reshape(-1, K).T
        if self.RISE_N > 0:
            out[:, :BLK] = out[:, :BLK] * self._rise().to(out.real.dtype)[None, :]
        return out[:, :Lm]


class CtxTheta(st2.Theta):
    """Theta with the damper row and the generic pedal decay: log damp per key (the bank's as its prior's centre),
    the CC64 law per register (c0, log w), the landing delay per register (s), the level term per register (prior
    toward zero), log phi per key and cluster (the pedal's factor on the decay; prior toward 0, phi = 1)."""

    KINDS = st2.Theta.KINDS + ("log_damp", "damp_c0", "damp_logw", "damp_delay", "damp_level", "log_phi")

    def __init__(self, st, h, dev, damp0, **kw):
        super().__init__(st, h, dev, **kw)
        z = lambda *n: torch.zeros(*n, dtype=torch.float64, device=dev)
        self.log_damp0 = torch.as_tensor([math.log(max(float(damp0.get(k, 0.0)), 0.05)) for k in self.keys],
                                         dtype=torch.float64, device=dev)
        self.log_damp = self.log_damp0.clone()
        lay = getattr(st, "lay", None)
        self.damp_c0 = torch.as_tensor(lay["c0"] if lay else np.full(NREG, 64.0), dtype=torch.float64, device=dev).clone()
        self.damp_logw = torch.log(torch.as_tensor(lay["w"] if lay else np.full(NREG, 4.0), dtype=torch.float64, device=dev)).clone()
        self.damp_delay = torch.as_tensor(lay["delay"] if lay else np.zeros(NREG), dtype=torch.float64, device=dev).clone()
        self.damp_level = z(NREG)
        self.log_phi = z(len(self.kc))

    def apply_strikes(self, st):
        lam = self.lam()
        if not hasattr(st, "set_params"):
            st.set_lam(lam)
            return
        damp = {k: torch.exp(self.log_damp[self.kidx[k]]) for k in self.keys}
        phi_m = {k: torch.exp(self.log_phi[self.mode_kc[k]]) for k in self.keys}
        psi_m = {k: torch.exp(self.log_psi[self.mode_kc[k]]) for k in self.keys} if getattr(self, "use_psi", False) else None
        st.set_params(lam, damp, self.damp_c0, torch.exp(self.damp_logw), self.damp_delay, self.damp_level, phi_m, psi_m)

    def extra_logprior(self, widths):
        lp = -0.5 * torch.sum((self.log_damp - self.log_damp0) ** 2) / widths.get("log_damp", 0.5) ** 2
        lp = lp - 0.5 * torch.sum(self.damp_level ** 2) / widths.get("damp_level", 1.0) ** 2
        lp = lp - 0.5 * torch.sum(self.log_phi ** 2) / widths.get("log_phi", 0.3) ** 2
        lp = lp - 0.5 * torch.sum((self.damp_c0 - 64.0) ** 2) / widths.get("damp_c0", 20.0) ** 2
        lp = lp - 0.5 * torch.sum(self.damp_delay ** 2) / widths.get("damp_delay", 0.02) ** 2
        return lp


TABLES = "runs/grown/modal/table_n54"


def soft_log_ratio(model, key, vel):
    """Per mode (the bank's order): log of the una corda power over the normal power of the mode's cluster at this
    velocity, from the tables (runs/grown/modal/table_n54: the soft takes at 30/70/112, the main at 12 velocities;
    interpolated in log power against velocity, held outside the soft velocities; as scripts/grown_modal.py
    strike_soft reads it)."""
    import os
    pm, ps = os.path.join(TABLES, f"key{key}.npz"), os.path.join(TABLES, f"soft_key{key}.npz")
    out = np.zeros(model.K)
    if not (os.path.exists(pm) and os.path.exists(ps)):
        return out
    tab, stab = np.load(pm), np.load(ps)
    vs, v = stab["vels"], tab["vels"]
    i = int(np.clip(np.searchsorted(vs, vel) - 1, 0, len(vs) - 2))
    u = float(np.clip((vel - vs[i]) / (vs[i + 1] - vs[i]), 0.0, 1.0))
    im = [int(np.argmin(np.abs(v - vs[i]))), int(np.argmin(np.abs(v - vs[i + 1])))]
    pw = lambda X, k: np.mean(np.sum(np.abs(X[:, k]) ** 2, 1)) + 1e-30
    own = getattr(model, "own", model)     # step 1b: the tables index the key's own modes; the ratio is per partial
    for c in np.unique(model.cluster):
        k, ko = model.cluster == c, own.cluster == c
        if not ko.any():
            continue
        lr = (1 - u) * np.log(pw(stab["A"][i], ko) / pw(tab["A"][im[0]], ko)) + u * np.log(pw(stab["A"][i + 1], ko) / pw(tab["A"][im[1]], ko))
        out[k] = lr
    return out


class PriorCtx:
    """Per piece (Design): per strike the soft pedal's value w (CC67 / 127 at the onset), per mode (design order) the
    soft log ratio, the mode's (key, cluster) index and the velocity bin (nearest of the bank's prior velocities)."""

    def __init__(self, D, theta, ctl, dev):
        self.w = torch.as_tensor(step_value(ctl.soft_t, ctl.soft_v, D.t_on) / 127.0, dtype=torch.float64, device=dev)
        lr, kc, vb, reg, sid = [], [], [], [], []
        for s in range(D.S):
            k = int(D.key[s])
            m = D.models[k]
            order = D.kd[k]["order"]
            lr.append(soft_log_ratio(m, k, int(D.vel[s]))[order])
            kc.append(theta.mode_kc[k].cpu().numpy())
            vels = np.array(sorted(v for v in m.gv if v is not None))
            vb.append(np.full(m.K, int(np.argmin(np.abs(vels - int(D.vel[s]))))))
            reg.append(np.full(m.K, st2.reg_of(k)))
            sid.append(np.full(m.K, s))
        self.lr = torch.as_tensor(np.concatenate(lr), device=dev)
        self.kc = torch.as_tensor(np.concatenate(kc), device=dev)
        self.vb = torch.as_tensor(np.concatenate(vb), device=dev)
        self.reg = torch.as_tensor(np.concatenate(reg), device=dev)
        self.sid = torch.as_tensor(np.concatenate(sid), device=dev)


def _ctx_prior_logg(self, D):
    """log g per mode: the soft pedal's w^gamma_r times the soft log ratio, plus the EM's power offset per (key,
    cluster, velocity bin)."""
    pc = self._pctx.get(id(D))
    if pc is None:
        return None
    w = pc.w[pc.sid]
    gam = torch.exp(self.soft_loggamma)[pc.reg]
    s = torch.where(w > 0, torch.exp(gam * torch.log(torch.clamp(w, min=1e-12))), torch.zeros_like(w))
    return s * pc.lr + self.pow_off[pc.kc, pc.vb]


def _ctx_attach(self, D, ctl):
    """Make the prior context for a Design (soft pedal values, ratios, bins)."""
    self._pctx[id(D)] = PriorCtx(D, self, ctl, self.dev)


_old_init = CtxTheta.__init__


def _ctx_init(self, st, h, dev, damp0, **kw):
    _old_init(self, st, h, dev, damp0, **kw)
    self.soft_loggamma = torch.zeros(NREG, dtype=torch.float64, device=dev)
    self.pow_off = torch.zeros(len(self.kc), 16, dtype=torch.float64, device=dev)
    self._pctx = {}


CtxTheta.__init__ = _ctx_init
CtxTheta.KINDS = CtxTheta.KINDS + ("soft_loggamma", "pow_off")
CtxTheta.prior_logg = _ctx_prior_logg
CtxTheta.attach = _ctx_attach


# ================================================================ the noises: event columns

EV_LEN = int(0.1 * SR)          # one waveform per kind and register, 100 ms (decision: the plan's table)


def noise_events(notes, ctl, T):
    """Damper events: one per note-off (the key's register; the key-release noise with it); pedal events: every
    crossing of CC64 through 64, up or down (one column summed over the registers' waveforms). Returns arrays kind
    (0 pedal, 1 damper), register (-1 for pedal), sample."""
    kind, reg, t = [], [], []
    for k, a, b, v in notes:
        s = int(round(b * SR))
        if 0 <= s < T:
            kind.append(1); reg.append(st2.reg_of(int(k))); t.append(s)
    down = np.asarray(ctl.sus_v, float) >= 64
    for i in range(1, len(down)):
        if down[i] != down[i - 1]:
            s = int(round(ctl.sus_t[i] * SR))
            if 0 <= s < T:
                kind.append(0); reg.append(-1); t.append(s)
    return np.array(kind, np.int64), np.array(reg, np.int64), np.array(t, np.int64)


class Events:
    """The noise columns of a piece: event e's column is w_kind,r(t - t_e) in register r (a pedal event: every
    register's w_pedal,r at once), its gain real, N(0, sigma^2_kind,r) (a pedal event: sigma^2_pedal,0), integrated
    out with the strikes' amplitudes (the gain's imaginary part has no column and stays at its prior)."""

    def __init__(self, kind, reg, t, T, dev, dtype):
        self.kind, self.reg, self.t = kind, reg, t
        self.E, self.T, self.dev, self.dtype = len(t), int(T), dev, dtype
        self.kd_ = torch.as_tensor(kind, device=dev)
        self.rg_ = torch.as_tensor(np.where(reg < 0, 0, reg), device=dev)
        self.isped = torch.as_tensor(kind == 0, device=dev)
        ar = torch.arange(EV_LEN, device=dev)
        self.pos = torch.as_tensor(t, device=dev)[:, None] + ar[None, :]                    # [E, L]
        self.ok = self.pos < T
        self.w, self.logvar, self.hd = None, None, None

    def set(self, w, logvar):
        self.w, self.logvar = w, logvar

    def prior2(self):
        return 2.0 * torch.exp(-self.logvar[self.kd_, torch.where(self.isped, torch.zeros_like(self.rg_), self.rg_)])

    def _wave(self):
        """[E, 8, L]: each event's waveform per register (zero outside its register for a damper event)."""
        w = self.w.to(self.dtype)
        Wd = w[1][self.rg_]                                                               # [E, L]
        onehot = torch.nn.functional.one_hot(self.rg_, NREG).to(self.dtype)              # [E, 8]
        dam = onehot[:, :, None] * Wd[:, None, :]
        ped = w[0][None].expand(self.E, NREG, EV_LEN)
        return torch.where(self.isped[:, None, None], ped, dam)

    def synth(self, ae):
        T = self.T
        x = torch.zeros(NREG, T + EV_LEN, dtype=self.dtype, device=self.dev)
        if self.E == 0:
            return x[:, :T]
        Wv = self._wave() * ae.real.to(self.dtype)[:, None, None] * self.ok[:, None, :]
        idx = torch.where(self.ok, self.pos, torch.full_like(self.pos, T))
        for r in range(NREG):
            x[r].index_add_(0, idx.reshape(-1), Wv[:, r, :].reshape(-1))
        return x[:, :T]

    def analyse(self, g):
        if self.E == 0:
            return torch.zeros(0, dtype=torch.complex64 if self.dtype == torch.float32 else torch.complex128, device=self.dev)
        T = self.T
        gp = torch.cat([g, torch.zeros(NREG, EV_LEN, dtype=g.dtype, device=g.device)], 1)
        idx = torch.where(self.ok, self.pos, torch.full_like(self.pos, T))
        G = gp[:, idx]                                                                    # [8, E, L]
        p = (G.permute(1, 0, 2) * self._wave() * self.ok[:, None, :]).sum((1, 2))
        return torch.complex(p, torch.zeros_like(p))

    def precond_diag(self):
        pr = self.prior2().to(torch.float64)
        hr = pr if self.hd is None else pr + self.hd
        return hr, pr


def _event_coefs(self, e0, e1):
    """Events e0..e1-1: each column through the path and the transform, on its frames. Returns (frames [nf] of
    the first event, list of C [2, nf, N]) for each event."""
    ev = self.ev
    out = []
    W = ev._wave()[e0:e1]                                                                 # [n, 8, L]
    for i, e in enumerate(range(e0, e1)):
        on = int(ev.t[e])
        ln = min(EV_LEN + self.path.L - 1, self.T - on)
        nf = st2.next_fast(EV_LEN + self.path.L)
        z = torch.fft.irfft(torch.einsum("crf,rf->cf", torch.fft.rfft(self.path.h.to(W.dtype), nf),
                                         torch.fft.rfft(W[i], nf)), nf)[:, :ln] * self.gain[:, None].to(W.dtype)
        f0 = on // st2.NM - 1
        f1 = (on + ln - 1) // st2.NM
        if f1 - f0 + 1 >= self.F:
            buf = torch.zeros(2, self.Tp, dtype=W.dtype, device=self.dev)
            buf[:, on:on + ln] = z
            C = self.mdct.fwd(buf)
            fr = torch.arange(self.F, device=self.dev)
        else:
            nfr = f1 - f0 + 1
            pos = (torch.arange((nfr + 1) * st2.NM, device=self.dev) + f0 * st2.NM) % self.Tp
            rel = pos - on
            ok = (rel >= 0) & (rel < ln)
            buf = torch.zeros(2, (nfr + 1) * st2.NM, dtype=W.dtype, device=self.dev)
            buf[:, ok] = z[:, rel[ok]]
            C = self.mdct.frames_fwd(buf.unfold(-1, 2 * st2.NM, st2.NM))
            fr = (torch.arange(nfr, device=self.dev) + f0) % self.F
        out.append((fr, C))
    return out


def _event_gram(self, e0=0, e1=None):
    """psi_e^T Lam psi_e per event (differentiable)."""
    e1 = self.ev.E if e1 is None else e1
    g = []
    for fr, C in self._event_coefs(e0, e1):
        lw = self.lw[:, fr, :].to(C.dtype)
        g.append(torch.sum(C[0] * (lw[0] * C[0] + lw[1] * C[1]) + C[1] * (lw[1] * C[0] + lw[2] * C[1])))
    return torch.stack(g).to(torch.float64) if g else torch.zeros(0, dtype=torch.float64, device=self.dev)


def _event_setup(self):
    """The events' diagonal blocks for the preconditioner and the Occam term."""
    with torch.no_grad():
        self.ev.hd = self._event_gram()


def _occam_events(self):
    """-1/2 sum_e (log(psi^T Lam psi + 2/sigma^2) - log(2/sigma^2)) (each event's own block; the imaginary parts
    cancel)."""
    pr = self.ev.prior2().to(torch.float64)
    return -0.5 * torch.sum(torch.log(self._event_gram() + pr) - torch.log(pr))


st2.Piece._event_coefs = _event_coefs
st2.Piece._event_gram = _event_gram
st2.Piece.event_setup = _event_setup
st2.Piece.occam_events = _occam_events


def _ctx_init2(self, st, h, dev, damp0, **kw):
    _ctx_init(self, st, h, dev, damp0, **kw)
    rng = np.random.default_rng(17)
    t = np.arange(EV_LEN) / SR
    w = rng.standard_normal((2, NREG, EV_LEN)) * np.exp(-t / 0.01)[None, None, :]
    w /= np.sqrt(np.sum(w ** 2, -1, keepdims=True))
    self.ev_w = torch.as_tensor(w, dtype=torch.float64, device=dev)        # decision: a decaying noise burst, unit energy
    self.ev_logvar = torch.full((2, NREG), math.log(1e-4), dtype=torch.float64, device=dev)


CtxTheta.__init__ = _ctx_init2
CtxTheta.KINDS = CtxTheta.KINDS + ("ev_w", "ev_logvar")


def _ctx_columns_at(self, s, on_new):
    """The strike moved as a unit (its rows' controls kept relative to it: decision), cut at the piece's end."""
    C = self.columns(s)
    room = max(self.T - int(on_new), 1)
    return C[:, :room] if C.shape[1] > room else C


CtxStrikes.columns_at = _ctx_columns_at


def _ctx_init3(self, st, h, dev, damp0, **kw):
    _ctx_init2(self, st, h, dev, damp0, **kw)
    self.log_psi = torch.zeros(len(self.kc), dtype=torch.float64, device=dev)   # the damper per partial (log; 0: the key's)
    self.use_psi = False


CtxTheta.__init__ = _ctx_init3
CtxTheta.KINDS = CtxTheta.KINDS + ("log_psi",)
_old_extra = CtxTheta.extra_logprior


def _extra2(self, widths):
    return _old_extra(self, widths) - 0.5 * torch.sum(self.log_psi ** 2) / widths.get("log_psi", 0.7) ** 2


CtxTheta.extra_logprior = _extra2


# ================================================================ the attack residual (the plan's 2: per key, a gain per band on piano A's waveform)

ATT_LEAD = 48                     # samples: the residual starts this long before the onset (scripts/grown_modal.py LEAD)
ATT_TABLES = "runs/grown/modal"


def _band_masks(n):
    f = np.fft.rfftfreq(n, 1 / SR)
    out = []
    for i, c in enumerate(st2.OCT):
        lo = 0.0 if i == 0 else c / np.sqrt(2)
        hi = SR / 2 + 1 if i == len(st2.OCT) - 1 else c * np.sqrt(2)
        out.append((f >= lo) & (f < hi))
    return np.stack(out)


class AttackWaves:
    """Per strike, piano A's attack residual (runs/grown/modal/table_n54: the take minus the modal sum over the first
    150 ms): the mean over the three takes of the nearest recorded velocity, each scaled as grown_modal.strike_for
    scales it (decision: the mean, the takes correlate 0.77-0.998), split into the octave bands of st2.OCT, placed at
    the onset minus 48 samples. x_att_r = sum over the register's strikes and bands of exp(att_logg[key, band]) times
    the band's waveform. The waveforms are stored per (key, velocity)."""

    def __init__(self, D, dev, dtype):
        import argparse, sys
        sys.path.insert(0, "scripts")
        import grown_modal as gm
        self.D, self.dev, self.dtype = D, dev, dtype
        uniq, idx = {}, np.zeros(D.S, np.int64)
        tabs = {}
        for s in range(D.S):
            kv = (int(D.key[s]), int(D.vel[s]))
            if kv not in uniq:
                k, v = kv
                if k not in tabs:
                    tabs[k] = gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=ATT_TABLES), k)
                uniq[kv] = len(uniq)
            idx[s] = uniq[kv]
        self.Lw = int(tabs[next(iter(tabs))]["resid"].shape[-1])
        masks = _band_masks(self.Lw)
        W = np.zeros((len(uniq), len(st2.OCT), self.Lw))
        for (k, v), u in uniq.items():
            mk = getattr(D.models[k], "own", D.models[k])     # step 1b: the table indexes the key's own modes
            r = np.mean([gm.strike_for(mk, tabs[k], float(v), take=t)[1] for t in range(tabs[k]["resid"].shape[1])], 0)
            R = np.fft.rfft(r)
            W[u] = np.fft.irfft(R[None, :] * masks, self.Lw)
        self.W = torch.as_tensor(W, dtype=dtype, device=dev)                   # [U, B, Lw]
        # each waveform's spectral level per band: its energy share over the band's share of bins
        eb = np.sum(W ** 2, -1)
        share = masks.sum(1) / masks.shape[1]
        self.sband = (eb / np.maximum(eb.sum(1, keepdims=True), 1e-300)) / share[None, :]
        self.u = torch.as_tensor(idx, device=dev)
        self.reg = torch.as_tensor([st2.reg_of(int(k)) for k in D.key], device=dev)
        self.key = np.asarray(D.key)

    def waves(self, att_logg, kidx):
        """[S, Lw]: each strike's waveform with its key's band gains (differentiable in att_logg [n_keys, B])."""
        ki = torch.as_tensor([kidx[int(k)] for k in self.key], device=self.dev)
        g = torch.exp(att_logg[ki]).to(self.dtype)                             # [S, B]
        return torch.einsum("sb,sbl->sl", g, self.W[self.u])

    def synth(self, att_logg, kidx, on=None):
        """[R, T] the registers' attack signal (on: per-strike onsets, default the Design's)."""
        D = self.D
        T = D.T
        Wg = self.waves(att_logg, kidx)
        on = torch.as_tensor(D.on if on is None else on, device=self.dev)
        pad = ATT_LEAD
        L = T + pad + self.Lw
        pos = (self.reg[:, None] * L + on[:, None] - ATT_LEAD + pad + torch.arange(self.Lw, device=self.dev)[None, :]).reshape(-1)
        y = torch.zeros(NREG * L, dtype=Wg.dtype, device=self.dev)
        y = y.index_add(0, pos, Wg.reshape(-1))
        return y.view(NREG, L)[:, pad:pad + T]


def _ctx_init4(self, st, h, dev, damp0, **kw):
    _ctx_init3(self, st, h, dev, damp0, **kw)
    self.att_logg = torch.zeros(len(self.keys), len(st2.OCT), dtype=torch.float64, device=dev)


CtxTheta.__init__ = _ctx_init4
CtxTheta.KINDS = CtxTheta.KINDS + ("att_logg",)
_extra3_prev = CtxTheta.extra_logprior


def _extra3(self, widths):
    return _extra3_prev(self, widths) - 0.5 * torch.sum(self.att_logg ** 2) / widths.get("att_logg", 0.5) ** 2


CtxTheta.extra_logprior = _extra3
_apply_prev = st2.Piece.apply


def _apply_att(self, theta, var=None):
    """Piece.apply, then the data less the attack residuals through the path (differentiable in the band gains, the
    path and the gains): the attack is a known waveform per strike, not an amplitude."""
    _apply_prev(self, theta, var)
    att = getattr(self, "att", None)
    if att is not None and hasattr(theta, "att_logg"):
        if not hasattr(self, "Y0"):
            self.Y0 = self.Y
        x = att.synth(theta.att_logg, theta.kidx).to(self.dtype)
        self._x_extra = x                                  # for the objective: through the same path as the strikes
        with torch.no_grad():                              # for the solves: the data less the attacks
            self.Yatt = self.gain[:, None, None] * self.mdct.fwd(self.pad(self.path.fwd(x.detach())))
            self.Y = self.Y0 - self.Yatt


st2.Piece.apply = _apply_att


def _att_coefs(self, s, on, theta):
    """The strike's attack waveform (its key's band gains) through gain, path and transform with its onset at on:
    (frames [nf], C [2, nf, N]) over its support, by the chunked probe."""
    att = self.att
    Wg = att.waves(theta.att_logg, theta.kidx)[s].detach()
    cols = torch.complex(Wg, torch.zeros_like(Wg))[None, :]
    D = self.D
    old = int(D.on[s])
    D.on[s] = on - ATT_LEAD
    try:
        frs, Cs = [], []
        for fr, Cc in self._strike_chunks(s, cols):
            frs.append(fr)
            Cs.append(Cc[:, 0])
    finally:
        D.on[s] = old
    return torch.cat(frs), torch.cat(Cs, 1)


st2.Piece._att_coefs = _att_coefs


# ---- the onset searches with the attack moving with its strike

_search_cheap_prev = st2.Piece.onset_search
_search_exact_prev = st2.Piece.onset_search_exact


def onset_search_att(self, a, maxlag, strikes=None, g_full=None):
    """The cheap profile with the strike's attack waveform moving with it: with r the residual with the strike's
    modes and attack added back, the conditional objective at offset d is 1/2 (b(d) - c)^T H(0)^-1 (b(d) - c) +
    att(d)^T Lam r (+ terms that do not depend on d where the weights do not change over the shift), b(d) = Psi(d)^T
    Lam r, c = Psi(0)^T Lam att(0) (both move together)."""
    th = getattr(self, "att_theta", None)
    if getattr(self, "att", None) is None or th is None:
        return _search_cheap_prev(self, a, maxlag, strikes, g_full)
    assert not getattr(self, "onset_rotate", True), "the attack's search is built without the rotation"
    D, N = self.D, st2.NM
    if self.blocks is None:
        self.build_blocks()
    out = {}
    pd_old = getattr(self, "probe_dtype", None)
    self.probe_dtype = torch.float64                      # the profile's differences of nats need float64 (rung 3)
    try:
      with torch.no_grad():
          R = self.Y - self.A(a)
          if g_full is None:
              gt = self.mdct.inv(self.weight(R) * self.gain[:, None, None])[:, :self.T]
              g_full = self.path.adj(gt)
          Wall = self.att.waves(th.att_logg, th.kidx)
          for s in (range(D.S) if strikes is None else strikes):
              cols = self.st.columns(s)
              K, Lm = cols.shape
              av = a[D.off[s]:D.off[s + 1]]
              x = torch.cat([av.real, av.imag]).to(torch.float64)
              on = int(D.on[s])
              r = int(self.st.reg[s])
              frames, own = st2._own_and_frames(self, s, cols, x)
              fa, Ca = self._att_coefs(s, on, th)
              Lw = Wall.shape[1]
              start = on - maxlag - ATT_LEAD                                   # the attack starts ATT_LEAD earlier
              n_out = max(Lm, Lw) + 2 * maxlag + ATT_LEAD
              lw = self.lw[:, frames, :]
              own = own.to(lw.dtype)
              g_own = self._backproject(torch.stack([lw[0] * own[0] + lw[1] * own[1], lw[1] * own[0] + lw[2] * own[1]]),
                                        frames, on // N - 1, r, n_out, start)
              lwa = self.lw[:, fa, :]
              Ca = Ca.to(lwa.dtype)
              g_att = self._backproject(torch.stack([lwa[0] * Ca[0] + lwa[1] * Ca[1], lwa[1] * Ca[0] + lwa[2] * Ca[1]]),
                                        fa, (on - st2_att_lead()) // N - 1, r, n_out, start)
              gw = torch.zeros(n_out, dtype=torch.float64, device=self.dev)
              lo, hi = max(start, 0), min(start + n_out, self.T)
              gw[lo - start:hi - start] = g_full[r, lo:hi]
              gw = gw + g_own.to(torch.float64) + g_att.to(torch.float64)
              nf = st2.next_fast(n_out + max(Lm, Lw))
              Gf = torch.fft.rfft(gw, nf)[None, :]
              Bc = torch.empty(2 * K, 2 * maxlag + 1, dtype=torch.float64, device=self.dev)
              step = max(1, int(3e8 // (nf * 16)))
              for part, sgn in ((0, 1.0), (1, -1.0)):
                  for j0 in range(0, K, step):
                      ps = (cols[j0:j0 + step].real if part == 0 else cols[j0:j0 + step].imag).to(torch.float64) * sgn
                      Bc[part * K + j0:part * K + j0 + ps.shape[0]] = torch.fft.irfft(Gf * torch.conj(torch.fft.rfft(ps, nf)), nf)[:, ATT_LEAD:ATT_LEAD + 2 * maxlag + 1]
              # the attack's own correlation: att(d)^T Lam r = sum_tau gw(maxlag + d + tau) w(tau) (gw from on - maxlag - LEAD)
              wv = Wall[s].to(torch.float64)
              Batt = torch.fft.irfft(Gf * torch.conj(torch.fft.rfft(wv, nf)), nf)[0, :2 * maxlag + 1]
              # c = Psi(0)^T Lam att(0): the strike's columns against the attack's back-projection at lag 0
              ga = g_att.to(torch.float64)[maxlag + ATT_LEAD:maxlag + ATT_LEAD + Lm]
              cvec = torch.cat([cols.real.to(torch.float64) @ ga, -(cols.imag.to(torch.float64) @ ga)])
              Bm = Bc - cvec[:, None]
              Hi = torch.linalg.inv(self.blocks[s]).to(torch.float64)
              prof = 0.5 * torch.einsum("id,ij,jd->d", Bm, Hi, Bm) + Batt
              out[s] = (int(torch.argmax(prof)) - maxlag, prof.cpu().numpy())
    finally:
        self.probe_dtype = pd_old
    return out


def st2_att_lead():
    return ATT_LEAD


def onset_search_exact_att(self, a, maxlag, strikes=None, coarse=24):
    """The exact conditional profile with the attack moving with its strike: at offset d, with Rm the residual with
    the strike's modes and attack (at its current onset) added back and A(d) the attack's coefficients at d:
    1/2 b^T H(d)^-1 b - 1/2 log det H(d) + A(d)^T Lam Rm - 1/2 A(d)^T Lam A(d), b = Psi(d)^T Lam (Rm - A(d))."""
    th = getattr(self, "att_theta", None)
    if getattr(self, "att", None) is None or th is None:
        return _search_exact_prev(self, a, maxlag, strikes, coarse)
    D = self.D
    out = {}
    wfun = lambda lw, r: torch.stack([lw[0] * r[0] + lw[1] * r[1], lw[1] * r[0] + lw[2] * r[1]])
    pd_old = getattr(self, "probe_dtype", None)
    self.probe_dtype = torch.float64
    try:
      with torch.no_grad():
          R = (self.Y - self.A(a)).to(torch.float64)
          for s in (range(D.S) if strikes is None else strikes):
              on0 = int(D.on[s])
              av = a[D.off[s]:D.off[s + 1]]
              x = torch.cat([av.real, av.imag])
              cols0 = self.st.columns(s)
              frames, own = st2._own_and_frames(self, s, cols0, x)
              fa0, Ca0 = self._att_coefs(s, on0, th)
              Rm = R.clone()
              Rm[:, frames, :] += own.to(torch.float64)
              Rm[:, fa0, :] += Ca0.to(R.dtype)
              Q = self.prior.real_block(s).to(self.dev)
              cache = {}

              def prof(d):
                  if d in cache:
                      return cache[d]
                  fa, Ca = self._att_coefs(s, on0 + d, th)
                  Afull = torch.zeros_like(Rm)
                  Afull[:, fa, :] = Ca.to(Rm.dtype)
                  lwa = self.lw[:, fa, :].to(Ca.dtype)
                  WA = wfun(lwa, Ca)
                  sc_ = float(torch.sum(WA * Rm[:, fa, :].to(Ca.dtype))) - 0.5 * float(torch.sum(WA * Ca))
                  cols = self.st.columns_at(s, on0 + d)
                  D.on[s] = on0 + d
                  try:
                      n2 = 2 * cols.shape[0]
                      b = torch.zeros(n2, dtype=torch.float64, device=self.dev)
                      G = torch.zeros(n2, n2, dtype=torch.float64, device=self.dev)
                      for fr, Cd in self._strike_chunks(s, cols):
                          lw = self.lw[:, fr, :].to(Cd.dtype)
                          rr = (Rm[:, fr, :] - Afull[:, fr, :]).to(Cd.dtype)
                          b += torch.einsum("cifn,cfn->i", Cd, wfun(lw, rr)).to(torch.float64)
                          Z = wfun(lw, Cd)
                          G += (Cd.reshape(2, n2, -1)[0] @ Z.reshape(2, n2, -1)[0].T + Cd.reshape(2, n2, -1)[1] @ Z.reshape(2, n2, -1)[1].T).to(torch.float64)
                  finally:
                      D.on[s] = on0
                  H = (G + Q + (G + Q).T) / 2
                  Lc = torch.linalg.cholesky(H)
                  v = torch.cholesky_solve(b[:, None], Lc)[:, 0]
                  val = 0.5 * float(b @ v) - float(torch.log(torch.diagonal(Lc)).sum()) + sc_
                  cache[d] = val
                  return val
              grid = list(range(-maxlag, maxlag + 1, coarse))
              best = max(grid, key=prof)
              fine = range(max(-maxlag, best - coarse), min(maxlag, best + coarse) + 1)
              best = max(fine, key=prof)
              out[s] = (best, cache)
    finally:
        self.probe_dtype = pd_old
    return out


st2.Piece.onset_search = onset_search_att
st2.Piece.onset_search_exact = onset_search_exact_att



# the objective with the attack inside the strikes' path call (one path transform, so one set of saved tensors)
_A_prev = st2.Piece.A
_L_parts_prev = st2.Piece.L_parts


def _A_extra(self, a):
    grad = torch.is_grad_enabled()
    if not getattr(self, "_add_extra", False) and not grad:
        return _A_prev(self, a)
    ev = getattr(self, "ev", None)
    x = self.st.synth(a[:self.D.N] if ev is not None else a)
    if ev is not None:
        x = x + ev.synth(a[self.D.N:])
    if getattr(self, "_add_extra", False):
        x = x + self._x_extra
    if grad:
        # the path's FFT buffers recomputed in the backward pass instead of kept (memory)
        from torch.utils.checkpoint import checkpoint
        y = checkpoint(lambda x_: self.path.fwd(x_), x, use_reentrant=False)
    else:
        y = self.path.fwd(x)
    return self.gain[:, None, None] * self.mdct.fwd(self.pad(y))


def _L_parts_att(self, a, theta, var, widths, pathprior=None, occam=False):
    if getattr(self, "att", None) is None or not hasattr(theta, "att_logg"):
        return _L_parts_prev(self, a, theta, var, widths, pathprior, occam)
    Yd = self.Y
    self.apply(theta, var)
    self._add_extra = True
    Ysave = self.Y
    self.Y = self.Y0                                       # R = Y0 - A(a) - attack, in one path call
    _ap = self.apply
    self.apply = lambda *args, **kw: None                  # already applied
    try:
        out = _L_parts_prev(self, a, theta, var, widths, pathprior, occam)
    finally:
        del self.apply
        self._add_extra = False
        self.Y = Ysave
    return out


st2.Piece.A = _A_extra
st2.Piece.L_parts = _L_parts_att

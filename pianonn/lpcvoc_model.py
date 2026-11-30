"""The LPCNet-style piano vocoder's network (docs/likelihood.md 14; features and loop in pianonn/lpcvoc.py).

Per frame (5 ms): a causal frame GRU over [band features of both channels | the MIDI frame features] -> conditioning.
Per sample t, teacher forced: learned embeddings of six mu-law indices - per channel the loop signal s^_{t-1}, the
prediction p_t and the excitation used e_{t-1} - plus the conditioning and the events (held from their sample to the
frame end, as in pianonn/armodel.py) -> GRU_A (N, block-sparse recurrent) -> GRU_B (NB) -> LPCNet's dual FC -> 256
logits of channel L's excitation index; channel R's logits from [h_B, an embedding of L's index at t] (R given L).
"""

import math

import torch
from torch import nn
import torch.nn.functional as Fn

from .armodel import DIN_PAD, N_ROWS
from .lpcvoc import NBANDS

Q = 256


class DualFC(nn.Module):
    """LPCNet's output layer (1810.11846 eq. 4): a1 * tanh(W1 h) + a2 * tanh(W2 h) -> logits, plus a free output bias
    ``b`` (mine; the trainer sets it to the log of the training marginal). Without it the logits are bounded by
    |a1| + |a2| (2 at the start) and the marginal's log-probabilities are reachable only by saturating the tanhs and
    driving GRU_B to a constant: T3's first run did exactly that within 25 steps and collapsed (docs/likelihood.md 15)."""

    def __init__(self, n_in, n_out=Q):
        super().__init__()
        self.w1, self.w2 = nn.Linear(n_in, n_out), nn.Linear(n_in, n_out)
        self.a1, self.a2 = nn.Parameter(torch.ones(n_out)), nn.Parameter(torch.ones(n_out))
        self.b = nn.Parameter(torch.zeros(n_out))

    def forward(self, h):
        return self.a1 * torch.tanh(self.w1(h)) + self.a2 * torch.tanh(self.w2(h)) + self.b


class LPCVoc(nn.Module):
    def __init__(self, N=512, NB=32, F=256, D=64, hop=120):
        super().__init__()
        self.N, self.NB, self.F, self.D, self.hop = N, NB, F, D, hop
        self.n_cond = 2 * NBANDS + DIN_PAD
        self.frame = nn.GRU(self.n_cond, F, batch_first=True)
        self.emb = nn.ModuleList([nn.Embedding(Q, D) for _ in range(6)])  # sL, sR, pL, pR, eL, eR
        self.emb_lr = nn.Embedding(Q, D)  # L's index at t, into head R
        self.gru_a = nn.GRU(6 * D + F + N_ROWS, N, batch_first=True)
        self.gru_b = nn.GRU(N + F + N_ROWS, NB, batch_first=True)
        self.out_l = DualFC(NB)
        self.out_r = DualFC(NB + D)
        self.register_buffer("mask_a", torch.ones(3 * N, N))

    def embed(self, idx):
        """``idx[B, T, 6]`` (sL, sR, pL, pR, eL, eR; s and e at t-1, p at t) -> ``[B, T, 6 D]``."""
        return torch.cat([self.emb[j](idx[..., j]) for j in range(6)], -1)

    def forward(self, idx, feat, ev, state=None, tbptt=None):
        """Teacher forced. ``idx[B, T, 7]`` int64: columns 0-5 as ``embed``, column 6 L's excitation index at t (into
        head R); ``feat[B, n_frames, n_cond]``; ``ev[B, T, N_ROWS]``. -> logits L, R ``[B, T, Q]``, states."""
        s_f, s_a, s_b = state if state is not None else (None, None, None)
        hF, s_f = self.frame(feat, s_f)
        # under autocast the per-sample inputs are built in half precision (memory: they are [B, T, ~1000])
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hF.dtype
        hFs = hF.to(dt).repeat_interleave(self.hop, 1)[:, :idx.shape[1]]
        ev = ev.to(dt)
        xa = torch.cat([self.embed(idx[..., :6]).to(dt), hFs, ev], -1)
        if tbptt and tbptt < xa.shape[1]:  # the gradient through GRU_A / GRU_B's states flows back <= tbptt samples
            outs = []
            for c0 in range(0, xa.shape[1], tbptt):
                ac, s_a = self.gru_a(xa[:, c0:c0 + tbptt], None if s_a is None else s_a.detach())
                outs.append(ac)
            a = torch.cat(outs, 1)
            xb = torch.cat([a.to(dt), hFs, ev], -1)
            outs = []
            for c0 in range(0, xb.shape[1], tbptt):
                bc, s_b = self.gru_b(xb[:, c0:c0 + tbptt], None if s_b is None else s_b.detach())
                outs.append(bc)
            b = torch.cat(outs, 1)
        else:
            a, s_a = self.gru_a(xa, s_a)
            b, s_b = self.gru_b(torch.cat([a.to(dt), hFs, ev], -1), s_b)
        lL = self.out_l(b)
        lR = self.out_r(torch.cat([b, self.emb_lr(idx[..., 6]).to(b.dtype)], -1))
        return lL, lR, (s_f, s_a, s_b)

    @torch.no_grad()
    def apply_mask(self):
        self.gru_a.weight_hh_l0.mul_(self.mask_a)

    @staticmethod
    def bits(lL, lR, tL, tR):
        """Cross-entropy in bits per sample per channel ``[B, T, 2]`` of the target indices."""
        return torch.stack([Fn.cross_entropy(lL.transpose(1, 2), tL, reduction="none"),
                            Fn.cross_entropy(lR.transpose(1, 2), tR, reduction="none")], -1) / math.log(2)


def _cell(gru):
    c = nn.GRUCell(gru.input_size, gru.hidden_size).to(gru.weight_ih_l0.device)
    c.weight_ih, c.weight_hh, c.bias_ih, c.bias_hh = gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0
    return c


def _sample(logits, gen, thresh):
    """``thresh``: a float or a per-row tensor ``[B]`` (0: plain sampling)."""
    p = torch.softmax(logits.float(), -1)
    if torch.is_tensor(thresh) or thresh > 0:  # LPCNet 1810.11846 eq. 7: drop low probabilities ("to prevent impulse noise")
        th = thresh[:, None] if torch.is_tensor(thresh) else thresh
        p = (p - th).clamp(min=0)
        p = p / p.sum(-1, keepdim=True)
    return torch.multinomial(p, 1, generator=gen)[:, 0]


def _entropy_bits(logits):
    lp = torch.log_softmax(logits.float(), -1)
    return -(lp.exp() * lp).sum(-1) / math.log(2)


def _event_frames(events, hop):
    """Per-row event lists ``[(sample, row, value), ...]`` -> {frame: [(batch row, offset in frame, row, value)]}."""
    out = {}
    for b, e in enumerate(events):
        for s, r, v in e:
            s = int(s)
            out.setdefault(s // hop, []).append((b, s % hop, int(r), float(v)))
    return out


@torch.no_grad()
def free_run(m, feat, ev, a, g, s_init=None, seed=1, thresh=0.0, teacher=None, T=None, entropy=False):
    """Sample ``B`` excerpts at once, sample by sample (the reference renderer until the C++ port).
    ``feat[B, nf, n_cond]`` (the band features: true ones in T3, stage 1's later); ``ev``: dense ``[B, T, N_ROWS]``, or
    a list of B event arrays ``(sample, row, value)`` (held from their sample to the frame end; with ``T`` given);
    ``a[B, nf, 2, ORDER]``, ``g[B, nf, 2]`` (numpy or tensors on m's device); ``s_init[B, ORDER, 2]`` the samples before.
    ``thresh``: float or per-row ``[B]``. ``teacher[B, T, 2]`` (indices): use these instead of sampling (the parity
    check with ``forward``). ``entropy``: also return the mean entropy (bits) of the distributions sampled ``[B, 2]``.
    -> pre-emphasised signal ``[B, T, 2]`` (numpy; de-emphasise to listen), with ``teacher`` the logits, with
    ``entropy`` the entropies."""
    import numpy as np
    from .armodel import N_ROWS
    from .lpcvoc import mulaw_value
    dev = m.gru_a.weight_ih_l0.device
    tt = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v), dtype=dt, device=dev)
    feat, a, g = tt(feat), tt(a, torch.float64), tt(g, torch.float64)
    B, nf = feat.shape[:2]
    sparse = isinstance(ev, (list, tuple))
    if sparse:
        evf = _event_frames(ev, m.hop)
        T = T if T is not None else nf * m.hop
        block = torch.zeros(B, m.hop, N_ROWS, device=dev)
    else:
        ev = tt(ev)
        T = ev.shape[1]
    if not torch.is_tensor(thresh) and not np.isscalar(thresh):
        thresh = tt(thresh)
    elif torch.is_tensor(thresh):
        thresh = thresh.to(dev)
    Hsum = torch.zeros(B, 2, dtype=torch.float64, device=dev)
    P = a.shape[-1]
    ca, cb = _cell(m.gru_a), _cell(m.gru_b)
    hF = m.frame(feat)[0]
    ha = torch.zeros(B, m.N, device=dev)
    hb = torch.zeros(B, m.NB, device=dev)
    hist = torch.zeros(B, P, 2, dtype=torch.float64, device=dev)  # oldest first
    if s_init is not None:
        hist[:] = tt(s_init, torch.float64)
    lev = torch.tensor(mulaw_value(np.arange(256)), dtype=torch.float64, device=dev)
    mu = lambda v: torch.clamp(torch.round((torch.sign(v) * torch.log1p(255 * v.abs().clamp(max=1)) / math.log1p(255) + 1) * 127.5), 0, 255).long()
    gen = torch.Generator(device=dev).manual_seed(seed)
    s_prev = mu(hist[:, -1])  # [B, 2]
    e_prev = torch.full((B, 2), 128, dtype=torch.long, device=dev)  # index of 0
    out = torch.zeros(B, T, 2, dtype=torch.float64, device=dev)
    logits = [] if teacher is not None else None
    tch = None if teacher is None else torch.as_tensor(np.asarray(teacher), dtype=torch.long, device=dev)
    for t in range(T):
        f = t // m.hop
        if sparse and t % m.hop == 0:
            block.zero_()
            for b, off, r, v in evf.get(f, ()):
                block[b, off:, r] += v
        evt = block[:, t % m.hop] if sparse else ev[:, t]
        p = (a[:, f].flip(-1) * hist.transpose(1, 2)).sum(-1)  # [B, 2]: a_1 s_{t-1} + ...
        pi = mu(p)
        idx = torch.stack([s_prev[:, 0], s_prev[:, 1], pi[:, 0], pi[:, 1], e_prev[:, 0], e_prev[:, 1]], -1)
        x = torch.cat([m.embed(idx), hF[:, f], evt], -1)
        ha = ca(x, ha)
        hb = cb(torch.cat([ha, hF[:, f], evt], -1), hb)
        lL = m.out_l(hb)
        iL = tch[:, t, 0] if tch is not None else _sample(lL, gen, thresh)
        lR = m.out_r(torch.cat([hb, m.emb_lr(iL)], -1))
        iR = tch[:, t, 1] if tch is not None else _sample(lR, gen, thresh)
        if entropy:
            Hsum[:, 0] += _entropy_bits(lL).double()
            Hsum[:, 1] += _entropy_bits(lR).double()
        if logits is not None:
            logits.append(torch.stack([lL, lR], 1))
        e = torch.stack([iL, iR], -1)
        s = p + g[:, f] * lev[e]
        out[:, t] = s
        hist = torch.cat([hist[:, 1:], s[:, None]], 1)
        s_prev, e_prev = mu(s), e
    res = [out.cpu().numpy()]
    if logits is not None:
        res.append(torch.stack(logits, 1))
    if entropy:
        res.append((Hsum / T).cpu().numpy())
    return tuple(res) if len(res) > 1 else res[0]

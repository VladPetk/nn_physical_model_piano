"""The per-sample likelihood model (docs/likelihood.md): PyTorch side, mirrored by vst/ar/ArModel.h.

Stereo at 24 kHz, strictly causal, trained by teacher-forced likelihood (no distance, no critic):

- frame features at each frame start ``f * hop`` (from events strictly before it): per key down / last velocity /
  two time-since-onset traces, the three pedals, the year;
- frame GRU (F units) over the frames -> ``hF[f]``, used for the samples of frame f;
- events (note-on, note-off, pedal change) at sample s: an ``n_rows`` vector, held from s to the frame end (so each
  event reaches the output at its own sample; the next frame's features carry it);
- GRU_A (N units) <- [x_{t-1} features (4) | hF (F) | events (n_rows)]; GRU_B (NB) <- [h_A | hF | events];
- head L: mixture of K discretized logistics (16-bit) from h_B; head R from [h_B, L, mu(L), 0, 0].

The GRUs are torch.nn.GRU (cuDNN): the C++ step uses the same equations and gate order (r, z, n); ``export`` writes the
weights in the order ``ArModel::load`` reads them.
"""

import math
import struct

import numpy as np
import torch
from torch import nn
import torch.nn.functional as Fn

YEARS = (2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017, 2018)
N_KEYS = 88
N_ROWS = 2 * N_KEYS + 3 + 1  # note-on per key, note-off per key, 3 pedals, velocity
ROW_OFF, ROW_PED, ROW_VEL = N_KEYS, 2 * N_KEYS, 2 * N_KEYS + 3
DIN = 4 * N_KEYS + 3 + len(YEARS)  # 365
DIN_PAD = (DIN + 3) // 4 * 4  # 368
PEDAL_NAMES = ("sustain", "sostenuto", "soft")
TAU_FAST, TAU_SLOW = 0.05, 1.0


def mulaw(x):
    return torch.sign(x) * torch.log1p(255.0 * x.abs()) / math.log(256.0)


def performance(notes, pedals, t0, n_samples, year, sr=24000, hop=120):
    """Frame features ``[n_frames, DIN_PAD]`` and events ``(sample, row, value)`` of a window starting at ``t0`` s.

    ``notes[N, 4]`` = (pitch, onset, offset, velocity) in s (pianonn.data.load_midi); ``pedals`` its dict of
    ``<name>_t`` / ``<name>_v``. Features of frame f use only what happened strictly before ``t0 + f hop / sr``."""
    # every time as an integer sample index re t0: an event at sample s is seen by frame f's features iff s < f hop,
    # and through the event path (held to its frame's end) iff it falls inside frame f; a real-time host gives the
    # same: each event's sample offset in the buffer
    def smp(t):
        return int(math.ceil((t - t0) * sr - 1e-9))

    n_frames = (n_samples + hop - 1) // hop
    fs = np.arange(n_frames) * hop  # frame start samples
    feat = np.zeros((n_frames, DIN_PAD), np.float32)
    ev = []
    for p, a, b, v in notes:  # in onset order: a later strike of a key overwrites from its frame on
        k = int(p) - 21
        if not 0 <= k < N_KEYS:
            continue
        sa, sb = smp(a), smp(b)
        if sa >= n_samples:
            continue
        f0 = 0 if sa < 0 else sa // hop + 1  # first frame starting after the onset sample
        if f0 < n_frames:
            dt = (fs[f0:] - sa) / sr
            feat[f0:, k] = (fs[f0:] <= sb).astype(np.float32)  # key held: its release not yet before the frame
            feat[f0:, N_KEYS + k] = v / 127.0
            feat[f0:, 2 * N_KEYS + k] = np.exp(-dt / TAU_FAST)
            feat[f0:, 3 * N_KEYS + k] = np.exp(-dt / TAU_SLOW)
        if sa >= 0:
            ev += [(sa, k, 1.0), (sa, ROW_VEL, v / 127.0)]
        if 0 <= sb < n_samples:
            ev.append((sb, ROW_OFF + k, 1.0))
    for j, name in enumerate(PEDAL_NAMES):
        tp, vp = pedals[name + "_t"], pedals[name + "_v"]
        sp = np.array([smp(t) for t in tp], np.int64)
        idx = np.searchsorted(sp, fs, side="left") - 1  # the last change strictly before the frame start
        feat[:, 4 * N_KEYS + j] = np.where(idx >= 0, vp[np.clip(idx, 0, None)] if len(vp) else 0.0, 0.0) / 127.0
        ev += [(int(s), ROW_PED + j, float(v) / 127.0) for s, v in zip(sp, vp) if 0 <= s < n_samples]
    if year in YEARS:
        feat[:, 4 * N_KEYS + 3 + YEARS.index(year)] = 1.0
    return feat, sorted(ev)


def events_dense(events, n_samples, hop, device=None):
    """Events -> ``[n_samples, N_ROWS]``: each value held from its sample to its frame's end."""
    E = torch.zeros(n_samples, N_ROWS, device=device)
    for s, r, v in events:
        e = min(n_samples, (s // hop + 1) * hop)
        E[s:e, r] += v
    return E


def discretized_mol_logp(x, logit, mu, log_s, bits=16):
    """log p(x) under a mixture of discretized logistics on [-1, 1] with 2**bits levels (PixelCNN++); x [...],
    params [..., K]."""
    half = 1.0 / (2 ** bits - 1)
    log_s = log_s.clamp(min=-12.0)
    c = x.unsqueeze(-1) - mu
    inv = torch.exp(-log_s)
    plus, minus = inv * (c + half), inv * (c - half)
    cdf_plus, cdf_minus = torch.sigmoid(plus), torch.sigmoid(minus)
    log_cdf_plus = plus - Fn.softplus(plus)  # log sigmoid(plus), for x at the bottom edge
    log_one_minus_cdf_minus = -Fn.softplus(minus)  # for x at the top edge
    delta = cdf_plus - cdf_minus
    mid = inv * c
    log_pdf_mid = mid - log_s - 2.0 * Fn.softplus(mid) + math.log(2 * half)
    inner = torch.where(delta > 1e-5, torch.log(delta.clamp(min=1e-12)), log_pdf_mid)
    xe = x.unsqueeze(-1)
    lp = torch.where(xe < -0.9999, log_cdf_plus, torch.where(xe > 0.9999, log_one_minus_cdf_minus, inner))
    return torch.logsumexp(lp + torch.log_softmax(logit, -1), -1)


class ARModel(nn.Module):
    def __init__(self, N=512, NB=32, F=256, H=64, K=10, hop=120, x_scale=1.0, lp_order=0, mu_scale=1.0,
                 lp_adapt=False, bw_lp=False, bw_scale=True, logscale_init=-8.0, mu_rel=False, mu_bound=3.0,
                 x_noise=0.0, bw_gamma=0.999, bw_rho=0.0):
        super().__init__()
        self.N, self.NB, self.F, self.H, self.K, self.hop = N, NB, F, H, K, hop
        # x_scale: gain on the raw x_{t-1} inputs; lp_order P: a learned linear prediction added to every component's
        # mean (L from its own last P samples, init "the previous sample"; R from L now and its own last P samples,
        # init "= L"); mu_scale: gain on the network's part of the means
        self.x_scale, self.lp_order, self.mu_scale = x_scale, lp_order, mu_scale
        # bw_lp: the means and scales sit on the computed backward predictor (``backward_lp``; passed to forward as
        # ``base``): mu = its prediction + the learned parts, log s = log of its running error scale + the head's
        # output; the learned coefficients then start at zero and R takes L's innovation (L - L's base)
        self.bw_lp = bool(bw_lp)
        # bw_scale: the log scales sit on the predictor's running error too. In free running that is a loop through
        # the model's own sampled errors: the fitted mixture's spread is 2-3x the running error (wide components for
        # onsets), so the anchor grows every time constant and the render blows up (docs/likelihood.md 10). False:
        # the network outputs the log scales itself (they are O(1) numbers, no precision problem), from logscale_init
        self.bw_scale = bool(bw_scale)
        # mu_rel: the network's mean offsets in units of each component's own scale, bounded: mu_bound * tanh(.) * s,
        # so they cannot build an unstable filter in free running (docs/likelihood.md 12); x_noise: in training, noise
        # of x_noise times the predictor's running error rms on the network's x inputs (it meets errors like its own)
        self.mu_rel, self.mu_bound, self.x_noise = bool(mu_rel), float(mu_bound), float(x_noise)
        # the backward predictor's pole shrink and cap (``backward_lp`` gamma, rho), exported for the C++ step: the
        # shrink 0.999 damps free running ~23 dB (docs/likelihood.md 13); gamma 1 with the cap rho costs nothing
        # teacher forced
        self.bw_gamma, self.bw_rho = float(bw_gamma), float(bw_rho)
        if lp_order:
            a = torch.zeros(lp_order)
            if not bw_lp:
                a[-1] = 1.0  # kernel index P-1 = x[t-1]
            self.lp_l = nn.Parameter(a.clone())
            self.lp_r = nn.Parameter(torch.zeros(lp_order))
            self.lp_rl = nn.Parameter(torch.full((1,), 0.1 if bw_lp else 1.0))
        # lp_adapt: the coefficients move per sample with h_B (zero-initialised linear maps): an error in a coefficient
        # costs in proportion to the signal, so the network needs relative, not absolute, precision at any level
        self.lp_adapt = bool(lp_adapt and lp_order)
        if self.lp_adapt:
            self.lp_wl = nn.Linear(NB, lp_order)
            self.lp_wr = nn.Linear(NB, lp_order + 1)
            for lin in (self.lp_wl, self.lp_wr):
                nn.init.zeros_(lin.weight), nn.init.zeros_(lin.bias)
        self.frame = nn.GRU(DIN_PAD, F, batch_first=True)
        self.gru_a = nn.GRU(4 + F + N_ROWS, N, batch_first=True)
        self.gru_b = nn.GRU(N + F + N_ROWS, NB, batch_first=True)
        self.l1, self.l2 = nn.Linear(NB, H), nn.Linear(H, 3 * K)
        self.r1, self.r2 = nn.Linear(NB + 4, H), nn.Linear(H, 3 * K)
        self.register_buffer("mask_a", torch.ones(3 * N, N))  # block mask of GRU_A's recurrent matrix
        if self.bw_lp:  # start exactly on the predictor: the heads' means and log scales begin at zero offsets
            with torch.no_grad():
                for lin in (self.l2, self.r2):
                    lin.weight[K:].zero_(), lin.bias[K:].zero_()
                    if not self.bw_scale:
                        lin.bias[2 * K:].fill_(logscale_init)

    def x_features(self, x):
        """``x[B, T, 2]`` -> features of x_{t-1} ``[B, T, 4]`` (zero before the first sample)."""
        prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)
        return torch.cat([prev * self.x_scale, mulaw(prev)], -1)

    def lp_pred(self, x, b=None, base_l=None):
        """The linear prediction of the means: ``[B, T]`` for L and R (strictly past, plus L now for R)."""
        P = self.lp_order
        xl_now = x[..., 0] if base_l is None else x[..., 0] - base_l
        if self.lp_adapt:
            T = x.shape[1]
            hist = torch.cat([torch.zeros_like(x[:, :P]), x], 1).unfold(1, P, 1)[:, :T]  # [B, T, 2, P], oldest first
            cl = self.lp_l + self.lp_wl(b)
            cr = self.lp_wr(b)
            pl = (cl * hist[:, :, 0]).sum(-1)
            pr = ((self.lp_r + cr[..., :P]) * hist[:, :, 1]).sum(-1) + (self.lp_rl + cr[..., P]) * xl_now
            return pl, pr
        pad = torch.cat([torch.zeros_like(x[:, :P]), x], 1).transpose(1, 2)  # [B, 2, T + P]
        pl = Fn.conv1d(pad[:, :1], self.lp_l.view(1, 1, P))[:, 0, :x.shape[1]]
        pr = Fn.conv1d(pad[:, 1:], self.lp_r.view(1, 1, P))[:, 0, :x.shape[1]] + self.lp_rl * xl_now
        return pl, pr

    def _means(self, p, pred, logscale=None):
        K = self.K
        ls = p[..., 2 * K:] if logscale is None else p[..., 2 * K:] + logscale.unsqueeze(-1)
        if self.mu_rel:
            mu = self.mu_bound * torch.tanh(p[..., K:2 * K]) * ls.clamp(min=-12.0).exp()
        else:
            mu = p[..., K:2 * K] * self.mu_scale
        if pred is not None:
            mu = mu + pred.unsqueeze(-1)
        return torch.cat([p[..., :K], mu, ls], -1)

    def forward(self, x, feat, ev, state=None, base=None, x_past=None):
        """Teacher forced. ``x[B, T, 2]`` the audio in [-1, 1], ``feat[B, Fr, DIN_PAD]``, ``ev[B, T, N_ROWS]``.
        ``x_past``: the past the network sees (x_{t-1} inputs), if not x itself - the noisy past of noise-injection
        training (the target stays x; ``base`` must then be the predictor on that same noisy past; head R still takes
        the true L of the same sample). Returns the head params ``(pL, pR)`` ``[B, T, 3K]`` each, and the final states."""
        B, T, _ = x.shape
        s_f, s_a, s_b = state if state is not None else (None, None, None)
        hF, s_f = self.frame(feat, s_f)
        hFs = hF.repeat_interleave(self.hop, 1)[:, :T]
        xf = self.x_features(x if x_past is None else x_past)
        if self.training and self.x_noise > 0 and base is not None and x_past is None:
            rms = (base[1] - math.log(math.sqrt(3) / math.pi)).exp()  # back from the logistic scale to the rms
            rms_prev = torch.cat([rms[:, :1], rms[:, :-1]], 1)
            noisy = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1) + self.x_noise * rms_prev * torch.randn_like(x)
            xf = torch.cat([noisy * self.x_scale, mulaw(noisy.clamp(-1, 1))], -1)
        a, s_a = self.gru_a(torch.cat([xf, hFs, ev], -1), s_a)
        b, s_b = self.gru_b(torch.cat([a, hFs, ev], -1), s_b)
        pL = self.l2(torch.tanh(self.l1(b)))
        L = x[..., :1]
        z = torch.zeros_like(L)
        pR = self.r2(torch.tanh(self.r1(torch.cat([b, L * self.x_scale, mulaw(L), z, z], -1))))
        if self.bw_lp:  # base = (pred [B, T, 2], log scale [B, T, 2]) from backward_lp on the true past
            bp, bs = base
            pl, pr = self.lp_pred(x.float(), b.float(), bp[..., 0]) if self.lp_order else (0.0, 0.0)
            pL = self._means(pL.float(), bp[..., 0] + pl, bs[..., 0] if self.bw_scale else None)
            pR = self._means(pR.float(), bp[..., 1] + pr, bs[..., 1] if self.bw_scale else None)
        elif self.lp_order or self.mu_scale != 1.0:
            pl, pr = self.lp_pred(x.float(), b.float()) if self.lp_order else (None, None)
            pL, pR = self._means(pL.float(), pl), self._means(pR.float(), pr)
        return pL, pR, (s_f, s_a, s_b)

    def split(self, p):
        K = self.K
        return p[..., :K], p[..., K:2 * K], p[..., 2 * K:]

    def nll_bits(self, x, pL, pR):
        """Per-sample NLL in bits per channel ``[B, T, 2]``."""
        lpL = discretized_mol_logp(x[..., 0], *self.split(pL))
        lpR = discretized_mol_logp(x[..., 1], *self.split(pR))
        return -torch.stack([lpL, lpR], -1) / math.log(2)

    @torch.no_grad()
    def apply_mask(self):
        self.gru_a.weight_hh_l0.mul_(self.mask_a)

    @torch.no_grad()
    def export(self, path):
        """Weights for vst/ar/ArModel.h ``Model::load``: a header then float32 arrays, row-major."""
        def arr(t):
            return t.detach().float().cpu().contiguous().numpy()
        N, NB, F = self.N, self.NB, self.F
        Wa, Wb = arr(self.gru_a.weight_ih_l0), arr(self.gru_b.weight_ih_l0)
        parts = [
            arr(self.gru_a.weight_hh_l0 * self.mask_a), arr(self.gru_a.bias_hh_l0),   # A.Wh, A.bh
            arr(self.gru_b.weight_hh_l0), arr(self.gru_b.bias_hh_l0),                 # B.Wh, B.bh
            arr(self.frame.weight_hh_l0), arr(self.frame.bias_hh_l0),                 # Fr.Wh, Fr.bh
            Wa[:, :4], Wa[:, 4:4 + F], arr(self.gru_a.bias_ih_l0), Wa[:, 4 + F:].T,  # WxA, WcA, bcA, evA [rows][3N]
            Wb[:, :N], Wb[:, N:N + F], arr(self.gru_b.bias_ih_l0), Wb[:, N + F:].T,  # WiB, WcB, bcB, evB
            arr(self.frame.weight_ih_l0), arr(self.frame.bias_ih_l0),                 # WiF, biF
            arr(self.l1.weight), arr(self.l1.bias), arr(self.l2.weight), arr(self.l2.bias),
            arr(self.r1.weight), arr(self.r1.bias), arr(self.r2.weight), arr(self.r2.bias),
        ]
        if self.lp_order:
            parts += [arr(self.lp_l), arr(self.lp_r), arr(self.lp_rl)]
            if self.lp_adapt:
                parts += [arr(self.lp_wl.weight), arr(self.lp_wl.bias), arr(self.lp_wr.weight), arr(self.lp_wr.bias)]
        with open(path, "wb") as f:
            f.write(b"ARM3")
            f.write(struct.pack("<8i", N, NB, F, self.H, self.K, self.hop, DIN_PAD, N_ROWS))
            f.write(struct.pack("<2f2i", self.x_scale, self.mu_bound if self.mu_rel else self.mu_scale, self.lp_order,
                                int(self.lp_adapt) | (2 if self.bw_lp else 0) | (4 if self.bw_lp and self.bw_scale else 0)
                                | (8 if self.mu_rel else 0)))
            f.write(struct.pack("<2d", self.bw_gamma, self.bw_rho))
            for p in parts:
                p = np.ascontiguousarray(p, np.float32)
                f.write(struct.pack("<q", p.size))
                f.write(p.tobytes())


def block_mask(rows, cols, density, weight=None, generator=None):
    """8x4 block mask with ``density`` of the column blocks kept per group of 8 rows (strongest by norm, or random)."""
    G, CB = rows // 8, cols // 4
    keep = max(1, round(density * CB))
    if weight is not None:
        score = weight.detach().float().reshape(G, 8, CB, 4).pow(2).sum((1, 3))
    else:
        score = torch.rand(G, CB, generator=generator)
    idx = score.topk(keep, 1).indices
    m = torch.zeros(G, CB)
    m.scatter_(1, idx.cpu(), 1.0)
    return m.repeat_interleave(8, 0).repeat_interleave(4, 1)


def write_inputs(path, feat, x, events):
    """Inputs of vst/tools/ar_parity: ``feat[n_frames, DIN_PAD]``, ``x[T, 2]``, events ``(sample, row, value)``."""
    feat = np.ascontiguousarray(feat, np.float32)
    x = np.ascontiguousarray(x, np.float32)
    with open(path, "wb") as f:
        f.write(struct.pack("<4i", x.shape[0], feat.shape[0], feat.shape[1], len(events)))
        f.write(feat.tobytes())
        f.write(x.tobytes())
        for s, r, v in sorted(events):
            f.write(struct.pack("<iif", int(s), int(r), float(v)))


def lp_residual_bits(x, order=32, block=4800, bits=16):
    """Baseline of E0e's overfit check: bits per sample of the residual of an order-``order`` linear predictor fitted
    by least squares on each block of ``block`` samples itself (an oracle: its coefficients cost nothing), coded with
    a discretized logistic of the block's residual scale. ``x[T]`` in [-1, 1]. A model that cannot beat this on its
    own training passage is not learning."""
    x = np.asarray(x, np.float64)
    half = 1.0 / (2 ** bits - 1)
    tot, n = 0.0, 0
    for a in range(order, len(x) - block + 1, block):
        y = x[a:a + block]
        X = np.stack([x[a - 1 - k:a + block - 1 - k] for k in range(order)], 1)
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ coef
        s = max(np.std(e) * math.sqrt(3) / math.pi, 1e-7)
        cdf = lambda z: 0.5 * (1 + np.tanh(z / 2))
        p = cdf((e + half) / s) - cdf((e - half) / s)
        tot += -np.log2(np.maximum(p, 1e-300)).sum()
        n += len(e)
    return tot / max(1, n)


def stable_rows(a, rho):
    """For each row of ``a[B, P]``: are all roots of ``z^P - a_0 z^(P-1) - ... - a_(P-1)`` inside radius ``rho``? (the
    step-down / Schur-Cohn test of the predictor ``x_t = sum_k a_k x_(t-1-k)``; vst/ar/ArModel.h ``stable_at`` is the
    same arithmetic) -> bool ``[B]``."""
    a = np.asarray(a, np.float64)
    B, P = a.shape
    al = np.empty((B, P + 1))
    al[:, 0] = 1.0
    rk = 1.0
    for k in range(1, P + 1):
        rk *= rho
        al[:, k] = -a[:, k - 1] / rk
    ok = np.ones(B, bool)
    for m in range(P, 0, -1):
        km = al[:, m]
        ok &= np.abs(km) < 1
        km = np.where(ok, km, 0.0)  # keep the numbers finite on rows already failed
        d = 1 - km * km
        if m > 1:
            al[:, 1:m] = (al[:, 1:m] - km[:, None] * al[:, m - 1:0:-1]) / d[:, None]
    return ok


def stable_at(a, rho):
    return bool(stable_rows(np.asarray(a, np.float64)[None], rho)[0])


CAP_GRID, CAP_ROUNDS = 16, 4


def _scaled(a, s):
    """``a[B, P] * s[B]^(k+1)`` by repeated products (as the C++)."""
    out = np.empty_like(a)
    sk = np.ones(a.shape[0])
    for k in range(a.shape[1]):
        sk = sk * s
        out[:, k] = a[:, k] * sk
    return out


def cap_rows(a, rho):
    """Pull every pole of each row of ``a[B, P]`` in by the largest s in [0, 1] that leaves them inside ``rho`` (a grid
    search: CAP_ROUNDS rounds of CAP_GRID steps, s to 16^-4; the stable s form an interval [0, s*)); rows already
    inside are unchanged (ArModel.h ``cap_radius``: the same search)."""
    a = np.asarray(a, np.float64)
    bad = ~stable_rows(a, rho)
    if not bad.any():
        return a
    ab = a[bad]
    nb = len(ab)
    lo, w = np.zeros(nb), 1.0
    for _ in range(CAP_ROUNDS):
        w /= CAP_GRID
        cand = lo[:, None] + w * np.arange(1, CAP_GRID + 1)[None]
        st = stable_rows(_scaled(np.repeat(ab, CAP_GRID, 0), cand.reshape(-1)), rho).reshape(nb, CAP_GRID)
        lo = lo + (st * np.arange(1, CAP_GRID + 1)[None]).max(1) * w
    out = a.copy()
    out[bad] = _scaled(ab, lo)
    return out


def cap_radius(a, rho):
    return cap_rows(np.asarray(a, np.float64)[None], rho)[0]


def backward_lp(x, order=32, tau=0.05, gamma=0.999, hop=120, sr=24000, ridge=1e-9, rho=0.0):
    """The computed backward-adaptive linear prediction (docs/likelihood.md 10): exponentially weighted least squares
    over the past audio (time constant ``tau`` s), refitted at every frame start from the samples *before* it, poles
    pulled in by ``gamma`` (coefficient k scaled by gamma**k). ``x[T]`` -> ``(pred[T], coef[n_frames, order],
    resid_rms[n_frames])``: ``pred[t] = sum_k coef[f, k] x[t - 1 - k]`` for t in frame f; ``resid_rms`` is the running
    rms of the prediction error up to the frame start. Causal: frame f uses x[: f hop] only."""
    x = np.asarray(x, np.float64)
    T = len(x)
    n_frames = (T + hop - 1) // hop
    lam = math.exp(-1.0 / (tau * sr))
    G, g, a = np.zeros((order, order)), np.zeros(order), np.zeros(order)
    err2 = 1e-10
    gk = gamma ** np.arange(1, order + 1)
    pred = np.zeros(T)
    coef = np.zeros((n_frames, order))
    rms = np.zeros(n_frames)
    xp = np.concatenate([np.zeros(order), x])  # xp[t + order] = x[t]
    wts = lam ** np.arange(hop - 1, -1, -1)
    for f in range(n_frames):
        s0, s1 = f * hop, min(T, (f + 1) * hop)
        coef[f], rms[f] = a, math.sqrt(err2)
        # X[i, k] = x[s0 + i - 1 - k]
        X = np.stack([xp[s0 + order - 1 - k:s1 + order - 1 - k] for k in range(order)], 1)
        y = x[s0:s1]
        pred[s0:s1] = X @ a
        w = wts[hop - (s1 - s0):]
        L = lam ** (s1 - s0)
        G = L * G + (X * w[:, None]).T @ X
        g = L * g + (X * w[:, None]).T @ y
        err2 = L * err2 + (1 - L) * float(np.mean((y - X @ a) ** 2))
        a = np.linalg.solve(G + (ridge * np.trace(G) / order + 1e-12) * np.eye(order), g) * gk
        if rho > 0:
            a = cap_radius(a, rho)
    return pred, coef, rms


def backward_lp_batch(x, order=32, tau=0.05, gamma=0.999, hop=120, sr=24000, ridge=1e-9, rho=0.0):
    """``backward_lp`` for a batch ``x[B, T]`` (numpy, or a torch tensor: then on its device), vectorised over the
    frames: the per-frame statistics at once, the exponential recursion of the Gram matrices, every frame's solve and
    stability cap in one call, then the predictions. Frame f's fit is used from frame f + 1 on, so the whole sequence
    of fits does not depend on the predictions: the same numbers as the per-frame loop (to rounding; tests).
    -> ``(pred[B, T], resid_rms[B, n_frames])`` in float64. Training computes each crop's predictor with it (on the
    noisy past when the model is trained against its own drift)."""
    is_t = torch.is_tensor(x)
    if is_t:
        dev = x.device
        xx = x.double()
        zeros = lambda *sh: torch.zeros(*sh, dtype=torch.float64, device=dev)
        cat, ein = (lambda l, ax: torch.cat(l, ax)), torch.einsum
    else:
        xx = np.asarray(x, np.float64)
        zeros = lambda *sh: np.zeros(sh)
        cat, ein = (lambda l, ax: np.concatenate(l, ax)), np.einsum
    B, T = xx.shape
    nf = (T + hop - 1) // hop
    P = order
    lam = math.exp(-1.0 / (tau * sr))
    Lh = lam ** hop
    xpad = cat([zeros(B, P), xx, zeros(B, nf * hop - T)], 1)  # xpad[:, P + t] = x[t]
    if is_t:  # X[b, t, k] = x[t - 1 - k]
        X = xpad[:, :nf * hop + P - 1].unfold(1, P, 1).flip(2)
        w = torch.tensor(lam ** np.arange(hop - 1, -1, -1), device=dev)
    else:
        X = np.lib.stride_tricks.sliding_window_view(xpad[:, :nf * hop + P - 1], P, axis=1)[..., ::-1]
        w = lam ** np.arange(hop - 1, -1, -1)
    Xf = X.reshape(B, nf, hop, P)
    yf = xpad[:, P:].reshape(B, nf, hop)
    Xw = Xf * w[None, None, :, None]
    S = ein("bfik,bfij->bfkj", Xw, Xf)
    s = ein("bfik,bfi->bfk", Xw, yf)
    G, g = zeros(B, nf, P, P), zeros(B, nf, P)
    Gc, gc = zeros(B, P, P), zeros(B, P)
    for f in range(nf):  # the recursion (a full frame's decay each time: only the last frame can be partial, and its
        Gc = Lh * Gc + S[:, f]  # fit is never used)
        gc = Lh * gc + s[:, f]
        G[:, f], g[:, f] = Gc, gc
    tr = ein("bfkk->bf", G)
    eye = torch.eye(P, dtype=torch.float64, device=dev) if is_t else np.eye(P)
    A = G + (ridge * tr / P + 1e-12)[..., None, None] * eye
    gk = gamma ** np.arange(1, P + 1)
    if is_t:
        a = torch.linalg.solve(A, g) * torch.tensor(gk, device=dev)
        if rho > 0:  # the stability test is 32 tiny sequential steps: vectorised numpy beats GPU launches
            a = torch.from_numpy(cap_rows(a.reshape(-1, P).cpu().numpy(), rho)).to(dev).view(B, nf, P)
        coef = torch.cat([zeros(B, 1, P), a[:, :-1]], 1)
    else:
        a = np.linalg.solve(A, g[..., None])[..., 0] * gk
        if rho > 0:
            a = cap_rows(a.reshape(-1, P), rho).reshape(B, nf, P)
        coef = np.concatenate([zeros(B, 1, P), a[:, :-1]], 1)
    pf = ein("bfik,bfk->bfi", Xf, coef)
    e = ((yf - pf) ** 2).mean(-1)  # [B, nf]
    rms = zeros(B, nf)
    err2 = 1e-10
    for f in range(nf):
        rms[:, f] = err2 ** 0.5
        err2 = Lh * err2 + (1 - Lh) * e[:, f]
    return pf.reshape(B, nf * hop)[:, :T], rms


backward_lp_torch = backward_lp_batch  # (the earlier name)


BW_ORDER, BW_TAU, BW_GAMMA, BW_FLOOR = 32, 0.05, 0.999, 1e-6


def base_inputs(x, hop=120, gamma=BW_GAMMA, rho=0.0):
    """``x[T, 2]`` -> the ``base`` of ``ARModel.forward``: per sample the backward prediction ``[T, 2]`` and the log of
    its logistic scale ``[T, 2]`` (running error rms * sqrt(3) / pi, floored)."""
    preds, scales = [], []
    for c in range(x.shape[1]):
        pred, _, rms = backward_lp(x[:, c], BW_ORDER, BW_TAU, gamma, hop, rho=rho)
        preds.append(pred)
        scales.append(np.log(np.maximum(np.repeat(rms, hop)[:len(pred)], BW_FLOOR) * math.sqrt(3) / math.pi))
    return np.stack(preds, 1).astype(np.float32), np.stack(scales, 1).astype(np.float32)

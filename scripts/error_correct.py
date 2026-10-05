"""The physics' MIDI-predictable error applied as a correction to its sound (docs/physics_revamp.md 15.7).

    python scripts/error_correct.py fit --out runs/physics_revamp/error16 --save runs/physics_revamp/correct/predictor.pt
    python scripts/error_correct.py listen data/maestro24k --predictor runs/physics_revamp/correct/predictor.pt \\
        --model runs/physics_revamp/stereo/train/last.pt --manifest samples/physics_revamp/eq/manifest.json \\
        --out samples/physics_revamp/correct

``fit``: ``error_bound.py``'s predictor (the piano roll and pedals +-0.6 s, and a causal branch over the last 2.5 s;
256 channels; ``--causal``: the MIDI up to the frame only, plus ``--lookahead`` frames) on all of ``--out``'s
training pieces, early-stopped on a tenth of them: the error recording − render
(dB per 20 ms frame and 1/3-octave band, the render's level matched per piece, both over the floor + 10 dB) as a
function of the MIDI. Saved with its training mean per band. The input is the MIDI only, so the prediction cannot
cancel the render's own fluctuations (15.3).

``Corrector``: for a rendered excerpt (piece, start, audio), the predicted error at every frame of a 2048-point Hann
STFT (hop 480, the analysis' frames), interpolated across the bands' centres in log frequency (flat beyond the ends),
clamped to +-``CLAMP`` dB, applied to both channels' magnitudes and resynthesised (overlap-add). ``mode="mean"``
applies only the training mean per band (a fixed EQ, as ``eq_from_error.py``), ``"full"`` the whole prediction,
``"live"`` the whole prediction through ``GraphicEQ`` (causal, no look-ahead: what a live engine would run).
The predictor was fitted on the stereo-trained physics without the residual, so that is the render to correct.

``listen``: the manifest's excerpts rendered by ``--model`` (physics, no per-strike variation, 1 s of warm-up
discarded), as rendered, with the mean correction, and with the full one; ``<i>_ab.wav``: recording, physics, mean,
full (0.5 s between), each scaled to the recording's energy; ``README.md`` gives the correction's size per excerpt.

``scripts/paired_eval.py`` scores a corrected model with a spec ending ``+full=<predictor>`` or ``+mean=<predictor>``.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from error_predict import BANDS, HOP, NF, SR, context, load  # noqa: E402

PAST = 127  # the causal branch's reach in frames (2.54 s)
MIN_BETWEEN_BINS = 4  # a band's between-partials reading needs this many bins outside the partials' regions
CLAMP = 12.0


class Net(nn.Module):
    """``error_bound.py``'s predictor: a dilated CNN on the roll (+-0.6 s) plus a causal one over the last 2.5 s.
    ``causal``: both branches see only the frames up to ``lookahead`` frames past the one predicted (the same
    weights' shapes, padded on the left only), as a real-time engine would."""

    def __init__(self, ch, bands, w=256, causal=False, lookahead=0):
        super().__init__()
        self.causal, self.lookahead = causal, lookahead
        pad = (lambda d: 0) if causal else (lambda d: 2 * d)
        self.a = nn.Sequential(nn.Conv1d(ch, w, 5, padding=pad(1)), nn.GELU(),
                               nn.Conv1d(w, w, 5, padding=pad(2), dilation=2), nn.GELU(),
                               nn.Conv1d(w, w, 5, padding=pad(4), dilation=4), nn.GELU(),
                               nn.Conv1d(w, w, 5, padding=pad(8), dilation=8), nn.GELU(),
                               nn.Conv1d(w, bands, 1))
        self.convs = nn.ModuleList([nn.Conv1d(ch if i == 0 else w, w, 3, dilation=2 ** i) for i in range(6)])
        self.b_out = nn.Conv1d(w, bands, 1)

    def forward(self, x):
        if self.causal and self.lookahead:
            x = F.pad(x[..., self.lookahead:], (0, self.lookahead))
        h = x
        for i, c in enumerate(self.convs):
            h = F.gelu(c(F.pad(h, (2 * 2 ** i, 0))))
        if self.causal:
            a = x
            for m in self.a:
                if isinstance(m, nn.Conv1d) and m.kernel_size[0] > 1:
                    a = F.pad(a, ((m.kernel_size[0] - 1) * m.dilation[0], 0))
                a = m(a)
        else:
            a = self.a(x)
        return a + self.b_out(h)


def roll_features(on, snd, H):
    """The predictor's input ``[..., F, 178]`` from ``context``'s rolls and hand features (pedals last)."""
    return np.concatenate([on.astype(np.float32) / 127, snd.astype(np.float32) / 127, H[..., -2:]], -1).astype(np.float32)


class Corrector:
    def __init__(self, path, root, device):
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.split = st.get("split", False)
        self.net = Net(st["ch"], len(st["mean"]), st["width"], st.get("causal", False),
                       st.get("lookahead", 0)).to(device).eval()
        self.net.load_state_dict(st["state"])
        self.mean = torch.tensor(st["mean"], dtype=torch.float32, device=device)
        self.root, self.device = root, device
        with open(os.path.join(root, "index.json")) as f:
            self.meta = {p["id"]: p for p in json.load(f)}
        self.midi = {}
        f = np.fft.rfftfreq(NF, 1 / SR)
        centres = np.log2([np.sqrt(lo * hi) for lo, hi in BANDS])
        lf = np.log2(np.maximum(f, 1.0))
        W = np.zeros((len(f), len(BANDS)))  # linear interpolation in log f between band centres, flat beyond
        for j, x in enumerate(np.clip(lf, centres[0], centres[-1])):
            k = min(np.searchsorted(centres, x, side="right") - 1, len(BANDS) - 2)
            a = (x - centres[k]) / (centres[k + 1] - centres[k])
            W[j, k], W[j, k + 1] = 1 - a, a
        self.W = torch.tensor(W, dtype=torch.float32, device=device)  # [bins, bands]

    def predict(self, piece, t0, n_frames):
        """Predicted error (dB) ``[n_frames, bands]`` at frames centred on ``t0 + j * HOP / SR``."""
        if piece not in self.midi:
            with np.load(os.path.join(self.root, self.meta[piece]["midi"])) as z:
                self.midi[piece] = {k: z[k] for k in z.files}
        z = self.midi[piece]
        times = t0 + (np.arange(-PAST, n_frames)) * HOP / SR
        h, on, snd = context(z["notes"], z["sustain_t"], z["sustain_v"], z["soft_t"], z["soft_v"], times)
        x = torch.tensor(roll_features(on, snd, h)).T[None].to(self.device)
        with torch.no_grad():
            return (self.net(x)[0].T + self.mean)[PAST:]

    def apply(self, audio, piece, t0, mode="full"):
        """``audio [ch, T]`` (torch) starting at ``t0`` s into ``piece``, corrected; same shape."""
        assert not self.split, "a split predictor corrects the parts (SplitCorrected), not the mixed audio"
        T = audio.shape[-1]
        if mode == "live":  # the causal graphic equaliser a live engine would run (no look-ahead)
            db = self.predict(piece, t0, T // HOP + 1).clamp(-CLAMP, CLAMP).cpu().numpy()
            y = GraphicEQ().apply(audio.double().cpu().numpy(), db, HOP)
            return torch.tensor(y, dtype=audio.dtype, device=audio.device)
        w = torch.hann_window(NF, device=audio.device)
        S = torch.stft(audio.float(), NF, HOP, window=w, center=True, return_complex=True)  # [ch, bins, frames]
        if mode == "mean":
            db = self.mean[None].expand(S.shape[-1], -1)
        else:
            db = self.predict(piece, t0, S.shape[-1])
        g = 10 ** ((db @ self.W.T).clamp(-CLAMP, CLAMP) / 20)  # [frames, bins]
        return torch.istft(S * g.T[None], NF, HOP, window=w, center=True, length=T).to(audio.dtype)


class Corrected(nn.Module):
    """A model whose rendered audio is corrected; ``piece_names`` (the dataset's piece ids, by index) must be set
    before rendering a batch (``scripts/paired_eval.py`` does)."""

    def __init__(self, model, corrector, mode):
        super().__init__()
        self.model, self.corrector, self.mode = model, corrector, mode
        self.cfg = model.cfg
        self.piece_names = None

    def forward(self, b, n, **kw):
        out = self.model(b, n, **kw)
        sr = self.cfg.sample_rate
        ys = [self.corrector.apply(y, self.piece_names[int(p)], int(s) / sr, self.mode)
              for y, p, s in zip(out["audio"], b["piece"], b["start"])]
        out["audio"] = torch.stack(ys)
        return out


class GraphicEQ:
    """A causal graphic equaliser a live engine can run: one RBJ peaking biquad per band of ``BANDS`` in series
    (centre the band's geometric centre, bandwidth the band's), the filters' gains solved from the target gains
    through their interaction matrix (each filter's response as power averaged over every band, measured at ``G0`` dB
    and taken as linear in the gain; after Valimaki & Liski 2017, cited, who match it at the centres), then refined
    once, so the cascade's band powers land on the targets (the targets are band powers; near Nyquist a peaking
    filter's band is squeezed, so its centre gain says little about its band's power). No look-ahead: the latency is
    the filters' own group delay (minimum phase)."""

    G0 = 6.0

    def __init__(self, sr=SR):
        self.sr = sr
        self.fc = np.array([np.sqrt(lo * hi) for lo, hi in BANDS])
        bw = np.array([np.log2(hi / lo) for lo, hi in BANDS])
        self.q = np.sqrt(2 ** bw) / (2 ** bw - 1)
        self.f = np.concatenate([np.geomspace(lo, hi, 24, endpoint=False) for lo, hi in BANDS])
        self.band_of = np.repeat(np.arange(len(BANDS)), 24)
        resp = np.stack([self.band_db(np.where(np.arange(len(BANDS)) == j, self.G0, 0.0))
                         for j in range(len(BANDS))], 1)  # [bands, filters]
        self.Binv = np.linalg.inv(resp / self.G0)

    def sos(self, g_db):
        """``[..., bands]`` filter gains (dB) -> second-order sections ``[..., bands, 6]`` (RBJ peaking)."""
        A = 10 ** (g_db / 40)
        w0 = 2 * np.pi * self.fc / self.sr
        al = np.sin(w0) / (2 * self.q)
        c = np.cos(w0)
        b0, b1, b2 = 1 + al * A, -2 * c * np.ones_like(A), 1 - al * A
        a0, a1, a2 = 1 + al / A, -2 * c * np.ones_like(A), 1 - al / A
        return np.stack([b0 / a0, b1 / a0, b2 / a0, np.ones_like(A), a1 / a0, a2 / a0], -1)

    def response_db(self, g_db, f):
        from scipy.signal import sosfreqz

        _, h = sosfreqz(self.sos(np.asarray(g_db, float)), worN=np.asarray(f, float), fs=self.sr)
        return 20 * np.log10(np.abs(h) + 1e-30)

    def band_db(self, g_db):
        """The cascade's power averaged over each band (dB) for filter gains ``g_db [bands]``."""
        p = 10 ** (self.response_db(g_db, self.f) / 10)
        return 10 * np.log10(np.bincount(self.band_of, p) / 24)

    def gains_for(self, target_db):
        """Filter gains ``[F, bands]`` whose cascade's band powers give ``target_db [F, bands]`` (a linear solve, then
        one correction from the cascade's actual band powers)."""
        t = np.atleast_2d(target_db)
        g = t @ self.Binv.T
        err = t - np.stack([self.band_db(x) for x in g])
        return (g + err @ self.Binv.T).reshape(np.shape(target_db))

    def apply(self, x, target_db, hop, sub=120, delay_frames=1):
        """``x [ch, T]`` through the equaliser whose target ``target_db [F, bands]`` holds for frames ``hop`` samples
        apart; the gains are interpolated every ``sub`` samples and read ``delay_frames`` frames late (frame ``j``'s
        prediction uses the MIDI up to its centre, so at sample ``s`` only frames up to ``s / hop`` are known)."""
        from scipy.signal import sosfilt

        g = self.gains_for(np.asarray(target_db, float))
        T = x.shape[-1]
        y = np.empty_like(x)
        zi = np.zeros((len(BANDS), x.shape[0], 2))
        for s in range(0, T, sub):
            j = np.clip(s / hop - delay_frames, 0, len(g) - 1)
            j0 = int(j)
            j1 = min(j0 + 1, len(g) - 1)
            gs = g[j0] + (j - j0) * (g[j1] - g[j0])
            y[:, s:s + sub], zi = sosfilt(self.sos(gs), x[:, s:s + sub], axis=-1, zi=zi)
        return y


class SplitCorrected(nn.Module):
    """The physics' render corrected per part, as a live engine could: the strings (with the sympathetic strings) and
    the noises (knock, impulse, mechanism noises, the floor) each rebuilt through the room from the model's outputs
    and each through its own ``GraphicEQ``: the strings towards the split predictor's error at the partials, the
    noises towards its error between them (``error_correct.py fit --split --causal``). ``piece_names`` as
    ``Corrected``."""

    def __init__(self, model, corrector):
        super().__init__()
        assert corrector.split, "needs a --split predictor"
        self.model, self.corrector, self.cfg = model, corrector, model.cfg
        self.eq = GraphicEQ(model.cfg.sample_rate)
        self.piece_names = None

    def parts(self, out, cond):
        """``(strings, noises)`` ``[B, ch, T]`` after the room; the floor (and anything else) goes with the noises."""
        from pianonn.dsp import fft_convolve

        tonal = out["strings_bus"]  # [B, 2, ch, T]
        if "symp" in out:
            tonal = torch.stack([tonal[:, 0] + out["symp"], tonal[:, 1]], 1)
        ir = self.model.room(cond)
        a_t = fft_convolve(tonal, ir).sum(1)
        return a_t, out["audio"] - a_t

    def correct(self, out, cond, where, n):
        """``out["audio"]`` corrected; ``where``: per batch item (piece id, s of the piece at the render's start)."""
        a_t, a_x = self.parts(out, cond)
        ys = []
        nb = len(BANDS)
        for i, (piece, t0) in enumerate(where):
            db = self.corrector.predict(piece, t0, n // HOP + 1).clamp(-CLAMP, CLAMP).cpu().numpy()
            yt = self.eq.apply(a_t[i].double().cpu().numpy(), db[:, :nb], HOP)
            yx = self.eq.apply(a_x[i].double().cpu().numpy(), db[:, nb:], HOP)
            ys.append(torch.tensor(yt + yx, dtype=out["audio"].dtype, device=out["audio"].device))
        out["audio"] = torch.stack(ys)
        return out

    def forward(self, b, n, **kw):
        out = self.model(b, n, **kw)
        sr = self.cfg.sample_rate
        return self.correct(out, b["condition"], [(self.piece_names[int(p)], int(s) / sr)
                                                  for p, s in zip(b["piece"], b["start"])], n)


def fit(args):
    D = load(args.out)
    C, Fr, B = D["rec"].shape
    ren = D["ren"] + D["gain"][:, None, None]
    fl = {pid: np.percentile(D["rec"][D["piece"] == pid].reshape(-1, B), 2, axis=0) for pid in np.unique(D["piece"])}
    fl = np.stack([fl[p] for p in D["piece"]])[:, None, :]
    if args.split:  # the error at the sounding keys' partials and between them (render --split), each band
        g = D["gain"][:, None, None]
        rp, mp, rb, mb = D["rec_p"], D["ren_p"] + g, D["rec_b"], D["ren_b"] + g
        vp = (rp > fl + 10) & (mp > fl + 10)
        vb = (rb > fl + 6) & (mb > fl + 6) & (D["n_between"] >= MIN_BETWEEN_BINS)
        valid = np.concatenate([vp, vb], -1)
        y = np.where(valid, np.concatenate([rp - mp, rb - mb], -1), np.nan).astype(np.float32)
        valid[:, :PAST] = False
        y[:, :PAST] = np.nan
        B = y.shape[-1]
    else:
        valid = (D["rec"] > fl + 10) & (ren > fl + 10)
        valid[:, :PAST] = False
        y = np.where(valid, D["rec"] - ren, np.nan).astype(np.float32)
    print(f"targets: {B} per frame, {100 * np.isfinite(y).mean():.0f} % valid", flush=True)
    train = D["split"] == "train"
    rng = np.random.default_rng(0)
    tp = np.unique(D["piece"][train])
    es = train & np.isin(D["piece"], rng.choice(tp, max(1, len(tp) // 10), replace=False))
    idx, es_ix = np.nonzero(train & ~es)[0], np.nonzero(es)[0]
    held = np.nonzero(~train)[0]
    X = torch.tensor(roll_features(D["on"], D["snd"], D["H"])).transpose(1, 2)
    Y = torch.tensor(np.nan_to_num(y, nan=0.0)).transpose(1, 2)
    Mk = torch.tensor(np.isfinite(y), dtype=torch.float32).transpose(1, 2)
    mu = np.nanmean(y[idx].reshape(-1, B), 0)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    mean = torch.tensor(mu)[None, :, None].to(dev)
    torch.manual_seed(0)
    net = Net(X.shape[1], B, args.width, args.causal, args.lookahead).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)

    def predict(sel):
        with torch.no_grad():
            return torch.cat([(net(X[sel[s: s + 32]].to(dev)) + mean).cpu() for s in range(0, len(sel), 32)])

    def mse(sel):
        P = predict(sel)
        return float(((P - Y[sel]) ** 2 * Mk[sel]).sum() / Mk[sel].sum())

    def var(sel):
        m = Mk[sel]
        return float(((Y[sel] - torch.tensor(mu)[None, :, None]) ** 2 * m).sum() / m.sum())

    best, state, bad = np.inf, None, 0
    ix = torch.tensor(idx)
    for ep in range(args.max_epochs):
        net.train()
        perm = ix[torch.randperm(len(ix))]
        for s in range(0, len(perm), 16):
            i = perm[s: s + 16]
            m, t = Mk[i].to(dev), Y[i].to(dev)
            loss = ((net(X[i].to(dev)) + mean - t) ** 2 * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        v = mse(es_ix)
        print(f"epoch {ep + 1}: early-stopping mse {v:.3f}", flush=True)
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(state)
    net.eval()
    share = 1 - mse(held) / var(held)
    print(f"held-out share of the error explained: {share:.3f} ({len(idx)} clips fitted, {len(held)} held out)")
    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    per = []
    Ph = predict(held)
    for j in range(B):
        m = Mk[held][:, j]
        if m.sum() > 0:
            P = Ph[:, j]
            r = float((((P - Y[held][:, j]) ** 2) * m).sum() / m.sum())
            v = float((((Y[held][:, j] - mu[j]) ** 2) * m).sum() / m.sum())
            per.append(1 - r / v)
        else:
            per.append(float("nan"))
    if args.split:
        nb = len(BANDS)
        print("held-out share per band, partials:", " ".join(f"{x:.2f}" for x in per[:nb]))
        print("held-out share per band, between: ", " ".join(f"{x:.2f}" for x in per[nb:]))
    floors = {pid: f[0].astype(np.float32) for pid, f in zip(D["piece"], fl)}  # the recording's floor per band
    gains = {pid: float(np.mean(D["gain"][D["piece"] == pid])) for pid in np.unique(D["piece"])}  # render -> recording
    torch.save({"state": state, "mean": mu, "ch": X.shape[1], "width": args.width, "held_share": share,
                "per_target": per, "split": bool(args.split), "causal": bool(args.causal),
                "lookahead": args.lookahead, "data": args.out, "floors": floors, "gains": gains},
               args.save)
    print("saved", args.save)


def listen(args):
    import soundfile as sf

    from pianonn import measures as M
    from pianonn.render import load_variant

    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    lab, model, _ = load_variant(f"phys={args.model}:physics", device=dev)
    model.strike_on = False
    cor = Corrector(args.predictor, args.data, dev)
    with open(args.manifest) as f:
        man = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    sr = model.cfg.sample_rate
    gap = np.zeros((sr // 2, 2))
    L = [f"# The physics with its MIDI-predictable error corrected ({len(man['excerpts'])} excerpts)", "",
         f"`{args.model}` (physics, no per-strike variation), predictor `{args.predictor}`. `<i>_ab.wav`: recording, "
         "physics, mean correction (a fixed EQ), full correction; each scaled to the recording's energy. Size of the "
         "time-varying part of the correction (the full prediction less its mean, rms over frames and bands):", "",
         "| excerpt | piece, start | varying part (dB rms) |", "|---|---|---|"]
    for i, e in enumerate(man["excerpts"]):
        ev = [{"piece": e["piece"], "onset": float(e["start_s"])}]
        c = M.render_clips(args.data, ev, [(lab, model, False)], model.cfg, dev, pre=0.0, post=man["seconds"], batch=1)
        rec, ren = c["recording"][0], c[lab][0]
        x = torch.tensor(ren.T, device=dev)
        outs = {"physics": ren, "mean": cor.apply(x, e["piece"], e["start_s"], "mean").cpu().numpy().T.astype(np.float64),
                "full": cor.apply(x, e["piece"], e["start_s"], "full").cpu().numpy().T.astype(np.float64)}
        db = cor.predict(e["piece"], e["start_s"], len(ren) // HOP).cpu().numpy()
        vary = float(np.sqrt(np.mean((db - db.mean(0)) ** 2)))
        scaled = {k: v * np.sqrt(np.sum(rec ** 2) / np.sum(v ** 2)) for k, v in outs.items()}
        sf.write(os.path.join(args.out, f"{i}_recording.wav"), rec.astype(np.float32), sr)
        for k, v in scaled.items():
            sf.write(os.path.join(args.out, f"{i}_{k}.wav"), v.astype(np.float32), sr)
        sf.write(os.path.join(args.out, f"{i}_ab.wav"), np.concatenate(
            [rec, gap, scaled["physics"], gap, scaled["mean"], gap, scaled["full"]]).astype(np.float32), sr)
        L.append(f"| {i} | `{e['piece']}` at {e['start_s']:.1f} s | {vary:.2f} |")
        print(L[-1], flush=True)
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def listen_split(args):
    """The manifest's excerpts: recording, the physics, the band correction (``--total``, a total-error predictor),
    and the split correction (``--predictor``, a split predictor) on the physics with ``--options`` (load_variant
    options, e.g. ``body_ring_ms=...``)."""
    import soundfile as sf

    from pianonn import measures as M
    from pianonn.render import load_variant

    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    lab, model, _ = load_variant(f"phys={args.model}:physics", device=dev)
    _, final, _ = load_variant(f"final={args.model}:physics" + (f":{args.options}" if args.options else ""), device=dev)
    for m in (model, final):
        m.strike_on = False
    total = Corrector(args.total, args.data, dev)
    sc = SplitCorrected(final, Corrector(args.predictor, args.data, dev))

    class At(nn.Module):  # render_clips' model: the split correction at a known piece and start
        def __init__(self):
            super().__init__()
            self.cfg, self.where = final.cfg, None

        def forward(self, b, n, **kw):
            return sc.correct(final(b, n, **kw), b["condition"], [self.where], n)

    at = At()
    with open(args.manifest) as f:
        man = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    sr = model.cfg.sample_rate
    gap = np.zeros((sr // 2, 2))
    L = [f"# The physics corrected per part ({len(man['excerpts'])} excerpts)", "",
         f"`{args.model}` (physics, no per-strike variation). `<i>_ab.wav`: recording, physics, band correction "
         f"(`{args.total}` on the mixed render), split correction (`{args.predictor}`: the strings and the noises each "
         f"through a causal graphic equaliser; physics options `{args.options}`); each scaled to the recording's "
         "energy.", ""]
    for i, e in enumerate(man["excerpts"]):
        ev = [{"piece": e["piece"], "onset": float(e["start_s"])}]
        at.where = (e["piece"], float(e["start_s"]) - M.WARMUP)
        c = M.render_clips(args.data, ev, [(lab, model, False), ("split", at, False)], model.cfg, dev, pre=0.0,
                           post=man["seconds"], batch=1)
        rec, ren = c["recording"][0], c[lab][0]
        band = total.apply(torch.tensor(ren.T, device=dev), e["piece"], e["start_s"], "full").cpu().numpy().T
        outs = {"physics": ren, "band": band.astype(np.float64), "split": c["split"][0]}
        scaled = {k: v * np.sqrt(np.sum(rec ** 2) / np.sum(v ** 2)) for k, v in outs.items()}
        sf.write(os.path.join(args.out, f"{i}_recording.wav"), rec.astype(np.float32), sr)
        for k, v in scaled.items():
            sf.write(os.path.join(args.out, f"{i}_{k}.wav"), v.astype(np.float32), sr)
        sf.write(os.path.join(args.out, f"{i}_ab.wav"), np.concatenate(
            [rec, gap, scaled["physics"], gap, scaled["band"], gap, scaled["split"]]).astype(np.float32), sr)
        L.append(f"- {i}: `{e['piece']}` at {e['start_s']:.1f} s")
        print(L[-1], flush=True)
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fit", "listen", "listen_split"))
    ap.add_argument("data", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--split", action="store_true", help="fit the partials' and the between-partials' error per band "
                    "(42 targets; data rendered with error_predict.py render --split)")
    ap.add_argument("--causal", action="store_true", help="predict from the MIDI up to the frame only (plus "
                    "--lookahead frames): what a real-time engine could use")
    ap.add_argument("--lookahead", type=int, default=0, help="with --causal: frames of future MIDI seen (20 ms each)")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--predictor")
    ap.add_argument("--model")
    ap.add_argument("--manifest")
    ap.add_argument("--total", help="listen_split: a total-error predictor (the band correction)")
    ap.add_argument("--options", default="", help="listen_split: load_variant options for the split-corrected physics")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"fit": fit, "listen": listen, "listen_split": listen_split}[args.stage](args)


if __name__ == "__main__":
    main()

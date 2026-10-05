"""Is the physics' error predictable from the MIDI? (docs/physics_revamp.md 15)

    python scripts/error_predict.py render data/maestro24k --model phys=<ckpt>:physics --out <dir> [--hours 8]
    python scripts/error_predict.py fit --out <dir>

``render``: 10 s clips of 2018 (non-overlapping, a random subset of every piece, ``--hours`` in all, after the draw's
first ``--skip-hours``: chunks ``data_s<skipped clips>_<i>.npz``, loaded together with the others), rendered by the
physics (no residual, no per-strike variation, one noise seed), and per 20 ms frame (2048-point Hann, both channels'
power summed) the level in ``BANDS`` (dB) of the recording and of the render; the recording again with each positive
control added (unless ``--no-controls``); the MIDI context per frame (hand features and the piano roll); with
``--split``, each band's power split into that at the sounding keys' partials (the model's partial frequencies, within
the main lobe of a 4096-point Blackman-Harris window or ~7 cents) and that between them, with the count of between bins. Writes ``data_<i>.npz`` per
chunk.

``fit``: the error e = recording − render (dB) per frame and band, the render level matched per piece (energy ratio
over the piece's other clips); frames where the recording is under its piece's floor in the band (2nd percentile) +
10 dB left out. Predictors, fitted on the training pieces and judged on the validation and test pieces:
- P1 main effects: a constant per band plus one per bin of each of time since the latest onset, its velocity, its
  register, the sustain pedal, the soft pedal and the number of notes sounding (least squares);
- P2 an MLP on hand features (the latest two onsets, onsets in the last 0.1 / 0.5 s, notes sounding per octave with
  their velocity and age, pedals, the render's band levels and their change);
- P3 a convolutional net on the piano roll (onsets and sounding notes with velocity, 88 keys), the pedals and the
  render's band levels (dilated, a window of about +-0.6 s around the frame).
Reported per band: the held-out share of the error's variance explained (around the training pieces' mean per band,
so a constant offset per band does not count), and for each positive control the share of its known change in the
error that the predictor trained on the controlled recordings recovers on held-out pieces.

Positive controls (``CONTROLS``): for every note, a decaying sine at 2.5 f0 (between partials 2 and 3, tau 0.25 s,
amplitude prop. to velocity) added to the recording at -15 / -25 / -35 dB re the clip's rms: a "missing mechanism"
that depends on the MIDI in a known way, so a null result reads as "nothing like this above that level".
"""

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

SR = 24000
NF, HOP = 2048, 480
BANDS = [(30.0, 100.0)] + [(100.0 * 2 ** (k / 3), 100.0 * 2 ** ((k + 1) / 3)) for k in range(20)]  # to 10.2 kHz
CONTROLS = (-15.0, -25.0, -35.0)
CLIP = 10.0


def band_db(x):
    """``[F, bands]`` dB of the power summed over channels per frame, and the frames' centre times (s)."""
    w = np.hanning(NF)
    idx = np.arange(0, len(x) - NF + 1, HOP)
    f = np.fft.rfftfreq(NF, 1 / SR)
    M = np.stack([((f >= lo) & (f < hi)).astype(np.float32) for lo, hi in BANDS], 1)  # [F, bands]
    out = []
    for s in range(0, len(idx), 256):
        fr = np.stack([x[i: i + NF] for i in idx[s: s + 256]])  # [n, NF, ch]
        P = (np.abs(np.fft.rfft(fr * w[None, :, None], axis=1)) ** 2).sum(-1)
        out.append(P @ M)
    return 10 * np.log10(np.concatenate(out) + 1e-12).astype(np.float32), (idx + NF / 2) / SR


NS = 4096  # the split's window: 4-term Blackman-Harris (sidelobes < -92 dB; a Hann's spill, -31 dB just outside its
# main lobe, is as loud as the energy between partials), twice the analysis' length so the partial regions stay narrow
PARTIAL_TOL_BINS = 4.5  # half-width of a partial's region: the main lobe (4 bins of 5.9 Hz) and a little
PARTIAL_TOL_REL = 0.004  # or ~7 cents, where wider (tuning drift of the high partials)


def _blackman_harris(n):
    a = (0.35875, 0.48829, 0.14128, 0.01168)
    k = 2 * np.pi * np.arange(n) / n
    return a[0] - a[1] * np.cos(k) + a[2] * np.cos(2 * k) - a[3] * np.cos(3 * k)


def key_partial_masks(freqs):
    """``[88, bins]`` bool on the split's ``NS``-point grid: the bins within a partial's region of each key (``freqs
    [88, P]`` Hz, the model's)."""
    f = np.fft.rfftfreq(NS, 1 / SR)
    df = f[1]
    out = np.zeros((freqs.shape[0], len(f)), bool)
    for k, fk in enumerate(freqs):
        for x in fk[(fk > 0) & (fk < 0.48 * SR)]:
            out[k, np.abs(f - x) <= max(PARTIAL_TOL_BINS * df, PARTIAL_TOL_REL * x)] = True
    return out


def band_split_db(x, snd, key_masks):
    """Per frame (centred as ``band_db``'s) and band, the power at the sounding keys' partials and between them:
    ``(partial_db, between_db, between_bins)`` ``[F, bands]``. ``snd [F, 88]``: the keys sounding at each frame
    (``context``'s roll); a bin is a partial's when it lies in the region of a partial of any sounding key."""
    w = _blackman_harris(NS)
    idx = np.arange(0, len(x) - NF + 1, HOP) + NF // 2 - NS // 2  # same centres as band_db
    xp = np.pad(x, ((NS, NS), (0, 0)))
    f = np.fft.rfftfreq(NS, 1 / SR)
    M = np.stack([((f >= lo) & (f < hi)).astype(np.float32) for lo, hi in BANDS], 1)  # [bins, bands]
    km = key_masks.astype(np.float32)
    pp, bb, nb = [], [], []
    for s in range(0, len(idx), 256):
        fr = np.stack([xp[NS + i: NS + i + NS] for i in idx[s: s + 256]])
        P = (np.abs(np.fft.rfft(fr * w[None, :, None], axis=1)) ** 2).sum(-1)  # [n, bins]
        pm = ((snd[s: s + 256] > 0).astype(np.float32) @ km) > 0  # [n, bins]
        pp.append((P * pm) @ M), bb.append((P * ~pm) @ M), nb.append((~pm).astype(np.float32) @ M)
    to_db = lambda a: 10 * np.log10(np.concatenate(a) + 1e-12).astype(np.float32)
    return to_db(pp), to_db(bb), np.concatenate(nb).astype(np.uint16)


def control_signal(notes, t0, n, rms, level_db):
    """The positive control in the clip starting at ``t0`` (s, piece time): for every note with its onset in
    [t0 - 1, t0 + CLIP], a sine at 2.5 f0 decaying with tau 0.25 s, amplitude 10^(level/20) rms (v / 64)."""
    y = np.zeros(n)
    t = np.arange(n) / SR
    for pitch, on, _, v in notes:
        if not (t0 - 1.0 <= on < t0 + CLIP):
            continue
        f = 2.5 * 440.0 * 2 ** ((pitch - 69) / 12)
        if f > 0.45 * SR:
            continue
        d = t - (on - t0)
        m = d >= 0
        y[m] += 10 ** (level_db / 20) * rms * (v / 64) * np.exp(-d[m] / 0.25) * np.sin(2 * np.pi * f * d[m])
    return y


def context(notes, sus_t, sus_v, soft_t, soft_v, times, hop=HOP / SR):
    """Per frame (piece times ``times``, ``hop`` s apart): the hand features ``[F, H]`` and the rolls ``[F, 88]``
    (onset velocity at the onset's frame; velocity while sounding: key held, or released under a sustain pedal down
    since)."""
    F = len(times)
    sus = np.interp(times, sus_t, sus_v) if len(sus_t) else np.zeros(F)
    soft = np.interp(times, soft_t, soft_v) if len(soft_t) else np.zeros(F)
    up = sus_t[np.r_[False, (sus_v[1:] < 64) & (sus_v[:-1] >= 64)]] if len(sus_t) > 1 else np.zeros(0)
    on_roll = np.zeros((F, 88), np.uint8)
    snd_roll = np.zeros((F, 88), np.uint8)
    age = np.full((F, 88), 99.0, np.float32)  # s since the sounding note's onset
    sel = notes[(notes[:, 1] < times[-1] + 0.5) & (notes[:, 1] > times[0] - 8.0)]
    for pitch, on, off, v in sel:
        k = int(pitch) - 21
        if not 0 <= k < 88:
            continue
        j = int(round((on - times[0]) / hop))
        if 0 <= j < F:
            on_roll[j, k] = max(on_roll[j, k], int(v))
        # sounding until the key is up and the pedal has been lifted since (or 8 s)
        nxt_up = up[up > off]
        ped_down_at_off = np.interp(off, sus_t, sus_v) >= 64 if len(sus_t) else False
        end = off if not ped_down_at_off else (nxt_up[0] if len(nxt_up) else off + 8.0)
        end = min(end, on + 8.0)
        m = (times >= on) & (times < end)
        snd_roll[m, k] = np.maximum(snd_roll[m, k], int(v))
        age[m, k] = np.minimum(age[m, k], times[m] - on)
    ons = sel[np.argsort(sel[:, 1])]
    k = np.searchsorted(ons[:, 1], times, side="right")  # onsets at or before each frame
    pad = np.array([[60, -1e9, 0, 0]])
    o = np.concatenate([pad, pad, ons])
    l1, l2 = o[k + 1], o[k]
    n01 = k - np.searchsorted(ons[:, 1], times - 0.1, side="right")
    n05 = k - np.searchsorted(ons[:, 1], times - 0.5, side="right")
    s = snd_roll.reshape(F, 8, 11).astype(np.float32)
    oct_n = (s > 0).sum(-1)
    oct_v = s.sum(-1) / np.maximum(oct_n, 1) / 127
    oct_a = np.minimum(age.reshape(F, 8, 11).min(-1), 8.0)
    feats = np.concatenate([np.stack([np.minimum(times - l1[:, 1], 8.0), (l1[:, 0] - 60) / 24, l1[:, 3] / 127,
                                      np.minimum(times - l2[:, 1], 8.0), (l2[:, 0] - 60) / 24, l2[:, 3] / 127,
                                      n01, n05], 1), oct_n, oct_v, oct_a, np.stack([sus / 127, soft / 127], 1)], 1)
    return np.array(feats, np.float32), on_roll, snd_roll


def render(args):
    import torch

    from pianonn import measures as M
    from pianonn.render import load_variant

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    lab, model, _ = load_variant(args.model, device=dev)
    model.strike_on = False  # identical inputs give an identical render
    if args.split:
        from pianonn.config import year_to_condition

        key_masks = key_partial_masks(M.partial_table(model, year_to_condition(2018), dev))
    with open(os.path.join(args.data, "index.json")) as f:
        pieces = [p for p in json.load(f) if p["year"] == 2018]
    rng = np.random.default_rng(args.seed)
    slots = [(p, t) for p in pieces for t in np.arange(M.WARMUP + 1.0, p["duration"] - CLIP - 1.0, CLIP)]
    skip = int(args.skip_hours * 3600 / CLIP)  # the same draw continued: clips after the first --skip-hours of it
    pick = rng.permutation(len(slots))[skip: skip + int(args.hours * 3600 / CLIP)]
    slots = sorted((slots[i] for i in pick), key=lambda s: (s[0]["id"], s[1]))
    print(f"{len(slots)} clips of {CLIP:g} s from {len({s[0]['id'] for s in slots})} pieces", flush=True)
    midi = {}
    for c0 in range(0, len(slots), args.chunk):
        path = os.path.join(args.out, f"data_{f's{skip}_' if skip else ''}{c0 // args.chunk:03d}.npz")
        if os.path.exists(path):
            continue
        part = slots[c0: c0 + args.chunk]
        ev = [{"piece": p["id"], "onset": float(t)} for p, t in part]
        clips = M.render_clips(args.data, ev, [(lab, model, False)], model.cfg, dev, pre=0.0, post=CLIP, batch=4)
        rec, ren, ctl, H, ON, SN, clip_id, piece, split, e_rec, e_ren = ([] for _ in range(11))
        sp = {k: [] for k in ("rec_p", "rec_b", "ren_p", "ren_b", "n_between")}
        for i, (p, t0) in enumerate(part):
            if p["id"] not in midi:
                with np.load(os.path.join(args.data, p["midi"])) as z:
                    midi[p["id"]] = {k: z[k] for k in z.files}
            z = midi[p["id"]]
            xr, xm = clips["recording"][i], clips[lab][i]
            br, times = band_db(xr)
            bm, _ = band_db(xm)
            rms = float(np.sqrt(np.mean(xr ** 2)))
            cs = []
            for lv in (CONTROLS if not args.no_controls else ()):
                y = control_signal(z["notes"], t0, len(xr), rms, lv)
                cs.append(band_db(xr + y[:, None])[0])
            h, on_r, sn_r = context(z["notes"], z["sustain_t"], z["sustain_v"], z["soft_t"], z["soft_v"], t0 + times)
            rec.append(br), ren.append(bm), H.append(h), ON.append(on_r), SN.append(sn_r)
            if cs:
                ctl.append(np.stack(cs))
            if args.split:
                (rp, rb, nb), (mp, mb, _) = band_split_db(xr, sn_r, key_masks), band_split_db(xm, sn_r, key_masks)
                sp["rec_p"].append(rp), sp["rec_b"].append(rb), sp["ren_p"].append(mp), sp["ren_b"].append(mb)
                sp["n_between"].append(nb)
            clip_id.append(np.full(len(times), c0 + i)), piece.append(p["id"]), split.append(p["split"])
            e_rec.append(float(np.sum(xr ** 2))), e_ren.append(float(np.sum(xm ** 2)))
        extra = {k: np.stack(v) for k, v in sp.items() if v} | ({"ctl": np.stack(ctl)} if ctl else {})
        np.savez_compressed(path, rec=np.stack(rec), ren=np.stack(ren), H=np.stack(H),
                            on=np.stack(ON), snd=np.stack(SN), piece=np.array(piece), split=np.array(split),
                            e_rec=np.array(e_rec), e_ren=np.array(e_ren), t0=np.array([t for _, t in part]), **extra)
        print(f"chunk {c0 // args.chunk}: {c0 + len(part)} / {len(slots)} clips", flush=True)


# ------------------------------------------------------------------ fitting

def load(out):
    parts = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(out, "data_*.npz")))]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # the render's level per piece: energy ratio over the piece's other clips
    g = np.zeros(len(D["piece"]))
    for i, pid in enumerate(D["piece"]):
        o = (D["piece"] == pid) & (np.arange(len(g)) != i)
        g[i] = 10 * np.log10(D["e_rec"][o].sum() / D["e_ren"][o].sum()) if o.any() else np.nan
    keep = np.isfinite(g)
    D = {k: v[keep] for k, v in D.items()}
    D["gain"] = g[keep]
    return D


def p1_design(H, snd):
    """One-hot main effects ``[N, K]``."""
    def onehot(v, edges):
        i = np.digitize(v, edges)
        return np.eye(len(edges) + 1, dtype=np.float32)[i]

    nsnd = (snd > 0).sum(-1)
    cols = [np.ones((len(H), 1), np.float32),
            onehot(H[:, 0], [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]),
            onehot(H[:, 2], [0.3, 0.4, 0.5, 0.6, 0.7]),
            onehot(H[:, 1], [-1.25, -0.75, -0.25, 0.25, 0.75, 1.25]),
            onehot(H[:, -2], [0.3, 0.6]), onehot(H[:, -1], [0.3, 0.6]),
            onehot(nsnd, [1, 3, 6, 10, 16])]
    return np.concatenate(cols, 1)


def explained(y, p, mean):
    """Per band: 1 - MSE(pred) / MSE(the training mean), over the valid entries (NaN = invalid)."""
    ok = np.isfinite(y)
    num = np.where(ok, (y - p) ** 2, 0).sum(0)
    den = np.where(ok, (y - mean) ** 2, 0).sum(0)
    return 1 - num / np.maximum(den, 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("render", "fit"))
    ap.add_argument("data", nargs="?")
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--split", action="store_true",
                    help="also the power at the sounding keys' partials and between them, per frame and band")
    ap.add_argument("--no-controls", action="store_true", help="skip the positive controls (the recording + a sine)")
    ap.add_argument("--skip-hours", type=float, default=0.0,
                    help="render the draw's clips after its first this many hours (more data next to an earlier run's)")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.stage == "render":
        return render(args)
    fit(args)


def fit(args):
    import torch
    from torch import nn

    D = load(args.out)
    C, Fr, B = D["rec"].shape
    ren = D["ren"] + D["gain"][:, None, None]
    floor = {}
    for pid in np.unique(D["piece"]):
        floor[pid] = np.percentile(D["rec"][D["piece"] == pid].reshape(-1, B), 2, axis=0)
    fl = np.stack([floor[p] for p in D["piece"]])[:, None, :]
    valid = D["rec"] > fl + 10
    targets = {"error": np.where(valid, D["rec"] - ren, np.nan)}
    for j, lv in enumerate(CONTROLS):
        targets[f"control {lv:g} dB"] = np.where(valid, D["ctl"][:, j] - ren, np.nan)
    train = np.isin(D["split"], ["train"])
    held = ~train
    print(f"{C} clips ({train.sum()} training, {held.sum()} held-out), {C * Fr} frames, valid band-frames "
          f"{100 * valid.mean():.0f} %", flush=True)
    H = D["H"].reshape(C * Fr, -1)
    snd = D["snd"].reshape(C * Fr, 88)
    rflat = ren.reshape(C * Fr, B)
    dren = np.concatenate([np.zeros((C, 1, B)), np.diff(ren, axis=1)], 1).reshape(C * Fr, B)
    fr_train = np.repeat(train, Fr)
    fr_held = np.repeat(held, Fr)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}

    # P1: main effects, least squares per band on the valid frames
    X1 = p1_design(H, snd)

    def p1(y):
        pred = np.zeros_like(y)
        for b in range(B):
            ok = fr_train & np.isfinite(y[:, b])
            w, *_ = np.linalg.lstsq(X1[ok], y[ok, b], rcond=None)
            pred[:, b] = X1 @ w
        return pred

    # P2: MLP on hand features and/or the render's bands; P3: CNN on the rolls + pedals (+ render bands). The render's
    # own levels are an input the error also contains (e = rec - ren): with them a predictor can explain part of the
    # error by undoing the render's frame-to-frame fluctuation (regression to the mean), so each is fitted on the MIDI
    # alone too
    def norm(X):
        X = X.astype(np.float32)
        return (X - X[fr_train].mean(0)) / (X[fr_train].std(0) + 1e-6)

    # the render's level split into its 0.5 s moving average (dynamics) and the fluctuation around it (beats, noise)
    k = 25
    ker = np.ones(k) / k
    slow = np.stack([np.stack([np.convolve(np.pad(ren[c, :, b], k // 2, mode="edge"), ker, "valid")[:Fr]
                               for b in range(B)], -1) for c in range(C)])
    fast = (ren - slow).reshape(C * Fr, B)
    slow = slow.reshape(C * Fr, B)
    X2s = {"midi": norm(H), "render": norm(np.concatenate([rflat / 20, dren / 10], 1)),
           "render slow (0.5 s)": norm(slow / 20), "render fast (around 0.5 s)": norm(fast / 10),
           "midi+render": norm(np.concatenate([H, rflat / 20, dren / 10], 1))}
    roll = np.concatenate([D["on"].astype(np.float32) / 127, D["snd"].astype(np.float32) / 127, D["H"][..., -2:]], -1)
    seqs = {"midi": roll.astype(np.float32),
            "midi+render": np.concatenate([roll, (ren - ren.mean()) / 20], -1).astype(np.float32)}  # [C, Fr, ch]

    def train_net(kind, y, X2=None, seq=None):
        Y = torch.tensor(np.nan_to_num(y.reshape(C, Fr, B) if kind == "cnn" else y, nan=0.0), dtype=torch.float32)
        Mk = torch.tensor(np.isfinite(y.reshape(C, Fr, B) if kind == "cnn" else y), dtype=torch.float32)
        mean = torch.tensor(np.nanmean(y[fr_train], 0), dtype=torch.float32)
        torch.manual_seed(0)
        if kind == "mlp":
            net = nn.Sequential(nn.Linear(X2.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, B))
            X = torch.tensor(X2)
            idx_tr = torch.tensor(np.nonzero(fr_train)[0])
        else:
            ch = seq.shape[-1]
            net = nn.Sequential(nn.Conv1d(ch, 128, 5, padding=2), nn.GELU(),
                                nn.Conv1d(128, 128, 5, padding=4, dilation=2), nn.GELU(),
                                nn.Conv1d(128, 128, 5, padding=8, dilation=4), nn.GELU(),
                                nn.Conv1d(128, 128, 5, padding=16, dilation=8), nn.GELU(),
                                nn.Conv1d(128, B, 1))
            X = torch.tensor(seq).transpose(1, 2)  # [C, ch, Fr]
            idx_tr = torch.tensor(np.nonzero(train)[0])
        net = net.to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        bs = 4096 if kind == "mlp" else 16
        for ep in range(args.epochs):
            perm = idx_tr[torch.randperm(len(idx_tr))]
            for s in range(0, len(perm), bs):
                i = perm[s: s + bs]
                out = net(X[i].to(dev))
                out = (out.transpose(1, 2) if kind == "cnn" else out) + mean.to(dev)
                m, t = Mk[i].to(dev), Y[i].to(dev)
                loss = ((out - t) ** 2 * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            preds = []
            for s in range(0, len(X), bs):
                o = net(X[s: s + bs].to(dev))
                o = (o.transpose(1, 2) + mean.to(dev)) if kind == "cnn" else o + mean.to(dev)
                preds.append(o.cpu())
            P = torch.cat(preds).numpy()
        return P.reshape(C * Fr, B)

    preds = {}
    for name, y3 in targets.items():
        y = y3.reshape(C * Fr, B)
        mean = np.nanmean(y[fr_train], 0)
        preds[name] = {"P1 main effects (MIDI)": p1(y)}
        for k, X in X2s.items():
            preds[name][f"P2 MLP ({k})"] = train_net("mlp", y, X2=X)
        for k, sq in seqs.items():
            preds[name][f"P3 CNN ({k})"] = train_net("cnn", y, seq=sq)
        results[name] = {k: explained(y[fr_held], v[fr_held], mean) for k, v in preds[name].items()}
        print(name, {k: round(float(np.mean(v)), 3) for k, v in results[name].items()}, flush=True)

    # the controls: the share of their known change recovered on held-out pieces
    y0 = targets["error"].reshape(C * Fr, B)
    rec_ctl = {}
    for j, lv in enumerate(CONTROLS):
        name = f"control {lv:g} dB"
        d_true = targets[name].reshape(C * Fr, B) - y0
        ok = fr_held[:, None] & np.isfinite(d_true)
        size = float(np.sqrt(np.mean(d_true[ok] ** 2)))
        r = {}
        for k in preds[name]:
            d_pred = preds[name][k] - preds["error"][k]
            r[k] = 1 - np.sum(np.where(ok, (d_true - d_pred) ** 2, 0)) / max(np.sum(np.where(ok, d_true ** 2, 0)), 1e-9)
        rec_ctl[name] = (size, r)
        print(name, f"rms change {size:.3f} dB", {k: round(float(v), 3) for k, v in r.items()}, flush=True)

    y = targets["error"].reshape(C * Fr, B)
    L = [f"# Is the physics' error predictable from the MIDI? ({C} clips of {CLIP:g} s, 2018; {train.sum()} on training "
         f"pieces, {held.sum()} on validation and test pieces)", "",
         f"Error = recording − render (dB per 20 ms frame and band, the render's level matched per piece); "
         f"{100 * valid.mean():.0f} % of band-frames over the floor. Held-out share of the error's variance explained "
         f"(around the training mean per band).", "",
         "| band (Hz) | held-out error sd (dB) | mean (dB) | " + " | ".join(results["error"]) + " |",
         "|---|---|---|" + "---|" * len(results["error"])]
    for b, (lo, hi) in enumerate(BANDS):
        yy = y[fr_held, b]
        yy = yy[np.isfinite(yy)]
        L.append(f"| {lo:.0f}-{hi:.0f} | {np.std(yy):.2f} | {np.mean(yy):+.2f} | " +
                 " | ".join(f"{v[b]:.3f}" for v in results["error"].values()) + " |")
    L.append("| mean over bands | | | " + " | ".join(f"{np.mean(v):.3f}" for v in results["error"].values()) + " |")
    L += ["", "## Positive controls: share of the injected change recovered on held-out pieces", "",
          "| control | rms change in the error (dB) | " + " | ".join(results["error"]) + " |",
          "|---|---|" + "---|" * len(results["error"])]
    for name, (size, r) in rec_ctl.items():
        L.append(f"| {name} | {size:.3f} | " + " | ".join(f"{v:.3f}" for v in r.values()) + " |")
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    np.savez_compressed(os.path.join(args.out, "explained.npz"), **{f"{t}|{k}": v for t, d in results.items() for k, v in d.items()})
    print("\n".join(L))


if __name__ == "__main__":
    main()

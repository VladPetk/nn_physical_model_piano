"""Grown synth, the next phase (docs/grown_synth.md 14): a causal network on the bank's unit innovation.

    python scripts/grown_net.py data                     # every key's strikes through its single-note filter (CPU)
    python scripts/grown_net.py train --run gru384       # per-sample Gaussian likelihood, teacher forced (GPU)
    python scripts/grown_net.py check --run gru384       # held-out velocities: bits by window, notes from the MIDI alone
    python scripts/grown_net.py play --run gru384        # passages from the MIDI alone

The bank (scripts/grown_step3.py bank) predicts each sample from the past; what it leaves is the innovation e_t with
a predicted variance F_t. The network models u_t = e_t / sqrt(F_t) given its own past and what the MIDI fixes: the
key, the velocity, the time since the note-on and the level log(F_t / R). It never sees the bank's states, and in a
free run the bank does not feed back into it: u is sampled sample by sample, scaled by sqrt(F_t) and played through
the same single-note filter (an innovation means a sound only under the gains that produced it). Training data:
Pianoteq's single notes with white noise at ``--noise`` dBFS, 1 s from 2 ms before the note-on; velocities 50 and 90
are held out, as everywhere.
"""
import argparse
import json
import os
import time

import numpy as np

SR = 24000
LEAD = 48
NT = LEAD + SR                    # samples per strike: 2 ms before the note-on, 1 s after
NB = 16                           # time bumps


def cmd_data(a):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    from pianonn import grown
    import grown_play as gp
    import grown_step2 as s2
    import grown_step3 as s3

    os.makedirs(a.out, exist_ok=True)
    R = 10 ** (a.noise / 10)
    U, LF, meta = [], [], []
    t0 = time.perf_counter()
    for key in range(21, 109):
        models, damp = s3.load_bank(argparse.Namespace(out=a.bank_dir, noise=a.noise), [key])
        if key not in models:
            continue
        train, held, _ = s2.load_key(key, a.noise, 3.0)
        allc = train + held

        def one(c):
            b = gp.note_bank(key, c.vel, 3.0, 3.0, models, damp, R, a.bw, len(c.y), c.on / SR, 0.0)
            e, ex = b.run(c.y, want_F=True)
            F = ex["F"]
            sl = slice(c.on - LEAD, c.on - LEAD + NT)
            return (e[sl] / np.sqrt(F[sl])).astype(np.float32), np.log10(F[sl] / R).astype(np.float32)

        for c, (u, lf) in zip(allc, grown.pmap(one, allc)):
            U.append(u)
            LF.append(lf)
            meta.append((key, c.vel, c.take))
        if key % 8 == 0:
            print(f"key {key}: {len(U)} strikes, {time.perf_counter() - t0:.0f} s", flush=True)
    U, LF, meta = np.stack(U), np.stack(LF), np.array(meta, dtype=np.int32)
    np.savez(os.path.join(a.out, f"data_n{int(-a.noise)}.npz"), u=U, logf=LF, meta=meta)
    print(f"{len(U)} strikes x {NT} samples; unit innovation rms {np.sqrt(np.mean(U ** 2)):.3f} "
          f"(first 100 ms {np.sqrt(np.mean(U[:, LEAD:LEAD + 2400] ** 2)):.3f}, after 0.5 s {np.sqrt(np.mean(U[:, LEAD + 12000:] ** 2)):.3f})")


# ---- the network ----

def time_bumps(n=NT, lead=LEAD, nb=NB):
    """[n, nb + 1]: raised-cosine bumps over the log of the time since the note-on (0.04 ms to 1 s), and a flag
    for the samples before it."""
    t = (np.arange(n) - lead) / SR
    x = np.log(np.maximum(t, 1e-9) / 4e-5) / np.log(1.0 / 4e-5) * (nb - 1)          # 0 at 0.04 ms, nb - 1 at 1 s
    c = np.arange(nb)[None, :]
    w = np.where(np.abs(x[:, None] - c) < 1.0, 0.5 + 0.5 * np.cos(np.pi * (x[:, None] - c)), 0.0)
    w[t < 0] = 0.0
    w[(t >= 0) & (x < 0), 0] = 1.0
    return np.concatenate([w, (t < 0)[:, None].astype(float)], 1).astype(np.float32)


def build_model(hidden, layers=1):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.key = nn.Embedding(128, 32)
            self.inp = nn.Linear(1 + 32 + 2 + NB + 1 + 1, 96)
            self.gru = nn.GRU(96, hidden, num_layers=layers, batch_first=True)
            self.out = nn.Sequential(nn.Linear(hidden, 128), nn.Tanh(), nn.Linear(128, 2))
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)

        def feats(self, key, vel, bumps, logf):
            """key [B] long, vel [B] float 0..1, bumps [T, NB + 1], logf [B, T] -> [B, T, .] (all but the past)."""
            B, T = logf.shape
            k = self.key(key)[:, None, :].expand(B, T, 32)
            v = torch.stack([vel, vel * vel], 1)[:, None, :].expand(B, T, 2)
            return torch.cat([k, v, bumps[None].expand(B, T, NB + 1), (logf * 0.25)[..., None]], 2)

        def forward(self, prev, f, h=None):
            """prev [B, T] the past sample, f [B, T, .] -> mean [B, T], log sigma [B, T], hidden."""
            x = torch.tanh(self.inp(torch.cat([prev[..., None], f], 2)))
            y, h = self.gru(x, h)
            o = self.out(y)
            return o[..., 0], o[..., 1].clamp(-5.0, 3.0), h

    return Net()


def nll_bits(u, mu, ls):
    """Per sample, in bits, over the unit Gaussian's: negative = the model codes the sample shorter than N(0, 1)."""
    import torch
    return (ls + 0.5 * ((u - mu) * torch.exp(-ls)) ** 2 - 0.5 * u * u) / np.log(2.0)


WINS = [(-2, 5), (5, 20), (20, 50), (50, 100), (100, 500), (500, 1000)]


def by_window(x):
    """x [B, NT] -> the mean per window (ms after the note-on)."""
    return [float(x[:, LEAD + int(a * 1e-3 * SR):LEAD + int(b * 1e-3 * SR)].mean()) for a, b in WINS]


def load_data(a, dev):
    import torch
    z = np.load(os.path.join(a.out, f"data_n{int(-a.noise)}.npz"))
    meta = z["meta"]
    held = np.isin(meta[:, 1], (50, 90))
    t = lambda x: torch.tensor(x, device=dev)
    d = {"u": t(z["u"]), "logf": t(z["logf"]), "key": t(meta[:, 0].astype(np.int64)), "vel": t(meta[:, 1].astype(np.float32) / 127.0),
         "meta": meta, "held": held}
    return d


def cmd_train(a):
    import torch
    torch.cuda.set_per_process_memory_fraction(0.6)
    dev = torch.device("cuda")
    run = os.path.join(a.out, a.run)
    os.makedirs(run, exist_ok=True)
    fh = open(os.path.join(run, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    d = load_data(a, dev)
    tr = np.nonzero(~d["held"])[0]
    va = np.nonzero(d["held"])[0]
    bumps = torch.tensor(time_bumps(), device=dev)
    torch.manual_seed(a.seed)
    net = build_model(a.hidden, a.layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    steps_total = a.epochs * (len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps_total, pct_start=0.05)
    log(f"train: {len(tr)} strikes, held out {len(va)} (velocities 50, 90); GRU {a.hidden} x {a.layers}, "
        f"{sum(p.numel() for p in net.parameters()) / 1e3:.0f} k parameters; batch {a.batch}, {a.epochs} epochs, chunk {a.chunk}, "
        f"input noise {a.in_noise}")
    rng = np.random.default_rng(a.seed)

    def run_batch(idx, train):
        u = d["u"][idx]
        key, vel, logf = d["key"][idx], d["vel"][idx], d["logf"][idx]
        prev = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-1]], 1)
        if train and a.in_noise > 0:
            prev = prev + a.in_noise * torch.randn_like(prev)
        h, tot, out = None, 0.0, []
        for s in range(0, NT, a.chunk):
            f = net.feats(key, vel, bumps[s:s + a.chunk], logf[:, s:s + a.chunk])
            mu, ls, h = net(prev[:, s:s + a.chunk], f, h)
            nb = nll_bits(u[:, s:s + a.chunk], mu, ls)
            if train:
                opt.zero_grad(set_to_none=True)
                nb.mean().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                h = h.detach()
            out.append(nb.detach())
        return torch.cat(out, 1)

    def validate():
        net.eval()
        with torch.no_grad():
            nb = torch.cat([run_batch(va[i:i + 2 * a.batch], False) for i in range(0, len(va), 2 * a.batch)], 0)
        net.train()
        return float(nb.mean()), by_window(nb)

    t0 = time.perf_counter()
    best = 1e9
    for ep in range(a.epochs):
        perm = rng.permutation(tr)
        acc = []
        for i in range(0, len(perm) - a.batch + 1, a.batch):
            acc.append(float(run_batch(np.sort(perm[i:i + a.batch]), True).mean()))
            sched.step()
        if ep % a.val_every == 0 or ep == a.epochs - 1:
            v, w = validate()
            log(f"   epoch {ep:3d}: train {np.mean(acc):+.4f} bits, held out {v:+.4f} (by window {' '.join(f'{x:+.3f}' for x in w)})  [{time.perf_counter() - t0:.0f} s]")
            if v < best:
                best = v
                torch.save({"net": net.state_dict(), "args": vars(a)}, os.path.join(run, "net.pt"))
    log(f"best held-out {best:+.4f} bits per sample over N(0, 1); windows (ms): {WINS}")


def load_net(a, dev):
    import torch
    ck = torch.load(os.path.join(a.out, a.run, "net.pt"), map_location=dev)
    net = build_model(ck["args"]["hidden"], ck["args"]["layers"]).to(dev)
    net.load_state_dict(ck["net"])
    net.eval()
    return net


def sample(net, key, vel, logf, dev, temp=1.0, seed=0, mean_after=None):
    """u [B, T] sampled sample by sample. key [B], vel [B] (0..127), logf [B, T] (numpy). mean_after: from that many
    samples on the mean is used without the noise."""
    import torch
    g = torch.Generator(device=dev).manual_seed(seed)
    B, T = logf.shape
    bumps = time_bumps(T)
    with torch.no_grad():
        f = net.feats(torch.tensor(np.asarray(key), device=dev, dtype=torch.long), torch.tensor(np.asarray(vel, np.float32) / 127.0, device=dev),
                      torch.tensor(bumps, device=dev), torch.tensor(logf.astype(np.float32), device=dev))
        prev = torch.zeros(B, 1, device=dev)
        h = None
        out = torch.zeros(B, T, device=dev)
        for t in range(T):
            mu, ls, h = net(prev, f[:, t:t + 1], h)
            n = torch.randn(B, 1, device=dev, generator=g) * (0.0 if (mean_after is not None and t >= mean_after) else temp)
            prev = (mu + torch.exp(ls) * n).clamp(-12.0, 12.0)
            out[:, t] = prev[:, 0]
    return out.cpu().numpy().astype(np.float64)


def cmd_check(a):
    """Held-out velocities: the bits by window against simpler models of u, and notes from the MIDI alone against
    the takes (the envelope reading of scripts/grown_play.py check)."""
    import torch
    torch.cuda.set_per_process_memory_fraction(0.6)
    dev = torch.device("cuda")
    from pianonn import grown
    from pianonn.music_analysis import key_partials
    import grown_play as gp
    import grown_step2 as s2
    import grown_step3 as s3

    run = os.path.join(a.out, a.run)
    fh = open(os.path.join(run, "check.txt"), "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    net = load_net(a, dev)
    d = load_data(a, dev)
    bumps = torch.tensor(time_bumps(), device=dev)
    va = np.nonzero(d["held"])[0]
    with torch.no_grad():
        nbs = []
        for i in range(0, len(va), 48):
            idx = va[i:i + 48]
            u = d["u"][idx]
            prev = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-1]], 1)
            h, part = None, []
            for c0 in range(0, NT, 4008):                       # in pieces: the whole second at once does not fit beside a training run
                f = net.feats(d["key"][idx], d["vel"][idx], bumps[c0:c0 + 4008], d["logf"][idx][:, c0:c0 + 4008])
                mu, ls, h = net(prev[:, c0:c0 + 4008], f, h)
                part.append(nll_bits(u[:, c0:c0 + 4008], mu, ls))
            nbs.append(torch.cat(part, 1))
        nb = torch.cat(nbs, 0).cpu().numpy()
    # the table as a model of u: the neighbouring velocities' mean (aligned as grown_play does) with a residual scale per window
    meta = d["meta"]
    U = d["u"].cpu().numpy()
    tab_bits = np.zeros_like(nb)
    for j, i in enumerate(va):
        key, vel, _ = meta[i]
        vs = np.array(sorted(set(meta[(meta[:, 0] == key) & ~d["held"], 1])))
        lo, hi = vs[vs < vel].max(), vs[vs > vel].min()
        ma = U[(meta[:, 0] == key) & (meta[:, 1] == lo)].mean(0)
        mb = U[(meta[:, 0] == key) & (meta[:, 1] == hi)].mean(0)
        tab = {"vels": np.array([lo, hi]), "mean": np.stack([ma, mb]), "resid": np.ones((2, NT))}
        mu = gp.burst_for(tab, vel)[0]
        r = U[i] - mu
        s2w = np.ones(NT)
        for wa, wb in WINS:                                    # an oracle scale per window: generous to the table
            sl = slice(LEAD + int(wa * 1e-3 * SR), LEAD + int(wb * 1e-3 * SR))
            s2w[sl] = max(np.mean(r[sl] ** 2), 1e-3)
        tab_bits[j] = (0.5 * np.log(s2w) + 0.5 * r * r / s2w - 0.5 * U[i] ** 2) / np.log(2)
    lf = d["logf"].cpu().numpy()[va].astype(np.float64)
    own = 0.5 * lf * np.log2(10.0) + (U[va].astype(np.float64) ** 2 - 1.0) / (2 * np.log(2.0))      # the bank's own code over the floor's entropy
    log(f"held-out velocities, {len(va)} strikes, by window (ms) {WINS} and over the whole second")
    log(f"   the bank's own Gaussian code length, bits per sample over the floor's entropy: " + " ".join(f"{x:+.3f}" for x in by_window(own)) + f"   all {own.mean():+.4f}")
    log(f"   the same with the network's model of u in place of N(0, 1):                 " + " ".join(f"{x:+.3f}" for x in by_window(own + nb)) + f"   all {(own + nb).mean():+.4f}")
    log(f"then bits per sample over N(0, 1) for u alone:")
    log(f"   the network (teacher forced):                          " + " ".join(f"{x:+.3f}" for x in by_window(nb)) + f"   all {nb.mean():+.4f}")
    log(f"   the neighbours' mean with its own scale per window:    " + " ".join(f"{x:+.3f}" for x in by_window(tab_bits)) + f"   all {tab_bits.mean():+.4f}")
    for lo, hi in ((21, 44), (45, 68), (69, 92), (93, 108)):
        s = (meta[va, 0] >= lo) & (meta[va, 0] <= hi)
        log(f"   keys {lo}-{hi}: the network " + " ".join(f"{x:+.3f}" for x in by_window(nb[s])) + f"   all {nb[s].mean():+.4f}; the table all {tab_bits[s].mean():+.4f}")

    # notes from the MIDI alone
    P = key_partials(json.load(open("runs/pianoteq/measure/mined.json")), 10000.0)
    R = 10 ** (a.noise / 10)
    keys = a.keys or [24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96]
    variants = [("sampled", 1.0, None), ("sampled for 100 ms, the mean after", 1.0, LEAD + 2400), ("temperature 0.7", 0.7, None), ("the mean", 0.0, None)]
    log(f"notes from the MIDI alone at the held-out velocities ({a.draws} draws): envelope error 0.1-2.95 s (dB) / level over 0-1 s / over 1-2.9 s re the takes (dB)")
    notes = []
    for key in keys:
        models, damp = s3.load_bank(argparse.Namespace(out=a.bank_dir, noise=a.noise), [key])
        train, held, clean = s2.load_key(key, a.noise, 3.0)
        on = held[0].on
        T = len(held[0].y)
        f_tab = P[key]
        peaks = s2.spectral_peaks(clean, {c.vel for c in train}, on, f_tab, half=min(0.3 * f_tab[0], 25.0))
        fcs = f_tab[:12][peaks[:12, 1] > 15][:10]
        half = min(25.0, 0.45 * f_tab[0])
        nenv = s2.partial_env(np.random.default_rng(1).normal(0, np.sqrt(R), T), on, fcs, half)
        nlev = 10 * np.log10(np.mean(10 ** (nenv / 10), 1))
        for vel in s2.HELD:
            takes = sorted([c for c in held if c.vel == vel], key=lambda c: c.take)
            envs = [s2.partial_env(c.y, on, fcs, half) for c in takes]
            masks = [e > (nlev[:, None] + 10.0) for e in envs]
            bank = gp.note_bank(key, vel, 3.0, 3.0, models, damp, R, a.bw, T, on / SR, 0.0)
            _, ex = bank.run(np.zeros(T), want_F=True)
            notes.append({"key": key, "vel": vel, "on": on, "T": T, "fcs": fcs, "half": half, "envs": envs, "masks": masks, "bank": bank, "F": ex["F"],
                          "takes": takes})
    lv = lambda x, on, a0, b0: 10 * np.log10(np.mean(x[on + int(a0 * SR):on + int(b0 * SR)] ** 2))
    res = {}
    for n in notes:
        e_, m_ = n["envs"], n["masks"]
        res.setdefault(n["key"], {}).setdefault("another", []).extend(
            float(np.sqrt(np.mean((e_[i] - e_[j])[m_[j]] ** 2))) for i in range(3) for j in range(3) if i != j and m_[j].any())
    rng = np.random.default_rng(13)
    for name, temp, ma in variants:
        draws = 1 if temp == 0.0 else a.draws
        logf = np.concatenate([np.log10(n["F"][n["on"] - LEAD:n["on"] - LEAD + NT] / R)[None].repeat(draws, 0) for n in notes], 0)
        u = sample(net, np.repeat([n["key"] for n in notes], draws), np.repeat([n["vel"] for n in notes], draws), logf, dev, temp=temp,
                   seed=int(rng.integers(1 << 30)), mean_after=ma)
        for j, n in enumerate(notes):
            on, T = n["on"], n["T"]
            for k in range(draws):
                e = np.zeros(T)
                e[on - LEAD:on - LEAD + NT] = u[j * draws + k] * np.sqrt(n["F"][on - LEAD:on - LEAD + NT])
                # the note's own part: the free run less the share R / F of the innovation that the filter books to the
                # floor (H K = 1 - R / F), then one floor over the whole clip, as the takes carry it and as the table's and
                # the modal checks add it (a sampled innovation carries a floor only where it was sampled)
                y = n["bank"].run(e, freerun=True) - e * R / n["F"] + rng.normal(0, np.sqrt(R), T)
                env = s2.partial_env(y, on, n["fcs"], n["half"])
                er = float(np.mean([np.sqrt(np.mean((env - e0)[mk] ** 2)) for e0, mk in zip(n["envs"], n["masks"]) if mk.any()]))
                l1 = lv(y, on, 0.0, 1.0) - np.mean([lv(c.y, on, 0.0, 1.0) for c in n["takes"]])
                l2 = lv(y, on, 1.0, 2.9) - np.mean([lv(c.y, on, 1.0, 2.9) for c in n["takes"]])
                res[n["key"]].setdefault(name, []).append((er, l1, l2))
    for key in keys:
        o = res[key]
        log(f"   key {key:3d}: two takes {np.mean(o['another']):5.2f} | " + " | ".join(
            f"{name}: {np.mean([v[0] for v in o[name]]):5.2f} / {np.mean([v[1] for v in o[name]]):+5.2f} / {np.mean([v[2] for v in o[name]]):+5.2f}" for name, _, _ in variants))
    log(f"   medians over {len(keys)} keys: two takes {np.median([np.mean(res[k]['another']) for k in keys]):.2f} | " + " | ".join(
        f"{name}: {np.median([np.mean([v[0] for v in res[k][name]]) for k in keys]):.2f} / {np.median([np.mean([v[1] for v in res[k][name]]) for k in keys]):+.2f} / "
        f"{np.median([np.mean([v[2] for v in res[k][name]]) for k in keys]):+.2f} (largest |late level| {np.max([abs(np.mean([v[2] for v in res[k][name]])) for k in keys]):.1f})"
        for name, _, _ in variants))


def cmd_play(a):
    """Passages from the MIDI alone: every note sampled by the network and played through its own filter, the
    notes summed (as scripts/grown_play.py play, with the table replaced by the network)."""
    import torch
    torch.cuda.set_per_process_memory_fraction(0.6)
    dev = torch.device("cuda")
    import soundfile as sf
    from pianonn import grown
    import grown_play as gp
    import grown_step3 as s3

    net = load_net(a, dev)
    R = 10 ** (a.noise / 10)
    dst = os.path.join(a.samples + ("_clean" if a.clean else ""), a.run)
    os.makedirs(dst, exist_ok=True)
    sub = "FLOAT" if a.clean else "PCM_16"
    lines = []
    for e in s3.excerpts(a.excerpts):
        t0 = time.perf_counter()
        need = s3.keys_of([e])
        models, damp = s3.load_bank(argparse.Namespace(out=a.bank_dir, noise=a.noise), need)
        T = len(e["x"])
        t1 = e["t0"] + T / SR
        sel = [i for i, ((p, on, off, v), en) in enumerate(zip(e["notes"], e["ends"])) if int(p) in models and on < t1 and en + 0.6 > e["t0"]]
        pad, tail = 0.01, 0.6

        def prep(i):
            p, on, off, v = e["notes"][i]
            end = e["ends"][i] - on
            Tn = int((pad + end + tail) * SR)
            bank = gp.note_bank(int(p), int(round(v)), off - on, end, models, damp, R, a.bw, Tn, pad, tail)
            _, ex = bank.run(np.zeros(Tn), want_F=True)
            return bank, ex["F"], Tn

        prepped = grown.pmap(prep, sel)
        on_i = int(pad * SR)
        logf = np.zeros((len(sel), NT), np.float32)
        for j, (bank, F, Tn) in enumerate(prepped):
            seg = F[on_i - LEAD:on_i - LEAD + NT]
            logf[j, :len(seg)] = np.log10(seg / R)
        u = sample(net, [int(e["notes"][i][0]) for i in sel], [int(round(e["notes"][i][3])) for i in sel], logf, dev, temp=a.temp, seed=e["i"],
                   mean_after=None if a.mean_after_ms <= 0 else LEAD + int(a.mean_after_ms * 1e-3 * SR))

        def render(j):
            bank, F, Tn = prepped[j]
            n = min(NT, Tn - (on_i - LEAD))
            ev = np.zeros(Tn)
            ev[on_i - LEAD:on_i - LEAD + n] = u[j, :n] * np.sqrt(F[on_i - LEAD:on_i - LEAD + n])
            # the note's own part (less the share R / F of its innovation that is floor): summed notes must not sum floors
            return bank.run(ev, freerun=True) - ev * R / F

        mix = np.zeros(T)
        for j, y in enumerate(grown.pmap(render, list(range(len(sel))))):
            s0 = int(round((e["notes"][sel[j]][1] - pad - e["t0"]) * SR))
            a0, b0 = max(s0, 0), min(s0 + len(y), T)
            if b0 > a0:
                mix[a0:b0] += y[a0 - s0:b0 - s0]
        ref = e["x"].copy()
        if not a.clean:                                                    # --clean: no floor on either
            mix += np.random.default_rng([3, e["i"]]).normal(0, np.sqrt(R), T)
            ref += np.random.default_rng([7, e["i"]]).normal(0, np.sqrt(R), T)
        pre = e["pre"]
        tag = f"excerpt{e['i']:02d}"
        sf.write(os.path.join(dst, f"{tag}_pianoteq.wav"), ref[pre:], SR, subtype=sub)
        sf.write(os.path.join(dst, f"{tag}_network.wav"), np.clip(mix[pre:], -1, 1), SR, subtype=sub)
        lv = lambda x: 10 * np.log10(np.mean(x[pre:] ** 2))
        line = f"excerpt {e['i']}: {len(sel)} notes; level Pianoteq {lv(ref):.1f} dBFS, the network's {lv(mix):.1f} dBFS; {time.perf_counter() - t0:.0f} s"
        print(line, flush=True)
        lines.append(line)
    open(os.path.join(dst, "README.txt"), "w").write(
        "Grown synth + a network on the innovation (docs/grown_synth.md 14): passages from the MIDI alone against Pianoteq's\n"
        "render (left channel, white noise at %g dBFS in both). Each note: the network's sampled unit innovation through the\n"
        "key's own filter; the notes summed (no sympathetic strings, no re-strike interaction).\n" % a.noise + "\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "check", "play"])
    ap.add_argument("--run", default="gru384")
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--bw", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--batch", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=4008)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--in_noise", type=float, default=0.0)
    ap.add_argument("--val_every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keys", type=int, nargs="*", default=None)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--excerpts", type=int, nargs="*", default=[2, 5, 10, 11, 0])
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--mean_after_ms", type=float, default=0.0)
    ap.add_argument("--clean", action="store_true", help="play: no noise floor on the render or on Pianoteq's; float WAV into <samples>_clean")
    ap.add_argument("--out", default="runs/grown/net")
    ap.add_argument("--bank_dir", default="runs/grown/step3")
    ap.add_argument("--samples", default="samples/grown_net")
    a = ap.parse_args()
    if a.cmd != "data":                                    # the CPU scripts imported below hide the GPU unless this is set
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    {"data": cmd_data, "train": cmd_train, "check": cmd_check, "play": cmd_play}[a.cmd](a)

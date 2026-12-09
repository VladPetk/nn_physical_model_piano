"""The attack waveform's step unit per key and frequency bin, from the recording (CPU; for scripts/stage2_wave.py).

Per key of the four training pieces: the mean power spectrum (both channels, Hann window, LW samples from ATT_LEAD
before each strike's onset at rung H's times) of the recording around its strikes, divided by the path's power
response (the register's h for each channel, times the piece's gain squared, smoothed over a third of an octave), the
whole smoothed over a sixth of an octave in log frequency (median); its root is the shape, scaled so that its rms over
the bins equals the rms of A's attack waveform at the key (the mean over the takes and the velocities 25-100). So the
shape is the recording's and only the overall level is Pianoteq's (decision). Saved as {key: [LW // 2 + 1]}.

    python scripts/stage2_wave_units.py
"""
import os, sys, argparse
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import numpy as np
import torch
import stage2_rung1 as r1
import stage2_loop as L
from pianonn import stage2 as st2, stage2_ctx as sc

SR = st2.SR
LW = 3648
OUT = "runs/two_stage/wave/units.npy"


def smooth_log(x, f, frac):
    """Median of x over [f 2^-frac/2, f 2^frac/2] per bin (bin 0 kept)."""
    out = x.copy()
    lo = np.searchsorted(f, f * 2 ** (-frac / 2))
    hi = np.searchsorted(f, f * 2 ** (frac / 2), side="right")
    for i in range(1, len(f)):
        out[i] = np.median(x[lo[i]:max(hi[i], lo[i] + 1)])
    return out


def main():
    sys.path.insert(0, "scripts")
    import grown_modal as gm
    sc.ATT_TABLES = "runs/grown/modal/rise1ms"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    S = torch.load("runs/two_stage/rungH/fit.pt", map_location="cpu", weights_only=False)
    h = S["theta"]["h"].numpy()                                      # [2, 8, HL]
    T = np.load("runs/two_stage/rungH/times.npy", allow_pickle=True).item()
    f = np.arange(LW // 2 + 1) * SR / LW
    fH = np.fft.rfftfreq(h.shape[-1], 1 / SR)
    Hp = np.abs(np.fft.rfft(h, axis=-1)) ** 2                        # [2, 8, Fh]
    Hs = np.zeros((2, 8, len(f)))
    for c in range(2):
        for r in range(8):
            Hs[c, r] = np.interp(f, fH[::16], smooth_log(Hp[c, r][::16], fH[::16], 1 / 3)) + 1e-30
    gains = {ps["pid"]: ps["gain"].numpy() for ps in S["pieces"]}
    win = np.hanning(LW)
    acc, cnt = {}, {}
    srcs = L.sources_maestro(L.MAESTRO_TRAIN)
    for src in srcs:
        notes = T[src.pid]["notes"]
        g2 = gains[src.pid] ** 2
        for k, on in notes[:, :2]:
            k = int(k)
            s0 = int(round(on * SR)) - sc.ATT_LEAD
            if s0 < 0 or s0 + LW > src.y.shape[1]:
                continue
            seg = src.y[:, s0:s0 + LW] * win
            P = np.abs(np.fft.rfft(seg, axis=-1)) ** 2               # [2, F]
            r = st2.reg_of(k)
            v = np.mean(P / (g2[:, None] * Hs[:, r]), 0)
            acc[k] = acc.get(k, 0.0) + v
            cnt[k] = cnt.get(k, 0) + 1
    models, _ = r1.load_bank()
    units = {}
    for k in sorted(acc):
        spec = smooth_log(acc[k] / cnt[k], f, 1 / 6)
        shape = np.sqrt(np.maximum(spec, 1e-12 * spec.max()))
        tab = gm.load_table(argparse.Namespace(noise=-54.0, tag="", out=sc.ATT_TABLES), k)
        mk = getattr(models[k], "own", models[k])
        rA = np.mean([np.sqrt(np.mean(gm.strike_for(mk, tab, float(v), take=t)[1] ** 2)) for v in (25, 50, 75, 100) for t in range(tab["resid"].shape[1])])
        units[k] = shape / np.sqrt(np.mean(shape ** 2)) * rA
        if k % 6 == 0:
            q = lambda lo, hi: 20 * np.log10(np.sqrt(np.mean(units[k][(f >= lo) & (f < hi)] ** 2)) / rA)
            print(f"key {k}: {cnt[k]} strikes; the unit's level by band re A's rms: under 500 Hz {q(0, 500):+.1f} dB, 0.5-2 kHz {q(500, 2000):+.1f}, "
                  f"2-6 kHz {q(2000, 6000):+.1f}, over 6 kHz {q(6000, 12001):+.1f}", flush=True)
    np.save(OUT, units, allow_pickle=True)
    print(f"{len(units)} keys -> {OUT}")


if __name__ == "__main__":
    main()

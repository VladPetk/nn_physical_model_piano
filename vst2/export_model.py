"""The bundle of mm4 for the C++ engine (vst2/): runs/spec_music2/mm4/best.pt loaded as scratch/mm4/render2.py loads it (scripts/stereo_play.py's switches plus two=1), everything that
depends only on (key, MIDI velocity) tabulated, the rest as the numbers the engine computes with. Format: vst/bundle_io.py (named arrays; float32 unless marked).

    CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe vst2/export_model.py [out=vst2/bundle/mm4.bin]

or exec'd in a process that already holds S, m (scratch/vst2/server.py). Tables per (key, velocity): the notes' network at the mapped velocity (S.vel, rounded as Session.song does), the
eight members at that velocity (ks.members), times the partial's shape factor exp(pp.shp * tilt). The microphones: the audience pair (stereo_play.AUDIENCE). The room: one pair of tails
(stereo_play.Room.as_recorded(m).tails, a fixed seed): the r1 form (play(even=False))."""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = ["scripts", ".", "vst"]
from bundle_io import write_bundle  # noqa: E402

# Another run's checkpoint: ckpt=RUN/FILE (default mm4/best), loaded with that run's own switches (its runner's; RUN_SWITCHES), e.g. ckpt=mm1/stage1 (the piano before any
# MAESTRO training: the Steinway's keys as generated, only gain, colour and room set), mm1/best, mm2/best, mm3/best.
_ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a) if __name__ == "__main__" else {}
CKPT = _ARGS.get("ckpt", "mm4/best")
# brief_even.txt (2026-12-19): ckpt= may also be a file (ending .pt, e.g. scratch/even/mm4_level.pt) with run=RUN naming its switches (default mm4). A save with the keys' levels (x.kl, h.kd:
# spec_maestro.KEYPLACE) is loaded with keyplace=1 and played with the piano's x.kl in its tables and never the place's h.kd (D5). rk_line=1: the room's send by key (h.rk) by its straight line
# through each key's six nearest keys (spec_maestro.line_w), its rough part left to the place (D5).
RK_LINE = _ARGS.get("rk_line", "0") == "1"
if "S" not in globals():
    torch.cuda.set_per_process_memory_fraction = lambda *a, **k: None
    import spec_maestro as SM
    import stereo_play as SPS
    from pianonn import stereo_play as SP, spec_gen as sg, spec_music2 as m2, spec_maestro as sh
    _MM2 = {q: v for q, v in SPS.SWITCHES.items() if q != "room_fades"}          # scratch/faults/mm2.sh
    RUN_SWITCHES = {"mm1": {}, "mm2": _MM2, "mm3": dict(SPS.SWITCHES), "mm4": dict(SPS.SWITCHES, two="1")}   # mm3, mm4: as stereo_play.load and this exporter always had them
    _FILE = CKPT if CKPT.endswith(".pt") else f"{SM.OUT}{CKPT}.pt"
    SM.RUN = _ARGS.get("run", "mm4") if CKPT.endswith(".pt") else CKPT.split("/")[0]
    z = torch.load(_FILE, weights_only=False, map_location="cpu")
    SM.switches(dict(RUN_SWITCHES[SM.RUN], **({"keyplace": "1"} if "x.kl" in z["t"] else {})), print)
    m2.RING_CENTS = 60.0
    S = SM.Session(torch.device("cpu"))
    m = S.numbers()
    m.tunable = np.zeros(len(m.keys), bool)
    SM.set_state(S, m, z)
    S.off = dict(z["off"])
from pianonn import spec_model as smod  # noqa: E402


def export(out="vst2/bundle/mm4.bin", log=print):
    t_start = time.time()
    st, keys = S.st, sorted(S.st)
    assert keys == list(range(21, 109))
    SR = sg.SR
    A = {}
    with torch.no_grad():
        m.nums.begin([(k, 60.0) for k in keys])
    f32 = lambda a: np.ascontiguousarray(np.asarray(a, np.float32))
    cpx = lambda a: f32(np.stack([np.real(a), np.imag(a)], -1))
    T = lambda q: q.detach().cpu().double().numpy()
    # ---------------- globals
    A["sr"] = np.array([SR], np.float64)
    kt = st[21].kt[0, :st[21].nk[0]]
    assert all(np.allclose(st[k].kt[0, :st[k].nk[0]], kt) for k in keys)
    A["curve_kt"] = f32(kt)
    A["late_s"] = f32(m2.LATE_S)
    dk = st[60].dk
    A["law_dk"] = f32(dk)
    A["ped_knots"] = f32(m2.KNOTS)
    A["oct"] = f32(m2.OCT)
    A["consts"] = np.array([m2.PIN, m2.RAMP_S, sg.TAU0, sg.HOLD0, sg.floor_var(m2.FLOOR_DB), sg.FORM["rise"], float(SM.M.DUR)], np.float64)   # PIN RAMP TAU0 HOLD0 fv rise DUR
    A["noise_ks"] = f32(sg.NOISE_KS)
    A["noise_ku"] = f32(sg.NOISE_KU)
    A["body_kt"] = f32(sg.BODY_KT)
    A["noise_edges"] = f32(sg.NOISE_EDGES)
    A["vel_map"] = np.round(np.asarray(S.vel, float), 2).astype(np.float32)   # MIDI 1..127 -> the velocity the notes are made at
    # ---------------- the law x, per partial pp, soft sf, pedal rows, the recording side h
    x = {q: T(v) for q, v in m.x.items()}
    for q in ("z", "tilt", "delay", "spd", "key", "ham", "spk", "cents", "strc"):
        A["x_" + q] = f32(x[q])
    pp = {q: T(v) for q, v in m.pp.items()}
    sf = {q: T(v) for q, v in m.sf.items()}
    for q in sf:
        A["sf_" + q] = f32(sf[q])
    A["h_sq"] = f32(T(m.h["sq"]))
    A["h_cents"] = f32(T(m.h["cents"]))
    A["ped_body"], A["ped_phase"], A["ped_noise"] = (f32(T(m.ped[q])) for q in ("body", "phase", "noise"))
    bf, br = (T(q) for q in m.nums.body())
    A["body_f"], A["body_rate"] = f32(bf), f32(br)
    # the recording's colour per file (dB): partials (the piano's partials in key order), body modes, noise bands
    R0 = None
    fbar_all = np.concatenate([st[k].fbar for k in keys])
    fcn = np.sqrt(sg.NOISE_EDGES[:-1] * sg.NOISE_EDGES[1:])
    with torch.no_grad():
        for fi in range(len(m.h["gain"])):
            col = lambda f: (m.h["gain"][fi] + sh.curve(m.h["col"], f, sh.COL_F)).detach().cpu().numpy()
            A[f"tint_part_{fi}"], A[f"tint_body_{fi}"], A[f"tint_band_{fi}"] = f32(col(fbar_all)), f32(col(np.abs(bf))), f32(col(fcn))
    # ---------------- per key: partials
    ncl = np.array([st[k].ncl for k in keys])
    p0 = np.concatenate([[0], np.cumsum(ncl)])
    A["ncl"], A["p0"] = ncl.astype(np.int32), p0.astype(np.int32)
    nmodes = [np.array([len(q) for q in st[k].modes]) for k in keys]
    A["nm"] = np.concatenate(nmodes).astype(np.int32)                                     # [3398] modes a partial
    F, Rt, TL, PN, PB = (np.zeros((p0[-1], 8)) for _ in range(5))
    for i, k in enumerate(keys):
        ks = st[k]
        tl = m2.Window._tilt(ks)
        n_, B_ = m2.stretch(ks)
        for c, md in enumerate(ks.modes):
            F[p0[i] + c, :len(md)], F[p0[i] + c, len(md):] = ks.f[md], ks.f[md[0]]
            Rt[p0[i] + c, :len(md)], Rt[p0[i] + c, len(md):] = ks.rate[md], ks.rate[md[0]]
        TL[p0[i]:p0[i + 1]] = tl
        PN[p0[i]:p0[i + 1], 0] = n_
        PB[p0[i]:p0[i + 1], 0] = B_
    A["mode_f"] = f32(F)                                                                   # untuned; the engine tunes by x_cents (+ h_cents[file]) and x_strc (m2.tuned)
    A["mode_rate"] = f32(Rt * np.exp(pp["dec"])[:, None])
    A["mode_rate_raw"] = f32(Rt)                                                          # the ring's and the context's sources use the modes as the members have them (Ring.e0, r0)
    shp = np.exp(pp["shp"][:, None] * TL)                                                 # the amplitudes' factor
    A["mode_shp"] = f32(shp)
    A["part_n"], A["part_B"] = f32(PN[:, 0]), f32(PB[:, 0])
    A["part_fbar"] = f32(fbar_all)
    A["part_dmp"] = f32(np.exp(pp["dmp"]))
    A["has_law"] = np.array([st[k].has_law for k in keys], np.int32)
    # the ring's rate of each partial (the context network's phi acts on it)
    R = S.song((SM.pid(SM.PIECES[0]), 60.0, 0.0, 30.0), rec=False).ring if R0 is None else R0
    A["part_ring_rate"] = f32(T(R.rate))
    # ---------------- the damper's law per damped key: [nh, ncl, ndk] dB and rad (from 0 at the key-up), the holds' log mixing
    nh = max(st[k].nh for k in keys if st[k].has_law)
    HL = np.zeros((88, nh))
    A["law_nh"] = np.array([st[k].nh if st[k].has_law else 0 for k in keys], np.int32)
    A["law_second"] = np.array([int(st[k].second) if st[k].has_law else 0 for k in keys], np.int32)   # 1: the holds mixed in the log of the hold (between()); 0: parts() of SHORT, LONG
    for i, k in enumerate(keys):
        if st[k].has_law:
            HL[i, :st[k].nh] = st[k].lholds
    A["law_holds"] = f32(HL)
    A["law_short_long"] = f32([smod.SHORT, smod.LONG])
    LD, LR = np.zeros((p0[-1], nh, len(dk))), np.zeros((p0[-1], nh, len(dk)))
    for i, k in enumerate(keys):
        if not st[k].has_law:
            continue
        q = m.nums.key(k)
        ld, lr = T(q["law_db"]), T(q["law_rad"])                                           # [nh, ncl, ndk]
        ld[..., 0] = 0.0
        lr[..., 0] = 0.0
        LD[p0[i]:p0[i + 1], :ld.shape[0]] = ld.transpose(1, 0, 2)
        LR[p0[i]:p0[i + 1], :lr.shape[0]] = lr.transpose(1, 0, 2)
    A["law_db"], A["law_rad"] = f32(LD), f32(LR)
    kh = [m.nums.key(k) for k in keys]
    A["key_updelay"] = f32([float(q["updelay"]) for q in kh])
    A["key_slide"] = f32([float(q["slide"]) for q in kh])
    A["key_gain"] = f32([float(q["gain"]) for q in kh])
    # ---------------- the notes' network over (key, MIDI velocity)
    VM = A["vel_map"].astype(float)
    pairs = [(k, float(v)) for k in keys for v in sorted(set(VM.tolist()))]
    log(f"   the network over {len(pairs)} pairs ...")
    with torch.no_grad():
        m.nums.begin(pairs)
    vidx = {v: j for j, v in enumerate(sorted(set(VM.tolist())))}
    VU = np.array(sorted(set(VM.tolist())))
    A["vel_u"] = f32(VU)                                                                  # the distinct mapped velocities
    A["vel_ui"] = np.array([vidx[float(v)] for v in VM], np.int32)                       # MIDI 1..127 -> its index in vel_u
    nv = len(VU)
    M = m.nums.M
    nks, nku = len(sg.NOISE_KS) - 2, len(sg.NOISE_KU) - 2
    CDB = np.zeros((nv, p0[-1], len(kt)))
    CRAD = np.zeros((nv, p0[-1]))
    SLEV, SLATE = np.zeros((nv, p0[-1])), np.zeros((nv, p0[-1]))
    PK = {q: np.zeros((len(keys), nv) + s) for q, s in dict(ham=(), bon=(), tau=(), dn=(), bdb_s=(M,), bph_s=(M,), bdb_u=(M,), bph_u=(M,), bc=(len(sg.BODY_KT),), ns=(sg.NB, nks), nu=(sg.NB, nku), sband=(smod.NB,)).items()}
    fv = sg.floor_var(m2.FLOOR_DB)
    with torch.no_grad():
        for i, k in enumerate(keys):
            ks = st[k]
            for j, v in enumerate(VU):
                q = m.nums.at(k, v)
                CDB[j, p0[i]:p0[i + 1]] = T(q["cdb"])
                CRAD[j, p0[i]:p0[i + 1]] = T(q["crad"])[:, 0]
                for n_ in ("ham", "bon", "tau", "dn", "bdb_s", "bph_s", "bdb_u", "bph_u", "bc"):
                    PK[n_][i, j] = T(q[n_])
                PK["ns"][i, j] = T(sg.tie_knots(fv * 10 ** (q["ns"].double() / 10), sg.NOISE_KS))            # variances, tied
                PK["nu"][i, j] = T(fv * 10 ** (q["nu"].double() / 10))
                sn = ks.kd.soft_numbers(v)
                if sn is not None:
                    a_, b_, c_ = (10 / math.log(10) * np.asarray(z_, float) for z_ in sn)
                    SLEV[j, p0[i]:p0[i + 1]], SLATE[j, p0[i]:p0[i + 1]] = a_[ks.src], b_[ks.src]
                    PK["sband"][i, j] = c_
    if "kl" in m.x:                                                                       # brief_even.txt D5: the piano's level of each key (x.kl, dB) on everything from its strikes; h.kd never played
        KL = T(m.x["kl"])
        CDB += KL[np.repeat(np.arange(88), ncl)][None, :, None]
        for n_ in ("bdb_s", "bdb_u"):
            PK[n_] += KL[:, None, None]
        for n_ in ("ns", "nu"):
            PK[n_] *= 10 ** (KL / 10)[:, None, None, None]
        log(f"   the piano's level by key x.kl on its tables: sd {KL.std():.2f} dB ({KL.min():+.1f} .. {KL.max():+.1f}); h.kd (sd {float(m.h['kd'].std()):.2f} dB) left out")
    A["curve_db"], A["curve_rad"] = f32(CDB), f32(CRAD)
    A["soft_lev"], A["soft_late"] = f32(SLEV), f32(SLATE)
    for n_, v_ in PK.items():
        A["pk_" + n_] = f32(v_)
    # ---------------- the members over (key, velocity grid VG = 1, 4, .. 127): [43, 8 members, modes of the key] complex, their weights, and each partial's member level by velocity
    # (spec_maestro.member_levels, dB): a strike at velocity v takes the members of the nearest VG point, each partial brought to the level interpolated at v
    mo = np.concatenate([[0], np.cumsum([sum(len(q) for q in st[k].modes) for k in keys])])
    A["mo"] = mo.astype(np.int32)                                                         # each key's first mode (modes laid out partial by partial, nm[] each)
    VG = sh.VG
    A["vg"] = f32(VG)
    log(f"   members: {mo[-1]} modes x {len(VG)} velocities x 8 ...")
    MA = np.zeros((len(VG), 8, mo[-1]), np.complex64)
    MW = np.zeros((len(keys), len(VG), 8))
    ML = np.zeros((len(VG), p0[-1]))
    cnt = {}
    for i, k in enumerate(keys):
        ks = st[k]
        ML[:, p0[i]:p0[i + 1]] = sh.member_levels(ks)
        for j, v in enumerate(VG):
            a, w = ks.members(float(v))
            cnt[len(w)] = cnt.get(len(w), 0) + 1
            if len(w) > 8:
                top = np.argsort(-w)[:8]
                a, w = a[top], w[top] / w[top].sum()
            o = mo[i]
            for c, md in enumerate(ks.modes):
                MA[j, :len(w), o:o + len(md)] = a[:, md] * shp[p0[i] + c, :len(md)][None]
                o += len(md)
            MW[i, j, :len(w)] = w
    log(f"   members a set: {cnt}")
    A["mem_amp"] = cpx(MA)
    A["mem_w"] = f32(MW)
    A["mem_lev"] = f32(ML)
    # ---------------- the microphones (the audience pair): per (key, partial) at the members' mean frequency at v 60 (file 1's tuning), the body's modes per key, the noise bands, the delays
    mics = SP.Mics()
    A["mic_delay"] = mics.delay.astype(np.int32)                                         # [2, 88] samples
    A["mic_arrival"] = np.asarray(mics.arrival, np.float64)
    with torch.no_grad():
        tf = m2.tuned(m.x["cents"] + m.h["cents"][1], m.x["strc"], torch.as_tensor(PN[:, 0]), torch.as_tensor(PB[:, 0])) if False else None
    cents1 = x["cents"] + float(T(m.h["cents"])[1])
    G = np.zeros((2, p0[-1]), complex)
    f0s = np.zeros(p0[-1])
    for i, k in enumerate(keys):
        ks = st[k]
        a, w = ks.members(60.0)
        b = math.exp(x["strc"][i]) * PB[p0[i], 0]
        for c, md in enumerate(ks.modes):
            n_ = PN[p0[i] + c, 0]
            fac = math.exp(cents1[i] * math.log(2) / 1200) * math.sqrt((1 + b * n_ ** 2) / (1 + b) * (1 + PB[p0[i], 0]) / (1 + PB[p0[i], 0] * n_ ** 2))
            pw = (w[:, None] * np.abs(a[:, md] * shp[p0[i] + c, :len(md)]) ** 2).sum(0)
            f0s[p0[i] + c] = float((pw * ks.f[md]).sum() / max(pw.sum(), 1e-300)) * fac
    kof = np.repeat(np.arange(88), ncl)
    G = mics.gains(f0s, kof + 21)
    A["mic_part_raw"] = cpx(G)                                                            # without the arrival's phase (the ring's)
    A["mic_part"] = cpx(G * np.exp(2j * np.pi * np.remainder(f0s[None] * mics.arrival[:, kof], 1.0)))
    A["part_f0"] = f32(f0s)
    GB = np.zeros((2, 88, M), complex)
    for i in range(88):
        g_ = mics.gains(bf, np.full(M, i + 21))
        GB[:, i] = g_ * np.exp(2j * np.pi * np.remainder(bf[None] * mics.arrival[:, i:i + 1], 1.0))
    A["mic_body"] = cpx(GB)
    A["mic_band"] = f32(np.stack([mics.band_gains(k) for k in keys], 1))                 # [2, 88, NB]
    # ---------------- the room: r1, one pair of tails, the send per key (power)
    room = SP.Room.as_recorded(m)
    H = room.tails(np.random.default_rng([2026, 12, 18]), np.random.default_rng([2026, 12, 19]), mics.spacing, ch=2)
    A["room_tail"] = f32(H)
    A["room_send"] = f32(T(room.send(m)))
    if RK_LINE:                                                                           # brief_even.txt D5: the room's send by key by its line through the neighbours (power)
        A["room_send"] = f32(np.exp(sh.line_w(88) @ T(m.h["rk"]) * (math.log(10) / 10)))
        log(f"   the room's send by key by its line: the rough part left out, sd {float(np.std(T(m.h['rk']) - sh.line_w(88) @ T(m.h['rk']))):.2f} dB")
    A["room_rates"], A["room_levels"] = f32(room.rates), f32(room.levels)
    A["room_t60"] = f32(room.t60())
    # ---------------- the noise bands as causal filters (a decision for tonight: Butterworth band-passes of order 3 between the band's edges, the top band a high-pass, each scaled so that its power
    # share of white noise is the zero-phase band's (stereo_play.band_shares)); second-order sections [NB, 3, 6], run in double
    from scipy import signal as ssig
    e = sg.NOISE_EDGES
    share = SP.band_shares()
    SOS = np.zeros((sg.NB, 3, 6))
    fr = np.linspace(0, SR / 2, 1 << 17)
    for b in range(sg.NB):
        if b == sg.NB - 1:
            sos = ssig.butter(3, e[b], "highpass", fs=SR, output="sos")
            sos = np.concatenate([sos, [[1, 0, 0, 1, 0, 0]]])[:3]
        else:
            sos = ssig.butter(3, [e[b], min(e[b + 1], SR / 2 * 0.999)], "bandpass", fs=SR, output="sos")
        _, h = ssig.sosfreqz(sos, fr, fs=SR)
        g = math.sqrt(share[b] / np.mean(np.abs(h) ** 2))
        sos = sos.copy()
        sos[0, :3] *= g
        SOS[b] = sos
    A["band_sos"] = np.asarray(SOS, np.float64)
    # ---------------- the context networks' weights (and the ring's numbers, for later)
    A["net_struck"] = f32(T(m.net["net"]))
    A["net_ring"] = f32(T(m.net["rnet"]))
    A["net_ring0"] = f32(T(m.net0))
    A["key_vec"] = f32(T(m.nums.ek if getattr(m.nums, "free", None) is None else m.nums.free["ek"]))
    export_ring(A, T)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_bundle(out, A)
    log(f"   {out}: {os.path.getsize(out) / 1e6:.1f} MB, {len(A)} arrays, {time.time() - t_start:.0f} s")
    return A


def export_ring(A, T):
    """The ring (spec_maestro.Ring, RING_TUNING start, RING_DECAY own): every pair of string partials within GAP (from the untuned strings), its intake at the learnt numbers and at the start's
    (the damped strings' mix), the knock of every (key, velocity) on KN_F, the knock's intake numbers, each key's release rate. A ring of file 1's tuning gives where each partial lies on KN_F."""
    f32 = lambda a: np.ascontiguousarray(np.asarray(a, np.float32))
    s5 = S.song(SM.excerpts()["the loudest"][0], rec=False)
    s5.place(m)
    R = s5.ring
    with torch.no_grad():
        def way(n):
            c = torch.arange(len(R.pa))
            b = R.pb
            ls = n["rg"] + n["rk"][R.kof_t[b]] + n["rkp"][R.kpi] + n["rp"][R.ci]
            return torch.exp(ls) * 2 * R.rate[b] / (1 + (R.gap / (torch.exp(n["rw"]) * R.rate[b] / (2 * math.pi))) ** 2)
        n0 = R.n0
        A["ring_pa"], A["ring_pb"] = R.pa.numpy().astype(np.int32), R.pb.numpy().astype(np.int32)
        A["ring_way"], A["ring_way0"] = f32(T(way(m.ring))), f32(T(way(n0)))
        A["ring_rate"] = f32(T(R.rate))
        A["ring_gap"] = f32(T(R.gap))
        A["ring_rho"] = f32(T(R.release(m.nums)))
        A["ring_damp"] = f32(T(m.h["damp"]))
        A["ring_fj"], A["ring_fu"], A["ring_oct"] = R.fj.numpy().astype(np.int32), f32(T(R.fu)), f32(T(R.oct))
        for nm_, n in (("", m.ring), ("0", n0)):
            A["ring_kg" + nm_], A["ring_ks" + nm_], A["ring_kk" + nm_], A["ring_kp" + nm_] = (f32(T(n[q])) for q in ("kg", "ks", "kk", "kp"))
        keys = sorted(S.st)
        VU = A["vel_u"].astype(float)
        D = np.zeros((88, len(VU), len(m2.KN_F)))
        for i, k in enumerate(keys):
            pairs = [(k, float(v)) for v in VU]
            m.nums.begin(pairs)
            Q = [m.nums.at(*q) for q in pairs]
            D[i] = T(R.knocks(m.nums, Q))
        if "kl" in m.x:                                                                   # brief_even.txt D5: the knock is the key's sound, at its level x.kl
            D *= 10 ** (T(m.x["kl"]) / 10)[:, None, None]
        A["ring_knock"] = f32(D)
        A["ring_kn_f"] = f32(m2.KN_F)
    print(f"   ring: {len(R.pa)} pairs, knock [{D.shape}]")


if __name__ == "__main__" and not globals().get("_SERVER"):
    BUNDLE = export(_ARGS.get("out", "vst2/bundle/mm4.bin"))

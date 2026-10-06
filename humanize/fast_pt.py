"""Pianist Transformer with a lean decoding loop for the CPU (same weights, same sampling as the stock generate).

The stock path runs Hugging Face generate: per token it rebuilds the attention masks, grows a dynamic cache and
computes all 5389 logits. Here: the encoder once per window, the cross-attention keys/values once, a preallocated
self-attention cache, fused q/k/v and gate/up projections, fused attention and norms, logits only over the token
type's valid range, top-p from the top 64 candidates (the full sort only when they hold less than top_p), and the
forced pitch token fed together with the token before it (7 decoder calls per note instead of 8).

Weights: bf16 (as the checkpoint ships; matmuls in bf16, the rest in fp32), fp32, or int8 (dynamic, per channel).
The stock model runs PyTorch's sdpa attention, which ignores the config's attention softcap; so does this.

    python fast_pt.py in.mid out.mid [--seed 0] [--threads 8] [--daw] [--backend cpp|torch] [--temperature 1.0]
                      [--top-p 0.95] [--weights bf16|fp32|int8 (torch backend)]

The default backend is the C++ step (fastdec/fastdec.cpp: bf16 weights, fp32 activations, sampling inside),
about 1.1 ms per token on an i7-14700K, 2.2-2.5 s for 264-287 notes; the torch backend is its reference.
"""
import argparse
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.join(HERE, "PianistTransformer")
sys.path.insert(0, PT)
from miditoolkit import MidiFile  # noqa: E402
from src.model.pianoformer import PianoT5Gemma  # noqa: E402
from src.utils.midi import ids_to_midi, midi_to_ids  # noqa: E402


def _msvc_env():
    """vcvars64.bat's environment (Windows), so that ninja finds cl.exe (as pianonn/cuda_ext.py)."""
    import glob, shutil, subprocess
    if os.name != "nt" or shutil.which("cl"):
        return
    bats = glob.glob(os.path.join("C:" + os.sep, "Program Files*", "Microsoft Visual Studio", "*", "*", "VC", "Auxiliary", "Build", "vcvars64.bat"))
    if not bats:
        raise RuntimeError("no MSVC (vcvars64.bat) found")
    out = subprocess.run(f'cmd /s /c ""{bats[0]}" >nul && set"', capture_output=True, text=True, shell=True).stdout
    for line in out.splitlines():
        k, sep, v = line.partition("=")
        if sep and k:
            os.environ[k] = v


_EXT = None


def native():
    """The C++ decoder step (fastdec/fastdec.cpp), built on first use into fastdec/build."""
    global _EXT
    if _EXT is None:
        _msvc_env()
        from torch.utils.cpp_extension import load
        src = os.path.join(HERE, "fastdec")
        os.makedirs(os.path.join(src, "build"), exist_ok=True)
        _EXT = load(name="fastdec", sources=[os.path.join(src, "fastdec.cpp")], build_directory=os.path.join(src, "build"),
                    extra_cflags=["/O2", "/arch:AVX2", "/openmp"] if os.name == "nt" else ["-O3", "-mavx2", "-mfma", "-fopenmp"],
                    verbose=False)
    return _EXT


def make_linear(w, mode):
    """y = x @ w.T for an fp32 activation row block, with the weights stored as `mode`."""
    if mode == "fp32":
        w = w.float().contiguous()
        return lambda x: F.linear(x, w)
    if mode == "bf16":
        w = w.bfloat16().contiguous()
        return lambda x: F.linear(x.bfloat16(), w).float()
    if mode == "int8":
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
        lin.weight.data.copy_(w.float())
        q = torch.ao.quantization.quantize_dynamic(
            nn.Sequential(lin), {nn.Linear: torch.ao.quantization.per_channel_dynamic_qconfig}, dtype=torch.qint8)[0]
        return q
    raise ValueError(mode)


class FastPT:
    def __init__(self, model_dir=os.path.join(PT, "models", "sft"), weights="bf16", max_len=4096 + 8, backend="cpp"):
        m = PianoT5Gemma.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
        self.model, self.config, self.weights, self.backend = m, m.config, weights, backend
        dc = m.config.decoder
        self.eps, self.H, self.KV, self.D = dc.rms_norm_eps, dc.num_attention_heads, dc.num_key_value_heads, dc.head_dim
        self.hid, self.inter = dc.hidden_size, dc.intermediate_size
        self.scale = dc.query_pre_attn_scalar ** -0.5
        self.final_cap = dc.final_logit_softcapping
        self.window = dc.sliding_window
        self.sliding = [t == "sliding_attention" for t in dc.layer_types]
        dec = m.model.decoder
        self.emb = (dec.embed_tokens.weight.detach() * math.sqrt(dc.hidden_size)).contiguous()
        n = lambda norm: (1.0 + norm.weight.detach().float()).contiguous()
        self.layers = []
        for L in dec.layers:
            sa, ca, mlp = L.self_attn, L.cross_attn, L.mlp
            self.layers.append(dict(
                qkv=make_linear(torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight]).detach(), weights),
                o=make_linear(sa.o_proj.weight.detach(), weights),
                cq=make_linear(ca.q_proj.weight.detach(), weights),
                co=make_linear(ca.o_proj.weight.detach(), weights),
                gu=make_linear(torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight]).detach(), weights),
                d=make_linear(mlp.down_proj.weight.detach(), weights),
                ck=ca.k_proj.weight.detach(), cv=ca.v_proj.weight.detach(),
                n_pre_sa=n(L.pre_self_attn_layernorm), n_post_sa=n(L.post_self_attn_layernorm),
                n_pre_ca=n(L.pre_cross_attn_layernorm), n_post_ca=n(L.post_cross_attn_layernorm),
                n_pre_ff=n(L.pre_feedforward_layernorm), n_post_ff=n(L.post_feedforward_layernorm),
            ))
        self.n_final = n(dec.norm)
        lm = m.lm_head.out_proj.weight.detach()
        self.ranges = [tuple(r) for r in m.config.valid_id_range]
        self.lm = [make_linear(lm[a:b], weights) for a, b in self.ranges]
        inv = dec.rotary_emb.inv_freq.detach().float()
        fr = torch.outer(torch.arange(max_len + 2, dtype=torch.float32), inv)
        emb = torch.cat([fr, fr], -1)
        self.cos, self.sin = emb.cos().contiguous(), emb.sin().contiguous()
        self.max_len = max_len + 2
        if backend == "cpp":  # bf16 weights, as the checkpoint ships
            b = lambda w: w.detach().bfloat16().contiguous()
            mats, norms = [], []
            for L in dec.layers:
                sa, ca, mlp = L.self_attn, L.cross_attn, L.mlp
                mats += [b(torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight])), b(sa.o_proj.weight),
                         b(ca.q_proj.weight), b(ca.o_proj.weight),
                         b(torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight])), b(mlp.down_proj.weight)]
                norms += [n(L.pre_self_attn_layernorm), n(L.post_self_attn_layernorm), n(L.pre_cross_attn_layernorm),
                          n(L.post_cross_attn_layernorm), n(L.pre_feedforward_layernorm), n(L.post_feedforward_layernorm)]
            self.dec = native().Dec(mats, norms, self.n_final, self.emb, self.cos, self.sin,
                                    [b(lm[a:c]) for a, c in self.ranges], [int(x) for x in self.sliding],
                                    self.H, self.KV, self.eps, self.scale, self.final_cap, self.window)

    def _norm(self, x, w):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True).mul_(1.0 / self.hid).add_(self.eps)) * w

    def _attend(self, q, K, V, mask):
        """q (T, H, D); K, V (KV, P, D). Grouped: each kv head serves its H/KV query heads."""
        T, rep = q.shape[0], self.H // self.KV
        qg = q.view(T, self.KV, rep, self.D).permute(1, 2, 0, 3).reshape(self.KV, rep * T, self.D)
        w = torch.baddbmm(mask, qg, K.transpose(1, 2), alpha=self.scale) if mask is not None else             torch.bmm(qg, K.transpose(1, 2)).mul_(self.scale)
        o = torch.bmm(torch.softmax(w, -1), V)  # (KV, rep*T, D)
        return o.view(self.KV, rep, T, self.D).permute(2, 0, 1, 3).reshape(T, self.H * self.D)

    # ---- one window ----
    def _encode(self, ids):
        h = self.model.model.encoder(input_ids=torch.tensor([ids])).last_hidden_state[0]  # (N, 768)
        self.cross = [((h @ L["ck"].T).view(-1, self.KV, self.D).transpose(0, 1).contiguous(),
                       (h @ L["cv"].T).view(-1, self.KV, self.D).transpose(0, 1).contiguous())
                      for L in self.layers]
        self.kc = [torch.zeros(self.KV, self.max_len, self.D) for _ in self.layers]
        self.vc = [torch.zeros(self.KV, self.max_len, self.D) for _ in self.layers]
        if self.backend == "cpp":
            self.dec.set_cross([k for k, _ in self.cross], [v for _, v in self.cross])

    def _rope(self, x, p0):  # x (T, heads, D)
        T, h = x.shape[0], self.D // 2
        c, s = self.cos[p0:p0 + T, None, :], self.sin[p0:p0 + T, None, :]
        return x * c + torch.cat([-x[..., h:], x[..., :h]], -1) * s

    def _decode(self, toks, p0):
        """Feed tokens at positions p0.. ; return the last position's hidden state."""
        T = len(toks)
        x = self.emb[toks[0]][None] if T == 1 else self.emb[torch.tensor(toks)]
        P = p0 + T
        nq, nk = self.H * self.D, self.KV * self.D
        for li, L in enumerate(self.layers):
            qkv = L["qkv"](self._norm(x, L["n_pre_sa"]))
            qk = self._rope(qkv[:, :nq + nk].view(T, self.H + self.KV, self.D), p0)
            self.kc[li][:, p0:P] = qk[:, self.H:].transpose(0, 1)
            self.vc[li][:, p0:P] = qkv[:, nq + nk:].view(T, self.KV, self.D).transpose(0, 1)
            lo = max(0, P - self.window) if self.sliding[li] else 0  # sliding window: kv_idx > q_idx - window
            mask = None
            if T > 1 or lo > 0:
                qi = torch.arange(p0, P)[:, None]
                ki = torch.arange(lo, P)[None, :]
                ok = (ki <= qi) & ((ki > qi - self.window) if self.sliding[li] else True)
                mask = torch.where(ok, 0.0, float("-inf")).repeat(self.H // self.KV, 1)[None]
            a = self._attend(qk[:, :self.H], self.kc[li][:, lo:P], self.vc[li][:, lo:P], mask)
            x = x + self._norm(L["o"](a), L["n_post_sa"])
            cq = L["cq"](self._norm(x, L["n_pre_ca"])).view(T, self.H, self.D)
            a = self._attend(cq, self.cross[li][0], self.cross[li][1], None)
            x = x + self._norm(L["co"](a), L["n_post_ca"])
            gu = L["gu"](self._norm(x, L["n_pre_ff"]))
            h = F.gelu(gu[:, :self.inter], approximate="tanh") * gu[:, self.inter:]
            x = x + self._norm(L["d"](h), L["n_post_ff"])
        return self._norm(x[-1:], self.n_final)

    def _logits(self, h, kind):
        l = self.lm[kind](h)[0]
        return torch.tanh(l / self.final_cap) * self.final_cap

    @staticmethod
    def _sample(l, temperature, top_p, gen):
        """Top-p as in HF (keep a token while the mass ranked above it is < top_p), from the top 64 if they suffice."""
        p = torch.softmax(l / temperature, -1)
        v, i = torch.topk(p, min(64, p.numel()))
        c = v.cumsum(0)
        if c[-1] < top_p and v.numel() < p.numel():
            v, i = torch.sort(p, descending=True)
            c = v.cumsum(0)
        keep = (c - v) < top_p
        keep[0] = True
        return int(i[torch.multinomial(v * keep, 1, generator=gen)])

    def _window(self, ids, prefix, n_new, temperature, top_p, gen, record=None):
        """Decoder sequence: BOS, prefix (teacher-forced), then n_new sampled tokens. Returns prefix + new."""
        self._encode(ids)
        out = list(prefix)
        pending, p0 = [self.config.bos_token_id] + list(prefix), 0
        for s in range(len(prefix), len(prefix) + n_new):
            kind = s % 8
            if kind == 0:  # pitch: forced from the score, fed with the next call
                tok = ids[s]
            else:
                if self.backend == "cpp" and record is None:
                    tok = self.ranges[kind][0] + self.dec.step_sample(pending, p0, kind, temperature, top_p,
                                                                      self.rng.random())
                else:
                    l = self.dec.step(pending, p0, kind) if self.backend == "cpp" else                         self._logits(self._decode(pending, p0), kind)
                    if record is not None:
                        record.append((s, kind, l))
                    tok = self.ranges[kind][0] + self._sample(l, temperature, top_p, gen)
                p0 += len(pending)
                pending = []
            out.append(tok)
            pending.append(tok)
        return out

    @torch.inference_mode()
    def render_ids(self, ids, temperature=1.0, top_p=0.95, seed=0, max_context=4096, overlap=0.5, record=None):
        gen = torch.Generator().manual_seed(seed)
        self.rng = random.Random(seed)
        n = len(ids)
        win = max_context // 8 * 8
        if n <= win:
            return self._window(ids, [], n, temperature, top_p, gen, record)
        # windows as in the stock batch_performance_render (prefix taken without its off-by-one)
        windows, start = [], 0
        while start + win <= n:
            windows.append((start, start + win))
            start += int(win * (1 - overlap)) // 8 * 8
        if windows[-1][1] != n:
            windows.append((start, n))
        res, prev = None, None
        for i, (a, b) in enumerate(windows):
            if i == 0:
                prev = self._window(ids[a:b], [], b - a, temperature, top_p, gen)
                res = list(prev)
                continue
            la, lb = windows[i - 1]
            length = int(((lb - la) - (a - la)) * 0.2)
            prefix = prev[a - la:lb - la - length]
            prev = self._window(ids[a:b], prefix, b - lb + length, temperature, top_p, gen)
            res = res[:-length] + prev[len(prefix):]
        return res

    def render(self, score_midi, **kw):
        ids = midi_to_ids(self.config, score_midi)
        out = self.render_ids(ids, **kw)
        return ids_to_midi(self.config, out, ref=ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--weights", default="bf16", choices=["bf16", "fp32", "int8"], help="PyTorch backend only")
    ap.add_argument("--backend", default="cpp", choices=["cpp", "torch"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--daw", action="store_true", help="also write <out>_daw.mid: timing as a tempo track (map_midi)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t = time.time()
    fp = FastPT(weights=args.weights, backend=args.backend)
    t_load = time.time() - t
    score = MidiFile(args.inp)
    t = time.time()
    perf = fp.render(score, temperature=args.temperature, top_p=args.top_p, seed=args.seed)
    t_run = time.time() - t
    perf.dump(args.out)
    if args.daw:
        from src.model.generate import map_midi
        map_midi(MidiFile(args.inp), perf).dump(os.path.splitext(args.out)[0] + "_daw.mid")
    n = sum(len(i.notes) for i in score.instruments)
    print(f"{os.path.basename(args.inp)}: {n} notes, render {t_run:.2f} s (load {t_load:.1f} s), "
          f"{args.backend}, threads {torch.get_num_threads()}")


if __name__ == "__main__":
    main()

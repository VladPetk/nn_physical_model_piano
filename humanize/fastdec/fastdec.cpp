// Pianist Transformer's decoder step on the CPU in one call: the T5Gemma decoder layers (pre/post RMS norms,
// self-attention with RoPE and grouped keys/values, cross-attention, gated GELU MLP), the final norm and the
// logits over one token type's id range with the final softcap. Weights bf16 (AVX2 matrix-vector), everything
// else fp32. The reference is FastPT._decode in fast_pt.py (PyTorch), itself checked against Hugging Face.
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstring>
#include <vector>

using bf16 = uint16_t;

static inline __m256 load_bf16x8(const bf16* p) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}

static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline float dot(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    return hsum(_mm256_add_ps(acc0, acc1));
}

// y[t][o] = sum_i W[o][i] x[t][i] for t < T; W bf16 [O][I] row-major, I a multiple of 16. The weights are read
// once for all T rows of x.
template <int T>
static void gemv_t(const bf16* W, int64_t O, int64_t I, const float* x, float* y) {
    at::parallel_for(0, O, 32, [&](int64_t a, int64_t b) {
        for (int64_t o = a; o < b; ++o) {
            const bf16* w = W + o * I;
            __m256 acc[T][2];
            for (int t = 0; t < T; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_ps();
            for (int64_t i = 0; i < I; i += 16) {
                __m256 w0 = load_bf16x8(w + i), w1 = load_bf16x8(w + i + 8);
                for (int t = 0; t < T; ++t) {
                    acc[t][0] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + t * I + i), acc[t][0]);
                    acc[t][1] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + t * I + i + 8), acc[t][1]);
                }
            }
            for (int t = 0; t < T; ++t) y[t * O + o] = hsum(_mm256_add_ps(acc[t][0], acc[t][1]));
        }
    });
}

static void gemv(const bf16* W, int64_t O, int64_t I, const float* x, int T, float* y) {
    for (int t0 = 0; t0 < T; t0 += 4) {
        int n = std::min(4, T - t0);
        const float* xs = x + t0 * I;
        float* ys = y + t0 * O;
        switch (n) {
            case 1: gemv_t<1>(W, O, I, xs, ys); break;
            case 2: gemv_t<2>(W, O, I, xs, ys); break;
            case 3: gemv_t<3>(W, O, I, xs, ys); break;
            default: gemv_t<4>(W, O, I, xs, ys); break;
        }
    }
}

struct Dec {
    int64_t nl, hid, H, KV, D, inter, V, maxpos, window;
    float eps, scale, final_cap;
    std::vector<at::Tensor> mats, norms, lm, keep;
    std::vector<int64_t> sliding;
    at::Tensor final_norm, emb, cos, sin;
    std::vector<at::Tensor> kc, vc, ck, cv;  // self-attention cache [KV][maxpos][D]; cross keys/values [KV][N][D]
    int64_t N = 0;

    Dec(std::vector<at::Tensor> mats_, std::vector<at::Tensor> norms_, at::Tensor final_norm_, at::Tensor emb_,
        at::Tensor cos_, at::Tensor sin_, std::vector<at::Tensor> lm_, std::vector<int64_t> sliding_, int64_t H_,
        int64_t KV_, double eps_, double scale_, double final_cap_, int64_t window_)
        : mats(mats_), norms(norms_), lm(lm_), sliding(sliding_), final_norm(final_norm_), emb(emb_), cos(cos_),
          sin(sin_) {
        nl = (int64_t)sliding.size();
        H = H_; KV = KV_;
        hid = emb.size(1);
        V = emb.size(0);
        D = cos.size(1);
        maxpos = cos.size(0);
        inter = mats[5].size(1);
        eps = (float)eps_; scale = (float)scale_; final_cap = (float)final_cap_; window = window_;
        for (int64_t l = 0; l < nl; ++l) {
            kc.push_back(torch::zeros({KV, maxpos, D}));
            vc.push_back(torch::zeros({KV, maxpos, D}));
        }
    }

    void set_cross(std::vector<at::Tensor> k, std::vector<at::Tensor> v) {
        ck = k; cv = v;
        N = k[0].size(1);
    }

    const bf16* W(int64_t l, int which) const {
        return reinterpret_cast<const bf16*>(mats[l * 6 + which].data_ptr<at::BFloat16>());
    }
    const float* nw(int64_t l, int which) const { return norms[l * 6 + which].data_ptr<float>(); }

    void rms(const float* x, const float* w, float* y, int T) const {
        for (int t = 0; t < T; ++t) {
            const float* xt = x + t * hid;
            float ss = dot(xt, xt, (int)hid);
            float r = 1.0f / std::sqrt(ss / (float)hid + eps);
            for (int64_t i = 0; i < hid; ++i) y[t * hid + i] = xt[i] * r * w[i];
        }
    }

    void rope(float* v, int heads, int64_t pos) const {  // rotate_half: (x1, x2) -> (-x2, x1)
        const float* c = cos.data_ptr<float>() + pos * D;
        const float* s = sin.data_ptr<float>() + pos * D;
        int64_t h2 = D / 2;
        for (int h = 0; h < heads; ++h) {
            float* x = v + h * D;
            for (int64_t j = 0; j < h2; ++j) {
                float a = x[j], b = x[j + h2];
                x[j] = a * c[j] - b * s[j];
                x[j + h2] = b * c[j + h2] + a * s[j + h2];
            }
        }
    }

    // q [H][D] -> out [H][D], over keys/values [KV][stride][D] at positions [lo, hi)
    void attend(const float* q, const float* K, const float* Vv, int64_t stride, int64_t lo, int64_t hi,
                float* out) const {
        int64_t rep = H / KV, n = hi - lo;
        at::parallel_for(0, KV, 1, [&](int64_t g0, int64_t g1) {
            std::vector<float> s(rep * n);
            for (int64_t g = g0; g < g1; ++g) {
                const float* Kg = K + g * stride * D;
                const float* Vg = Vv + g * stride * D;
                for (int64_t r = 0; r < rep; ++r) {
                    const float* qh = q + (g * rep + r) * D;
                    float* sr = s.data() + r * n;
                    float m = -INFINITY;
                    for (int64_t p = 0; p < n; ++p) {
                        sr[p] = dot(qh, Kg + (lo + p) * D, (int)D) * scale;
                        m = std::max(m, sr[p]);
                    }
                    float z = 0.f;
                    for (int64_t p = 0; p < n; ++p) { sr[p] = std::exp(sr[p] - m); z += sr[p]; }
                    float iz = 1.0f / z;
                    for (int64_t p = 0; p < n; ++p) sr[p] *= iz;
                }
                for (int64_t r = 0; r < rep; ++r) {
                    float* oh = out + (g * rep + r) * D;
                    const float* sr = s.data() + r * n;
                    for (int64_t j = 0; j < D; j += 8) {
                        __m256 acc = _mm256_setzero_ps();
                        for (int64_t p = 0; p < n; ++p)
                            acc = _mm256_fmadd_ps(_mm256_set1_ps(sr[p]), _mm256_loadu_ps(Vg + (lo + p) * D + j), acc);
                        _mm256_storeu_ps(oh + j, acc);
                    }
                }
            }
        });
    }

    // Feed T tokens at positions p0..p0+T-1; return the logits of the last over lm[kind] (kind < 0: none).
    at::Tensor step(std::vector<int64_t> toks, int64_t p0, int64_t kind) {
        int T = (int)toks.size();
        int64_t nq = H * D, nk = KV * D, nqkv = nq + 2 * nk;
        std::vector<float> x(T * hid), h(T * hid), qkv(T * nqkv), att(T * nq), o(T * hid), gu(T * 2 * inter),
            m(T * inter);
        const float* E = emb.data_ptr<float>();
        for (int t = 0; t < T; ++t) std::memcpy(&x[t * hid], E + toks[t] * hid, hid * sizeof(float));
        auto add_normed = [&](const float* w) {  // x += rms(o) * w
            for (int t = 0; t < T; ++t) {
                const float* ot = &o[t * hid];
                float r = 1.0f / std::sqrt(dot(ot, ot, (int)hid) / (float)hid + eps);
                for (int64_t i = 0; i < hid; ++i) x[t * hid + i] += ot[i] * r * w[i];
            }
        };
        for (int64_t l = 0; l < nl; ++l) {
            float* K = kc[l].data_ptr<float>();
            float* Vc = vc[l].data_ptr<float>();
            // self-attention
            rms(x.data(), nw(l, 0), h.data(), T);
            gemv(W(l, 0), nqkv, hid, h.data(), T, qkv.data());
            for (int t = 0; t < T; ++t) {
                float* qt = &qkv[t * nqkv];
                int64_t pos = p0 + t;
                rope(qt, (int)H, pos);
                rope(qt + nq, (int)KV, pos);
                for (int64_t g = 0; g < KV; ++g) {
                    std::memcpy(K + (g * maxpos + pos) * D, qt + nq + g * D, D * sizeof(float));
                    std::memcpy(Vc + (g * maxpos + pos) * D, qt + nq + nk + g * D, D * sizeof(float));
                }
            }
            for (int t = 0; t < T; ++t) {
                int64_t pos = p0 + t;
                int64_t lo = sliding[l] ? std::max<int64_t>(0, pos + 1 - window) : 0;
                attend(&qkv[t * nqkv], K, Vc, maxpos, lo, pos + 1, &att[t * nq]);
            }
            gemv(W(l, 1), hid, nq, att.data(), T, o.data());
            add_normed(nw(l, 1));
            // cross-attention
            rms(x.data(), nw(l, 2), h.data(), T);
            gemv(W(l, 2), nq, hid, h.data(), T, qkv.data());  // queries only: [T][nq] in qkv's first rows
            for (int t = 0; t < T; ++t)
                attend(&qkv[t * nq], ck[l].data_ptr<float>(), cv[l].data_ptr<float>(), N, 0, N, &att[t * nq]);
            gemv(W(l, 3), hid, nq, att.data(), T, o.data());
            add_normed(nw(l, 3));
            // MLP
            rms(x.data(), nw(l, 4), h.data(), T);
            gemv(W(l, 4), 2 * inter, hid, h.data(), T, gu.data());
            const float k0 = 0.7978845608028654f;  // sqrt(2 / pi)
            for (int t = 0; t < T; ++t)
                for (int64_t j = 0; j < inter; ++j) {
                    float g = gu[t * 2 * inter + j], u = gu[t * 2 * inter + inter + j];
                    m[t * inter + j] = 0.5f * g * (1.0f + std::tanh(k0 * (g + 0.044715f * g * g * g))) * u;
                }
            gemv(W(l, 5), hid, inter, m.data(), T, o.data());
            add_normed(nw(l, 5));
        }
        if (kind < 0) return at::Tensor();
        std::vector<float> fin(hid);
        rms(&x[(T - 1) * hid], final_norm.data_ptr<float>(), fin.data(), 1);
        const at::Tensor& L = lm[kind];
        int64_t R = L.size(0);
        at::Tensor out = torch::empty({R});
        float* y = out.data_ptr<float>();
        gemv(reinterpret_cast<const bf16*>(L.data_ptr<at::BFloat16>()), R, hid, fin.data(), 1, y);
        for (int64_t r = 0; r < R; ++r) y[r] = std::tanh(y[r] / final_cap) * final_cap;
        return out;
    }

    // step + top-p sampling as Hugging Face's (keep a token while the mass ranked above it is < top_p) with the
    // uniform draw u in [0, 1); returns the index within lm[kind]'s range.
    int64_t step_sample(std::vector<int64_t> toks, int64_t p0, int64_t kind, double temperature, double top_p, double u) {
        at::Tensor l = step(toks, p0, kind);
        const float* y = l.data_ptr<float>();
        int64_t R = l.size(0);
        std::vector<double> p(R);
        double mx = -INFINITY;
        for (int64_t r = 0; r < R; ++r) mx = std::max(mx, (double)y[r] / temperature);
        double z = 0;
        for (int64_t r = 0; r < R; ++r) { p[r] = std::exp((double)y[r] / temperature - mx); z += p[r]; }
        for (int64_t r = 0; r < R; ++r) p[r] /= z;
        std::vector<int64_t> idx(R);
        std::iota(idx.begin(), idx.end(), 0);
        auto by_p = [&](int64_t a, int64_t b) { return p[a] > p[b] || (p[a] == p[b] && a < b); };
        int64_t k = std::min<int64_t>(64, R);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), by_p);
        double c = 0;
        for (int64_t i = 0; i < k; ++i) c += p[idx[i]];
        if (c < top_p && k < R) { std::sort(idx.begin(), idx.end(), by_p); k = R; }
        double above = 0, kept = 0;
        int64_t n = 0;
        for (; n < k; ++n) {
            if (n > 0 && above >= top_p) break;
            above += p[idx[n]];
        }
        kept = above;
        double t = u * kept, acc = 0;
        for (int64_t i = 0; i < n; ++i) {
            acc += p[idx[i]];
            if (t < acc) return idx[i];
        }
        return idx[n - 1];
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Dec>(m, "Dec")
        .def(py::init<std::vector<at::Tensor>, std::vector<at::Tensor>, at::Tensor, at::Tensor, at::Tensor,
                      at::Tensor, std::vector<at::Tensor>, std::vector<int64_t>, int64_t, int64_t, double, double,
                      double, int64_t>())
        .def("set_cross", &Dec::set_cross)
        .def("step", &Dec::step)
        .def("step_sample", &Dec::step_sample);
}

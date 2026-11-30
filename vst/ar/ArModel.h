// The per-sample likelihood model's step (docs/likelihood.md, E0): stereo, 24 kHz, strictly causal.
//
//   frame (every `hop` samples, at the frame start): a frame GRU (F units) over the performance state built from the
//     events before the frame start -> per-frame input vectors cA (3N) for GRU_A and cB (3NB) for GRU_B.
//   events (note-on, note-off, pedal) at sample t: their embedding rows are added to the GRU_A / GRU_B inputs from
//     sample t to the frame end, so every event reaches the output at its own sample (zero added lag); the next frame
//     carries it (with its offset in the frame) through the frame GRU.
//   sample t: GRU_A (N units, block-sparse recurrent matrix) <- cA + events + W_x [x_{t-1}]; GRU_B (NB units) <- h_A;
//     head L: mixture of K logistics from h_B -> sample L; head R from [h_B, L] -> sample R.
//
// GRU equations as torch.nn.GRU: r = s(Wir x + bir + Whr h + bhr), z = s(...), n = tanh(Win x + bin + r (Whn h + bhn)),
// h' = (1 - z) n + z h. Gate order r, z, n (PyTorch's).
#pragma once
#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <random>
#include <vector>

#include "ArKernels.h"

namespace ar {

struct Config {
  int N = 512;          // GRU_A units
  double density = 1;   // GRU_A recurrent block density
  int NB = 32;          // GRU_B units
  int F = 256;          // frame GRU units
  int Din = 368;        // frame input features (pianonn/armodel.py DIN_PAD)
  int H = 64;           // head hidden units
  int K = 10;           // logistics per channel
  int hop = 120;        // frame hop, samples
  int nx = 4;           // per-sample input features: L, R, mu(L), mu(R)
  bool int8 = false;    // int8 GRU_A recurrent + GRU_B input products
  float x_scale = 1;    // gain on the raw x_{t-1} inputs (and on L into head R)
  float mu_scale = 1;   // gain on the network's part of the means
  int lp = 0;           // order of the linear prediction added to the means (0: none)
  bool lp_adapt = false;  // coefficients move per sample with h_B
  bool bw = false;      // means and scales on the computed backward predictor (pianonn/armodel.py backward_lp)
  bool bw_scale = false;  // the log scales on its running error too (armodel bw_scale; unstable in free running)
  bool mu_rel = false;  // the network's mean offsets = mu_scale * tanh(.) * the component's scale (armodel mu_rel)
  double bw_gamma = 0.999;  // backward predictor: coefficient k scaled by gamma^k after every refit (armodel BW_GAMMA)
  double bw_rho = 0;        // > 0: poles capped at radius rho (pulled in only when a refit exceeds it; armodel BW_RHO)
};

// all roots of z^P - a_0 z^(P-1) - ... - a_(P-1) inside radius rho (the step-down / Schur-Cohn test; the predictor
// x_t = sum_k a_k x_(t-1-k)); armodel.stable_at is the same code
inline bool stable_at(const double* a, int P, double rho) {
  double al[64], tmp[64];
  double rk = 1;
  al[0] = 1;
  for (int k = 1; k <= P; ++k) rk *= rho, al[k] = -a[k - 1] / rk;
  for (int m = P; m >= 1; --m) {
    const double km = al[m];
    if (!(std::fabs(km) < 1)) return false;
    const double d = 1 - km * km;
    for (int i = 1; i < m; ++i) tmp[i] = (al[i] - km * al[m - i]) / d;
    for (int i = 1; i < m; ++i) al[i] = tmp[i];
  }
  return true;
}
// pull every pole in by the largest s in [0, 1] that leaves them inside rho: a grid search, 4 rounds of 16 steps (the
// stable s form an interval [0, s*)); no change if they already are. armodel.cap_radius / cap_radius_t: the same
inline void cap_radius(double* a, int P, double rho) {
  if (stable_at(a, P, rho)) return;
  double lo = 0, w = 1, b[64];
  for (int r = 0; r < 4; ++r) {
    w /= 16;
    int best = 0;
    for (int i = 1; i <= 16; ++i) {
      const double s = lo + i * w;
      double sk = 1;
      for (int k = 0; k < P; ++k) sk *= s, b[k] = a[k] * sk;
      if (stable_at(b, P, rho)) best = i;
    }
    lo += best * w;
  }
  double sk = 1;
  for (int k = 0; k < P; ++k) sk *= lo, a[k] *= sk;
}

struct Gru {  // weights of one GRU layer whose input part is supplied by the caller (gi, 3n)
  int n = 0;
  BlockMat Wh;            // 3n x n
  std::vector<float> bh;  // 3n
};

class Model {
public:
  Config c;
  Gru A, B, Fr;
  BlockMat WxA;                    // 3N x nx (dense, padded to 4 cols)
  BlockMat WiB;                    // 3NB x N (dense)
  BlockMat WcA, WcB;               // 3N x F, 3NB x F (dense, once per frame)
  BlockMat WiF;                    // 3F x Din (dense, once per frame)
  std::vector<float> bcA, bcB, biF;
  std::vector<float> evA, evB;     // event tables: [n_event_rows][3N], [n_event_rows][3NB]
  int n_event_rows = 88 * 2 + 3 + 1;  // note-on per key, note-off per key, pedals, velocity (armodel.N_ROWS)
  BlockMat W1L, W2L, W1R, W2R;     // heads: H x NB, 3K x H; H x (NB + 4), 3K x H
  std::vector<float> b1L, b2L, b1R, b2R;

  // state
  std::vector<float> hA, hB, hF, cA, cB, eA, eB, giA, ghA, giB, ghB, giF, ghF, feat, hidL, parL, inR, hidR, parR;
  std::vector<uint8_t> hAq, hBq;
  float x[4] = {0, 0, 0, 0};
  // linear prediction: static coefficients (oldest first; index lp-1 = x[t-1]), R's weight on L now, and the
  // per-sample maps from h_B (lp_adapt)
  std::vector<float> lpL, lpR, histL, histR, cL, cR;
  float lpRL = 1;
  BlockMat WlpL, WlpR;  // lp x NB, (lp + 1) x NB (rows padded to 8)
  std::vector<float> blpL, blpR;

  // the backward predictor (armodel.backward_lp, BW_*): per channel the exponentially weighted Gram matrix of the
  // past, refitted at every frame start from the frame before (double precision)
  static constexpr int BW_P = 32;
  static constexpr double BW_TAU = 0.05, BW_FLOOR = 1e-6;
  struct Bw {
    std::vector<double> G, g, a, buf;  // buf: the last BW_P samples before the frame, then the frame's samples
    double err2 = 1e-10;
    int n = 0;                         // samples of the current frame in buf
    float logscale = 0;
  } bwc[2];
  double bw_lam = 0;
  long long t = 0;
  uint32_t rng = 0x12345678u;

  static void init_dense(BlockMat& m, int rows, int cols, float gain, std::mt19937& g, const uint8_t* mask = nullptr,
                         double density = 1) {
    std::normal_distribution<float> nd(0.0f, gain / std::sqrt(float(cols) * float(density)));
    std::vector<float> d(size_t(rows) * cols);
    for (auto& v : d) v = nd(g);
    m.from_dense(d.data(), rows, cols, mask);
  }
  static int pad4(int n) { return (n + 3) / 4 * 4; }

  void build_random(const Config& cfg, uint32_t seed = 1) {
    c = cfg;
    std::mt19937 g(seed);
    const int N = c.N, NB = c.NB, F = c.F;
    A.n = N, B.n = NB, Fr.n = F;
    auto mask = random_block_mask(3 * N, N, c.density, g);
    init_dense(A.Wh, 3 * N, N, 1.0f, g, c.density < 1 ? mask.data() : nullptr, c.density);
    init_dense(B.Wh, 3 * NB, NB, 1.0f, g);
    init_dense(Fr.Wh, 3 * F, F, 1.0f, g);
    init_dense(WxA, 3 * N, 4, 1.0f, g);
    init_dense(WiB, 3 * NB, N, 1.0f, g);
    init_dense(WcA, 3 * N, F, 1.0f, g);
    init_dense(WcB, 3 * NB, F, 1.0f, g);
    init_dense(WiF, 3 * F, c.Din, 1.0f, g);
    init_dense(W1L, c.H, NB, 1.0f, g);
    init_dense(W2L, pad8(3 * c.K), c.H, 1.0f, g);
    init_dense(W1R, c.H, NB + 4, 1.0f, g);
    init_dense(W2R, pad8(3 * c.K), c.H, 1.0f, g);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    auto vec = [&](std::vector<float>& v, size_t n) { v.resize(n); for (auto& e : v) e = nd(g); };
    vec(A.bh, 3 * N), vec(B.bh, 3 * NB), vec(Fr.bh, 3 * F), vec(bcA, 3 * N), vec(bcB, 3 * NB), vec(biF, 3 * F);
    vec(evA, size_t(n_event_rows) * 3 * N), vec(evB, size_t(n_event_rows) * 3 * NB);
    vec(b1L, c.H), vec(b2L, pad8(3 * c.K)), vec(b1R, c.H), vec(b2R, pad8(3 * c.K));
    if (c.lp) {
      vec(lpL, c.lp), vec(lpR, c.lp);
      if (c.lp_adapt) {
        init_dense(WlpL, pad8(c.lp), NB, 0.1f, g), init_dense(WlpR, pad8(c.lp + 1), NB, 0.1f, g);
        vec(blpL, pad8(c.lp + 1)), vec(blpR, pad8(c.lp + 1));
      }
    }
    reset();
  }
  static int pad8(int n) { return (n + 7) / 8 * 8; }

  void reset() {
    const int N = c.N, NB = c.NB, F = c.F;
    hA.assign(N, 0), hB.assign(NB, 0), hF.assign(F, 0), cA.assign(3 * N, 0), cB.assign(3 * NB, 0);
    eA.assign(3 * N, 0), eB.assign(3 * NB, 0), giA.assign(3 * N, 0), ghA.assign(3 * N, 0), giB.assign(3 * NB, 0),
        ghB.assign(3 * NB, 0), giF.assign(3 * F, 0), ghF.assign(3 * F, 0), feat.assign(c.Din, 0);
    hidL.assign(c.H, 0), parL.assign(pad8(3 * c.K), 0), inR.assign(NB + 4, 0), hidR.assign(c.H, 0),
        parR.assign(pad8(3 * c.K), 0);
    hAq.assign(N, 127), hBq.assign(NB, 127);
    histL.assign(c.lp, 0.0f), histR.assign(c.lp, 0.0f);
    bw_lam = std::exp(-1.0 / (BW_TAU * 24000.0));
    for (auto& b : bwc) {
      b.G.assign(BW_P * BW_P, 0.0), b.g.assign(BW_P, 0.0), b.a.assign(BW_P, 0.0), b.buf.assign(BW_P + c.hop, 0.0);
      b.err2 = 1e-10, b.n = 0;
      b.logscale = float(std::log(std::max(std::sqrt(b.err2), BW_FLOOR) * std::sqrt(3.0) / 3.14159265358979323846));
    }
    cL.assign(pad8(c.lp + 1), 0.0f), cR.assign(pad8(c.lp + 1), 0.0f);
    for (float& v : x) v = 0;
    t = 0;
  }

  // weight bytes touched per sample (GRU_A recurrent, the rest of the per-sample path) and per frame
  size_t bytes_A() const { return c.int8 ? A.Wh.bytes_int8() : A.Wh.bytes_fp32(); }
  size_t bytes_sample() const {
    return bytes_A() + (c.int8 ? WiB.bytes_int8() : WiB.bytes_fp32()) + B.Wh.bytes_fp32() + WxA.bytes_fp32() +
           W1L.bytes_fp32() + W2L.bytes_fp32() + W1R.bytes_fp32() + W2R.bytes_fp32() + 4 * (3 * c.N + 3 * c.NB) * 4 +
           (c.lp_adapt ? WlpL.bytes_fp32() + WlpR.bytes_fp32() : 0);
  }
  size_t bytes_frame() const { return WcA.bytes_fp32() + WcB.bytes_fp32() + WiF.bytes_fp32() + Fr.Wh.bytes_fp32(); }
  // multiply-adds per sample (frame work amortised over the hop)
  double macs_sample() const {
    const double ps = double(A.Wh.blocks()) * 32 + double(WiB.blocks() + B.Wh.blocks() + WxA.blocks()) * 32 +
                      double(W1L.blocks() + W2L.blocks() + W1R.blocks() + W2R.blocks()) * 32 +
                      (c.lp_adapt ? double(WlpL.blocks() + WlpR.blocks()) * 32 : 0) + 3.0 * c.lp;
    const double pf = double(WcA.blocks() + WcB.blocks() + WiF.blocks() + Fr.Wh.blocks()) * 32;
    return ps + pf / c.hop;
  }

  // performance-state features for the next frame (the caller fills `feat`; the benchmark uses noise)
  void frame_step() {
    // frame GRU
    std::fill(giF.begin(), giF.end(), 0.0f);
    for (int i = 0; i < 3 * c.F; ++i) giF[i] = biF[i];
    gemv_fp32(WiF, feat.data(), giF.data());
    gru_update(Fr, giF.data(), ghF.data(), hF.data(), nullptr, false);
    for (int i = 0; i < 3 * c.N; ++i) cA[i] = bcA[i];
    for (int i = 0; i < 3 * c.NB; ++i) cB[i] = bcB[i];
    gemv_fp32(WcA, hF.data(), cA.data());
    gemv_fp32(WcB, hF.data(), cB.data());
    std::fill(eA.begin(), eA.end(), 0.0f);
    std::fill(eB.begin(), eB.end(), 0.0f);
  }

  void event(int row, float value) {
    const float* a = evA.data() + size_t(row) * 3 * c.N;
    const float* b = evB.data() + size_t(row) * 3 * c.NB;
    for (int i = 0; i < 3 * c.N; ++i) eA[i] += value * a[i];
    for (int i = 0; i < 3 * c.NB; ++i) eB[i] += value * b[i];
  }

  // one GRU update; gi holds the input part (3n), the recurrent part is computed here into gh
  void gru_update(const Gru& L, const float* gi, float* gh, float* h, uint8_t* hq, bool int8) {
    const int n = L.n;
    for (int i = 0; i < 3 * n; ++i) gh[i] = L.bh[i];
    if (int8) gemv_int8(L.Wh, hq, gh);
    else gemv_fp32(L.Wh, h, gh);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
      const __m256 r = sigmoid8(_mm256_add_ps(_mm256_loadu_ps(gi + i), _mm256_loadu_ps(gh + i)));
      const __m256 z = sigmoid8(_mm256_add_ps(_mm256_loadu_ps(gi + n + i), _mm256_loadu_ps(gh + n + i)));
      const __m256 nn = tanh8(_mm256_fmadd_ps(r, _mm256_loadu_ps(gh + 2 * n + i), _mm256_loadu_ps(gi + 2 * n + i)));
      const __m256 ho = _mm256_loadu_ps(h + i);
      _mm256_storeu_ps(h + i, _mm256_fmadd_ps(z, _mm256_sub_ps(ho, nn), nn));  // (1-z) n + z h
    }
    for (; i < n; ++i) {
      const float r = sigmoid1(gi[i] + gh[i]), z = sigmoid1(gi[n + i] + gh[n + i]);
      const float nn = tanh1(gi[2 * n + i] + r * gh[2 * n + i]);
      h[i] = (1 - z) * nn + z * h[i];
    }
    if (hq) quantize_act(h, hq, n);
  }

  float uniform() {  // xorshift32 -> (0, 1)
    rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5;
    return (float(rng >> 8) + 0.5f) * (1.0f / 16777216.0f);
  }
  // sample one value from a mixture of K logistics: params = [logit K | mu K | log s K]
  float sample_mol(const float* p) {
    const int K = c.K;
    float m = p[0];
    for (int k = 1; k < K; ++k) m = std::max(m, p[k]);
    float e[32], s = 0;
    for (int k = 0; k < K; ++k) s += e[k] = std::exp(p[k] - m);
    float u = uniform() * s;
    int k = 0;
    while (k < K - 1 && (u -= e[k]) > 0) ++k;
    const float v = uniform();
    const float y = p[K + k] + std::exp(p[2 * K + k]) * (std::log(v) - std::log1p(-v));
    return std::max(-1.0f, std::min(1.0f, y));
  }
  static float tanh1x(float v) { return std::tanh(v); }  // exact: the mean offsets need it (parity with torch.tanh)
  static float mulaw(float v) { return std::copysign(std::log1p(255.0f * std::fabs(v)) / std::log(256.0f), v); }

  void head(const BlockMat& W1, const std::vector<float>& b1, const BlockMat& W2, const std::vector<float>& b2,
            const float* in, float* hid, float* par) {
    for (int i = 0; i < c.H; ++i) hid[i] = b1[i];
    gemv_fp32(W1, in, hid);
    for (int i = 0; i + 8 <= c.H; i += 8) _mm256_storeu_ps(hid + i, tanh8(_mm256_loadu_ps(hid + i)));
    for (int i = 0; i < W2.rows; ++i) par[i] = b2[i];
    gemv_fp32(W2, hid, par);
  }

  struct Event {
    int row;
    float value;
  };

  // one sample. Order: the frame update (at a frame start, from `feat`, which the caller sets for that frame), then
  // this sample's events, then the step. With `tf` (teacher forcing: this sample's true L, R) the heads' inputs and
  // the next x use the true values; parL / parR receive the head params (3K each) if given.
  // fold the finished frame into one channel's statistics and refit (armodel.backward_lp, same order of operations)
  void bw_update(Bw& b) {
    const int P = BW_P, n = b.n;
    if (n == 0) return;
    const double L = std::pow(bw_lam, n);
    double e2 = 0;
    for (double& v : b.G) v *= L;
    for (double& v : b.g) v *= L;
    for (int i = 0; i < n; ++i) {
      const double w = std::pow(bw_lam, n - 1 - i);
      const double* xr = &b.buf[P + i - 1];  // xr[-k] = x[s0 + i - 1 - k]
      const double y = b.buf[P + i];
      double pr = 0;
      for (int k = 0; k < P; ++k) pr += b.a[k] * xr[-k];
      e2 += (y - pr) * (y - pr);
      for (int k = 0; k < P; ++k) {
        const double wk = w * xr[-k];
        b.g[k] += wk * y;
        for (int j = 0; j < P; ++j) b.G[k * P + j] += wk * xr[-j];
      }
    }
    b.err2 = L * b.err2 + (1 - L) * e2 / n;
    // solve (G + ridge) a = g by Cholesky
    double tr = 0;
    for (int k = 0; k < P; ++k) tr += b.G[k * P + k];
    std::vector<double> A(b.G);
    for (int k = 0; k < P; ++k) A[k * P + k] += 1e-9 * tr / P + 1e-12;
    std::vector<double> y(b.g);
    for (int j = 0; j < P; ++j) {
      double d = A[j * P + j];
      for (int k = 0; k < j; ++k) d -= A[j * P + k] * A[j * P + k];
      d = std::sqrt(std::max(d, 1e-300));
      A[j * P + j] = d;
      for (int i = j + 1; i < P; ++i) {
        double v = A[i * P + j];
        for (int k = 0; k < j; ++k) v -= A[i * P + k] * A[j * P + k];
        A[i * P + j] = v / d;
      }
    }
    for (int i = 0; i < P; ++i) {  // forward L z = g
      double v = y[i];
      for (int k = 0; k < i; ++k) v -= A[i * P + k] * y[k];
      y[i] = v / A[i * P + i];
    }
    for (int i = P - 1; i >= 0; --i) {  // back L^T a = z
      double v = y[i];
      for (int k = i + 1; k < P; ++k) v -= A[k * P + i] * y[k];
      y[i] = v / A[i * P + i];
    }
    double gk = 1;
    for (int k = 0; k < P; ++k) gk *= c.bw_gamma, b.a[k] = y[k] * gk;
    if (c.bw_rho > 0) cap_radius(b.a.data(), P, c.bw_rho);
    // the next frame's buffer starts with the last P samples
    for (int k = 0; k < P; ++k) b.buf[k] = b.buf[n + k];
    b.n = 0;
    b.logscale = float(std::log(std::max(std::sqrt(b.err2), BW_FLOOR) * std::sqrt(3.0) / 3.14159265358979323846));
  }
  double bw_pred(const Bw& b) const {
    const double* xr = &b.buf[BW_P + b.n - 1];
    double pr = 0;
    for (int k = 0; k < BW_P; ++k) pr += b.a[k] * xr[-k];
    return pr;
  }

  void step(const Event* ev, int nev, float* outL, float* outR, const float* tf = nullptr, float* parLout = nullptr,
            float* parRout = nullptr) {
    if (t % c.hop == 0) {
      if (c.bw && t > 0) bw_update(bwc[0]), bw_update(bwc[1]);
      frame_step();
    }
    for (int e = 0; e < nev; ++e) event(ev[e].row, ev[e].value);
    const int N = c.N, NB = c.NB;
    // GRU_A
    for (int i = 0; i < 3 * N; ++i) giA[i] = cA[i] + eA[i];
    gemv_fp32(WxA, x, giA.data());
    gru_update(A, giA.data(), ghA.data(), hA.data(), c.int8 ? hAq.data() : nullptr, c.int8);
    // GRU_B
    for (int i = 0; i < 3 * NB; ++i) giB[i] = cB[i] + eB[i];
    if (c.int8) gemv_int8(WiB, hAq.data(), giB.data());
    else gemv_fp32(WiB, hA.data(), giB.data());
    gru_update(B, giB.data(), ghB.data(), hB.data(), nullptr, false);
    // heads
    head(W1L, b1L, W2L, b2L, hB.data(), hidL.data(), parL.data());
    const int K = c.K, P = c.lp;
    if (P && c.lp_adapt) {
      for (int i = 0; i < WlpL.rows; ++i) cL[i] = i < P ? blpL[i] : 0.0f;
      for (int i = 0; i < WlpR.rows; ++i) cR[i] = i <= P ? blpR[i] : 0.0f;
      gemv_fp32(WlpL, hB.data(), cL.data());
      gemv_fp32(WlpR, hB.data(), cR.data());
    }
    float predL = 0, predR = 0;
    const float baseL = c.bw ? float(bw_pred(bwc[0])) : 0.0f, baseR = c.bw ? float(bw_pred(bwc[1])) : 0.0f;
    for (int j = 0; j < P; ++j) predL += (lpL[j] + cL[j]) * histL[j];
    if (c.bw && c.bw_scale)
      for (int k = 2 * K; k < 3 * K; ++k) parL[k] += bwc[0].logscale;
    for (int k = K; k < 2 * K; ++k)
      parL[k] = (c.mu_rel ? c.mu_scale * tanh1x(parL[k]) * std::exp(std::max(parL[K + k], -12.0f)) : c.mu_scale * parL[k]) +
                predL + baseL;
    const float L = tf ? tf[0] : sample_mol(parL.data());
    for (int i = 0; i < NB; ++i) inR[i] = hB[i];
    inR[NB] = L * c.x_scale, inR[NB + 1] = mulaw(L), inR[NB + 2] = 0, inR[NB + 3] = 0;
    head(W1R, b1R, W2R, b2R, inR.data(), hidR.data(), parR.data());
    if (P) {
      for (int j = 0; j < P; ++j) predR += (lpR[j] + cR[j]) * histR[j];
      predR += (lpRL + cR[P]) * (L - baseL);
    }
    if (c.bw && c.bw_scale)
      for (int k = 2 * K; k < 3 * K; ++k) parR[k] += bwc[1].logscale;
    for (int k = K; k < 2 * K; ++k)
      parR[k] = (c.mu_rel ? c.mu_scale * tanh1x(parR[k]) * std::exp(std::max(parR[K + k], -12.0f)) : c.mu_scale * parR[k]) +
                predR + baseR;
    const float R = tf ? tf[1] : sample_mol(parR.data());
    if (c.bw) {
      bwc[0].buf[BW_P + bwc[0].n++] = L;
      bwc[1].buf[BW_P + bwc[1].n++] = R;
    }
    if (P) {
      std::memmove(histL.data(), histL.data() + 1, (P - 1) * sizeof(float)), histL[P - 1] = L;
      std::memmove(histR.data(), histR.data() + 1, (P - 1) * sizeof(float)), histR[P - 1] = R;
    }
    if (parLout) std::copy(parL.begin(), parL.begin() + 3 * c.K, parLout);
    if (parRout) std::copy(parR.begin(), parR.begin() + 3 * c.K, parRout);
    x[0] = L * c.x_scale, x[1] = R * c.x_scale, x[2] = mulaw(L), x[3] = mulaw(R);
    *outL = L, *outR = R;
    ++t;
  }
  void step(float* outL, float* outR) { step(nullptr, 0, outL, outR); }

  // weights written by pianonn/armodel.py ARModel.export; `int8` picks the products' precision; zero 8x4 blocks of
  // GRU_A's recurrent matrix are dropped (its sparsity)
  void load(const std::string& path, bool int8) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[4];
    int hdr[8];
    if (std::fread(magic, 1, 4, f) != 4 || std::fread(hdr, 4, 8, f) != 8) throw std::runtime_error("bad header " + path);
    const std::string mg(magic, 4);
    if (mg != "ARM1" && mg != "ARM2" && mg != "ARM3") throw std::runtime_error("bad magic " + path);
    c.x_scale = 1, c.mu_scale = 1, c.lp = 0, c.lp_adapt = false, c.bw = false, c.bw_scale = false, c.mu_rel = false;
    c.bw_gamma = 0.999, c.bw_rho = 0;
    if (mg != "ARM1") {  // x_scale, mu_scale (float), lp, flags (int); ARM3: then bw_gamma, bw_rho (double)
      float fs[2];
      int is[2];
      if (std::fread(fs, 4, 2, f) != 2 || std::fread(is, 4, 2, f) != 2) throw std::runtime_error("bad header 2");
      c.x_scale = fs[0], c.mu_scale = fs[1], c.lp = is[0], c.lp_adapt = (is[1] & 1) != 0, c.bw = (is[1] & 2) != 0,
      c.bw_scale = (is[1] & 4) != 0, c.mu_rel = (is[1] & 8) != 0;
    }
    if (mg == "ARM3") {
      double gr[2];
      if (std::fread(gr, 8, 2, f) != 2) throw std::runtime_error("bad header 3");
      c.bw_gamma = gr[0], c.bw_rho = gr[1];
    }
    c.N = hdr[0], c.NB = hdr[1], c.F = hdr[2], c.H = hdr[3], c.K = hdr[4], c.hop = hdr[5], c.Din = hdr[6];
    n_event_rows = hdr[7];
    c.int8 = int8;
    auto next = [&](size_t expect) {
      long long n = 0;
      if (std::fread(&n, 8, 1, f) != 1 || size_t(n) != expect) throw std::runtime_error("bad array size");
      std::vector<float> v(n);
      if (std::fread(v.data(), 4, n, f) != size_t(n)) throw std::runtime_error("truncated");
      return v;
    };
    const int N = c.N, NB = c.NB, F = c.F, H = c.H, K3 = 3 * c.K, R = n_event_rows;
    auto mat = [&](BlockMat& m, int rows, int cols, bool sparse) {  // rows padded to 8, cols to 4
      auto v = next(size_t(rows) * cols);
      const int rp = pad8(rows), cp = pad4(cols);
      std::vector<float> d(size_t(rp) * cp, 0.0f);
      for (int r = 0; r < rows; ++r)
        for (int k = 0; k < cols; ++k) d[size_t(r) * cp + k] = v[size_t(r) * cols + k];
      std::vector<uint8_t> mask;
      if (sparse) {
        mask.assign(size_t(rp / 8) * (cp / 4), 0);
        for (int r = 0; r < rp; ++r)
          for (int k = 0; k < cp; ++k)
            if (d[size_t(r) * cp + k] != 0.0f) mask[size_t(r / 8) * (cp / 4) + k / 4] = 1;
      }
      m.from_dense(d.data(), rp, cp, sparse ? mask.data() : nullptr);
    };
    auto vecp = [&](std::vector<float>& out, size_t n, size_t pad) { out = next(n); out.resize(pad, 0.0f); };
    A.n = N, B.n = NB, Fr.n = F;
    mat(A.Wh, 3 * N, N, true), vecp(A.bh, 3 * N, 3 * N);
    mat(B.Wh, 3 * NB, NB, false), vecp(B.bh, 3 * NB, 3 * NB);
    mat(Fr.Wh, 3 * F, F, false), vecp(Fr.bh, 3 * F, 3 * F);
    mat(WxA, 3 * N, 4, false), mat(WcA, 3 * N, F, false), vecp(bcA, 3 * N, 3 * N), evA = next(size_t(R) * 3 * N);
    mat(WiB, 3 * NB, N, false), mat(WcB, 3 * NB, F, false), vecp(bcB, 3 * NB, 3 * NB), evB = next(size_t(R) * 3 * NB);
    mat(WiF, 3 * F, c.Din, false), vecp(biF, 3 * F, 3 * F);
    mat(W1L, H, NB, false), vecp(b1L, H, H), mat(W2L, K3, H, false), vecp(b2L, K3, pad8(K3));
    mat(W1R, H, NB + 4, false), vecp(b1R, H, H), mat(W2R, K3, H, false), vecp(b2R, K3, pad8(K3));
    if (c.lp) {
      const int P = c.lp;
      lpL = next(P), lpR = next(P);
      lpRL = next(1)[0];
      if (c.lp_adapt) {
        mat(WlpL, P, NB, false), vecp(blpL, P, pad8(P + 1));
        mat(WlpR, P + 1, NB, false), vecp(blpR, P + 1, pad8(P + 1));
      }
    }
    std::fclose(f);
    c.density = double(A.Wh.blocks()) / (double(3 * N / 8) * (N / 4));
    reset();
  }
};

}  // namespace ar

// Kernels of the per-sample likelihood model (docs/likelihood.md, E0a): block-sparse matrix-vector products in fp32
// (AVX2 + FMA) and int8 (AVX2 maddubs/madd, no AVX-VNNI or AVX-512: the target is a typical 2020-25 laptop core), and
// the rational tanh / sigmoid approximations. Plain C++ fallbacks are the reference for the checks.
#pragma once
#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace ar {

// A rows x cols matrix (rows % 8 == 0, cols % 4 == 0) stored as 8x4 blocks; per group of 8 rows, the list of the
// column blocks present. Dense = every block present.
struct BlockMat {
  int rows = 0, cols = 0;
  std::vector<int> group_start;  // [rows / 8 + 1]: offsets into col
  std::vector<int> col;          // first column of each block
  std::vector<float> w;          // fp32: per block [4 cols][8 rows]
  std::vector<int8_t> q;         // int8: per block [8 rows][4 cols]
  std::vector<float> scale;      // int8: per row, w = q * scale
  std::vector<int> qsum;         // int8: per row, sum of q (removes the activation offset)

  size_t blocks() const { return col.size(); }
  size_t bytes_fp32() const { return w.size() * 4 + col.size() * 4; }
  size_t bytes_int8() const { return q.size() + col.size() * 4 + scale.size() * 8; }

  // dense [rows][cols] row-major -> blocks; mask_density < 1 keeps the strongest blocks (by L2 norm) per row group
  void from_dense(const float* dense, int r, int c, const uint8_t* block_mask = nullptr) {
    rows = r, cols = c;
    group_start.assign(rows / 8 + 1, 0);
    col.clear(), w.clear();
    for (int g = 0; g < rows / 8; ++g) {
      for (int cb = 0; cb < cols / 4; ++cb) {
        if (block_mask && !block_mask[size_t(g) * (cols / 4) + cb]) continue;
        col.push_back(cb * 4);
        for (int k = 0; k < 4; ++k)
          for (int i = 0; i < 8; ++i) w.push_back(dense[size_t(g * 8 + i) * cols + cb * 4 + k]);
      }
      group_start[g + 1] = int(col.size());
    }
    quantize();
  }

  // int8 copy: per-row scale; adjacent pairs limited so that maddubs (u8 0..254 x s8, summed in pairs into s16)
  // cannot saturate: 254 (|q0| + |q1|) <= 32767 -> |q0| + |q1| <= 129. Training enforces the same limit on the
  // weights (docs/likelihood.md); here the scale is chosen so that it holds.
  void quantize() {
    std::vector<float> rmax(rows, 1e-12f);
    const int G = rows / 8;
    for (int g = 0; g < G; ++g)
      for (int b = group_start[g]; b < group_start[g + 1]; ++b)
        for (int k = 0; k < 4; k += 2)
          for (int i = 0; i < 8; ++i) {
            const float a = std::fabs(w[size_t(b) * 32 + k * 8 + i]) + std::fabs(w[size_t(b) * 32 + (k + 1) * 8 + i]);
            rmax[g * 8 + i] = std::max(rmax[g * 8 + i], a);
          }
    scale.resize(rows), qsum.assign(rows, 0);
    for (int i = 0; i < rows; ++i) scale[i] = rmax[i] / 129.0f;
    q.resize(w.size());
    for (int g = 0; g < G; ++g)
      for (int b = group_start[g]; b < group_start[g + 1]; ++b)
        for (int i = 0; i < 8; ++i)
          for (int k = 0; k < 4; ++k) {
            const int r = g * 8 + i;
            int v = int(std::lround(w[size_t(b) * 32 + k * 8 + i] / scale[r]));
            v = std::max(-128, std::min(127, v));
            q[size_t(b) * 32 + i * 4 + k] = int8_t(v);
          }
    // enforce the pair limit after rounding
    for (size_t b = 0; b < blocks(); ++b)
      for (int i = 0; i < 8; ++i)
        for (int k = 0; k < 4; k += 2) {
          int8_t* p = &q[b * 32 + i * 4 + k];
          while (std::abs(p[0]) + std::abs(p[1]) > 129) {
            if (std::abs(p[0]) > std::abs(p[1])) p[0] -= (p[0] > 0) - (p[0] < 0);
            else p[1] -= (p[1] > 0) - (p[1] < 0);
          }
        }
    for (int g = 0; g < G; ++g)
      for (int b = group_start[g]; b < group_start[g + 1]; ++b)
        for (int i = 0; i < 8; ++i)
          for (int k = 0; k < 4; ++k) qsum[g * 8 + i] += q[size_t(b) * 32 + i * 4 + k];
  }
};

// y[rows] += W x  (fp32)
inline void gemv_fp32(const BlockMat& m, const float* x, float* y) {
  const int G = m.rows / 8;
  const float* w = m.w.data();
  const int* col = m.col.data();
  for (int g = 0; g < G; ++g) {
    __m256 acc0 = _mm256_loadu_ps(y + g * 8), acc1 = _mm256_setzero_ps();
    const int b1 = m.group_start[g + 1];
    for (int b = m.group_start[g]; b < b1; ++b) {
      const float* xb = x + col[b];
      const float* wb = w + size_t(b) * 32;
      acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wb), _mm256_broadcast_ss(xb), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wb + 8), _mm256_broadcast_ss(xb + 1), acc1);
      acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wb + 16), _mm256_broadcast_ss(xb + 2), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wb + 24), _mm256_broadcast_ss(xb + 3), acc1);
    }
    _mm256_storeu_ps(y + g * 8, _mm256_add_ps(acc0, acc1));
  }
}

// activations in [-1, 1] -> u8 = 127 + round(127 x)  (n % 4 == 0 not required)
inline void quantize_act(const float* x, uint8_t* xq, int n) {
  int i = 0;
  const __m256 lo = _mm256_set1_ps(-1.0f), hi = _mm256_set1_ps(1.0f), k = _mm256_set1_ps(127.0f);
  for (; i + 8 <= n; i += 8) {  // round to nearest (cvtps: ties to even, as lround only differs on exact .5)
    const __m256 v = _mm256_min_ps(hi, _mm256_max_ps(lo, _mm256_loadu_ps(x + i)));
    const __m256i q = _mm256_cvtps_epi32(_mm256_fmadd_ps(v, k, k));
    const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
    _mm_storel_epi64((__m128i*)(xq + i), _mm_packus_epi16(p16, p16));
  }
  for (; i < n; ++i) {
    float v = std::max(-1.0f, std::min(1.0f, x[i]));
    xq[i] = uint8_t(127 + int(std::lround(127.0f * v)));
  }
}

// y[rows] += W x with x given quantized (xq = 127 + round(127 x)):  sum_k q x_k ~ (sum q xq - 127 qsum) / 127
inline void gemv_int8(const BlockMat& m, const uint8_t* xq, float* y) {
  const int G = m.rows / 8;
  const int8_t* q = m.q.data();
  const int* col = m.col.data();
  const __m256i ones = _mm256_set1_epi16(1);
  for (int g = 0; g < G; ++g) {
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    const int b0 = m.group_start[g], b1 = m.group_start[g + 1];
    int b = b0;
    for (; b + 1 < b1; b += 2) {
      int xa, xb;
      std::memcpy(&xa, xq + col[b], 4);
      std::memcpy(&xb, xq + col[b + 1], 4);
      const __m256i wa = _mm256_loadu_si256((const __m256i*)(q + size_t(b) * 32));
      const __m256i wb = _mm256_loadu_si256((const __m256i*)(q + size_t(b + 1) * 32));
      acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(xa), wa), ones));
      acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(xb), wb), ones));
    }
    if (b < b1) {
      int xa;
      std::memcpy(&xa, xq + col[b], 4);
      const __m256i wa = _mm256_loadu_si256((const __m256i*)(q + size_t(b) * 32));
      acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(xa), wa), ones));
    }
    const __m256i acc = _mm256_sub_epi32(_mm256_add_epi32(acc0, acc1),
                                         _mm256_mullo_epi32(_mm256_loadu_si256((const __m256i*)(m.qsum.data() + g * 8)),
                                                            _mm256_set1_epi32(127)));
    const __m256 s = _mm256_mul_ps(_mm256_loadu_ps(m.scale.data() + g * 8), _mm256_set1_ps(1.0f / 127.0f));
    _mm256_storeu_ps(y + g * 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), s, _mm256_loadu_ps(y + g * 8)));
  }
}

// reference products (plain C++), for the checks
inline void gemv_ref_fp32(const BlockMat& m, const float* x, float* y) {
  for (int g = 0; g < m.rows / 8; ++g)
    for (int b = m.group_start[g]; b < m.group_start[g + 1]; ++b)
      for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 8; ++i) y[g * 8 + i] += m.w[size_t(b) * 32 + k * 8 + i] * x[m.col[b] + k];
}
inline void gemv_ref_int8(const BlockMat& m, const uint8_t* xq, float* y) {
  for (int g = 0; g < m.rows / 8; ++g) {
    for (int i = 0; i < 8; ++i) {
      long long s = 0;
      for (int b = m.group_start[g]; b < m.group_start[g + 1]; ++b)
        for (int k = 0; k < 4; ++k) s += int(m.q[size_t(b) * 32 + i * 4 + k]) * int(xq[m.col[b] + k]);
      const int r = g * 8 + i;
      y[r] += float(s - 127LL * m.qsum[r]) * m.scale[r] / 127.0f;
    }
  }
}

// rational tanh (max error ~2e-4 on the whole line), clamped; sigmoid(x) = 0.5 + 0.5 tanh(x / 2)
inline __m256 tanh8(__m256 x) {
  const __m256 N0 = _mm256_set1_ps(952.52801514f), N1 = _mm256_set1_ps(96.39235687f), N2 = _mm256_set1_ps(0.60863042f);
  const __m256 D0 = _mm256_set1_ps(952.72399902f), D1 = _mm256_set1_ps(413.36801147f), D2 = _mm256_set1_ps(11.88600922f);
  const __m256 x2 = _mm256_mul_ps(x, x);
  const __m256 num = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(N2, x2, N1), x2, N0), x);
  const __m256 den = _mm256_fmadd_ps(_mm256_fmadd_ps(D2, x2, D1), x2, D0);
  // 1 / den by the reciprocal estimate plus one Newton step (rel. error ~1e-7; a divide is slow on small cores)
  __m256 r = _mm256_rcp_ps(den);
  r = _mm256_mul_ps(r, _mm256_fnmadd_ps(den, r, _mm256_set1_ps(2.0f)));
  const __m256 y = _mm256_mul_ps(num, r);
  return _mm256_max_ps(_mm256_set1_ps(-1.0f), _mm256_min_ps(_mm256_set1_ps(1.0f), y));
}
inline __m256 sigmoid8(__m256 x) {
  const __m256 h = _mm256_set1_ps(0.5f);
  return _mm256_fmadd_ps(tanh8(_mm256_mul_ps(x, h)), h, h);
}
inline float tanh1(float x) {
  const float x2 = x * x;
  const float y = ((0.60863042f * x2 + 96.39235687f) * x2 + 952.52801514f) * x /
                  ((11.88600922f * x2 + 413.36801147f) * x2 + 952.72399902f);
  return std::max(-1.0f, std::min(1.0f, y));
}
inline float sigmoid1(float x) { return 0.5f + 0.5f * tanh1(0.5f * x); }

// random block mask with the given density per row group (density 1 -> all blocks)
inline std::vector<uint8_t> random_block_mask(int rows, int cols, double density, std::mt19937& rng) {
  const int G = rows / 8, CB = cols / 4;
  std::vector<uint8_t> mask(size_t(G) * CB, 0);
  const int keep = std::max(1, int(std::lround(density * CB)));
  std::vector<int> idx(CB);
  for (int g = 0; g < G; ++g) {
    for (int c = 0; c < CB; ++c) idx[c] = c;
    std::shuffle(idx.begin(), idx.end(), rng);
    for (int c = 0; c < keep; ++c) mask[size_t(g) * CB + idx[c]] = 1;
  }
  return mask;
}

}  // namespace ar

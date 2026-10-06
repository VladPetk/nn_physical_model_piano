#include "Convolver.h"

#include <algorithm>
#include <cmath>

namespace pn {

Fft::Fft(int n) : n_(n), rev_(n), tw_(n / 2) {
  int bits = 0;
  while ((1 << bits) < n) ++bits;
  for (int i = 0; i < n; ++i) {
    int r = 0;
    for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
    rev_[i] = r;
  }
  for (int i = 0; i < n / 2; ++i) tw_[i] = std::polar(1.0f, float(-2 * M_PI * i / n));
}

void Fft::run(std::complex<float>* x, bool inv) const {
  for (int i = 0; i < n_; ++i)
    if (i < rev_[i]) std::swap(x[i], x[rev_[i]]);
  for (int len = 2; len <= n_; len <<= 1) {
    const int half = len / 2, step = n_ / len;
    for (int i = 0; i < n_; i += len)
      for (int j = 0; j < half; ++j) {
        std::complex<float> w = tw_[j * step];
        if (inv) w = std::conj(w);
        const std::complex<float> a = x[i + j], b = x[i + j + half] * w;
        x[i + j] = a + b;
        x[i + j + half] = a - b;
      }
  }
}

void Convolver::init(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b, int B) {
  B_ = B;
  fft_ = Fft(2 * B);
  nin_ = int(a.size());
  size_t L = 0;
  for (auto& h : a) L = std::max(L, h.size());
  for (auto& h : b) L = std::max(L, h.size());
  P_ = std::max(1, int((L + B - 1) / B));
  Xr_.assign(nin_, std::vector<float>(size_t(P_) * (B + 1)));
  Xi_.assign(nin_, std::vector<float>(size_t(P_) * (B + 1)));
  Yr_.assign(B + 1, 0.0f);
  Yi_.assign(B + 1, 0.0f);
  hist_.assign(nin_, std::vector<float>(2 * B, 0.0f));
  tail_.assign(B, 0.0f);
  buf_.resize(2 * B);
  acc_.resize(2 * B);
  auto spectra = [&](const std::vector<std::vector<float>>& irs, std::vector<std::vector<float>>& first,
                     std::vector<std::vector<float>>& Rr, std::vector<std::vector<float>>& Ri) {
    first.assign(nin_, std::vector<float>(B, 0.0f));
    Rr.assign(nin_, std::vector<float>(size_t(P_) * (B + 1), 0.0f));
    Ri.assign(nin_, std::vector<float>(size_t(P_) * (B + 1), 0.0f));
    for (int i = 0; i < nin_; ++i) {
      std::vector<float> h(irs[i]);
      h.resize(size_t(P_) * B, 0.0f);
      std::copy(h.begin(), h.begin() + B, first[i].begin());
      for (int p = 1; p < P_; ++p) {  // partition 0 is the direct FIR
        std::fill(buf_.begin(), buf_.end(), std::complex<float>(0, 0));
        for (int j = 0; j < B; ++j) buf_[j] = h[size_t(p) * B + j];
        fft_.forward(buf_.data());
        for (int k = 0; k <= B; ++k) {
          Rr[i][size_t(p) * (B + 1) + k] = buf_[k].real();
          Ri[i][size_t(p) * (B + 1) + k] = buf_[k].imag();
        }
      }
    }
  };
  spectra(a, a0_, Ar_, Ai_);
  spectra(b, b0_, Br_, Bi_);
  irs_ = a0_;
  Hr_ = Ar_;
  Hi_ = Ai_;
  gain_ = -1.0f;
  set_gain(1.0f);
  reset();
}

void Convolver::set_gain(float gain) {
  if (gain == gain_) return;
  gain_ = gain;
  for (int i = 0; i < nin_; ++i) {
    for (int j = 0; j < B_; ++j) irs_[i][j] = a0_[i][j] + gain * b0_[i][j];
    const size_t n = Hr_[i].size();
    float* __restrict hr = Hr_[i].data();
    float* __restrict hi = Hi_[i].data();
    const float *ar = Ar_[i].data(), *ai = Ai_[i].data(), *br = Br_[i].data(), *bi = Bi_[i].data();
    for (size_t k = 0; k < n; ++k) {
      hr[k] = ar[k] + gain * br[k];
      hi[k] = ai[k] + gain * bi[k];
    }
  }
}

void Convolver::reset() {
  for (auto& x : Xr_) std::fill(x.begin(), x.end(), 0.0f);
  for (auto& x : Xi_) std::fill(x.begin(), x.end(), 0.0f);
  std::fill(acc_.begin(), acc_.end(), std::complex<float>(0, 0));
  for (auto& h : hist_) std::fill(h.begin(), h.end(), 0.0f);
  std::fill(tail_.begin(), tail_.end(), 0.0f);
  pos_ = 0;
  fdl_pos_ = 0;
}

float Convolver::process(const float* in) {
  // the newest sample goes to hist_[B + pos_]; hist_[0..B) holds the previous block
  float y = tail_[pos_];
  for (int i = 0; i < nin_; ++i) {
    std::vector<float>& h = hist_[i];
    h[B_ + pos_] = in[i];
    const float* ir = irs_[i].data();
    // direct partition: sum_j ir[j] x[n - j], x[n - j] at h[B + pos - j]
    const float* xh = h.data() + B_ + pos_;
    float s = 0;
    for (int j = 0; j < B_; ++j) s += ir[j] * xh[-j];
    y += s;
  }
  if (++pos_ == B_) {
    block();
    pos_ = 0;
  }
  return y;
}

void Convolver::block() {
  // the block just completed enters the frequency-domain delay line; the tail for the next block is
  // sum_{p >= 1} X_{j + 1 - p} H_p, i.e. the newest block meets partition 1
  fdl_pos_ = (fdl_pos_ + P_ - 1) % P_;  // slot of the newest block
  for (int i = 0; i < nin_; ++i) {
    std::vector<float>& h = hist_[i];
    for (int j = 0; j < B_; ++j) buf_[j] = h[B_ + j];
    for (int j = B_; j < 2 * B_; ++j) buf_[j] = 0.0f;
    fft_.forward(buf_.data());
    for (int k = 0; k <= B_; ++k) {
      Xr_[i][size_t(fdl_pos_) * (B_ + 1) + k] = buf_[k].real();
      Xi_[i][size_t(fdl_pos_) * (B_ + 1) + k] = buf_[k].imag();
    }
    std::copy(h.begin() + B_, h.end(), h.begin());  // this block becomes the previous one
  }
  // the overlap of the previous block's products into this one is kept in acc_ (second half)
  std::fill(Yr_.begin(), Yr_.end(), 0.0f);
  std::fill(Yi_.begin(), Yi_.end(), 0.0f);
  float* __restrict yr = Yr_.data();
  float* __restrict yi = Yi_.data();
  const int K = B_ + 1;
  for (int i = 0; i < nin_; ++i)
    for (int p = 1; p < P_; ++p) {
      const size_t xo = size_t((fdl_pos_ + p - 1) % P_) * K, ho = size_t(p) * K;
      const float* __restrict xr = Xr_[i].data() + xo;
      const float* __restrict xi = Xi_[i].data() + xo;
      const float* __restrict hr = Hr_[i].data() + ho;
      const float* __restrict hi = Hi_[i].data() + ho;
      for (int k = 0; k < K; ++k) {
        yr[k] += xr[k] * hr[k] - xi[k] * hi[k];
        yi[k] += xr[k] * hi[k] + xi[k] * hr[k];
      }
    }
  for (int k = 0; k <= B_; ++k) buf_[k] = std::complex<float>(yr[k], yi[k]);
  for (int k = B_ + 1; k < 2 * B_; ++k) buf_[k] = std::complex<float>(yr[2 * B_ - k], -yi[2 * B_ - k]);
  fft_.inverse(buf_.data());
  const float scale = 1.0f / (2 * B_);
  // linear convolution of a B block with a B partition spans 2B: first half now, second half next block
  for (int j = 0; j < B_; ++j) tail_[j] = buf_[j].real() * scale + acc_[j].real();
  for (int j = 0; j < B_; ++j) acc_[j] = buf_[B_ + j].real() * scale;
}

}  // namespace pn

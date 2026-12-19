// A short polyphase windowed-sinc resampler for the engine's output (model rate -> host rate): low latency (taps / 2
// input samples), cutoff just under the model's Nyquist frequency. Streaming: push input, pull what is ready.
#pragma once
#include <cmath>
#include <vector>

namespace pn {

class Resampler {
public:
  void init(double in_rate, double out_rate, int taps = 64, int phases = 512, double beta = 8.0) {
    step_ = in_rate / out_rate;
    N_ = taps;
    Ph_ = phases;
    // cutoff (cycles per input sample): 0.47 of the input rate, or under the output's Nyquist when downsampling
    const double fc = std::min(0.47, 0.47 / step_);
    table_.assign(size_t(Ph_ + 1) * N_, 0.0f);
    auto bessel0 = [](double x) {
      double s = 1, t = 1;
      for (int k = 1; k < 30; ++k) {
        t *= (x / (2 * k)) * (x / (2 * k));
        s += t;
      }
      return s;
    };
    const double norm = bessel0(beta);
    for (int p = 0; p <= Ph_; ++p) {
      const double frac = double(p) / Ph_;  // output position re the newest-but-N/2 input
      double sum = 0;
      for (int k = 0; k < N_; ++k) {
        const double t = (k - (N_ / 2 - 1)) - frac;  // distance (input samples) from the output position
        const double x = 2 * fc * t;
        const double sinc = std::abs(x) < 1e-12 ? 1.0 : std::sin(M_PI * x) / (M_PI * x);
        const double r = t / (N_ / 2.0);
        const double w = std::abs(r) <= 1 ? bessel0(beta * std::sqrt(1 - r * r)) / norm : 0.0;
        table_[size_t(p) * N_ + k] = float(2 * fc * sinc * w);
        sum += 2 * fc * sinc * w;
      }
      for (int k = 0; k < N_; ++k) table_[size_t(p) * N_ + k] /= float(sum);  // unit gain at DC for every phase
    }
    hist_.assign(N_, 0.0f);
    buf_.clear();
    pos_ = 0.0;
  }
  // latency in input samples
  double latency() const { return N_ / 2.0; }
  // push n input samples; append the output samples now computable to out
  void process(const float* in, int n, std::vector<float>& out) {
    buf_.insert(buf_.end(), in, in + n);
    // output at input position pos_ (relative to buf_[0]) needs inputs up to floor(pos_) + N/2
    while (true) {
      const int i0 = int(std::floor(pos_));
      if (i0 + N_ / 2 >= int(buf_.size())) break;
      const double frac = pos_ - i0;
      const double fp = frac * Ph_;
      const int p = int(fp);
      const float w = float(fp - p);
      const float* a = table_.data() + size_t(p) * N_;
      const float* b = a + N_;
      float y = 0;
      // taps cover inputs i0 - (N/2 - 1) .. i0 + N/2
      for (int k = 0; k < N_; ++k) {
        const int idx = i0 - (N_ / 2 - 1) + k;
        const float x = idx >= 0 ? buf_[idx] : hist_[N_ + idx];
        y += (a[k] + w * (b[k] - a[k])) * x;
      }
      out.push_back(y);
      pos_ += step_;
    }
    // drop the inputs no longer needed (keep N in the history)
    const int drop = std::max(0, int(std::floor(pos_)) - N_);
    if (drop > 0) {
      for (int k = 0; k < N_; ++k) {
        const int idx = drop - N_ + k;
        hist_[k] = idx >= 0 ? buf_[idx] : hist_[N_ + idx];
      }
      buf_.erase(buf_.begin(), buf_.begin() + drop);
      pos_ -= drop;
    }
  }

private:
  double step_ = 0.5, pos_ = 0;
  int N_ = 64, Ph_ = 512;
  std::vector<float> table_, hist_, buf_;
};

}  // namespace pn

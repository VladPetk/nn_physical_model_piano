// Zero-latency partitioned convolution: the first partition as a direct FIR, the rest as uniformly partitioned FFT
// convolution (one block behind, so its output is ready in time). Several inputs, each with its own impulse response,
// summed into one output.
#pragma once
#include <complex>
#include <vector>

namespace pn {

class Fft {
public:
  explicit Fft(int n = 256);
  void forward(std::complex<float>* x) const { run(x, false); }
  void inverse(std::complex<float>* x) const { run(x, true); }  // unscaled
  int size() const { return n_; }

private:
  void run(std::complex<float>* x, bool inv) const;
  int n_;
  std::vector<int> rev_;
  std::vector<std::complex<float>> tw_;
};

class Convolver {
public:
  // input i's impulse response is a[i] + gain * b[i] (the room: the direct sound and the hall); B the partition
  // (block) size, a power of two
  void init(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b, int B = 128);
  // change the gain of the b part without clearing the state (one pass over the stored partitions)
  void set_gain(float gain);
  void reset();
  // one sample per input -> one output sample
  float process(const float* in);
  int inputs() const { return nin_; }

private:
  void block();
  int B_ = 128, P_ = 0, nin_ = 0, pos_ = 0, fdl_pos_ = 0;
  Fft fft_{256};
  std::vector<std::vector<float>> irs_;                     // the first partition of the responses in use
  std::vector<std::vector<float>> a0_, b0_;                 // the first partition of a and b
  std::vector<std::vector<float>> Hr_, Hi_;  // [input][partition * (B + 1)] partitions 1.. (real, imaginary parts)
  std::vector<std::vector<float>> Ar_, Ai_, Br_, Bi_;       // the same for a and b
  float gain_ = -1.0f;
  std::vector<std::vector<float>> Xr_, Xi_;  // [input][P slots * (B + 1)] input spectra
  std::vector<std::vector<float>> hist_;                     // [input][2B] last 2B input samples (direct FIR, FFT)
  std::vector<float> tail_;                                  // output of the partitions >= 1 for the current block
  std::vector<std::complex<float>> buf_, acc_;
  std::vector<float> Yr_, Yi_;
};

}  // namespace pn

// The causal corrector (scripts/error_correct.py: the past-only predictor ``Net`` and ``GraphicEQ``): from the MIDI
// alone, per 20 ms frame, the predicted error recording - render in 21 bands (dB), applied by a cascade of RBJ
// peaking filters whose gains are solved so that the band powers land on the prediction, updated every 5 ms from the
// predictions read one frame late. No look-ahead.
#pragma once
#include <array>
#include <deque>
#include <vector>

#include "Bundle.h"

namespace pn {

class Corrector {
public:
  Corrector(const Bundle& b, double sr);
  void reset();  // the net warmed up on silence (as inside a piece, where it always has 2.5 s of history)
  // events (engine seconds); the corrector keeps its own MIDI view (error_predict.context)
  void note_on(double t, int key, int velocity);
  void note_off(double t, int key);
  void controller(double t, int cc, int value);
  // audio at the model rate, in place; the gains change every ``sub`` samples
  void process(float* left, float* right, int n, double amount);
  // the predictor alone, for the checks: one frame of features [ch] -> predicted dB [bands] (mean added)
  void step(const float* features, float* db);
  int channels() const { return ch_; }
  int bands() const { return nbands_; }
  int hop() const { return hop_; }
  std::vector<std::vector<float>>* log_db = nullptr;  // the checks: each frame's prediction (dB, before the clamp)

private:
  struct Layer {
    int cin, cout, k, dil;
    std::vector<float> w, bias;  // w [cout][cin][k]
    std::vector<float> hist;     // [(k - 1) * dil + 1][cin] ring of inputs
    int pos = 0;
  };
  void layer_step(Layer& L, const float* x, float* y, bool gelu);
  void features(long long j, float* x);
  void frame_gains(long long j);
  std::vector<double> band_db(const std::vector<double>& g) const;
  void sos(const double* g_db, double* coef) const;  // [bands][5]: b0 b1 b2 a1 a2

  double sr_;
  int hop_, ch_ = 178, nbands_ = 21, width_ = 256, sub_ = 120;
  std::vector<Layer> a_, b_;
  Layer a_out_, b_out_;
  std::vector<float> mean_;
  // GraphicEQ
  std::vector<double> fc_, q_, binv_, f_;
  std::vector<int> band_of_;
  std::deque<std::vector<double>> gains_;  // filter gains (dB) of frames gbase_, gbase_ + 1, ...
  long long gbase_ = 0;
  double state_[2][32][2] = {};
  long long t_ = 0;     // samples done
  long long next_frame_ = 0;
  double amount_used_ = 1.0;
  // MIDI view
  struct NoteRec { double on, off; int key, vel; bool counted; };
  std::vector<NoteRec> notes_;
  std::vector<std::pair<double, double>> sus_, soft_;  // (t, value 0..127) events
  std::vector<double> ups_;                            // sustain releases (>= 64 -> < 64)
};

}  // namespace pn

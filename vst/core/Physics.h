// Per-strike physics: PianoPhysics.modes / _coupled and the forward's post-processing (ring-up, pruning, the image per
// microphone) for one strike, from the per-key tables of the bundle. Checked against the model by
// vst/check/check_strike.py + check_strike.exe.
#pragma once
#include <array>
#include <atomic>
#include <memory>
#include <complex>
#include <vector>

#include "Bundle.h"
#include "Voicing.h"

namespace pn {

using cd = std::complex<double>;
constexpr int NB = 6;  // buses per oscillator: vertical (mic L, R), in-plane (L, R), longitudinal odd, even
constexpr int N_KEYS = 88;
constexpr int N_STRIKE_DIMS = 6;  // level_db, log_fc, knock_db, log_decay, decay_tilt, onset_ms
constexpr int LM_MODES = 4;
constexpr int KNOCK_RES = 4;

struct StrikeInput {
  int key = 39;
  double u = 0.5;      // velocity / 127
  double soft = 0.0;   // una corda pedal at the strike, 0..1
  double lift = 0.0;   // the dampers' lift by the sustain pedal at the strike, 0..1
  double var[N_STRIKE_DIMS] = {0, 0, 0, 0, 0, 0};  // the strike's variation (values, not draws)
  double even[3] = {0, 0, 0};
  std::vector<double> partial_decay;  // [P] or empty
  // the engine's knobs (zero: the model as trained)
  double knob_log_fc = 0.0;     // + brighter (shorter contact)
  double knob_log_decay = 0.0;  // + faster decay
  double knob_decay_tilt = 0.0;
};

struct Oscillator {
  double freq, alpha, adamp;
  std::array<cd, NB> coef;  // the bus signal is Re(coef * E exp(i 2 pi f (tau - tc / 2)))
};

struct StrikeModes {
  std::vector<Oscillator> osc;   // the strings' modes that survive pruning, partial-major
  std::vector<int> osc_partial;  // each one's partial (0-based)
  std::vector<Oscillator> kres;  // the knock's resonances
  double tc = 0, restrike = 0, impulse = 0, glide_e = 0, glide_beta = 0;
  double long_scale = 0, lm_alpha = 0;
  double lm_f[LM_MODES] = {0}, lm_gain[LM_MODES] = {0};
  double gain_db = 0, speed = 0;  // the note level (dB) and hammer speed (m/s)
  double thresh = 0;              // log amplitude under which a mode is not rendered (activity test)
};

class Physics {
public:
  explicit Physics(const Bundle& b);
  StrikeModes strike(const StrikeInput& in) const;
  // the full set before pruning, in the layout of the check: [P * S] oscillators, partial-major (zero where pruned)
  void strike_full(const StrikeInput& in, StrikeModes& out, std::vector<Oscillator>& full) const;
  double hammer_speed(double u) const;
  // the normal-mode tables in use (as exported, or voiced); swapped atomically, read once per strike
  void set_core(std::shared_ptr<const CoreTables> c) { std::atomic_store(&core_, std::move(c)); }
  std::shared_ptr<const CoreTables> core() const { return std::atomic_load(&core_); }
  int P = 96, S = 6, ch = 2;
  double prune_db = 50.0;  // a mode under its partial's strongest by this much (energy) is not rendered
  double sr = 24000;
  const Bundle& b;

private:
  std::shared_ptr<const CoreTables> core_;
  double inter(const char* name, int key, double x, int col) const;
  void inter_partials(const char* name, int key, double x, std::vector<double>& out) const;
};

double interp_knots(const double* table, int n, double pos);

}  // namespace pn

// The coupled strings' normal modes per key and partial (coupled.CoupledStrings.modes + normal_modes), projected onto
// each string's blow: the tables the per-strike physics reads. From the bundle as exported, or recomputed live for
// the voicing knobs (unison detuning and the bridge coupling scaled), on a background thread.
#pragma once
#include <complex>
#include <memory>
#include <vector>

#include "Bundle.h"

namespace pn {

struct CoreTables {
  int P = 96, S = 6;
  double detune = 1.0, coupling = 1.0, inharm = 1.0;
  // per key and partial: the partials' frequencies and what is read at them
  std::vector<double> fn, alpha_after0, bridgeG, log_shape0, radfac, ring;  // [88][P]
  std::vector<double> mode_freq, mode_lam_im;              // [88][P][S]
  std::vector<std::complex<double>> AVj, AHj;              // [88][P][3][S]
};

std::shared_ptr<const CoreTables> core_from_bundle(const Bundle& b);
// detune scales every string's pitch offset in the unison; coupling scales the bridge's effect on one string (its
// loss and frequency shift, and the prompt sound's bridge loss with it)
// inharm scales every key's inharmonicity B: the partials move, and every table read at them is evaluated anew
// (bridge conductance, admittance with the board's modes, colouration, ring-up, the decay law); force: recompute even
// at (1, 1, 1) (the check of the port)
std::shared_ptr<const CoreTables> core_voiced(const Bundle& b, double detune, double coupling, double inharm = 1.0,
                                              bool force = false);

}  // namespace pn

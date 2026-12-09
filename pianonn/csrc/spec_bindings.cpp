#include <torch/extension.h>
#include "spec_kernels.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("synth", &spec_synth, "closed-form spectra of the partials' columns");
  m.def("gather", &spec_gather, "bins x filter, folded to the cells' rate");
  m.def("accum_d", &spec_accum_d, "as accum, the level's derivative in the strike's time (z and dz / dt)");
  m.def("lift", &spec_lift, "per strike: the late grids joined onto the cells");
  m.def("swap_loss", &spec_swap_loss, "per strike: the loss with its own level swapped for another");
  m.def("fisher", &spec_fisher, "per strike: the loss's slope and Fisher information in its time");
  m.def("accum", &spec_accum, "|z|^2 summed over a strike's columns, added into the grid");
  m.def("pulses", &spec_pulses, "the far pairs' pulses added into the grid");
  m.def("weight", &spec_weight, "adjoint of accum: z times d loss / d level, in place");
  m.def("scatter", &spec_scatter, "adjoint of gather");
  m.def("synth_adj", &spec_synth_adj, "adjoint of synth: per mode, and per column set its level's and its time's derivative");
  m.def("pulses_adj", &spec_pulses_adj, "adjoint of pulses: per weight, and per strike its time's");
  m.def("edges_adj", &spec_edges_adj, "adjoint of edges: per amplitude, and per strike its time's");
  m.def("edges", &spec_edges, "the 0 Hz ringing added into the grid");
}

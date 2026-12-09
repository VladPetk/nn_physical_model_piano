#pragma once
#include <torch/extension.h>
using torch::Tensor;

void spec_synth(Tensor X, Tensor blocks, Tensor e_int, Tensor e_xoff, Tensor e_fcen, Tensor modes_a, Tensor modes_w, Tensor damp, Tensor L,
                Tensor ev_on, Tensor ev_er, Tensor ev_g, Tensor H, int64_t n, double sr, double whalf);
void spec_gather(Tensor Z, Tensor X, Tensor xstart, Tensor S, Tensor flt, int64_t L, double df, double der);
void spec_accum_d(Tensor acc, Tensor z, Tensor zd, Tensor rowptr, Tensor rscale, Tensor seg_int, Tensor seg_base, Tensor str_int, int64_t L, int64_t hop,
                  double fac, int64_t mode, double sr, double te0, double te1, int64_t pre_c);
// per strike: levels in rows of W numbers (stride); the late grids added into the cells, then the loss of swapping a strike's level
void spec_lift(Tensor acc, Tensor late, int64_t ns, int64_t W, int64_t k_late, bool clamp);
void spec_swap_loss(Tensor out, Tensor cur, Tensor fresh, Tensor E, Tensor A, Tensor wk, int64_t W);
void spec_fisher(Tensor g, Tensor h, Tensor D, Tensor G, Tensor Q, int64_t W);
void spec_accum(Tensor acc, Tensor z, Tensor rowptr, Tensor rscale, Tensor seg_int, Tensor seg_base, Tensor str_int, int64_t L, int64_t hop,
                double fac, int64_t mode, double sr, double te0, double te1, int64_t pre_c);
void spec_pulses(Tensor acc, Tensor tab, Tensor t0, Tensor on, Tensor reg, Tensor wa, Tensor we, Tensor wl, Tensor base, int64_t nc, int64_t h, int64_t q,
                 int64_t reach, int64_t keep, int64_t ncell, double sr, double te0, double te1, int64_t stride, bool der);
void spec_edges(Tensor acc, Tensor flt, Tensor fbase, Tensor amp, Tensor times, Tensor lim, Tensor reg, Tensor h0, Tensor tab, double l0, double dl, int64_t stride, bool der);

// the adjoints: G = d loss / d level per cell of the flat grid
void spec_weight(Tensor z, Tensor G, Tensor rowseg, Tensor rscale, Tensor seg_int, Tensor seg_base, Tensor str_int, int64_t hop, double fac, int64_t mode,
                 double sr, double te0, double te1, int64_t pre_c);
void spec_scatter(Tensor Xb, Tensor Y, Tensor xstart, Tensor S, Tensor flt, double df);
void spec_synth_adj(Tensor g_mode, Tensor g_ent, Tensor X, Tensor Xb, Tensor blocks, Tensor e_int, Tensor e_xoff, Tensor e_fcen, Tensor modes_a, Tensor modes_w,
                    Tensor damp, Tensor L, Tensor ev_on, Tensor ev_er, Tensor ev_g, Tensor m_on, Tensor H, int64_t n, double sr, double whalf);
void spec_pulses_adj(Tensor g_w, Tensor g_t, Tensor G, Tensor tab, Tensor t0, Tensor on, Tensor reg, Tensor wa, Tensor we, Tensor wl, Tensor base, int64_t nc, int64_t h,
                     int64_t q, int64_t reach, int64_t keep, int64_t ncell, double sr, double te0, double te1);
void spec_edges_adj(Tensor g_amp, Tensor g_t, Tensor G, Tensor flt, Tensor fbase, Tensor amp, Tensor times, Tensor lim, Tensor reg, Tensor h0, Tensor tab, double l0, double dl);

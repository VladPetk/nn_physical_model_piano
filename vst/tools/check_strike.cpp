// Recompute the strikes of vst/check/check_strike.py in C++ and compare with the model's (docs/vst.md).
//   check_strike.exe vst/bundle/piano.bin scratch/vst/strikes.bin
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "Physics.h"

using namespace pn;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: check_strike bundle.bin strikes.bin\n");
    return 2;
  }
  Bundle model, ref;
  model.load(argv[1]);
  ref.load(argv[2]);
  Physics ph(model);
  // --voiced detune coupling: the tables recomputed (Voicing.cpp) instead of the exported ones; the modes may come in
  // another order, so the check compares each partial's summed signal at a few times (order-free)
  bool voiced = false;
  // --voiced detune coupling [inharm] [--force] [--no-prune]
  if (argc >= 6 && std::string(argv[3]) == "--voiced") {
    double inharm = 1.0;
    bool force = false;
    for (int a = 6; a < argc; ++a) {
      const std::string s = argv[a];
      if (s == "--no-prune") ph.prune_db = 1000.0;
      else if (s == "--force") force = true;
      else inharm = std::atof(argv[a]);
    }
    ph.set_core(core_voiced(model, std::atof(argv[4]), std::atof(argv[5]), inharm, force));
    voiced = true;
  }
  const int N = ref.get("ki").dim(0), P = ph.P, S = ph.S;
  const Array &coef = ref.get("coef"), &freq = ref.get("freq"), &alpha = ref.get("alpha"), &adamp = ref.get("adamp");
  const Array& kcoef = ref.get("kcoef");
  double worst_signal = 0;
  double worst_coef = 0, worst_freq = 0, worst_alpha = 0, worst_adamp = 0, worst_scalar = 0, worst_k = 0;
  int worst_coef_i = -1, pruned_mismatch = 0;
  for (int i = 0; i < N; ++i) {
    StrikeInput in;
    in.key = int(ref.get("ki")[i]);
    in.u = ref.get("u")[i];
    in.soft = ref.get("soft")[i];
    in.lift = ref.get("lift")[i];
    for (int d = 0; d < N_STRIKE_DIMS; ++d) in.var[d] = ref.get("var")[size_t(i) * N_STRIKE_DIMS + d];
    for (int j = 0; j < 3; ++j) in.even[j] = ref.get("var_even")[size_t(i) * 3 + j];
    in.partial_decay.assign(ref.get("var_partial_decay").ptr(size_t(i) * P), ref.get("var_partial_decay").ptr(size_t(i + 1) * P));
    StrikeModes m;
    std::vector<Oscillator> full;
    ph.strike_full(in, m, full);
    {  // order-free: per partial and bus, sum_m coef_m exp((i 2 pi f_m - alpha_m) t)
      const double ts[4] = {0.0, 0.002, 0.01, 0.03};  // short: the reference rounds frequencies to float32
      std::vector<cd> mine(size_t(P) * NB * 4), theirs(size_t(P) * NB * 4);
      for (size_t q = 0; q < size_t(P) * S; ++q) {
        const size_t p = q / S, r = size_t(i) * P * S + q;
        for (int ti = 0; ti < 4; ++ti) {
          const cd em = std::exp(cd(-full[q].alpha * ts[ti], 2 * M_PI * full[q].freq * ts[ti]));
          const cd er = std::exp(cd(-alpha[r] * ts[ti], 2 * M_PI * freq[r] * ts[ti]));
          for (int bb = 0; bb < NB; ++bb) {
            const size_t o = (r * NB + bb) * 2;
            mine[(p * NB + bb) * 4 + ti] += full[q].coef[bb] * em;
            theirs[(p * NB + bb) * 4 + ti] += cd(coef[o + 1], -coef[o]) * er;
          }
        }
      }
      double big = 0, err = 0;
      for (size_t z = 0; z < mine.size(); ++z) {
        big = std::max(big, std::abs(theirs[z]));
        err = std::max(err, std::abs(mine[z] - theirs[z]));
      }
      worst_signal = std::max(worst_signal, err / big);
    }
    // the oscillators' bus coefficients, relative to the strike's largest
    double cmax = 0;
    for (size_t q = 0; q < size_t(P) * S; ++q)
      for (int bb = 0; bb < NB; ++bb)
        for (int sc = 0; sc < 2; ++sc) cmax = std::max(cmax, std::abs(coef[((size_t(i) * P * S + q) * NB + bb) * 2 + sc]));
    for (size_t q = 0; q < size_t(P) * S; ++q) {
      const Oscillator& o = full[q];
      bool ref_zero = true, my_zero = true;
      for (int bb = 0; bb < NB; ++bb) {
        const size_t r = ((size_t(i) * P * S + q) * NB + bb) * 2;
        const double s_ref = coef[r], c_ref = coef[r + 1];
        const double s_my = -o.coef[bb].imag(), c_my = o.coef[bb].real();
        ref_zero &= (s_ref == 0 && c_ref == 0);
        my_zero &= (s_my == 0 && c_my == 0);
        const double e = std::max(std::abs(s_ref - s_my), std::abs(c_ref - c_my)) / cmax;
        if (e > worst_coef) { worst_coef = e; worst_coef_i = i; }
        if (e > 0.01 && getenv("PN_DEBUG")) std::printf("  i %d q %zu bus %d ref (%g, %g) mine (%g, %g)\n", i, q, bb, s_ref, c_ref, s_my, c_my);
      }
      if (ref_zero != my_zero) ++pruned_mismatch;
      const size_t r = size_t(i) * P * S + q;
      if (std::abs(freq[r]) > 0) worst_freq = std::max(worst_freq, std::abs(freq[r] - o.freq) / freq[r]);
      if (!ref_zero) worst_alpha = std::max(worst_alpha, std::abs(alpha[r] - o.alpha) / std::max(1e-6, std::abs(alpha[r])));
      if (!ref_zero && adamp[r] > 0) worst_adamp = std::max(worst_adamp, std::abs(adamp[r] - o.adamp) / adamp[r]);
    }
    for (int r = 0; r < KNOCK_RES; ++r)
      for (int bb = 0; bb < NB; ++bb) {
        const size_t o = ((size_t(i) * KNOCK_RES + r) * NB + bb) * 2;
        const double kmax = m.impulse;
        worst_k = std::max(worst_k, std::abs(kcoef[o] + m.kres[r].coef[bb].imag()) / kmax);
        worst_k = std::max(worst_k, std::abs(kcoef[o + 1] - m.kres[r].coef[bb].real()) / kmax);
      }
    auto rel = [](double a, double b) { return std::abs(a - b) / std::max(1e-12, std::abs(b)); };
    double sc = 0;
    sc = std::max(sc, rel(m.tc, ref.get("tc")[i]));
    sc = std::max(sc, rel(m.restrike, ref.get("restrike")[i]));
    sc = std::max(sc, rel(m.impulse, ref.get("impulse")[i]));
    sc = std::max(sc, rel(m.glide_e, ref.get("glide_e")[i]) * (std::abs(ref.get("glide_e")[i]) > 1e-12));
    sc = std::max(sc, rel(m.glide_beta, ref.get("glide_beta")[i]));
    sc = std::max(sc, rel(m.long_scale, ref.get("long_scale")[i]));
    sc = std::max(sc, rel(m.lm_alpha, ref.get("lm_alpha")[i]));
    for (int j = 0; j < LM_MODES; ++j) {
      sc = std::max(sc, rel(m.lm_f[j], ref.get("lm_f")[size_t(i) * LM_MODES + j]));
      sc = std::max(sc, rel(m.lm_gain[j], ref.get("lm_gain")[size_t(i) * LM_MODES + j]));
    }
    if (sc > 1e-4) std::printf("strike %d key %d: scalars off by %.2e (tc %.6g / %.6g)\n", i, in.key, sc, m.tc, ref.get("tc")[i]);
    worst_scalar = std::max(worst_scalar, sc);
  }
  if (voiced) {
    std::printf("voiced: each partial's summed bus signal at 0, 2, 10, 30 ms, max error %.2e of each strike's "
                "largest partial signal\n", worst_signal);
    const bool ok2 = worst_signal < 1e-4 && worst_scalar < 1e-4;
    std::printf(ok2 ? "PASS\n" : "FAIL\n");
    return ok2 ? 0 : 1;
  }
  std::printf("%d strikes: bus coefficients max error %.2e of each strike's largest (strike %d); %d oscillators pruned "
              "differently\n", N, worst_coef, worst_coef_i, pruned_mismatch);
  std::printf("frequencies %.2e, decays %.2e, damper decays %.2e, knock resonances %.2e, scalars %.2e (relative)\n",
              worst_freq, worst_alpha, worst_adamp, worst_k, worst_scalar);
  const bool ok = worst_coef < 1e-4 && worst_freq < 1e-6 && worst_alpha < 1e-4 && worst_adamp < 1e-4 && worst_k < 1e-4 &&
                  worst_scalar < 1e-4 && pruned_mismatch <= N;
  {  // the cost of one strike (the engine computes it on the audio thread at the note-on)
    StrikeInput in;
    in.u = 0.7;
    const auto t0 = std::chrono::steady_clock::now();
    const int reps = 2000;
    size_t n = 0;
    for (int r = 0; r < reps; ++r) {
      in.key = r % 88;
      n += ph.strike(in).osc.size();
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    std::printf("one strike: %.0f us (%.0f oscillators on average)\n", us, double(n) / reps);
  }
  std::printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}

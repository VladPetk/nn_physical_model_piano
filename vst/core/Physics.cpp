#include "Physics.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace pn {

namespace {
constexpr double PI = 3.14159265358979323846;
constexpr double STRIKE_LEVEL_SECONDS = 0.3;

double softplus(double x) { return x > 30 ? x : std::log1p(std::exp(x)); }

double hammer_spectrum(double f, double tc, double order, double x2, double q2) {
  double x = std::log(f * tc);
  return std::exp(-0.5 * (softplus(2 * order * (x - std::log(0.59))) + softplus(2 * q2 * (x - std::log(x2)))));
}

// interactions.hat_weights: piecewise-linear weights of x over n knots from lo to hi (flat outside)
void hat(double x, int n, double lo, double hi, int& i0, double& w1) {
  double pos = std::clamp((x - lo) / (hi - lo), 0.0, 1.0) * (n - 1);
  i0 = std::min(int(std::floor(pos)), n - 2);
  w1 = pos - i0;
}
}  // namespace

double interp_knots(const double* table, int n, double pos) {
  pos = std::clamp(pos, 0.0, double(n - 1));
  int i0 = std::min(int(std::floor(pos)), n - 2);
  double w = pos - i0;
  return table[i0] * (1 - w) + table[i0 + 1] * w;
}

Physics::Physics(const Bundle& bundle) : b(bundle) {
  const Array& dims = b.get("dims");
  P = int(dims[1]);
  S = int(dims[2]);
  ch = int(dims[3]);
  sr = b.scalar("sr");
  core_ = core_from_bundle(b);
  prune_db = b.scalar("prune_db");
}

double Physics::hammer_speed(double u) const {
  const Array& k = b.get("speed_knots");
  return std::exp(interp_knots(k.ptr(), int(k.size()), 127.0 * u / 16.0));
}

double Physics::inter(const char* name, int key, double x, int col) const {
  const Array& t = b.get(std::string("inter_") + name);  // [8, 5, C]
  int KK = t.dim(0), FK = t.dim(1), C = t.dim(2);
  int ik, ix;
  double wk, wx;
  hat(key, KK, 0, 87, ik, wk);
  hat(x, FK, 0, 1, ix, wx);
  auto v = [&](int i, int j) { return t[(size_t(i) * FK + j) * C + col]; };
  return (1 - wk) * ((1 - wx) * v(ik, ix) + wx * v(ik, ix + 1)) + wk * ((1 - wx) * v(ik + 1, ix) + wx * v(ik + 1, ix + 1));
}

void Physics::inter_partials(const char* name, int key, double x, std::vector<double>& out) const {
  const Array& t = b.get(std::string("inter_") + name);
  const Array& wn = b.get("inter_wn");  // [P, 7]
  int C = t.dim(2);
  double v[16];
  for (int c = 0; c < C; ++c) v[c] = inter(name, key, x, c);
  out.assign(P, 0.0);
  for (int p = 0; p < P; ++p)
    for (int c = 0; c < C; ++c) out[p] += v[c] * wn[size_t(p) * C + c];
}

StrikeModes Physics::strike(const StrikeInput& in) const {
  StrikeModes out;
  std::vector<Oscillator> full;
  strike_full(in, out, full);
  return out;
}

void Physics::strike_full(const StrikeInput& in, StrikeModes& out, std::vector<Oscillator>& full) const {
  const int k = in.key;
  const double u = in.u, soft = in.soft;
  const std::shared_ptr<const CoreTables> core = std::atomic_load(&core_);
  const double* fn = core->fn.data() + size_t(k) * P;
  const double var_level = in.var[0], var_log_fc = in.var[1] + in.knob_log_fc, var_knock = in.var[2];
  const double var_log_decay = in.var[3] + in.knob_log_decay, var_tilt = in.var[4] + in.knob_decay_tilt;

  const double speed = hammer_speed(u);
  out.speed = speed;
  std::vector<double> dvel, dlift, spec, dampv;
  inter_partials("decay_vel", k, u, dvel);
  inter_partials("decay_lift", k, in.lift, dlift);
  inter_partials("spec_vel", k, u, spec);
  inter_partials("damp_vel", k, u, dampv);

  // decays
  std::vector<double> s_decay(P), decay_scale(P), alpha_after(P), alpha_prompt(P);
  const double* aa0 = core->alpha_after0.data() + size_t(k) * P;
  const double* bg = core->bridgeG.data() + size_t(k) * P;
  for (int p = 0; p < P; ++p) {
    s_decay[p] = var_log_decay + var_tilt * std::log2(fn[p] / 1000.0);
    decay_scale[p] = std::exp(s_decay[p] + dvel[p] + dlift[p]);
    alpha_after[p] = aa0[p] * decay_scale[p];
    alpha_prompt[p] = alpha_after[p] + core->coupling * bg[p] * decay_scale[p];
    if (!in.partial_decay.empty()) alpha_prompt[p] *= std::exp(in.partial_decay[p]);
  }

  // the hammer
  const double tc = std::exp(b.get("log_tc0")[k] - b.get("tc_q")[k] * std::log(speed / 2.8) + soft * b.scalar("soft_log_tc")
                             - var_log_fc);
  const double order = b.get("order0")[k] * std::pow(speed / 2.8, -b.get("order_vel")[k]);
  const double x2 = b.scalar("hammer_x2"), q2 = b.scalar("hammer_q2");
  const Array& vc = b.get("vel_curve");
  const double gain_db = b.get("level0")[k] + b.get("level_slope")[k] * (u - 0.6) + interp_knots(vc.ptr(), int(vc.size()), u * (vc.size() - 1))
                         + var_level;
  const double x0 = b.get("x0")[k];
  const double* parity = b.get("parity").ptr();
  const double* harm = b.get("harmonic").ptr();
  const double* n_odd = b.get("n_odd").ptr();
  const double* wl_sign = b.get("wl_sign").ptr();
  const double* ls0 = core->log_shape0.data() + size_t(k) * P;
  std::vector<double> hammer(P), log_shape(P);
  double e_var = 0, e_0 = 0;
  const double tc0 = tc * std::exp(var_log_fc);
  auto E = [](double al) { return -std::expm1(-2 * al * STRIKE_LEVEL_SECONDS) / (2 * al); };
  for (int p = 0; p < P; ++p) {
    const double n = harm[p];
    hammer[p] = hammer_spectrum(fn[p], tc, order, x2, q2);
    log_shape[p] = ls0[p] + spec[p];
    if (fn[p] < 0.48 * sr) {
      const double comb = std::sin(PI * n * x0) * parity[p], sh = std::exp(log_shape[p]);
      const double h0 = hammer_spectrum(fn[p], tc0, order, x2, q2);
      e_var += std::pow(hammer[p] * comb * sh, 2) * E(alpha_prompt[p]);
      e_0 += std::pow(h0 * comb * sh, 2) * E(alpha_prompt[p] * std::exp(-s_decay[p]));
    }
  }
  double gain = std::pow(10.0, gain_db / 20);
  if (e_var > 0) gain *= std::sqrt(e_0 / std::max(e_var, 1e-30));

  // the coupled unison: each string's blow, projected (the bundle holds the projection per string)
  double w[3];
  const double* live = b.get("live").ptr(size_t(k) * 3);
  const double* even0 = b.get("string_even").ptr(size_t(k) * 3);
  for (int j = 0; j < 3; ++j) {
    const double even = even0[j] + in.even[j] + inter("even_vel", k, u, j);
    const double miss = j == 0 ? soft * b.get("una_corda")[k] : 0.0;
    w[j] = std::exp(even) * live[j] * (1 - miss);
  }
  const std::vector<cd>& AVj = core->AVj;  // [88, P, 3, S]
  const std::vector<cd>& AHj = core->AHj;
  const double* radfac = core->radfac.data() + size_t(k) * P;
  const double* ring = core->ring.data() + size_t(k) * P;
  const double* mfreq = core->mode_freq.data() + size_t(k) * P * S;
  const double* lamim = core->mode_lam_im.data() + size_t(k) * P * S;
  const double* bgain = b.get("bus_gain").ptr(size_t(k) * 2 * ch);  // [2 buses, ch]
  const double* bdelay = b.get("bus_delay").ptr(size_t(k) * 2 * ch);
  const double damp0 = b.get("damp0")[k], dtilt = b.get("damp_tilt")[k];
  const double prune = std::pow(10.0, -prune_db / 10);

  full.assign(size_t(P) * S, Oscillator{});
  out.osc.clear();
  out.osc_partial.clear();
  double max_log_amp = -1e300;
  std::vector<double> amp(S), energy(S);
  std::vector<cd> AV(S), AH(S), Lo(S), Le(S);
  for (int p = 0; p < P; ++p) {
    const double n = harm[p];
    const double base = gain * hammer[p] * std::exp(log_shape[p]) * parity[p];
    const bool odd = n_odd[p] > 0.5;
    const double wl = n * wl_sign[p] * (fn[p] < 0.25 * sr ? 1.0 : 0.0);
    const double adamp = damp0 * std::pow(std::min(n, 6.0), dtilt) * std::exp(dampv[p]);
    double emax = 0;
    for (int s = 0; s < S; ++s) {
      cd av = 0, ah = 0;
      for (int j = 0; j < 3; ++j) {
        const size_t o = ((size_t(k) * P + p) * 3 + j) * S + s;
        av += w[j] * AVj[o];
        ah += w[j] * AHj[o];
      }
      av *= base;
      ah *= base;
      const cd disp = av * parity[p];
      Lo[s] = disp * (wl * (odd ? 1.0 : 0.0));
      Le[s] = disp * (wl * (odd ? 0.0 : 1.0));
      av *= radfac[p];
      // the ring-up divided out (amplitude and the two radiated buses)
      av *= ring[p];
      ah *= ring[p];
      AV[s] = av;
      AH[s] = ah;
      amp[s] = std::sqrt(std::norm(av) + std::norm(ah));
      const double alpha = lamim[size_t(p) * S + s] * decay_scale[p] + alpha_after[p];
      energy[s] = amp[s] * amp[s] / (2 * std::max(alpha, 1e-3));
      emax = std::max(emax, energy[s]);
    }
    for (int s = 0; s < S; ++s) {
      Oscillator& o = full[size_t(p) * S + s];
      o.freq = mfreq[size_t(p) * S + s];
      o.alpha = lamim[size_t(p) * S + s] * decay_scale[p] + alpha_after[p];
      o.adamp = adamp;
      const bool keep = energy[s] >= emax * prune;
      if (!keep) {
        o.coef.fill(cd(0, 0));
        continue;
      }
      for (int c = 0; c < ch; ++c) {
        const cd rotV = std::polar(bgain[0 * ch + c], -2 * PI * o.freq * bdelay[0 * ch + c]);
        const cd rotH = std::polar(bgain[1 * ch + c], -2 * PI * o.freq * bdelay[1 * ch + c]);
        o.coef[c] = AV[s] * rotV;
        o.coef[ch + c] = AH[s] * rotH;
      }
      o.coef[2 * ch] = Lo[s];
      o.coef[2 * ch + 1] = Le[s];
      double mag = 0;
      for (int q = 0; q < NB; ++q) mag = std::max({mag, std::abs(o.coef[q].real()), std::abs(o.coef[q].imag())});
      if (mag <= 0) continue;
      max_log_amp = std::max(max_log_amp, std::log(mag));
      out.osc.push_back(o);
      out.osc_partial.push_back(p);
    }
  }
  out.thresh = max_log_amp - b.scalar("activity_db") * std::log(10.0) / 20;

  out.tc = tc;
  out.gain_db = gain_db;
  out.restrike = b.get("restrike0")[k] * std::exp(inter("restrike_vel", k, u, 0));
  const double impulse_db = gain_db + b.get("impulse0")[k] + b.scalar("impulse_vel") * (u - 0.6) + var_knock;
  out.impulse = std::pow(10.0, impulse_db / 20);
  out.glide_e = b.get("glide0")[k] * std::pow(10.0, (gain_db - b.get("ref_db")[k]) / 10);
  out.glide_beta = 2 * alpha_prompt[0];
  out.long_scale = std::pow(10.0, b.get("long_db")[k] / 20);
  out.lm_alpha = b.get("lm_alpha")[k];
  for (int j = 0; j < LM_MODES; ++j) {
    out.lm_f[j] = b.get("lm1")[k] * (j + 1);
    out.lm_gain[j] = b.get("lm_gain")[size_t(k) * LM_MODES + j];
  }
  // the knock's resonances: on the vertical bus, A = -i amp g exp(-i 2 pi f d)
  out.kres.clear();
  for (int r = 0; r < KNOCK_RES; ++r) {
    Oscillator o{};
    o.freq = b.get("kres_f")[size_t(k) * KNOCK_RES + r];
    o.alpha = b.get("kres_alpha")[size_t(k) * KNOCK_RES + r];
    o.adamp = 0;
    const double a = out.impulse * std::pow(10.0, b.get("kres_db")[size_t(k) * KNOCK_RES + r] / 20);
    o.coef.fill(cd(0, 0));
    for (int c = 0; c < ch; ++c)
      o.coef[c] = cd(0, -a) * std::polar(bgain[c], -2 * PI * o.freq * bdelay[c]);
    out.kres.push_back(o);
  }
}

}  // namespace pn

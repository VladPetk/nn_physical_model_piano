#include "Voicing.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace pn {

namespace {
constexpr double PI = 3.14159265358979323846;
using cd = std::complex<double>;
}  // namespace

std::shared_ptr<const CoreTables> core_from_bundle(const Bundle& b) {
  auto t = std::make_shared<CoreTables>();
  const Array& dims = b.get("dims");
  t->P = int(dims[1]);
  t->S = int(dims[2]);
  t->mode_freq = b.get("mode_freq").d;
  t->mode_lam_im = b.get("mode_lam_im").d;
  t->fn = b.get("fn").d;
  t->alpha_after0 = b.get("alpha_after0").d;
  t->bridgeG = b.get("bridgeG").d;
  t->log_shape0 = b.get("log_shape0").d;
  t->radfac = b.get("radfac").d;
  t->ring = b.get("ring").d;
  for (const char* name : {"AVj", "AHj"}) {
    const Array& a = b.get(name);
    std::vector<cd>& dst = name[1] == 'V' ? t->AVj : t->AHj;
    dst.resize(a.size() / 2);
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = cd(a[2 * i], a[2 * i + 1]);
  }
  return t;
}

namespace {
// physics.interp_knots: linear in the knot position, clamped to the ends
double knots(const double* t, int n, double pos) {
  pos = std::clamp(pos, 0.0, double(n - 1));
  const int i0 = std::min(int(std::floor(pos)), n - 2);
  const double w = pos - i0;
  return t[i0] * (1 - w) + t[i0 + 1] * w;
}

// the tables read at the partials' frequencies, for new frequencies t.fn [88][P] (PianoPhysics.modes,
// bridge_conductance, coloration; CoupledStrings.admittance; Room.ring_gain)
void frequency_tables(const Bundle& b, CoreTables& t, std::vector<cd>& y) {
  const int K = 88, P = t.P;
  const Array &bk = b.get("bridge_knots"), &rk = b.get("react_knots"), &af = b.get("adm_f"), &aq = b.get("adm_q");
  const Array &ash = b.get("adm_shape"), &col = b.get("color_table"), &pg = b.get("partial_gain");
  const Array &b1 = b.get("b1"), &b3 = b.get("b3"), &bs = b.get("bridge_scale");
  const double p_exp = b.scalar("decay_p"), gamma = b.scalar("gamma");
  const int M = af.dim(0), NK = ash.dim(1), CK = col.dim(0), CF = col.dim(1);
  const bool ring_on = b.has("ring_power");
  t.alpha_after0.assign(size_t(K) * P, 0.0);
  t.bridgeG.assign(size_t(K) * P, 0.0);
  t.log_shape0.assign(size_t(K) * P, 0.0);
  t.radfac.assign(size_t(K) * P, 1.0);
  t.ring.assign(size_t(K) * P, 1.0);
  y.assign(size_t(K) * P, cd(0, 0));
  for (int k = 0; k < K; ++k)
    for (int p = 0; p < P; ++p) {
      const size_t kp = size_t(k) * P + p;
      const double f = t.fn[kp], lf = std::log2(std::max(f, 1.0) / 27.5);
      t.alpha_after0[kp] = b1[k] + b3[k] * 1e6 * std::pow(f / 1000.0, p_exp);
      const double g = std::exp(knots(bk.ptr(), int(bk.size()), lf * 6));
      t.bridgeG[kp] = bs[k] * g;
      // the admittance: the conductance curve x (1 + i reactive ratio) + the board's modes at this key
      const double beta = knots(rk.ptr(), int(rk.size()), lf);
      const cd ys = g * cd(1.0, beta);
      cd ym = ys;
      const double kpos = std::clamp(k / 4.0, 0.0, double(NK - 1));
      const int k0 = std::min(int(std::floor(kpos)), NK - 2);
      const double wk = kpos - k0;
      const double om = 2 * PI * f;
      for (int m = 0; m < M; ++m) {
        const double a = ash[size_t(m) * NK + k0] * (1 - wk) + ash[size_t(m) * NK + k0 + 1] * wk;
        const double omm = 2 * PI * af[m], damp = om * omm / aq[m];
        ym += a * cd(0, damp) / cd(omm * omm - om * om, damp);
      }
      y[kp] = ym;
      t.radfac[kp] = std::pow(std::abs(ym) / std::max(std::abs(ys), 1e-12), gamma);
      // the per-key colouration (bilinear over key and log f) + the per-partial gain
      const double cpk = std::clamp(k / 4.0, 0.0, double(CK - 1)), cpf = std::clamp(lf * 4, 0.0, double(CF - 1));
      const int ck0 = std::min(int(std::floor(cpk)), CK - 2), cf0 = std::min(int(std::floor(cpf)), CF - 2);
      const double wck = cpk - ck0, wcf = cpf - cf0;
      auto at = [&](int dk, int df) { return col[size_t(ck0 + dk) * CF + cf0 + df]; };
      const double c = (at(0, 0) * (1 - wcf) + at(0, 1) * wcf) * (1 - wck) + (at(1, 0) * (1 - wcf) + at(1, 1) * wcf) * wck;
      t.log_shape0[kp] = pg[kp] + c;
      if (ring_on) {
        const Array& rp = b.get("ring_power");
        const double x = std::clamp(f / b.scalar("ring_df"), 0.0, double(rp.size() - 2));
        const int i = int(std::floor(x));
        const double w = x - i;
        t.ring[kp] = 1.0 / std::sqrt(rp[i] * (1 - w) + rp[i + 1] * w);
      }
    }
}
}  // namespace

std::shared_ptr<const CoreTables> core_voiced(const Bundle& b, double detune, double coupling, double inharm,
                                              bool force) {
  auto t = std::make_shared<CoreTables>();
  const Array& dims = b.get("dims");
  const int K = int(dims[0]), P = int(dims[1]), S = int(dims[2]);
  const double sr = b.scalar("sr");
  t->P = P;
  t->S = S;
  t->detune = detune;
  t->coupling = coupling;
  t->inharm = inharm;
  t->mode_freq.assign(size_t(K) * P * S, 0.0);
  t->mode_lam_im.assign(size_t(K) * P * S, 0.0);
  t->AVj.assign(size_t(K) * P * 3 * S, cd(0, 0));
  t->AHj.assign(size_t(K) * P * 3 * S, cd(0, 0));
  std::vector<cd> yv;
  std::vector<double> Bk(K);
  const Array& harm0 = b.get("harmonic");
  if (inharm != 1.0 || force) {
    // the sounding fundamental stays where it was tuned: f0 = f1 / sqrt(1 + B), f_n = f0 n sqrt(1 + B n^2)
    t->fn.assign(size_t(K) * P, 0.0);
    for (int k = 0; k < K; ++k) {
      Bk[k] = b.get("core_B")[k] * inharm;
      const double f0 = b.get("f1")[k] / std::sqrt(1 + Bk[k]);
      for (int p = 0; p < P; ++p) {
        const double n = harm0[p];
        t->fn[size_t(k) * P + p] = f0 * n * std::sqrt(1 + Bk[k] * n * n);
      }
    }
    frequency_tables(b, *t, yv);
  } else {
    auto base = core_from_bundle(b);
    t->fn = base->fn;
    t->alpha_after0 = base->alpha_after0;
    t->bridgeG = base->bridgeG;
    t->log_shape0 = base->log_shape0;
    t->radfac = base->radfac;
    t->ring = base->ring;
    const Array& y0 = b.get("core_y");
    yv.resize(size_t(K) * P);
    for (size_t i = 0; i < yv.size(); ++i) yv[i] = cd(y0[2 * i], y0[2 * i + 1]);
    for (int k = 0; k < K; ++k) Bk[k] = b.get("core_B")[k];
  }
  const std::vector<double>& fn = t->fn;
  const Array& harm = b.get("harmonic");
  const Array &cents = b.get("string_cents"), &boff = b.get("string_boff"), &xs = b.get("string_x");
  for (int k = 0; k < K; ++k) {
    const int N = int(b.get("n_strings")[k]);
    const double kappa = b.get("core_kappa")[k] * coupling, B = Bk[k];
    const double hr = b.get("h_ratio")[k], xr = b.get("x_ratio")[k], dhc = b.get("dh_cents")[k];
    const double hs = b.get("h_share")[k];
    for (int p = 0; p < P; ++p) {
      const size_t kp = size_t(k) * P + p;
      if (!(fn[kp] < 0.48 * sr)) continue;
      const double f = fn[kp], n = p + 1.0, Bn2 = B * n * n;
      // Omega = diag(d^V, d^H) + zeta_V J_VV + zeta_H J_HH + zeta_X (J_VH + J_HV)
      const cd yy = yv[kp];
      const cd zv = cd(0, 1) * kappa * yy;
      const cd zh = cd(0, 1) * kappa * cd(yy.real() * hr, yy.imag());
      const cd zx = zv * xr;
      Eigen::MatrixXcd om(2 * N, 2 * N);
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
          om(i, j) = zv;
          om(N + i, N + j) = zh;
          om(i, N + j) = zx;
          om(N + i, j) = zx;
        }
      for (int i = 0; i < N; ++i) {
        const double d = 2 * PI * f * (cents[size_t(k) * 3 + i] * detune * std::log(2.0) / 1200 + Bn2 / (2 * (1 + Bn2)) * boff[size_t(k) * 3 + i]);
        const double dh = d + 2 * PI * f * (dhc * std::log(2.0) / 1200);
        om(i, i) += d;
        om(N + i, N + i) += dh;
      }
      Eigen::ComplexEigenSolver<Eigen::MatrixXcd> es(om, true);
      const Eigen::VectorXcd lam = es.eigenvalues();
      const Eigen::MatrixXcd R = es.eigenvectors();
      // l_m = r_m^T / (r_m^T r_m) (Omega is complex symmetric); s_v, s_h the modes' vertical and horizontal sums
      for (int m = 0; m < 2 * N; ++m) {
        cd rr = 0, sv = 0, sh = 0;
        for (int i = 0; i < 2 * N; ++i) rr += R(i, m) * R(i, m);
        for (int i = 0; i < N; ++i) sv += R(i, m);
        for (int i = N; i < 2 * N; ++i) sh += R(i, m);
        t->mode_freq[kp * S + m] = f + lam(m).real() / (2 * PI);
        t->mode_lam_im[kp * S + m] = lam(m).imag();
        for (int j = 0; j < N; ++j) {
          // string j's unit blow: vertical comb / N in slot j, the in-plane share in slot N + j; x(0) = -i e
          const double comb = std::sin(PI * harm[p] * xs[size_t(k) * 3 + j]) / N;
          const cd c = (R(j, m) * cd(0, -1) * comb + R(N + j, m) * cd(0, -1) * (hs * comb)) / rr;
          t->AVj[(kp * 3 + j) * S + m] = sv * c;
          t->AHj[(kp * 3 + j) * S + m] = sh * c;
        }
      }
    }
  }
  return t;
}

}  // namespace pn

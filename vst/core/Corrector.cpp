#include "Corrector.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <string>

namespace pn {

namespace {
constexpr double PI = 3.14159265358979323846;
constexpr int PAST_WARMUP = 130;  // frames of silence the net sees at reset (its causal reach is 127)
constexpr double CLAMP_DB = 12.0;
constexpr double G0 = 6.0;

float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678f)); }
}  // namespace

Corrector::Corrector(const Bundle& b, double sr) : sr_(sr) {
  hop_ = int(b.scalar("corr_hop"));
  const Array& mean = b.get("corr_mean");
  nbands_ = int(mean.size());
  mean_.assign(mean.d.begin(), mean.d.end());
  auto load = [&](const std::string& name, int dil) {
    Layer L;
    const Array& w = b.get("corr." + name + ".weight");  // [cout, cin, k]
    L.cout = w.dim(0);
    L.cin = w.dim(1);
    L.k = w.dim(2);
    L.dil = dil;
    L.w.resize(w.size());  // stored [k][cin][cout]: each input channel adds a contiguous row to the outputs
    for (int o = 0; o < L.cout; ++o)
      for (int c = 0; c < L.cin; ++c)
        for (int t = 0; t < L.k; ++t) L.w[(size_t(t) * L.cin + c) * L.cout + o] = float(w[(size_t(o) * L.cin + c) * L.k + t]);
    const Array& bias = b.get("corr." + name + ".bias");
    L.bias.assign(bias.d.begin(), bias.d.end());
    L.hist.assign(size_t((L.k - 1) * L.dil + 1) * L.cin, 0.0f);
    return L;
  };
  // branch a: 4 dilated convolutions (1, 2, 4, 8) + a 1x1 to the bands; branch b: 6 convolutions (dilation 2^i) + 1x1
  const int dil_a[4] = {1, 2, 4, 8};
  for (int i = 0; i < 4; ++i) a_.push_back(load("a." + std::to_string(2 * i), dil_a[i]));
  a_out_ = load("a.8", 1);
  for (int i = 0; i < 6; ++i) b_.push_back(load("convs." + std::to_string(i), 1 << i));
  b_out_ = load("b_out", 1);
  ch_ = a_[0].cin;
  width_ = a_[0].cout;
  fc_.assign(b.get("geq_fc").d.begin(), b.get("geq_fc").d.end());
  q_.assign(b.get("geq_q").d.begin(), b.get("geq_q").d.end());
  binv_.assign(b.get("geq_binv").d.begin(), b.get("geq_binv").d.end());
  f_.assign(b.get("geq_f").d.begin(), b.get("geq_f").d.end());
  for (double v : b.get("geq_band_of").d) band_of_.push_back(int(v));
  reset();
}

void Corrector::reset() {
  for (auto* v : {&a_, &b_})
    for (auto& L : *v) {
      std::fill(L.hist.begin(), L.hist.end(), 0.0f);
      L.pos = 0;
    }
  // as inside a piece, the net has seen 2.5 s before the first frame: silence, no pedals
  std::vector<float> x(ch_, 0.0f), db(nbands_);
  for (int i = 0; i < PAST_WARMUP; ++i) step(x.data(), db.data());
  gains_.clear();
  gbase_ = 0;
  std::memset(state_, 0, sizeof(state_));
  t_ = 0;
  next_frame_ = 0;
  notes_.clear();
  sus_.clear();
  soft_.clear();
  ups_.clear();
}

void Corrector::layer_step(Layer& L, const float* x, float* y, bool gelu_out) {
  // ring of the last (k - 1) dil + 1 inputs; output = sum_t w[:, :, t] x[n - (k - 1 - t) dil]
  const int span = (L.k - 1) * L.dil + 1;
  std::memcpy(L.hist.data() + size_t(L.pos) * L.cin, x, L.cin * sizeof(float));
  thread_local std::vector<float> acc;
  acc.assign(L.bias.begin(), L.bias.end());
  float* __restrict a = acc.data();
  const int cout = L.cout;
  for (int t = 0; t < L.k; ++t) {
    const int back = (L.k - 1 - t) * L.dil;
    const int idx = (L.pos - back + span) % span;
    const float* xi = L.hist.data() + size_t(idx) * L.cin;
    const float* wt = L.w.data() + size_t(t) * L.cin * cout;
    for (int c = 0; c < L.cin; ++c) {
      const float v = xi[c];
      if (v == 0.0f) continue;  // the rolls are mostly zero
      const float* __restrict w = wt + size_t(c) * cout;
      for (int o = 0; o < cout; ++o) a[o] += w[o] * v;
    }
  }
  for (int o = 0; o < cout; ++o) y[o] = gelu_out ? gelu(a[o]) : a[o];
  L.pos = (L.pos + 1) % span;
}

void Corrector::step(const float* features, float* db) {
  std::vector<float> h(features, features + ch_), t(width_);
  for (auto& L : a_) {
    t.resize(L.cout);
    layer_step(L, h.data(), t.data(), true);
    h = t;
  }
  std::vector<float> ya(nbands_);
  layer_step(a_out_, h.data(), ya.data(), false);
  std::vector<float> hb(features, features + ch_);
  for (auto& L : b_) {
    t.resize(L.cout);
    layer_step(L, hb.data(), t.data(), true);
    hb = t;
  }
  std::vector<float> yb(nbands_);
  layer_step(b_out_, hb.data(), yb.data(), false);
  for (int i = 0; i < nbands_; ++i) db[i] = ya[i] + yb[i] + mean_[i];
}

// --------------------------------------------------------------------------------------------- the MIDI view
void Corrector::note_on(double t, int key, int velocity) {
  if (key < 0 || key >= 88) return;
  notes_.push_back({t, std::numeric_limits<double>::infinity(), key, velocity, false});
}

void Corrector::note_off(double t, int key) {
  for (auto it = notes_.rbegin(); it != notes_.rend(); ++it)
    if (it->key == key && it->off == std::numeric_limits<double>::infinity() && it->on <= t) {
      it->off = t;
      return;
    }
}

void Corrector::controller(double t, int cc, int value) {
  if (cc == 64) {
    if (!sus_.empty() && sus_.back().second >= 64 && value < 64) ups_.push_back(t);
    sus_.push_back({t, double(value)});
  } else if (cc == 67) {
    soft_.push_back({t, double(value)});
  }
}

void Corrector::features(long long j, float* x) {
  // error_predict.context at frame j (time j hop / sr): the onset roll (velocity at the onset's nearest frame), the
  // sounding roll (key held, or released under the sustain pedal down since), sustain and soft (step-hold)
  const double hop_s = hop_ / sr_, t = j * hop_s;
  std::fill(x, x + ch_, 0.0f);
  auto value_at = [](const std::vector<std::pair<double, double>>& ev, double tt) {
    double v = 0;
    for (auto& e : ev)
      if (e.first <= tt) v = e.second;
      else break;
    return v;
  };
  for (auto& n : notes_) {
    long long jn = (long long)std::llround(n.on / hop_s);
    if (jn < j && !n.counted && n.on > t - 8.0) jn = j;  // too late for its own frame: the next one (live only)
    if (jn == j) {
      x[n.key] = std::max(x[n.key], n.vel / 127.0f);
      n.counted = true;
    }
    if (t < n.on) continue;
    double end = n.off;
    if (n.off < std::numeric_limits<double>::infinity()) {
      const bool ped_down = value_at(sus_, n.off) >= 64;
      if (ped_down) {
        end = n.off + 8.0;
        for (double u : ups_)
          if (u > n.off) {
            end = u;
            break;
          }
      }
    }
    end = std::min(end, n.on + 8.0);
    if (t < end) x[88 + n.key] = std::max(x[88 + n.key], n.vel / 127.0f);
  }
  x[176] = float(value_at(sus_, t) / 127.0);
  x[177] = float(value_at(soft_, t) / 127.0);
  // forget what can no longer sound, and the pedals' history before it (keeping the last value before the cut)
  notes_.erase(std::remove_if(notes_.begin(), notes_.end(), [&](const NoteRec& n) { return n.on < t - 9.0 && n.counted; }),
               notes_.end());
  for (auto* ev : {&sus_, &soft_}) {
    size_t cut = 0;
    while (cut + 1 < ev->size() && (*ev)[cut + 1].first < t - 10.0) ++cut;
    if (cut > 0) ev->erase(ev->begin(), ev->begin() + cut);
  }
  while (!ups_.empty() && ups_.front() < t - 10.0) ups_.erase(ups_.begin());
}

// ------------------------------------------------------------------------------------------------ GraphicEQ
void Corrector::sos(const double* g_db, double* coef) const {
  for (int i = 0; i < nbands_; ++i) {
    const double A = std::pow(10.0, g_db[i] / 40), w0 = 2 * PI * fc_[i] / sr_;
    const double al = std::sin(w0) / (2 * q_[i]), c = std::cos(w0);
    const double a0 = 1 + al / A;
    coef[5 * i + 0] = (1 + al * A) / a0;
    coef[5 * i + 1] = -2 * c / a0;
    coef[5 * i + 2] = (1 - al * A) / a0;
    coef[5 * i + 3] = -2 * c / a0;
    coef[5 * i + 4] = (1 - al / A) / a0;
  }
}

std::vector<double> Corrector::band_db(const std::vector<double>& g) const {
  // |H|^2 of each section at each frequency in real arithmetic (z^-1 = c - i s, z^-2 = c2 - i s2)
  std::vector<double> coef(size_t(nbands_) * 5), acc(nbands_, 0.0);
  std::vector<int> cnt(nbands_, 0);
  sos(g.data(), coef.data());
  for (size_t m = 0; m < f_.size(); ++m) {
    const double w = 2 * PI * f_[m] / sr_, c1 = std::cos(w), s1 = std::sin(w), c2 = std::cos(2 * w), s2 = std::sin(2 * w);
    double p = 1;
    for (int i = 0; i < nbands_; ++i) {
      const double* c = coef.data() + 5 * i;
      const double nr = c[0] + c[1] * c1 + c[2] * c2, ni = -(c[1] * s1 + c[2] * s2);
      const double dr = 1 + c[3] * c1 + c[4] * c2, di = -(c[3] * s1 + c[4] * s2);
      p *= (nr * nr + ni * ni) / (dr * dr + di * di);
    }
    acc[band_of_[m]] += p;
    cnt[band_of_[m]]++;
  }
  for (int i = 0; i < nbands_; ++i) acc[i] = 10 * std::log10(acc[i] / cnt[i]);
  return acc;
}

void Corrector::frame_gains(long long j) {
  std::vector<float> x(ch_), db(nbands_);
  features(j, x.data());
  step(x.data(), db.data());
  if (log_db) log_db->push_back(db);
  std::vector<double> t(nbands_), g(nbands_, 0.0);
  for (int i = 0; i < nbands_; ++i) t[i] = std::clamp(double(db[i]), -CLAMP_DB, CLAMP_DB) * amount_used_;
  for (int r = 0; r < nbands_; ++r)
    for (int c = 0; c < nbands_; ++c) g[r] += binv_[size_t(r) * nbands_ + c] * t[c];
  const std::vector<double> got = band_db(g);
  std::vector<double> err(nbands_);
  for (int i = 0; i < nbands_; ++i) err[i] = t[i] - got[i];
  for (int r = 0; r < nbands_; ++r)
    for (int c = 0; c < nbands_; ++c) g[r] += binv_[size_t(r) * nbands_ + c] * err[c];
  gains_.push_back(g);
}

void Corrector::process(float* left, float* right, int n, double amount) {
  amount_used_ = amount;
  // the gains are interpolated every sub samples between the predictions read one frame late (GraphicEQ.apply)
  for (int s = 0; s < n;) {
    const long long abs_s = t_ + s;
    const int len = std::min(n - s, int(sub_ - abs_s % sub_));
    const double jf = std::max(double(abs_s) / hop_ - 1.0, 0.0);
    const long long j0 = (long long)std::floor(jf), j1 = j0 + 1;
    while (next_frame_ <= j1) frame_gains(next_frame_++);
    if (left == nullptr) {
      s += len;
      continue;
    }
    const std::vector<double>&g0 = gains_[j0 - gbase_], &g1 = gains_[j1 - gbase_];
    std::vector<double> gs(nbands_);
    for (int i = 0; i < nbands_; ++i) gs[i] = g0[i] + (jf - j0) * (g1[i] - g0[i]);
    std::vector<double> coef(size_t(nbands_) * 5);
    sos(gs.data(), coef.data());
    float* io[2] = {left, right};
    for (int c = 0; c < 2; ++c)
      for (int i = s; i < s + len; ++i) {
        double x = io[c][i];
        for (int q = 0; q < nbands_; ++q) {  // direct form II transposed (scipy.signal.sosfilt)
          const double* k = coef.data() + 5 * q;
          double* z = state_[c][q];
          const double y = k[0] * x + z[0];
          z[0] = k[1] * x - k[3] * y + z[1];
          z[1] = k[2] * x - k[4] * y;
          x = y;
        }
        io[c][i] = float(x);
      }
    s += len;
  }
  t_ += n;
  // keep only the gains still needed
  const long long keep_from = std::max(0LL, (long long)std::floor(double(t_) / hop_ - 1.0) - 1);
  while (gbase_ < keep_from && gains_.size() > 2) {
    gains_.pop_front();
    ++gbase_;
  }
}

}  // namespace pn

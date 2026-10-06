#include "Engine.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>

namespace pn {

namespace {
constexpr double PI = 3.14159265358979323846;
constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double RESTRIKE_RAMP = 0.002;  // oscbank.RESTRIKE_RAMP
constexpr double EVENT_WINDOW = 1.0;     // NoiseBank.EVENT_WINDOW
constexpr int MAX_RESTRIKES = 8;         // NeuralPhysicalPiano.next_strikes R
constexpr double MAX_EARLY = 0.03;       // s: no strike sounds earlier than this before its note-on (jitter, thump)

double key_bottom_delay(double v) {  // synth._key_bottom_delay
  const double vs[4] = {1.0, 2.8, 5.5, 9.0}, ds[4] = {0.012, 0.0005, -0.0025, -0.005};
  v = std::clamp(v, vs[0], vs[3]);
  int i = 1;
  while (i < 3 && vs[i] < v) ++i;
  const double w = (v - vs[i - 1]) / (vs[i] - vs[i - 1]);
  return ds[i - 1] + w * (ds[i] - ds[i - 1]);
}
}  // namespace

void Taps::clear() {
  for (auto& v : strings) v.clear();
  symp.clear();
  impulse[0].clear();
  impulse[1].clear();
  noise.clear();
}

// ---------------------------------------------------------------------------------------------------------------- notes
struct Engine::Note {
  int key = 0;
  double raw_onset = 0, onset = 0;           // s: the MIDI onset (dampers, pedals) and the sound's (jittered)
  double offset = INF, release = INF;        // s: note-off and the dampers' contact (offset + damper delay)
  long long on_f = 0;                        // first frame the key holds its damper up
  double u = 0.5;
  StrikeModes m;
  // oscillators (structure of arrays): the strings' first, then the knock's resonances
  int n_str = 0;
  std::vector<double> freq;
  std::vector<float> alpha, adamp, loga;
  std::vector<float> cr[NB], ci[NB];
  std::vector<float> zr, zi, rr, ri;
  std::vector<int> live;  // indices of the oscillators still rendered
  bool sound_dead = false;
  double c_onset = 0;
  bool c_onset_set = false;
  std::vector<double> rs_delay;  // s from this note's onset to later strikes of its key
  double gv[2] = {0, 0}, gh[2] = {0, 0};  // the image's gains (longitudinal force, knock impulse)
  // longitudinal path
  double hp_x = 0, hp_y = 0;
  std::complex<double> lm[LM_MODES];
  std::complex<double> lm_a[LM_MODES];
  double lm_norm = 0;
  // noise events
  long long ev_on = 0, ev_thump = 0;
  std::vector<float> lvl_knock, lvl_thump, lvl_prec;
  double knot_w[3] = {0, 0, 0};
  bool release_weight_set = false;
  double w_off = 0;
  double level = 1e300;  // the loudest live mode's log amplitude at the last frame (the voice cap's measure)
  std::vector<float> raw, mono;  // this frame's buses [NB][H] and mono bridge signal [H] (rendered in parallel)
};

Engine::Engine(const Bundle& b, int hop) : b_(b), phys_(b), rng_(1) {
  sr_ = b.scalar("sr");
  H_ = hop > 0 ? hop : int(b.scalar("hop"));
  P_ = phys_.P;
  S_ = phys_.S;
  ch_ = phys_.ch;
  latch_store_.assign(N_KEYS, 0.0);
  latch_.assign(N_KEYS, 0.0);
  C_.assign(N_KEYS, 0.0);
  eng_.assign(N_KEYS, 0.0);
  doff_.assign(N_KEYS, 0.0);
  // noise loops
  const Array& L = b.get("noise_loops");
  nb_ = L.dim(0);
  loop_len_ = L.dim(1);
  loops_.assign(L.d.begin(), L.d.end());
  power_.assign(size_t(nb_) * H_, 0.0f);
  const char* kn[3] = {"kern_knock", "kern_thump", "kern_precursor"};
  for (int i = 0; i < 3; ++i) {
    const Array& K = b.get(kn[i]);
    kern_[i].R = K.dim(0);
    kern_[i].kb = K.dim(1);
    kern_[i].Lk = K.dim(2);
    kern_[i].k.assign(K.d.begin(), K.d.end());
  }
  pedal_kappa_ = std::exp(-2.0 * H_ / sr_ / b.scalar("pedal_tau"));
  for (int c = 0; c < 2; ++c) {
    const Array& fl = b.get("floor_loop");
    floor_[c].assign(fl.ptr(size_t(c) * fl.dim(1)), fl.ptr(size_t(c + 1) * fl.dim(1)));
  }
  if (b.has("corr_mean")) corr_ = std::make_unique<Corrector>(b, sr_);
  v_share_ = b.scalar("v_share");
  apply_settings();
  reset();
}

int Engine::active_oscillators() const {
  int n = 0;
  for (auto& nt : notes_)
    if (!nt->sound_dead) n += int(nt->live.size());
  return n;
}

double Engine::pedal_lift(double sus) const {
  const Array& p = b_.get("pedal");
  return 1.0 / (1.0 + std::exp(-(sus - p[0]) / p[1]));
}

double Engine::pedal_damping(double lift) const {
  return std::pow(std::max(1 - lift, 1e-6), b_.get("pedal")[2]);
}

// ---------------------------------------------------------------------------------------------------- sympathetic
struct Engine::Symp {
  int K = 0, S = 0, D = 4, T = 128;
  std::vector<double> freq, alpha, adamp, gin, h;
  std::vector<int> keys;
  std::vector<std::complex<double>> z;      // [K * S]
  std::vector<float> bridge_hist;           // full-rate history of the bridge signal (T - 1 + frame)
  std::vector<std::vector<float>> own_hist;  // per key
  std::vector<int> own_quiet;               // samples since the key's own signal was last non-zero
  std::vector<double> u_hist;               // decimated outputs (for the interpolation)
  long long n_full = 0;                     // full-rate samples seen
  std::vector<float> bh;                    // scratch: [bridge history | this frame]
  std::vector<double> u, uh, drive;         // scratch
};

Engine::~Engine() {
  if (voice_thread_.joinable()) voice_thread_.join();
}

void Engine::request_voicing() {
  const double d = settings.detune, c = settings.coupling, ih = settings.inharm;
  if (voice_busy_.load()) return;  // asked again when this one is done
  if (std::abs(d - voice_done_[0]) < 1e-4 && std::abs(c - voice_done_[1]) < 1e-4 && std::abs(ih - voice_done_[2]) < 1e-4)
    return;
  if (voice_thread_.joinable()) voice_thread_.join();
  voice_busy_ = true;
  voice_thread_ = std::thread([this, d, c, ih] {
    const bool as_trained = std::abs(d - 1) < 1e-9 && std::abs(c - 1) < 1e-9 && std::abs(ih - 1) < 1e-9;
    phys_.set_core(as_trained ? core_from_bundle(b_) : core_voiced(b_, d, c, ih));
    voice_done_[0] = d;
    voice_done_[1] = c;
    voice_done_[2] = ih;
    voice_busy_ = false;
  });
}

void Engine::reset() {
  queue_.clear();
  notes_.clear();
  frame_ = 0;
  t_out_ = 0;
  fifo_[0].clear();
  fifo_[1].clear();
  fifo_pos_ = 0;
  for (int i = 0; i < 2; ++i) sus_[i] = soft_[i] = sost_[i] = 0;
  sus_val_ = soft_val_ = sost_val_ = 0;
  sost_on_prev_ = false;
  std::fill(latch_store_.begin(), latch_store_.end(), 0.0);
  std::fill(latch_.begin(), latch_.end(), 0.0);
  std::fill(C_.begin(), C_.end(), 0.0);
  lift_ = lift_next_ = pedal_lift(0);
  pdamp_ = pdamp_next_ = pedal_damping(lift_);
  pedal_env_ = 0;
  loop_pos_ = 0;
  floor_pos_ = 0;
  rng_.seed(seed);
  // sympathetic strings
  symp_ = std::make_unique<Symp>();
  Symp& sy = *symp_;
  const Array& f = b_.get("symp_freq");
  sy.K = f.dim(0);
  sy.S = f.dim(1);
  sy.D = int(b_.scalar("symp_D"));
  const Array& h = b_.get("symp_lowpass");
  sy.T = int(h.size());
  sy.h.assign(h.d.begin(), h.d.end());
  sy.freq.assign(f.d.begin(), f.d.end());
  sy.alpha.assign(b_.get("symp_alpha").d.begin(), b_.get("symp_alpha").d.end());
  sy.adamp.assign(b_.get("symp_alpha_damp").d.begin(), b_.get("symp_alpha_damp").d.end());
  sy.gin.assign(b_.get("symp_gin").d.begin(), b_.get("symp_gin").d.end());
  for (double k : b_.get("symp_keys").d) sy.keys.push_back(int(k));
  sy.z.assign(size_t(sy.K) * sy.S, 0.0);
  sy.bridge_hist.assign(sy.T - 1, 0.0f);
  sy.own_hist.assign(sy.K, std::vector<float>(sy.T - 1, 0.0f));
  sy.own_quiet.assign(sy.K, 1 << 30);
  sy.u_hist.assign(sy.T / sy.D + 1, 0.0);
  for (auto& c : conv_) c.reset();
  if (corr_) corr_->reset();
}

void Engine::apply_settings() {
  // the room per microphone: each bus's direct sound + the hall x its level (the partitions are mixed, the state kept)
  if (conv_[0].inputs() == 0) {
    const Array& ir = b_.get("ir");          // [2 buses, ch, L]
    const Array& dir = b_.get("ir_direct");  // [2, ch, Lb]
    const int L = ir.dim(2), Lb = dir.dim(2);
    for (int c = 0; c < 2; ++c) {
      std::vector<std::vector<float>> direct(2, std::vector<float>(L, 0.0f)), hall(2, std::vector<float>(L, 0.0f));
      for (int bus = 0; bus < 2; ++bus) {
        const double* full = ir.ptr((size_t(bus) * ch_ + c) * L);
        const double* d = dir.ptr((size_t(bus) * ch_ + c) * Lb);
        for (int i = 0; i < L; ++i) {
          const double dv = i < Lb ? d[i] : 0.0;
          direct[bus][i] = float(dv);
          hall[bus][i] = float(full[i] - dv);
        }
      }
      conv_[c].init(direct, hall, 128);
    }
  }
  for (auto& c : conv_) c.set_gain(float(settings.hall));
}

// ---------------------------------------------------------------------------------------------------------- events
void Engine::insert_event(const Event& e) {  // events mostly arrive in order: insert from the back, stable for ties
  auto it = queue_.end();
  while (it != queue_.begin() && std::prev(it)->t > e.t) --it;
  queue_.insert(it, e);
}

void Engine::note_on(double t, int pitch, int velocity) {
  if (velocity <= 0) return note_off(t, pitch);
  Event e{t, 0, pitch, velocity};
  const int key = pitch - int(b_.scalar("lowest_midi"));
  if (key >= 0 && key < N_KEYS) {
    // the per-strike variation (NeuralPhysicalPiano.strike_offsets), its spread scaled by the knob, drawn now so that
    // the note can start before its frame when its sound comes early
    const double clip = b_.scalar("strike_clip"), v = settings.variation;
    std::normal_distribution<double> N01;
    auto draw = [&](double sd) { return v > 0 && sd > 0 ? std::clamp(N01(rng_), -clip, clip) * sd * v : 0.0; };
    const Array& sd = b_.get("strike_sd");
    for (int d = 0; d < N_STRIKE_DIMS; ++d) e.var[d] = draw(sd[size_t(d) * N_KEYS + key]);
    for (int j = 0; j < 3; ++j) e.even[j] = draw(b_.get("strike_even_sd")[key]);
    const double psd = b_.get("strike_partial_sd")[key];
    if (v > 0 && psd > 0) {
      e.partial_decay.resize(P_);
      for (int p = 0; p < P_; ++p) e.partial_decay[p] = draw(psd);
    }
    const double jitter = e.var[5] / 1000.0;
    const double thump = jitter + key_bottom_delay(phys_.hammer_speed(std::pow(velocity / 127.0, settings.vel_gamma)));
    e.early = std::min({0.0, jitter, thump});
  }
  insert_event(e);
  if (corr_) corr_->note_on(t, pitch - int(b_.scalar("lowest_midi")), velocity);
}

void Engine::note_off(double t, int pitch) {
  insert_event({t, 1, pitch, 0});
  if (corr_) corr_->note_off(t, pitch - int(b_.scalar("lowest_midi")));
}

void Engine::controller(double t, int cc, int value) {
  if (cc != 64 && cc != 66 && cc != 67) return;
  insert_event({t, 2, cc, value});
  if (corr_) corr_->controller(t, cc, value);
}

void Engine::start_note(const Event& e, double frac) {
  const int key = e.a - int(b_.scalar("lowest_midi"));
  if (key < 0 || key >= N_KEYS) return;
  auto np = std::make_unique<Note>();
  Note& n = *np;
  const long long s0 = frame_ * H_;
  n.key = key;
  n.raw_onset = e.t;
  n.on_f = (long long)std::ceil(e.t * sr_ / H_ - 1e-9);
  n.u = std::pow(e.b / 127.0, settings.vel_gamma);
  StrikeInput in;
  in.key = key;
  in.u = n.u;
  in.soft = soft_[0] + (soft_[1] - soft_[0]) * frac;
  const double l0 = pedal_lift(sus_[0]), l1 = pedal_lift(sus_[1]);
  in.lift = l0 + (l1 - l0) * frac;
  // the per-strike variation, drawn when the event arrived (note_on)
  for (int d = 0; d < N_STRIKE_DIMS; ++d) in.var[d] = e.var[d];
  for (int j = 0; j < 3; ++j) in.even[j] = e.even[j];
  in.partial_decay = e.partial_decay;
  in.knob_log_fc = settings.hardness;
  in.knob_log_decay = settings.decay;
  in.knob_decay_tilt = settings.decay_tilt;
  n.m = phys_.strike(in);
  // the sound's onset: jittered; the note starts in the frame of its earliest sound (render_frame), not before it
  n.onset = std::max(e.t + in.var[5] / 1000.0, double(s0) / sr_);
  // re-strike: the earlier sounding instances of the key lose part of their vibration at this strike
  for (auto& o : notes_)
    if (o->key == key && n.onset > o->onset + 1e-3 && int(o->rs_delay.size()) < MAX_RESTRIKES)
      o->rs_delay.push_back(n.onset - o->onset);
  // oscillators
  const double ratio = std::pow(2.0, settings.tune_cents / 1200.0);
  const int nosc = int(n.m.osc.size() + n.m.kres.size());
  n.n_str = int(n.m.osc.size());
  n.freq.resize(nosc);
  n.alpha.resize(nosc);
  n.adamp.resize(nosc);
  n.loga.resize(nosc);
  for (int bb = 0; bb < NB; ++bb) {
    n.cr[bb].resize(nosc);
    n.ci[bb].resize(nosc);
  }
  n.zr.assign(nosc, 0.0f);
  n.zi.assign(nosc, 0.0f);
  n.rr.assign(nosc, 0.0f);
  n.ri.assign(nosc, 0.0f);
  for (int q = 0; q < nosc; ++q) {
    const Oscillator& o = q < n.n_str ? n.m.osc[q] : n.m.kres[q - n.n_str];
    n.freq[q] = o.freq * (q < n.n_str ? ratio : 1.0);
    n.alpha[q] = float(o.alpha);
    n.adamp[q] = float(o.adamp * settings.damper);
    double mag = 0;
    for (int bb = 0; bb < NB; ++bb) {
      n.cr[bb][q] = float(o.coef[bb].real());
      n.ci[bb][q] = float(o.coef[bb].imag());
      mag = std::max({mag, std::abs(o.coef[bb].real()), std::abs(o.coef[bb].imag())});
    }
    n.loga[q] = float(mag > 0 ? std::log(mag) : -1e30);
    if (mag > 0) n.live.push_back(q);
  }
  const Array& bg = b_.get("bus_gain");  // [88, 2, ch]
  for (int c = 0; c < 2; ++c) {
    n.gv[c] = bg[(size_t(key) * 2 + 0) * ch_ + c];
    n.gh[c] = bg[(size_t(key) * 2 + 1) * ch_ + c];
  }
  for (int j = 0; j < LM_MODES; ++j) {
    n.lm[j] = 0;
    n.lm_a[j] = std::exp(std::complex<double>(-n.m.lm_alpha / sr_, 2 * PI * n.m.lm_f[j] * ratio / sr_));
  }
  n.lm_norm = 2 * (1 - std::exp(-n.m.lm_alpha / sr_));
  // the noise parts' levels (NoiseBank.attack_power): log amplitudes -> power
  const double base = std::log(10.0) / 20 * (in.var[0] + in.var[2]);
  const Array& kw = b_.get("knot_w");
  for (int r = 0; r < 3; ++r) n.knot_w[r] = kw[size_t(key) * 3 + r];
  const double du = n.u - 0.6;
  auto levels = [&](const char* kern, std::vector<float>& lv, auto fn) {
    const int kb = b_.get(kern).dim(1);
    lv.resize(kb);
    for (int bnd = 0; bnd < kb; ++bnd) lv[bnd] = float(std::exp(2 * fn(bnd)));
  };
  const double treg = n.knot_w[0] * b_.get("thump_reg")[0] + n.knot_w[1] * b_.get("thump_reg")[1] + n.knot_w[2] * b_.get("thump_reg")[2];
  const double preg = n.knot_w[0] * b_.get("prec_reg")[0] + n.knot_w[1] * b_.get("prec_reg")[1] + n.knot_w[2] * b_.get("prec_reg")[2];
  levels("kern_knock", n.lvl_knock, [&](int bnd) {
    return b_.get("knock_spec")[size_t(key) * nb_ + bnd] + b_.get("knock_vel")[key] * du + base;
  });
  levels("kern_thump", n.lvl_thump, [&](int bnd) {
    return b_.get("thump_spec")[bnd] + treg + b_.scalar("thump_vel") * du + base;
  });
  levels("kern_precursor", n.lvl_prec, [&](int bnd) {
    return b_.get("prec_spec")[bnd] + preg + b_.scalar("prec_vel") * du + base;
  });
  n.ev_on = std::max((long long)std::llround(n.onset * sr_), s0);
  n.ev_thump = std::max((long long)std::llround((n.onset + key_bottom_delay(n.m.speed)) * sr_), s0);
  notes_.push_back(std::move(np));
}

// ------------------------------------------------------------------------------------------------------- rendering
void Engine::process(float* left, float* right, int n) {
  int done = 0;
  while (done < n) {
    if (fifo_pos_ >= fifo_[0].size()) {
      fifo_[0].clear();
      fifo_[1].clear();
      fifo_pos_ = 0;
      render_frame();
    }
    const int take = std::min(n - done, int(fifo_[0].size() - fifo_pos_));
    std::memcpy(left + done, fifo_[0].data() + fifo_pos_, take * sizeof(float));
    std::memcpy(right + done, fifo_[1].data() + fifo_pos_, take * sizeof(float));
    fifo_pos_ += take;
    done += take;
  }
  t_out_ += n;
}

void Engine::render_frame() {
  const long long f = frame_, s0 = f * H_;
  const double t1 = double(s0 + H_) / sr_;
  const double dd = b_.get("pedal")[3];  // damper delay (s), may be negative
  // 1. the pedals at the next frame's start (step-hold of the controllers up to it)
  sus_[0] = sus_[1];
  soft_[0] = soft_[1];
  sost_[0] = sost_[1];
  for (auto it = queue_.begin(); it != queue_.end() && it->t <= t1;) {
    if (it->type == 2) {
      const double v = it->b / 127.0;
      (it->a == 64 ? sus_val_ : it->a == 67 ? soft_val_ : sost_val_) = v;
      it = queue_.erase(it);
    } else {
      ++it;
    }
  }
  sus_[1] = sus_val_;
  soft_[1] = soft_val_;
  sost_[1] = sost_val_;
  if (f == 0) {  // frame 0's values: the controllers at t = 0
    sus_[0] = sus_[1];
    soft_[0] = soft_[1];
    sost_[0] = sost_[1];
  }
  lift_ = pedal_lift(sus_[0]);
  lift_next_ = pedal_lift(sus_[1]);
  pdamp_ = pedal_damping(lift_);
  pdamp_next_ = pedal_damping(lift_next_);
  // 2. notes struck in this frame; note-offs whose dampers land in it
  const double ahead = std::max(-std::min(dd, 0.0), MAX_EARLY);
  for (auto it = queue_.begin(); it != queue_.end() && it->t < t1 + ahead;) {
    if (it->type == 0 && it->t + it->early < t1) {  // its first sound (jittered onset or thump) is due in this frame
      start_note(*it, std::clamp((it->t * sr_ - s0) / H_, 0.0, 1.0));
      it = queue_.erase(it);
    } else if (it->type == 1 && it->t + dd < t1) {
      const int key = it->a - int(b_.scalar("lowest_midi"));
      // the key comes up: every instance of it still held (a key struck again without a note-off in between is
      // one key) gets its damper back
      bool any = false;
      for (auto& nt : notes_)
        if (nt->key == key && nt->offset == INF && nt->raw_onset <= it->t) {
          any = true;
          nt->offset = it->t;
          nt->release = std::max(it->t + dd, nt->raw_onset);
          nt->release = std::max(nt->release, double(s0) / sr_);  // not in a frame already rendered
        }
      if (!any && it->t >= t1) {  // its note-on is not in yet
        ++it;
        continue;
      }
      it = queue_.erase(it);
    } else {
      ++it;
    }
  }
  // 3. the dampers: per key the share of this frame each key holds its damper up (NeuralPhysicalPiano.key_rolls)
  std::fill(doff_.begin(), doff_.end(), 0.0);
  for (auto& n : notes_) {
    if (f < n->on_f) continue;
    double c = 1.0;
    if (n->release < INF) {
      const double pos = n->release * sr_ / H_;
      long long r0 = (long long)std::floor(pos);
      const double frac = pos - r0;
      r0 = std::max(r0, n->on_f);
      c = f < r0 ? 1.0 : f == r0 ? frac : 0.0;
    }
    doff_[n->key] += c;
  }
  for (auto& d : doff_) d = std::clamp(d, 0.0, 1.0);
  // sostenuto: keys whose dampers are up when it goes down stay up until it comes up
  const bool sost_on = sost_[0] > 0.5;
  if (sost_on && !sost_on_prev_) latch_store_ = doff_;
  sost_on_prev_ = sost_on;
  for (int k = 0; k < N_KEYS; ++k) latch_[k] = sost_on ? latch_store_[k] : 0.0;
  for (int k = 0; k < N_KEYS; ++k) eng_[k] = (1 - doff_[k]) * pdamp_ * (1 - latch_[k]);

  // 4. the strings, the knock impulse
  std::vector<float>(&bus)[4] = f_bus_;
  std::vector<float>(&imp)[2] = f_imp_;
  std::vector<float>&own = f_own_, &bridge = f_bridge_;
  for (auto& v : bus) v.assign(H_, 0.0f);
  for (auto& v : imp) v.assign(H_, 0.0f);
  own.assign(size_t(symp_->K) * H_, 0.0f);
  bridge.assign(H_, 0.0f);

  // the voice cap (off unless set): the oldest instances of an over-struck key, then the quietest notes
  if (settings.max_per_key > 0) {
    int count[N_KEYS] = {};
    for (auto it = notes_.rbegin(); it != notes_.rend(); ++it)  // newest first
      if (!(*it)->sound_dead && ++count[(*it)->key] > settings.max_per_key) (*it)->sound_dead = true;
  }
  if (settings.max_notes > 0) {
    f_todo_.clear();
    for (auto& n : notes_)
      if (!n->sound_dead) f_todo_.push_back(n.get());
    if (int(f_todo_.size()) > settings.max_notes) {
      std::nth_element(f_todo_.begin(), f_todo_.begin() + (f_todo_.size() - settings.max_notes), f_todo_.end(),
                       [](const Note* a, const Note* b) { return a->level < b->level; });
      for (size_t i = 0; i < f_todo_.size() - settings.max_notes; ++i) f_todo_[i]->sound_dead = true;
    }
  }
  // the strings: each sounding note into its own buffers, shared between the audio thread and the workers
  f_todo_.clear();
  for (auto& n : notes_)
    if (settings.strings && !n->sound_dead && n->onset * sr_ < s0 + H_) f_todo_.push_back(n.get());
  pool_.run(int(f_todo_.size()), [&](int j) {
    Note& n = *f_todo_[j];
    n.raw.assign(size_t(NB) * H_, 0.0f);
    n.mono.assign(H_, 0.0f);
    float* rb[NB];
    for (int bb = 0; bb < NB; ++bb) rb[bb] = n.raw.data() + size_t(bb) * H_;
    render_note(n, s0, rb, n.mono.data());
  });
  for (Note* np : f_todo_) {
    const float* rb = np->raw.data();
    for (int c = 0; c < 2; ++c)
      for (int i = 0; i < H_; ++i) {
        bus[c][i] += rb[size_t(c) * H_ + i];
        bus[2 + c][i] += rb[size_t(2 + c) * H_ + i];
      }
    for (int i = 0; i < H_; ++i) bridge[i] += np->mono[i];
    if (np->key < symp_->K)
      for (int i = 0; i < H_; ++i) own[size_t(np->key) * H_ + i] += np->mono[i];
  }
  for (auto& n : notes_) {
    if (settings.impulse) {  // a raised-cosine force pulse of the contact time (render_impulses), at most 256 samples
      const long long a = (long long)std::floor(n->onset * sr_);
      for (int i = 0; i < H_; ++i) {
        const long long s = s0 + i;
        if (s < a || s >= a + 256) continue;
        const double x = (double(s) / sr_ - n->onset) / n->m.tc;
        if (x < 0 || x > 1) continue;
        const double val = n->m.impulse * 0.5 * (1 - std::cos(2 * PI * x));
        for (int c = 0; c < 2; ++c) imp[c][i] += float(val * n->gv[c]);
      }
    }
  }
  // 5. noise (vertical bus, both microphones), sympathetic strings
  std::vector<float>&noise = f_noise_, &symp = f_symp_;
  noise.assign(H_, 0.0f);
  symp.assign(H_, 0.0f);
  if (settings.noise_on) render_noise(s0, noise.data());
  if (settings.symp_on) render_symp(bridge.data(), own.data(), s0, symp.data());
  // C at the next frame
  for (int k = 0; k < N_KEYS; ++k) C_[k] += eng_[k] * H_ / sr_;
  if (taps.on) {
    for (int q = 0; q < 4; ++q) taps.strings[q].insert(taps.strings[q].end(), bus[q].begin(), bus[q].end());
    taps.symp.insert(taps.symp.end(), symp.begin(), symp.end());
    taps.noise.insert(taps.noise.end(), noise.begin(), noise.end());
    for (int c = 0; c < 2; ++c) taps.impulse[c].insert(taps.impulse[c].end(), imp[c].begin(), imp[c].end());
  }
  // 6. the room: each bus through its own response per microphone
  fifo_[0].resize(H_);
  fifo_[1].resize(H_);
  const float sy = float(settings.symp), nz = float(settings.noise);
  for (int i = 0; i < H_; ++i) {
    for (int c = 0; c < 2; ++c) {
      const float v = bus[c][i] + imp[c][i] + sy * symp[i] + nz * noise[i];
      const float in[2] = {v, bus[2 + c][i]};
      float y = settings.room ? conv_[c].process(in) : in[0] + in[1];
      if (settings.floor > 0) y += float(settings.floor) * floor_[c][(floor_pos_ + i) % floor_[c].size()];
      fifo_[c][i] = y;
    }
  }
  floor_pos_ += H_;
  if (corr_ && settings.corrector > 0) corr_->process(fifo_[0].data(), fifo_[1].data(), H_, settings.corrector);
  else if (corr_) corr_->process(nullptr, nullptr, H_, 0.0);
  const float g = float(std::pow(10.0, settings.volume_db / 20));
  if (gain_prev_ < 0) gain_prev_ = g;
  for (int i = 0; i < H_; ++i) {  // a ramp over the frame: no steps when the volume moves
    const float gi = gain_prev_ + (g - gain_prev_) * float(i + 1) / H_;
    fifo_[0][i] *= gi;
    fifo_[1][i] *= gi;
  }
  gain_prev_ = g;

  // 7. retire what is silent and done
  const double t_now = double(s0 + H_) / sr_;
  notes_.erase(std::remove_if(notes_.begin(), notes_.end(), [&](const std::unique_ptr<Note>& n) {
                 const bool damper_done = n->release < INF && f + 1 > (long long)std::floor(n->release * sr_ / H_) + 1;
                 const bool noise_done = t_now > std::max(n->onset + 2.5, n->release + EVENT_WINDOW);
                 // a held key (or one not yet released) keeps its record for the dampers and re-strikes
                 return n->sound_dead && damper_done && noise_done;
               }),
               notes_.end());
  ++frame_;
}

void Engine::render_note(Note& n, long long s0, float* bus[NB], float* mono) {
  const int H = H_;
  const double sr = sr_;
  const long long first = std::max(s0, (long long)std::ceil(n.onset * sr - 1e-9));
  const int i0 = int(first - s0);
  if (i0 >= H) return;
  const double eng = eng_[n.key];
  if (!n.c_onset_set) {  // C at the sound's onset (linear within the frame)
    n.c_onset = C_[n.key] + eng * (n.onset * sr - s0) / sr;
    n.c_onset_set = true;
  }
  const double tau0 = double(first) / sr - n.onset;
  const double D0 = std::max(0.0, C_[n.key] + eng * double(first - s0) / sr - n.c_onset);
  const double tc = n.m.tc, ge = n.m.glide_e, gb = n.m.glide_beta;
  const double gl = gb > 0 ? -std::expm1(-gb * tau0) / gb : tau0;
  const double tau_mid = tau0 + 0.5 * (H - i0) / sr;
  const double gmid = 1 + ge * std::exp(-gb * tau_mid);
  const double ratio = std::pow(2.0, settings.tune_cents / 1200.0);
  // re-anchor every oscillator at this frame: E exp(i phi) exactly (double), the rotation per sample for the frame
  bool any_string = false;
  thread_local std::vector<int> keep;
  keep.clear();
  double level = -1e300;
  for (int q : n.live) {
    const double logE = -(double(n.alpha[q]) * tau0 + double(n.adamp[q]) * D0);
    if (n.loga[q] + logE <= n.m.thresh) continue;  // the activity test (activity_db under the note's peak)
    keep.push_back(q);
    level = std::max(level, n.loga[q] + logE);
    const bool str = q < n.n_str;
    any_string |= str;
    const double f = n.freq[q];
    double cyc = f * (tau0 - 0.5 * tc * (str ? 1.0 : 1.0));
    if (str) cyc += f * ge * gl;
    // the knock's resonances keep the trained frequency; the strings follow the tuning knob (applied to f already)
    const double ph = 2 * PI * (cyc - std::floor(cyc));
    const double E = std::exp(logE);
    n.zr[q] = float(E * std::cos(ph));
    n.zi[q] = float(E * std::sin(ph));
    const double w = 2 * PI * f / sr * (str ? gmid : 1.0);
    const double r = std::exp(-(double(n.alpha[q]) + double(n.adamp[q]) * eng) / sr);
    n.rr[q] = float(r * std::cos(w));
    n.ri[q] = float(r * std::sin(w));
  }
  (void)ratio;
  n.live.assign(keep.begin(), keep.end());
  n.level = level;
  if (!any_string) {  // the note is not rendered once all its strings' modes are inaudible
    n.sound_dead = true;
    return;
  }
  // the oscillators, sample by sample: z <- z rot; bus b += Re(A_b z)
  const int Q = int(n.live.size());
  thread_local std::vector<float> zr, zi, rr, ri, cr[NB], ci[NB];
  zr.resize(Q);
  zi.resize(Q);
  rr.resize(Q);
  ri.resize(Q);
  for (int bb = 0; bb < NB; ++bb) {
    cr[bb].resize(Q);
    ci[bb].resize(Q);
  }
  for (int j = 0; j < Q; ++j) {
    const int q = n.live[j];
    zr[j] = n.zr[q];
    zi[j] = n.zi[q];
    rr[j] = n.rr[q];
    ri[j] = n.ri[q];
    for (int bb = 0; bb < NB; ++bb) {
      cr[bb][j] = n.cr[bb][q];
      ci[bb][j] = n.ci[bb][q];
    }
  }
  float* __restrict pzr = zr.data();
  float* __restrict pzi = zi.data();
  const float* __restrict prr = rr.data();
  const float* __restrict pri = ri.data();
  const float *c0r = cr[0].data(), *c0i = ci[0].data(), *c1r = cr[1].data(), *c1i = ci[1].data();
  const float *c2r = cr[2].data(), *c2i = ci[2].data(), *c3r = cr[3].data(), *c3i = ci[3].data();
  const float *c4r = cr[4].data(), *c4i = ci[4].data(), *c5r = cr[5].data(), *c5i = ci[5].data();
  for (int i = i0; i < H; ++i) {
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
    for (int j = 0; j < Q; ++j) {
      const float xr = pzr[j], xi = pzi[j];
      a0 += c0r[j] * xr - c0i[j] * xi;
      a1 += c1r[j] * xr - c1i[j] * xi;
      a2 += c2r[j] * xr - c2i[j] * xi;
      a3 += c3r[j] * xr - c3i[j] * xi;
      a4 += c4r[j] * xr - c4i[j] * xi;
      a5 += c5r[j] * xr - c5i[j] * xi;
      pzr[j] = xr * prr[j] - xi * pri[j];
      pzi[j] = xr * pri[j] + xi * prr[j];
    }
    bus[0][i] = a0;
    bus[1][i] = a1;
    bus[2][i] = a2;
    bus[3][i] = a3;
    bus[4][i] = a4;
    bus[5][i] = a5;
  }
  // the note's envelope: the contact ramp and the re-strikes' loss (the same for every mode)
  for (int i = i0; i < H; ++i) {
    const double tau = std::max(0.0, double(s0 + i) / sr - n.onset);
    const double x = std::min(tau / tc, 1.0);
    double g = 0.5 - 0.5 * std::cos(PI * x);
    if (!n.rs_delay.empty()) {
      double S = 0;
      for (double d : n.rs_delay) S += std::clamp((tau - d) / RESTRIKE_RAMP, 0.0, 1.0);
      g *= std::exp(-n.m.restrike * S);
    }
    for (int bb = 0; bb < NB; ++bb) bus[bb][i] *= float(g);
  }
  // the longitudinal force (NeuralPhysicalPiano._longitudinal) onto both buses
  const double r = std::exp(-2 * PI * 20.0 / sr);
  for (int i = i0; i < H; ++i) {
    const double So = bus[4][i], Se = bus[5][i];
    const double fe = So * So + Se * Se, fo = -2 * So * Se, x = fe + fo;
    n.hp_y = r * n.hp_y + x - n.hp_x;
    n.hp_x = x;
    double out = n.hp_y;
    for (int j = 0; j < LM_MODES; ++j) {
      n.lm[j] = n.lm_a[j] * n.lm[j] + (j % 2 == 0 ? fo : fe);
      out += n.lm[j].real() * n.m.lm_gain[j] * n.lm_norm;
    }
    const double F = out * n.m.long_scale;
    mono[i] = 0.5f * (bus[0][i] + bus[1][i]);
    const double vs = v_share_;
    for (int c = 0; c < 2; ++c) {
      bus[c][i] += float(vs * F * n.gv[c]);
      bus[2 + c][i] += float(F * n.gh[c]);
    }
  }
  for (int j = 0; j < Q; ++j) {  // carry the state (re-anchored next frame anyway)
    n.zr[n.live[j]] = pzr[j];
    n.zi[n.live[j]] = pzi[j];
  }
}

void Engine::render_noise(long long s0, float* out) {
  const int H = H_;
  std::fill(power_.begin(), power_.end(), 0.0f);
  // the pedal mechanism: the dampers' speed drives an exponential envelope (NoiseBank.pedal_envelope)
  {
    if (frame_ == 0) pedal_env_ = 0;
    const double rate = std::abs(lift_next_ - lift_) * sr_ / H;
    const double drive = std::pow(std::min(rate / 20.0, 1.0), 2);
    pedal_env_next_ = drive + pedal_kappa_ * pedal_env_;
    const Array& ps = b_.get("pedal_spec");
    for (int bnd = 0; bnd < nb_; ++bnd) {
      const double a = std::exp(2 * ps[bnd]);
      float* p = power_.data() + size_t(bnd) * H;
      for (int i = 0; i < H; ++i) p[i] += float(a * (pedal_env_ + (pedal_env_next_ - pedal_env_) * i / H));
    }
  }
  const Array &rs = b_.get("release_spec"), &rt = b_.get("release_tau");
  const double t0 = double(s0) / sr_, t1 = double(s0 + H) / sr_;
  for (auto& np : notes_) {
    Note& n = *np;
    // the dampers' noise at the release, weighted by how much damping the pedal leaves then (event_power)
    if (n.release < INF && n.release < t1 && n.release + EVENT_WINDOW > t0) {
      if (!n.release_weight_set) {
        const double frac = std::clamp((n.release * sr_ - s0) / H, 0.0, 1.0);
        const double damp = pdamp_ + (pdamp_next_ - pdamp_) * frac;
        n.w_off = b_.get("damper_strength")[n.key] * damp * (1 - latch_[n.key]);
        n.release_weight_set = true;
      }
      const double tau = rt[n.key];
      // one envelope for every band; after 30 time constants (power e^-60) it is left out
      float env[512];
      bool any = false;
      for (int i = 0; i < H; ++i) {
        const double d = double(s0 + i) / sr_ - n.release;
        env[i] = d >= 0 && d < 30 * tau ? float(std::exp(-2 * d / tau)) : 0.0f;
        any |= env[i] > 0;
      }
      if (any && n.w_off > 0)
        for (int bnd = 0; bnd < nb_; ++bnd) {
          const float a = float(std::exp(2 * rs[size_t(n.key) * nb_ + bnd]) * n.w_off);
          float* __restrict p = power_.data() + size_t(bnd) * H;
          for (int i = 0; i < H; ++i) p[i] += a * env[i];
        }
    }
    // the attack's parts: per band and register an event convolved with its envelope (attack_power)
    auto part = [&](const Kernel& K, const std::vector<float>& lvl, long long ev, bool per_reg) {
      const long long d0 = s0 - ev;
      if (d0 + H <= 0 || d0 >= K.Lk) return;
      const int i_lo = int(std::max(0LL, -d0)), i_hi = int(std::min<long long>(H, K.Lk - d0));
      for (int bnd = 0; bnd < K.kb; ++bnd) {
        float* __restrict p = power_.data() + size_t(bnd) * H;
        for (int r = 0; r < K.R; ++r) {
          const double w = per_reg ? n.knot_w[r] : 1.0;
          if (w == 0) continue;
          const float* __restrict k = K.k.data() + (size_t(r) * K.kb + bnd) * K.Lk + d0;
          const float a = float(lvl[bnd] * w);
          for (int i = i_lo; i < i_hi; ++i) p[i] += a * k[i];
        }
      }
    };
    part(kern_[0], n.lvl_knock, n.ev_on, true);
    part(kern_[1], n.lvl_thump, n.ev_thump, true);
    part(kern_[2], n.lvl_prec, n.ev_on, false);
  }
  // white noise split into the bands, each scaled by its envelope
  std::fill(out, out + H, 0.0f);
  const size_t pos0 = size_t(loop_pos_ % loop_len_);
  for (int bnd = 0; bnd < nb_; ++bnd) {
    float* __restrict p = power_.data() + size_t(bnd) * H;
    bool any = false;
    for (int i = 0; i < H; ++i) {
      p[i] = std::sqrt(std::max(p[i], 0.0f));
      any |= p[i] > 0;
    }
    if (!any) continue;
    const float* loop = loops_.data() + size_t(bnd) * loop_len_;
    for (int i = 0; i < H; ++i) {
      size_t pos = pos0 + i;
      if (pos >= size_t(loop_len_)) pos -= loop_len_;
      out[i] += loop[pos] * p[i];
    }
  }
  loop_pos_ += H;
  pedal_env_ = pedal_env_next_;
}

void Engine::render_symp(const float* bridge, const float* own, long long s0, float* out) {
  Symp& sy = *symp_;
  const int H = H_, D = sy.D, T = sy.T;
  const double srd = sr_ / D;
  const double ratio = std::pow(2.0, settings.tune_cents / 1200.0);
  // histories: T - 1 past samples, then this frame
  std::vector<float>& bh = sy.bh;
  bh.assign(sy.bridge_hist.begin(), sy.bridge_hist.end());
  bh.insert(bh.end(), bridge, bridge + H);
  for (int k = 0; k < sy.K; ++k) {
    bool nz = false;
    for (int i = 0; i < H; ++i) nz |= own[size_t(k) * H + i] != 0.0f;
    sy.own_quiet[k] = nz ? 0 : sy.own_quiet[k] + H;
  }
  // decimated samples m with m D in this frame: low-pass (causal FIR) and keep every D-th
  const int nd = H / D;
  std::vector<double>& u = sy.u;
  u.assign(nd, 0.0);
  std::vector<double>& drive = sy.drive;
  drive.assign(sy.K, 0.0);
  // the resonators' poles for this frame (each key's engagement is constant over it)
  thread_local std::vector<std::complex<double>> pole;
  pole.resize(size_t(sy.K) * sy.S);
  for (int k = 0; k < sy.K; ++k) {
    const double es = eng_[sy.keys[k]];
    for (int s = 0; s < sy.S; ++s) {
      const size_t o = size_t(k) * sy.S + s;
      const double decay = std::min(sy.alpha[o] + es * sy.adamp[o], 1000.0) / srd;
      pole[o] = std::exp(std::complex<double>(-decay, 2 * PI * sy.freq[o] * ratio / srd));
    }
  }
  for (int j = 0; j < nd; ++j) {
    const int pos = (T - 1) + j * D;  // index of sample s0 + j D in bh
    double db = 0;
    for (int t = 0; t < T; ++t) db += sy.h[t] * bh[pos - t];
    for (int k = 0; k < sy.K; ++k) {
      double dk = 0;
      if (sy.own_quiet[k] < T + H) {
        const std::vector<float>& oh = sy.own_hist[k];
        for (int t = 0; t < T; ++t) {
          const int idx = pos - t;  // into [own_hist | own frame]
          const float x = idx < T - 1 ? oh[idx] : own[size_t(k) * H + (idx - (T - 1))];
          dk += sy.h[t] * x;
        }
      }
      drive[k] = db - dk;
    }
    // the resonators at sr / D, damped by each key's engagement (this frame's)
    double acc = 0;
    for (int k = 0; k < sy.K; ++k)
      for (int s = 0; s < sy.S; ++s) {
        const size_t o = size_t(k) * sy.S + s;
        sy.z[o] = pole[o] * sy.z[o] + drive[k] * sy.gin[o];
        acc += sy.z[o].real();
      }
    u[j] = acc;
  }
  for (int k = 0; k < sy.K; ++k) {  // keep the last T - 1 samples of [history | this frame]
    std::vector<float>& oh = sy.own_hist[k];
    const int keep_old = std::max(0, (T - 1) - H);
    std::memmove(oh.data(), oh.data() + (T - 1 - keep_old), keep_old * sizeof(float));
    const int from = std::max(0, H - (T - 1));
    std::memcpy(oh.data() + keep_old, own + size_t(k) * H + from, (H - from) * sizeof(float));
  }
  std::copy(bh.end() - (T - 1), bh.end(), sy.bridge_hist.begin());
  // back to the full rate: zero-stuffed by D, filtered with D x the low-pass (causal)
  const int Mh = int(sy.u_hist.size());
  std::vector<double>& uh = sy.uh;
  uh.assign(sy.u_hist.begin(), sy.u_hist.end());
  uh.insert(uh.end(), u.begin(), u.end());  // uh[Mh + j] = u[j]
  for (int i = 0; i < H; ++i) {
    double y = 0;
    // u[m] at full-rate sample m D; tap index i - m D in [0, T)
    for (int j = -Mh; j < nd; ++j) {
      const int tap = i - j * D;
      if (tap < 0 || tap >= T) continue;
      y += uh[Mh + j] * D * sy.h[tap];
    }
    out[i] = float(y);
  }
  std::copy(uh.end() - Mh, uh.end(), sy.u_hist.begin());
}

}  // namespace pn

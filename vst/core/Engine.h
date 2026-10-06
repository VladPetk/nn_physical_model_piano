// The real-time render of the physics (NeuralPhysicalPiano._forward without the residual) at the model's rate:
// frame-synchronous controls (hop samples), the coupled strings as recursive oscillators re-anchored every frame,
// the longitudinal path, the knock impulse and resonances, the noise bank, the sympathetic strings, the room, the
// noise floor and the causal corrector. docs/vst.md gives the mapping to the Python code and the checks.
#pragma once
#include <atomic>
#include <deque>
#include <thread>
#include <memory>
#include <random>
#include <vector>

#include "Bundle.h"
#include "Convolver.h"
#include "Corrector.h"
#include "FramePool.h"
#include "Physics.h"

namespace pn {

struct Settings {
  // mix
  double volume_db = 0.0;
  double hall = 1.0;        // the hall's level re as trained (0 = the board's direct sound only)
  double corrector = 1.0;   // the corrector's predicted gains scaled by this (0 = off)
  double symp = 1.0;        // the sympathetic strings' level re as trained
  double noise = 1.0;       // the mechanical noises' level (power x this^2)
  double floor = 0.0;       // the recordings' noise floor and hum (0 = off)
  // per strike
  double variation = 1.0;   // the per-strike variation's spread re as trained
  double hardness = 0.0;    // log contact-time offset (+ = harder, brighter)
  double decay = 0.0;       // log decay-rate offset (+ = shorter)
  double decay_tilt = 0.0;  // log decay-rate change per octave re 1 kHz
  double damper = 1.0;      // the dampers' strength re as trained
  double vel_gamma = 1.0;   // velocity curve: u -> u^gamma
  double tune_cents = 0.0;  // global tuning offset
  // voicing (the normal modes recomputed on a background thread: Engine::request_voicing)
  double detune = 1.0;    // every unison's string offsets x this
  double coupling = 1.0;  // one string's bridge coupling x this (prompt / aftersound balance)
  double inharm = 1.0;    // every key's inharmonicity B x this (the partials' stretch)
  // parts (for checks)
  bool strings = true, impulse = true, noise_on = true, symp_on = true, room = true;
  int threads = 0;  // worker threads for the strings (0: the caller only); apply with Engine::set_threads
  // a safeguard against runaway polyphony (0 = none, as Python): beyond max_notes sounding notes the quietest are
  // silenced, beyond max_per_key instances of one key the oldest (each re-strike has taken part of them already)
  int max_notes = 0, max_per_key = 0;
};

// component taps of the last process() call, for the checks against Python
struct Taps {
  bool on = false;
  std::vector<float> strings[4];  // the strings' buses before the room: vertical L, R, in-plane L, R
  std::vector<float> symp, impulse[2], noise;
  void clear();
};

class Engine {
public:
  // hop: the control frame in samples (0: the model's own, 120 = 5 ms; a multiple of 4 for the sympathetic strings)
  explicit Engine(const Bundle& b, int hop = 0);
  ~Engine();
  void reset();
  // events, in seconds of engine time; they must arrive at least one frame (hop / sr) before they are due
  void note_on(double t, int pitch, int velocity);
  void note_off(double t, int pitch);
  void controller(double t, int cc, int value);  // 64 sustain, 66 sostenuto, 67 soft
  // render the next n samples (model rate, stereo)
  void process(float* left, float* right, int n);
  void apply_settings();  // after changing the room-related settings (hall)
  void set_threads(int n) { pool_.start(n); }
  int worker_threads() const { return pool_.workers(); }
  // recompute the normal modes for settings.detune / coupling unless they are in use already (non-blocking; the next
  // strikes use the new tables once they are ready)
  void request_voicing();
  bool voicing_busy() const { return voice_busy_.load(); }
  Settings settings;
  Taps taps;
  double sample_rate() const { return sr_; }
  int hop() const { return H_; }
  long long samples_done() const { return t_out_; }
  int active_notes() const { return int(notes_.size()); }
  int active_oscillators() const;
  uint64_t seed = 1;

private:
  struct Event {
    double t;
    int type;  // 0 note on, 1 note off, 2 cc
    int a, b;
    // note-ons: the strike's variation, drawn when the event arrives, and how early its first sound comes re t (s,
    // <= 0: a negative onset jitter, or a loud strike's key-bottom thump before the strings)
    double var[6] = {0, 0, 0, 0, 0, 0}, even[3] = {0, 0, 0};
    std::vector<double> partial_decay;
    double early = 0;
  };
  struct Note;
  void render_frame();
  void insert_event(const Event& e);
  void start_note(const Event& e, double frac);
  void render_note(Note& n, long long s0, float* bus[6], float* mono);
  void render_noise(long long s0, float* out);
  void render_symp(const float* bridge, const float* own, long long s0, float* out);
  double pedal_lift(double sus) const;
  double pedal_damping(double lift) const;

  const Bundle& b_;
  Physics phys_;
  double sr_;
  int H_, P_, S_, ch_;
  std::deque<Event> queue_;
  std::vector<std::unique_ptr<Note>> notes_;
  long long frame_ = 0, t_out_ = 0;
  std::vector<float> fifo_[2];
  size_t fifo_pos_ = 0;
  // controls
  double sus_[2] = {0, 0}, soft_[2] = {0, 0}, sost_[2] = {0, 0};  // at this frame's start and the next one's
  double sus_val_ = 0, soft_val_ = 0, sost_val_ = 0;              // latest values
  bool sost_on_prev_ = false;
  std::vector<double> latch_store_, latch_, C_, eng_, doff_;
  double pdamp_ = 1.0, pdamp_next_ = 1.0, lift_ = 0, lift_next_ = 0;
  // noise
  int nb_ = 32;
  std::vector<float> loops_;  // [bands][N]
  int loop_len_ = 0;
  long long loop_pos_ = 0;
  double pedal_env_ = 0, pedal_env_next_ = 0, pedal_kappa_ = 0;
  std::vector<float> power_;  // [bands][H]
  struct Kernel { int R = 0, kb = 0, Lk = 0; std::vector<float> k; };  // [R][kb][Lk] power envelopes
  Kernel kern_[3];  // knock, thump, precursor
  // symp
  struct Symp;
  std::unique_ptr<Symp> symp_;
  // room
  Convolver conv_[2];
  std::vector<float> floor_[2];
  long long floor_pos_ = 0;
  // corrector
  std::unique_ptr<Corrector> corr_;
  std::mt19937_64 rng_;
  // per-frame scratch (allocated once: nothing is allocated per frame on the audio thread)
  std::vector<float> f_bus_[4], f_own_, f_bridge_, f_imp_[2], f_raw_, f_mono_, f_noise_, f_symp_;
  std::vector<Note*> f_todo_;
  double v_share_ = 0;
  float gain_prev_ = -1.0f;
  std::thread voice_thread_;
  std::atomic<bool> voice_busy_{false};
  double voice_done_[3] = {1.0, 1.0, 1.0};
  FramePool pool_;
};

}  // namespace pn

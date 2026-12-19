// mm4 played live (the live form of scratch/redesign/brief_live.txt, parts a-g), in C++: MIDI events in time order in, two microphones out, block by block, nothing from the future.
// The model's numbers come from vst2/export_model.py (a bundle). Time: samples at the bundle's rate (24 kHz).
#pragma once
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <random>
#include <string>
#include <vector>

#include "Bundle.h"
#include "Convolver.h"

namespace pn {

constexpr int BLK = 64;            // samples a block
constexpr int LANES = 8;

struct EngineConfig {
  int file = 1;                    // the recording side's file (gain, colour, pitch): 0 = 2017, 1 = 2018 (what a MIDI file uses)
  float gain_db = 0.0f;            // the output's gain
  float room_db = 0.0f;            // the room's level against the learnt one
  bool strikes = true, body = true, noise = true, ring = true, room = true, ctx = true;
  int max_rows = 8000;             // rows (8 sinusoids each at most) sounding at once; over it the quietest go
  int max_voices = 400;            // strikes sounding at once
  float quiet_db = -115.0f;        // a row under this (the model's units) is let go
  uint64_t seed = 1;
  int hold_rule = 1;               // the damper law's hold before the landing: 1 so far (default), 0 at the key-up, 2 long (Engine::hold_rule)
  int ped_budget = 24;             // pedal knots a block at most (0: every one at its own time)
  // the pedal's messages thinned, causally, per voice (off by default): a message becomes a knot of a voice whose damper clock runs only when it is an end (0 or 127), crosses 64,
  // moves the pedal more than ped_tol_v (MIDI units) or the contact at the voice's middle partial more than ped_tol_c from their values at the voice's last knot
  bool ped_thin = false;
  float ped_tol_v = 8.0f, ped_tol_c = 0.05f;
  float ped_min_dt = 0.0f;          // and at most one pedal knot a voice in this many s: a message sooner is taken at the last knot + ped_min_dt (the pedal read then)
  bool knot_budget = false;        // the pedal's knots a block are what is left of ped_budget after the other knots due in it (at least 4)
  int threads = 0;                 // worker threads beside the caller's for the strikes' rows (0: all on the caller's)
  // more than one core (scratch/redesign/brief_vst2_cores.txt): loosely timed work as jobs, each with a fixed sample at which its result is applied, done by one worker thread
  // beside the caller's (workers = 1) or by the caller when the job is made (workers = 0): the same samples either way. A job the worker has not taken by then the caller does.
  int workers = 0;
  bool ring_ahead = false;          // A1: a ring grid step a job (all but its sources, which the struck network reads too), its sinusoids played from the next grid point on
                                   // (one grid step, 10 ms, later than ring_spread's timing; the network's factors a step behind the energy as ring_spread's)
  int ped_delay = 0;                // A2: a pedal message's knots a job (every voice whose damper clock it moves, the whole knot), applied ped_delay blocks after the message's
                                   // damper time for all of them; 0: ped_budget's (a few voices a block at their own time or later)
  bool knots_ahead = false;         // A2b (with ped_delay): every strike knot planned at least ped_delay blocks ahead made by a job ped_delay blocks before it, against the world
                                   // as then (the pedal, the ring's sources, the onsets: read that much earlier); a knot inserted by an event later cuts its segment, as insert_knot
  int worker_sleep_us = 0;          // a check: the worker sleeps this long before each piece of a job (misses on purpose)
  bool knot_runs = false;           // (with knots_ahead) a piece made ahead goes on with its voice's next knots while each comes less than ped_delay blocks + a block after
  int run_max = 24;                 // the last (a damper's law knots in fast damping, a new note's early ones), at most run_max; a pedal message's knot inside a run cuts it there
  int worker_jitter_us = 0;         // a check: before a piece, one time in 16, the worker waits a random 0..worker_jitter_us (a pattern from worker_jitter_seed)
  uint64_t worker_jitter_seed = 1;
  bool unit = false;
  bool ring_mute = false;
  bool ring_spread = true;          // the ring network's evaluations of a grid step spread over the next three blocks, applied from the next step (10 ms later)
  bool fast_tanh = true;            // the networks' tanh by a rational form (at most 2.8e-7 off) instead of the library's
  // pruning by audibility (pianonn/live.py Prune): every prune_every samples, a strike's partial (its row and twin), a body mode, a ringing partial or a key's noise band that sits
  // prune_thr dB under all that sounds in its third-octave band and under prune_floor dB (power re 1 at the output's scale) stops (rows, modes: for good) or is gated (ring, noise)
  bool prune = false;
  float prune_thr = 30.0f, prune_floor = -100.0f;
  int prune_every = 256;
  int prune_parts = 15;             // which parts are pruned: 1 strikes' rows, 2 body modes, 4 ringing partials, 8 noise bands (a check's split)
  bool prune_coherent = false;      // a strike's partial's power as its modes' complex sum now (Prune's: a beat's null stops a loud partial for good), else the sum of
                                   // their powers (its mean over the beat; the default)
  bool prune_young = true;
  bool prune_ahead = true;          // a noise band is judged by the most its started events' own curves reach over the coming step, a ringing partial by its ramp's larger end
                                   // (judged by the level at the decision alone, an onset that has just begun is under and its attack goes for the whole step)          // a strike or body row is not judged before 3 rise times (its rise is near 0 at its onset)
  bool prune_count = false;         // count what sounds at each decision even with pruning off
  bool prune_check = false;         // draw the gated noise's random numbers anyway (a pruned render then differs from the full one by what was removed only)
  bool room_turn = false;           // a test (the designer, 2026-12-19): each row's room feed turned per microphone so that the tail's response at its frequency is in quadrature with the direct gain           // the ring computed (the network's inputs read it) but not heard: a check's split into parts                // one microphone that hears the dry sound (gains 1, no delays): the known answer of stereo_play.Unit, in L
};

struct PedItem;
struct Row {                       // up to 8 sinusoids under one envelope; per lane gains to the two microphones and the room's feed
  alignas(32) float zr[LANES], zi[LANES], rr[LANES], ri[LANES];
  alignas(32) float glr[LANES], gli[LANES], grr[LANES], gri[LANES], gx[LANES];
  alignas(32) float xli[LANES], xrr[LANES], xri[LANES];   // room_turn: the feed's complex gain per microphone (L: gx + i xli, R: xrr + i xri)
  double Ar[LANES], Ai[LANES], al[LANES], om[LANES];
  double e0[LANES];
  double r0[LANES];
  double br[LANES], bi[LANES];
  double rsm[LANES], rsf[LANES];   // the ring's sources: each member's exp(-2 r0 tau) at the last grid step, and its factor a step
  double rs_tau;                   // that step's tau (-1: none yet)
  bool muted;                      // pruned: not sounded (still a source for the ring and the context)
  unsigned char pnb[2], pbl[2][LANES], pmk[2][LANES];   // the room of N paths: per microphone the buses its lanes feed and each one's lanes (a bit mask)
  bool band_set;
  signed char band[LANES];         // the third-octave band of the row (strikes: lane 0, the modes' power-weighted mean frequency) or of each mode (body)     // each mode's own rotation a sample (without the envelope)                // the members' expected power of each mode at the hammer (the ring's sources)   // amplitude (complex), decay (1/s), angular frequency (rad/s): the exact form re-anchored from
  int n = 0;                       // lanes in use
  int voice = -1, part = -1;       // its voice, and the partial (or the body's row) within it
  bool twin = false;
  double twin_end = 0;             // s after the voice's anchor: a rise's twin is let go here
  bool alive = false;
  const void* owner;               // the voice it sounds for (a job reading a voice skips rows that are no longer its own)
};

// ---------------------------------------------------------------- a sounding thing: a strike's partials, or a body event's modes
struct Voice {
  int kind = 0;                    // 0: a strike's partials; 1: a strike's body (its own curve); 2: a body event without a curve (key-up, pedal)
  int key = 0, vel = 0, vi = 0, vg = 0, group = 0;   // group: whose microphone delays (key index; the pedal's: key 60's)
  double on = 0, t0 = 0;           // s: the note-on, the anchor (the hammer; the body's onset)
  double up = std::numeric_limits<double>::infinity(), land = std::numeric_limits<double>::infinity(), press = std::numeric_limits<double>::infinity();
  bool damped = false, landed = false;
  float q = 0;                     // the soft pedal's depth at the strike (q_t)
  std::vector<int> rows;
  std::vector<int> border;          // the room of N paths: the rows' positions ordered by their buses (the bank then sums rows of one bus pair in registers)
  // knots (s after t0)
  std::vector<double> fixed;       // the curve's own and the late ones, rising
  size_t ifix = 0;
  std::vector<double> pending;     // inserted by events
  double tau_i = -1, tau_n = 0;    // the knot the rows are anchored at, the next
  int64_t n_next = 0;
  // the damper's clock per partial (s of full contact since the key-up) at tau_i, and its rate now
  std::vector<double> C, crate;
  int mid = 0;
  int hj[2] = {0, 0};
  double hw[2] = {1, 0};
  double st_ham = 0;               // dB: the hammer on the still sounding string (at the next press)
  std::vector<double> E0, P0, E1, P1;   // dB and rad at tau_i and tau_n, per partial (kind 0) or one (body)
  const float* bc = nullptr;       // kind 1: the body's curve [BODY_KT]
  double tau_twin = 0;             // the rise's time
  std::vector<double> dl, phi, psi, D, K, old;
  std::vector<float> pre1;         // the struck network's first layer from the inputs fixed for the strike, [partials / 8][32][8]   // the context network: level (dB), decay and clock factors of the segment, the decay so far, the level without it, the old sound
  double ped_te = -1;              // a queued pedal knot (s), -1: none
  float pk_last = -1;              // the pedal as read at the last knot (the thinning's reference)
  double last_exact = -1;          // s after t0: the rows' last exact anchor
  bool dead = false;
  uint32_t touch = 0;              // moves with every change to the voice's knot state (its knots, inserted knots, the hold, rows let go or muted): a job made against it is stale
  int lent = 0;                    // jobs that read it (it is not let go before they are applied)
  std::vector<int> held;           // its rows let go while a job holds it: kept from reuse until the job lets it go (a worker may still read them)
  PedItem* pj = nullptr;           // a pedal job's knot made for it ahead
};

struct StRow {                     // a knot's re-anchoring of one row, made ahead (op 1: let go, 2: the rotation's factor, 3: exact)
  int q = 0, ri = 0, op = 0;
  alignas(32) float zr[LANES], zi[LANES], rr[LANES], ri_[LANES];
  double br[LANES], bi[LANES];
};

struct Job {                       // loosely timed work: n pieces, each taken once, by the worker or by the caller (at the apply time at the latest)
  int kind = 0;                    // 0: a ring grid step, 1: a pedal message's knots
  int64_t due = 0;                 // the sample at which its result is applied
  int n = 0;
  std::atomic<int> next{0}, ndone{0}, users{0};
  bool open = false;               // in the worker's queue with pieces not taken
  double t_made = 0, t_done = 0;   // wall clock (s): made, its last piece done
  std::atomic<int> by_worker{0};
  bool completed = false;          // the caller has seen it done
};

struct PedItem {                   // one voice's knot made ahead on a copy of the voice (a pedal message's, or a planned one); knot_runs: and its next ones
  Voice* v = nullptr;
  PedItem* src = nullptr;          // made from this piece's result (its last kept knot), else from the voice
  PedItem* chain = nullptr;        // the voice's next piece, made from this one's
  struct PedJobRef* job = nullptr; // its job (the caller finishes it first when a piece waits on it)
  std::atomic<int> done{0}, refs{0};   // made; pieces still to copy from it
  uint32_t touch = 0;              // the voice's touch it was made against (a chained piece: set when the chain moves on to it)
  uint32_t touch_after = 0;        // the voice's touch after its last applied knot
  double tau = 0;                  // its first knot (s after the voice's t0) and its sample
  int64_t n = 0;
  size_t ifix = 0;
  std::vector<double> pending;
  std::vector<Voice> ws;           // the copy moved to each of its knots, and each knot's rows' re-anchoring
  std::vector<std::vector<StRow>> sts;
  std::vector<double> taus;        // its knots and their samples (valid once done)
  std::vector<int64_t> ns;
  std::atomic<double> cut_w{std::numeric_limits<double>::infinity()};   // a pedal knot chained inside its run: the worker stops at it (the same test as the kept knots')
  double cut_tau = std::numeric_limits<double>::infinity();         // its knots kept: those before this
  int ai = 0;                      // its knots applied
  bool stale = false;
  bool bad = false;                // its first knot met a row or a size not its voice's (the voice was changed meanwhile): never applied
};



class Pool {                       // a few workers that run jobs 0..n-1 of one block with the caller
 public:
  void start(int n);
  void stop();
  void run(int njobs, const std::function<void(int)>& f);
  ~Pool() { stop(); }
  int size() const { return int(th_.size()); }
 private:
  std::vector<std::thread> th_;
  std::mutex m_;
  std::condition_variable cv_;
  std::atomic<int> next_{0}, busy_{0};
  uint64_t gen_ = 0;
  int njobs_ = 0;
  bool quit_ = false;
  const std::function<void(int)>* f_ = nullptr;
};

class Engine {
 public:
  ~Engine() { jobs_drain(); pool_.stop(); worker_stop(); }
  void load(const std::string& bundle_path);
  void configure(const EngineConfig& c);
  void reset();
  // live knobs (no reset): the output's gain and the room's level, dB
  void set_gain_db(float db) { cfg_.gain_db = db; }
  void set_room_tail(const std::string& bundle_path);   // another pair of tails (a bundle with room_tail [2, n])
  void load_paths(const std::string& bundle_path);      // a room of N paths (scratch/vst2/make_paths.py: tails [N, 2, L], each row's bus and turn per microphone); "" for the pair
  int paths() const { return npath_; }
  void use_paths(bool on) {                          // between the loaded paths and the plain pair (a reset: what sounds stops)
    const int n = plen_ > 0 ? int(ptails_.size() / (size_t(2) * plen_)) : 0;
    npath_ = on ? n : 0;
    reset();
  }
  void set_cores(int cores) {                       // 1: the audio thread alone (the engine as before); 2: one worker beside it, the loosely timed work as jobs with fixed apply
    EngineConfig c = cfg_;                            // times (ring_ahead, ped_delay 3, knots_ahead, knot_runs); a reset (what sounds stops)
    c.workers = cores > 1 ? 1 : 0; c.ring_ahead = cores > 1; c.ped_delay = cores > 1 ? 3 : 0; c.knots_ahead = cores > 1; c.knot_runs = cores > 1 && cores_runs_;
    configure(c);
  }
  bool cores_runs_ = false;                          // Cores 2 with the runs of knots ahead (fast damping): off (E-core excerpt 5: no gain in the worst block, cpu.txt)
  void set_prune(float thr, float floor) {           // pruning by audibility live: thr dB (0: off), the floor (dB, power re 1)
    cfg_.prune = thr > 0; cfg_.prune_thr = thr; cfg_.prune_floor = floor;
    if (!cfg_.prune) { std::fill(ngate_.begin(), ngate_.end(), char(1)); std::fill(rgate_.begin(), rgate_.end(), char(1)); }
  }
  void set_room_db(float db) { cfg_.room_db = db; room_gain_ = float(std::pow(10.0, db / 20.0)); }
  double sr() const { return sr_; }
  // events at a sample offset within the next block (0..BLK-1), in time order
  void note_on(int key, int vel, int offset);
  void note_off(int key, int offset);
  void control(int cc, int value, int offset);
  void all_off(int offset);
  // the next block: L, R [BLK]
  void process(float* L, float* R);
  // what sounds (for the checks)
  struct Stats { int voices = 0, rows = 0, sinusoids = 0, noise_groups = 0, dropped_rows = 0, dropped_voices = 0; double t_bank = 0, t_noise = 0, t_room = 0, t_ctl = 0; long long n_exact = 0, n_cheap = 0, n_ring = 0, n_strike = 0; double t_net = 0, t_rnet = 0, t_ringstep = 0, t_ringsyn = 0, t_noise_only = 0, t_events = 0, t_rsrc = 0, t_knock = 0, t_rrows = 0, t_start = 0, t_pedal = 0; long long pr_dec = 0, pr_sum[5] = {0, 0, 0, 0, 0}, pr_max[5] = {0, 0, 0, 0, 0}, pr_cut[5] = {0, 0, 0, 0, 0}; double t_prune = 0; double t_ctxnet = 0, ped_late_sum = 0, ped_late_max = 0, t_rnet_spread = 0; long long n_pedskip = 0, n_pedknot = 0, n_knot = 0, n_ctx = 0, n_rnet = 0, n_knock = 0, n_rrow = 0; };
  Stats stats() const;
  struct JobStats { long long ring_jobs = 0, ped_jobs = 0, ped_items = 0, worker_items = 0, caller_items = 0, waits = 0, ped_stale_made = 0, ped_stale_applied = 0;
                    long long planned_items = 0, chained = 0, run_knots = 0, bad_pieces = 0, bad_rows = 0; double worker_busy = 0, wait_s = 0, wait_max = 0, ped_lat_max = 0, ring_lat_max = 0, ped_lat_sum = 0; long long ped_lat_n = 0; std::vector<double> ped_lat; };
  JobStats job_stats() const;
  struct Knock { int64_t step; int key, vi; };
  struct RRow { alignas(32) float zr[LANES], zi[LANES], rr[LANES], ri[LANES], a[LANES], da[LANES], glr[LANES], gli[LANES], grr[LANES], gri[LANES], gx[LANES], xlr[LANES], xli[LANES], xrr[LANES], xri[LANES]; int n = 0; unsigned char pb[2][LANES], pnb[2], pbl[2][LANES], pmk[2][LANES]; };
  struct Msg { double t, te; float v; };
  struct RingJob : Job { int64_t ng = 0; float pv = 0, pv4 = 0; double dk[88]; std::vector<Knock> knocks; bool gated = false; std::vector<char> gate; double plim[64]; std::vector<int> reopen;
                         std::vector<RRow> rows; std::vector<double> A0, A1; bool wantA = false; bool used = false; };
  struct PedJob : Job { std::vector<Msg> sus; std::vector<double> dn, upc, rSn; double rdk[88], last_on[88]; std::vector<std::unique_ptr<PedItem>> items; double te = 0; int64_t sus_hi = 0; bool used = false, released = false; };

  void pin_worker(int cpu);         // the worker on one CPU (Windows), -1: anywhere
  int64_t now() const { return n_; }
  void clear_counts() { st_.pr_dec = 0; for (int i = 0; i < 5; ++i) st_.pr_sum[i] = st_.pr_max[i] = st_.pr_cut[i] = 0; }

 private:
  // the model
  Bundle B_;
  double sr_ = 24000;
  EngineConfig cfg_;
  struct Tab { std::vector<float> v; std::vector<int> s; const float* p(size_t o = 0) const { return v.data() + o; } float operator[](size_t i) const { return v[i]; } };
  Tab T(const char* name) const;
  std::vector<float> curve_kt_, late_s_, dk_, ped_knots_, oct_, noise_ks_, noise_ku_, body_kt_, edges_, vel_map_, vg_;
  std::vector<int> vel_ui_;
  double PIN_ = 8, RAMP_ = 0.05, TAU0_ = 5e-4, HOLD0_ = 0.035, FV_ = 1;
  Tab x_z_, x_tilt_, x_delay_, x_spd_, x_key_, x_ham_, x_spk_, x_cents_, x_strc_, sf_key_, sf_part_, sf_band_, sf_late_, h_sq_, h_cents_;
  Tab ped_body_, ped_phase_, ped_noise_, body_f_, body_rate_, tint_part_, tint_body_, tint_band_;
  std::vector<int> ncl_, p0_, nm_, mo_, has_law_, law_nh_, law_second_, mic_delay_;
  Tab mode_f_, mode_rate_, mode_rate_raw_, mode_shp_, part_n_, part_B_, part_fbar_, part_dmp_, part_ring_rate_, law_holds_, law_sl_, law_db_, law_rad_;
  Tab key_updelay_, key_slide_, key_gain_, curve_db_, curve_rad_, soft_lev_, soft_late_;
  Tab pk_ham_, pk_bon_, pk_tau_, pk_dn_, pk_bdb_s_, pk_bph_s_, pk_bdb_u_, pk_bph_u_, pk_bc_, pk_ns_, pk_nu_, pk_sband_;
  Tab mem_amp_, mem_w_, mem_lev_, mic_part_, mic_body_, mic_band_, room_send_, room_tail_;
  std::vector<double> sos_;        // [NB][3][6]
  int nv_ = 0, nvg_ = 0, NP_ = 0, NMODE_ = 0, NB_ = 27, NBODY_ = 48, NDK_ = 16, NHMAX_ = 7, NBS_ = 7, NKS_ = 11, NKU_ = 11, NK_ = 14;

  // the state
  int64_t n_ = 0;                  // the first sample of the next block
  std::mt19937_64 rng_;
  double urand() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng_); }
  std::vector<std::unique_ptr<Voice>> voices_;
  std::vector<Row> rows_;
  std::vector<int> free_rows_;
  int alloc_row();
  void free_row(int r);
  void free_row_v(Voice& v, int r);   // a voice's row: freed now, or held while a job holds the voice
  void unlend(Voice& v);              // a job lets the voice go (its held rows freed when none holds it)
  // the pedals: the sustain's messages (raw time, value) and as the damper follows them (delayed, rising)
  std::vector<Msg> sus_;
  float sus_now_ = 0, soft_now_ = 0;
  double sus_te_last_ = -1e9;
  bool key_down_[88] = {};
  int last_strike_[88];            // the newest voice of each key that is a strike (-1: none)
  // noise: per group (88 keys + the pedal's) its events
  struct NoiseEv { int64_t n0; const float* var; std::vector<float> scale; int nk; const float* knots; bool strike; std::vector<float> own; };
  struct NoiseGroup { std::vector<NoiseEv> ev; };
  std::vector<NoiseGroup> ngr_;
  std::vector<double> nbuf_[3];    // [NB][BLK + 128] band inputs (L, R, room feed) on a ring of the next samples (the delays)
  std::vector<double> sosz_;       // [3][NB][3][2] filter states
  // output rings (the microphones' delays)
  static constexpr int RING = 256;
  std::vector<float> outL_, outR_, feed_, feedR_;
  std::vector<std::complex<float>> Hs_[2];   // room_turn: each tail's whole-length spectrum
  int Hn_ = 0;
  void turn_gains(double f, double dr, double di, int dl, double sq, int c, float& gr, float& gi) const;
  std::vector<float> gX2_;
  std::unique_ptr<Convolver> convL_, convR_;
  float room_gain_ = 1;
  Stats st_;
  uint64_t xs_ = 88172645463325252ull;
  inline float wnoise();

  // the parts
  void start_strike(int key, int vel, double t);
  void key_up(int key, double t);
  void pedal_message(double t, float v);
  void body_event(int kind, int key, int vi, double t, double gain_db, int pedal_dir, float q);
  void noise_event(int group, double t, const float* var, int nk, const float* knots, const std::vector<float>& scale, bool strike);
  void knot(Voice& v, int64_t n);
  void plan_next(Voice& v);
  void envelope_at(Voice& v, double tau, std::vector<double>& E, std::vector<double>& P, bool advance);
  void anchor(Voice& v, int64_t n);
  void insert_knot(Voice& v, double t_abs);
  double contact(float pv, int key, double fp) const;
  void hold_weights(Voice& v, double hold);
  void hold_rule(Voice& v, double t);
  void render_bank(int64_t n0, int len);
  void bank_group(int gk, int64_t n0, int len);
  Pool pool_;
  std::mutex free_m_;
  std::vector<std::vector<Voice*>> by_;
  std::vector<float> gL_, gR_, gX_;
  std::vector<char> gUsed_;
  std::vector<int> jobs_;
  void render_noise(int64_t n0);
  // the ring (spec_maestro.Ring): every string partial's energy on a 10 ms grid, one sinusoid each
  std::vector<int> rpa_, rpb_, ring_fj_, kof_;
  Tab ring_way_, ring_way0_, ring_rate_, ring_rho_, ring_damp_, ring_fu_, ring_oct_, ring_kg_, ring_ks_, ring_kk_, ring_kp_, ring_kg0_, ring_ks0_, ring_kk0_, ring_kp0_, ring_knock_, mic_part_raw_;
  std::vector<double> rSn_;        // the sources' power without the struck network (the context's inputs read it)
  std::vector<double> rE_, rA0_, rA1_, rS_, rIn_, rI0_, rf_, rph_;
  std::vector<Knock> knocks_;
  std::vector<RRow> rrows_;
  int64_t ring_next_ = 0;          // the grid's next step (sample)
  void ring_step(int64_t ng);
  void render_ring(int64_t n0);
  double contact_flat(float pv, int key) const;
  // the struck context network
  std::vector<float> net_, key_vec_, rnet_, rnet0_;
  std::vector<double> rnf_;        // [partials][4] the ring network's factors: intake, decay (learnt), intake, decay (start)
  long long ring_count_ = 0;
  void ring_net_eval(float pv, float pv4, const double* dk, double fi, int phase);
  void ring_net_lanes(size_t a, size_t b);   // evaluates queued lanes a..b-1 and sets their factors
  std::vector<float> rqX_;         // the ring network's queued lanes: inputs [lane][21][8], partials [lane][8] (-1: none), which network
  std::vector<int> rqP_;
  std::vector<char> rqW_;
  size_t rq_n_ = 0, rq_done_ = 0, rq_chunk_ = 0;
  std::vector<double> rTintE_, rRho_;   // per string partial: exp of its colour, its damped decay rate (both fixed)
  std::vector<std::vector<std::pair<int, float>>> partners_;
  double last_on_[88];
  double rdk_[88];
  std::vector<double> dn_t_, upc_t_;
  void context(Voice& v, double tau, bool first);
  float pedal_raw(double t) const;
  void cull();
  // jobs (EngineConfig::workers, ring_ahead, ped_delay)
  std::thread wth_;
  std::mutex wm_;
  std::condition_variable wcv_;
  bool wquit_ = false;
  std::vector<Job*> wq_;
  int wcpu_ = -1;
  Stats wst_;                       // the worker's own (its times; the counts of what it made)
  Stats ast_;                       // the caller's job work (workers 0, or pieces the worker had not taken)
  std::atomic<long long> w_items_{0};
  std::atomic<long long> bad_pieces_{0}, bad_rows_{0};   // pieces that met a size or (bad_rows_) a row not their voice's: an assert (with the rows pinned it must stay 0)
  std::atomic<double> w_busy_{0};
  JobStats js_;
  RingJob rjob_[2];
  int rjob_i_ = -1;                 // the ring job in flight (-1: none)
  std::vector<std::unique_ptr<PedJob>> pjobs_;
  std::vector<PedJob*> pnew_;       // made by events before this block, not yet given out (workers 0: done at the block's start)
  std::vector<double> pA0_, pA1_;   // ring_ahead: the ringing partials' amplitudes as heard (the pruning reads them)
  void worker_start();
  void worker_stop();
  void worker_main();
  void job_submit(Job& j);
  void job_complete(Job& j);
  void job_run(Job& j, int i);
  void jobs_drain();
  void ring_src(int64_t ng);
  void ring_job_run(RingJob& J);
  void ped_item_run(PedJob& J, PedItem& it);
  void ped_apply(Voice& v, PedItem& it, int i);
  int ped_kept(const PedItem& it) const;
  bool ped_sizes_ok(const Voice& w) const;
  PedJob* ped_job_new(double te);
  PedItem* ped_item_new(PedJob& J, int& n, Voice* w, double want);
  void ped_jobs_due();
  Stats& S();
  // the room of N paths (pianonn/live.py r16: Live.make_table, ring_paths, reverb)
  int npath_ = 0, plen_ = 0;
  std::vector<float> ptails_, pst_, pbt_, prt_;     // tails [N][2][L]; turns (re, im) of strikes [2][NP][8], body [2][89][48], ring [2][NP]
  size_t rfo_ = 0;                  // the ring's paths' offset for the file in use
  std::vector<int> psb_, pbb_, prb_;                // buses, the same
  std::unique_ptr<Convolver> convP_[2];
  std::vector<float> pacc_, feedB_;                 // [2][N][BLK * 8] a block's lanes by bus; [2][N][RING] the buses' feed
  std::vector<char> pused_;
  std::vector<int> rorder_;         // the string partials in the order of their buses (a ring row's lanes then share them)
  void order_rows(Voice& v);
  void row_paths(Row& r, const int* bus0, const int* bus1, const float* t0, const float* t1, int stride, double sx);
  // pruning
  std::vector<double> nshare_;     // [NB] each band filter's power for unit white noise
  std::vector<double> nlev_;       // [89][NB] each noise group's band power now (variance times share)
  std::vector<char> ngate_, rgate_;   // noise [89][NB], ring [partials]: 1 sounding, 0 gated
  std::vector<signed char> rband_; // the ring partials' bands
  double plim_[64] = {};           // the last decision's limit per band (power)
  int band_of(double f) const;
  void prune_decide();
};

}  // namespace pn

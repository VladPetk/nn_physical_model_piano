#include "Engine.h"
#include <array>

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#endif

namespace pn {

static const double INF = std::numeric_limits<double>::infinity();
static const double LN10_20 = std::log(10.0) / 20.0, LN10_10 = std::log(10.0) / 10.0, TWO_PI = 2.0 * M_PI;

Engine::Tab Engine::T(const char* name) const {
  const Array& a = B_.get(name);
  Tab t;
  t.v.assign(a.d.begin(), a.d.end());
  t.s = a.shape;
  return t;
}

static std::vector<float> vecf(const Array& a) { return std::vector<float>(a.d.begin(), a.d.end()); }
static std::vector<int> veci(const Array& a) {
  std::vector<int> o(a.d.size());
  for (size_t i = 0; i < o.size(); ++i) o[i] = int(a.d[i]);
  return o;
}

void Engine::load(const std::string& path) {
  B_.load(path);
  sr_ = B_.scalar("sr");
  curve_kt_ = vecf(B_.get("curve_kt"));
  late_s_ = vecf(B_.get("late_s"));
  dk_ = vecf(B_.get("law_dk"));
  ped_knots_ = vecf(B_.get("ped_knots"));
  oct_ = vecf(B_.get("oct"));
  noise_ks_ = vecf(B_.get("noise_ks"));
  noise_ku_ = vecf(B_.get("noise_ku"));
  body_kt_ = vecf(B_.get("body_kt"));
  edges_ = vecf(B_.get("noise_edges"));
  vel_map_ = vecf(B_.get("vel_map"));
  vel_ui_ = veci(B_.get("vel_ui"));
  vg_ = vecf(B_.get("vg"));
  const Array& c = B_.get("consts");
  PIN_ = c[0]; RAMP_ = c[1]; TAU0_ = c[2]; HOLD0_ = c[3]; FV_ = c[4];
  x_z_ = T("x_z"); x_tilt_ = T("x_tilt"); x_delay_ = T("x_delay"); x_spd_ = T("x_spd"); x_key_ = T("x_key"); x_ham_ = T("x_ham"); x_spk_ = T("x_spk");
  x_cents_ = T("x_cents"); x_strc_ = T("x_strc");
  sf_key_ = T("sf_key"); sf_part_ = T("sf_part"); sf_band_ = T("sf_band"); sf_late_ = T("sf_late"); h_sq_ = T("h_sq"); h_cents_ = T("h_cents");
  ped_body_ = T("ped_body"); ped_phase_ = T("ped_phase"); ped_noise_ = T("ped_noise"); body_f_ = T("body_f"); body_rate_ = T("body_rate");
  ncl_ = veci(B_.get("ncl")); p0_ = veci(B_.get("p0")); nm_ = veci(B_.get("nm")); mo_ = veci(B_.get("mo")); has_law_ = veci(B_.get("has_law"));
  law_nh_ = veci(B_.get("law_nh")); law_second_ = veci(B_.get("law_second")); mic_delay_ = veci(B_.get("mic_delay"));
  mode_f_ = T("mode_f"); mode_rate_ = T("mode_rate"); mode_rate_raw_ = T("mode_rate_raw"); mode_shp_ = T("mode_shp"); part_n_ = T("part_n"); part_B_ = T("part_B"); part_fbar_ = T("part_fbar"); part_dmp_ = T("part_dmp");
  part_ring_rate_ = T("part_ring_rate"); law_holds_ = T("law_holds"); law_sl_ = T("law_short_long"); law_db_ = T("law_db"); law_rad_ = T("law_rad");
  key_updelay_ = T("key_updelay"); key_slide_ = T("key_slide"); key_gain_ = T("key_gain"); curve_db_ = T("curve_db"); curve_rad_ = T("curve_rad");
  soft_lev_ = T("soft_lev"); soft_late_ = T("soft_late");
  pk_ham_ = T("pk_ham"); pk_bon_ = T("pk_bon"); pk_tau_ = T("pk_tau"); pk_dn_ = T("pk_dn"); pk_bdb_s_ = T("pk_bdb_s"); pk_bph_s_ = T("pk_bph_s");
  pk_bdb_u_ = T("pk_bdb_u"); pk_bph_u_ = T("pk_bph_u"); pk_bc_ = T("pk_bc"); pk_ns_ = T("pk_ns"); pk_nu_ = T("pk_nu"); pk_sband_ = T("pk_sband");
  mem_amp_ = T("mem_amp"); mem_w_ = T("mem_w"); mem_lev_ = T("mem_lev"); mic_part_ = T("mic_part"); mic_body_ = T("mic_body"); mic_band_ = T("mic_band");
  room_send_ = T("room_send"); room_tail_ = T("room_tail");
  sos_ = B_.get("band_sos").d;
  {                                                   // each band filter's power for unit white noise: its impulse response's energy
    const int nb = int(sos_.size() / 18);
    nshare_.assign(nb, 0.0);
    for (int b = 0; b < nb; ++b) {
      double z[6] = {0, 0, 0, 0, 0, 0}, e = 0;
      for (int j = 0; j < (1 << 17); ++j) {
        double y = j == 0 ? 1.0 : 0.0;
        for (int q = 0; q < 3; ++q) {
          const double* c = sos_.data() + size_t(b) * 18 + 6 * q;
          double out = c[0] * y + z[2 * q];
          z[2 * q] = c[1] * y - c[4] * out + z[2 * q + 1];
          z[2 * q + 1] = c[2] * y - c[5] * out;
          y = out;
        }
        e += y * y;
      }
      nshare_[b] = e;
    }
  }
  if (B_.has("ring_pa")) {
    rpa_ = veci(B_.get("ring_pa")); rpb_ = veci(B_.get("ring_pb")); ring_fj_ = veci(B_.get("ring_fj"));
    ring_way_ = T("ring_way"); ring_way0_ = T("ring_way0"); ring_rate_ = T("ring_rate"); ring_rho_ = T("ring_rho"); ring_damp_ = T("ring_damp");
    ring_fu_ = T("ring_fu"); ring_oct_ = T("ring_oct"); ring_kg_ = T("ring_kg"); ring_ks_ = T("ring_ks"); ring_kk_ = T("ring_kk"); ring_kp_ = T("ring_kp");
    ring_kg0_ = T("ring_kg0"); ring_ks0_ = T("ring_ks0"); ring_kk0_ = T("ring_kk0"); ring_kp0_ = T("ring_kp0"); ring_knock_ = T("ring_knock");
  }
  mic_part_raw_ = T("mic_part_raw");
  net_ = vecf(B_.get("net_struck"));
  rnet_ = vecf(B_.get("net_ring")); rnet0_ = vecf(B_.get("net_ring0"));
  key_vec_ = vecf(B_.get("key_vec"));
  if (B_.has("ring_gap")) {
    const Array& gp = B_.get("ring_gap");
    partners_.assign(p0_.back(), {});
    for (size_t c = 0; c < rpa_.size(); ++c) partners_[rpa_[c]].push_back({rpb_[c], float(gp[c])});
  }
  for (int f = 0; f < 3; ++f) {                       // the recording side's colour, file by file
    std::string q = std::to_string(f);
    for (auto [nm, tab] : {std::pair<const char*, Tab*>{"tint_part_", &tint_part_}, {"tint_body_", &tint_body_}, {"tint_band_", &tint_band_}}) {
      Tab t = T((std::string(nm) + q).c_str());
      tab->v.insert(tab->v.end(), t.v.begin(), t.v.end());
    }
  }
  nv_ = curve_db_.s[0]; NP_ = curve_db_.s[1]; NK_ = curve_db_.s[2]; nvg_ = int(vg_.size()); NMODE_ = mem_amp_.s[2];
  NB_ = int(edges_.size()) - 1; NBODY_ = int(body_f_.v.size()); NDK_ = int(dk_.size()); NHMAX_ = law_db_.s[1]; NBS_ = pk_sband_.s[2];
  NKS_ = pk_ns_.s[3]; NKU_ = pk_nu_.s[3];
  kof_.assign(p0_.back(), 0);
  for (int k = 0; k < 88; ++k) for (int p = p0_[k]; p < p0_[k + 1]; ++p) kof_[p] = k;
  configure(cfg_);
}

void Engine::set_room_tail(const std::string& path) {
  Bundle b;
  b.load(path);
  const Array& a = b.get("room_tail");
  room_tail_.v.assign(a.d.begin(), a.d.end());
  room_tail_.s = a.shape;
  reset();
}

void Engine::load_paths(const std::string& path) {
  npath_ = 0;
  if (!path.empty()) {
    Bundle b;
    b.load(path);
    const Array& H = b.get("path_tails");
    npath_ = H.dim(0); plen_ = H.dim(2);
    ptails_.assign(H.d.begin(), H.d.end());
    auto I = [&](const char* n) { const Array& a = b.get(n); return std::vector<int>(a.d.begin(), a.d.end()); };
    auto F = [&](const char* n) { const Array& a = b.get(n); return std::vector<float>(a.d.begin(), a.d.end()); };
    psb_ = I("path_strike_bus"); pbb_ = I("path_body_bus"); prb_ = I("path_ring_bus");
    pst_ = F("path_strike_turn"); pbt_ = F("path_body_turn"); prt_ = F("path_ring_turn");
  }
  reset();
}

// a row's feed into the N paths: lane l of microphone c goes to bus[c][l * stride] with the turn t[c] (re, im), times sx; the buses' lane lists
void Engine::row_paths(Row& r, const int* bus0, const int* bus1, const float* t0, const float* t1, int stride, double sx) {
  const int* bs[2] = {bus0, bus1};
  const float* ts[2] = {t0, t1};
  for (int c = 0; c < 2; ++c) {
    r.pnb[c] = 0;
    for (int l = 0; l < r.n; ++l) {
      const int b = bs[c][l * stride];
      const float tr = ts[c][2 * l * stride], ti = ts[c][2 * l * stride + 1];
      if (c == 0) { r.gx[l] = float(sx * tr); r.xli[l] = float(sx * ti); } else { r.xrr[l] = float(sx * tr); r.xri[l] = float(sx * ti); }
      int q = 0;
      while (q < r.pnb[c] && r.pbl[c][q] != b) ++q;
      if (q == r.pnb[c]) { r.pbl[c][q] = (unsigned char)b; r.pmk[c][q] = 0; ++r.pnb[c]; }
      r.pmk[c][q] |= (unsigned char)(1u << l);
    }
  }
}

void Engine::order_rows(Voice& v) {
  v.border.resize(v.rows.size());
  for (size_t q = 0; q < v.rows.size(); ++q) v.border[q] = int(q);
  auto key = [&](int q) { const int ri = v.rows[q]; if (ri < 0) return 1 << 20; const Row& r = rows_[ri]; return r.pnb[0] == 1 && r.pnb[1] == 1 ? r.pbl[0][0] * 64 + r.pbl[1][0] : 1 << 19; };
  std::stable_sort(v.border.begin(), v.border.end(), [&](int a, int b) { return key(a) < key(b); });
}

static bool g_fast_tanh = true;     // the networks' tanh (EngineConfig::fast_tanh)

// jobs: what a piece of a job reads and where it puts its counts, on the thread that does it
static thread_local const Engine::PedJob* tl_pj = nullptr;   // a pedal job's world as at its message (the pedal, the ring's sources, ...), read instead of the engine's
static thread_local std::vector<StRow>* tl_stage = nullptr;  // where a job's knot puts its rows' re-anchoring (nullptr: on the rows)
static thread_local Engine::Stats* tl_st = nullptr;          // a job's counts and times (nullptr: the engine's)
Engine::Stats& Engine::S() { return tl_st ? *tl_st : st_; }
static FILE* g_ktrace = getenv("PN_KTRACE") ? std::fopen(getenv("PN_KTRACE"), "w") : nullptr;   // a check: every knot from PN_KTRACE_FROM (samples) on, made ahead or not
static const long long g_kt_from = getenv("PN_KTRACE_FROM") ? atoll(getenv("PN_KTRACE_FROM")) : 0;
static const bool g_nan = getenv("PN_NANCHECK") != nullptr;   // a check: the first non-finite numbers a job makes or the audio thread applies
static int g_nan_shown = 0;
static bool all_fin(const std::vector<double>& x) { for (double a : x) if (!std::isfinite(a)) return false; return true; }
static bool all_fin(const float* x, int n) { for (int i = 0; i < n; ++i) if (!std::isfinite(x[i])) return false; return true; }
static thread_local bool tl_worker = false;                  // this thread is the worker
static thread_local const void* tl_owner = nullptr;          // inside a job's knot: the live voice it is for (its rows must still be that voice's)
static thread_local bool tl_bad = false;                     // a job's knot met a row or a size not its voice's
static double wall_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void Engine::configure(const EngineConfig& c) {
  jobs_drain();
  cfg_ = c;
  g_fast_tanh = cfg_.fast_tanh;
  room_gain_ = float(std::pow(10.0, cfg_.room_db / 20.0));
  if (cfg_.workers > 0) worker_start(); else worker_stop();
  reset();
}

// ---------------------------------------------------------------- the worker: one thread beside the caller's, taking the queued job due first, piece by piece
void Engine::worker_start() {
  if (wth_.joinable()) return;
  wquit_ = false;
  wth_ = std::thread([this] { worker_main(); });
#ifdef _WIN32
  SetThreadPriority((HANDLE)wth_.native_handle(), THREAD_PRIORITY_HIGHEST);
  if (wcpu_ >= 0) SetThreadAffinityMask((HANDLE)wth_.native_handle(), DWORD_PTR(1) << wcpu_);
#endif
}

void Engine::pin_worker(int cpu) {
  wcpu_ = cpu;
#ifdef _WIN32
  if (wth_.joinable() && cpu >= 0) SetThreadAffinityMask((HANDLE)wth_.native_handle(), DWORD_PTR(1) << cpu);
#endif
}

void Engine::worker_stop() {
  if (!wth_.joinable()) return;
  { std::lock_guard<std::mutex> l(wm_); wquit_ = true; }
  wcv_.notify_all();
  wth_.join();
}

void Engine::worker_main() {
  _mm_setcsr(_mm_getcsr() | 0x8040);                 // as the caller's blocks: flush to zero, denormals as zero
  tl_st = &wst_;
  tl_worker = true;
  uint64_t jx = 0x9E3779B97F4A7C15ull ^ (cfg_.worker_jitter_seed * 0xD1B54A32D192ED03ull) ^ uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
  for (;;) {
    Job* j = nullptr;
    {
      std::unique_lock<std::mutex> l(wm_);
      wcv_.wait(l, [&] { if (wquit_) return true; for (Job* q : wq_) if (q->open) return true; return false; });
      if (wquit_) return;
      for (Job* q : wq_) if (q->open && (!j || q->due < j->due)) j = q;
      j->users.fetch_add(1);
    }
    for (;;) {
      const int i = j->next.fetch_add(1);
      if (i >= j->n) break;
      if (cfg_.worker_sleep_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(cfg_.worker_sleep_us));
      if (cfg_.worker_jitter_us > 0) {                // a random wait one piece in 16 (spun: exact at any length)
        jx ^= jx >> 12; jx ^= jx << 25; jx ^= jx >> 27; const uint64_t z = jx * 2685821657736338717ull;
        if ((z >> 60) == 0) {
          const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(int64_t((z >> 20) % uint64_t(cfg_.worker_jitter_us + 1)));
          while (std::chrono::steady_clock::now() < until) _mm_pause();
        }
      }
      const auto a = std::chrono::steady_clock::now();
      job_run(*j, i);
      w_busy_.store(w_busy_.load() + std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
      w_items_.fetch_add(1);
      j->by_worker.fetch_add(1);
      if (j->ndone.fetch_add(1) + 1 == j->n) j->t_done = wall_now();
    }
    { std::lock_guard<std::mutex> l(wm_); j->open = false; j->users.fetch_sub(1); }
  }
}

void Engine::job_submit(Job& j) {
  j.next = 0; j.ndone = 0; j.users = 0; j.by_worker = 0; j.t_made = wall_now(); j.t_done = 0; j.completed = false;
  static const bool defer2 = getenv("PN_DEFER2") != nullptr;   // a check (workers 0): every job done at its apply time instead of when made
  if (!wth_.joinable() && defer2) return;
  if (!wth_.joinable()) {                              // workers 0: the caller does it now
    for (int i = 0; i < j.n; ++i) job_run(j, i);
    j.next = j.n; j.ndone = j.n; j.t_done = wall_now();
    return;
  }
  { std::lock_guard<std::mutex> l(wm_); j.open = j.n > 0; wq_.push_back(&j); }
  wcv_.notify_one();
}

void Engine::job_complete(Job& j) {                   // at its apply time: the pieces not taken the caller does, then it waits for those under way
  if (j.completed) return;
  j.completed = true;
  if (wth_.joinable()) {                               // closed first: once out of the queue no worker can take it up, so the wait below sees every user
    std::lock_guard<std::mutex> l(wm_);
    wq_.erase(std::remove(wq_.begin(), wq_.end(), &j), wq_.end());
    j.open = false;
  }
  int took = 0;
  for (;;) {
    const int i = j.next.fetch_add(1);
    if (i >= j.n) break;
    job_run(j, i);
    if (j.ndone.fetch_add(1) + 1 == j.n) j.t_done = wall_now();
    ++took;
  }
  js_.caller_items += took;
  if (j.ndone.load() < j.n || j.users.load() > 0) {
    const auto a = std::chrono::steady_clock::now();
    while (j.ndone.load() < j.n || j.users.load() > 0) _mm_pause();
    const double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
    js_.waits++; js_.wait_s += d; js_.wait_max = std::max(js_.wait_max, d);
  }
  const double lat = j.t_done - j.t_made;
  if (j.kind == 0) js_.ring_lat_max = std::max(js_.ring_lat_max, lat);
  else { js_.ped_lat_max = std::max(js_.ped_lat_max, lat); js_.ped_lat_sum += lat; js_.ped_lat_n++; if (js_.ped_lat.size() < 100000) js_.ped_lat.push_back(lat); }
}

void Engine::job_run(Job& j, int i) {
  Stats* keep = tl_st;
  if (!tl_st) tl_st = &ast_;                           // the caller's job work, apart from its own parts
  if (j.kind == 0) ring_job_run(static_cast<RingJob&>(j));
  else { PedJob& J = static_cast<PedJob&>(j); ped_item_run(J, *J.items[i]); }
  tl_st = keep;
}

void Engine::jobs_drain() {                            // every job in flight finished and let go (before a reset)
  if (rjob_i_ >= 0) { job_complete(rjob_[rjob_i_]); rjob_[rjob_i_].used = false; rjob_i_ = -1; }
  for (PedJob* J : pnew_) { J->next = J->n; J->ndone = J->n; }
  pnew_.clear();
  for (auto& J : pjobs_) {
    if (!J->used) continue;
    job_complete(*J);
  }
  for (auto& J : pjobs_) {
    if (!J->used) continue;
    for (int i = 0; i < J->n; ++i) { PedItem& it = *J->items[i]; if (it.v) { it.v->pj = nullptr; unlend(*it.v); it.v = nullptr; } it.refs = 0; }
    J->used = false; J->released = false;
  }
  std::lock_guard<std::mutex> l(wm_);
  wq_.clear();
}

Engine::JobStats Engine::job_stats() const {
  JobStats j = js_;
  j.worker_items = w_items_.load(); j.worker_busy = w_busy_.load(); j.bad_pieces = bad_pieces_.load(); j.bad_rows = bad_rows_.load();
  return j;
}

// a voice's knot made ahead on its copy: the world as at the job's making, the rows' re-anchoring into the piece's own list; knot_runs: then its next knots, on
static void copy_knot_state(Voice& w, const Voice& v) {
  w.kind = v.kind; w.key = v.key; w.vel = v.vel; w.vi = v.vi; w.vg = v.vg; w.group = v.group; w.on = v.on; w.t0 = v.t0;
  w.up = v.up; w.land = v.land; w.press = v.press; w.damped = v.damped; w.landed = v.landed; w.q = v.q;
  w.rows = v.rows; w.fixed = v.fixed; w.ifix = v.ifix;
  w.tau_i = v.tau_i; w.tau_n = v.tau_n; w.n_next = v.n_next;
  w.C = v.C; w.crate = v.crate; w.mid = v.mid; w.hj[0] = v.hj[0]; w.hj[1] = v.hj[1]; w.hw[0] = v.hw[0]; w.hw[1] = v.hw[1]; w.st_ham = v.st_ham;
  w.E0 = v.E0; w.P0 = v.P0; w.E1 = v.E1; w.P1 = v.P1; w.bc = v.bc; w.tau_twin = v.tau_twin;
  w.dl = v.dl; w.phi = v.phi; w.psi = v.psi; w.D = v.D; w.K = v.K; w.old = v.old; w.pre1 = v.pre1;
  w.ped_te = v.ped_te; w.pk_last = v.pk_last; w.last_exact = v.last_exact; w.dead = false; w.pj = nullptr;
}

int Engine::ped_kept(const PedItem& it) const {       // its knots kept: those before a pedal knot chained inside its run (valid once done)
  int k = 0;
  while (k < int(it.taus.size()) && it.taus[k] < it.cut_tau) ++k;
  return k;
}

void Engine::ped_item_run(PedJob& J, PedItem& it) {
  static const bool no_owner = getenv("PN_NOOWNER") != nullptr;   // a check: the rows' owner test off (the heap overflow of 2026-12-19 back)
  const int RM = cfg_.knot_runs ? std::max(1, cfg_.run_max) : 1;
  if (int(it.ws.size()) < RM) { it.ws.resize(RM); it.sts.resize(RM); }
  it.taus.clear(); it.ns.clear();
  Voice& w = it.ws[0];
  if (it.src) {                                       // the knot before it is made ahead too: from that one's result (its last knot before this one), with the knots inserted since
    PedItem& sp = *it.src;
    if (!tl_worker && !sp.done.load(std::memory_order_acquire)) job_complete(*reinterpret_cast<PedJob*>(sp.job));   // the caller: its source's job first (else it would wait on itself)
    while (!sp.done.load(std::memory_order_acquire)) _mm_pause();
    int k = 0;
    while (k < int(sp.taus.size()) && sp.taus[k] < it.tau) ++k;
    const Voice& v = sp.ws[std::max(k, 1) - 1];
    copy_knot_state(w, v);
    w.pending = v.pending;
    for (double x : it.pending)
      if (x > v.tau_i + 1e-9 && std::find(w.pending.begin(), w.pending.end(), x) == w.pending.end()) w.pending.insert(std::lower_bound(w.pending.begin(), w.pending.end(), x), x);
    if (sp.bad || k == 0) it.bad = true;
    sp.refs.fetch_sub(1, std::memory_order_release);
  } else {
    copy_knot_state(w, *it.v);
    w.ifix = it.ifix; w.pending = it.pending;         // the pending knots as made (an event may insert more meanwhile: they are merged at the apply)
  }
  w.tau_n = it.tau; w.n_next = it.n;
  if (!ped_sizes_ok(w)) it.bad = true;
  const int64_t gap = int64_t(cfg_.ped_delay) * BLK + BLK;
  for (int i = 0; !it.bad; ++i) {
    it.sts[i].clear();
    const int64_t nk = it.ws[i].n_next;               // the knot's sample (its own: the run's next)
    tl_pj = &J; tl_stage = &it.sts[i]; tl_owner = no_owner ? nullptr : it.v; tl_bad = false;
    knot(it.ws[i], nk);
    tl_pj = nullptr; tl_stage = nullptr; tl_owner = nullptr;
    if (tl_bad) { bad_rows_.fetch_add(1); if (i == 0) it.bad = true; break; }  // a knot that met rows not its voice's: the run ends before it
    it.taus.push_back(it.ws[i].tau_i); it.ns.push_back(nk);
    const int64_t nn = it.ws[i].n_next;
    if (i + 1 >= RM || it.ws[i].dead || nn >= it.ns[i] + gap || !(it.ws[i].tau_n < it.cut_w.load(std::memory_order_acquire))) break;
    copy_knot_state(it.ws[i + 1], it.ws[i]);
    it.ws[i + 1].pending = it.ws[i].pending;
  }
  if (it.bad) bad_pieces_.fetch_add(1);
  it.done.store(1, std::memory_order_release);
}

bool Engine::ped_sizes_ok(const Voice& w) const {    // the copy's per-partial numbers all of its key's length (a copy of a voice changed meanwhile may not be)
  const size_t n = size_t(ncl_[w.key]);
  if (w.kind != 0) return false;
  for (const std::vector<double>* x : {&w.C, &w.crate, &w.E0, &w.P0, &w.E1, &w.P1, &w.dl, &w.phi, &w.psi, &w.D, &w.K})
    if (x->size() != n) return false;
  return w.old.empty() || w.old.size() >= n;
}

void Engine::ped_apply(Voice& v, PedItem& it, int i) {   // at its knot i: the copy's state into the voice, the rows re-anchored as made
  Voice& w = it.ws[i];
  if (g_nan && g_nan_shown < 20) {
    const char* bad = !all_fin(w.E0) ? "E0" : !all_fin(w.E1) ? "E1" : !all_fin(w.P0) ? "P0" : !all_fin(w.P1) ? "P1" : !all_fin(w.C) ? "C" : !all_fin(w.D) ? "D" : !all_fin(w.phi) ? "phi" : !all_fin(w.psi) ? "psi" : nullptr;
    int br = -1;
    for (size_t q = 0; q < it.sts[i].size() && !bad; ++q) { const StRow& o = it.sts[i][q]; if (o.op != 1 && !(all_fin(o.zr, LANES) && all_fin(o.zi, LANES) && all_fin(o.rr, LANES) && all_fin(o.ri_, LANES))) { bad = "staged row"; br = int(q); } }
    if (bad) { ++g_nan_shown; std::fprintf(stderr, "NAN apply n %lld: %s of a piece for key %d on %.6f knot %d tau %.6f src %d (voice touch %u; inputs: tau_i %.6f, E0 fin %d D fin %d, crate fin %d) row %d\n", (long long)n_, bad, v.key + 21, v.on, i, it.taus[i], it.src != nullptr, v.touch, v.tau_i, int(all_fin(v.E0)), int(all_fin(v.D)), int(all_fin(v.crate)), br); }
  }
  // the knots inserted by events since the piece was made: into its pending, cutting its segment as insert_knot does
  double tn = w.tau_n;
  int64_t nn = w.n_next;
  static thread_local std::vector<double> pend;
  pend = w.pending;
  for (double x : v.pending)
    if (x > w.tau_i + 1e-9 && std::find(pend.begin(), pend.end(), x) == pend.end()) {
      pend.insert(std::lower_bound(pend.begin(), pend.end(), x), x);
      if (x < tn) { tn = x; nn = int64_t(std::ceil((w.t0 + x) * sr_ - 1e-6)); }
    }
  // copied, never swapped: a piece chained later may still copy from this knot's result
  v.C = w.C; v.crate = w.crate; v.D = w.D; v.E0 = w.E0; v.P0 = w.P0; v.E1 = w.E1; v.P1 = w.P1; v.K = w.K; v.dl = w.dl; v.phi = w.phi; v.psi = w.psi; v.pre1 = w.pre1;
  v.pending.swap(pend);
  static const bool e1bug = getenv("PN_E1BUG") != nullptr;   // a check: the bug put back (the cut segment's end left at the far knot)
  if (!e1bug && tn < w.tau_n && w.tau_n > w.tau_i) {             // the segment cut: its end where the rows' line is then (the ring's sources read E1 at tau_n)
    const double f = (tn - w.tau_i) / (w.tau_n - w.tau_i);
    for (size_t c = 0; c < v.E1.size() && c < v.E0.size(); ++c) { v.E1[c] = v.E0[c] + (v.E1[c] - v.E0[c]) * f; v.P1[c] = v.P0[c] + (v.P1[c] - v.P0[c]) * f; }
  }
  v.pk_last = w.pk_last; v.tau_i = w.tau_i; v.tau_n = tn; v.n_next = nn; v.ifix = w.ifix; v.last_exact = w.last_exact;
  v.hj[0] = w.hj[0]; v.hj[1] = w.hj[1]; v.hw[0] = w.hw[0]; v.hw[1] = w.hw[1];
  for (const StRow& sr : it.sts[i]) {
    Row& r = rows_[sr.ri];
    if (sr.op == 1) { free_row_v(v, sr.ri); v.rows[sr.q] = -1; continue; }
    if (sr.op == 3) {
      std::memcpy(r.zr, sr.zr, sizeof(r.zr)); std::memcpy(r.zi, sr.zi, sizeof(r.zi));
      std::memcpy(r.br, sr.br, sizeof(r.br)); std::memcpy(r.bi, sr.bi, sizeof(r.bi));
    }
    std::memcpy(r.rr, sr.rr, sizeof(r.rr)); std::memcpy(r.ri, sr.ri_, sizeof(r.ri));
  }
  v.dead = w.dead;
  v.touch++;
}

void Engine::reset() {
  jobs_drain();
  n_ = 0;
  rng_.seed(cfg_.seed);
  xs_ = 88172645463325252ull ^ (cfg_.seed * 0x9E3779B97F4A7C15ull);
  voices_.clear();
  rows_.assign(std::max(cfg_.max_rows + 512, 1024), Row());
  free_rows_.clear();
  for (int i = int(rows_.size()) - 1; i >= 0; --i) free_rows_.push_back(i);
  sus_.clear();
  sus_.push_back({-1e9, -1e9, 0.0f});
  sus_now_ = soft_now_ = 0;
  sus_te_last_ = -1e9;
  for (int k = 0; k < 88; ++k) { key_down_[k] = false; last_strike_[k] = -1; }
  ngr_.assign(89, NoiseGroup());
  for (auto& b : nbuf_) b.assign(size_t(NB_) * RING, 0.0);
  sosz_.assign(size_t(3) * NB_ * 3 * 2, 0.0);
  outL_.assign(RING, 0.0f); outR_.assign(RING, 0.0f); feed_.assign(RING, 0.0f); feedR_.assign(RING, 0.0f);
  if (B_.has("room_tail")) {
    int L = room_tail_.s[1];
    std::vector<float> a0(room_tail_.v.begin(), room_tail_.v.begin() + L), a1(room_tail_.v.begin() + L, room_tail_.v.begin() + 2 * L);
    convL_ = std::make_unique<Convolver>(); convR_ = std::make_unique<Convolver>();
    convL_->init({a0}, {std::vector<float>(L, 0.0f)}, 128);
    convR_->init({a1}, {std::vector<float>(L, 0.0f)}, 128);
    if (cfg_.room_turn) {                              // each tail's whole-length spectrum (a steady partial meets it)
      Hn_ = 1;
      while (Hn_ < L) Hn_ <<= 1;
      Fft F(Hn_);
      for (int c = 0; c < 2; ++c) {
        Hs_[c].assign(Hn_, {0.0f, 0.0f});
        const std::vector<float>& a = c ? a1 : a0;
        for (int i = 0; i < L; ++i) Hs_[c][i] = {a[i], 0.0f};
        F.forward(Hs_[c].data());
      }
    }
  }
  if (npath_ > 0) {                                  // the room of N paths: each microphone sums its N buses through their tails
    for (int c = 0; c < 2; ++c) {
      std::vector<std::vector<float>> a(npath_), z(npath_);
      for (int b = 0; b < npath_; ++b) { a[b].assign(ptails_.begin() + (size_t(b) * 2 + c) * plen_, ptails_.begin() + (size_t(b) * 2 + c + 1) * plen_); z[b].assign(plen_, 0.0f); }
      convP_[c] = std::make_unique<Convolver>();
      convP_[c]->init(a, z, 128);
    }
    rorder_.resize(p0_.back());
    for (int p = 0; p < p0_.back(); ++p) rorder_[p] = p;
    rfo_ = prb_.size() == size_t(4) * NP_ ? size_t(cfg_.file == 0 ? 0 : 1) * 2 * NP_ : 0;   // the ring's paths by file (2017, 2018) where the bundle has both
    const int* rb = prb_.data() + rfo_;
    std::stable_sort(rorder_.begin(), rorder_.end(), [&](int a, int b) { return rb[a] * 64 + rb[NP_ + a] < rb[b] * 64 + rb[NP_ + b]; });
    feedB_.assign(size_t(2) * npath_ * RING, 0.0f); pacc_.assign(size_t(2) * npath_ * BLK * 8, 0.0f); pused_.assign(size_t(2) * npath_, 0);
  }
  // the ring: tuned strings (file's pitch), a phase each
  const int NPt = p0_.back();
  rSn_.assign(NPt, 0.0); rE_.assign(NPt, 0.0); rA0_.assign(NPt, 0.0); rA1_.assign(NPt, 0.0); rS_.assign(NPt, 0.0); rIn_.assign(NPt, 0.0); rI0_.assign(NPt, 0.0);
  rf_.resize(NPt); rph_.resize(NPt);
  for (int p = 0; p < NPt; ++p) {
    const int k = kof_[p];
    const double cents = x_cents_[k] + h_cents_[cfg_.file], nn = part_n_[p], Bb = part_B_[p], b = Bb * std::exp(double(x_strc_[k]));
    rf_[p] = part_fbar_[p] * std::exp(cents * std::log(2.0) / 1200.0) * std::sqrt((1 + b * nn * nn) / (1 + b) * (1 + Bb) / (1 + Bb * nn * nn));
    rph_[p] = urand();
  }
  knocks_.clear(); rrows_.clear(); ring_next_ = 0; ring_count_ = 0; rnf_.assign(4 * size_t(NPt), 1.0);
  pA0_.assign(NPt, 0.0); pA1_.assign(NPt, 0.0);
  rq_n_ = rq_done_ = rq_chunk_ = 0;
  nlev_.assign(size_t(89) * NB_, 0.0); ngate_.assign(size_t(89) * NB_, 1); rgate_.assign(NPt, 1); rband_.resize(NPt);
  for (int p = 0; p < NPt; ++p) rband_[p] = (signed char)band_of(rf_[p]);
  rTintE_.resize(NPt); rRho_.resize(NPt);
  {
    const float* tint = tint_part_.p(size_t(cfg_.file) * NP_);
    for (int p = 0; p < NPt; ++p) {
      const int k = kof_[p];
      const double rb = ring_rate_[p], vv = std::exp(double(x_spd_[0]) + x_spk_[k]);
      rRho_[p] = ring_rho_[k] * vv + 2 * rb * (1 - std::min(vv, 1.0));
      rTintE_[p] = std::exp(tint[p] * LN10_10);
    }
  }
  for (int k = 0; k < 88; ++k) { last_on_[k] = -1e9; rdk_[k] = has_law_[k] ? 0.0 : 1.0; }
  dn_t_.clear(); upc_t_.clear();
  st_ = Stats(); ast_ = Stats();
  js_ = JobStats();
}

int Engine::alloc_row() {
  if (free_rows_.empty()) return -1;
  int r = free_rows_.back();
  free_rows_.pop_back();
  Row& w = rows_[r];
  std::memset(&w, 0, sizeof(Row));
  w.alive = true;
  w.rs_tau = -1;
  return r;
}

void Engine::free_row_v(Voice& v, int r) {
  if (v.lent > 0) v.held.push_back(r); else free_row(r);
}

void Engine::unlend(Voice& v) {
  if (--v.lent > 0) return;
  for (int r : v.held) free_row(r);
  v.held.clear();
}

void Engine::free_row(int r) {
  std::lock_guard<std::mutex> g(free_m_);
  rows_[r].alive = false;
  free_rows_.push_back(r);
}

void Pool::start(int n) {
  stop();
  quit_ = false;
  for (int i = 0; i < n; ++i)
    th_.emplace_back([this] {
      uint64_t seen = 0;
      for (;;) {
        {
          std::unique_lock<std::mutex> l(m_);
          cv_.wait(l, [&] { return quit_ || gen_ != seen; });
          if (quit_) return;
          seen = gen_;
        }
        const unsigned csr = _mm_getcsr();
        _mm_setcsr(csr | 0x8040);
        for (int j; (j = next_.fetch_add(1)) < njobs_;) (*f_)(j);
        _mm_setcsr(csr);
        busy_.fetch_sub(1);
      }
    });
}

void Pool::stop() {
  { std::lock_guard<std::mutex> l(m_); quit_ = true; }
  cv_.notify_all();
  for (auto& t : th_) t.join();
  th_.clear();
}

void Pool::run(int njobs, const std::function<void(int)>& f) {
  if (th_.empty()) { for (int j = 0; j < njobs; ++j) f(j); return; }
  {
    std::lock_guard<std::mutex> l(m_);
    f_ = &f; njobs_ = njobs; next_ = 0; busy_ = int(th_.size()); ++gen_;
  }
  cv_.notify_all();
  for (int j; (j = next_.fetch_add(1)) < njobs;) f(j);
  while (busy_.load() > 0) _mm_pause();
}

inline float Engine::wnoise() {    // uniform, unit variance (xorshift64*)
  xs_ ^= xs_ >> 12; xs_ ^= xs_ << 25; xs_ ^= xs_ >> 27;
  uint64_t v = xs_ * 2685821657736338717ull;
  return float((double(v >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 3.4641016151377544);
}

// ---------------------------------------------------------------- the damper's law
double Engine::contact(float pv, int k, double fp) const {   // spec_music2.contact: 1 at v <= PIN, the law's from 2 PIN on
  double v = pv;
  int n = int(ped_knots_.size());
  int j = int(std::upper_bound(ped_knots_.begin(), ped_knots_.end(), float(v)) - ped_knots_.begin()) - 1;
  j = std::clamp(j, 0, n - 2);
  double u = std::clamp((v - ped_knots_[j]) / (ped_knots_[j + 1] - ped_knots_[j]), 0.0, 1.0);
  double z = x_z_[j] * (1 - u) + x_z_[j + 1] * u;
  int no = int(oct_.size());
  double o = std::clamp(std::log2(fp / oct_[0]), 0.0, no - 1 - 1e-6);
  int i = int(o);
  double tm = 0;
  for (int q = 0; q < no; ++q) tm += x_tilt_[q];
  tm /= no;
  double s = (x_tilt_[i] - tm) * (1 - (o - i)) + (x_tilt_[i + 1] - tm) * (o - i) + x_key_[k];
  return 1 - std::clamp((v - PIN_) / PIN_, 0.0, 1.0) / (1 + std::exp(-(z - s)));
}

// which rows of the damper's law a strike takes: today's model picks them by the hold up to the first landing at 64, which a live player cannot know while the pedal holds the
// damper off. cfg.hold_rule: 1 "so far" (the default, the Python live form's): until the landing the hold so far, as known at each knot (a knot's value is fixed at the knot before);
// 0 "at the key-up": the hold at the key-up until the landing; 2 "long": 1e4 s until the landing (today's for a window without a landing). After the landing: land - on.
// room_turn: the feed gain for microphone c of a source at f Hz whose direct gain there is dr + i di, moved dl samples: |sq|, turned so that the tail's response times it is at
// 90 degrees to the direct gain (their cross term in a steady partial's power then 0)
void Engine::turn_gains(double f, double dr, double di, int dl, double sq, int c, float& gr, float& gi) const {
  const double x = std::fabs(f) * Hn_ / sr_;
  const int j = std::min(int(x), Hn_ / 2 - 1);
  const double u = x - j;
  const std::complex<double> H = std::complex<double>(Hs_[c][j]) * (1 - u) + std::complex<double>(Hs_[c][j + 1]) * u;
  const double w = TWO_PI * f;
  const double th = std::atan2(di, dr) - w * dl / sr_ + M_PI / 2 - std::arg(H);
  gr = float(sq * std::cos(th)); gi = float(sq * std::sin(th));
}

void Engine::hold_rule(Voice& v, double t) {
  v.touch++;
  if (v.landed) { hold_weights(v, v.land - v.on); return; }
  if (cfg_.hold_rule == 2) { hold_weights(v, 1e4); return; }
  if (cfg_.hold_rule == 0) { hold_weights(v, v.up - v.on); return; }
  hold_weights(v, t - v.on);
}

void Engine::hold_weights(Voice& v, double hold) {   // KeyStatic.hold_weights(min(hold, 1e4))
  hold = std::min(hold, 1e4);
  double h = std::max(std::round(hold * sr_), 1.0) / sr_;
  if (law_second_[v.key]) {
    int nh = law_nh_[v.key];
    const float* lh = law_holds_.p(size_t(v.key) * law_holds_.s[1]);
    double x = std::log(h), q;
    if (x <= std::log(lh[0])) q = 0;
    else if (x >= std::log(lh[nh - 1])) q = nh - 1;
    else {
      int j = 0;
      while (j < nh - 2 && x > std::log(lh[j + 1])) ++j;
      q = j + (x - std::log(lh[j])) / (std::log(lh[j + 1]) - std::log(lh[j]));
    }
    int i = std::min(int(q), nh - 2);
    v.hj[0] = i; v.hw[0] = i + 1 - q; v.hj[1] = i + 1; v.hw[1] = q - i;
  } else {
    double w = std::clamp(std::log(h / law_sl_[0]) / std::log(law_sl_[1] / law_sl_[0]), 0.0, 1.0);
    v.hj[0] = 0; v.hw[0] = 1 - w; v.hj[1] = 1; v.hw[1] = w;
  }
}

static inline double interp_held(const float* y, const float* x, int n, double t) {
  if (t <= x[0]) return y[0];
  if (t >= x[n - 1]) return y[n - 1];
  int j = int(std::upper_bound(x, x + n, float(t)) - x) - 1;
  j = std::clamp(j, 0, n - 2);
  while (j > 0 && t < x[j]) --j;
  while (j < n - 2 && t >= x[j + 1]) ++j;
  double d = x[j + 1] - x[j];
  double u = d > 0 ? std::clamp((t - x[j]) / d, 0.0, 1.0) : 0.0;
  return y[j] * (1 - u) + y[j + 1] * u;
}


// ---------------------------------------------------------------- the envelope: every part at tau (s after t0), from the state at tau_i
void Engine::envelope_at(Voice& v, double tau, std::vector<double>& E, std::vector<double>& P, bool) {
  if (v.kind != 0) {
    E.assign(1, v.kind == 1 ? interp_held(v.bc, body_kt_.data(), int(body_kt_.size()), tau) : 0.0);
    P.assign(1, 0.0);
    return;
  }
  const int k = v.key, n = ncl_[k], p0 = p0_[k], file = cfg_.file;
  E.resize(n); P.resize(n);
  const double t = v.t0 + tau;
  const bool law = v.damped && t >= v.up - 1e-9;
  const double up_rel = v.up - v.t0;
  const double from = std::max(v.tau_i, up_rel);
  const double ham = std::isfinite(v.press) ? v.st_ham * std::clamp((t - v.press) / RAMP_, 0.0, 1.0) : 0.0;
  const double fk = std::exp(double(sf_key_[k]));
  const double lw = std::clamp((tau - 0.256) / (1.024 - 0.256), 0.0, 1.0);
  const float* tint = tint_part_.p(size_t(file) * NP_);
  // the curve's segment, the same for every partial
  int cj = 0; double cu = 0;
  if (tau >= curve_kt_[NK_ - 1]) { cj = NK_ - 2; cu = 1; }
  else if (tau > curve_kt_[0]) {
    while (cj < NK_ - 2 && tau >= curve_kt_[cj + 1]) ++cj;
    cu = std::clamp((tau - curve_kt_[cj]) / (curve_kt_[cj + 1] - curve_kt_[cj]), 0.0, 1.0);
  }
  const float* cdb = curve_db_.p(size_t(v.vi) * NP_ * NK_);
  for (int c = 0; c < n; ++c) {
    const int p = p0 + c;
    const float* y = cdb + size_t(p) * NK_;
    double e = y[cj] * (1 - cu) + y[cj + 1] * cu + tint[p];
    double ph = curve_rad_[size_t(v.vi) * NP_ + p];
    if (law) {
      double Cc = v.C[c] + v.crate[c] * (v.psi.empty() ? 1.0 : v.psi[c]) * std::max(tau - from, 0.0);
      double L = 0, Lr = 0;
      for (int h = 0; h < 2; ++h) {
        if (v.hw[h] <= 0) continue;
        L += v.hw[h] * interp_held(law_db_.p((size_t(p) * NHMAX_ + v.hj[h]) * NDK_), dk_.data(), NDK_, Cc);
        Lr += v.hw[h] * interp_held(law_rad_.p((size_t(p) * NHMAX_ + v.hj[h]) * NDK_), dk_.data(), NDK_, Cc);
      }
      e += L * part_dmp_[p];
      ph += Lr;
    }
    e += ham;
    if (v.q > 0) {
      double late = soft_late_[size_t(v.vi) * NP_ + p] * fk + sf_late_[p];
      e += v.q * (soft_lev_[size_t(v.vi) * NP_ + p] * fk + sf_part_[p] + lw * late);
    }
    E[c] = e;
    P[c] = ph;
  }
}

// the next knot after tau_i: the fixed ones, the inserted ones, the law's crossings of the middle partial's clock
void Engine::plan_next(Voice& v) {
  double nx = INF;
  while (v.ifix < v.fixed.size() && v.fixed[v.ifix] <= v.tau_i + 1e-9) ++v.ifix;
  if (v.ifix < v.fixed.size()) nx = v.fixed[v.ifix];
  while (!v.pending.empty() && v.pending.front() <= v.tau_i + 1e-9) v.pending.erase(v.pending.begin());
  if (!v.pending.empty()) nx = std::min(nx, v.pending.front());
  if (v.kind == 0 && v.damped && v.t0 + v.tau_i >= v.up - 1e-9 && v.crate[v.mid] > 1e-9) {
    double Cm = v.C[v.mid];
    for (int j = 0; j < NDK_; ++j)                 // the next law knot more than a sample's clock ahead (one met within rounding counts as passed)
      if (dk_[j] > Cm + v.crate[v.mid] * 1.5 / sr_) { nx = std::min(nx, v.tau_i + (dk_[j] - Cm) / v.crate[v.mid]); break; }
  }
  nx = std::min(nx, v.tau_i + 0.5);    // re-anchored at least every 0.5 s (float32 rotation)
  if (v.tau_i >= 0) nx = std::max(nx, v.tau_i + 1.0 / sr_);   // never twice on one sample
  v.tau_n = nx;
  v.n_next = int64_t(std::ceil((v.t0 + nx) * sr_ - 1e-6));
}

void Engine::insert_knot(Voice& v, double t_abs) {
  double tau = t_abs - v.t0;
  if (tau <= v.tau_i + 1e-9) tau = v.tau_i + 1.0 / sr_;
  auto it = std::lower_bound(v.pending.begin(), v.pending.end(), tau);
  v.pending.insert(it, tau);
  if (tau < v.tau_n) {
    v.tau_n = tau;
    v.n_next = int64_t(std::ceil((v.t0 + tau) * sr_ - 1e-6));
  }
}

// a knot reached at sample n: the state moved to tau_n, the next segment planned, the rows re-anchored
static inline __m256 tanh_fast(__m256 x) {   // Eigen's generic_fast_tanh_float: x p(x^2) / q(x^2), clamped; at most 2.8e-7 off (scratch/vst2/tanh)
  const __m256 c = _mm256_set1_ps(7.90531110763549805f);
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_sub_ps(_mm256_setzero_ps(), c)), c);
  const __m256 x2 = _mm256_mul_ps(x, x);
  __m256 p = _mm256_set1_ps(-2.76076847742355e-16f);
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(2.00018790482477e-13f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
  p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
  p = _mm256_mul_ps(p, x);
  __m256 q = _mm256_set1_ps(1.19825839466702e-06f);
  q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(1.18534705686654e-04f));
  q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
  q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
  return _mm256_div_ps(p, q);
}
static inline __m256 tanh8(__m256 x) { return g_fast_tanh ? tanh_fast(x) : _mm256_tanh_ps(x); }

static const bool g_kprof = getenv("PN_KNOTPROF") != nullptr;   // a check: the knot's parts' times (s), printed at exit
struct KProf { double t[6] = {0, 0, 0, 0, 0, 0}; long long n = 0; ~KProf() { if (g_kprof) std::fprintf(stderr, "knot parts over %lld strike knots (us a knot): state %.2f | envelope %.2f | context %.2f | next+envelope %.2f | anchor %.2f\n", n, 1e6 * t[0] / std::max(1LL, n), 1e6 * t[1] / std::max(1LL, n), 1e6 * t[2] / std::max(1LL, n), 1e6 * t[3] / std::max(1LL, n), 1e6 * t[4] / std::max(1LL, n)); } };
static KProf g_kp;
void Engine::knot(Voice& v, int64_t n) {
  if (v.pj && !tl_pj) {                               // a knot made ahead: taken if nothing moved the voice since, at the knot it was made for
    PedItem* it = v.pj;
    while (it && it->ai > 0 && it->ai >= ped_kept(*it)) {   // its kept knots all applied: on to the piece chained after it
      if (it->chain) it->chain->touch = it->touch_after;
      it = it->chain; v.pj = it;
    }
    if (it) {
      bool ok = !it->stale && (it->ai > 0 || n == it->n);
      if (ok) {
        while (!it->done.load(std::memory_order_acquire)) _mm_pause();   // (done: its job was finished at the block of its first knot)
        const int i = it->ai;
        ok = !it->bad && i < ped_kept(*it) && it->taus[i] == v.tau_n && it->ns[i] == n && (i == 0 ? it->touch : it->touch_after) == v.touch;
      }
      if (ok) {
        const int i = it->ai;
        if (g_ktrace && n >= g_kt_from) std::fprintf(g_ktrace, "%lld job key %d on %.6f tau %.6f\n", (long long)n, v.key + 21, v.on, v.tau_n);
        ped_apply(v, *it, i);
        it->touch_after = v.touch; it->ai++;
        if (i > 0) js_.run_knots++;
        if (it->ai >= ped_kept(*it)) { if (it->chain) it->chain->touch = it->touch_after; v.pj = it->chain; }
        return;
      }
      for (PedItem* c = it; c; c = c->chain) if (!c->stale) { c->stale = true; js_.ped_stale_applied++; }
      v.pj = nullptr;
    }
  }
  if (g_ktrace && !tl_pj && n >= g_kt_from) std::fprintf(g_ktrace, "%lld own key %d kind %d on %.6f tau %.6f pj %d\n", (long long)n, v.key + 21, v.kind, v.on, v.tau_n, v.pj != nullptr);
  v.touch++;
  if (cfg_.threads == 0) S().n_knot++;
  {                                                   // a check: the audio thread's own knots between two samples (PN_AKNOT=n0:n1): what they are
    static long long a0 = -1, a1 = -1;
    static const bool ak = [] { const char* e = getenv("PN_AKNOT"); if (e) std::sscanf(e, "%lld:%lld", &a0, &a1); return e != nullptr; }();
    if (ak && !tl_pj && n >= a0 && n < a1) {
      bool ins = false; for (double x : v.pending) ins |= std::fabs(x - v.tau_n) < 1e-9;
      bool fixd = false; for (double x : v.fixed) fixd |= std::fabs(x - v.tau_n) < 1e-9;
      std::fprintf(stderr, "aknot n %lld kind %d key %d on %.4f t0 %.4f tau_i %.5f tau %.5f (%.2f ms after the last) %s up %.4f damped %d\n", (long long)n, v.kind, v.key + 21, v.on, v.t0, v.tau_i, v.tau_n,
                   1e3 * (v.tau_n - v.tau_i), ins ? "inserted" : fixd ? "fixed" : std::fabs(v.tau_n - v.tau_i - 0.5) < 1e-9 ? "0.5 s" : "law/other", std::isfinite(v.up) ? v.up : -1.0, int(v.damped));
    }
  }
  using kclk = std::chrono::steady_clock;
  kclk::time_point kt0 = g_kprof ? kclk::now() : kclk::time_point(), kt1, kt2, kt3, kt4;
  const double tau = v.tau_n;
  const bool ctx = cfg_.ctx && v.kind == 0 && !net_.empty();
  if (v.kind == 0 && v.tau_i >= 0) {
    const double dtau = tau - v.tau_i;
    if (ctx && !v.phi.empty())
      for (int c = 0; c < ncl_[v.key]; ++c) v.D[c] += (v.phi[c] - 1) * part_ring_rate_[p0_[v.key] + c] * dtau;
    if (v.damped) {
      const double up_rel = v.up - v.t0;
      const double from = std::max(v.tau_i, up_rel);
      if (tau > from)
        for (size_t c = 0; c < v.C.size(); ++c) v.C[c] += v.crate[c] * (ctx && !v.psi.empty() ? v.psi[c] : 1.0) * (tau - from);
    }
  }
  if (v.kind == 0 && v.damped) {
    // the contact from now on: the pedal's value as the damper follows it (delayed messages)
    double t = v.t0 + tau;
    float pv = 0;
    const std::vector<Msg>& sus = tl_pj ? tl_pj->sus : sus_;
    for (auto it = sus.rbegin(); it != sus.rend(); ++it)
      if (it->te <= t + 1e-9) { pv = it->v; break; }
    v.pk_last = pv;
    if (t >= v.up - 1e-9) {
      double sp = std::exp(double(x_spd_[0]) + x_spk_[v.key]);
      for (int c = 0; c < ncl_[v.key]; ++c) v.crate[c] = contact(pv, v.key, part_fbar_[p0_[v.key] + c]) * sp;
    }
  }
  const bool first = v.tau_i < 0;
  if (g_kprof) kt1 = kclk::now();
  v.tau_i = tau;
  envelope_at(v, tau, v.E0, v.P0, true);
  if (v.kind == 0 && v.damped && std::isfinite(v.up) && !v.landed) hold_rule(v, v.t0 + tau);   // the next segment's end with the hold known now
  if (g_kprof) kt2 = kclk::now();
  if (ctx) {
    const float* tint = tint_part_.p(size_t(cfg_.file) * NP_);
    v.K.resize(v.E0.size());
    for (size_t c = 0; c < v.E0.size(); ++c) v.K[c] = v.E0[c] - tint[p0_[v.key] + c];
    context(v, tau, first);
    for (size_t c = 0; c < v.E0.size(); ++c) v.E0[c] += v.dl[c] - v.D[c] / LN10_20;
  }
  if (g_kprof) kt3 = kclk::now();
  plan_next(v);
  envelope_at(v, v.tau_n, v.E1, v.P1, false);
  if (ctx) {
    const double dtn = v.tau_n - v.tau_i;
    for (size_t c = 0; c < v.E1.size(); ++c) v.E1[c] += v.dl[c] - (v.D[c] + (v.phi[c] - 1) * part_ring_rate_[p0_[v.key] + c] * dtn) / LN10_20;
  }
  if (g_kprof) kt4 = kclk::now();
  anchor(v, n);
  if (g_kprof && v.kind == 0 && !tl_pj) {
    const auto kt5 = kclk::now();
    auto d = [](kclk::time_point a, kclk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    g_kp.t[0] += d(kt0, kt1); g_kp.t[1] += d(kt1, kt2); g_kp.t[2] += d(kt2, kt3); g_kp.t[3] += d(kt3, kt4); g_kp.t[4] += d(kt4, kt5); g_kp.n++;
  }
  static FILE* dump = getenv("PN_DUMP") ? std::fopen(getenv("PN_DUMP"), "w") : nullptr;
  if (g_nan && g_nan_shown < 20 && (!all_fin(v.E0) || !all_fin(v.E1))) { ++g_nan_shown; std::fprintf(stderr, "NAN knot n %lld (%s) kind %d key %d on %.6f tau %.6f: E0 fin %d E1 fin %d D fin %d phi fin %d C fin %d crate fin %d\n", (long long)n, tl_pj ? "made ahead" : "audio thread", v.kind, v.key + 21, v.on, v.tau_i, int(all_fin(v.E0)), int(all_fin(v.E1)), int(all_fin(v.D)), int(all_fin(v.phi)), int(all_fin(v.C)), int(all_fin(v.crate))); }
  if (dump && v.kind == 0 && !tl_pj) {              // the envelope at this knot: key, note-on (s), tau, dB of every partial
    std::fprintf(dump, "%d %.6f %.6f", v.key + 21, v.on, tau);
    for (double e : v.E0) std::fprintf(dump, " %.3f", e);
    std::fprintf(dump, "\n");
  }
}

float Engine::pedal_raw(double t) const {
  const std::vector<Msg>& sus = tl_pj ? tl_pj->sus : sus_;
  for (auto it = sus.rbegin(); it != sus.rend(); ++it) if (it->t <= t + 1e-12) return it->v;
  return 0;
}

static inline double lt_(double x) { return std::log1p(std::clamp(x, 0.0, 60.0) / 0.05) / 4; }
static inline double since_(const std::vector<double>& e, double t) {
  for (auto it = e.rbegin(); it != e.rend(); ++it) if (*it <= t) return t - *it;
  return 60.0;
}

// spec_music2.Context.struck at one knot of a strike: the inputs from what is known at t, the network, its factors for the segment from here
void Engine::context(Voice& v, double tau, bool first) {
  const auto tc0 = std::chrono::steady_clock::now();
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; bool on; ~Tm() { if (on) acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{S().t_net, tc0, cfg_.threads == 0};
  const int k = v.key, n = ncl_[k], p0 = p0_[k];
  if (cfg_.threads == 0) S().n_ctx++;
  const double* rSn = tl_pj ? tl_pj->rSn.data() : rSn_.data();
  const double* rdk = tl_pj ? tl_pj->rdk : rdk_;
  const double* lon = tl_pj ? tl_pj->last_on : last_on_;
  const std::vector<double>& dnv = tl_pj ? tl_pj->dn : dn_t_;
  const std::vector<double>& upv = tl_pj ? tl_pj->upc : upc_t_;
  const double t = v.t0 + tau;
  if (first) { v.dl.assign(n, 0.0); v.phi.assign(n, 1.0); v.psi.assign(n, 1.0); v.D.assign(n, 0.0); }
  const bool held = t < v.up;
  // the pedal at the knot, a message at the knot's own time included (in mm4 the damper's delays are 0, so pedal knots sit on messages; today's Context reads the value before or
  // after such a message by a 1e-9 s rounding of the knot's time, about half each: not followed)
  const double tq = t + 1e-9;
  const double pv = pedal_raw(tq), pv4 = pedal_raw(tq - 0.04);
  float xs[13];
  xs[0] = float(lt_(tau)); xs[1] = held ? 1.0f : 0.0f; xs[2] = float(lt_(held ? 0.0 : t - v.up));
  xs[3] = float(pv / 127); xs[4] = float((pv - pv4) / 64); xs[5] = float(lt_(since_(dnv, tq))); xs[6] = float(lt_(since_(upv, tq)));
  xs[7] = (held || !v.damped) ? 0.0f : float(contact_flat(float(pv), k));
  float xl[19];
  xl[1] = float(vel_map_[v.vel - 1] / 127.0); xl[2] = v.q;
  for (int q = 0; q < 16; ++q) xl[3 + q] = key_vec_[size_t(k) * 16 + q];
  const float* W1 = net_.data(); const float* b1 = W1 + 32 * 32; const float* W2 = b1 + 32; const float* b2 = W2 + 32 * 32; const float* W3 = b2 + 32; const float* b3 = W3 + 3 * 32;
  // the rows' own powers at the knot (their members' modes under the curve without the network)
  std::vector<double> me(n, 0.0);
  for (int ri : v.rows) {
    if (ri < 0) continue;
    const Row& r = rows_[ri];
    if (tl_owner && (r.owner != tl_owner || r.part < 0 || r.part >= n || r.n < 0 || r.n > LANES || size_t(r.part) >= v.K.size())) { tl_bad = true; continue; }
    if (r.twin) continue;
    double s = 0;
    for (int l = 0; l < r.n; ++l) s += r.e0[l] * std::exp(-2 * r.r0[l] * tau);
    me[r.part] += s * std::exp(v.K[r.part] * LN10_10);
  }
  // the inputs of every partial, then the network eight at a time (AVX2)
  static thread_local std::vector<float> X;
  X.assign(size_t((n + 7) / 8 * 8) * 32, 0.0f);
  for (int c = 0; c < n; ++c) {
    const int p = p0 + c;
    xl[0] = float(std::log2(std::max(rf_[p], 1.0) / 440.0) / 4);
    double nf = 0, oth = 0, gap = 3.0, tk = 60.0;
    for (auto& pr : partners_[p]) {
      const int b = pr.first, kb = kof_[b];
      nf += rdk[kb];
      oth += rSn[b];
      if (rSn[b] > 1e-10 && pr.second < gap) gap = pr.second;
    }
    for (auto& pr : partners_[p]) {
      const int b = pr.first, kb = kof_[b];
      if (rSn[b] > 1e-10 && pr.second <= gap + 1e-12) tk = std::min(tk, t - lon[kb] >= 0 ? t - lon[kb] : 60.0);
    }
    float* x = X.data() + size_t(c / 8) * 256 + (c % 8);   // [batch][input][lane]
    for (int q = 0; q < 8; ++q) x[8 * q] = xs[q];
    x[8 * 8] = float(v.old.empty() ? -2.0 : v.old[c]);
    x[8 * 9] = float(nf / 10); x[8 * 10] = float(std::clamp(std::log10((oth + 1e-14) / (me[c] + 1e-14)), -6.0, 6.0) / 3); x[8 * 11] = float(gap / 2.0); x[8 * 12] = float(lt_(tk));
    for (int q = 0; q < 19; ++q) x[8 * (13 + q)] = xl[q];
    static FILE* dx = getenv("PN_DUMPX") ? std::fopen(getenv("PN_DUMPX"), "w") : nullptr;
    bool fixed_knot = false;
    for (float q : curve_kt_) fixed_knot |= std::fabs(tau - q) < 1e-7;
    static const bool all_knots = getenv("PN_DUMPX_ALL") != nullptr;
    if (dx && !tl_pj && (fixed_knot || all_knots)) {                          // the network's inputs at the curve's own knots
      std::fprintf(dx, "%d %.6f %.6f %d", k + 21, v.on, tau, c);
      for (int q = 0; q < 32; ++q) std::fprintf(dx, " %.5f", x[8 * q]);
      std::fprintf(dx, "\n");
    }
  }
  struct Tm3 { double& acc; std::chrono::steady_clock::time_point t; bool on; ~Tm3() { if (on) acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tmn_{S().t_ctxnet, std::chrono::steady_clock::now(), cfg_.threads == 0};
  // layer 1: the inputs fixed for the strike (8: the old sound, 13-31: pitch, velocity, soft, the key's vector) once, at its first knot; the knot's own (0-7, the same for
  // every partial) once a knot; the partners' (9-12) a partial
  const size_t ng8 = size_t((n + 7) / 8);
  if (v.pre1.size() != ng8 * 256) {
    v.pre1.assign(ng8 * 256, 0.0f);
    for (int c = 0; c < n; ++c) {
      const float* x = X.data() + size_t(c / 8) * 256 + (c % 8);
      for (int o = 0; o < 32; ++o) {
        float a = b1[o] + W1[o * 32 + 8] * x[8 * 8];
        for (int i = 13; i < 32; ++i) a += W1[o * 32 + i] * x[8 * i];
        v.pre1[size_t(c / 8) * 256 + o * 8 + (c % 8)] = a;
      }
    }
  }
  float s1[32];
  for (int o = 0; o < 32; ++o) { float a = 0; for (int i = 0; i < 8; ++i) a += W1[o * 32 + i] * xs[i]; s1[o] = a; }
  for (int c0 = 0; c0 < n; c0 += 8) {
    const float* x = X.data() + size_t(c0 / 8) * 256;
    const float* pr = v.pre1.data() + size_t(c0 / 8) * 256;
    __m256 h1[32], h2[32];
    for (int o = 0; o < 32; ++o) {
      __m256 a = _mm256_add_ps(_mm256_loadu_ps(pr + 8 * o), _mm256_set1_ps(s1[o]));
      for (int i = 9; i < 13; ++i) a = _mm256_fmadd_ps(_mm256_set1_ps(W1[o * 32 + i]), _mm256_loadu_ps(x + 8 * i), a);
      h1[o] = tanh8(a);
    }
    for (int o = 0; o < 32; ++o) {
      __m256 a = _mm256_set1_ps(b2[o]);
      for (int i = 0; i < 32; ++i) a = _mm256_fmadd_ps(_mm256_set1_ps(W2[o * 32 + i]), h1[i], a);
      h2[o] = tanh8(a);
    }
    alignas(32) float u[3][8];
    for (int o = 0; o < 3; ++o) {
      __m256 a = _mm256_set1_ps(b3[o]);
      for (int i = 0; i < 32; ++i) a = _mm256_fmadd_ps(_mm256_set1_ps(W3[o * 32 + i]), h2[i], a);
      _mm256_store_ps(u[o], a);
    }
    for (int l = 0; l < 8 && c0 + l < n; ++l) {
      const int c = c0 + l;
      if (first) v.dl[c] = u[0][l] * 10.0 / std::log(10.0);
      v.phi[c] = std::exp(2.0 * std::tanh(double(u[1][l])));
      v.psi[c] = std::exp(2.0 * std::tanh(double(u[2][l])));
    }
  }
}

int Engine::band_of(double f) const {     // Prune.band_of: searchsorted(edges, |f|) - 1, clamped
  const int i = int(std::lower_bound(edges_.begin(), edges_.end(), float(std::fabs(f))) - edges_.begin());
  return std::clamp(i - 1, 0, NB_ - 1);
}

void Engine::prune_decide() {
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{st_.t_prune, std::chrono::steady_clock::now()};
  const double now = double(n_) / sr_;
  double B[64] = {};
  // the strikes' partials (a row and its twin: their modes as complex numbers, as heard now) and the body's modes
  struct Item { Voice* v; int a, b, lane; double P; int band; };   // a strike's part (rows a, b) or a body mode (rows a, b, lane)
  static thread_local std::vector<Item> it;
  it.clear();
  long long cnt[5] = {0, 0, 0, 0, 0};                 // strikes, rows, modes, ringing partials, noise bands sounding
  for (auto& vp : voices_) {
    Voice& v = *vp;
    if (v.dead || v.tau_i < 0) continue;
    const bool young = cfg_.prune_young && now - v.t0 < 3.0 * v.tau_twin;
    bool any = false;
    if (v.kind == 0) {
      const size_t nr = v.rows.size();
      for (size_t q = 0; q < nr; ++q) {
        const int ri = v.rows[q];
        if (ri < 0) continue;
        Row& r = rows_[ri];
        if (r.twin || r.muted) continue;
        int tw = -1;                                   // its twin: the next row of the same part
        if (q + 1 < nr && v.rows[q + 1] >= 0 && rows_[v.rows[q + 1]].twin && rows_[v.rows[q + 1]].part == r.part) tw = v.rows[q + 1];
        if (!r.band_set) {
          double w = 0, wf = 0;
          for (int l = 0; l < r.n; ++l) { const double a2 = r.Ar[l] * r.Ar[l] + r.Ai[l] * r.Ai[l]; w += a2; wf += a2 * std::fabs(r.om[l]) / TWO_PI; }
          r.band[0] = (signed char)band_of(w > 0 ? wf / w : 0.0); r.band_set = true;
        }
        double zr = 0, zi = 0, Pi = 0;
        for (int l = 0; l < r.n; ++l) {
          double ar = r.zr[l], ai = r.zi[l];
          if (tw >= 0 && l < rows_[tw].n) { ar += rows_[tw].zr[l]; ai += rows_[tw].zi[l]; }
          zr += ar; zi += ai; Pi += (ar * ar + ai * ai) / 2;
        }
        const double P = cfg_.prune_coherent ? (zr * zr + zi * zi) / 2 : Pi;
        B[r.band[0]] += P;
        any = true; cnt[1] += 1 + (tw >= 0); cnt[2] += r.n * (1 + (tw >= 0));
        if (!young) it.push_back({&v, ri, tw, -1, P, r.band[0]});
      }
    } else {
      const size_t nr = v.rows.size(), h = nr / 2;
      const bool paired = nr % 2 == 0;
      for (size_t q = 0; q < (paired ? h : nr); ++q) {
        const int ri = v.rows[q];
        if (ri < 0) continue;
        Row& r = rows_[ri];
        if (r.muted || r.twin) continue;
        const int tw = paired && v.rows[q + h] >= 0 && rows_[v.rows[q + h]].twin ? v.rows[q + h] : -1;
        if (!r.band_set) { for (int l = 0; l < r.n; ++l) r.band[l] = (signed char)band_of(r.om[l] / TWO_PI); r.band_set = true; }
        bool rany = false;
        for (int l = 0; l < r.n; ++l) {
          if (r.Ar[l] == 0 && r.Ai[l] == 0) continue;
          double zr = r.zr[l], zi = r.zi[l];
          if (tw >= 0) { zr += rows_[tw].zr[l]; zi += rows_[tw].zi[l]; }
          const double P = (zr * zr + zi * zi) / 2;
          B[r.band[l]] += P;
          rany = true; cnt[2] += 1 + (tw >= 0);
          if (!young) it.push_back({&v, ri, tw, l, P, r.band[l]});
        }
        if (rany) cnt[1] += 1 + (tw >= 0);
      }
    }
    if (any) ++cnt[0];
  }
  // the ringing partials as heard now (the 10 ms ramp's start, a grid point late) and the noises
  const int NPt = p0_.back();
  const std::vector<double>& rA0 = cfg_.ring_ahead ? pA0_ : rA0_;
  const std::vector<double>& rA1 = cfg_.ring_ahead ? pA1_ : rA1_;
  for (int p = 0; p < NPt; ++p) if (rA0[p] > 0) B[rband_[p]] += rA0[p] * rA0[p] / 2;
  for (int g = 0; g < 89; ++g) for (int b = 0; b < NB_; ++b) B[b] += nlev_[size_t(g) * NB_ + b];
  // the decisions
  double lim[64];
  const double fl = std::pow(10.0, cfg_.prune_floor / 10.0), th = std::pow(10.0, -cfg_.prune_thr / 10.0);
  for (int b = 0; b < NB_; ++b) plim_[b] = lim[b] = std::min(B[b] * th, fl);
  const bool act = cfg_.prune;
  for (const Item& x : it) {
    if (!act || !(x.P < lim[x.band])) continue;
    if (!(cfg_.prune_parts & (x.lane < 0 ? 1 : 2))) continue;
    if (x.lane < 0) {                                  // a strike's partial: its row and twin for good
      rows_[x.a].muted = true; if (x.b >= 0) rows_[x.b].muted = true;
      x.v->touch++;
      st_.pr_cut[1] += 1 + (x.b >= 0);
    } else {                                           // a body mode, for good
      for (int ri : {x.a, x.b}) {
        if (ri < 0) continue;
        Row& r = rows_[ri];
        r.Ar[x.lane] = r.Ai[x.lane] = 0; r.zr[x.lane] = r.zi[x.lane] = 0;
        bool all0 = true;
        for (int l = 0; l < r.n; ++l) all0 &= r.Ar[l] == 0 && r.Ai[l] == 0;
        if (all0) r.muted = true;
      }
      x.v->touch++;
      st_.pr_cut[2]++;
    }
  }
  for (int p = 0; p < NPt; ++p) {
    const double Am = cfg_.prune_ahead ? std::max(rA0[p], rA1[p]) : rA0[p];
    const double P = Am * Am / 2;
    rgate_[p] = act && (cfg_.prune_parts & 4) && P > 0 && P < lim[rband_[p]] ? 0 : 1;
    if (rA0[p] > 0 || rA1[p] > 0) { if (rgate_[p]) ++cnt[3]; else ++st_.pr_cut[3]; }
  }
  static thread_local std::vector<double> ahead;     // each group's band power at most over the coming step, from its events' own curves
  ahead.assign(size_t(89) * NB_, 0.0);
  if (cfg_.prune_ahead) {
    const double t1 = now + double(std::max(BLK, cfg_.prune_every)) / sr_;
    std::vector<double> ts, vs(NB_);
    for (int g = 0; g < 89; ++g) {
      auto& G = ngr_[g];
      if (G.ev.empty()) continue;
      ts.assign({now, t1});
      for (auto& E : G.ev) for (int q = 0; q < E.nk + 2; ++q) { const double tk = double(E.n0) / sr_ + E.knots[q]; if (tk > now && tk < t1) ts.push_back(tk); }
      for (double t : ts) {
        std::fill(vs.begin(), vs.end(), 0.0);
        for (auto& E : G.ev) {
          const float* var = E.var ? E.var : (E.own.empty() ? nullptr : E.own.data());
          if (!var) continue;
          const int nkt = E.nk + 2;
          const double x = t - double(E.n0) / sr_;
          if (x < 0 || x >= E.knots[nkt - 1]) continue;
          int sg = 0;
          while (sg < nkt - 2 && x >= E.knots[sg + 1]) ++sg;
          const double u = (x - E.knots[sg]) / (E.knots[sg + 1] - E.knots[sg]);
          for (int b = 0; b < NB_; ++b) {
            const float* vb = var + size_t(b) * E.nk;
            const double a0 = (sg == 0) ? 0.0 : vb[sg - 1], c0 = (sg + 1 >= nkt - 1) ? 0.0 : vb[sg];
            vs[b] += (a0 * (1 - u) + c0 * u) * E.scale[b];
          }
        }
        for (int b = 0; b < NB_; ++b) ahead[size_t(g) * NB_ + b] = std::max(ahead[size_t(g) * NB_ + b], vs[b] * nshare_[b]);
      }
    }
  }
  for (int g = 0; g < 89; ++g)
    for (int b = 0; b < NB_; ++b) {
      const double P = std::max(nlev_[size_t(g) * NB_ + b], ahead[size_t(g) * NB_ + b]);
      char& o = ngate_[size_t(g) * NB_ + b];
      o = act && (cfg_.prune_parts & 8) && P > 0 && P < lim[b] ? 0 : 1;
      static FILE* pd = getenv("PN_PRUNEDBG") ? std::fopen(getenv("PN_PRUNEDBG"), "w") : nullptr;
      if (pd && !o && now > 79.80 && now < 79.90) std::fprintf(pd, "t %.4f g %d b %d P %.3e now %.3e ahead %.3e B %.3e lim %.3e\n", now, g, b, P, nlev_[size_t(g) * NB_ + b], ahead[size_t(g) * NB_ + b], B[b], lim[b]);
      if (P > 0) { if (o) ++cnt[4]; else ++st_.pr_cut[4]; }
    }
  st_.pr_dec++;
  for (int i = 0; i < 5; ++i) { st_.pr_sum[i] += cnt[i]; st_.pr_max[i] = std::max(st_.pr_max[i], cnt[i]); }
}

void Engine::anchor(Voice& v, int64_t n) {
  // exact (from double) at the first knot and every 0.25 s; between, the state runs on and only the rows' envelope factor changes: one complex exp a row
  const double tn = double(n) / sr_ - v.t0;
  const double dt = v.tau_n - v.tau_i;
  const bool exact = v.last_exact < 0 || tn - v.last_exact >= 0.25;
  if (exact) v.last_exact = tn;
  if (cfg_.threads == 0) { if (exact) S().n_exact += int(v.rows.size()); else S().n_cheap += int(v.rows.size()); }
  const double lim = std::pow(10.0, cfg_.quiet_db / 20.0);
  std::vector<StRow>* stg = tl_stage;
  auto let_go = [&](size_t q, int ri) { if (stg) { stg->emplace_back(); stg->back().q = int(q); stg->back().ri = ri; stg->back().op = 1; } else free_row_v(v, ri); v.rows[q] = -1; };
  for (size_t q = 0; q < v.rows.size(); ++q) {
    int ri = v.rows[q];
    if (ri < 0) continue;
    Row& r = rows_[ri];
    if (tl_owner && (r.owner != tl_owner || r.n < 0 || r.n > LANES || (v.kind == 0 && (r.part < 0 || size_t(r.part) >= v.E0.size() || size_t(r.part) >= v.E1.size())))) { tl_bad = true; continue; }
    if (r.twin && tn > r.twin_end) { let_go(q, ri); continue; }
    const int c = v.kind == 0 ? r.part : 0;
    if (r.muted) {                                     // pruned: only whether it is over (as below)
      if (!exact) continue;
      const double dtm = v.tau_n - v.tau_i;
      const double sEm = dtm > 0 ? (v.E1[c] - v.E0[c]) / dtm : 0.0;
      const double gm = std::exp((v.E0[c] + sEm * (tn - v.tau_i)) * LN10_20);
      double m0 = 0, m1 = 0;
      for (int l = 0; l < r.n; ++l) { const double a = std::hypot(r.Ar[l], r.Ai[l]); m0 += a * std::exp(-r.al[l] * tn); m1 += a * std::exp(-r.al[l] * (v.tau_n + 0.25)); }
      if (m0 * gm < lim && m1 * std::exp(std::max(v.E1[c], v.E0[c]) * LN10_20) < lim) let_go(q, ri);
      continue;
    }
    const double sE = dt > 0 ? (v.E1[c] - v.E0[c]) / dt : 0.0;
    const double sP = dt > 0 ? (v.P1[c] - v.P0[c]) / dt : 0.0;
    const double ge = std::exp(sE * LN10_20 / sr_), gr = ge * std::cos(sP / sr_), gi = ge * std::sin(sP / sr_);
    if (!exact) {
      if (stg) {
        stg->emplace_back(); StRow& o = stg->back(); o.q = int(q); o.ri = ri; o.op = 2;
        std::memcpy(o.rr, r.rr, sizeof(o.rr)); std::memcpy(o.ri_, r.ri, sizeof(o.ri_));
        for (int l = 0; l < r.n; ++l) {
          o.rr[l] = float(r.br[l] * gr - r.bi[l] * gi);
          o.ri_[l] = float(r.br[l] * gi + r.bi[l] * gr);
        }
        continue;
      }
      for (int l = 0; l < r.n; ++l) {
        r.rr[l] = float(r.br[l] * gr - r.bi[l] * gi);
        r.ri[l] = float(r.br[l] * gi + r.bi[l] * gr);
      }
      continue;
    }
    if (stg) {                                         // the exact form into the piece's list (the same arithmetic as below)
      stg->emplace_back(); StRow& o = stg->back(); o.q = int(q); o.ri = ri; o.op = 3;
      std::memcpy(o.zr, r.zr, sizeof(o.zr)); std::memcpy(o.zi, r.zi, sizeof(o.zi)); std::memcpy(o.rr, r.rr, sizeof(o.rr)); std::memcpy(o.ri_, r.ri, sizeof(o.ri_));
      std::memcpy(o.br, r.br, sizeof(o.br)); std::memcpy(o.bi, r.bi, sizeof(o.bi));
      const double El = v.E0[c] + sE * (tn - v.tau_i), Pl = v.P0[c] + sP * (tn - v.tau_i);
      const double g = std::exp(El * LN10_20);
      double lvl0 = 0, lvl1 = 0;
      for (int l = 0; l < r.n; ++l) {
        const double a = std::hypot(r.Ar[l], r.Ai[l]);
        const double ea = std::exp(-r.al[l] * tn);
        lvl0 += a * ea;
        lvl1 += a * std::exp(-r.al[l] * (v.tau_n + 0.25));
        const double m = g * ea, th = r.om[l] * tn + Pl;
        const double cr = std::cos(th), sn = std::sin(th);
        o.zr[l] = float(m * (r.Ar[l] * cr - r.Ai[l] * sn));
        o.zi[l] = float(m * (r.Ar[l] * sn + r.Ai[l] * cr));
        const double ar = std::exp(-r.al[l] / sr_), w = r.om[l] / sr_;
        o.br[l] = ar * std::cos(w); o.bi[l] = ar * std::sin(w);
        o.rr[l] = float(o.br[l] * gr - o.bi[l] * gi);
        o.ri_[l] = float(o.br[l] * gi + o.bi[l] * gr);
      }
      lvl0 *= g;
      lvl1 *= std::exp(std::max(v.E1[c], v.E0[c]) * LN10_20);
      if (lvl0 < lim && lvl1 < lim) { stg->back().op = 1; v.rows[q] = -1; }
      continue;
    }
    const double El = v.E0[c] + sE * (tn - v.tau_i), Pl = v.P0[c] + sP * (tn - v.tau_i);
    const double g = std::exp(El * LN10_20);
    double lvl0 = 0, lvl1 = 0;
    for (int l = 0; l < r.n; ++l) {
      const double a = std::hypot(r.Ar[l], r.Ai[l]);
      const double ea = std::exp(-r.al[l] * tn);
      lvl0 += a * ea;
      lvl1 += a * std::exp(-r.al[l] * (v.tau_n + 0.25));
      const double m = g * ea, th = r.om[l] * tn + Pl;
      const double cr = std::cos(th), sn = std::sin(th);
      r.zr[l] = float(m * (r.Ar[l] * cr - r.Ai[l] * sn));
      r.zi[l] = float(m * (r.Ar[l] * sn + r.Ai[l] * cr));
      const double ar = std::exp(-r.al[l] / sr_), w = r.om[l] / sr_;
      r.br[l] = ar * std::cos(w); r.bi[l] = ar * std::sin(w);
      r.rr[l] = float(r.br[l] * gr - r.bi[l] * gi);
      r.ri[l] = float(r.br[l] * gi + r.bi[l] * gr);
    }
    lvl0 *= g;
    lvl1 *= std::exp(std::max(v.E1[c], v.E0[c]) * LN10_20);
    if (lvl0 < lim && lvl1 < lim) { free_row_v(v, ri); v.rows[q] = -1; }
  }
  bool any = false;
  for (int ri : v.rows) any |= ri >= 0;
  if (!any) v.dead = true;
}

// ---------------------------------------------------------------- events
void Engine::note_on(int key, int vel, int offset) {
  key -= 21;
  if (key < 0 || key >= 88 || vel <= 0) return;
  double t = double(n_ + offset) / sr_;
  if (key_down_[key]) key_up(key, t);                 // a press of a held key ends the note before it (Session.midi: 2 ms before the press)
  start_strike(key, vel, t);
  key_down_[key] = true;
}

void Engine::note_off(int key, int offset) {
  key -= 21;
  if (key < 0 || key >= 88 || !key_down_[key]) return;
  key_down_[key] = false;
  key_up(key, double(n_ + offset) / sr_);
}

void Engine::all_off(int offset) {
  for (int k = 0; k < 88; ++k)
    if (key_down_[k]) note_off(k + 21, offset);
  control(64, 0, offset);
}

void Engine::control(int cc, int value, int offset) {
  double t = double(n_ + offset) / sr_;
  if (cc == 64) pedal_message(t, float(value));
  else if (cc == 67) soft_now_ = float(value);
  else if (cc == 120 || cc == 123) all_off(offset);
}

void Engine::start_strike(int k, int vel, double t) {
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{st_.t_start, std::chrono::steady_clock::now()};
  st_.n_strike++;
  vel = std::clamp(vel, 1, 127);
  const int vi = vel_ui_[vel - 1];
  const double vm = vel_map_[vel - 1];
  const int vg = std::clamp(int(std::lround((vm - 1.0) / 3.0)), 0, nvg_ - 1);
  // the hammer on the still sounding string: the key's last strike gets its next press
  if (last_strike_[k] >= 0) {
    for (auto& up : voices_)
      if (up && up->kind == 0 && up->key == k && !std::isfinite(up->press) && up->on < t) {
        up->press = t;
        up->touch++;
        float pv = sus_.back().v;
        up->st_ham = x_ham_[k] * (1 - contact(pv, k, 1000.0)) * (10.0 / std::log(10.0));
        insert_knot(*up, t);
        insert_knot(*up, t + RAMP_);
      }
  }
  // the caps: at max_voices the quietest sounding strike goes; rows short of what this strike needs, the quietest rows anywhere go (their level now, envelope included)
  {
    int live = 0;
    for (auto& w : voices_) live += w && !w->dead;
    if (live >= cfg_.max_voices) {
      Voice* q = nullptr; double lq = 1e300;
      for (auto& w : voices_) {
        if (!w || w->dead || w->kind != 0) continue;
        double l = 0;
        for (int r : w->rows) if (r >= 0) for (int j = 0; j < rows_[r].n; ++j) l += std::fabs(rows_[r].zr[j]) + std::fabs(rows_[r].zi[j]);
        if (l < lq) { lq = l; q = w.get(); }
      }
      if (q) { for (int& r : q->rows) if (r >= 0) { free_row_v(*q, r); r = -1; } q->dead = true; q->touch++; st_.dropped_voices++; }
    }
    const size_t need = size_t(2 * ncl_[k] + 2 * ((NBODY_ + LANES - 1) / LANES) + 16);
    if (free_rows_.size() < need) {
      static thread_local std::vector<std::pair<float, std::pair<Voice*, int>>> lv;
      lv.clear();
      for (auto& w : voices_) {
        if (!w || w->dead || w->lent > 0) continue;       // (a voice a job holds keeps its rows: they would not be free before the job lets it go)
        for (size_t i = 0; i < w->rows.size(); ++i) {
          const int r = w->rows[i];
          if (r < 0) continue;
          float l = 0;
          for (int j = 0; j < rows_[r].n; ++j) l += std::fabs(rows_[r].zr[j]) + std::fabs(rows_[r].zi[j]);
          lv.push_back({l, {w.get(), int(i)}});
        }
      }
      const size_t drop = std::min(lv.size(), need + 256 - free_rows_.size());
      std::nth_element(lv.begin(), lv.begin() + drop, lv.end(), [](auto& a, auto& b) { return a.first < b.first; });
      for (size_t i = 0; i < drop; ++i) {
        Voice* w = lv[i].second.first;
        int& r = w->rows[lv[i].second.second];
        free_row_v(*w, r); r = -1; w->touch++; st_.dropped_rows++;
      }
    }
  }
  // the soft pedal's depth at the strike (Song.soften)
  float q0 = soft_now_ / 127.0f, q = 0;
  if (q0 > 0) q = float(std::exp(std::exp(double(h_sq_[0])) * std::log(std::max(double(q0), 1e-6))));
  const size_t kv = size_t(k) * nv_ + vi;
  if (cfg_.strikes) {
    auto v = std::make_unique<Voice>();
    v->kind = 0; v->key = k; v->vel = vel; v->vi = vi; v->vg = vg; v->group = k; v->on = t; v->q = q;
    v->t0 = t + pk_ham_[kv];
    v->damped = has_law_[k] != 0;
    v->fixed.assign(curve_kt_.begin(), curve_kt_.end());
    for (float L : late_s_) v->fixed.push_back(L);
    const int n = ncl_[k], p0 = p0_[k];
    v->C.assign(n, 0.0); v->crate.assign(n, 0.0); v->mid = n / 2;
    hold_weights(*v, 1e4);
    // the member and the strike's phase
    const float* w = mem_w_.p((size_t(k) * nvg_ + vg) * 8);
    double u = urand() * (w[0] + w[1] + w[2] + w[3] + w[4] + w[5] + w[6] + w[7]);
    int mem = 0;
    for (; mem < 7; ++mem) { u -= w[mem]; if (u < 0) break; }
    while (w[mem] <= 0 && mem > 0) --mem;
    {                                                 // a check: the member another render drew for this strike (PN_MEMBERS: lines "midi_key t_s member")
      static std::vector<std::array<double, 3>> given;
      static bool loaded = false;
      if (!loaded) {
        loaded = true;
        if (const char* fn = getenv("PN_MEMBERS")) { FILE* f = std::fopen(fn, "r"); double a, b, c; while (f && std::fscanf(f, "%lf %lf %lf", &a, &b, &c) == 3) given.push_back({a, b, c}); if (f) std::fclose(f); }
      }
      static const int force = getenv("PN_FORCEMEM") ? atoi(getenv("PN_FORCEMEM")) : -1;
      if (force >= 0 && force < 8 && w[force] > 0) mem = force;
      for (auto& g : given)
        if (int(g[0]) == k + 21 && std::fabs(g[1] - t) < 1.5e-3) { const int m = int(g[2]); if (m >= 0 && m < 8 && w[m] > 0) mem = m; else st_.dropped_voices += 0; break; }
    }
    { static FILE* md = getenv("PN_MEMDUMP") ? std::fopen(getenv("PN_MEMDUMP"), "w") : nullptr;
      if (md) { std::fprintf(md, "%d %.6f %d %d", k + 21, t, vg, mem); for (int q = 0; q < 8; ++q) std::fprintf(md, " %.4f", w[q]); std::fprintf(md, "\n"); } }
    const double ph = TWO_PI * urand();
    const double cph = std::cos(ph), sph = std::sin(ph);
    // the member's level brought from the grid's velocity to this one (spec_maestro.member_levels, straight between its points)
    const double xv = (vm - 1.0) / 3.0;
    const int j0 = std::clamp(int(xv), 0, nvg_ - 1), j1 = std::min(j0 + 1, nvg_ - 1);
    const double fu = xv - j0;
    const double cents = x_cents_[k] + h_cents_[cfg_.file];
    const double cf = std::exp(cents * std::log(2.0) / 1200.0);
    const double tau = pk_tau_[kv];
    v->tau_twin = tau;
    const double sx = std::sqrt(double(room_send_[k]));
    int mo = mo_[k];
    for (int c = 0; c < n; ++c) {
      const int p = p0 + c;
      const int nm = nm_[p];
      const double Lv = mem_lev_[size_t(j0) * NP_ + p] * (1 - fu) + mem_lev_[size_t(j1) * NP_ + p] * fu;
      const double corr = std::exp((Lv - mem_lev_[size_t(vg) * NP_ + p]) * LN10_20);
      const double nn = part_n_[p], Bb = part_B_[p], b = Bb * std::exp(double(x_strc_[k]));
      const double tf = cf * std::sqrt((1 + b * nn * nn) / (1 + b) * (1 + Bb) / (1 + Bb * nn * nn));
      for (int tw = 0; tw < 2; ++tw) {                  // the row and its rise's twin (rise 1: amplitude -1, rate + 1 / tau)
        int ri = alloc_row();
        if (ri < 0) { st_.dropped_rows++; continue; }
        Row& r = rows_[ri];
        r.owner = v.get();
        r.voice = 0; r.part = c; r.n = nm; r.twin = tw == 1; r.twin_end = 14.0 * tau;
        for (int l = 0; l < nm; ++l) {
          const size_t o = ((size_t(vg) * 8 + mem) * NMODE_ + mo + l) * 2;
          const double ar = mem_amp_[o] * corr, ai = mem_amp_[o + 1] * corr;
          const double s = tw ? -1.0 : 1.0;
          r.Ar[l] = s * (ar * cph - ai * sph);
          r.Ai[l] = s * (ar * sph + ai * cph);
          r.al[l] = mode_rate_[size_t(p) * 8 + l] + (tw ? 1.0 / tau : 0.0);
          r.om[l] = TWO_PI * mode_f_[size_t(p) * 8 + l] * tf;
          r.glr[l] = mic_part_[(size_t(0) * NP_ + p) * 2]; r.gli[l] = mic_part_[(size_t(0) * NP_ + p) * 2 + 1];
          r.grr[l] = mic_part_[(size_t(1) * NP_ + p) * 2]; r.gri[l] = mic_part_[(size_t(1) * NP_ + p) * 2 + 1];
          if (cfg_.unit) { r.glr[l] = 1; r.gli[l] = 0; r.grr[l] = 0; r.gri[l] = 0; }
          r.gx[l] = float(sx);
          if (npath_ > 0 && l == nm - 1) {                // every lane the partial's bus and turn for this member (Live.paths: the reference velocity's table)
            const int m8 = std::min(mem, 7);
            row_paths(r, &psb_[(size_t(0) * NP_ + p) * 8 + m8], &psb_[(size_t(1) * NP_ + p) * 8 + m8], &pst_[((size_t(0) * NP_ + p) * 8 + m8) * 2], &pst_[((size_t(1) * NP_ + p) * 8 + m8) * 2], 0, sx);
          }
          if (cfg_.room_turn && Hn_) {
            const double fq = mode_f_[size_t(p) * 8 + l] * tf;
            turn_gains(fq, r.glr[l], r.gli[l], mic_delay_[k], sx, 0, r.gx[l], r.xli[l]);
            turn_gains(fq, r.grr[l], r.gri[l], mic_delay_[88 + k], sx, 1, r.xrr[l], r.xri[l]);
          }
          double e = 0;
          for (int q = 0; q < 8; ++q) {
            const size_t o2 = ((size_t(vg) * 8 + q) * NMODE_ + mo + l) * 2;
            e += w[q] * (double(mem_amp_[o2]) * mem_amp_[o2] + double(mem_amp_[o2 + 1]) * mem_amp_[o2 + 1]);
          }
          const double shf = mode_shp_[size_t(p) * 8 + l];
          r.e0[l] = tw ? 0.0 : e / 2 * corr * corr / std::max(1e-30, double(w[0] + w[1] + w[2] + w[3] + w[4] + w[5] + w[6] + w[7])) / std::max(shf * shf, 1e-300);
          r.r0[l] = mode_rate_raw_[size_t(p) * 8 + l];
        }
        v->rows.push_back(ri);
      }
      mo += nm;
    }
    v->tau_i = -1; v->tau_n = 0; v->n_next = int64_t(std::ceil(v->t0 * sr_ - 1e-6));
    v->E0.assign(n, -300); v->E1.assign(n, -300);
    if (cfg_.ctx) {                                   // the old sound of each partial at this hammer (the key's strike before, at its knot at or before) over this one's
      Voice* pv_ = nullptr;
      for (auto& w2 : voices_) if (w2 && w2->kind == 0 && w2->key == k && !w2->dead && w2->tau_i >= 0 && (!pv_ || w2->on > pv_->on)) pv_ = w2.get();
      v->old.assign(n, -2.0);
      if (pv_ && !pv_->K.empty()) {
        const double tau_o = v->t0 - pv_->t0;
        std::vector<double> o(n, 0.0), own(n, 0.0);
        for (int ri : pv_->rows) {
          if (ri < 0 || rows_[ri].twin) continue;
          const Row& r = rows_[ri];
          double s2 = 0;
          for (int l = 0; l < r.n; ++l) s2 += r.e0[l] * std::exp(-2 * r.r0[l] * std::max(tau_o, 0.0));
          o[r.part] += s2 * std::exp(pv_->K[r.part] * LN10_10);
        }
        for (int ri : v->rows) { const Row& r = rows_[ri]; if (!r.twin) for (int l = 0; l < r.n; ++l) own[r.part] += r.e0[l]; }
        for (int c = 0; c < n; ++c) v->old[c] = std::clamp(std::log10((o[c] + 1e-14) / (own[c] + 1e-14)), -6.0, 2.0) / 3;
      }
    }
    last_on_[k] = t;
    last_strike_[k] = 1;
    if (npath_ > 0) order_rows(*v);
    voices_.push_back(std::move(v));
  }
  if (cfg_.ring && !rpa_.empty()) knocks_.push_back({int64_t(std::ceil((t + pk_ham_[kv]) * sr_ / 240.0)) * 240, k, vi});
  if (cfg_.body) body_event(1, k, vi, t + pk_bon_[kv], 0.0, -1, q);
  if (cfg_.noise) {
    // the strike's noise from on + ham + dn, the soft pedal's change and the colour by band
    std::vector<float> sc(NB_);
    const float* tb = tint_band_.p(size_t(cfg_.file) * NB_);
    const float* sb = pk_sband_.p(kv * NBS_);
    for (int b = 0; b < NB_; ++b) {
      double fc = std::sqrt(double(edges_[b]) * edges_[b + 1]);
      double x = std::clamp(std::log2(std::max(fc, 1.0) / 125.0), 0.0, NBS_ - 1 - 1e-9);
      int j = int(x); double u = x - j;
      double Bv = (sb[j] * (1 - u) + sb[std::min(j + 1, NBS_ - 1)] * u) * std::exp(double(sf_key_[k]));
      double Bb = sf_band_[j] * (1 - u) + sf_band_[std::min(j + 1, NBS_ - 1)] * u;
      sc[b] = float(std::exp((q * (Bv + Bb) + tb[b]) * LN10_10));
    }
    noise_event(k, t + pk_ham_[kv] + pk_dn_[kv], pk_ns_.p(kv * NB_ * NKS_), NKS_, noise_ks_.data(), sc, true);
  }
}

void Engine::key_up(int k, double t) {
  float pv_raw = sus_.back().v;
  for (auto& v : voices_) {
    if (!v || v->kind != 0 || v->key != k || std::isfinite(v->up)) continue;
    v->up = t;
    if (pv_raw < 64) { v->land = t; v->landed = true; }
    hold_rule(*v, t);
    insert_knot(*v, t);
  }
  // the key-up's body and noise when it lands (the sustain under 64): at up + the key's delay
  if (pv_raw < 64) {
    // the newest strike of the key: its velocity and the time it was held
    const Voice* s = nullptr;
    for (auto& v : voices_) if (v && v->kind == 0 && v->key == k && v->up == t) s = v.get();
    if (!s) return;
    const double hx = std::min(t - s->on, 1.0) - HOLD0_;
    const double ud = std::max(double(key_updelay_[k]) + key_slide_[k] * hx, 0.0);
    const double gain = key_gain_[k] * hx;
    if (cfg_.body) body_event(2, k, s->vi, t + ud, -gain, -1, 0);
    if (cfg_.noise) {
      std::vector<float> sc(NB_);
      const float* tb = tint_band_.p(size_t(cfg_.file) * NB_);
      for (int b = 0; b < NB_; ++b) sc[b] = float(std::exp((-gain + tb[b]) * LN10_10));
      noise_event(k, t + ud, pk_nu_.p((size_t(k) * nv_ + s->vi) * NB_ * NKU_), NKU_, noise_ku_.data(), sc, false);
    }
  }
}

void Engine::pedal_message(double t, float v) {
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{st_.t_pedal, std::chrono::steady_clock::now()};
  const float prev = sus_.back().v;
  const bool dn = v <= prev;                          // the damper going down (its delay [0])
  double te = std::max(sus_te_last_, t + std::max(0.0, double(dn ? x_delay_[0] : x_delay_[1])));
  sus_te_last_ = te;
  sus_.push_back({t, te, v});
  if (sus_.size() > 4096) sus_.erase(sus_.begin(), sus_.begin() + 2048);
  sus_now_ = v;
  static thread_local std::vector<Voice*> pl;         // ped_delay: the voices whose clock this message moves
  pl.clear();
  static FILE* ph = getenv("PN_PEDHIST") ? std::fopen(getenv("PN_PEDHIST"), "w") : nullptr;   // a check: per message, its time and the voices whose clock it moves
  if (ph) {
    int nc = 0, ns = 0;
    for (auto& w : voices_) if (w && w->kind == 0) { ++ns; nc += w->damped && std::isfinite(w->up) && te >= w->up && w->C[w->mid] < dk_.back(); }
    std::fprintf(ph, "%.4f %g %d %d\n", t, v, nc, ns);
  }
  for (auto& w : voices_) {
    if (!w || w->kind != 0) continue;
    const bool clock = w->damped && std::isfinite(w->up) && te >= w->up && w->C[w->mid] < dk_.back();
    if (std::isfinite(w->up) && !w->landed && prev >= 64 && v < 64) {   // the first landing at 64: the law's hold (its knot the message's own, at most the damper's delay later)
      w->land = t; w->landed = true;
      hold_rule(*w, t);
      if (!clock) insert_knot(*w, t);
    }
    if (clock && cfg_.ped_thin && w->pk_last >= 0) {  // the thinning: does this message matter to this voice?
      const float pk = w->pk_last;
      const double fm = part_fbar_[p0_[w->key] + w->mid];
      const bool matters = ((v <= 0 || v >= 127) && v != pk) || ((pk < 64) != (v < 64)) || std::fabs(v - pk) > cfg_.ped_tol_v ||
                           std::fabs(contact(v, w->key, fm) - contact(pk, w->key, fm)) > cfg_.ped_tol_c;
      if (!matters) { st_.n_pedskip++; continue; }
      const bool edge = ((v <= 0 || v >= 127) && v != pk) || ((pk < 64) != (v < 64));
      const double tl = w->t0 + w->tau_i;              // the voice's last knot (s)
      if (!edge && cfg_.ped_min_dt > 0 && te < tl + cfg_.ped_min_dt) {
        const double tq = tl + cfg_.ped_min_dt;
        if (w->ped_te < 0 || w->ped_te > tq) w->ped_te = tq;   // taken then, at the pedal of that time
        st_.n_pedskip++;
        continue;
      }
    }
    if (clock && cfg_.ped_delay > 0) { if (!w->dead) pl.push_back(w.get()); continue; }
    if (clock) {                                       // queued: at most ped_budget voices a block take their pedal knot, the rest a block or two later (one core)
      if (cfg_.ped_budget <= 0) insert_knot(*w, te);
      else w->ped_te = w->ped_te < 0 ? te : std::min(w->ped_te, te);
    }
  }
  // the pedal's own rows at its crossings of 64 (down: 0, up: 1), at the damper's time
  int d = (prev < 64 && v >= 64) ? 0 : (prev >= 64 && v < 64) ? 1 : -1;
  if (d == 0) dn_t_.push_back(t);
  if (d == 1) upc_t_.push_back(t);
  if (d >= 0) {
    if (cfg_.body) body_event(3, 39, 0, te, 0.0, d, 0);
    if (cfg_.noise) {
      auto& g = ngr_[88];
      std::vector<float> sc(NB_);
      const float* tb = tint_band_.p(size_t(cfg_.file) * NB_);
      for (int b = 0; b < NB_; ++b) sc[b] = float(std::exp(tb[b] * LN10_10));
      noise_event(88, te, nullptr, NKU_, noise_ku_.data(), sc, false);
      g.ev.back().var = nullptr;
      g.ev.back().strike = d == 1;       // reused as the direction
    }
  }
  if (!pl.empty()) {                                  // ped_delay: every voice's knot ped_delay blocks after the damper's time, made by a job against the world as now
    PedJob* J = ped_job_new(te);
    const double ta = te + cfg_.ped_delay * double(BLK) / sr_;
    int n = 0;
    for (Voice* w : pl) {
      insert_knot(*w, ta);
      st_.n_pedknot++; st_.ped_late_sum += ta - te; st_.ped_late_max = std::max(st_.ped_late_max, ta - te);
      PedItem* it = ped_item_new(*J, n, w, ta - w->t0);
      if (it) js_.ped_items++;
    }
    js_.ped_jobs++;
    J->n = n;
    if (n == 0) J->used = false;
    else if (wth_.joinable()) job_submit(*J); else pnew_.push_back(J);
  }
}

Engine::PedJob* Engine::ped_job_new(double te) {      // a free job, with the world as now (what a knot reads besides its voice)
  PedJob* J = nullptr;
  for (auto& q : pjobs_) if (!q->used) { J = q.get(); break; }
  if (!J) { pjobs_.push_back(std::make_unique<PedJob>()); J = pjobs_.back().get(); }
  J->used = true; J->released = false; J->completed = false; J->kind = 1; J->te = te; J->n = 0;
  J->due = std::numeric_limits<int64_t>::max(); J->sus_hi = 0;
  size_t i0 = sus_.size();                             // the pedal from 50 ms before now on (the knots read it at their time and 40 ms before)
  while (i0 > 0 && (sus_[i0 - 1].t >= te - 0.05 || sus_[i0 - 1].te >= te - 0.05)) --i0;
  if (i0 > 0) --i0;
  J->sus.assign(sus_.begin() + i0, sus_.end());
  J->dn.clear(); if (!dn_t_.empty()) J->dn.push_back(dn_t_.back());
  J->upc.clear(); if (!upc_t_.empty()) J->upc.push_back(upc_t_.back());
  J->rSn = rSn_;
  std::memcpy(J->rdk, rdk_, sizeof(rdk_)); std::memcpy(J->last_on, last_on_, sizeof(last_on_));
  return J;
}

// a piece for the voice's next knot (at tau_n), from the voice, or chained after its last piece in flight; nullptr: the audio thread's own knot
PedItem* Engine::ped_item_new(PedJob& J, int& n, Voice* w, double want) {   // want: the knot (tau) it must be for
  if (w->tau_i < 0) { js_.ped_stale_made++; return nullptr; }
  PedItem* tail = w->pj;
  while (tail && tail->chain) tail = tail->chain;
  const double tau = w->tau_n;                         // the knot it is for: the voice's next (with a piece in flight: the next after that piece's, the one just inserted)
  if (!tail && tau != want) { js_.ped_stale_made++; return nullptr; }   // another knot first: the audio thread's own
  PedItem* src = nullptr;
  double tk = tau;
  int64_t nk = w->n_next;
  if (tail && cfg_.knot_runs) {                      // the last piece's run cut at the wanted knot, this one made from its last knot before it
    if (tail->stale || tail->bad || !(tail->tau < want)) {
      for (PedItem* c = w->pj; c; c = c->chain) if (!c->stale) { c->stale = true; js_.ped_stale_applied++; }
      w->pj = nullptr;
      js_.ped_stale_made++;
      return nullptr;
    }
    tail->cut_tau = want;
    tail->cut_w.store(want, std::memory_order_release);
    src = tail; tk = want; nk = int64_t(std::ceil((w->t0 + want) * sr_ - 1e-6));
  } else if (tail) {
    // the knot after the last piece's: the earliest pending one after it (just inserted by the caller)
    double x = std::numeric_limits<double>::infinity();
    for (double p : w->pending) if (p > tail->tau + 1e-9) { x = p; break; }
    if (tail->stale || x != want) {
      for (PedItem* c = w->pj; c; c = c->chain) if (!c->stale) { c->stale = true; js_.ped_stale_applied++; }
      w->pj = nullptr;
      js_.ped_stale_made++;
      return nullptr;
    }
    src = tail; tk = x; nk = int64_t(std::ceil((w->t0 + x) * sr_ - 1e-6));
  }
  if (J.items.size() <= size_t(n)) J.items.push_back(std::make_unique<PedItem>());
  PedItem& it = *J.items[n++];
  it.job = reinterpret_cast<PedJobRef*>(&J);
  it.bad = false;
  it.v = w; it.src = src; it.chain = nullptr; it.tau = tk; it.n = nk; it.ifix = w->ifix; it.pending = w->pending; it.stale = false;
  it.done = 0; it.refs = 0; it.ai = 0; it.touch_after = 0; it.cut_tau = std::numeric_limits<double>::infinity(); it.cut_w.store(std::numeric_limits<double>::infinity());
  if (src) {
    it.touch = src->touch + 1;                         // (set again when the chain moves on to it)
    src->chain = &it; src->refs.fetch_add(1); js_.chained++;
    if (src == w->pj && src->ai > 0 && src->done.load(std::memory_order_acquire) && src->ai >= ped_kept(*src)) { it.touch = src->touch_after; w->pj = &it; }   // its kept knots all applied already
  }
  else { it.touch = w->touch; w->pj = &it; }
  w->lent++;
  J.due = std::min(J.due, it.n); J.sus_hi = std::max(J.sus_hi, it.n);
  return &it;
}

// the jobs due in this block done (before the bank); knots_ahead: the knots planned ped_delay blocks from now made by a job
void Engine::ped_jobs_due() {
  if (!pnew_.empty()) { for (PedJob* J : pnew_) job_submit(*J); pnew_.clear(); }   // workers 0: the jobs made by this block's events, now (flush to zero as the worker)
  for (;;) {                                          // the jobs due in this block, earliest first (a piece may copy from a piece of an earlier one)
    PedJob* m = nullptr;
    for (auto& J : pjobs_) if (J->used && !J->completed && J->due < n_ + BLK && (!m || J->due < m->due)) m = J.get();
    if (!m) break;
    job_complete(*m);
  }
  if (cfg_.knots_ahead && cfg_.ped_delay > 0) {
    const int64_t a = n_ + int64_t(cfg_.ped_delay) * BLK, b = a + BLK;
    PedJob* J = nullptr;
    int n = 0;
    for (auto& vp : voices_) {
      Voice* w = vp.get();
      if (!w || w->dead || w->kind != 0 || w->pj || w->tau_i < 0 || w->n_next < a || w->n_next >= b) continue;
      if (!J) J = ped_job_new(double(n_) / sr_);
      if (ped_item_new(*J, n, w, w->tau_n)) js_.planned_items++;
    }
    if (J) {
      J->n = n;
      if (n == 0) J->used = false; else job_submit(*J);
    }
  }
}

void Engine::body_event(int kind, int k, int vi, double t, double gain_db, int dir, float q) {
  auto v = std::make_unique<Voice>();
  v->kind = kind == 1 ? 1 : 2;
  v->key = k; v->vi = vi; v->group = k; v->on = t; v->t0 = t;
  const size_t kv = size_t(k) * nv_ + vi;
  const float* db = kind == 1 ? pk_bdb_s_.p(kv * NBODY_) : kind == 2 ? pk_bdb_u_.p(kv * NBODY_) : ped_body_.p(size_t(dir) * NBODY_);
  const float* ph = kind == 1 ? pk_bph_s_.p(kv * NBODY_) : kind == 2 ? pk_bph_u_.p(kv * NBODY_) : ped_phase_.p(size_t(dir) * NBODY_);
  const double tau = kind == 3 ? TAU0_ : pk_tau_[kv];
  v->tau_twin = tau;
  if (kind == 1) { v->bc = pk_bc_.p(kv * body_kt_.size()); v->fixed.assign(body_kt_.begin(), body_kt_.end()); }
  for (double x = 0.25; x < 30.0; x *= 2) v->fixed.push_back(x);      // checks for the end
  std::sort(v->fixed.begin(), v->fixed.end());
  const double sx = kind == 3 ? 1.0 : std::sqrt(double(room_send_[k]));
  const double phe = TWO_PI * urand();
  const float* tb = tint_body_.p(size_t(cfg_.file) * NBODY_);
  const float* sb = pk_sband_.p(kv * NBS_);
  for (int tw = 0; tw < 2; ++tw)
    for (int m0 = 0; m0 < NBODY_; m0 += LANES) {
      int ri = alloc_row();
      if (ri < 0) { st_.dropped_rows++; continue; }
      Row& r = rows_[ri];
      r.owner = v.get();
      r.part = 0; r.twin = tw == 1; r.twin_end = 14.0 * tau;
      r.n = std::min(LANES, NBODY_ - m0);
      for (int l = 0; l < r.n; ++l) {
        const int md = m0 + l;
        const double f = body_f_[md];
        double sdb = 0;
        if (q > 0) {
          double x = std::clamp(std::log2(std::max(std::fabs(f), 1.0) / 125.0), 0.0, NBS_ - 1 - 1e-9);
          int j = int(x); double u = x - j;
          double Bv = (sb[j] * (1 - u) + sb[std::min(j + 1, NBS_ - 1)] * u) * std::exp(double(sf_key_[k]));
          double Bb = sf_band_[j] * (1 - u) + sf_band_[std::min(j + 1, NBS_ - 1)] * u;
          sdb = q * (Bv + Bb);
        }
        const double a = std::exp((db[md] + gain_db + sdb + tb[md]) * LN10_20) * (tw ? -1.0 : 1.0);
        r.Ar[l] = a * std::cos(ph[md] + phe);
        r.Ai[l] = a * std::sin(ph[md] + phe);
        r.al[l] = body_rate_[md] + (tw ? 1.0 / tau : 0.0);
        r.om[l] = TWO_PI * f;
        const size_t g0 = (size_t(0) * 88 + k) * NBODY_ + md, g1 = (size_t(1) * 88 + k) * NBODY_ + md;
        r.glr[l] = mic_body_[g0 * 2]; r.gli[l] = mic_body_[g0 * 2 + 1];
        r.grr[l] = mic_body_[g1 * 2]; r.gri[l] = mic_body_[g1 * 2 + 1];
        if (cfg_.unit) { r.glr[l] = 1; r.gli[l] = 0; r.grr[l] = 0; r.gri[l] = 0; }
        r.gx[l] = float(sx);
        if (npath_ > 0 && l == r.n - 1) {                // each mode its own bus and turn (Live.body_tab: the key's, the pedal's at 88)
          const int kx = kind == 3 ? 88 : k;
          row_paths(r, &pbb_[(size_t(0) * 89 + kx) * 48 + m0], &pbb_[(size_t(1) * 89 + kx) * 48 + m0], &pbt_[((size_t(0) * 89 + kx) * 48 + m0) * 2], &pbt_[((size_t(1) * 89 + kx) * 48 + m0) * 2], 1, sx);
        }
        if (cfg_.room_turn && Hn_) {
          turn_gains(f, r.glr[l], r.gli[l], mic_delay_[k], sx, 0, r.gx[l], r.xli[l]);
          turn_gains(f, r.grr[l], r.gri[l], mic_delay_[88 + k], sx, 1, r.xrr[l], r.xri[l]);
        }
      }
      v->rows.push_back(ri);
    }
  v->E0.assign(1, -300); v->E1.assign(1, -300);
  v->tau_i = -1; v->tau_n = 0; v->n_next = int64_t(std::ceil(v->t0 * sr_ - 1e-6));
  if (npath_ > 0) order_rows(*v);
  voices_.push_back(std::move(v));
}

void Engine::noise_event(int g, double t, const float* var, int nk, const float* knots, const std::vector<float>& scale, bool strike) {
  NoiseEv e;
  e.n0 = int64_t(std::llround(t * sr_));
  e.var = var; e.nk = nk; e.knots = knots; e.scale = scale; e.strike = strike;
  ngr_[g].ev.push_back(std::move(e));
  if (!ngate_.empty()) for (int b = 0; b < NB_; ++b) ngate_[size_t(g) * NB_ + b] = 1;   // a new event sets the key's bands going again (judged at the next decision)
}

// ---------------------------------------------------------------- the block
static inline void bank_row(Row& r, int a, int b, float* aL, float* aR, float* aX) {
  __m256 zr = _mm256_loadu_ps(r.zr), zi = _mm256_loadu_ps(r.zi);
  const __m256 cr = _mm256_loadu_ps(r.rr), ci = _mm256_loadu_ps(r.ri);
  const __m256 glr = _mm256_loadu_ps(r.glr), gli = _mm256_loadu_ps(r.gli), grr = _mm256_loadu_ps(r.grr), gri = _mm256_loadu_ps(r.gri), gx = _mm256_loadu_ps(r.gx);
  for (int j = a; j < b; ++j) {
    float* l = aL + 8 * j; float* rr = aR + 8 * j; float* x = aX + 8 * j;
    _mm256_storeu_ps(l, _mm256_fnmadd_ps(gli, zi, _mm256_fmadd_ps(glr, zr, _mm256_loadu_ps(l))));
    _mm256_storeu_ps(rr, _mm256_fnmadd_ps(gri, zi, _mm256_fmadd_ps(grr, zr, _mm256_loadu_ps(rr))));
    _mm256_storeu_ps(x, _mm256_fmadd_ps(gx, zr, _mm256_loadu_ps(x)));
    const __m256 nr = _mm256_fmsub_ps(zr, cr, _mm256_mul_ps(zi, ci));
    const __m256 ni = _mm256_fmadd_ps(zr, ci, _mm256_mul_ps(zi, cr));
    zr = nr; zi = ni;
  }
  _mm256_storeu_ps(r.zr, zr);
  _mm256_storeu_ps(r.zi, zi);
}

// four rows at once: four independent rotations in flight hide the multiply-add latency (one row alone waits ~8 cycles a sample)
static inline void bank_row4(Row* const* R, int a, int b, float* aL, float* aR, float* aX) {
  __m256 zr[4], zi[4], cr[4], ci[4];
  for (int q = 0; q < 4; ++q) { zr[q] = _mm256_loadu_ps(R[q]->zr); zi[q] = _mm256_loadu_ps(R[q]->zi); cr[q] = _mm256_loadu_ps(R[q]->rr); ci[q] = _mm256_loadu_ps(R[q]->ri); }
  for (int j = a; j < b; ++j) {
    float* l = aL + 8 * j; float* rr = aR + 8 * j; float* x = aX + 8 * j;
    __m256 L = _mm256_loadu_ps(l), Rr = _mm256_loadu_ps(rr), X = _mm256_loadu_ps(x);
    for (int q = 0; q < 4; ++q) {
      L = _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->gli), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->glr), zr[q], L));
      Rr = _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->gri), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->grr), zr[q], Rr));
      X = _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->gx), zr[q], X);
      const __m256 nr = _mm256_fmsub_ps(zr[q], cr[q], _mm256_mul_ps(zi[q], ci[q]));
      const __m256 ni = _mm256_fmadd_ps(zr[q], ci[q], _mm256_mul_ps(zi[q], cr[q]));
      zr[q] = nr; zi[q] = ni;
    }
    _mm256_storeu_ps(l, L); _mm256_storeu_ps(rr, Rr); _mm256_storeu_ps(x, X);
  }
  for (int q = 0; q < 4; ++q) { _mm256_storeu_ps(R[q]->zr, zr[q]); _mm256_storeu_ps(R[q]->zi, zi[q]); }
}

// room_turn: the feed per microphone, Re((gx + i xli) z) and Re((xrr + i xri) z)
static inline void bank_row_turn(Row& r, int a, int b, float* aL, float* aR, float* aX, float* aX2) {
  __m256 zr = _mm256_loadu_ps(r.zr), zi = _mm256_loadu_ps(r.zi);
  const __m256 cr = _mm256_loadu_ps(r.rr), ci = _mm256_loadu_ps(r.ri);
  const __m256 glr = _mm256_loadu_ps(r.glr), gli = _mm256_loadu_ps(r.gli), grr = _mm256_loadu_ps(r.grr), gri = _mm256_loadu_ps(r.gri);
  const __m256 xlr = _mm256_loadu_ps(r.gx), xli = _mm256_loadu_ps(r.xli), xrr = _mm256_loadu_ps(r.xrr), xri = _mm256_loadu_ps(r.xri);
  for (int j = a; j < b; ++j) {
    float* l = aL + 8 * j; float* rr = aR + 8 * j; float* x = aX + 8 * j; float* x2 = aX2 + 8 * j;
    _mm256_storeu_ps(l, _mm256_fnmadd_ps(gli, zi, _mm256_fmadd_ps(glr, zr, _mm256_loadu_ps(l))));
    _mm256_storeu_ps(rr, _mm256_fnmadd_ps(gri, zi, _mm256_fmadd_ps(grr, zr, _mm256_loadu_ps(rr))));
    _mm256_storeu_ps(x, _mm256_fnmadd_ps(xli, zi, _mm256_fmadd_ps(xlr, zr, _mm256_loadu_ps(x))));
    _mm256_storeu_ps(x2, _mm256_fnmadd_ps(xri, zi, _mm256_fmadd_ps(xrr, zr, _mm256_loadu_ps(x2))));
    const __m256 nr = _mm256_fmsub_ps(zr, cr, _mm256_mul_ps(zi, ci));
    const __m256 ni = _mm256_fmadd_ps(zr, ci, _mm256_mul_ps(zi, cr));
    zr = nr; zi = ni;
  }
  _mm256_storeu_ps(r.zr, zr);
  _mm256_storeu_ps(r.zi, zi);
}

// the lanes' masks: bit l of m set -> lane l all ones
struct LaneMasks { alignas(32) uint32_t m[256][8]; LaneMasks() { for (int i = 0; i < 256; ++i) for (int l = 0; l < 8; ++l) m[i][l] = (i >> l) & 1 ? 0xffffffffu : 0u; } };
static const LaneMasks g_lm;

// a row into the microphones (direct, as bank_row) and into the N paths' buses: per microphone Re(t z) of its lanes added to each bus they go to (acc [2][N][BLK * 8])
static inline void bank_row_paths(Row& r, int a, int b, float* aL, float* aR, float* acc, int N) {
  __m256 zr = _mm256_loadu_ps(r.zr), zi = _mm256_loadu_ps(r.zi);
  const __m256 cr = _mm256_loadu_ps(r.rr), ci = _mm256_loadu_ps(r.ri);
  const __m256 glr = _mm256_loadu_ps(r.glr), gli = _mm256_loadu_ps(r.gli), grr = _mm256_loadu_ps(r.grr), gri = _mm256_loadu_ps(r.gri);
  const __m256 xlr = _mm256_loadu_ps(r.gx), xli = _mm256_loadu_ps(r.xli), xrr = _mm256_loadu_ps(r.xrr), xri = _mm256_loadu_ps(r.xri);
  float* B0[8]; float* B1[8]; __m256 M0[8], M1[8];
  const int n0 = r.pnb[0], n1 = r.pnb[1];
  for (int q = 0; q < n0; ++q) { B0[q] = acc + (size_t(0) * N + r.pbl[0][q]) * BLK * 8; M0[q] = _mm256_load_ps((const float*)g_lm.m[r.pmk[0][q]]); }
  for (int q = 0; q < n1; ++q) { B1[q] = acc + (size_t(1) * N + r.pbl[1][q]) * BLK * 8; M1[q] = _mm256_load_ps((const float*)g_lm.m[r.pmk[1][q]]); }
  for (int j = a; j < b; ++j) {
    float* l = aL + 8 * j; float* rr = aR + 8 * j;
    _mm256_storeu_ps(l, _mm256_fnmadd_ps(gli, zi, _mm256_fmadd_ps(glr, zr, _mm256_loadu_ps(l))));
    _mm256_storeu_ps(rr, _mm256_fnmadd_ps(gri, zi, _mm256_fmadd_ps(grr, zr, _mm256_loadu_ps(rr))));
    const __m256 v0 = _mm256_fnmadd_ps(xli, zi, _mm256_mul_ps(xlr, zr)), v1 = _mm256_fnmadd_ps(xri, zi, _mm256_mul_ps(xrr, zr));
    if (n0 == 1) { float* p = B0[0] + 8 * j; _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), v0)); }
    else for (int q = 0; q < n0; ++q) { float* p = B0[q] + 8 * j; _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), _mm256_and_ps(v0, M0[q]))); }
    if (n1 == 1) { float* p = B1[0] + 8 * j; _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), v1)); }
    else for (int q = 0; q < n1; ++q) { float* p = B1[q] + 8 * j; _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), _mm256_and_ps(v1, M1[q]))); }
    const __m256 nr = _mm256_fmsub_ps(zr, cr, _mm256_mul_ps(zi, ci));
    const __m256 ni = _mm256_fmadd_ps(zr, ci, _mm256_mul_ps(zi, cr));
    zr = nr; zi = ni;
  }
  _mm256_storeu_ps(r.zr, zr);
  _mm256_storeu_ps(r.zi, zi);
}

// four rows of one bus each per microphone (a strike's partial), interleaved as bank_row4
static inline void bank_row4_paths(Row* const* R, int a, int b, float* aL, float* aR, float* acc, int N) {
  __m256 zr[4], zi[4], cr[4], ci[4];
  float* B0[4]; float* B1[4];
  for (int q = 0; q < 4; ++q) {
    zr[q] = _mm256_loadu_ps(R[q]->zr); zi[q] = _mm256_loadu_ps(R[q]->zi); cr[q] = _mm256_loadu_ps(R[q]->rr); ci[q] = _mm256_loadu_ps(R[q]->ri);
    B0[q] = acc + (size_t(0) * N + R[q]->pbl[0][0]) * BLK * 8; B1[q] = acc + (size_t(1) * N + R[q]->pbl[1][0]) * BLK * 8;
  }
  const bool one = B0[0] == B0[1] && B0[0] == B0[2] && B0[0] == B0[3] && B1[0] == B1[1] && B1[0] == B1[2] && B1[0] == B1[3];
  if (one) {                                          // one bus pair: the feeds summed in registers
    for (int j = a; j < b; ++j) {
      float* l = aL + 8 * j; float* rr = aR + 8 * j; float* p0 = B0[0] + 8 * j; float* p1 = B1[0] + 8 * j;
      __m256 L = _mm256_loadu_ps(l), Rr = _mm256_loadu_ps(rr), X0 = _mm256_loadu_ps(p0), X1 = _mm256_loadu_ps(p1);
      for (int q = 0; q < 4; ++q) {
        L = _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->gli), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->glr), zr[q], L));
        Rr = _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->gri), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->grr), zr[q], Rr));
        X0 = _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->xli), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->gx), zr[q], X0));
        X1 = _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->xri), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->xrr), zr[q], X1));
        const __m256 nr = _mm256_fmsub_ps(zr[q], cr[q], _mm256_mul_ps(zi[q], ci[q]));
        const __m256 ni = _mm256_fmadd_ps(zr[q], ci[q], _mm256_mul_ps(zi[q], cr[q]));
        zr[q] = nr; zi[q] = ni;
      }
      _mm256_storeu_ps(l, L); _mm256_storeu_ps(rr, Rr); _mm256_storeu_ps(p0, X0); _mm256_storeu_ps(p1, X1);
    }
    for (int q = 0; q < 4; ++q) { _mm256_storeu_ps(R[q]->zr, zr[q]); _mm256_storeu_ps(R[q]->zi, zi[q]); }
    return;
  }
  for (int j = a; j < b; ++j) {
    float* l = aL + 8 * j; float* rr = aR + 8 * j;
    __m256 L = _mm256_loadu_ps(l), Rr = _mm256_loadu_ps(rr);
    for (int q = 0; q < 4; ++q) {
      L = _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->gli), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->glr), zr[q], L));
      Rr = _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->gri), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->grr), zr[q], Rr));
      float* p0 = B0[q] + 8 * j; float* p1 = B1[q] + 8 * j;
      _mm256_storeu_ps(p0, _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->xli), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->gx), zr[q], _mm256_loadu_ps(p0))));
      _mm256_storeu_ps(p1, _mm256_fnmadd_ps(_mm256_loadu_ps(R[q]->xri), zi[q], _mm256_fmadd_ps(_mm256_loadu_ps(R[q]->xrr), zr[q], _mm256_loadu_ps(p1))));
      const __m256 nr = _mm256_fmsub_ps(zr[q], cr[q], _mm256_mul_ps(zi[q], ci[q]));
      const __m256 ni = _mm256_fmadd_ps(zr[q], ci[q], _mm256_mul_ps(zi[q], cr[q]));
      zr[q] = nr; zi[q] = ni;
    }
    _mm256_storeu_ps(l, L); _mm256_storeu_ps(rr, Rr);
  }
  for (int q = 0; q < 4; ++q) { _mm256_storeu_ps(R[q]->zr, zr[q]); _mm256_storeu_ps(R[q]->zi, zi[q]); }
}

static inline float hsum(const float* p) {
  __m256 v = _mm256_loadu_ps(p);
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

static const bool check_ = getenv("PN_CHECK") != nullptr;

void Engine::bank_group(int gk, int64_t n0, int len) {
  alignas(32) static thread_local float aL[BLK * 8], aR[BLK * 8], aX[BLK * 8], aX2[BLK * 8];
  std::memset(aL, 0, sizeof(aL)); std::memset(aR, 0, sizeof(aR)); std::memset(aX, 0, sizeof(aX));
  if (cfg_.room_turn) std::memset(aX2, 0, sizeof(aX2));
  bool any = false;
  for (Voice* v : by_[gk]) {
    int a = 0;
    while (!v->dead) {
      int64_t nk = std::max<int64_t>(v->n_next, n0 + a);
      int b = nk < n0 + len ? int(nk - n0) : len;
      if (v->tau_i >= 0 && b > a) {
        Row* q4[4];
        int nq = 0;
        const size_t nrows = v->rows.size();
        for (size_t qi = 0; qi < nrows; ++qi) {
          const int ri = npath_ > 0 && v->border.size() == nrows ? v->rows[v->border[qi]] : v->rows[qi];
          if (ri < 0) continue;
          if (check_ && (ri >= int(rows_.size()) || !rows_[ri].alive)) { std::fprintf(stderr, "bad row %d of voice key %d kind %d (alive %d) at n %lld\n", ri, v->key, v->kind, ri < int(rows_.size()) ? int(rows_[ri].alive) : -1, (long long)n0); std::abort(); }
          if (rows_[ri].muted) continue;
          if (npath_ > 0) {
            Row& rw = rows_[ri];
            for (int c = 0; c < 2; ++c) for (int q = 0; q < rw.pnb[c]; ++q) pused_[size_t(c) * npath_ + rw.pbl[c][q]] = 1;
            if (rw.pnb[0] == 1 && rw.pnb[1] == 1) {
              q4[nq++] = &rw;
              if (nq == 4) { bank_row4_paths(q4, a, b, aL, aR, pacc_.data(), npath_); nq = 0; }
            } else bank_row_paths(rw, a, b, aL, aR, pacc_.data(), npath_);
            continue;
          }
          if (cfg_.room_turn) { bank_row_turn(rows_[ri], a, b, aL, aR, aX, aX2); continue; }
          q4[nq++] = &rows_[ri];
          if (nq == 4) { bank_row4(q4, a, b, aL, aR, aX); nq = 0; }
        }
        for (int q = 0; q < nq; ++q) { if (npath_ > 0) bank_row_paths(*q4[q], a, b, aL, aR, pacc_.data(), npath_); else bank_row(*q4[q], a, b, aL, aR, aX); }
        any = true;
      }
      if (b >= len) break;
      knot(*v, n0 + b);
      a = b;
    }
  }
  gUsed_[gk] = any;
  if (!any) return;
  for (int j = 0; j < len; ++j) {
    gL_[gk * BLK + j] = hsum(aL + 8 * j);
    gR_[gk * BLK + j] = hsum(aR + 8 * j);
    gX_[gk * BLK + j] = hsum(aX + 8 * j);
    if (cfg_.room_turn) gX2_[gk * BLK + j] = hsum(aX2 + 8 * j);
  }
}

void Engine::render_bank(int64_t n0, int len) {
  if (by_.size() != 89) by_.assign(89, {});
  gL_.resize(88 * BLK); gR_.resize(88 * BLK); gX_.resize(88 * BLK); gX2_.resize(88 * BLK); gUsed_.assign(88, 0);
  for (auto& q : by_) q.clear();
  for (auto& v : voices_) if (v && !v->dead) by_[v->group].push_back(v.get());
  std::vector<int>& jobs = jobs_;
  jobs.clear();
  for (int gk = 0; gk < 88; ++gk) if (!by_[gk].empty()) jobs.push_back(gk);
  // the heaviest first (rows a group), so that the workers end together
  std::sort(jobs.begin(), jobs.end(), [&](int a, int b) {
    size_t na = 0, nb = 0;
    for (Voice* v : by_[a]) na += v->rows.size();
    for (Voice* v : by_[b]) nb += v->rows.size();
    return na > nb;
  });
  if ((int)pool_.size() != cfg_.threads) pool_.start(cfg_.threads);
  if (npath_ > 0) {                                   // the paths' buses are shared: one thread
    for (size_t j = 0; j < jobs.size(); ++j) bank_group(jobs[j], n0, len);
  } else {
  int* J = jobs.data();
  std::function<void(int)> f = [this, J, n0, len](int j) { bank_group(J[j], n0, len); };
  pool_.run(int(jobs.size()), f);
  }
  static const bool kp = getenv("PN_KEYPEAK") != nullptr;   // a check: a key's group louder than 1 (raw) in a block
  for (int gk : jobs) {
    if (!gUsed_[gk]) continue;
    if (kp) { float m = 0; for (int j = 0; j < len; ++j) m = std::max(m, std::fabs(gL_[gk * BLK + j])); if (m > 1.0f) { std::fprintf(stderr, "keypeak n %lld key %d %.2f dB voices", (long long)n0, gk + 21, 20 * std::log10(m)); for (Voice* v : by_[gk]) std::fprintf(stderr, " [kind %d on %.4f tau_i %.4f pj %d lent %d touch %u]", v->kind, v->on, v->tau_i, v->pj != nullptr, v->lent, v->touch); std::fprintf(stderr, "\n"); } }
    const int dl = cfg_.unit ? 0 : mic_delay_[gk], dr = cfg_.unit ? 0 : mic_delay_[88 + gk];
    for (int j = 0; j < len; ++j) {
      outL_[(n0 + j + dl) & (RING - 1)] += gL_[gk * BLK + j];
      outR_[(n0 + j + dr) & (RING - 1)] += gR_[gk * BLK + j];
      feed_[(n0 + j) & (RING - 1)] += gX_[gk * BLK + j];
      if (cfg_.room_turn) feedR_[(n0 + j) & (RING - 1)] += gX2_[gk * BLK + j];
    }
  }
}

void Engine::render_noise(int64_t n0) {
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{st_.t_noise_only, std::chrono::steady_clock::now()};
  // each group's variance by band at every 8th sample (from the events' knots; 0 before an event), its root straight between
  constexpr int SUB = 8, NPT = BLK / SUB + 1;
  static thread_local std::vector<double> v;
  v.assign(size_t(NB_) * NPT, 0.0);
  for (int g = 0; g < 89; ++g) {
    auto& G = ngr_[g];
    if (G.ev.empty()) { for (int b = 0; b < NB_; ++b) nlev_[size_t(g) * NB_ + b] = 0; continue; }
    std::fill(v.begin(), v.end(), 0.0);
    bool any = false;
    for (size_t e = 0; e < G.ev.size();) {
      NoiseEv& E = G.ev[e];
      const double tl = E.knots[E.nk + 1];
      if (double(n0 - E.n0) / sr_ > tl) { G.ev.erase(G.ev.begin() + e); continue; }
      if (!E.var && E.own.empty()) {                   // the pedal's: its table by direction
        E.own.resize(size_t(NB_) * E.nk);
        int d = E.strike ? 1 : 0;
        for (size_t i = 0; i < E.own.size(); ++i) E.own[i] = float(FV_ * std::exp(ped_noise_[size_t(d) * NB_ * E.nk + i] * LN10_10));
      }
      const float* var = E.var ? E.var : E.own.data();
      const int nkt = E.nk + 2;
      for (int q = 0; q < NPT; ++q) {
        const double x = double(n0 + q * SUB - E.n0) / sr_;
        if (x < 0 || x >= E.knots[nkt - 1]) continue;  // from the event on (no look-ahead)
        int s = 0;
        while (s < nkt - 2 && x >= E.knots[s + 1]) ++s;
        const double u = (x - E.knots[s]) / (E.knots[s + 1] - E.knots[s]);
        for (int b = 0; b < NB_; ++b) {
          const float* vb = var + size_t(b) * E.nk;
          const double a0 = (s == 0) ? 0.0 : vb[s - 1];
          const double c0 = (s + 1 >= nkt - 1) ? 0.0 : vb[s];
          v[size_t(b) * NPT + q] += (a0 * (1 - u) + c0 * u) * E.scale[b];
        }
        any = true;
      }
      ++e;
    }
    if (!any) { for (int b = 0; b < NB_; ++b) nlev_[size_t(g) * NB_ + b] = 0; continue; }
    for (int b = 0; b < NB_; ++b) nlev_[size_t(g) * NB_ + b] = v[size_t(b) * NPT + NPT - 1] * nshare_[b];
    const int key = g < 88 ? g : 39;
    const int dl = cfg_.unit ? 0 : mic_delay_[key], dr = cfg_.unit ? 0 : mic_delay_[88 + key];
    const double sx = g < 88 ? std::sqrt(double(room_send_[key])) : 1.0;
    for (int b = 0; b < NB_; ++b) {
      const double* vb = v.data() + size_t(b) * NPT;
      bool on = false;
      for (int q = 0; q < NPT; ++q) on |= vb[q] > 0;
      if (!on) continue;
      if (!ngate_[size_t(g) * NB_ + b]) {              // pruned while under (the check draws its numbers anyway)
        if (cfg_.prune_check) for (int q = 0; q < NPT - 1; ++q) if (vb[q] > 0 || vb[q + 1] > 0) for (int j = 0; j < SUB; ++j) (void)wnoise();
        continue;
      }
      const double gl = cfg_.unit ? 1.0 : mic_band_[(size_t(0) * 88 + key) * NB_ + b], gr = cfg_.unit ? 0.0 : mic_band_[(size_t(1) * 88 + key) * NB_ + b];
      double* L = nbuf_[0].data() + size_t(b) * RING;
      double* R = nbuf_[1].data() + size_t(b) * RING;
      double* X = nbuf_[2].data() + size_t(b) * RING;
      for (int q = 0; q < NPT - 1; ++q) {
        const double s0 = std::sqrt(vb[q]), s1 = std::sqrt(vb[q + 1]), ds = (s1 - s0) / SUB;
        if (s0 <= 0 && s1 <= 0) continue;
        for (int j = 0; j < SUB; ++j) {
          const int n = q * SUB + j;
          const double w = wnoise() * (s0 + ds * j);
          L[(n0 + n + dl) & (RING - 1)] += w * gl;
          R[(n0 + n + dr) & (RING - 1)] += w * gr;
          X[(n0 + n) & (RING - 1)] += w * sx;
        }
      }
    }
  }
  // the bands' filters, one a band an output, and out
  for (int o = 0; o < 3; ++o)
    for (int b = 0; b < NB_; ++b) {
      double* x = nbuf_[o].data() + size_t(b) * RING;
      double* zs = sosz_.data() + (size_t(o) * NB_ + b) * 6;
      const double* S = sos_.data() + size_t(b) * 18;
      {                                                // a band with no input and its state died away: nothing to add (exact to 1e-20)
        bool quiet = true;
        for (int q = 0; q < 6 && quiet; ++q) quiet = std::fabs(zs[q]) < 1e-20;
        for (int j = 0; j < BLK && quiet; ++j) quiet = x[(n0 + j) & (RING - 1)] == 0.0;
        if (quiet) continue;
      }
      for (int j = 0; j < BLK; ++j) {
        double y = x[(n0 + j) & (RING - 1)];
        x[(n0 + j) & (RING - 1)] = 0;
        for (int s = 0; s < 3; ++s) {               // direct form II transposed
          const double* c = S + 6 * s;
          double* z = zs + 2 * s;
          double out = c[0] * y + z[0];
          z[0] = c[1] * y - c[4] * out + z[1];
          z[1] = c[2] * y - c[5] * out;
          y = out;
        }
        float f = float(y);
        if (o == 0) outL_[(n0 + j) & (RING - 1)] += f;
        else if (o == 1) outR_[(n0 + j) & (RING - 1)] += f;
        else { feed_[(n0 + j) & (RING - 1)] += f; if (cfg_.room_turn) feedR_[(n0 + j) & (RING - 1)] += f; }
      }
    }
}

// ring_ahead: the sources at grid point ng (the struck network reads them at knots), the free strings, the pedal and the knocks due: the job's inputs
void Engine::ring_src(int64_t ng) {
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{st_.t_rsrc, std::chrono::steady_clock::now()};
  const double t = double(ng) / sr_, dt = 240.0 / sr_;
  const float* tint = tint_part_.p(size_t(cfg_.file) * NP_);
  std::fill(rS_.begin(), rS_.end(), 0.0);
  rSn_.assign(rS_.size(), 0.0);
  for (auto& vp : voices_) {
    Voice& v = *vp;
    if (v.kind != 0 || v.dead || v.tau_i < 0) continue;
    const double tau = t - v.t0;
    if (tau < 0) continue;
    const double d = v.tau_n - v.tau_i;
    for (int ri : v.rows) {
      if (ri < 0) continue;
      const Row& r = rows_[ri];
      if (r.twin) continue;
      const int c = r.part, p = p0_[v.key] + c;
      const double El = v.E0[c] + (d > 0 ? (v.E1[c] - v.E0[c]) / d * (tau - v.tau_i) : 0.0) - tint[p];
      double s = 0;
      Row& rw = rows_[ri];
      if (rw.rs_tau >= 0 && std::fabs(tau - rw.rs_tau - dt) < 1e-9) {
        for (int l = 0; l < r.n; ++l) { rw.rsm[l] *= rw.rsf[l]; s += r.e0[l] * rw.rsm[l]; }
      } else {
        for (int l = 0; l < r.n; ++l) { rw.rsm[l] = std::exp(-2 * r.r0[l] * tau); rw.rsf[l] = std::exp(-2 * r.r0[l] * dt); s += r.e0[l] * rw.rsm[l]; }
      }
      rw.rs_tau = tau;
      if (g_nan && g_nan_shown < 20 && !(std::fabs(s * std::exp(El * LN10_10)) < 1e20)) { ++g_nan_shown; std::fprintf(stderr, "NAN source at step %lld: voice key %d on %.6f part %d: s %g El %g (E0 %g E1 %g tau_i %.9f tau_n %.9f tau %.9f) pj %d touch %u\n", (long long)ng, v.key + 21, v.on, c, s, El, v.E0[c], v.E1[c], v.tau_i, v.tau_n, tau, v.pj != nullptr, v.touch); }
      rS_[p] += s * std::exp(El * LN10_10);
      double cx = 0;
      if (!v.dl.empty()) cx = v.dl[c] - (v.D[c] + (v.phi[c] - 1) * part_ring_rate_[p] * (tau - v.tau_i)) / LN10_20;
      rSn_[p] += s * std::exp((El - cx) * LN10_10);
    }
  }
  float pv = 0;
  for (auto it = sus_.rbegin(); it != sus_.rend(); ++it) if (it->t <= t + 1e-9) { pv = it->v; break; }
  for (int k = 0; k < 88; ++k) rdk_[k] = (key_down_[k] || !has_law_[k]) ? 1.0 : 1.0 - contact_flat(pv, k);
  RingJob& J = rjob_[rjob_i_ < 0 ? 0 : 1 - rjob_i_];
  J.pv = pv; J.pv4 = pedal_raw(t - 0.04);
  std::memcpy(J.dk, rdk_, sizeof(rdk_));
  J.knocks.clear();
  for (size_t i = 0; i < knocks_.size();) {
    if (knocks_[i].step > ng) { ++i; continue; }
    J.knocks.push_back(knocks_[i]);
    knocks_.erase(knocks_.begin() + i);
  }
  J.gated = cfg_.prune && (cfg_.prune_parts & 4);
  if (J.gated) { J.gate = rgate_; std::memcpy(J.plim, plim_, sizeof(plim_)); }
  J.wantA = cfg_.prune || cfg_.prune_count;
}

// ring_ahead: the rest of the grid step at ng (the knocks, the network, the energy, the sinusoids for the 10 ms from ng + 240), on what only the jobs touch
void Engine::ring_job_run(RingJob& J) {
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{S().t_ringstep, std::chrono::steady_clock::now()};
  S().n_ring++;
  const int64_t ng = J.ng, nh = ng + 240;            // inputs read at ng, heard from nh
  const int NPt = p0_.back();
  const double dt = 240.0 / sr_;
  std::fill(rIn_.begin(), rIn_.end(), 0.0);
  std::fill(rI0_.begin(), rI0_.end(), 0.0);
  for (size_t c = 0; c < rpa_.size(); ++c) {
    const double s = rS_[rpa_[c]];
    if (s <= 0) continue;
    rIn_[rpb_[c]] += ring_way_[c] * s * dt;
    rI0_[rpb_[c]] += ring_way0_[c] * s * dt;
  }
  const int NKF = ring_knock_.s[2];
  for (const Knock& kn : J.knocks) {
    const int sk = kn.key;
    const float* D = ring_knock_.p((size_t(sk) * nv_ + kn.vi) * NKF);
    for (int p = 0; p < NPt; ++p) {
      const int kb = kof_[p];
      if (kb == sk) continue;
      const int j = std::min(ring_fj_[p], NKF - 2);
      const double Dp = D[j] * (1 - ring_fu_[p]) + D[j + 1] * ring_fu_[p];
      rIn_[p] += std::exp(ring_kg_[0] + ring_ks_[0] * ring_oct_[p] + ring_kk_[kb] + ring_kp_[size_t(sk) * 88 + kb]) * Dp;
      rI0_[p] += std::exp(ring_kg0_[0] + ring_ks0_[0] * ring_oct_[p] + ring_kk0_[kb] + ring_kp0_[size_t(sk) * 88 + kb]) * Dp;
    }
    S().n_knock++;
  }
  if (g_nan && g_nan_shown < 20) for (int p = 0; p < NPt; ++p) if (!(rIn_[p] < 1e20) || !(rI0_[p] < 1e20)) { ++g_nan_shown; std::fprintf(stderr, "NAN ring input step %lld partial %d: rIn %g rI0 %g rS %g knocks %zu\n", (long long)ng, p, rIn_[p], rI0_[p], rS_[p], J.knocks.size()); break; }
  const double* dk = J.dk;
  const double fi = std::exp(double(ring_damp_[0])), fd = std::exp(double(ring_damp_[1]));
  const double lim = std::pow(10.0, cfg_.quiet_db / 10.0);
  static const bool no_rnet = getenv("PN_NORNET") != nullptr;
  if (no_rnet) rnf_.assign(rnf_.size(), 1.0);
  if (!no_rnet && cfg_.ctx && !rnet_.empty()) ring_net_eval(J.pv, J.pv4, dk, fi, int(ring_count_++ % 4));   // ring_spread: queued, made after the energy below
  const bool rn = cfg_.ctx && !rnet_.empty();
  for (int p = 0; p < NPt; ++p) {
    const int k = kof_[p];
    const double rb = ring_rate_[p], rho = rRho_[p];
    const double d = dk[k];
    const double eff = d * 2 * rb * (rn ? rnf_[4 * p + 1] : 1.0) + (1 - d) * rho * fd * (rn ? rnf_[4 * p + 3] : 1.0);
    const double In = d * rIn_[p] * (rn ? rnf_[4 * p + 0] : 1.0) + (1 - d) * rI0_[p] * fi * (rn ? rnf_[4 * p + 2] : 1.0);
    rE_[p] = rE_[p] * std::exp(-eff * dt) + In;
    rA0_[p] = rA1_[p];
    const double E = rE_[p] * rTintE_[p];
    rA1_[p] = E > lim ? std::sqrt(2 * E) : 0.0;
  }
  if (rq_done_ < rq_n_) ring_net_lanes(rq_done_, rq_n_);   // ring_spread: this step's network, for the next step on (as ring_spread's three blocks)
  {
    static FILE* rd = getenv("PN_RINGDUMP") ? std::fopen(getenv("PN_RINGDUMP"), "wb") : nullptr;
    static const long long rfrom = getenv("PN_RINGDUMP_FROM") ? atoll(getenv("PN_RINGDUMP_FROM")) : 0;
    if (rd && ng >= rfrom) { std::vector<float> a(rA1_.begin(), rA1_.end()); int64_t g = ng; std::fwrite(&g, sizeof(g), 1, rd); std::fwrite(a.data(), sizeof(float), a.size(), rd); }
  }
  J.reopen.clear();
  if (J.gated)
    for (int p = 0; p < NPt; ++p)
      if (!J.gate[p]) { const double Am = std::max(rA0_[p], rA1_[p]); if (Am * Am / 2 >= J.plim[rband_[p]]) { J.gate[p] = 1; J.reopen.push_back(p); } }
  J.rows.clear();
  RRow cur{};                                         // zeroed: the kernel sums all eight lanes, a last row of fewer must have silent ones
  for (int pi = 0; pi < NPt; ++pi) {
    const int p = npath_ > 0 ? rorder_[pi] : pi;
    if (rA0_[p] <= 0 && rA1_[p] <= 0) continue;
    if (J.gated && !J.gate[p]) continue;
    const int k = kof_[p], l = cur.n;
    const double th = TWO_PI * (std::fmod(rf_[p] * double(nh) / sr_, 1.0) + rph_[p]), w = TWO_PI * rf_[p] / sr_;
    cur.zr[l] = float(std::cos(th)); cur.zi[l] = float(std::sin(th));
    cur.rr[l] = float(std::cos(w)); cur.ri[l] = float(std::sin(w));
    cur.a[l] = float(rA0_[p]); cur.da[l] = float((rA1_[p] - rA0_[p]) / 240.0);
    const double gl_r = mic_part_raw_[(size_t(0) * NP_ + p) * 2], gl_i = mic_part_raw_[(size_t(0) * NP_ + p) * 2 + 1];
    const double gr_r = mic_part_raw_[(size_t(1) * NP_ + p) * 2], gr_i = mic_part_raw_[(size_t(1) * NP_ + p) * 2 + 1];
    cur.glr[l] = float(gl_i); cur.gli[l] = float(-gl_r);
    cur.grr[l] = float(gr_i); cur.gri[l] = float(-gr_r);
    if (cfg_.unit) { cur.glr[l] = 0; cur.gli[l] = -1; cur.grr[l] = 0; cur.gri[l] = 0; }
    cur.gx[l] = float(std::sqrt(double(room_send_[k])));
    cur.xlr[l] = 0; cur.xli[l] = -cur.gx[l]; cur.xrr[l] = 0; cur.xri[l] = -cur.gx[l];
    if (cfg_.room_turn && Hn_) {
      turn_gains(rf_[p], cur.glr[l], cur.gli[l], 0, cur.gx[l], 0, cur.xlr[l], cur.xli[l]);
      turn_gains(rf_[p], cur.grr[l], cur.gri[l], 0, cur.gx[l], 1, cur.xrr[l], cur.xri[l]);
    }
    if (npath_ > 0) {
      for (int c = 0; c < 2; ++c) {
        const float tr = prt_[(rfo_ + size_t(c) * NP_ + p) * 2], ti = prt_[(rfo_ + size_t(c) * NP_ + p) * 2 + 1], sq = cur.gx[l];
        cur.pb[c][l] = (unsigned char)prb_[rfo_ + size_t(c) * NP_ + p];
        if (c == 0) { cur.xlr[l] = sq * ti; cur.xli[l] = -sq * tr; } else { cur.xrr[l] = sq * ti; cur.xri[l] = -sq * tr; }
      }
    }
    if (++cur.n == LANES) { J.rows.push_back(cur); cur = RRow(); }
  }
  if (cur.n) J.rows.push_back(cur);
  if (npath_ > 0)
    for (RRow& r : J.rows)
      for (int c = 0; c < 2; ++c) {
        r.pnb[c] = 0;
        for (int l = 0; l < r.n; ++l) {
          int q = 0;
          while (q < r.pnb[c] && r.pbl[c][q] != r.pb[c][l]) ++q;
          if (q == r.pnb[c]) { r.pbl[c][q] = r.pb[c][l]; r.pmk[c][q] = 0; ++r.pnb[c]; }
          r.pmk[c][q] |= (unsigned char)(1u << l);
        }
      }
  S().n_rrow += (long long)J.rows.size();
  if (J.wantA) { J.A0 = rA0_; J.A1 = rA1_; }
}

double Engine::contact_flat(float pv, int k) const {   // the law's contact at 1 kHz without the tilt (Ring.freedom)
  double v = pv;
  int n = int(ped_knots_.size());
  int j = int(std::upper_bound(ped_knots_.begin(), ped_knots_.end(), float(v)) - ped_knots_.begin()) - 1;
  j = std::clamp(j, 0, n - 2);
  double u = std::clamp((v - ped_knots_[j]) / (ped_knots_[j + 1] - ped_knots_[j]), 0.0, 1.0);
  double z = x_z_[j] * (1 - u) + x_z_[j + 1] * u;
  return 1 - std::clamp((v - PIN_) / PIN_, 0.0, 1.0) / (1 + std::exp(-(z - x_key_[k])));
}

void Engine::ring_step(int64_t ng) {
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{st_.t_ringstep, std::chrono::steady_clock::now()};
  st_.n_ring++;
  const int NPt = p0_.back();
  const double t = double(ng) / sr_, dt = 240.0 / sr_;
  const float* tint = tint_part_.p(size_t(cfg_.file) * NP_);
  // the sources: every sounding strike partial's power (its members' modes under its curve, without the colour)
  auto tq0 = std::chrono::steady_clock::now();
  std::fill(rS_.begin(), rS_.end(), 0.0);
  rSn_.assign(rS_.size(), 0.0);
  for (auto& vp : voices_) {
    Voice& v = *vp;
    if (v.kind != 0 || v.dead || v.tau_i < 0) continue;
    const double tau = t - v.t0;
    if (tau < 0) continue;
    const double d = v.tau_n - v.tau_i;
    for (int ri : v.rows) {
      if (ri < 0) continue;
      const Row& r = rows_[ri];
      if (r.twin) continue;
      const int c = r.part, p = p0_[v.key] + c;
      const double El = v.E0[c] + (d > 0 ? (v.E1[c] - v.E0[c]) / d * (tau - v.tau_i) : 0.0) - tint[p];
      double s = 0;
      Row& rw = rows_[ri];
      if (rw.rs_tau >= 0 && std::fabs(tau - rw.rs_tau - dt) < 1e-9) {        // the next grid step: each member's decay by its factor a step
        for (int l = 0; l < r.n; ++l) { rw.rsm[l] *= rw.rsf[l]; s += r.e0[l] * rw.rsm[l]; }
      } else {
        for (int l = 0; l < r.n; ++l) { rw.rsm[l] = std::exp(-2 * r.r0[l] * tau); rw.rsf[l] = std::exp(-2 * r.r0[l] * dt); s += r.e0[l] * rw.rsm[l]; }
      }
      rw.rs_tau = tau;
      rS_[p] += s * std::exp(El * LN10_10);
      double cx = 0;                                   // the network's part of the envelope now
      if (!v.dl.empty()) cx = v.dl[c] - (v.D[c] + (v.phi[c] - 1) * part_ring_rate_[p] * (tau - v.tau_i)) / LN10_20;
      rSn_[p] += s * std::exp((El - cx) * LN10_10);
    }
  }
  auto tq1 = std::chrono::steady_clock::now();
  st_.t_rsrc += std::chrono::duration<double>(tq1 - tq0).count();
  std::fill(rIn_.begin(), rIn_.end(), 0.0);
  std::fill(rI0_.begin(), rI0_.end(), 0.0);
  for (size_t c = 0; c < rpa_.size(); ++c) {
    const double s = rS_[rpa_[c]];
    if (s <= 0) continue;
    rIn_[rpb_[c]] += ring_way_[c] * s * dt;
    rI0_[rpb_[c]] += ring_way0_[c] * s * dt;
  }
  // the knocks of the strikes whose hammer falls at or before this step
  auto tq2 = std::chrono::steady_clock::now();
  const int NKF = ring_knock_.s[2];
  for (size_t i = 0; i < knocks_.size();) {
    if (knocks_[i].step > ng) { ++i; continue; }
    const int sk = knocks_[i].key;
    const float* D = ring_knock_.p((size_t(sk) * nv_ + knocks_[i].vi) * NKF);
    for (int p = 0; p < NPt; ++p) {
      const int kb = kof_[p];
      if (kb == sk) continue;
      const int j = std::min(ring_fj_[p], NKF - 2);
      const double Dp = D[j] * (1 - ring_fu_[p]) + D[j + 1] * ring_fu_[p];
      rIn_[p] += std::exp(ring_kg_[0] + ring_ks_[0] * ring_oct_[p] + ring_kk_[kb] + ring_kp_[size_t(sk) * 88 + kb]) * Dp;
      rI0_[p] += std::exp(ring_kg0_[0] + ring_ks0_[0] * ring_oct_[p] + ring_kk0_[kb] + ring_kp0_[size_t(sk) * 88 + kb]) * Dp;
    }
    knocks_.erase(knocks_.begin() + i);
    st_.n_knock++;
  }
  st_.t_knock += std::chrono::duration<double>(std::chrono::steady_clock::now() - tq2).count();
  // how free each string is (held, undamped, or the damper off: the raw pedal's value), the decay, the energy
  float pv = 0;
  for (auto it = sus_.rbegin(); it != sus_.rend(); ++it) if (it->t <= t + 1e-9) { pv = it->v; break; }
  double dk[88];
  for (int k = 0; k < 88; ++k) rdk_[k] = dk[k] = (key_down_[k] || !has_law_[k]) ? 1.0 : 1.0 - contact_flat(pv, k);
  const double fi = std::exp(double(ring_damp_[0])), fd = std::exp(double(ring_damp_[1]));
  const double lim = std::pow(10.0, cfg_.quiet_db / 10.0);
  // the ringing partials' network (spec_music2.Context.ringing) every 4th step, held between: the learnt weights for a free string, the start's for a damped one
  static const bool no_rnet = getenv("PN_NORNET") != nullptr;
  if (no_rnet) rnf_.assign(rnf_.size(), 1.0);
  if (!no_rnet && cfg_.ctx && !rnet_.empty()) {      // every partial every 4th step; a quarter of them a step (partial p at steps = p mod 4)
    const float pv4 = pedal_raw(t - 0.04);
    ring_net_eval(pv, pv4, dk, fi, int(ring_count_++ % 4));
  }
  const bool rn = cfg_.ctx && !rnet_.empty();
  for (int p = 0; p < NPt; ++p) {
    const int k = kof_[p];
    const double rb = ring_rate_[p], rho = rRho_[p];
    const double d = dk[k];
    const double eff = d * 2 * rb * (rn ? rnf_[4 * p + 1] : 1.0) + (1 - d) * rho * fd * (rn ? rnf_[4 * p + 3] : 1.0);
    const double In = d * rIn_[p] * (rn ? rnf_[4 * p + 0] : 1.0) + (1 - d) * rI0_[p] * fi * (rn ? rnf_[4 * p + 2] : 1.0);
    rE_[p] = rE_[p] * std::exp(-eff * dt) + In;
    rA0_[p] = rA1_[p];
    const double E = rE_[p] * rTintE_[p];
    rA1_[p] = E > lim ? std::sqrt(2 * E) : 0.0;
  }
  {                                                   // a check: every string partial's amplitude at each step from PN_RINGDUMP_FROM (samples) on, float32
    static FILE* rd = getenv("PN_RINGDUMP") ? std::fopen(getenv("PN_RINGDUMP"), "wb") : nullptr;
    static const long long rfrom = getenv("PN_RINGDUMP_FROM") ? atoll(getenv("PN_RINGDUMP_FROM")) : 0;
    if (rd && ng >= rfrom) { std::vector<float> a(rA1_.begin(), rA1_.end()); std::fwrite(&ng, sizeof(ng), 1, rd); std::fwrite(a.data(), sizeof(float), a.size(), rd); }
  }
  if (cfg_.prune && (cfg_.prune_parts & 4))           // a gated partial that this step lifts over the last decision's limit sounds again
    for (int p = 0; p < NPt; ++p)
      if (!rgate_[p]) { const double Am = std::max(rA0_[p], rA1_[p]); if (Am * Am / 2 >= plim_[rband_[p]]) rgate_[p] = 1; }
  // the sinusoids for the next 10 ms: from the last step's amplitude to this one's (10 ms late), phases from double
  struct Tm2 { double& acc; std::chrono::steady_clock::time_point t; ~Tm2() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tmr_{st_.t_rrows, std::chrono::steady_clock::now()};
  rrows_.clear();
  RRow cur{};                                         // zeroed: the kernel sums all eight lanes, a last row of fewer must have silent ones
  for (int pi = 0; pi < NPt; ++pi) {
    const int p = npath_ > 0 ? rorder_[pi] : pi;
    if (rA0_[p] <= 0 && rA1_[p] <= 0) continue;
    if (!rgate_[p]) continue;                          // pruned while under
    const int k = kof_[p], l = cur.n;
    const double th = TWO_PI * (std::fmod(rf_[p] * double(ng) / sr_, 1.0) + rph_[p]), w = TWO_PI * rf_[p] / sr_;
    cur.zr[l] = float(std::cos(th)); cur.zi[l] = float(std::sin(th));
    cur.rr[l] = float(std::cos(w)); cur.ri[l] = float(std::sin(w));
    cur.a[l] = float(rA0_[p]); cur.da[l] = float((rA1_[p] - rA0_[p]) / 240.0);
    // sin(theta + angle G) |G| = Re(G e^{i theta} e^{-i pi / 2})
    const double gl_r = mic_part_raw_[(size_t(0) * NP_ + p) * 2], gl_i = mic_part_raw_[(size_t(0) * NP_ + p) * 2 + 1];
    const double gr_r = mic_part_raw_[(size_t(1) * NP_ + p) * 2], gr_i = mic_part_raw_[(size_t(1) * NP_ + p) * 2 + 1];
    cur.glr[l] = float(gl_i); cur.gli[l] = float(-gl_r);
    cur.grr[l] = float(gr_i); cur.gri[l] = float(-gr_r);
    if (cfg_.unit) { cur.glr[l] = 0; cur.gli[l] = -1; cur.grr[l] = 0; cur.gri[l] = 0; }
    cur.gx[l] = 0;                                     // the feed: sq sin(theta + ph) = Re(-i e^{i theta}) sq: set below through gli-like terms
    cur.gx[l] = float(std::sqrt(double(room_send_[k])));
    // the feed as Re(c z): unturned c = -i sq (sq sin); turned per microphone against the direct c = glr + i gli (no delay)
    cur.xlr[l] = 0; cur.xli[l] = -cur.gx[l]; cur.xrr[l] = 0; cur.xri[l] = -cur.gx[l];
    if (cfg_.room_turn && Hn_) {
      turn_gains(rf_[p], cur.glr[l], cur.gli[l], 0, cur.gx[l], 0, cur.xlr[l], cur.xli[l]);
      turn_gains(rf_[p], cur.grr[l], cur.gri[l], 0, cur.gx[l], 1, cur.xrr[l], cur.xri[l]);
    }
    if (npath_ > 0) {                                  // the string's bus and turn per microphone (Live.ring_paths): sq sin(theta + arg turn) = Re(-i sq turn e^{i theta})
      for (int c = 0; c < 2; ++c) {
        const float tr = prt_[(rfo_ + size_t(c) * NP_ + p) * 2], ti = prt_[(rfo_ + size_t(c) * NP_ + p) * 2 + 1], sq = cur.gx[l];
        cur.pb[c][l] = (unsigned char)prb_[rfo_ + size_t(c) * NP_ + p];
        if (c == 0) { cur.xlr[l] = sq * ti; cur.xli[l] = -sq * tr; } else { cur.xrr[l] = sq * ti; cur.xri[l] = -sq * tr; }
      }
    }
    if (++cur.n == LANES) { rrows_.push_back(cur); cur = RRow(); }
  }
  if (cur.n) rrows_.push_back(cur);
  if (npath_ > 0)
    for (RRow& r : rrows_)
      for (int c = 0; c < 2; ++c) {
        r.pnb[c] = 0;
        for (int l = 0; l < r.n; ++l) {
          int q = 0;
          while (q < r.pnb[c] && r.pbl[c][q] != r.pb[c][l]) ++q;
          if (q == r.pnb[c]) { r.pbl[c][q] = r.pb[c][l]; r.pmk[c][q] = 0; ++r.pnb[c]; }
          r.pmk[c][q] |= (unsigned char)(1u << l);
        }
      }
  st_.n_rrow += (long long)rrows_.size();
}

// a 21-32-32-2 network on eight inputs at a time: X [21][8] (inputs by lane), out [2][8]
static inline void mlp_21(const float* w, const float* X, float* out) {
  const float* W1 = w; const float* b1 = W1 + 21 * 32; const float* W2 = b1 + 32; const float* b2 = W2 + 32 * 32; const float* W3 = b2 + 32; const float* b3 = W3 + 2 * 32;
  __m256 h1[32], h2[32];
  for (int o = 0; o < 32; ++o) {
    __m256 a = _mm256_set1_ps(b1[o]);
    for (int i = 0; i < 21; ++i) a = _mm256_fmadd_ps(_mm256_set1_ps(W1[o * 21 + i]), _mm256_loadu_ps(X + 8 * i), a);
    h1[o] = tanh8(a);
  }
  for (int o = 0; o < 32; ++o) {
    __m256 a = _mm256_set1_ps(b2[o]);
    for (int i = 0; i < 32; ++i) a = _mm256_fmadd_ps(_mm256_set1_ps(W2[o * 32 + i]), h1[i], a);
    h2[o] = tanh8(a);
  }
  for (int o = 0; o < 2; ++o) {
    __m256 a = _mm256_set1_ps(b3[o]);
    for (int i = 0; i < 32; ++i) a = _mm256_fmadd_ps(_mm256_set1_ps(W3[o * 32 + i]), h2[i], a);
    _mm256_storeu_ps(out + 8 * o, a);
  }
}

void Engine::ring_net_eval(float pv, float pv4, const double* dk, double fi, int phase) {
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{S().t_rnet, std::chrono::steady_clock::now()};
  const int NPt = p0_.back();
  if (int(rnf_.size()) != 4 * NPt) rnf_.assign(4 * size_t(NPt), 1.0);
  if (rq_done_ < rq_n_) ring_net_lanes(rq_done_, rq_n_);   // spread: what is left of the last step's lanes, before this step uses the factors
  // only the partials that take something in or still ring (the factors of the others change nothing), and each network only where its weight is not 0: the learnt one on free
  // strings (d > 0), the start's on damped ones (d < 1); a factor not made is held from its last making (Python makes both every 40 ms and mixes them by d)
  static thread_local std::vector<int> act[2];
  act[0].clear(); act[1].clear();
  const double thr = std::pow(10.0, (cfg_.quiet_db - 30.0) / 10.0);   // 30 dB under what is drawn at all (quiet_db): its factors change nothing heard
  for (int p = phase; p < NPt; p += 4) {
    if (!(rIn_[p] > thr || rI0_[p] > thr || rE_[p] > thr)) continue;
    const double d = dk[kof_[p]];
    if (d > 1e-9) act[1].push_back(p);
    if (d < 1 - 1e-9) act[0].push_back(p);
  }
  // the lanes: eight partials of one network each, their inputs now
  const size_t nl = (act[0].size() + 7) / 8 + (act[1].size() + 7) / 8;
  rqX_.resize(nl * 21 * 8); rqP_.resize(nl * 8); rqW_.resize(nl);
  size_t li = 0;
  for (int w = 0; w < 2; ++w) {
    const std::vector<int>& A = act[w];
    for (size_t a = 0; a < A.size(); a += 8, ++li) {
      const int nlv = int(std::min<size_t>(8, A.size() - a));
      float* X = rqX_.data() + li * 168;
      rqW_[li] = char(w);
      for (int l = 0; l < 8; ++l) {
        const int p = A[a + std::min(l, nlv - 1)], k = kof_[p];
        rqP_[li * 8 + l] = l < nlv ? p : -1;
        const double d = dk[k];
        const double tin = d * rIn_[p] + (1 - d) * rI0_[p] * fi;
        X[0 * 8 + l] = float(d); X[1 * 8 + l] = pv / 127.0f; X[2 * 8 + l] = (pv - pv4) / 64.0f;
        X[3 * 8 + l] = float((std::log10(tin + 1e-14) + 6) / 3);
        X[4 * 8 + l] = float(std::log2(std::max(rf_[p], 1.0) / 440.0) / 4);
        for (int q = 0; q < 16; ++q) X[(5 + q) * 8 + l] = key_vec_[size_t(k) * 16 + q];
      }
    }
  }
  rq_n_ = nl; rq_done_ = 0;
  if (!cfg_.ring_spread) ring_net_lanes(0, nl);       // now, for this step
  else rq_chunk_ = (nl + 2) / 3;                      // over the next three blocks, for the next step on
}

void Engine::ring_net_lanes(size_t a, size_t b) {
  struct Tm { double& acc; std::chrono::steady_clock::time_point t; ~Tm() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } tm_{S().t_rnet, std::chrono::steady_clock::now()};
  alignas(32) float o[16];
  for (size_t li = a; li < b; ++li) {
    const int w = rqW_[li];
    mlp_21(w ? rnet_.data() : rnet0_.data(), rqX_.data() + li * 168, o);
    S().n_rnet++;
    for (int l = 0; l < 8; ++l) {
      const int p = rqP_[li * 8 + l];
      if (p < 0) continue;
      rnf_[4 * p + (w ? 0 : 2)] = std::exp(2.0 * std::tanh(double(o[l])));
      rnf_[4 * p + (w ? 1 : 3)] = std::exp(2.0 * std::tanh(double(o[8 + l])));
    }
  }
  rq_done_ = std::max(rq_done_, b);
}

void Engine::render_ring(int64_t n0) {
  if (cfg_.ring_spread && !cfg_.ring_ahead && rq_done_ < rq_n_) {
    const auto ts = std::chrono::steady_clock::now();
    ring_net_lanes(rq_done_, std::min(rq_n_, rq_done_ + rq_chunk_));
    st_.t_rnet_spread += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
  }   // a third of the last step's network a block
  int a = 0;
  while (a < BLK) {
    if (ring_next_ <= n0 + a) {
      if (cfg_.ring_ahead) {                           // the last step's job: its sinusoids from here; this step's sources, and its job for the next grid point
        if (rjob_i_ >= 0) {
          RingJob& J = rjob_[rjob_i_];
          job_complete(J);
          rrows_.swap(J.rows);
          if (g_nan && g_nan_shown < 20) for (const RRow& rr : rrows_) if (!all_fin(rr.a, rr.n) || !all_fin(rr.da, rr.n) || !all_fin(rr.zr, rr.n)) { ++g_nan_shown; std::fprintf(stderr, "NAN ring rows applied at n %lld (step made at %lld)\n", (long long)ring_next_, (long long)J.ng); break; }
          if (J.gated) for (int p : J.reopen) rgate_[p] = 1;
          if (J.wantA) { pA0_.swap(J.A0); pA1_.swap(J.A1); }
          J.used = false;
        }
        ring_src(ring_next_);
        rjob_i_ = rjob_i_ < 0 ? 0 : 1 - rjob_i_;
        RingJob& J = rjob_[rjob_i_];
        J.used = true; J.kind = 0; J.n = 1; J.ng = ring_next_; J.due = ring_next_ + 240; js_.ring_jobs++;
        job_submit(J);
      } else ring_step(ring_next_);
      ring_next_ += 240;
    }
    const int b = int(std::min<int64_t>(BLK, ring_next_ - n0));
    alignas(32) float aL[BLK * 8], aR[BLK * 8], aX[BLK * 8], aX2[BLK * 8];
    std::memset(aL, 0, sizeof(aL)); std::memset(aR, 0, sizeof(aR)); std::memset(aX, 0, sizeof(aX)); std::memset(aX2, 0, sizeof(aX2));
    const bool turn = cfg_.room_turn;
    for (RRow& r : rrows_) {
      __m256 zr = _mm256_loadu_ps(r.zr), zi = _mm256_loadu_ps(r.zi), am = _mm256_loadu_ps(r.a);
      const __m256 cr = _mm256_loadu_ps(r.rr), ci = _mm256_loadu_ps(r.ri), da = _mm256_loadu_ps(r.da);
      const __m256 glr = _mm256_loadu_ps(r.glr), gli = _mm256_loadu_ps(r.gli), grr = _mm256_loadu_ps(r.grr), gri = _mm256_loadu_ps(r.gri), gx = _mm256_loadu_ps(r.gx);
      for (int j = a; j < b; ++j) {
        const __m256 ar = _mm256_mul_ps(am, zr), ai = _mm256_mul_ps(am, zi);
        _mm256_store_ps(aL + 8 * j, _mm256_fnmadd_ps(gli, ai, _mm256_fmadd_ps(glr, ar, _mm256_load_ps(aL + 8 * j))));
        _mm256_store_ps(aR + 8 * j, _mm256_fnmadd_ps(gri, ai, _mm256_fmadd_ps(grr, ar, _mm256_load_ps(aR + 8 * j))));
        if (npath_ > 0) {
          const __m256 v0 = _mm256_fnmadd_ps(_mm256_loadu_ps(r.xli), ai, _mm256_mul_ps(_mm256_loadu_ps(r.xlr), ar));
          const __m256 v1 = _mm256_fnmadd_ps(_mm256_loadu_ps(r.xri), ai, _mm256_mul_ps(_mm256_loadu_ps(r.xrr), ar));
          for (int c = 0; c < 2; ++c)
            for (int q = 0; q < r.pnb[c]; ++q) {
              float* pa = pacc_.data() + ((size_t(c) * npath_ + r.pbl[c][q]) * BLK + j) * 8;
              _mm256_storeu_ps(pa, _mm256_add_ps(_mm256_loadu_ps(pa), _mm256_and_ps(c ? v1 : v0, _mm256_load_ps((const float*)g_lm.m[r.pmk[c][q]]))));
              pused_[size_t(c) * npath_ + r.pbl[c][q]] = 1;
            }
        } else if (!turn) _mm256_store_ps(aX + 8 * j, _mm256_fmadd_ps(gx, ai, _mm256_load_ps(aX + 8 * j)));
        else {
          _mm256_store_ps(aX + 8 * j, _mm256_fnmadd_ps(_mm256_loadu_ps(r.xli), ai, _mm256_fmadd_ps(_mm256_loadu_ps(r.xlr), ar, _mm256_load_ps(aX + 8 * j))));
          _mm256_store_ps(aX2 + 8 * j, _mm256_fnmadd_ps(_mm256_loadu_ps(r.xri), ai, _mm256_fmadd_ps(_mm256_loadu_ps(r.xrr), ar, _mm256_load_ps(aX2 + 8 * j))));
        }
        const __m256 nr = _mm256_fmsub_ps(zr, cr, _mm256_mul_ps(zi, ci));
        const __m256 ni = _mm256_fmadd_ps(zr, ci, _mm256_mul_ps(zi, cr));
        zr = nr; zi = ni;
        am = _mm256_add_ps(am, da);
      }
      _mm256_storeu_ps(r.zr, zr); _mm256_storeu_ps(r.zi, zi); _mm256_storeu_ps(r.a, am);
    }
    if (!rrows_.empty() && !cfg_.ring_mute)
      for (int j = a; j < b; ++j) {
        const int i = int((n0 + j) & (RING - 1));
        outL_[i] += hsum(aL + 8 * j); outR_[i] += hsum(aR + 8 * j); feed_[i] += hsum(aX + 8 * j);
        if (turn) feedR_[i] += hsum(aX2 + 8 * j);
      }
    a = b;
  }
}

void Engine::process(float* Lo, float* Ro) {
  const unsigned csr = _mm_getcsr();
  _mm_setcsr(csr | 0x8040);                          // flush to zero, denormals as zero
  using clk = std::chrono::steady_clock;
  auto t0 = clk::now();
  ped_jobs_due();
  // the queued pedal knots: the earliest first, at most ped_budget a block, at their own time or this block's start if later
  if (cfg_.ped_budget > 0) {
    static thread_local std::vector<std::pair<double, Voice*>> q;
    q.clear();
    const double tb = double(n_ + BLK) / sr_;
    for (auto& v : voices_) if (v && !v->dead && v->ped_te >= 0 && v->ped_te < tb) q.push_back({v->ped_te, v.get()});
    std::sort(q.begin(), q.end(), [](auto& a, auto& b) { return a.first < b.first; });
    int budget = cfg_.ped_budget;
    if (cfg_.knot_budget && !q.empty()) {             // the other knots due in this block take their share first
      int due = 0;
      for (auto& v : voices_) if (v && !v->dead && v->tau_i >= 0 && v->n_next < n_ + BLK) ++due;
      budget = std::max(4, budget - due);
    }
    for (size_t i = 0; i < q.size() && int(i) < budget; ++i) {
      const double late = std::max(0.0, double(n_) / sr_ - q[i].first);
      st_.ped_late_sum += late; st_.ped_late_max = std::max(st_.ped_late_max, late);
      static FILE* pl = getenv("PN_PEDLATE") ? std::fopen(getenv("PN_PEDLATE"), "w") : nullptr;   // a check: each pedal knot's lateness (s), with the block's sample
      if (pl) std::fprintf(pl, "%lld %.6f\n", (long long)n_, late);
      insert_knot(*q[i].second, std::max(q[i].first, double(n_) / sr_));
      st_.n_pedknot++;
      q[i].second->ped_te = -1;
    }
  }
  render_bank(n_, BLK);
  for (auto& J : pjobs_) {
    if (!J->used) continue;
    if (!J->released && J->completed)                  // knot_runs: its runs' last knots
      for (int i = 0; i < J->n; ++i) if (!J->items[i]->ns.empty()) J->sus_hi = std::max(J->sus_hi, J->items[i]->ns.back());
    if (!J->released && J->completed && J->sus_hi < n_ + BLK) {   // every knot of it was in this block or before: its voices let go
      for (int i = 0; i < J->n; ++i) {
        PedItem& it = *J->items[i];
        if (!it.v) continue;
        if (it.v->pj == &it) { for (PedItem* c = &it; c; c = c->chain) if (!c->stale) { c->stale = true; js_.ped_stale_applied++; } it.v->pj = nullptr; }
        unlend(*it.v); it.v = nullptr;
      }
      J->released = true;
    }
    if (J->released) {                                 // reused once no piece still copies from one of its own
      bool busy = false;
      for (int i = 0; i < J->n; ++i) busy |= J->items[i]->refs.load(std::memory_order_acquire) > 0;
      if (!busy) J->used = false;
    }
  }
  auto stage_nan = [&](const char* st) {                // a check: the stage that first puts a non-finite number into the output ring
    if (!g_nan || g_nan_shown >= 20) return;
    for (int j = 0; j < BLK + 64; ++j) { const int i = int((n_ + j) & (RING - 1)); if (!std::isfinite(outL_[i]) || !std::isfinite(outR_[i]) || !std::isfinite(feed_[i])) { ++g_nan_shown; std::fprintf(stderr, "NAN stage %s at block %lld\n", st, (long long)n_);
      if (std::string(st) == "bank")
        for (auto& vp : voices_) { if (!vp || vp->dead) continue; for (int ri : vp->rows) if (ri >= 0) { const Row& r = rows_[ri]; if (!all_fin(r.zr, LANES) || !all_fin(r.zi, LANES) || !all_fin(r.rr, LANES) || !all_fin(r.ri, LANES))
          std::fprintf(stderr, "   row %d of voice kind %d key %d on %.6f (pj %d lent %d touch %u, row owner ok %d alive %d n %d): zr %g rr %g\n", ri, vp->kind, vp->key + 21, vp->on, vp->pj != nullptr, vp->lent, vp->touch, int(r.owner == vp.get()), int(r.alive), r.n, r.zr[0], r.rr[0]); } }
      return; } }
  };
  stage_nan("bank");
  auto t1 = clk::now();
  if (cfg_.noise) render_noise(n_);
  stage_nan("noise");
  if (cfg_.ring && !rpa_.empty()) render_ring(n_);
  stage_nan("ring");
  if (npath_ > 0)                                     // the block's lanes by bus into the buses' feed
    for (int cb = 0; cb < 2 * npath_; ++cb) {
      if (!pused_[cb]) continue;
      float* A = pacc_.data() + size_t(cb) * BLK * 8;
      float* F = feedB_.data() + size_t(cb) * RING;
      for (int j = 0; j < BLK; ++j) F[(n_ + j) & (RING - 1)] += hsum(A + 8 * j);
      std::memset(A, 0, sizeof(float) * BLK * 8);
      pused_[cb] = 0;
    }
  auto t2 = clk::now();
  const float g = float(std::pow(10.0, cfg_.gain_db / 20.0));
  for (int j = 0; j < BLK; ++j) {
    const int i = int((n_ + j) & (RING - 1));
    float rl = 0, rr = 0;
    if (cfg_.room && npath_ > 0) {                     // the N paths: bus 0 has the noises too (Live.play: fed[:, 0] += the noises' feed)
      float in[64];
      for (int c = 0; c < 2; ++c) {
        for (int b = 0; b < npath_; ++b) { float& x = feedB_[(size_t(c) * npath_ + b) * RING + i]; in[b] = x + (b == 0 ? feed_[i] : 0.0f); x = 0; }
        (c ? rr : rl) = convP_[c]->process(in) * room_gain_;
      }
    } else if (cfg_.room && convL_) {
      float f = feed_[i], f2 = cfg_.room_turn ? feedR_[i] : feed_[i];
      rl = convL_->process(&f) * room_gain_;
      rr = convR_->process(&f2) * room_gain_;
    }
    if (g_nan && g_nan_shown < 20 && !(std::isfinite(outL_[i]) && std::isfinite(rl) && std::isfinite(outR_[i]) && std::isfinite(rr))) { ++g_nan_shown; std::fprintf(stderr, "NAN output n %lld: dry %g %g room %g %g\n", (long long)(n_ + j), outL_[i], outR_[i], rl, rr); }
    Lo[j] = g * (outL_[i] + rl);
    Ro[j] = g * (outR_[i] + rr);
    outL_[i] = outR_[i] = feed_[i] = feedR_[i] = 0;
  }
  auto t3 = clk::now();
  // let go of what is over
  for (auto& v : voices_)
    if (v && v->dead && v->lent == 0) v.reset();
  voices_.erase(std::remove(voices_.begin(), voices_.end(), nullptr), voices_.end());
  n_ += BLK;
  if ((cfg_.prune || cfg_.prune_count) && n_ % std::max(BLK, cfg_.prune_every) == 0) prune_decide();
  auto t4 = clk::now();
  st_.t_bank += std::chrono::duration<double>(t1 - t0).count();
  st_.t_noise += std::chrono::duration<double>(t2 - t1).count();
  st_.t_room += std::chrono::duration<double>(t3 - t2).count();
  st_.t_ctl += std::chrono::duration<double>(t4 - t3).count();
  _mm_setcsr(csr);
}

Engine::Stats Engine::stats() const {
  Stats s = st_;
  for (const Stats* o : {&wst_, &ast_}) {             // what the jobs made (counts; their times are the worker's or apart)
    s.n_knot += o->n_knot; s.n_ctx += o->n_ctx; s.n_rnet += o->n_rnet; s.n_ring += o->n_ring; s.n_knock += o->n_knock; s.n_rrow += o->n_rrow; s.n_exact += o->n_exact; s.n_cheap += o->n_cheap;
  }
  s.voices = int(voices_.size());
  s.rows = int(rows_.size() - free_rows_.size());
  int ns = 0;
  for (auto& r : rows_) if (r.alive) ns += r.n;
  s.sinusoids = ns;
  int ng = 0;
  for (auto& g : ngr_) ng += !g.ev.empty();
  s.noise_groups = ng;
  return s;
}

void Engine::cull() {}

}  // namespace pn

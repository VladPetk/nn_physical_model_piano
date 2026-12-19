// The offline renderer: an event list in, a WAV out (stereo, float32, at the bundle's rate), through the same Engine as the plugin.
//   pianorender2 bundle.bin events.txt out.wav [file=1] [gain=0] [from=0] [to=end] [seed=1] [room=1] [body=1] [noise=1] [strikes=1] [stats=stats.txt] [threads=0]
// events.txt: one event a line, in time order: "t on key vel" | "t off key" | "t cc num value" (t in s).
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "Engine.h"
#include <windows.h>
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
static LONG WINAPI crash(EXCEPTION_POINTERS* e) {
  HMODULE m = GetModuleHandleA(nullptr);
  std::fprintf(stderr, "crash: code %08lx at %p (module base %p, offset %llx)\n", e->ExceptionRecord->ExceptionCode, e->ExceptionRecord->ExceptionAddress, (void*)m,
               (unsigned long long)((char*)e->ExceptionRecord->ExceptionAddress - (char*)m));
  return EXCEPTION_EXECUTE_HANDLER;
}

struct Ev { double t; int type, a, b; };

static void write_wav(const std::string& path, const std::vector<float>& L, const std::vector<float>& R, int sr) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return; }
  const uint32_t n = uint32_t(L.size()), data = n * 8;
  auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, f); };
  auto u16 = [&](uint16_t v) { std::fwrite(&v, 2, 1, f); };
  std::fwrite("RIFF", 1, 4, f); u32(36 + data); std::fwrite("WAVE", 1, 4, f);
  std::fwrite("fmt ", 1, 4, f); u32(16); u16(3); u16(2); u32(sr); u32(sr * 8); u16(8); u16(32);
  std::fwrite("data", 1, 4, f); u32(data);
  for (uint32_t i = 0; i < n; ++i) { std::fwrite(&L[i], 4, 1, f); std::fwrite(&R[i], 4, 1, f); }
  std::fclose(f);
}

int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "pianorender2 bundle events out.wav [key=value ...]\n"); return 1; }
  std::map<std::string, std::string> o;
  for (int i = 4; i < argc; ++i) {
    std::string s = argv[i];
    auto e = s.find('=');
    if (e != std::string::npos) o[s.substr(0, e)] = s.substr(e + 1);
  }
  auto get = [&](const char* k, double d) { return o.count(k) ? std::stod(o[k]) : d; };
  SetUnhandledExceptionFilter(crash);
  pn::Engine E;
  auto t_load = std::chrono::steady_clock::now();
  E.load(argv[1]);
  pn::EngineConfig c;
  c.file = int(get("file", 1)); c.gain_db = float(get("gain", 0)); c.seed = uint64_t(get("seed", 1));
  c.room = get("room", 1) != 0; c.body = get("body", 1) != 0; c.noise = get("noise", 1) != 0; c.strikes = get("strikes", 1) != 0;
  c.room_db = float(get("room_db", 0)); c.unit = get("unit", 0) != 0; c.ring_mute = get("ring_mute", 0) != 0; c.room_turn = get("room_turn", 0) != 0; c.ring = get("ring", 1) != 0; c.ctx = get("ctx", 1) != 0; c.threads = int(get("threads", 0)); c.ped_budget = int(get("ped_budget", 24)); c.hold_rule = int(get("hold_rule", 1)); c.ring_spread = get("ring_spread", 1) != 0; c.fast_tanh = get("fast_tanh", 1) != 0; c.knot_budget = get("knot_budget", 0) != 0; c.ped_thin = get("ped_thin", 0) != 0; c.ped_tol_v = float(get("ped_tol_v", 8)); c.ped_tol_c = float(get("ped_tol_c", 0.05)); c.ped_min_dt = float(get("ped_min_dt", 0)); c.prune = get("prune", 0) != 0; c.prune_thr = float(get("thr", 30)); c.prune_floor = float(get("floor", -100)); c.prune_check = get("prune_check", 0) != 0; c.prune_count = get("prune_count", 0) != 0; c.prune_young = get("prune_young", 1) != 0; c.prune_every = int(get("prune_every", 256)); c.prune_parts = int(get("prune_parts", 15)); c.prune_ahead = get("prune_ahead", 1) != 0; c.prune_coherent = get("prune_coherent", 0) != 0;
  c.workers = int(get("workers", 0)); c.ring_ahead = get("ring_ahead", 0) != 0; c.ped_delay = int(get("ped_delay", 0)); c.worker_sleep_us = int(get("wsleep", 0)); c.knots_ahead = get("knots_ahead", 0) != 0; c.knot_runs = get("knot_runs", 0) != 0; c.run_max = int(get("run_max", 24)); c.worker_jitter_us = int(get("wjitter", 0)); c.worker_jitter_seed = uint64_t(get("wjseed", 1));
  // cpu=N wcpu=M: this thread (the audio thread) on CPU N, the worker on CPU M, the process at high priority
  const int cpu = int(get("cpu", -1)), wcpu = int(get("wcpu", -1));
  if (cpu >= 0) {
    DWORD_PTR m = DWORD_PTR(1) << cpu;
    if (wcpu >= 0) m |= DWORD_PTR(1) << wcpu;
    SetProcessAffinityMask(GetCurrentProcess(), m);
    SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
  }
  if (wcpu >= 0) E.pin_worker(wcpu);
  E.configure(c);
  if (o.count("tail")) E.set_room_tail(o["tail"]);
  if (o.count("paths")) E.load_paths(o["paths"]);
  const double sr = E.sr();
  std::printf("loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count());
  std::vector<Ev> ev;
  std::ifstream in(argv[2]);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    double t; std::string ty;
    if (!(s >> t >> ty)) continue;
    Ev e{t, 0, 0, 0};
    if (ty == "on") { e.type = 0; s >> e.a >> e.b; }
    else if (ty == "off") { e.type = 1; s >> e.a; }
    else if (ty == "cc") { e.type = 2; s >> e.a >> e.b; }
    else continue;
    ev.push_back(e);
  }
  const double from = get("from", 0.0);
  const double to = get("to", ev.empty() ? 1.0 : ev.back().t + 4.0);
  const int64_t n_end = int64_t(std::ceil(to * sr));
  const int64_t n_from = int64_t(std::floor(from * sr));
  std::fprintf(stderr, "%zu events\n", ev.size());
  std::vector<float> L, R;
  float bl[pn::BLK], br[pn::BLK];
  size_t ie = 0;
  double worst = 0, tsum = 0;
  int64_t nblocks = 0;
  std::vector<double> bt;
  std::vector<std::vector<double>> bx;
  auto t0 = std::chrono::steady_clock::now();
  pn::Engine::Stats sp = E.stats();
  const bool pace = get("pace", 0) != 0;               // the written part in real time (a block every 64 samples' duration), as a host's callbacks
  if (pace) timeBeginPeriod(1);
  std::chrono::steady_clock::time_point tp0;
  pn::Engine::JobStats jp = E.job_stats(), j0 = jp;
  double wall_w = 0;
  std::vector<std::vector<double>> bp;                // per block: the parts' times (s) and the counts of what happened in it
  for (int64_t n = 0; n < n_end; n += pn::BLK) {
    if (n == n_from - n_from % pn::BLK) { tp0 = std::chrono::steady_clock::now(); j0 = E.job_stats(); jp = j0; }
    if (pace && n >= n_from) {                        // wait for this block's time (sleep, then spin the last 1.5 ms)
      const auto due = tp0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(double(n - (n_from - n_from % pn::BLK)) / sr));
      for (;;) {
        const double left = std::chrono::duration<double>(due - std::chrono::steady_clock::now()).count();
        if (left <= 0) break;
        if (left > 0.0015) Sleep(DWORD((left - 0.0015) * 1000)); else _mm_pause();
      }
    }
    auto a = std::chrono::steady_clock::now();        // the events' handling is the block's (in the plugin it runs in processBlock)
    int n_on = 0, n_off = 0, n_cc = 0;
    while (ie < ev.size() && std::llround(ev[ie].t * sr) < n + pn::BLK) {       // events on their nearest sample (as spec_damper.controls rounds them)
      int off = int(std::max<int64_t>(0, std::llround(ev[ie].t * sr) - n));
      const Ev& e = ev[ie++];
      if (e.type == 0) { E.note_on(e.a, e.b, off); ++n_on; }
      else if (e.type == 1) { E.note_off(e.a, off); ++n_off; }
      else { E.control(e.a, e.b, off); ++n_cc; }
    }
    if (n == n_from - n_from % pn::BLK) E.clear_counts();   // the counts over the written part only
    E.process(bl, br);
    double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
    if (n >= n_from) {
      worst = std::max(worst, d); tsum += d; ++nblocks;
      bt.push_back(d);
      { auto s2 = E.stats(); bx.push_back({double(s2.n_exact), double(s2.n_cheap), double(s2.n_ring), double(s2.n_strike), double(s2.rows), double(s2.t_bank), double(s2.t_noise)});
        auto D = [&](double x, double y) { return x - y; };
        bp.push_back({D(s2.t_bank - s2.t_net, sp.t_bank - sp.t_net), D(s2.t_net, sp.t_net), D(s2.t_noise_only, sp.t_noise_only), D(s2.t_rsrc, sp.t_rsrc), D(s2.t_knock, sp.t_knock),
                      D(s2.t_rnet, sp.t_rnet), D(s2.t_rrows, sp.t_rrows), D(s2.t_ringstep - s2.t_rsrc - s2.t_knock - s2.t_rnet + s2.t_rnet_spread - s2.t_rrows, sp.t_ringstep - sp.t_rsrc - sp.t_knock - sp.t_rnet + sp.t_rnet_spread - sp.t_rrows),
                      D(s2.t_noise - s2.t_noise_only - s2.t_ringstep - s2.t_rnet_spread, sp.t_noise - sp.t_noise_only - sp.t_ringstep - sp.t_rnet_spread), D(s2.t_room, sp.t_room), D(s2.t_start, sp.t_start), D(s2.t_pedal, sp.t_pedal),
                      double(n_on), double(n_off), double(n_cc), D(double(s2.n_ring), double(sp.n_ring)), D(double(s2.n_knot), double(sp.n_knot)), D(double(s2.n_ctx), double(sp.n_ctx)),
                      D(double(s2.n_rnet), double(sp.n_rnet)), D(double(s2.n_knock), double(sp.n_knock)), D(double(s2.n_exact), double(sp.n_exact)), double(s2.rows), double(s2.voices), D(double(s2.n_rrow), double(sp.n_rrow)), D(s2.t_ctxnet, sp.t_ctxnet), D(double(s2.n_pedknot), double(sp.n_pedknot))});
        auto j2 = E.job_stats();
        bp.back().push_back(double(j2.caller_items - jp.caller_items)); bp.back().push_back(double(j2.waits - jp.waits)); bp.back().push_back(j2.wait_s - jp.wait_s);
        jp = j2; }
      L.insert(L.end(), bl, bl + pn::BLK); R.insert(R.end(), br, br + pn::BLK);
    }
    sp = E.stats();
  }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  wall_w = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
  if (pace) timeEndPeriod(1);
  write_wav(argv[3], L, R, int(sr));
  auto st = E.stats();
  const double dur = double(L.size()) / sr, blk = pn::BLK / sr;
  std::printf("rendered %.1f s (%.1f s with the lead-in) in %.1f s: %.2fx real time over the written part; slowest block %.3f ms = %.0f %% of its %.3f ms\n",
              dur, n_end / sr, wall, dur / tsum, worst * 1e3, 100 * worst / blk, blk * 1e3);
  std::printf("time: bank %.2f s, noise %.2f s, room %.2f s, rest %.2f s; dropped rows %d, voices %d\n", st.t_bank, st.t_noise, st.t_room, st.t_ctl, st.dropped_rows, st.dropped_voices);
  std::printf("parts (s, the whole run with the lead-in): strikes' bank without the struck network %.2f | struck network with its inputs %.2f | noise %.2f | ring steps without its network %.2f | ring network %.2f | ring sinusoids %.2f | room %.2f\n",
              st.t_bank - st.t_net, st.t_net, st.t_noise_only, st.t_ringstep - st.t_rnet + st.t_rnet_spread, st.t_rnet, st.t_noise - st.t_noise_only - st.t_ringstep - st.t_rnet_spread, st.t_room);
  if (st.pr_dec) {
    const char* nm[5] = {"strikes", "rows", "modes", "ringing partials", "noise bands"};
    std::printf("sounding at once (over %lld decisions in the written part, mean / most):", st.pr_dec);
    for (int i = 0; i < 5; ++i) std::printf(" %s %.0f / %lld%s", nm[i], double(st.pr_sum[i]) / st.pr_dec, st.pr_max[i], i < 4 ? ";" : "\n");
    std::printf("pruned: rows %lld, body modes %lld (for good); gated decisions: ringing partials %lld, noise bands %lld; the decisions took %.2f s\n", st.pr_cut[1], st.pr_cut[2], st.pr_cut[3], st.pr_cut[4], st.t_prune);
  }
  std::printf("pedal messages skipped by the thinning: %lld\n", st.n_pedskip);
  std::printf("knots: %lld, %.1f a second (the whole run with the lead-in), %lld of them a pedal message's\n", st.n_knot, st.n_knot / (n_end / sr), st.n_pedknot);
  std::printf("pedal knots: %lld, late by %.2f ms on average, %.2f ms at most\n", st.n_pedknot, 1e3 * st.ped_late_sum / std::max(1LL, st.n_pedknot), 1e3 * st.ped_late_max);
  {
    auto j = E.job_stats();
    std::printf("jobs (the written part): ring %lld, pedal %lld with %lld knots made ahead (%lld voices' knots not made ahead: another knot first; %lld made but stale at the knot); "
                "pieces by the worker %lld, by the audio thread %lld; waits %lld (%.3f ms in all, %.3f ms at most); the worker busy %.2f s = %.1f %% of %.1f s\n",
                j.ring_jobs - j0.ring_jobs, j.ped_jobs - j0.ped_jobs, j.ped_items - j0.ped_items, j.ped_stale_made - j0.ped_stale_made, j.ped_stale_applied - j0.ped_stale_applied,
                j.worker_items - j0.worker_items, j.caller_items - j0.caller_items, j.waits - j0.waits, 1e3 * (j.wait_s - j0.wait_s), 1e3 * j.wait_max, j.worker_busy - j0.worker_busy,
                100 * (j.worker_busy - j0.worker_busy) / std::max(1e-9, wall_w), wall_w);
    std::printf("asserts: pieces made bad %lld (of them a row not its voice's %lld)\n", j.bad_pieces, j.bad_rows);
    std::printf("knots made ahead: planned %lld, chained after another piece %lld, in runs after a piece's first %lld\n", j.planned_items - j0.planned_items, j.chained - j0.chained, j.run_knots - j0.run_knots);
    std::vector<double> lat(j.ped_lat.begin() + std::min(j.ped_lat.size(), j0.ped_lat.size()), j.ped_lat.end());
    std::sort(lat.begin(), lat.end());
    if (!lat.empty())
      std::printf("pedal jobs, made to done (wall ms, the written part, n %zu): 50 %% %.2f, 95 %% %.2f, 99 %% %.2f, most %.2f; ring jobs most %.2f (whole run)\n", lat.size(), 1e3 * lat[lat.size() / 2],
                  1e3 * lat[size_t(0.95 * (lat.size() - 1))], 1e3 * lat[size_t(0.99 * (lat.size() - 1))], 1e3 * lat.back(), 1e3 * j.ring_lat_max);
  }
  if (o.count("stats")) {
    FILE* f = std::fopen(o["stats"].c_str(), "w");
    for (size_t i = 0; i < bt.size(); ++i) std::fprintf(f, "%.6f %g %g %g %g %g %.6f %.6f\n", bt[i], bx[i][0], bx[i][1], bx[i][2], bx[i][3], bx[i][4], bx[i][5], bx[i][6]);
    std::fclose(f);
  }
  if (o.count("parts")) {                             // per block: total, then the parts (s) and counts named in the header
    FILE* f = std::fopen(o["parts"].c_str(), "w");
    std::fprintf(f, "total bank net noise rsrc knock rnet rrows ring_rest ring_syn room start pedal n_on n_off n_cc ringstep knots ctx rnet_lanes knocks anchors_exact rows voices n_rrows ctxnet pedknots caller_items waits wait_s\n");
    for (size_t i = 0; i < bt.size(); ++i) {
      std::fprintf(f, "%.7f", bt[i]);
      for (double x : bp[i]) std::fprintf(f, " %.7g", x);
      std::fprintf(f, "\n");
    }
    std::fclose(f);
  }
  return 0;
}

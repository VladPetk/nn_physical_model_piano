// E0a (docs/likelihood.md): time the likelihood model's step per audio buffer on a chosen core.
//
//   ar_bench --N 512 --d 0.1 --int8 1 --core E|P|Eload|Psib --seconds 20 [--paced 1] [--buf 64]
//   ar_bench --check            kernel checks (AVX2 products vs plain C++)
//   ar_bench --bw --core E      read bandwidth of one core over working sets of 64 KB .. 64 MB
//   ar_bench --topo             the cores (efficiency class, L2 groups)
//
// One JSON line per run on stdout. Paced runs wake once per buffer period on a high-resolution waitable timer, as an
// audio callback does, so the core idles between buffers; the compute time of each buffer is measured with QPC.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <avrt.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../ar/ArModel.h"

#pragma comment(lib, "avrt.lib")

struct CoreInfo {
  int eff;          // efficiency class (higher = faster on hybrid parts)
  KAFFINITY mask;   // logical processors of the core
  int group;
  int l2;           // index of its L2 domain
};

static std::vector<CoreInfo> topology() {
  std::vector<CoreInfo> cores;
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
  std::vector<char> buf(len);
  auto* base = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)buf.data();
  GetLogicalProcessorInformationEx(RelationAll, base, &len);
  std::vector<KAFFINITY> l2;
  for (char* p = buf.data(); p < buf.data() + len;) {
    auto* e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)p;
    if (e->Relationship == RelationProcessorCore)
      cores.push_back({int(e->Processor.EfficiencyClass), e->Processor.GroupMask[0].Mask, int(e->Processor.GroupMask[0].Group), -1});
    if (e->Relationship == RelationCache && e->Cache.Level == 2) l2.push_back(e->Cache.GroupMask.Mask);
    p += e->Size;
  }
  for (auto& c : cores)
    for (size_t i = 0; i < l2.size(); ++i)
      if (c.mask & l2[i]) c.l2 = int(i);
  return cores;
}

static int lowest_bit(KAFFINITY m) {
  for (int i = 0; i < 64; ++i)
    if (m >> i & 1) return i;
  return -1;
}

static double qpc_us() {
  static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return double(c.QuadPart) * 1e6 / double(f.QuadPart);
}

static double ghz_probe() {  // 200M dependent integer adds: about one cycle each
  volatile unsigned long long seed = 1;
  unsigned long long a = seed;
  const double t0 = qpc_us();
  for (int i = 0; i < 50000000; ++i) {
    a += i; a ^= a >> 1; a += 7; a ^= a >> 3;
  }
  const double dt = qpc_us() - t0;
  seed = a;
  return 200e6 / (dt * 1e3);  // adds per ns ~ GHz (lower bound if the loop is not 1 add/cycle)
}

static std::atomic<bool> g_stop{false};
static void neighbour_load(KAFFINITY mask) {  // streams a 64 MB buffer: memory and shared-cache traffic
  SetThreadAffinityMask(GetCurrentThread(), mask);
  std::vector<float> b(16 << 20, 1.0f);
  volatile float sink = 0;
  while (!g_stop.load(std::memory_order_relaxed)) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < b.size(); i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(&b[i]));
    sink = sink + _mm256_cvtss_f32(acc);
  }
}

static double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const size_t i = std::min(v.size() - 1, size_t(p * (v.size() - 1) + 0.5));
  return v[i];
}

static const char* arg(int argc, char** argv, const char* k, const char* def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (!strcmp(argv[i], k)) return argv[i + 1];
  return def;
}
static bool flag(int argc, char** argv, const char* k) {
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], k)) return true;
  return false;
}

static int check() {
  std::mt19937 g(3);
  int bad = 0;
  for (int rows : {96, 768})
    for (int cols : {32, 512})
      for (double d : {1.0, 0.25, 0.1}) {
        auto mask = ar::random_block_mask(rows, cols, d, g);
        ar::BlockMat m;
        ar::Model::init_dense(m, rows, cols, 1.0f, g, d < 1 ? mask.data() : nullptr, d);
        std::vector<float> x(cols), y1(rows, 0.5f), y2(rows, 0.5f), y3(rows, 0.5f), y4(rows, 0.5f);
        std::uniform_real_distribution<float> u(-1, 1);
        for (auto& v : x) v = u(g);
        std::vector<uint8_t> xq(cols);
        ar::quantize_act(x.data(), xq.data(), cols);
        ar::gemv_fp32(m, x.data(), y1.data());
        ar::gemv_ref_fp32(m, x.data(), y2.data());
        ar::gemv_int8(m, xq.data(), y3.data());
        ar::gemv_ref_int8(m, xq.data(), y4.data());
        double e1 = 0, e2 = 0, eq = 0, ref = 0;
        for (int i = 0; i < rows; ++i) {
          e1 = std::max(e1, double(std::fabs(y1[i] - y2[i])));
          e2 = std::max(e2, double(std::fabs(y3[i] - y4[i])));
          eq = std::max(eq, double(std::fabs(y3[i] - y2[i])));
          ref = std::max(ref, double(std::fabs(y2[i] - 0.5f)));
        }
        const bool ok = e1 < 1e-4 * (1 + ref) && e2 < 1e-4 * (1 + ref) && eq < 0.05 * (1 + ref);
        bad += !ok;
        printf("{\"check\":\"gemv\",\"rows\":%d,\"cols\":%d,\"d\":%.2f,\"fp32_vs_ref\":%.2e,\"int8_vs_ref\":%.2e,"
               "\"int8_vs_fp32\":%.2e,\"range\":%.3f,\"ok\":%d}\n", rows, cols, d, e1, e2, eq, ref, ok);
      }
  double te = 0;
  for (float v = -12; v <= 12; v += 0.001f) {
    float a[8];
    _mm256_storeu_ps(a, ar::tanh8(_mm256_set1_ps(v)));
    te = std::max(te, double(std::fabs(a[0] - std::tanh(v))));
  }
  printf("{\"check\":\"tanh8\",\"max_err\":%.2e,\"ok\":%d}\n", te, te < 5e-4);
  bad += te >= 5e-4;
  return bad;
}

int main(int argc, char** argv) {
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
  auto cores = topology();
  if (flag(argc, argv, "--topo")) {
    for (size_t i = 0; i < cores.size(); ++i)
      printf("{\"core\":%zu,\"eff\":%d,\"mask\":\"%llx\",\"l2\":%d}\n", i, cores[i].eff, (unsigned long long)cores[i].mask, cores[i].l2);
    return 0;
  }
  if (flag(argc, argv, "--check")) return check();

  int maxeff = 0, mineff = 99;
  for (auto& c : cores) maxeff = std::max(maxeff, c.eff), mineff = std::min(mineff, c.eff);
  const std::string core = arg(argc, argv, "--core", "E");
  const bool want_e = core[0] == 'E';
  // the target core: the last core of its class (core 0 / the first E-core take more OS work)
  int ti = -1;
  for (int i = int(cores.size()) - 1; i >= 0; --i)
    if (cores[i].eff == (want_e ? mineff : maxeff)) { ti = i; break; }
  const int lp = lowest_bit(cores[ti].mask);
  std::vector<KAFFINITY> load;
  if (core == "Eload")  // the other cores of its L2 cluster
    for (size_t i = 0; i < cores.size(); ++i)
      if (int(i) != ti && cores[i].l2 == cores[ti].l2) load.push_back(cores[i].mask);
  if (core == "Psib")  // its own second hardware thread
    for (int b = 0; b < 64; ++b)
      if ((cores[ti].mask >> b & 1) && b != lp) load.push_back(KAFFINITY(1) << b);

  {  // no EcoQoS: a background process is otherwise run at efficient clocks
    PROCESS_POWER_THROTTLING_STATE ps{};
    ps.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ps.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    ps.StateMask = 0;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &ps, sizeof ps);
    THREAD_POWER_THROTTLING_STATE ts{};
    ts.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    ts.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    ts.StateMask = 0;
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &ts, sizeof ts);
  }
  // MMCSS ("Pro Audio", what DAWs do for their audio threads) first: registering moves the thread to a P-core on this
  // hybrid CPU whatever its affinity (checked), so the thread is pinned after it, and its core is checked every buffer
  DWORD task = 0;
  HANDLE mm = atoi(arg(argc, argv, "--mmcss", "1")) ? AvSetMmThreadCharacteristicsW(L"Pro Audio", &task) : nullptr;
  SetThreadAffinityMask(GetCurrentThread(), KAFFINITY(1) << lp);
  Sleep(2);
  if (flag(argc, argv, "--ghz")) {
    for (int r = 0; r < 3; ++r) printf("{\"ghz\":%.2f,\"core\":\"%s\",\"cpu\":%lu}\n", ghz_probe(), core.c_str(), GetCurrentProcessorNumber());
    return 0;
  }
  std::vector<std::thread> th;
  for (auto m : load) th.emplace_back(neighbour_load, m);

  if (flag(argc, argv, "--bw")) {
    for (size_t kb : {64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192, 16384, 65536}) {
      std::vector<float> b(kb * 256, 1.0f);
      volatile float sink = 0;
      double best = 1e30;
      const int passes = int(std::max<size_t>(1, 32768 / kb));  // each timing reads >= 32 MB (QPC is 0.1 us)
      for (int r = 0; r < 6; ++r) {
        const double t0 = qpc_us();
        __m256 a[8];
        for (auto& v : a) v = _mm256_setzero_ps();
        for (int pss = 0; pss < passes; ++pss)
          for (size_t i = 0; i < b.size(); i += 64)
            for (int j = 0; j < 8; ++j) a[j] = _mm256_add_ps(a[j], _mm256_loadu_ps(&b[i + 8 * j]));
        for (int j = 1; j < 8; ++j) a[0] = _mm256_add_ps(a[0], a[j]);
        sink = sink + _mm256_cvtss_f32(a[0]);
        const double dt = (qpc_us() - t0) / passes;
        if (r) best = std::min(best, dt);
      }
      printf("{\"bw\":1,\"core\":\"%s\",\"lp\":%d,\"kb\":%zu,\"gb_s\":%.2f}\n", core.c_str(), lp, kb, kb * 1024.0 / best / 1e3);
      fflush(stdout);
    }
  } else {
    ar::Config cfg;
    cfg.N = atoi(arg(argc, argv, "--N", "512"));
    cfg.density = atof(arg(argc, argv, "--d", "1"));
    cfg.int8 = atoi(arg(argc, argv, "--int8", "0")) != 0;
    cfg.NB = atoi(arg(argc, argv, "--NB", "32"));
    cfg.lp = atoi(arg(argc, argv, "--lp", "0"));  // the adaptive linear prediction of the means (docs/likelihood.md 10)
    cfg.lp_adapt = cfg.lp > 0;
    cfg.bw = atoi(arg(argc, argv, "--bw-lp", "0")) != 0;  // the computed backward predictor (docs/likelihood.md 10)
    cfg.x_scale = 16, cfg.mu_scale = 0.1f;
    const int buf = atoi(arg(argc, argv, "--buf", "64"));
    const double seconds = atof(arg(argc, argv, "--seconds", "20"));
    const bool paced = atoi(arg(argc, argv, "--paced", "1")) != 0;
    const double sr = 24000.0;
    ar::Model m;
    m.build_random(cfg);
    std::mt19937 g(7);
    std::uniform_real_distribution<float> u(0, 1);
    float L, R;
    if (flag(argc, argv, "--profile")) {  // unpaced, per component, us per call (best of 5 x 20000 calls)
      auto timeit = [&](const char* name, auto&& f) {
        double best = 1e30;
        for (int r = 0; r < 6; ++r) {
          const double t0 = qpc_us();
          for (int i = 0; i < 20000; ++i) f();
          if (r) best = std::min(best, (qpc_us() - t0) / 20000);
        }
        printf("\"%s\":%.3f,", name, best);
      };
      printf("{\"profile\":1,\"N\":%d,\"d\":%.3f,\"int8\":%d,\"core\":\"%s\",", cfg.N, cfg.density, int(cfg.int8), core.c_str());
      timeit("gemv_A", [&] { if (cfg.int8) ar::gemv_int8(m.A.Wh, m.hAq.data(), m.ghA.data()); else ar::gemv_fp32(m.A.Wh, m.hA.data(), m.ghA.data()); });
      timeit("gru_A", [&] { m.gru_update(m.A, m.giA.data(), m.ghA.data(), m.hA.data(), cfg.int8 ? m.hAq.data() : nullptr, cfg.int8); });
      timeit("gemv_iB", [&] { if (cfg.int8) ar::gemv_int8(m.WiB, m.hAq.data(), m.giB.data()); else ar::gemv_fp32(m.WiB, m.hA.data(), m.giB.data()); });
      timeit("gru_B", [&] { m.gru_update(m.B, m.giB.data(), m.ghB.data(), m.hB.data(), nullptr, false); });
      timeit("heads", [&] { m.head(m.W1L, m.b1L, m.W2L, m.b2L, m.hB.data(), m.hidL.data(), m.parL.data()); m.head(m.W1R, m.b1R, m.W2R, m.b2R, m.inR.data(), m.hidR.data(), m.parR.data()); });
      timeit("sample2", [&] { volatile float a = m.sample_mol(m.parL.data()) + m.sample_mol(m.parR.data()); (void)a; });
      timeit("frame", [&] { m.frame_step(); });
      float L0, R0;
      timeit("step", [&] { m.step(&L0, &R0); });
      printf("\"bytes_sample\":%zu,\"macs_sample\":%.0f}\n", m.bytes_sample(), m.macs_sample());
      return 0;
    }
    // warm-up: 1 s of audio
    for (int i = 0; i < int(sr); ++i) m.step(&L, &R);
    const double period_us = buf / sr * 1e6;
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    const int nbuf = int(seconds * sr / buf);
    std::vector<double> tb, th1, th2;  // per buffer, per first / second half (32-sample buffers)
    tb.reserve(nbuf), th1.reserve(nbuf), th2.reserve(nbuf);
    int late = 0, off_core = 0;
    double next = qpc_us() + period_us;
    double t_start = qpc_us();
    const double ev_rate = 40.0 / sr;  // events per sample (note-ons + note-offs + pedal), ~40 per second
    double sumL = 0;
    for (int bi = 0; bi < nbuf; ++bi) {
      // features of the next frame(s): noise in [0, 1)
      for (auto& f : m.feat) f = u(g);
      const double t0 = qpc_us();
      double tmid = t0;
      for (int s = 0; s < buf; ++s) {
        if (u(g) < ev_rate) m.event(int(u(g) * m.n_event_rows) % m.n_event_rows, u(g));
        m.step(&L, &R);
        sumL += L;
        if (s == buf / 2 - 1) tmid = qpc_us();
      }
      const double t1 = qpc_us();
      tb.push_back(t1 - t0), th1.push_back(tmid - t0), th2.push_back(t1 - tmid);
      off_core += int(GetCurrentProcessorNumber()) != lp;
      if (t1 > next) ++late;
      if (paced) {
        const double wait = next - qpc_us();
        if (wait > 0) {
          LARGE_INTEGER due;
          due.QuadPart = -LONGLONG(wait * 10.0);  // 100 ns units, relative
          SetWaitableTimerEx(timer, &due, 0, nullptr, nullptr, nullptr, 0);
          WaitForSingleObject(timer, INFINITE);
        }
        next += period_us;
        if (qpc_us() > next + 10 * period_us) next = qpc_us() + period_us;  // too slow: do not accumulate debt
      }
      if (!paced || (bi > 200 && pct(std::vector<double>(tb.end() - 100, tb.end()), 0.5) > 3 * period_us)) {
        if (qpc_us() - t_start > 2e6) break;  // hopeless or unpaced: 2 s are enough
      }
    }
    std::vector<double> t32 = th1;
    t32.insert(t32.end(), th2.begin(), th2.end());
    double mean = 0;
    for (double v : tb) mean += v;
    mean /= std::max<size_t>(1, tb.size());
    printf("{\"N\":%d,\"d\":%.3f,\"int8\":%d,\"NB\":%d,\"core\":\"%s\",\"lp\":%d,\"paced\":%d,\"buffers\":%zu,"
           "\"bytes_A\":%zu,\"bytes_sample\":%zu,\"bytes_frame\":%zu,\"macs_sample\":%.0f,"
           "\"us_per_sample\":%.3f,\"buf%d_us\":{\"p50\":%.1f,\"p99\":%.1f,\"p999\":%.1f,\"max\":%.1f},"
           "\"buf%d_us\":{\"p50\":%.1f,\"p99\":%.1f,\"p999\":%.1f,\"max\":%.1f},\"late\":%d,\"off_core\":%d,\"period_us\":%.1f,"
           "\"mmcss\":%d,\"sink\":%.3g}\n",
           cfg.N, cfg.density, int(cfg.int8), cfg.NB, core.c_str(), lp, int(paced), tb.size(), m.bytes_A(), m.bytes_sample(),
           m.bytes_frame(), m.macs_sample(), mean / buf, buf, pct(tb, 0.5), pct(tb, 0.99), pct(tb, 0.999),
           pct(tb, 1.0), buf / 2, pct(t32, 0.5), pct(t32, 0.99), pct(t32, 0.999), pct(t32, 1.0), late, off_core, period_us,
           mm != nullptr, sumL);
  }
  g_stop = true;
  for (auto& t : th) t.join();
  if (mm) AvRevertMmThreadCharacteristics(mm);
  return 0;
}

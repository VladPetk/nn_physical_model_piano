// Render an event list through the engine at the model rate (docs/vst.md): the checks against Python and the speed.
//   pianorender bundle.bin events.txt out.wav [--seconds S] [--taps taps.bin] [--variation V] [--corrector A]
//               [--hall H] [--floor F] [--no-noise] [--no-symp] [--no-impulse] [--no-room] [--seed N]
// events.txt: one per line, "on t pitch velocity", "off t pitch", "cc t number value" (t in seconds)
#include <chrono>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "Engine.h"

using namespace pn;

static void write_wav(const std::string& path, const std::vector<float>& L, const std::vector<float>& R, int sr) {
  std::ofstream f(path, std::ios::binary);
  const uint32_t n = uint32_t(L.size()), data = n * 2 * 4;
  auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
  auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
  f.write("RIFF", 4);
  u32(36 + data);
  f.write("WAVEfmt ", 8);
  u32(16);
  u16(3);  // IEEE float
  u16(2);
  u32(sr);
  u32(sr * 8);
  u16(8);
  u16(32);
  f.write("data", 4);
  u32(data);
  for (uint32_t i = 0; i < n; ++i) {
    f.write(reinterpret_cast<const char*>(&L[i]), 4);
    f.write(reinterpret_cast<const char*>(&R[i]), 4);
  }
}

static void write_taps(const std::string& path, const std::vector<std::pair<std::string, const std::vector<float>*>>& arrays) {
  std::ofstream f(path, std::ios::binary);
  f.write("PNNB", 4);
  const uint32_t version = 1, count = uint32_t(arrays.size());
  f.write(reinterpret_cast<const char*>(&version), 4);
  f.write(reinterpret_cast<const char*>(&count), 4);
  for (auto& [name, v] : arrays) {
    const uint16_t len = uint16_t(name.size());
    f.write(reinterpret_cast<const char*>(&len), 2);
    f.write(name.data(), len);
    const uint8_t dtype = 0, ndim = 1;
    f.write(reinterpret_cast<const char*>(&dtype), 1);
    f.write(reinterpret_cast<const char*>(&ndim), 1);
    const uint32_t n = uint32_t(v->size());
    f.write(reinterpret_cast<const char*>(&n), 4);
    f.write(reinterpret_cast<const char*>(v->data()), n * 4);
  }
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::printf("usage: pianorender bundle.bin events.txt out.wav [options]\n");
    return 2;
  }
  Bundle b;
  b.load(argv[1]);
  int hop = 0;  // --hop N: the engine's control frame (samples; default the model's)
  for (int i = 4; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--hop") hop = std::atoi(argv[i + 1]);
  Engine eng(b, hop);
  double seconds = -1, live = -1;
  std::string taps;
  for (int i = 4; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::stod(argv[++i]); };
    if (a == "--seconds") seconds = next();
    else if (a == "--taps") taps = argv[++i];
    else if (a == "--live") live = next();  // deliver each event only this long (s) before it is due, as a plugin
    else if (a == "--variation") eng.settings.variation = next();
    else if (a == "--corrector") eng.settings.corrector = next();
    else if (a == "--hall") eng.settings.hall = next();
    else if (a == "--floor") eng.settings.floor = next();
    else if (a == "--seed") eng.seed = uint64_t(next());
    else if (a == "--threads") eng.set_threads(int(next()));
    else if (a == "--hop") ++i;  // read above
    else if (a == "--set") {  // name=value: hardness, decay, tilt, damper, velcurve, tune, symp, noise, volume
      const std::string kv = argv[++i];
      const std::string k = kv.substr(0, kv.find('=')), v = kv.substr(kv.find('=') + 1);
      const double x = std::stod(v);
      Settings& st = eng.settings;
      if (k == "hardness") st.hardness = x;
      else if (k == "decay") st.decay = x;
      else if (k == "tilt") st.decay_tilt = x;
      else if (k == "damper") st.damper = x;
      else if (k == "velcurve") st.vel_gamma = x;
      else if (k == "tune") st.tune_cents = x;
      else if (k == "symp") st.symp = x;
      else if (k == "noise") st.noise = x;
      else if (k == "volume") st.volume_db = x;
      else if (k == "detune") st.detune = x;
      else if (k == "coupling") st.coupling = x;
      else if (k == "inharm") st.inharm = x;
      else if (k == "max_notes") st.max_notes = int(x);
      else if (k == "max_per_key") st.max_per_key = int(x);
      else { std::printf("unknown setting %s\n", k.c_str()); return 2; }
    }
    else if (a == "--no-noise") eng.settings.noise_on = false;
    else if (a == "--no-symp") eng.settings.symp_on = false;
    else if (a == "--no-impulse") eng.settings.impulse = false;
    else if (a == "--no-room") eng.settings.room = false;
    else if (a == "--no-strings") eng.settings.strings = false;
    else {
      std::printf("unknown option %s\n", a.c_str());
      return 2;
    }
  }
  eng.apply_settings();
  eng.reset();
  {  // the voicing, before any note (timed)
    const auto v0 = std::chrono::steady_clock::now();
    eng.request_voicing();
    while (eng.voicing_busy()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const double vs = std::chrono::duration<double>(std::chrono::steady_clock::now() - v0).count();
    if (eng.settings.detune != 1.0 || eng.settings.coupling != 1.0 || eng.settings.inharm != 1.0) std::printf("voicing recomputed in %.2f s\n", vs);
  }
  eng.taps.on = !taps.empty();
  struct Ev { double t; std::string kind; int a, b; };
  std::vector<Ev> events;
  std::ifstream ev(argv[2]);
  std::string line;
  double last = 0;
  while (std::getline(ev, line)) {
    std::istringstream is(line);
    Ev e{0, "", 0, 0};
    if (!(is >> e.kind >> e.t)) continue;
    is >> e.a >> e.b;
    last = std::max(last, e.t);
    events.push_back(e);
  }
  std::stable_sort(events.begin(), events.end(), [](const Ev& x, const Ev& y) { return x.t < y.t; });
  size_t next_ev = 0;
  auto deliver = [&](double until) {
    for (; next_ev < events.size() && events[next_ev].t < until; ++next_ev) {
      const Ev& e = events[next_ev];
      if (e.kind == "on") eng.note_on(e.t, e.a, e.b);
      else if (e.kind == "off") eng.note_off(e.t, e.a);
      else if (e.kind == "cc") eng.controller(e.t, e.a, e.b);
    }
  };
  if (live < 0) deliver(1e300);
  if (seconds < 0) seconds = last + 3.0;
  const int sr = int(eng.sample_rate());
  const long long n = (long long)(seconds * sr);
  std::vector<float> L(n), R(n);
  const int block = live < 0 ? 256 : 1;  // live: sample by sample, so each event arrives exactly live s early
  int max_notes = 0, max_osc = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (long long s = 0; s < n; s += block) {
    const int m = int(std::min<long long>(block, n - s));
    if (live >= 0) deliver(double(s + m) / sr + live);
    eng.process(L.data() + s, R.data() + s, m);
    max_notes = std::max(max_notes, eng.active_notes());
    max_osc = std::max(max_osc, eng.active_oscillators());
  }
  const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("rendered %.1f s in %.2f s (%.2fx real time, %d worker threads); at most %d notes, %d oscillators\n", seconds, el,
              seconds / el, eng.worker_threads(), max_notes, max_osc);
  write_wav(argv[3], L, R, sr);
  if (!taps.empty()) {
    auto& t = eng.taps;
    for (auto* v : {&t.strings[0], &t.strings[1], &t.strings[2], &t.strings[3], &t.symp, &t.impulse[0], &t.impulse[1], &t.noise})
      v->resize(n);
    write_taps(taps, {{"vL", &t.strings[0]}, {"vR", &t.strings[1]}, {"hL", &t.strings[2]}, {"hR", &t.strings[3]},
                      {"symp", &t.symp}, {"impL", &t.impulse[0]}, {"impR", &t.impulse[1]}, {"noise", &t.noise},
                      {"left", &L}, {"right", &R}});
  }
  return 0;
}

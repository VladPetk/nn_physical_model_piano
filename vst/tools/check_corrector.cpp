// The corrector alone on a given render (docs/vst.md): events + a 24 kHz stereo float WAV in, the corrected WAV and
// each frame's prediction out, for vst/check/check_corrector.py.
//   check_corrector bundle.bin events.txt in.wav out.wav db.txt
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "Corrector.h"

using namespace pn;

int main(int argc, char** argv) {
  if (argc < 6) return 2;
  Bundle b;
  b.load(argv[1]);
  Corrector corr(b, b.scalar("sr"));
  std::vector<std::vector<float>> db;
  std::ifstream ev(argv[2]);
  std::string line;
  while (std::getline(ev, line)) {
    std::istringstream is(line);
    std::string kind;
    double t;
    if (!(is >> kind >> t)) continue;
    int a = 0, v = 0;
    is >> a >> v;
    if (kind == "on") corr.note_on(t, a - 21, v);
    else if (kind == "off") corr.note_off(t, a - 21);
    else if (kind == "cc") corr.controller(t, a, v);
  }
  corr.log_db = &db;
  std::ifstream f(argv[3], std::ios::binary);
  std::vector<char> hdr(44);
  f.read(hdr.data(), 44);
  std::vector<float> L, R;
  float x[2];
  while (f.read(reinterpret_cast<char*>(x), 8)) {
    L.push_back(x[0]);
    R.push_back(x[1]);
  }
  for (size_t s = 0; s < L.size(); s += 120) {
    const int n = int(std::min<size_t>(120, L.size() - s));
    corr.process(L.data() + s, R.data() + s, n, 1.0);
  }
  std::ofstream o(argv[4], std::ios::binary);
  o.write(hdr.data(), 44);
  for (size_t i = 0; i < L.size(); ++i) {
    o.write(reinterpret_cast<const char*>(&L[i]), 4);
    o.write(reinterpret_cast<const char*>(&R[i]), 4);
  }
  std::ofstream d(argv[5]);
  for (auto& row : db) {
    for (float v : row) d << v << " ";
    d << "\n";
  }
  std::printf("%zu samples, %zu frames\n", L.size(), db.size());
  return 0;
}

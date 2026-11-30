// E0e (docs/likelihood.md): the C++ step against PyTorch, and the renderer of the likelihood model.
//
//   ar_parity weights.bin inputs.bin out.bin [--int8 1] [--free 1 --seed 1]
//
// inputs.bin (pianonn/armodel.py write_inputs): int32 T, n_frames, Din, n_events; float feat[n_frames][Din];
// float x[T][2]; events (int32 sample, int32 row, float value) sorted by sample.
// Teacher forced (default): out.bin = float params[T][2][3K] (head L, head R). Free running (--free 1): out.bin =
// float audio[T][2] sampled by the model (x in inputs.bin unused).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../ar/ArModel.h"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: ar_parity weights.bin inputs.bin out.bin [--int8 1] [--free 1 --seed 1]\n");
    return 2;
  }
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
  bool int8 = false, free_run = false;
  unsigned seed = 1;
  for (int i = 4; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--int8")) int8 = std::atoi(argv[i + 1]) != 0;
    if (!std::strcmp(argv[i], "--free")) free_run = std::atoi(argv[i + 1]) != 0;
    if (!std::strcmp(argv[i], "--seed")) seed = unsigned(std::atoi(argv[i + 1]));
  }
  ar::Model m;
  m.load(argv[1], int8);
  // diagnostics of free running (docs/likelihood.md 10): switch parts of the means off after loading
  for (int i = 4; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--no-adapt") && std::atoi(argv[i + 1])) m.c.lp_adapt = false;
    if (!std::strcmp(argv[i], "--no-static") && std::atoi(argv[i + 1])) {
      std::fill(m.lpL.begin(), m.lpL.end(), 0.0f), std::fill(m.lpR.begin(), m.lpR.end(), 0.0f), m.lpRL = 0;
    }
    if (!std::strcmp(argv[i], "--mu-scale")) m.c.mu_scale = float(std::atof(argv[i + 1]));
    if (!std::strcmp(argv[i], "--bw-gamma")) m.c.bw_gamma = std::atof(argv[i + 1]);
    if (!std::strcmp(argv[i], "--bw-rho")) m.c.bw_rho = std::atof(argv[i + 1]);
  }
  m.rng = 0x9E3779B9u ^ (seed * 2654435761u);
  if (!m.rng) m.rng = 1;
  FILE* f = std::fopen(argv[2], "rb");
  if (!f) return 3;
  int hdr[4];
  if (std::fread(hdr, 4, 4, f) != 4) return 4;
  const int T = hdr[0], NF = hdr[1], Din = hdr[2], NE = hdr[3];
  if (Din != m.c.Din) {
    std::fprintf(stderr, "Din %d != model %d\n", Din, m.c.Din);
    return 5;
  }
  std::vector<float> feat(size_t(NF) * Din), x(size_t(T) * 2);
  std::vector<int> es(NE), er(NE);
  std::vector<float> ev(NE);
  bool ok = std::fread(feat.data(), 4, feat.size(), f) == feat.size() && std::fread(x.data(), 4, x.size(), f) == x.size();
  for (int e = 0; e < NE && ok; ++e)
    ok = std::fread(&es[e], 4, 1, f) == 1 && std::fread(&er[e], 4, 1, f) == 1 && std::fread(&ev[e], 4, 1, f) == 1;
  std::fclose(f);
  if (!ok) return 6;
  const int K3 = 3 * m.c.K;
  std::vector<float> out(free_run ? size_t(T) * 2 : size_t(T) * 2 * K3);
  std::vector<ar::Model::Event> now;
  int e = 0;
  for (int t = 0; t < T; ++t) {
    if (t % m.c.hop == 0) {
      const int fi = t / m.c.hop;
      if (fi < NF) std::copy(feat.begin() + size_t(fi) * Din, feat.begin() + size_t(fi + 1) * Din, m.feat.begin());
    }
    now.clear();
    while (e < NE && es[e] == t) now.push_back({er[e], ev[e]}), ++e;
    float L, R;
    if (free_run) {
      m.step(now.data(), int(now.size()), &L, &R);
      out[size_t(t) * 2] = L, out[size_t(t) * 2 + 1] = R;
    } else {
      m.step(now.data(), int(now.size()), &L, &R, &x[size_t(t) * 2], &out[size_t(t) * 2 * K3], &out[(size_t(t) * 2 + 1) * K3]);
    }
  }
  FILE* o = std::fopen(argv[3], "wb");
  if (!o) return 7;
  std::fwrite(out.data(), 4, out.size(), o);
  std::fclose(o);
  return 0;
}

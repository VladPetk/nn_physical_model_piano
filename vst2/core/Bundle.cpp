#include "Bundle.h"

#include <cstdint>
#include <cstring>
#include <fstream>

namespace pn {

void Bundle::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("bundle: cannot open " + path);
  char magic[4];
  f.read(magic, 4);
  if (std::memcmp(magic, "PNNB", 4) != 0) throw std::runtime_error("bundle: bad magic in " + path);
  uint32_t version = 0, count = 0;
  f.read(reinterpret_cast<char*>(&version), 4);
  f.read(reinterpret_cast<char*>(&count), 4);
  arrays_.clear();
  for (uint32_t i = 0; i < count; ++i) {
    uint16_t len = 0;
    f.read(reinterpret_cast<char*>(&len), 2);
    std::string name(len, '\0');
    f.read(name.data(), len);
    uint8_t dtype = 0, ndim = 0;
    f.read(reinterpret_cast<char*>(&dtype), 1);
    f.read(reinterpret_cast<char*>(&ndim), 1);
    Array a;
    size_t n = 1;
    for (int k = 0; k < ndim; ++k) {
      uint32_t s = 0;
      f.read(reinterpret_cast<char*>(&s), 4);
      a.shape.push_back(int(s));
      n *= s;
    }
    a.d.resize(n);
    if (dtype == 0) {
      std::vector<float> tmp(n);
      f.read(reinterpret_cast<char*>(tmp.data()), n * 4);
      for (size_t k = 0; k < n; ++k) a.d[k] = tmp[k];
    } else if (dtype == 1) {
      f.read(reinterpret_cast<char*>(a.d.data()), n * 8);
    } else if (dtype == 2) {
      std::vector<int32_t> tmp(n);
      f.read(reinterpret_cast<char*>(tmp.data()), n * 4);
      for (size_t k = 0; k < n; ++k) a.d[k] = tmp[k];
    } else {
      throw std::runtime_error("bundle: unknown dtype for " + name);
    }
    if (!f) throw std::runtime_error("bundle: truncated at " + name);
    arrays_[name] = std::move(a);
  }
}

}  // namespace pn

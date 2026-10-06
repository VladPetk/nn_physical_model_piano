// The exported model (vst/export_model.py, format in vst/bundle_io.py): named arrays, held as double.
#pragma once
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace pn {

struct Array {
  std::vector<int> shape;
  std::vector<double> d;
  size_t size() const { return d.size(); }
  int dim(int i) const { return shape.at(i); }
  double operator[](size_t i) const { return d[i]; }
  const double* ptr(size_t offset = 0) const { return d.data() + offset; }
  // row-major offset of the leading indices (the rest of the row follows)
  size_t at(std::initializer_list<int> idx) const {
    size_t o = 0, i = 0;
    for (int v : idx) { o = o * shape[i] + v; ++i; }
    for (; i < shape.size(); ++i) o *= shape[i];
    return o;
  }
};

class Bundle {
public:
  void load(const std::string& path);
  bool has(const std::string& name) const { return arrays_.count(name) > 0; }
  const Array& get(const std::string& name) const {
    auto it = arrays_.find(name);
    if (it == arrays_.end()) throw std::runtime_error("bundle: no array '" + name + "'");
    return it->second;
  }
  double scalar(const std::string& name) const { return get(name).d.at(0); }

private:
  std::map<std::string, Array> arrays_;
};

}  // namespace pn

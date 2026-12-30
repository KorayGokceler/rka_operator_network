#pragma once
// Private to core/io: owner of an HDF5 identifier.
#include <hdf5.h>

#include <string>

#include "rka/io/result_writer.hpp"

namespace rka::io::detail {

inline void check(hid_t id, const char* what) {
  if (id < 0) throw ResultError(std::string("HDF5 hatası: ") + what);
}
inline void check(herr_t e, const char* what) {
  if (e < 0) throw ResultError(std::string("HDF5 hatası: ") + what);
}

// minimal RAII for hid_t
struct Hid {
  hid_t id = -1;
  herr_t (*closer)(hid_t) = nullptr;
  Hid() = default;
  Hid(hid_t i, herr_t (*c)(hid_t)) : id(i), closer(c) {}  // the caller tests id
  Hid(hid_t i, herr_t (*c)(hid_t), const char* what) : id(i), closer(c) { check(id, what); }
  Hid(const Hid&) = delete;
  Hid& operator=(const Hid&) = delete;
  Hid(Hid&& o) noexcept : id(o.id), closer(o.closer) { o.id = -1; }
  Hid& operator=(Hid&& o) noexcept {
    if (this != &o) {
      if (id >= 0 && closer) closer(id);
      id = o.id;
      closer = o.closer;
      o.id = -1;
    }
    return *this;
  }
  ~Hid() {
    if (id >= 0 && closer) closer(id);
  }
  operator hid_t() const { return id; }
};

}  // namespace rka::io::detail

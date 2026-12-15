#include "rka/io/result_writer.hpp"

#include <hdf5.h>

#include <algorithm>
#include <cstring>

namespace rka::io {

namespace {

void check(hid_t id, const char* what) {
  if (id < 0) throw ResultError(std::string("HDF5 hatası: ") + what);
}
void check(herr_t e, const char* what) {
  if (e < 0) throw ResultError(std::string("HDF5 hatası: ") + what);
}

// minimal RAII for hid_t
struct Hid {
  hid_t id = -1;
  herr_t (*closer)(hid_t) = nullptr;
  Hid() = default;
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

Hid group(hid_t loc, const char* name) { return Hid(H5Gcreate2(loc, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, name); }
Hid space(const std::vector<hsize_t>& dims) {
  return Hid(H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr), H5Sclose, "dataspace");
}
Hid scalar_space() { return Hid(H5Screate(H5S_SCALAR), H5Sclose, "scalar dataspace"); }

Hid string_type() {
  Hid t(H5Tcopy(H5T_C_S1), H5Tclose, "string type");
  check(H5Tset_size(t, H5T_VARIABLE), "H5Tset_size");
  check(H5Tset_cset(t, H5T_CSET_UTF8), "H5Tset_cset");
  return t;
}

void attr_string(hid_t loc, const char* name, const std::string& v) {
  Hid t = string_type();
  Hid s = scalar_space();
  Hid a(H5Acreate2(loc, name, t, s, H5P_DEFAULT, H5P_DEFAULT), H5Aclose, name);
  const char* p = v.c_str();
  check(H5Awrite(a, t, &p), name);
}
void attr_f64(hid_t loc, const char* name, double v) {
  Hid s = scalar_space();
  Hid a(H5Acreate2(loc, name, H5T_IEEE_F64LE, s, H5P_DEFAULT, H5P_DEFAULT), H5Aclose, name);
  check(H5Awrite(a, H5T_NATIVE_DOUBLE, &v), name);
}
void attr_i64(hid_t loc, const char* name, std::int64_t v) {
  Hid s = scalar_space();
  Hid a(H5Acreate2(loc, name, H5T_STD_I64LE, s, H5P_DEFAULT, H5P_DEFAULT), H5Aclose, name);
  long long x = v;
  check(H5Awrite(a, H5T_NATIVE_LLONG, &x), name);
}
void attr_set_f64(hid_t loc, const char* name, double v) {
  if (H5Aexists(loc, name) > 0) check(H5Adelete(loc, name), name);
  attr_f64(loc, name, v);
}
void attr_set_i64(hid_t loc, const char* name, std::int64_t v) {
  if (H5Aexists(loc, name) > 0) check(H5Adelete(loc, name), name);
  attr_i64(loc, name, v);
}

void ds_f64(hid_t loc, const char* name, std::span<const double> data, const std::vector<hsize_t>& dims) {
  Hid s = space(dims);
  Hid d(H5Dcreate2(loc, name, H5T_IEEE_F64LE, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, name);
  if (!data.empty()) check(H5Dwrite(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()), name);
}
void ds_i32(hid_t loc, const char* name, std::span<const std::int32_t> data, const std::vector<hsize_t>& dims) {
  Hid s = space(dims);
  Hid d(H5Dcreate2(loc, name, H5T_STD_I32LE, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, name);
  if (!data.empty()) check(H5Dwrite(d, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()), name);
}
void ds_i64(hid_t loc, const char* name, std::span<const std::int64_t> data, const std::vector<hsize_t>& dims) {
  Hid s = space(dims);
  Hid d(H5Dcreate2(loc, name, H5T_STD_I64LE, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, name);
  static_assert(sizeof(long long) == sizeof(std::int64_t));
  if (!data.empty()) check(H5Dwrite(d, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()), name);
}
void ds_strings(hid_t loc, const char* name, const std::vector<std::string>& v) {
  Hid t = string_type();
  Hid s = space({static_cast<hsize_t>(v.size())});
  Hid d(H5Dcreate2(loc, name, t, s, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose, name);
  std::vector<const char*> p;
  for (const auto& x : v) p.push_back(x.c_str());
  if (!p.empty()) check(H5Dwrite(d, t, H5S_ALL, H5S_ALL, H5P_DEFAULT, p.data()), name);
}

// chunked, gzip-1 compressed f64 dataset with chunk = (1, rest...)
Hid create_slab_dataset(hid_t loc, const char* name, const std::vector<hsize_t>& dims) {
  Hid s = space(dims);
  Hid pl(H5Pcreate(H5P_DATASET_CREATE), H5Pclose, "dcpl");
  std::vector<hsize_t> chunk = dims;
  chunk[0] = 1;
  // keep chunks below ~64 MB
  const hsize_t max_elems = 8u * 1024u * 1024u;
  hsize_t per = 1;
  for (std::size_t i = 1; i < dims.size(); ++i) per *= dims[i];
  if (per > max_elems && dims.size() == 2) chunk[1] = max_elems;
  if (per > max_elems && dims.size() == 3) chunk[1] = std::max<hsize_t>(1, max_elems / dims[2]);
  check(H5Pset_chunk(pl, static_cast<int>(chunk.size()), chunk.data()), "H5Pset_chunk");
  check(H5Pset_deflate(pl, 1), "H5Pset_deflate");
  return Hid(H5Dcreate2(loc, name, H5T_IEEE_F64LE, s, H5P_DEFAULT, pl, H5P_DEFAULT), H5Dclose, name);
}

void write_slab(hid_t ds, std::size_t slot, const std::vector<hsize_t>& dims, const double* data) {
  Hid fs(H5Dget_space(ds), H5Sclose, "dataset space");
  std::vector<hsize_t> start(dims.size(), 0), count = dims;
  start[0] = slot;
  count[0] = 1;
  check(H5Sselect_hyperslab(fs, H5S_SELECT_SET, start.data(), nullptr, count.data(), nullptr), "hyperslab");
  Hid ms = space(count);
  check(H5Dwrite(ds, H5T_NATIVE_DOUBLE, ms, fs, H5P_DEFAULT, data), "slab write");
}

}  // namespace

struct ResultWriter::Impl {
  hid_t file = -1;
  Hid meta, cur;  // groups kept open while streaming
  Hid jre, jim, cre, cim;
  std::vector<hsize_t> jdims, cdims;
  std::size_t n_slots = 0, n_cslots = 0;
  std::vector<double> bre, bim;  // deinterleave buffers
  bool cur_open = false, coef_open = false, coupled = false;
  Hid op;  // /operator group
  struct OpRows {
    Hid re, im;
    std::vector<hsize_t> dims;
  };
  std::vector<OpRows> oprows;
};

ResultWriter::ResultWriter(const std::string& path) : p_(new Impl) {
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);  // no HDF5 error stack on stdout/stderr
  p_->file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  if (p_->file < 0) {
    delete p_;
    p_ = nullptr;
    throw ResultError("Sonuç dosyası oluşturulamadı: " + path);
  }
}

ResultWriter::~ResultWriter() {
  if (p_) {
    try {
      close();
    } catch (...) {
    }
    delete p_;
  }
}

void ResultWriter::close() {
  if (!p_ || p_->file < 0) return;
  // release datasets / groups before the file so that the file is really closed
  p_->jre = Hid(); p_->jim = Hid(); p_->cre = Hid(); p_->cim = Hid();
  p_->oprows.clear();
  p_->meta = Hid(); p_->cur = Hid(); p_->op = Hid();
  const herr_t fl = H5Fflush(p_->file, H5F_SCOPE_GLOBAL);
  const herr_t cl = H5Fclose(p_->file);
  p_->file = -1;
  if (fl < 0 || cl < 0) throw ResultError("HDF5 dosyası kapatılamadı");
}

void ResultWriter::write_header(const ResultHeader& h) {
  const hid_t f = p_->file;
  const std::size_t nv = h.vertices.size() / 3, nt = h.triangles.size() / 3;
  if (h.vertices.size() % 3 || h.triangles.size() % 3) throw ResultError("vertices/triangles uzunluğu 3'ün katı olmalı");
  if (h.theta_deg.size() != h.phi_deg.size()) throw ResultError("theta_deg/phi_deg aynı uzunlukta olmalı");
  if (h.mode != "monostatic" && h.mode != "bistatic") throw ResultError("mode monostatic|bistatic olmalı");

  attr_string(f, "format", "rka-result");
  attr_i64(f, "format_version", 1);
  attr_string(f, "solver_version", h.solver_version);

  p_->meta = group(f, "meta");
  hid_t m = p_->meta;
  attr_f64(m, "frequency_hz", h.frequency_hz);
  attr_f64(m, "wavelength_m", h.wavelength_m);
  attr_i64(m, "n_unknowns", h.n_unknowns);
  attr_string(m, "method", h.method);
  attr_string(m, "formulation", h.formulation);
  attr_f64(m, "alpha", h.alpha);
  attr_f64(m, "solve_seconds", 0.0);
  attr_f64(m, "total_seconds", 0.0);
  attr_i64(m, "peak_memory_bytes", 0);
  attr_string(m, "mode", h.mode);
  attr_string(m, "config_json", h.config_json);

  {
    Hid g = group(f, "mesh");
    ds_f64(g, "vertices", h.vertices, {nv, 3});
    ds_i32(g, "triangles", h.triangles, {nt, 3});
  }
  {
    Hid g = group(f, "excitations");
    ds_f64(g, "theta_deg", h.theta_deg, {h.theta_deg.size()});
    ds_f64(g, "phi_deg", h.phi_deg, {h.phi_deg.size()});
    ds_strings(g, "polarizations", h.polarizations);
  }
}

void ResultWriter::write_timings(double solve_seconds, double total_seconds, std::int64_t peak_memory_bytes) {
  if (p_->meta.id < 0) throw ResultError("write_timings: önce write_header çağrılmalı");
  attr_set_f64(p_->meta, "solve_seconds", solve_seconds);
  attr_set_f64(p_->meta, "total_seconds", total_seconds);
  attr_set_i64(p_->meta, "peak_memory_bytes", peak_memory_bytes);
}

void ResultWriter::begin_currents(const std::vector<std::int32_t>& excitations, std::size_t n_triangles,
                                  std::size_t n_coefficients) {
  const hid_t f = p_->file;
  if (p_->cur.id < 0) p_->cur = group(f, "currents");
  p_->n_slots = excitations.size();
  ds_i32(p_->cur, "excitation_index", excitations, {excitations.size()});
  p_->jdims = {excitations.size(), n_triangles, 3};
  p_->jre = create_slab_dataset(p_->cur, "triangle_J_re", p_->jdims);
  p_->jim = create_slab_dataset(p_->cur, "triangle_J_im", p_->jdims);
  p_->cur_open = true;
  if (n_coefficients > 0) {
    begin_coefficients(excitations, n_coefficients);
    p_->coupled = true;
  }
}

void ResultWriter::begin_coefficients(const std::vector<std::int32_t>& excitations, std::size_t n_coefficients) {
  if (p_->coef_open) throw ResultError("begin_coefficients: zaten çağrıldı");
  if (excitations.empty() || n_coefficients == 0) throw ResultError("begin_coefficients: boş küme");
  if (p_->cur.id < 0) p_->cur = group(p_->file, "currents");
  ds_i32(p_->cur, "coefficient_excitation_index", excitations, {excitations.size()});
  p_->n_cslots = excitations.size();
  p_->cdims = {excitations.size(), n_coefficients};
  p_->cre = create_slab_dataset(p_->cur, "coefficients_re", p_->cdims);
  p_->cim = create_slab_dataset(p_->cur, "coefficients_im", p_->cdims);
  p_->coef_open = true;
}

void ResultWriter::write_coefficients(std::size_t slot, const std::complex<double>* coeffs) {
  if (!p_->coef_open || slot >= p_->n_cslots) throw ResultError("write_coefficients: geçersiz yuva");
  const std::size_t nc = p_->cdims[1];
  p_->bre.resize(nc);
  p_->bim.resize(nc);
  for (std::size_t i = 0; i < nc; ++i) {
    p_->bre[i] = coeffs[i].real();
    p_->bim[i] = coeffs[i].imag();
  }
  write_slab(p_->cre, slot, p_->cdims, p_->bre.data());
  write_slab(p_->cim, slot, p_->cdims, p_->bim.data());
}

int ResultWriter::begin_operator_rows(const std::string& name, const std::vector<std::int32_t>& index, std::size_t n) {
  if (index.empty() || n == 0) throw ResultError("begin_operator_rows: boş küme");
  if (p_->op.id < 0) p_->op = group(p_->file, "operator");
  ds_i32(p_->op, (name + "_index").c_str(), index, {index.size()});
  Impl::OpRows r;
  r.dims = {index.size(), n};
  r.re = create_slab_dataset(p_->op, (name + "_re").c_str(), r.dims);
  r.im = create_slab_dataset(p_->op, (name + "_im").c_str(), r.dims);
  p_->oprows.push_back(std::move(r));
  return static_cast<int>(p_->oprows.size()) - 1;
}

void ResultWriter::write_operator_row(int handle, std::size_t slot, const std::complex<double>* row) {
  if (handle < 0 || static_cast<std::size_t>(handle) >= p_->oprows.size()) throw ResultError("write_operator_row: geçersiz tanıtıcı");
  const auto& r = p_->oprows[static_cast<std::size_t>(handle)];
  if (slot >= r.dims[0]) throw ResultError("write_operator_row: geçersiz yuva");
  const std::size_t n = r.dims[1];
  p_->bre.resize(n);
  p_->bim.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    p_->bre[i] = row[i].real();
    p_->bim[i] = row[i].imag();
  }
  write_slab(r.re, slot, r.dims, p_->bre.data());
  write_slab(r.im, slot, r.dims, p_->bim.data());
}

void ResultWriter::write_rwg(std::span<const std::int32_t> edge_v0, std::span<const std::int32_t> edge_v1,
                             std::span<const std::int32_t> tri_plus, std::span<const std::int32_t> tri_minus,
                             std::span<const std::int32_t> vert_plus, std::span<const std::int32_t> vert_minus) {
  const std::size_t n = edge_v0.size();
  for (auto sp : {edge_v1, tri_plus, tri_minus, vert_plus, vert_minus})
    if (sp.size() != n) throw ResultError("write_rwg: dizi uzunlukları uyuşmuyor");
  Hid g(H5Gcreate2(p_->file, "mesh/rwg", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "mesh/rwg");
  ds_i32(g, "edge_v0", edge_v0, {n});
  ds_i32(g, "edge_v1", edge_v1, {n});
  ds_i32(g, "tri_plus", tri_plus, {n});
  ds_i32(g, "tri_minus", tri_minus, {n});
  ds_i32(g, "vert_plus", vert_plus, {n});
  ds_i32(g, "vert_minus", vert_minus, {n});
}

void ResultWriter::write_current(std::size_t slot, const std::complex<double>* J, const std::complex<double>* coeffs) {
  if (!p_->cur_open || slot >= p_->n_slots) throw ResultError("write_current: geçersiz yuva");
  const std::size_t nj = p_->jdims[1] * 3;
  p_->bre.resize(nj);
  p_->bim.resize(nj);
  for (std::size_t i = 0; i < nj; ++i) {
    p_->bre[i] = J[i].real();
    p_->bim[i] = J[i].imag();
  }
  write_slab(p_->jre, slot, p_->jdims, p_->bre.data());
  write_slab(p_->jim, slot, p_->jdims, p_->bim.data());
  if (p_->coupled) {
    if (!coeffs) throw ResultError("write_current: katsayılar bekleniyordu");
    write_coefficients(slot, coeffs);
  }
}

void ResultWriter::write_rcs(std::span<const double> sigma, std::span<const double> ff_re, std::span<const double> ff_im,
                             const std::vector<std::size_t>& dims, std::span<const double> obs_theta,
                             std::span<const double> obs_phi) {
  std::size_t total = 1;
  std::vector<hsize_t> d;
  for (auto x : dims) {
    total *= x;
    d.push_back(x);
  }
  if (sigma.size() != total || ff_re.size() != total || ff_im.size() != total) throw ResultError("write_rcs: boyut uyuşmazlığı");
  if (dims.size() != 3 && dims.size() != 4) throw ResultError("write_rcs: boyut sayısı 3 (monostatik) veya 4 (bistatik) olmalı");
  Hid g = group(p_->file, "rcs");
  ds_f64(g, "sigma_m2", sigma, d);
  if (dims.size() == 4) {
    if (obs_theta.size() != dims[2] || obs_phi.size() != dims[2]) throw ResultError("write_rcs: gözlem açıları uyuşmuyor");
    ds_f64(g, "obs_theta_deg", obs_theta, {obs_theta.size()});
    ds_f64(g, "obs_phi_deg", obs_phi, {obs_phi.size()});
  }
  ds_f64(g, "far_field_re", ff_re, d);
  ds_f64(g, "far_field_im", ff_im, d);
}

void ResultWriter::write_convergence(const std::vector<std::vector<double>>& residuals,
                                     const std::vector<std::int32_t>& iterations) {
  if (residuals.size() != iterations.size()) throw ResultError("write_convergence: boyut uyuşmazlığı");
  std::vector<double> all;
  std::vector<std::int64_t> offsets(residuals.size() + 1, 0);
  for (std::size_t e = 0; e < residuals.size(); ++e) {
    all.insert(all.end(), residuals[e].begin(), residuals[e].end());
    offsets[e + 1] = static_cast<std::int64_t>(all.size());
  }
  Hid g = group(p_->file, "convergence");
  ds_f64(g, "residuals", all, {all.size()});
  ds_i64(g, "offsets", offsets, {offsets.size()});
  ds_i32(g, "iterations", iterations, {iterations.size()});
}

}  // namespace rka::io

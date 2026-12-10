#include "rka/io/initial_guess.hpp"

#include <hdf5.h>

#include <algorithm>
#include <unordered_map>

#include "rka/io/job.hpp"

namespace rka::io {

struct InitialGuessFile::Impl {
  hid_t file = -1, dre = -1, dim = -1;
  std::unordered_map<std::int32_t, std::size_t> slot;
  std::vector<double> bre, bim;
  ~Impl() {
    if (dre >= 0) H5Dclose(dre);
    if (dim >= 0) H5Dclose(dim);
    if (file >= 0) H5Fclose(file);
  }
};

InitialGuessFile::InitialGuessFile(const std::string& path, std::size_t n_unknowns) : p_(new Impl), n_(n_unknowns) {
  try {
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    p_->file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (p_->file < 0) throw ConfigError("solver.initial_guess dosyası açılamadı: " + path);
    hid_t di = H5Dopen2(p_->file, "excitation_index", H5P_DEFAULT);
    p_->dre = H5Dopen2(p_->file, "coeff_re", H5P_DEFAULT);
    p_->dim = H5Dopen2(p_->file, "coeff_im", H5P_DEFAULT);
    if (di < 0 || p_->dre < 0 || p_->dim < 0) {
      if (di >= 0) H5Dclose(di);
      throw ConfigError("solver.initial_guess: excitation_index / coeff_re / coeff_im veri kümeleri gerekli");
    }
    hsize_t dims[2] = {0, 0};
    hid_t sp = H5Dget_space(p_->dre);
    const int nd = H5Sget_simple_extent_ndims(sp);
    if (nd == 2) H5Sget_simple_extent_dims(sp, dims, nullptr);
    H5Sclose(sp);
    if (nd != 2 || dims[1] != n_unknowns) {
      H5Dclose(di);
      throw ConfigError("solver.initial_guess: coeff_re şekli (Nexc, N=" + std::to_string(n_unknowns) + ") olmalı");
    }
    index_.resize(dims[0]);
    if (dims[0] > 0 && H5Dread(di, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, index_.data()) < 0) {
      H5Dclose(di);
      throw ConfigError("solver.initial_guess: excitation_index okunamadı");
    }
    H5Dclose(di);
    for (std::size_t i = 0; i < index_.size(); ++i) p_->slot[index_[i]] = i;
  } catch (...) {
    delete p_;
    throw;
  }
}

InitialGuessFile::~InitialGuessFile() { delete p_; }

bool InitialGuessFile::has(std::size_t e) const { return p_->slot.count(static_cast<std::int32_t>(e)) > 0; }

void InitialGuessFile::read(std::size_t e, std::complex<double>* out) const {
  const std::size_t s = p_->slot.at(static_cast<std::int32_t>(e));
  p_->bre.resize(n_);
  p_->bim.resize(n_);
  const hsize_t start[2] = {s, 0}, count[2] = {1, n_};
  hid_t ms = H5Screate_simple(2, count, nullptr);
  auto rd = [&](hid_t ds, double* buf) {
    hid_t fs = H5Dget_space(ds);
    H5Sselect_hyperslab(fs, H5S_SELECT_SET, start, nullptr, count, nullptr);
    const herr_t r = H5Dread(ds, H5T_NATIVE_DOUBLE, ms, fs, H5P_DEFAULT, buf);
    H5Sclose(fs);
    if (r < 0) throw ConfigError("solver.initial_guess: satır okunamadı");
  };
  try {
    rd(p_->dre, p_->bre.data());
    rd(p_->dim, p_->bim.data());
  } catch (...) {
    H5Sclose(ms);
    throw;
  }
  H5Sclose(ms);
  for (std::size_t i = 0; i < n_; ++i) out[i] = {p_->bre[i], p_->bim[i]};
}

}  // namespace rka::io

#include "rka/io/initial_guess.hpp"

#include <hdf5.h>

#include <cmath>
#include <unordered_map>

#include "hid.hpp"
#include "rka/io/job.hpp"

namespace rka::io {

namespace {

using detail::Hid;

constexpr hsize_t kMaxRows = 10'000'000;  // the largest number of excitations of a job

// dims of `ds` if it has exactly `rank` dimensions
bool extent(hid_t ds, int rank, hsize_t* dims) {
  const Hid space(H5Dget_space(ds), H5Sclose);
  return space.id >= 0 && H5Sget_simple_extent_ndims(space) == rank && H5Sget_simple_extent_dims(space, dims, nullptr) == rank;
}

}  // namespace

struct InitialGuessFile::Impl {
  Hid file, dre, dim;  // closed in reverse order: the datasets before the file
  std::unordered_map<std::int32_t, std::size_t> slot;
  std::vector<double> bre, bim;
};

InitialGuessFile::InitialGuessFile(const std::string& path, std::size_t n_unknowns)
    : p_(std::make_unique<Impl>()), n_(n_unknowns) {
  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  p_->file = Hid(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  if (p_->file.id < 0) throw ConfigError("solver.initial_guess dosyası açılamadı: " + path);
  const Hid di(H5Dopen2(p_->file, "excitation_index", H5P_DEFAULT), H5Dclose);
  p_->dre = Hid(H5Dopen2(p_->file, "coeff_re", H5P_DEFAULT), H5Dclose);
  p_->dim = Hid(H5Dopen2(p_->file, "coeff_im", H5P_DEFAULT), H5Dclose);
  if (di.id < 0 || p_->dre.id < 0 || p_->dim.id < 0)
    throw ConfigError("solver.initial_guess: excitation_index / coeff_re / coeff_im veri kümeleri gerekli");
  hsize_t re[2] = {0, 0}, im[2] = {0, 0}, rows = 0;
  if (!extent(p_->dre, 2, re) || re[1] != n_unknowns)
    throw ConfigError("solver.initial_guess: coeff_re şekli (Nexc, N=" + std::to_string(n_unknowns) + ") olmalı");
  if (!extent(p_->dim, 2, im) || im[0] != re[0] || im[1] != re[1])
    throw ConfigError("solver.initial_guess: coeff_im şekli coeff_re ile aynı olmalı");
  if (!extent(di, 1, &rows) || rows != re[0])
    throw ConfigError("solver.initial_guess: excitation_index uzunluğu coeff_re satır sayısına eşit olmalı");
  if (rows > kMaxRows) throw ConfigError("solver.initial_guess: satır sayısı çok büyük");
  index_.resize(rows);
  if (rows > 0 && H5Dread(di, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, index_.data()) < 0)
    throw ConfigError("solver.initial_guess: excitation_index okunamadı");
  for (std::size_t i = 0; i < index_.size(); ++i) p_->slot[index_[i]] = i;
}

InitialGuessFile::~InitialGuessFile() = default;

bool InitialGuessFile::has(std::size_t e) const { return p_->slot.count(static_cast<std::int32_t>(e)) > 0; }

void InitialGuessFile::read(std::size_t e, std::complex<double>* out) const {
  const std::size_t s = p_->slot.at(static_cast<std::int32_t>(e));
  p_->bre.resize(n_);
  p_->bim.resize(n_);
  const hsize_t start[2] = {s, 0}, count[2] = {1, n_};
  const Hid ms(H5Screate_simple(2, count, nullptr), H5Sclose);
  auto rd = [&](hid_t ds, double* buf) {
    const Hid fs(H5Dget_space(ds), H5Sclose);
    if (ms.id < 0 || fs.id < 0 || H5Sselect_hyperslab(fs, H5S_SELECT_SET, start, nullptr, count, nullptr) < 0 ||
        H5Dread(ds, H5T_NATIVE_DOUBLE, ms, fs, H5P_DEFAULT, buf) < 0)
      throw ConfigError("solver.initial_guess: satır okunamadı");
  };
  rd(p_->dre, p_->bre.data());
  rd(p_->dim, p_->bim.data());
  for (std::size_t i = 0; i < n_; ++i) {
    if (!std::isfinite(p_->bre[i]) || !std::isfinite(p_->bim[i]))
      throw ConfigError("solver.initial_guess: sonlu olmayan değer (uyarım " + std::to_string(e) + ")");
    out[i] = {p_->bre[i], p_->bim[i]};
  }
}

}  // namespace rka::io

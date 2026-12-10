#pragma once
// solver.initial_guess file (docs/contracts/solver_cli.md): complex RWG coefficients per excitation used as the
// Krylov initial guess x0. HDF5 datasets: excitation_index i32 (Nexc,), coeff_re / coeff_im f32|f64 (Nexc, N).
// Rows are read lazily (one hyperslab per excitation), so very large files (N ~ 1e6) are never loaded at once.
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rka::io {

class InitialGuessFile {
public:
  // Throws ConfigError (job.hpp) if the file / datasets are missing or the width differs from n_unknowns.
  InitialGuessFile(const std::string& path, std::size_t n_unknowns);
  ~InitialGuessFile();
  InitialGuessFile(const InitialGuessFile&) = delete;
  InitialGuessFile& operator=(const InitialGuessFile&) = delete;

  bool has(std::size_t excitation) const;
  // Writes N values into `out`. Precondition: has(excitation).
  void read(std::size_t excitation, std::complex<double>* out) const;
  const std::vector<std::int32_t>& excitations() const { return index_; }

private:
  struct Impl;
  Impl* p_;
  std::vector<std::int32_t> index_;
  std::size_t n_;
};

}  // namespace rka::io

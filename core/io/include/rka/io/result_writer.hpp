#pragma once
// HDF5 result writer implementing docs/contracts/result_hdf5.md (format_version 1).
//
// Streaming usage (rka_solve): the file is created and the static part written first, the surface
// currents are appended one excitation at a time while solving (so only one current vector lives
// in memory), and the RCS / convergence / timings are written at the end.
//
//   ResultWriter w(path);
//   w.write_header(h);
//   w.begin_currents({0}, Nt, N);         // optional
//   w.write_current(0, J, coeffs);        // optional, once per slot
//   w.write_rcs(...); w.write_convergence(...); w.write_timings(...);
//   w.close();
//
// All strings are variable-length UTF-8 (h5py reads attributes as str, datasets as bytes/str).
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace rka::io {

struct ResultError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct ResultHeader {
  std::string solver_version = "0.1.0";
  // /meta
  double frequency_hz = 0, wavelength_m = 0, alpha = 0.5;
  std::int64_t n_unknowns = 0;
  std::string method;       // "mom" | "mlfma"
  std::string formulation;  // "EFIE" | "MFIE" | "CFIE"
  std::string mode;         // "monostatic" | "bistatic"
  std::string config_json;
  // /mesh
  std::span<const double> vertices;         // (Nv, 3) row-major, meters
  std::span<const std::int32_t> triangles;  // (Nt, 3) row-major, 0-based
  // /excitations
  std::span<const double> theta_deg, phi_deg;  // (Na,)
  std::vector<std::string> polarizations;      // (Np,)
};

class ResultWriter {
public:
  explicit ResultWriter(const std::string& path);  // creates / truncates; throws ResultError
  ~ResultWriter();
  ResultWriter(const ResultWriter&) = delete;
  ResultWriter& operator=(const ResultWriter&) = delete;

  // Root attributes, /meta (timings are written later with write_timings; they default to 0),
  // /mesh and /excitations.
  void write_header(const ResultHeader& h);

  // Creates /currents for `excitations.size()` slots: triangle_J_re/im (Ns, Nt, 3) and, if
  // n_coefficients > 0, coefficients_re/im (Ns, N).
  void begin_currents(const std::vector<std::int32_t>& excitations, std::size_t n_triangles, std::size_t n_coefficients);
  // J: Nt*3 complex values, row-major (triangle, component); coeffs: N values or nullptr.
  void write_current(std::size_t slot, const std::complex<double>* J, const std::complex<double>* coeffs);

  // sigma / far field: monostatic dims (Na, Np, 2); bistatic (Na, Np, No, 2) (obs_* then non-empty).
  void write_rcs(std::span<const double> sigma_m2, std::span<const double> far_field_re,
                 std::span<const double> far_field_im, const std::vector<std::size_t>& dims,
                 std::span<const double> obs_theta_deg = {}, std::span<const double> obs_phi_deg = {});

  // One residual history per excitation (e = i_angle * n_pol + i_pol); iterations (Na*Np,).
  void write_convergence(const std::vector<std::vector<double>>& residuals, const std::vector<std::int32_t>& iterations);

  void write_timings(double solve_seconds, double total_seconds, std::int64_t peak_memory_bytes);

  // Flush and close (idempotent). The destructor closes too (errors are swallowed there).
  void close();

private:
  struct Impl;
  Impl* p_;
};

}  // namespace rka::io

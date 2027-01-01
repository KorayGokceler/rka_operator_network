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
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace rka::io {

struct ResultError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct ResultHeader {
  std::string solver_version = "0.2.0";
  // /meta
  double frequency_hz = 0, wavelength_m = 0, alpha = 0.5;
  std::int64_t n_unknowns = 0;
  std::string method;       // "mom" | "mlfma"
  std::string formulation;  // "EFIE" | "MFIE" | "CFIE"
  std::string mode;         // "monostatic" | "bistatic"
  std::string config_json;
  // /meta: provenance of the run (no host name, no user name)
  std::string git_commit = "unknown";
  int git_dirty = -1;                    // 0 clean, 1 local changes, -1 unknown
  std::string compiler = "unknown", build_flags = "unknown";
  std::string created_at = "unknown";    // UTC, "YYYY-MM-DDTHH:MM:SSZ"
  std::string mesh_sha256 = "unknown";   // of the mesh file as read
  std::int64_t threads = 0;              // 0 unknown
  double tolerance = 0.0;                // solver.tol of the job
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
  ResultWriter(ResultWriter&&) = delete;
  ResultWriter& operator=(ResultWriter&&) = delete;

  // Root attributes, /meta (timings are written later with write_timings; they default to 0),
  // /mesh and /excitations.
  void write_header(const ResultHeader& h);

  // Creates /currents for `excitations.size()` slots: triangle_J_re/im (Ns, Nt, 3) and, if
  // n_coefficients > 0, coefficients_re/im (Ns, N) for the same excitations (legacy coupling; the
  // coefficient_excitation_index is then equal to excitation_index). For independent coefficient
  // subsets (outputs.save_coefficients) use begin_coefficients() instead (n_coefficients = 0 here).
  void begin_currents(const std::vector<std::int32_t>& excitations, std::size_t n_triangles, std::size_t n_coefficients);
  // J: Nt*3 complex values, row-major (triangle, component); coeffs: N values or nullptr.
  void write_current(std::size_t slot, const std::complex<double>* J, const std::complex<double>* coeffs);

  // /currents/coefficients_re/_im (Nc, N) + /currents/coefficient_excitation_index (Nc,): RWG coefficients of
  // the listed excitations, independent of the triangle_J slots. Call once, then write_coefficients per slot.
  void begin_coefficients(const std::vector<std::int32_t>& excitations, std::size_t n_coefficients);
  void write_coefficients(std::size_t slot, const std::complex<double>* coeffs);

  // /operator/<name>_re/_im (M, N) + /operator/<name>_index (M,): rows produced from the system operator
  // (outputs.save_rhs -> "rhs", outputs.apply_operator -> "applied"). Returns a handle for write_operator_row.
  int begin_operator_rows(const std::string& name, const std::vector<std::int32_t>& index, std::size_t n);
  void write_operator_row(int handle, std::size_t slot, const std::complex<double>* row);

  // /mesh/rwg/{edge_v0,edge_v1,tri_plus,tri_minus,vert_plus,vert_minus} (N,) int32, all of the same length.
  void write_rwg(std::span<const std::int32_t> edge_v0, std::span<const std::int32_t> edge_v1,
                 std::span<const std::int32_t> tri_plus, std::span<const std::int32_t> tri_minus,
                 std::span<const std::int32_t> vert_plus, std::span<const std::int32_t> vert_minus);

  // sigma / far field: monostatic dims (Na, Np, 2); bistatic (Na, Np, No, 2) (obs_* then non-empty).
  void write_rcs(std::span<const double> sigma_m2, std::span<const double> far_field_re,
                 std::span<const double> far_field_im, const std::vector<std::size_t>& dims,
                 std::span<const double> obs_theta_deg = {}, std::span<const double> obs_phi_deg = {});

  // One residual history per excitation (e = i_angle * n_pol + i_pol); iterations (Na*Np,).
  // converged (Na*Np,): 1 where the last residual met the tolerance; not written if empty.
  // fallback_from: first excitation solved with the second preconditioner; < 0: none (the attribute is not written).
  void write_convergence(const std::vector<std::vector<double>>& residuals, const std::vector<std::int32_t>& iterations,
                         const std::vector<std::int32_t>& converged = {}, std::int64_t fallback_from = -1);

  void write_timings(double solve_seconds, double total_seconds, std::int64_t peak_memory_bytes);

  // Flush and close (idempotent). The destructor closes too (errors are swallowed there).
  void close();

private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace rka::io

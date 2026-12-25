#pragma once
// job.json parsing (docs/contracts/solver_cli.md): typed structs, defaults, validation, angle specs.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace rka::io {

// Invalid / inconsistent job description. The message is user-facing (Turkish, like the backend).
struct ConfigError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Angle spec: a number, a list of numbers, or {start, stop, step} (stop inclusive, tolerant to
// floating point error: n = floor((stop-start)/step + 1e-9) + 1; stop/step default to start/1).
// Same rule as python/rka_py/io/angles.py. Throws ConfigError.
std::vector<double> expand_angles(const nlohmann::json& spec);

// Cartesian product theta x phi, theta varying fastest: i = i_phi * n_theta + i_theta.
void angle_grid(const std::vector<double>& theta, const std::vector<double>& phi,
                std::vector<double>& theta_out, std::vector<double>& phi_out);

struct JobConfig {
  // mesh
  std::string mesh_file;
  double mesh_scale = 1.0;
  double frequency_hz = 3.0e8;

  // formulation: "auto" | "EFIE" | "MFIE" | "CFIE" (normalised case)
  std::string formulation = "auto";
  double alpha = 0.5;

  // method: "auto" | "mom" | "mlfma"
  std::string method = "auto";
  int mlfma_digits = 3;
  double mlfma_leaf_box_wavelengths = 0.25;
  bool mlfma_near_field_single = true;  // near_field_precision "single" | "double"

  // solver: type "auto" | "gmres" | "fgmres" | "bicgstab" | "direct" | "none" (no solve: operator outputs only);
  // preconditioner
  // "auto" | "none" | "block_jacobi" | "ilu0" | "sai"
  std::string solver = "auto";
  int restart = 50;
  double tol = 1e-3;
  int max_iter = 1000;
  std::string preconditioner = "auto";
  int block_size = 1;  // > 1 (multiple of 8): MLFMA + GMRES solves this many excitations together (block GMRES)
  // solver.initial_guess: HDF5 file with complex RWG coefficients used as the Krylov initial guess x0
  // (datasets coeff_re / coeff_im (Nexc, N), excitation_index (Nexc,)); empty = none.
  std::string initial_guess;

  // excitation / observation
  std::string mode = "monostatic";  // "monostatic" | "bistatic"
  std::vector<double> inc_theta_axis_deg, inc_phi_axis_deg;  // the two axes
  std::vector<std::string> polarizations{"theta", "phi"};
  std::vector<double> obs_theta_axis_deg, obs_phi_axis_deg;  // bistatic only (still filled by default)

  // flattened incidence / observation sets (theta fastest), degrees
  std::vector<double> inc_theta_deg, inc_phi_deg;
  std::vector<double> obs_theta_deg, obs_phi_deg;

  // outputs
  std::string save_currents = "first";  // "none" | "first" | "all"
  // outputs.save_coefficients: false | true (= all) | {"every": k} | [excitation indices].
  // `save_coefficients` is true iff at least one excitation is selected; the selection is
  // coefficient_excitations() (sorted, unique, 0-based excitation indices).
  bool save_coefficients = false;
  bool coeff_all = false;                 // true / {"every": 1}
  std::size_t coeff_every = 0;            // {"every": k}: 0, k, 2k, ... (0 = not used)
  std::vector<std::size_t> coeff_list;    // explicit list (sorted, unique)
  bool save_rwg = false;                  // write /mesh/rwg/*
  // outputs.save_rhs: write the right-hand side of every excitation (/operator/rhs_*), same weights as the matrix.
  bool save_rhs = false;
  // outputs.apply_operator: HDF5 file of vectors (initial_guess layout: excitation_index = row labels, coeff_re/_im
  // (M, N)); the solver writes y_m = Z x_m to /operator/applied_* (dense matrix or MLFMA operator). Empty = none.
  std::string apply_operator;

  std::string raw_json;  // the job.json text (stored as /meta config_json)

  std::size_t n_angles() const { return inc_theta_deg.size(); }
  std::size_t n_pol() const { return polarizations.size(); }
  std::size_t n_excitations() const { return n_angles() * n_pol(); }
  std::size_t n_obs() const { return obs_theta_deg.size(); }
  bool bistatic() const { return mode == "bistatic"; }
  // excitation index e = i_angle * n_pol + i_pol
  static std::size_t excitation_index(std::size_t i_angle, std::size_t i_pol, std::size_t n_pol) {
    return i_angle * n_pol + i_pol;
  }
  // Excitation indices whose RWG coefficients are written (empty if save_coefficients is false).
  std::vector<std::int32_t> coefficient_excitations() const {
    std::vector<std::int32_t> out;
    const std::size_t ne = n_excitations();
    if (coeff_all) {
      for (std::size_t e = 0; e < ne; ++e) out.push_back(static_cast<std::int32_t>(e));
    } else if (coeff_every > 0) {
      for (std::size_t e = 0; e < ne; e += coeff_every) out.push_back(static_cast<std::int32_t>(e));
    } else {
      for (std::size_t e : coeff_list) out.push_back(static_cast<std::int32_t>(e));
    }
    return out;
  }
  // Number of excitations whose currents are saved given save_currents.
  std::size_t n_saved_currents() const {
    return save_currents == "all" ? n_excitations() : (save_currents == "first" ? std::min<std::size_t>(1, n_excitations()) : 0);
  }
};

// Parse + validate. Throws ConfigError (bad JSON, unknown enum values, out-of-range numbers ...).
JobConfig parse_job_config(const std::string& json_text);
JobConfig load_job_config(const std::string& path);

}  // namespace rka::io

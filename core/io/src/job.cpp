#include "rka/io/job.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

namespace rka::io {

using json = nlohmann::json;

namespace {

constexpr std::size_t kMaxAngles = 1'000'000;                // per axis
constexpr std::size_t kMaxExcitations = 10'000'000;          // incidence angles x polarisations
constexpr std::size_t kMaxObservations = 400'000'000;        // observation angles x excitations

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}

[[noreturn]] void fail(const std::string& msg) { throw ConfigError(msg); }

const json* find(const json& obj, const char* key) {
  if (!obj.is_object()) return nullptr;
  auto it = obj.find(key);
  if (it == obj.end() || it->is_null()) return nullptr;
  return &*it;
}

const json* section(const json& root, const char* key) {
  const json* s = find(root, key);
  if (s && !s->is_object()) fail(std::string("'") + key + "' bir nesne olmalı");
  return s;
}

double get_number(const json& obj, const char* key, const std::string& path, double def) {
  const json* v = find(obj, key);
  if (!v) return def;
  if (!v->is_number()) fail(path + "." + key + " bir sayı olmalı");
  double d = v->get<double>();
  if (!std::isfinite(d)) fail(path + "." + key + " sonlu olmalı");
  return d;
}

int get_int(const json& obj, const char* key, const std::string& path, int def) {
  const json* v = find(obj, key);
  if (!v) return def;
  if (!v->is_number()) fail(path + "." + key + " bir tamsayı olmalı");
  double d = v->get<double>();
  if (!std::isfinite(d) || d != std::floor(d) || std::abs(d) > 2e9) fail(path + "." + key + " bir tamsayı olmalı");
  return static_cast<int>(d);
}

bool get_bool(const json& obj, const char* key, const std::string& path, bool def) {
  const json* v = find(obj, key);
  if (!v) return def;
  if (!v->is_boolean()) fail(path + "." + key + " true/false olmalı");
  return v->get<bool>();
}

std::string get_string(const json& obj, const char* key, const std::string& path, const std::string& def) {
  const json* v = find(obj, key);
  if (!v) return def;
  if (!v->is_string()) fail(path + "." + key + " bir metin olmalı");
  return v->get<std::string>();
}

// value must be one of `allowed` (case-insensitive compare); returns the canonical spelling.
std::string choice(const std::string& value, const std::vector<std::string>& allowed, const std::string& path) {
  const std::string lv = lower(value);
  for (const auto& a : allowed)
    if (lower(a) == lv) return a;
  std::string list;
  for (const auto& a : allowed) list += (list.empty() ? "" : " | ") + a;
  fail(path + " geçersiz: '" + value + "' (izin verilenler: " + list + ")");
}

std::vector<double> angles_of(const json& obj, const char* key, const std::string& path, const json& def) {
  const json* v = find(obj, key);
  try {
    return expand_angles(v ? *v : def);
  } catch (const ConfigError& e) {
    fail(path + "." + key + ": " + e.what());
  }
}

}  // namespace

std::vector<double> expand_angles(const json& spec) {
  std::vector<double> out;
  if (spec.is_object()) {
    auto num = [&](const char* k, bool required, double def) {
      auto it = spec.find(k);
      if (it == spec.end() || it->is_null()) {
        if (required) fail(std::string("açı tanımında '") + k + "' eksik");
        return def;
      }
      if (!it->is_number()) fail(std::string("açı tanımında '") + k + "' bir sayı olmalı");
      double d = it->get<double>();
      if (!std::isfinite(d)) fail(std::string("açı tanımında '") + k + "' sonlu olmalı");
      return d;
    };
    const double start = num("start", true, 0.0);
    const double stop = num("stop", false, start);
    const double step = num("step", false, 1.0);
    if (step == 0.0) {
      if (start != stop) fail("step sıfır olamaz");
      return {start};
    }
    if ((stop - start) * step < 0 && start != stop) fail("step işareti start/stop yönüyle uyumsuz");
    const double nd = std::floor((stop - start) / step + 1e-9) + 1.0;
    if (nd < 1) fail("açı aralığı boş");
    if (nd > static_cast<double>(kMaxAngles)) fail("açı sayısı çok büyük");
    const std::size_t n = static_cast<std::size_t>(nd);
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = start + step * static_cast<double>(i);
    return out;
  }
  if (spec.is_number()) {
    const double d = spec.get<double>();
    if (!std::isfinite(d)) fail("açı sonlu olmalı");
    return {d};
  }
  if (spec.is_array()) {
    if (spec.empty()) fail("açı listesi boş");
    if (spec.size() > kMaxAngles) fail("açı sayısı çok büyük");
    for (const auto& x : spec) {
      if (!x.is_number()) fail("açı listesi yalnızca sayı içermeli");
      const double d = x.get<double>();
      if (!std::isfinite(d)) fail("açı sonlu olmalı");
      out.push_back(d);
    }
    return out;
  }
  fail("geçersiz açı tanımı (sayı, liste veya {start, stop, step} beklenir)");
}

void angle_grid(const std::vector<double>& theta, const std::vector<double>& phi, std::vector<double>& theta_out,
                std::vector<double>& phi_out) {
  const std::size_t nt = theta.size(), np = phi.size();
  theta_out.resize(nt * np);
  phi_out.resize(nt * np);
  for (std::size_t ip = 0; ip < np; ++ip)
    for (std::size_t it = 0; it < nt; ++it) {
      theta_out[ip * nt + it] = theta[it];
      phi_out[ip * nt + it] = phi[ip];
    }
}

JobConfig parse_job_config(const std::string& text) {
  json root;
  try {
    root = json::parse(text);
  } catch (const json::exception& e) {
    fail(std::string("job.json okunamadı: ") + e.what());
  }
  if (!root.is_object()) fail("job.json bir nesne olmalı");

  JobConfig c;
  c.raw_json = text;
  try {
    // --- mesh
    if (const json* m = section(root, "mesh")) {
      c.mesh_file = get_string(*m, "file", "mesh", "");
      c.mesh_scale = get_number(*m, "scale", "mesh", 1.0);
    }
    if (c.mesh_file.empty()) fail("mesh.file gerekli");
    if (!(c.mesh_scale > 0.0)) fail("mesh.scale > 0 olmalı");

    c.frequency_hz = get_number(root, "frequency_hz", "", 3.0e8);
    if (!(c.frequency_hz > 0.0) || c.frequency_hz > 1.0e13) fail("frequency_hz (0, 1e13] aralığında olmalı");

    // --- formulation
    if (const json* f = section(root, "formulation")) {
      const std::string t = get_string(*f, "type", "formulation", "auto");
      c.formulation = choice(t, {"auto", "EFIE", "MFIE", "CFIE"}, "formulation.type");
      c.alpha = get_number(*f, "alpha", "formulation", 0.5);
      if (c.alpha < 0.0 || c.alpha > 1.0) fail("formulation.alpha [0,1] aralığında olmalı");
    }

    // --- method
    c.method = choice(get_string(root, "method", "", "auto"), {"auto", "mom", "mlfma"}, "method");
    if (const json* m = section(root, "mlfma")) {
      c.mlfma_digits = get_int(*m, "digits", "mlfma", 3);
      if (c.mlfma_digits < 1 || c.mlfma_digits > 8) fail("mlfma.digits [1,8] aralığında olmalı");
      c.mlfma_leaf_box_wavelengths = get_number(*m, "leaf_box_wavelengths", "mlfma", 0.25);
      if (!(c.mlfma_leaf_box_wavelengths > 0.0) || c.mlfma_leaf_box_wavelengths > 2.0)
        fail("mlfma.leaf_box_wavelengths (0,2] aralığında olmalı");
      const std::string p =
          choice(get_string(*m, "near_field_precision", "mlfma", "single"), {"single", "double"}, "mlfma.near_field_precision");
      c.mlfma_near_field_single = (p == "single");
    }

    // --- solver
    if (const json* s = section(root, "solver")) {
      c.solver = choice(get_string(*s, "type", "solver", "auto"), {"auto", "gmres", "fgmres", "bicgstab", "direct", "none"}, "solver.type");
      c.restart = get_int(*s, "restart", "solver", 50);
      c.tol = get_number(*s, "tol", "solver", 1e-3);
      c.max_iter = get_int(*s, "max_iter", "solver", 1000);
      c.preconditioner = choice(get_string(*s, "preconditioner", "solver", "auto"),
                                {"auto", "none", "block_jacobi", "ilu0", "sai"}, "solver.preconditioner");
      c.initial_guess = get_string(*s, "initial_guess", "solver", "");
      if (const json* g = find(*s, "initial_guess"); g && c.initial_guess.empty()) fail("solver.initial_guess boş olamaz");
      c.block_size = get_int(*s, "block_size", "solver", 1);
      if (c.block_size != 1 && (c.block_size < 8 || c.block_size > 64 || c.block_size % 8 != 0))
        fail("solver.block_size 1 ya da 8'in katı (en çok 64) olmalı");
      if (c.restart < 1 || c.restart > 10000) fail("solver.restart [1,10000] aralığında olmalı");
      if (!(c.tol > 0.0) || !(c.tol < 1.0)) fail("solver.tol (0,1) aralığında olmalı");
      if (c.max_iter < 1 || c.max_iter > 1000000) fail("solver.max_iter [1,1e6] aralığında olmalı");
    }

    // --- excitation
    const json default_theta = json{{"start", 0}, {"stop", 180}, {"step", 1}};
    if (const json* e = section(root, "excitation")) {
      c.mode = choice(get_string(*e, "mode", "excitation", "monostatic"), {"monostatic", "bistatic"}, "excitation.mode");
      c.inc_theta_axis_deg = angles_of(*e, "theta_deg", "excitation", default_theta);
      c.inc_phi_axis_deg = angles_of(*e, "phi_deg", "excitation", json(0.0));
      if (const json* p = find(*e, "polarizations")) {
        if (!p->is_array() || p->empty()) fail("excitation.polarizations boş olmayan bir liste olmalı");
        c.polarizations.clear();
        for (const auto& x : *p) {
          if (!x.is_string()) fail("excitation.polarizations metin listesi olmalı");
          const std::string q = choice(x.get<std::string>(), {"theta", "phi"}, "excitation.polarizations");
          if (std::find(c.polarizations.begin(), c.polarizations.end(), q) != c.polarizations.end())
            fail("excitation.polarizations tekrar içeriyor: " + q);
          c.polarizations.push_back(q);
        }
      }
    } else {
      c.inc_theta_axis_deg = expand_angles(default_theta);
      c.inc_phi_axis_deg = {0.0};
    }
    if (const json* o = section(root, "observation")) {
      c.obs_theta_axis_deg = angles_of(*o, "theta_deg", "observation", default_theta);
      c.obs_phi_axis_deg = angles_of(*o, "phi_deg", "observation", json(0.0));
    } else {
      c.obs_theta_axis_deg = expand_angles(default_theta);
      c.obs_phi_axis_deg = {0.0};
    }
    // the sizes are tested before the grids are built (each axis <= kMaxAngles: the products cannot overflow)
    if (c.inc_theta_axis_deg.size() * c.inc_phi_axis_deg.size() > kMaxExcitations) fail("uyarım sayısı çok büyük");
    if (c.bistatic() && c.obs_theta_axis_deg.size() * c.obs_phi_axis_deg.size() > kMaxObservations)
      fail("bistatik gözlem x uyarım sayısı çok büyük");
    angle_grid(c.inc_theta_axis_deg, c.inc_phi_axis_deg, c.inc_theta_deg, c.inc_phi_deg);
    if (c.bistatic())
      angle_grid(c.obs_theta_axis_deg, c.obs_phi_axis_deg, c.obs_theta_deg, c.obs_phi_deg);

    // --- outputs
    if (const json* o = section(root, "outputs")) {
      c.save_currents = choice(get_string(*o, "save_currents", "outputs", "first"), {"none", "first", "all"}, "outputs.save_currents");
      c.save_rwg = get_bool(*o, "save_rwg", "outputs", false);
      c.save_rhs = get_bool(*o, "save_rhs", "outputs", false);
      c.apply_operator = get_string(*o, "apply_operator", "outputs", "");
      if (const json* a = find(*o, "apply_operator"); a && c.apply_operator.empty()) fail("outputs.apply_operator boş olamaz");
      if (const json* sc = find(*o, "save_coefficients")) {
        if (sc->is_boolean()) {
          c.coeff_all = sc->get<bool>();
        } else if (sc->is_object()) {
          const json* ev = find(*sc, "every");
          if (!ev || !ev->is_number()) fail("outputs.save_coefficients.every bir tamsayı olmalı");
          const double d = ev->get<double>();
          if (!std::isfinite(d) || d != std::floor(d) || d < 1 || d > 1e9) fail("outputs.save_coefficients.every >= 1 tamsayı olmalı");
          c.coeff_every = static_cast<std::size_t>(d);
          if (c.coeff_every == 1) {
            c.coeff_all = true;
            c.coeff_every = 0;
          }
        } else if (sc->is_array()) {
          const std::size_t ne = c.n_excitations();
          for (const auto& x : *sc) {
            if (!x.is_number()) fail("outputs.save_coefficients listesi tamsayı içermeli");
            const double d = x.get<double>();
            if (!std::isfinite(d) || d != std::floor(d) || d < 0 || d >= static_cast<double>(ne))
              fail("outputs.save_coefficients: uyarım indeksi aralık dışı (0.." + std::to_string(ne) + ")");
            c.coeff_list.push_back(static_cast<std::size_t>(d));
          }
          std::sort(c.coeff_list.begin(), c.coeff_list.end());
          c.coeff_list.erase(std::unique(c.coeff_list.begin(), c.coeff_list.end()), c.coeff_list.end());
        } else {
          fail("outputs.save_coefficients false/true, {\"every\": k} veya indeks listesi olmalı");
        }
        c.save_coefficients = !c.coefficient_excitations().empty();
      }
    }

    if (c.n_excitations() > kMaxExcitations) fail("uyarım sayısı çok büyük");
    if (c.bistatic() && c.n_obs() * c.n_excitations() > kMaxObservations) fail("bistatik gözlem x uyarım sayısı çok büyük");
  } catch (const json::exception& e) {
    fail(std::string("job.json geçersiz: ") + e.what());
  }
  return c;
}

JobConfig load_job_config(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("job.json açılamadı: " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return parse_job_config(ss.str());
}

}  // namespace rka::io

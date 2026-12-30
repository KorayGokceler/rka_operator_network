#include <gtest/gtest.h>
#include <hdf5.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>

#include "rka/io/events.hpp"
#include "rka/io/job.hpp"
#include "rka/io/result_writer.hpp"

using namespace rka::io;
using json = nlohmann::json;

// ---------------------------------------------------------------------------------------------
// angle specs
TEST(Angles, NumberListRange) {
  EXPECT_EQ(expand_angles(json(30.0)), std::vector<double>{30.0});
  EXPECT_EQ(expand_angles(json(30)), std::vector<double>{30.0});
  EXPECT_EQ(expand_angles(json::parse("[0, 45, 90.5]")), (std::vector<double>{0, 45, 90.5}));
  auto r = expand_angles(json::parse(R"({"start":0,"stop":180,"step":1})"));
  ASSERT_EQ(r.size(), 181u);
  EXPECT_DOUBLE_EQ(r.front(), 0.0);
  EXPECT_DOUBLE_EQ(r.back(), 180.0);
  EXPECT_EQ(expand_angles(json::parse(R"({"start":0,"stop":180,"step":5})")).size(), 37u);
}

TEST(Angles, FloatingPointTolerantAndInclusive) {
  // 0.1 steps: 0, 0.1, ..., 1.0 must contain the stop value (11 entries) although 1/0.1 = 9.999..
  auto r = expand_angles(json::parse(R"({"start":0,"stop":1,"step":0.1})"));
  ASSERT_EQ(r.size(), 11u);
  EXPECT_NEAR(r.back(), 1.0, 1e-12);
  auto r2 = expand_angles(json::parse(R"({"start":0.2,"stop":0.8,"step":0.2})"));
  EXPECT_EQ(r2.size(), 4u);
  // stop not on the grid: stays inside
  auto r3 = expand_angles(json::parse(R"({"start":0,"stop":10,"step":3})"));
  EXPECT_EQ(r3, (std::vector<double>{0, 3, 6, 9}));
  // negative step
  auto r4 = expand_angles(json::parse(R"({"start":180,"stop":0,"step":-45})"));
  EXPECT_EQ(r4, (std::vector<double>{180, 135, 90, 45, 0}));
  // defaults: stop = start, step = 1
  EXPECT_EQ(expand_angles(json::parse(R"({"start":7})")), std::vector<double>{7.0});
  EXPECT_EQ(expand_angles(json::parse(R"({"start":5,"stop":5,"step":0})")), std::vector<double>{5.0});
}

TEST(Angles, Errors) {
  EXPECT_THROW(expand_angles(json::parse("[]")), ConfigError);
  EXPECT_THROW(expand_angles(json::parse(R"("abc")")), ConfigError);
  EXPECT_THROW(expand_angles(json::parse(R"({"stop":3})")), ConfigError);
  EXPECT_THROW(expand_angles(json::parse(R"({"start":0,"stop":10,"step":0})")), ConfigError);
  EXPECT_THROW(expand_angles(json::parse(R"({"start":0,"stop":10,"step":-1})")), ConfigError);
  EXPECT_THROW(expand_angles(json::parse(R"({"start":0,"stop":1e9,"step":1})")), ConfigError);
  EXPECT_THROW(expand_angles(json::parse(R"([1,"x"])")), ConfigError);
}

TEST(Angles, GridOrdering) {
  std::vector<double> th{0, 10, 20}, ph{0, 90}, to, po;
  angle_grid(th, ph, to, po);
  ASSERT_EQ(to.size(), 6u);
  // i_angle = i_phi * n_theta + i_theta
  EXPECT_EQ(to, (std::vector<double>{0, 10, 20, 0, 10, 20}));
  EXPECT_EQ(po, (std::vector<double>{0, 0, 0, 90, 90, 90}));
}

// ---------------------------------------------------------------------------------------------
// job config
TEST(Job, Defaults) {
  auto c = parse_job_config(R"({"mesh":{"file":"/tmp/a.msh"}})");
  EXPECT_EQ(c.mesh_file, "/tmp/a.msh");
  EXPECT_DOUBLE_EQ(c.mesh_scale, 1.0);
  EXPECT_DOUBLE_EQ(c.frequency_hz, 3.0e8);
  EXPECT_EQ(c.formulation, "auto");
  EXPECT_DOUBLE_EQ(c.alpha, 0.5);
  EXPECT_EQ(c.method, "auto");
  EXPECT_EQ(c.mlfma_digits, 3);
  EXPECT_DOUBLE_EQ(c.mlfma_leaf_box_wavelengths, 0.25);
  EXPECT_TRUE(c.mlfma_near_field_single);
  EXPECT_EQ(c.solver, "auto");
  EXPECT_EQ(c.restart, 50);
  EXPECT_DOUBLE_EQ(c.tol, 1e-3);
  EXPECT_EQ(c.max_iter, 1000);
  EXPECT_EQ(c.preconditioner, "auto");
  EXPECT_EQ(c.mode, "monostatic");
  EXPECT_EQ(c.n_angles(), 181u);
  EXPECT_EQ(c.polarizations, (std::vector<std::string>{"theta", "phi"}));
  EXPECT_EQ(c.n_excitations(), 362u);
  EXPECT_EQ(c.save_currents, "first");
  EXPECT_FALSE(c.save_coefficients);
  EXPECT_EQ(c.n_saved_currents(), 1u);
  EXPECT_EQ(c.n_obs(), 0u);  // monostatic: no observation grid
}

TEST(Job, FullConfigAndOrdering) {
  const char* txt = R"({
    "mesh": {"file": "/x/g.msh", "scale": 0.001},
    "frequency_hz": 1e9,
    "formulation": {"type": "cfie", "alpha": 0.3},
    "method": "MLFMA",
    "mlfma": {"digits": 4, "leaf_box_wavelengths": 0.3, "near_field_precision": "double"},
    "solver": {"type": "BiCGStab", "restart": 30, "tol": 1e-4, "max_iter": 200, "preconditioner": "sai"},
    "excitation": {"mode": "bistatic", "theta_deg": [10, 20], "phi_deg": {"start": 0, "stop": 90, "step": 90},
                   "polarizations": ["phi", "theta"]},
    "observation": {"theta_deg": {"start": 0, "stop": 180, "step": 90}, "phi_deg": [0, 45]},
    "outputs": {"save_currents": "all", "save_coefficients": true}
  })";
  auto c = parse_job_config(txt);
  EXPECT_DOUBLE_EQ(c.mesh_scale, 1e-3);
  EXPECT_EQ(c.formulation, "CFIE");
  EXPECT_DOUBLE_EQ(c.alpha, 0.3);
  EXPECT_EQ(c.method, "mlfma");
  EXPECT_EQ(c.mlfma_digits, 4);
  EXPECT_FALSE(c.mlfma_near_field_single);
  EXPECT_EQ(c.solver, "bicgstab");
  EXPECT_EQ(c.preconditioner, "sai");
  EXPECT_EQ(c.restart, 30);
  EXPECT_TRUE(c.bistatic());
  ASSERT_EQ(c.n_angles(), 4u);
  EXPECT_EQ(c.inc_theta_deg, (std::vector<double>{10, 20, 10, 20}));
  EXPECT_EQ(c.inc_phi_deg, (std::vector<double>{0, 0, 90, 90}));
  EXPECT_EQ(c.polarizations, (std::vector<std::string>{"phi", "theta"}));
  EXPECT_EQ(c.n_excitations(), 8u);
  EXPECT_EQ(JobConfig::excitation_index(2, 1, 2), 5u);
  ASSERT_EQ(c.n_obs(), 6u);
  EXPECT_EQ(c.obs_theta_deg, (std::vector<double>{0, 90, 180, 0, 90, 180}));
  EXPECT_EQ(c.obs_phi_deg, (std::vector<double>{0, 0, 0, 45, 45, 45}));
  EXPECT_EQ(c.n_saved_currents(), 8u);
  EXPECT_TRUE(c.save_coefficients);
  EXPECT_EQ(c.raw_json, txt);
}

TEST(Job, SaveCoefficientsVariants) {
  auto parse = [](const std::string& outputs, const std::string& extra = "") {
    return parse_job_config(R"({"mesh":{"file":"a"},"excitation":{"theta_deg":{"start":0,"stop":9,"step":1},"polarizations":["theta","phi"]},)" +
                            extra + R"("outputs":)" + outputs + "}");
  };
  auto c = parse(R"({})");
  EXPECT_FALSE(c.save_coefficients);
  EXPECT_FALSE(c.save_rwg);
  EXPECT_TRUE(c.coefficient_excitations().empty());
  c = parse(R"({"save_coefficients": false})");
  EXPECT_FALSE(c.save_coefficients);
  c = parse(R"({"save_coefficients": true, "save_rwg": true})");
  EXPECT_TRUE(c.save_coefficients);
  EXPECT_TRUE(c.save_rwg);
  EXPECT_EQ(c.coefficient_excitations().size(), 20u);
  c = parse(R"({"save_coefficients": {"every": 4}})");
  EXPECT_TRUE(c.save_coefficients);
  EXPECT_EQ(c.coefficient_excitations(), (std::vector<std::int32_t>{0, 4, 8, 12, 16}));
  c = parse(R"({"save_coefficients": {"every": 1}})");
  EXPECT_EQ(c.coefficient_excitations().size(), 20u);
  c = parse(R"({"save_coefficients": [7, 3, 3, 19]})");
  EXPECT_EQ(c.coefficient_excitations(), (std::vector<std::int32_t>{3, 7, 19}));
  c = parse(R"({"save_coefficients": []})");
  EXPECT_FALSE(c.save_coefficients);
  for (const char* bad : {R"({"save_coefficients": [20]})", R"({"save_coefficients": [-1]})", R"({"save_coefficients": {"every": 0}})",
                          R"({"save_coefficients": {"step": 2}})", R"({"save_coefficients": "all"})", R"({"save_coefficients": [1.5]})",
                          R"({"save_rwg": 1})"})
    EXPECT_THROW(parse(bad), ConfigError) << bad;
  // initial guess
  c = parse(R"({})", R"("solver":{"type":"gmres","initial_guess":"/x/g.h5"},)");
  EXPECT_EQ(c.initial_guess, "/x/g.h5");
  EXPECT_TRUE(parse(R"({})").initial_guess.empty());
  EXPECT_THROW(parse(R"({})", R"("solver":{"initial_guess":""},)"), ConfigError);
  EXPECT_THROW(parse(R"({})", R"("solver":{"initial_guess":3},)"), ConfigError);
  // operator outputs (projection / hybrid workflows) and the no-solve mode
  c = parse(R"({"save_rhs": true, "apply_operator": "/x/v.h5"})", R"("solver":{"type":"none"},)");
  EXPECT_TRUE(c.save_rhs);
  EXPECT_EQ(c.apply_operator, "/x/v.h5");
  EXPECT_EQ(c.solver, "none");
  EXPECT_FALSE(parse(R"({})").save_rhs);
  EXPECT_TRUE(parse(R"({})").apply_operator.empty());
  EXPECT_THROW(parse(R"({"apply_operator": ""})"), ConfigError);
  EXPECT_THROW(parse(R"({"save_rhs": 1})"), ConfigError);
}

TEST(Job, Validation) {
  auto bad = [](const std::string& body) {
    EXPECT_THROW(parse_job_config(body), ConfigError) << body;
  };
  bad("not json");
  bad("[]");
  bad(R"({})");                                                    // mesh.file missing
  bad(R"({"mesh":{"file":""}})");
  bad(R"({"mesh":{"file":"a"},"frequency_hz":-1})");
  bad(R"({"mesh":{"file":"a"},"frequency_hz":"x"})");
  bad(R"({"mesh":{"file":"a","scale":0}})");
  bad(R"({"mesh":{"file":"a"},"formulation":{"type":"XFIE"}})");
  bad(R"({"mesh":{"file":"a"},"formulation":{"alpha":1.5}})");
  bad(R"({"mesh":{"file":"a"},"method":"fmm"})");
  bad(R"({"mesh":{"file":"a"},"solver":{"type":"cg"}})");
  bad(R"({"mesh":{"file":"a"},"solver":{"tol":0}})");
  bad(R"({"mesh":{"file":"a"},"solver":{"tol":1.5}})");
  bad(R"({"mesh":{"file":"a"},"solver":{"max_iter":0}})");
  bad(R"({"mesh":{"file":"a"},"solver":{"restart":2.5}})");
  bad(R"({"mesh":{"file":"a"},"solver":{"preconditioner":"amg"}})");
  bad(R"({"mesh":{"file":"a"},"excitation":{"mode":"multistatic"}})");
  bad(R"({"mesh":{"file":"a"},"excitation":{"polarizations":[]}})");
  bad(R"({"mesh":{"file":"a"},"excitation":{"polarizations":["rhcp"]}})");
  bad(R"({"mesh":{"file":"a"},"excitation":{"polarizations":["theta","theta"]}})");
  bad(R"({"mesh":{"file":"a"},"excitation":{"theta_deg":[]}})");
  bad(R"({"mesh":{"file":"a"},"outputs":{"save_currents":"some"}})");
  bad(R"({"mesh":{"file":"a"},"mlfma":{"digits":0}})");
  bad(R"({"mesh":{"file":"a"},"mlfma":{"near_field_precision":"half"}})");
  bad(R"({"mesh":{"file":"a"},"mesh2":1,"outputs":3})");
  EXPECT_NO_THROW(parse_job_config(R"({"mesh":{"file":"a"},"unknown_key":1})"));  // unknown keys are ignored
}

TEST(Job, ErrorMessageNamesTheField) {
  try {
    parse_job_config(R"({"mesh":{"file":"a"},"solver":{"tol":2}})");
    FAIL();
  } catch (const ConfigError& e) {
    EXPECT_NE(std::string(e.what()).find("solver.tol"), std::string::npos);
  }
}

// ---------------------------------------------------------------------------------------------
// events
namespace {
std::vector<json> read_lines(std::FILE* f) {
  std::fflush(f);
  std::rewind(f);
  std::vector<json> out;
  char buf[4096];
  while (std::fgets(buf, sizeof buf, f)) out.push_back(json::parse(buf));  // each line must be valid JSON
  return out;
}
}  // namespace

TEST(Events, LinesAreCompactJson) {
  std::FILE* f = std::tmpfile();
  EventEmitter em(f);
  em.emit({{"event", "start"}, {"version", "0.1.0"}, {"threads", 4}});
  em.error("kötü\n\"hata\"");  // newline/quotes must stay on one line
  auto ev = read_lines(f);
  ASSERT_EQ(ev.size(), 2u);
  EXPECT_EQ(ev[0]["event"], "start");
  EXPECT_EQ(ev[1]["message"], "kötü\n\"hata\"");
  std::rewind(f);
  char buf[256];
  ASSERT_TRUE(std::fgets(buf, sizeof buf, f));
  EXPECT_EQ(std::string(buf), "{\"event\":\"start\",\"version\":\"0.1.0\",\"threads\":4}\n");
  std::fclose(f);
}

TEST(Events, Throttle) {
  std::FILE* f = std::tmpfile();
  EventEmitter em(f, 0.05);
  int written = 0;
  for (int i = 0; i < 1000; ++i) written += em.emit_throttled("it", {{"event", "iteration"}, {"i", i}}) ? 1 : 0;
  EXPECT_EQ(written, 1);  // all within 50 ms: only the first
  EXPECT_TRUE(em.emit_throttled("it", {{"event", "iteration"}, {"i", -1}}, true));  // force
  EXPECT_TRUE(em.emit_throttled("other", {{"event", "iteration"}}));                // other key
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_TRUE(em.emit_throttled("it", {{"event", "iteration"}, {"i", 5}}));
  std::fclose(f);
}

TEST(Events, ThreadSafeLines) {
  std::FILE* f = std::tmpfile();
  EventEmitter em(f);
  std::vector<std::thread> th;
  for (int t = 0; t < 4; ++t)
    th.emplace_back([&, t] {
      for (int i = 0; i < 500; ++i) em.iteration(t, 4, i, 1e-3);
    });
  for (auto& x : th) x.join();
  em.iteration(0, 4, 1, 0.5);
  auto ev = read_lines(f);  // would throw on interleaved lines
  EXPECT_GE(ev.size(), 1u);
  std::fclose(f);
}

TEST(Events, ProgressClamp) {
  std::FILE* f = std::tmpfile();
  EventEmitter em(f, 10.0);
  em.progress("fill", 0.0);
  em.progress("fill", 0.5);          // throttled
  em.progress("fill", 1.5, false);   // fraction >= 1 always written, clamped
  em.progress("fill", 0.7, true, "near_field");
  auto ev = read_lines(f);
  ASSERT_EQ(ev.size(), 3u);
  EXPECT_DOUBLE_EQ(ev[1]["fraction"], 1.0);
  EXPECT_EQ(ev[2]["detail"], "near_field");
  std::fclose(f);
}

// ---------------------------------------------------------------------------------------------
// HDF5 writer round trip with the C API
namespace {

struct TmpFile {
  std::string path;
  explicit TmpFile(const std::string& name) : path((std::filesystem::temp_directory_path() / name).string()) { std::remove(path.c_str()); }
  ~TmpFile() { std::remove(path.c_str()); }
};

std::string read_str_attr(hid_t loc, const char* name) {
  hid_t a = H5Aopen(loc, name, H5P_DEFAULT);
  EXPECT_GE(a, 0) << name;
  hid_t t = H5Aget_type(a);
  EXPECT_EQ(H5Tget_class(t), H5T_STRING);
  EXPECT_GT(H5Tis_variable_str(t), 0);
  EXPECT_EQ(H5Tget_cset(t), H5T_CSET_UTF8);
  char* p = nullptr;
  H5Aread(a, t, &p);
  std::string s = p ? p : "";
  hid_t sp = H5Aget_space(a);
  H5Dvlen_reclaim(t, sp, H5P_DEFAULT, &p);
  H5Sclose(sp);
  H5Tclose(t);
  H5Aclose(a);
  return s;
}
double read_f64_attr(hid_t loc, const char* name) {
  hid_t a = H5Aopen(loc, name, H5P_DEFAULT);
  EXPECT_GE(a, 0) << name;
  hid_t t = H5Aget_type(a);
  EXPECT_EQ(H5Tget_class(t), H5T_FLOAT);
  EXPECT_EQ(H5Tget_size(t), 8u);
  H5Tclose(t);
  double v = 0;
  H5Aread(a, H5T_NATIVE_DOUBLE, &v);
  H5Aclose(a);
  return v;
}
long long read_i64_attr(hid_t loc, const char* name) {
  hid_t a = H5Aopen(loc, name, H5P_DEFAULT);
  EXPECT_GE(a, 0) << name;
  hid_t t = H5Aget_type(a);
  EXPECT_EQ(H5Tget_class(t), H5T_INTEGER);
  EXPECT_EQ(H5Tget_size(t), 8u);
  H5Tclose(t);
  long long v = 0;
  H5Aread(a, H5T_NATIVE_LLONG, &v);
  H5Aclose(a);
  return v;
}
std::vector<hsize_t> dims_of(hid_t f, const char* path, H5T_class_t cls, size_t bytes) {
  hid_t d = H5Dopen2(f, path, H5P_DEFAULT);
  EXPECT_GE(d, 0) << path;
  hid_t t = H5Dget_type(d);
  EXPECT_EQ(H5Tget_class(t), cls) << path;
  if (bytes) {
    EXPECT_EQ(H5Tget_size(t), bytes) << path;
  }
  H5Tclose(t);
  hid_t s = H5Dget_space(d);
  std::vector<hsize_t> dims(H5Sget_simple_extent_ndims(s));
  H5Sget_simple_extent_dims(s, dims.data(), nullptr);
  H5Sclose(s);
  H5Dclose(d);
  return dims;
}
template <class T>
std::vector<T> read_ds(hid_t f, const char* path, hid_t mem) {
  hid_t d = H5Dopen2(f, path, H5P_DEFAULT);
  hid_t s = H5Dget_space(d);
  const hssize_t n = H5Sget_simple_extent_npoints(s);
  std::vector<T> v(static_cast<size_t>(n));
  H5Dread(d, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
  H5Sclose(s);
  H5Dclose(d);
  return v;
}

}  // namespace

TEST(ResultWriter, MonostaticRoundTrip) {
  TmpFile tf("rka_io_test_mono.h5");
  const std::vector<double> verts{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  const std::vector<std::int32_t> tris{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};
  const std::vector<double> th{0, 90}, ph{0, 0};
  const std::size_t Na = 2, Np = 2, Nt = 4, N = 6;
  {
    ResultWriter w(tf.path);
    ResultHeader h;
    h.solver_version = "9.9.9";
    h.frequency_hz = 3e8;
    h.wavelength_m = 0.999;
    h.alpha = 0.4;
    h.n_unknowns = N;
    h.method = "mom";
    h.formulation = "CFIE";
    h.mode = "monostatic";
    h.config_json = "{\"a\": \"ü\"}";
    h.vertices = verts;
    h.triangles = tris;
    h.theta_deg = th;
    h.phi_deg = ph;
    h.polarizations = {"theta", "phi"};
    w.write_header(h);
    w.begin_currents({0, 3}, Nt, N);
    std::vector<std::complex<double>> J(Nt * 3), c(N);
    for (size_t i = 0; i < J.size(); ++i) J[i] = {double(i), -double(i)};
    for (size_t i = 0; i < N; ++i) c[i] = {1.0 * i, 0.5};
    w.write_current(0, J.data(), c.data());
    for (auto& x : J) x *= 2.0;
    w.write_current(1, J.data(), c.data());
    std::vector<double> sig(Na * Np * 2), re(sig.size()), im(sig.size());
    for (size_t i = 0; i < sig.size(); ++i) { sig[i] = 0.1 * i; re[i] = i; im[i] = -double(i); }
    w.write_rcs(sig, re, im, {Na, Np, 2});
    w.write_convergence({{1e-1, 1e-2, 1e-3}, {0.5}, {}, {1e-4, 1e-5}}, {3, 1, 0, 2});
    w.write_timings(1.5, 2.5, 123456789012LL);
    w.close();
    w.close();  // idempotent
  }
  hid_t f = H5Fopen(tf.path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  ASSERT_GE(f, 0);
  EXPECT_EQ(read_str_attr(f, "format"), "rka-result");
  EXPECT_EQ(read_i64_attr(f, "format_version"), 1);
  EXPECT_EQ(read_str_attr(f, "solver_version"), "9.9.9");
  hid_t m = H5Gopen2(f, "meta", H5P_DEFAULT);
  EXPECT_DOUBLE_EQ(read_f64_attr(m, "frequency_hz"), 3e8);
  EXPECT_DOUBLE_EQ(read_f64_attr(m, "wavelength_m"), 0.999);
  EXPECT_EQ(read_i64_attr(m, "n_unknowns"), 6);
  EXPECT_EQ(read_str_attr(m, "method"), "mom");
  EXPECT_EQ(read_str_attr(m, "formulation"), "CFIE");
  EXPECT_DOUBLE_EQ(read_f64_attr(m, "alpha"), 0.4);
  EXPECT_DOUBLE_EQ(read_f64_attr(m, "solve_seconds"), 1.5);
  EXPECT_DOUBLE_EQ(read_f64_attr(m, "total_seconds"), 2.5);
  EXPECT_EQ(read_i64_attr(m, "peak_memory_bytes"), 123456789012LL);
  EXPECT_EQ(read_str_attr(m, "mode"), "monostatic");
  EXPECT_EQ(read_str_attr(m, "config_json"), "{\"a\": \"ü\"}");
  H5Gclose(m);

  EXPECT_EQ(dims_of(f, "mesh/vertices", H5T_FLOAT, 8), (std::vector<hsize_t>{4, 3}));
  EXPECT_EQ(dims_of(f, "mesh/triangles", H5T_INTEGER, 4), (std::vector<hsize_t>{4, 3}));
  EXPECT_EQ(read_ds<std::int32_t>(f, "mesh/triangles", H5T_NATIVE_INT32), tris);
  EXPECT_EQ(read_ds<double>(f, "mesh/vertices", H5T_NATIVE_DOUBLE), verts);
  EXPECT_EQ(dims_of(f, "excitations/theta_deg", H5T_FLOAT, 8), (std::vector<hsize_t>{2}));
  EXPECT_EQ(read_ds<double>(f, "excitations/theta_deg", H5T_NATIVE_DOUBLE), th);
  {
    hid_t d = H5Dopen2(f, "excitations/polarizations", H5P_DEFAULT);
    hid_t t = H5Dget_type(d);
    EXPECT_EQ(H5Tget_class(t), H5T_STRING);
    EXPECT_GT(H5Tis_variable_str(t), 0);
    char* p[2] = {nullptr, nullptr};
    H5Dread(d, t, H5S_ALL, H5S_ALL, H5P_DEFAULT, p);
    EXPECT_STREQ(p[0], "theta");
    EXPECT_STREQ(p[1], "phi");
    hid_t s = H5Dget_space(d);
    H5Dvlen_reclaim(t, s, H5P_DEFAULT, p);
    H5Sclose(s);
    H5Tclose(t);
    H5Dclose(d);
  }
  EXPECT_EQ(dims_of(f, "rcs/sigma_m2", H5T_FLOAT, 8), (std::vector<hsize_t>{2, 2, 2}));
  EXPECT_EQ(dims_of(f, "rcs/far_field_re", H5T_FLOAT, 8), (std::vector<hsize_t>{2, 2, 2}));
  EXPECT_EQ(dims_of(f, "rcs/far_field_im", H5T_FLOAT, 8), (std::vector<hsize_t>{2, 2, 2}));
  EXPECT_LT(H5Lexists(f, "rcs/obs_theta_deg", H5P_DEFAULT), 1);
  auto sig = read_ds<double>(f, "rcs/sigma_m2", H5T_NATIVE_DOUBLE);
  EXPECT_DOUBLE_EQ(sig[5], 0.5);

  EXPECT_EQ(dims_of(f, "convergence/residuals", H5T_FLOAT, 8), (std::vector<hsize_t>{6}));
  EXPECT_EQ(read_ds<long long>(f, "convergence/offsets", H5T_NATIVE_LLONG), (std::vector<long long>{0, 3, 4, 4, 6}));
  EXPECT_EQ(dims_of(f, "convergence/offsets", H5T_INTEGER, 8), (std::vector<hsize_t>{5}));
  EXPECT_EQ(read_ds<std::int32_t>(f, "convergence/iterations", H5T_NATIVE_INT32), (std::vector<std::int32_t>{3, 1, 0, 2}));

  EXPECT_EQ(read_ds<std::int32_t>(f, "currents/excitation_index", H5T_NATIVE_INT32), (std::vector<std::int32_t>{0, 3}));
  EXPECT_EQ(dims_of(f, "currents/triangle_J_re", H5T_FLOAT, 8), (std::vector<hsize_t>{2, 4, 3}));
  EXPECT_EQ(dims_of(f, "currents/coefficients_im", H5T_FLOAT, 8), (std::vector<hsize_t>{2, 6}));
  auto jre = read_ds<double>(f, "currents/triangle_J_re", H5T_NATIVE_DOUBLE);
  auto jim = read_ds<double>(f, "currents/triangle_J_im", H5T_NATIVE_DOUBLE);
  EXPECT_DOUBLE_EQ(jre[7], 7.0);
  EXPECT_DOUBLE_EQ(jim[7], -7.0);
  EXPECT_DOUBLE_EQ(jre[12 + 7], 14.0);  // slot 1 was written with 2x
  auto cre = read_ds<double>(f, "currents/coefficients_re", H5T_NATIVE_DOUBLE);
  EXPECT_DOUBLE_EQ(cre[6 + 3], 3.0);
  H5Fclose(f);
}

TEST(ResultWriter, IndependentCoefficientsAndRwg) {
  TmpFile tf("rka_io_test_coef.h5");
  const std::vector<double> verts{0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};
  const std::vector<std::int32_t> tris{0, 1, 2, 1, 3, 2};
  const std::vector<double> th{0, 10, 20}, ph{0, 0, 0}, sg(3 * 1 * 2, 1.0);
  {
    ResultWriter w(tf.path);
    ResultHeader h;
    h.method = "mom";
    h.formulation = "EFIE";
    h.mode = "monostatic";
    h.vertices = verts;
    h.triangles = tris;
    h.theta_deg = th;
    h.phi_deg = ph;
    h.polarizations = {"theta"};
    w.write_header(h);
    const std::vector<std::int32_t> a{0}, b{1}, c{2}, d{0}, e{3};
    w.write_rwg(a, b, c, d, e, a);
    w.begin_currents({0}, 2, 0);
    const std::vector<std::complex<double>> J(6, {1.0, 0.0});
    w.write_current(0, J.data(), nullptr);  // coefficient subset has the same size as the J slots: must still work
    w.begin_coefficients({1}, 1);
    const std::complex<double> cf(5.0, -5.0);
    w.write_coefficients(0, &cf);
    EXPECT_THROW(w.write_coefficients(1, &cf), ResultError);
    w.write_rcs(sg, sg, sg, {3, 1, 2});
    w.close();
  }
  hid_t f = H5Fopen(tf.path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  ASSERT_GE(f, 0);
  EXPECT_EQ(read_ds<std::int32_t>(f, "currents/excitation_index", H5T_NATIVE_INT32), (std::vector<std::int32_t>{0}));
  EXPECT_EQ(read_ds<std::int32_t>(f, "currents/coefficient_excitation_index", H5T_NATIVE_INT32), (std::vector<std::int32_t>{1}));
  EXPECT_EQ(dims_of(f, "currents/coefficients_re", H5T_FLOAT, 8), (std::vector<hsize_t>{1, 1}));
  EXPECT_DOUBLE_EQ(read_ds<double>(f, "currents/coefficients_im", H5T_NATIVE_DOUBLE)[0], -5.0);
  EXPECT_EQ(read_ds<std::int32_t>(f, "mesh/rwg/vert_plus", H5T_NATIVE_INT32), (std::vector<std::int32_t>{3}));
  EXPECT_EQ(dims_of(f, "mesh/rwg/tri_minus", H5T_INTEGER, 4), (std::vector<hsize_t>{1}));
  H5Fclose(f);
}

TEST(ResultWriter, BistaticAndNoCurrents) {
  TmpFile tf("rka_io_test_bi.h5");
  const std::vector<double> verts{0, 0, 0, 1, 0, 0, 0, 1, 0};
  const std::vector<std::int32_t> tris{0, 1, 2};
  const std::vector<double> th{0}, ph{0}, oth{0, 90, 180}, oph{0, 0, 0};
  {
    ResultWriter w(tf.path);
    ResultHeader h;
    h.method = "mlfma";
    h.formulation = "EFIE";
    h.mode = "bistatic";
    h.vertices = verts;
    h.triangles = tris;
    h.theta_deg = th;
    h.phi_deg = ph;
    h.polarizations = {"theta"};
    w.write_header(h);
    std::vector<double> sig(1 * 1 * 3 * 2, 1.0), z(sig.size(), 0.0);
    w.write_rcs(sig, z, z, {1, 1, 3, 2}, oth, oph);
    w.write_convergence({{0.1}}, {1});
    w.write_timings(0, 0, 0);
  }  // destructor closes
  hid_t f = H5Fopen(tf.path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  ASSERT_GE(f, 0);
  EXPECT_EQ(dims_of(f, "rcs/sigma_m2", H5T_FLOAT, 8), (std::vector<hsize_t>{1, 1, 3, 2}));
  EXPECT_EQ(read_ds<double>(f, "rcs/obs_theta_deg", H5T_NATIVE_DOUBLE), oth);
  EXPECT_EQ(read_ds<double>(f, "rcs/obs_phi_deg", H5T_NATIVE_DOUBLE), oph);
  EXPECT_LT(H5Lexists(f, "currents", H5P_DEFAULT), 1);  // group absent
  H5Fclose(f);
}

TEST(ResultWriter, RejectsBadInput) {
  TmpFile tf("rka_io_test_bad.h5");
  ResultWriter w(tf.path);
  ResultHeader h;
  h.mode = "sideways";
  EXPECT_THROW(w.write_header(h), ResultError);
  EXPECT_THROW(ResultWriter("/nonexistent_dir_xyz/a.h5"), ResultError);
}

#include "rka/geometry/io.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace rka::geometry {

namespace {

struct CloseFile {
  void operator()(std::FILE* f) const { (void)std::fclose(f); }  // files being read: nothing is lost on error
};
using File = std::unique_ptr<std::FILE, CloseFile>;

std::string slurp(const std::string& path) {
  File f(std::fopen(path.c_str(), "rb"));
  if (!f) throw std::runtime_error("cannot open mesh file: " + path);
  long sz = -1;
  if (std::fseek(f.get(), 0, SEEK_END) == 0) sz = std::ftell(f.get());
  if (sz < 0 || std::fseek(f.get(), 0, SEEK_SET) != 0) throw std::runtime_error("cannot read mesh file: " + path);
  std::string s(static_cast<std::size_t>(sz), '\0');
  const std::size_t rd = s.empty() ? 0 : std::fread(s.data(), 1, s.size(), f.get());
  if (rd != s.size()) throw std::runtime_error("short read on mesh file: " + path);
  return s;
}

// Minimal text cursor with fast number parsing.
struct Cursor {
  const char* p;
  const char* end;
  Cursor(const std::string& s) : p(s.data()), end(s.data() + s.size()) {}
  bool eof() const { return p >= end; }
  void skip_ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
  void skip_blanks() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p; }
  void skip_line() {
    const void* nl = p < end ? std::memchr(p, '\n', static_cast<std::size_t>(end - p)) : nullptr;
    p = nl ? static_cast<const char*>(nl) + 1 : end;
  }
  std::string_view word() {
    skip_ws();
    const char* s = p;
    while (p < end && !(*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    return {s, static_cast<std::size_t>(p - s)};
  }
  bool real(double& v) {
    skip_ws();
    if (p >= end) return false;
    const char* q = p;
    if (*q == '+') ++q;  // from_chars does not accept leading '+'
    auto r = std::from_chars(q, end, v);
    if (r.ec != std::errc()) return false;
    p = r.ptr;
    return true;
  }
  bool integer(std::int64_t& v) {
    skip_ws();
    if (p >= end) return false;
    auto r = std::from_chars(p, end, v);
    if (r.ec != std::errc()) return false;
    p = r.ptr;
    return true;
  }
  // Same-line variants (do not cross newlines).
  bool integer_inline(std::int64_t& v) {
    skip_blanks();
    if (p >= end || *p == '\n') return false;
    auto r = std::from_chars(p, end, v);
    if (r.ec != std::errc()) return false;
    p = r.ptr;
    return true;
  }
};

[[noreturn]] void fail(const std::string& what, const std::string& path) {
  throw std::runtime_error(what + " [" + path + "]");
}

std::int64_t need_int(Cursor& c, const char* what, const std::string& path) {
  std::int64_t v = 0;
  if (!c.integer(v)) fail(std::string("parse error (integer ") + what + ")", path);
  return v;
}
double need_real(Cursor& c, const char* what, const std::string& path) {
  double v = 0.0;
  if (!c.real(v)) fail(std::string("parse error (real ") + what + ")", path);
  if (!std::isfinite(v)) fail(std::string("non-finite number (") + what + ")", path);
  return v;
}

constexpr std::size_t kMaxIndex = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());

// A count of records read from the file: nothing is allocated for more records than the rest of the file can hold
// (min_bytes each) or than a 32-bit index can number.
std::int64_t need_count(Cursor& c, const char* what, std::size_t min_bytes, const std::string& path) {
  const std::int64_t n = need_int(c, what, path);
  const std::size_t left = static_cast<std::size_t>(c.end - c.p) / min_bytes;
  if (n < 0 || static_cast<std::size_t>(n) > std::min(left, kMaxIndex))
    fail(std::string("mesh file: ") + what + " out of range", path);
  return n;
}
constexpr std::size_t kMinNodeBytes = 6;     // tag and three coordinates
constexpr std::size_t kMinElementBytes = 3;  // tag and one node

// node-tag -> index map
struct TagMap {
  std::vector<std::int32_t> dense;
  std::unordered_map<std::int64_t, std::int32_t> sparse;
  bool use_dense = true;
  // n_nodes is a checked count (need_count), so 4 * n_nodes cannot overflow
  void init(std::int64_t max_tag, std::int64_t n_nodes) {
    sparse.clear();
    use_dense = max_tag >= 0 && max_tag <= 4 * n_nodes + 1024;
    if (use_dense) dense.assign(static_cast<std::size_t>(max_tag) + 1, -1);
  }
  // tags above the declared maximum go to the sparse map: the table never grows with a tag from the file
  void set(std::int64_t tag, std::int32_t idx) {
    if (tag < 0) throw std::runtime_error("mesh file: negative node tag");
    if (use_dense && static_cast<std::size_t>(tag) < dense.size()) dense[static_cast<std::size_t>(tag)] = idx;
    else sparse[tag] = idx;
  }
  std::int32_t get(std::int64_t tag) const {
    if (use_dense && tag >= 0 && static_cast<std::size_t>(tag) < dense.size()) return dense[static_cast<std::size_t>(tag)];
    const auto it = sparse.find(tag);
    return it == sparse.end() ? -1 : it->second;
  }
};

}  // namespace

TriangleMesh read_gmsh(const std::string& path) {
  const std::string text = slurp(path);
  Cursor c(text);
  TriangleMesh mesh;
  TagMap tags;
  double version = 0;
  bool have_nodes = false;

  while (!c.eof()) {
    c.skip_ws();
    if (c.eof()) break;
    if (*c.p != '$') { c.skip_line(); continue; }
    const std::string_view sec = c.word();
    if (sec == "$MeshFormat") {
      version = need_real(c, "version", path);
      std::int64_t ftype = need_int(c, "file-type", path);
      if (ftype != 0) fail("binary Gmsh files are not supported (save as ASCII)", path);
      c.skip_line();
    } else if (sec == "$Nodes") {
      if (version < 3.0) {
        const std::int64_t n = need_count(c, "node count", kMinNodeBytes, path);
        mesh.vertices.resize(static_cast<std::size_t>(n));
        // the largest tag is known only after all nodes are read
        std::vector<std::int64_t> tg(static_cast<std::size_t>(n));
        std::int64_t mx = 0;
        for (std::int64_t i = 0; i < n; ++i) {
          tg[static_cast<std::size_t>(i)] = need_int(c, "node tag", path);
          mx = std::max(mx, tg[static_cast<std::size_t>(i)]);
          const double x = need_real(c, "x", path), y = need_real(c, "y", path), z = need_real(c, "z", path);
          mesh.vertices[static_cast<std::size_t>(i)] = Vec3(x, y, z);
        }
        tags.init(mx, n);
        for (std::int64_t i = 0; i < n; ++i) tags.set(tg[static_cast<std::size_t>(i)], static_cast<std::int32_t>(i));
      } else {
        const std::int64_t nblocks = need_int(c, "entity blocks", path);
        const std::int64_t n = need_count(c, "node count", kMinNodeBytes, path);
        need_int(c, "min tag", path);
        const std::int64_t maxtag = need_int(c, "max tag", path);
        tags.init(maxtag, n);
        mesh.vertices.reserve(static_cast<std::size_t>(n));
        const bool v40 = version < 4.05;
        std::vector<std::int64_t> btags;
        for (std::int64_t b = 0; b < nblocks; ++b) {
          need_int(c, "entity dim", path);
          need_int(c, "entity tag", path);
          const std::int64_t par = need_int(c, "parametric", path);
          const std::int64_t nb = need_count(c, "block nodes", kMinNodeBytes, path);
          if (v40) {
            for (std::int64_t i = 0; i < nb; ++i) {
              const std::int64_t tag = need_int(c, "node tag", path);
              const double x = need_real(c, "x", path), y = need_real(c, "y", path), z = need_real(c, "z", path);
              if (par) { need_real(c, "u", path); }
              tags.set(tag, static_cast<std::int32_t>(mesh.vertices.size()));
              mesh.vertices.emplace_back(x, y, z);
            }
          } else {
            btags.resize(static_cast<std::size_t>(nb));
            for (std::int64_t i = 0; i < nb; ++i) btags[static_cast<std::size_t>(i)] = need_int(c, "node tag", path);
            for (std::int64_t i = 0; i < nb; ++i) {
              const double x = need_real(c, "x", path), y = need_real(c, "y", path), z = need_real(c, "z", path);
              if (par) { c.skip_line(); }  // parametric coordinates (rare) – consume the rest of the line
              tags.set(btags[static_cast<std::size_t>(i)], static_cast<std::int32_t>(mesh.vertices.size()));
              mesh.vertices.emplace_back(x, y, z);
            }
          }
        }
      }
      have_nodes = true;
    } else if (sec == "$Elements") {
      if (!have_nodes) fail("$Elements before $Nodes", path);
      if (version < 3.0) {
        const std::int64_t n = need_count(c, "element count", kMinElementBytes, path);
        mesh.triangles.reserve(static_cast<std::size_t>(n));
        c.skip_line();
        for (std::int64_t i = 0; i < n; ++i) {
          c.skip_ws();
          std::int64_t id = 0, type = 0;
          if (!c.integer_inline(id) || !c.integer_inline(type)) fail("parse error (element header)", path);
          if (type == 2) {
            std::int64_t nt = 0, a = 0, b = 0, d = 0;
            if (!c.integer_inline(nt)) fail("parse error (element tags)", path);
            for (std::int64_t k = 0; k < nt; ++k) {
              std::int64_t dummy = 0;
              if (!c.integer_inline(dummy)) fail("parse error (element tags)", path);
            }
            if (!c.integer_inline(a) || !c.integer_inline(b) || !c.integer_inline(d)) fail("parse error (triangle nodes)", path);
            const std::int32_t ia = tags.get(a), ib = tags.get(b), ic = tags.get(d);
            if (ia < 0 || ib < 0 || ic < 0) fail("triangle references unknown node", path);
            mesh.triangles.push_back({ia, ib, ic});
          }
          c.skip_line();
        }
      } else {
        const std::int64_t nblocks = need_int(c, "entity blocks", path);
        const std::int64_t n = need_count(c, "element count", kMinElementBytes, path);
        need_int(c, "min tag", path);
        need_int(c, "max tag", path);
        mesh.triangles.reserve(static_cast<std::size_t>(n));
        for (std::int64_t b = 0; b < nblocks; ++b) {
          need_int(c, "entity dim", path);
          need_int(c, "entity tag", path);
          const std::int64_t type = need_int(c, "element type", path);
          const std::int64_t ne = need_count(c, "block elements", kMinElementBytes, path);
          c.skip_line();
          for (std::int64_t i = 0; i < ne; ++i) {
            if (type == 2) {
              need_int(c, "element tag", path);
              const std::int64_t a = need_int(c, "n1", path), bb = need_int(c, "n2", path), d = need_int(c, "n3", path);
              const std::int32_t ia = tags.get(a), ib = tags.get(bb), ic = tags.get(d);
              if (ia < 0 || ib < 0 || ic < 0) fail("triangle references unknown node", path);
              mesh.triangles.push_back({ia, ib, ic});
            }
            c.skip_line();
          }
        }
      }
    } else {
      c.skip_line();
    }
  }
  if (mesh.triangles.empty()) fail("no triangle elements (type 2) found", path);
  return mesh;
}

index_t weld_vertices(TriangleMesh& mesh, double tol) {
  const std::size_t nv = mesh.vertices.size();
  if (nv == 0) return 0;
  Vec3 lo, hi;
  mesh.bounding_box(lo, hi);
  const double diag = (hi - lo).norm();
  if (!std::isfinite(diag)) throw std::runtime_error("mesh coordinates out of range");
  tol = std::max(tol, diag * 1e-12);
  // keep cell indices within 21 bits per axis
  const double cell = std::max(tol, diag / 2.0e6);
  auto cidx = [&](const Vec3& v, std::int64_t* c3) {
    for (int k = 0; k < 3; ++k) c3[k] = static_cast<std::int64_t>(std::floor((v[k] - lo[k]) / cell)) + 1;
  };
  auto key = [](const std::int64_t* c3) {
    return (static_cast<std::uint64_t>(c3[0]) << 42) ^ (static_cast<std::uint64_t>(c3[1]) << 21) ^ static_cast<std::uint64_t>(c3[2]);
  };
  std::unordered_map<std::uint64_t, std::int32_t> head;  // cell -> first kept vertex
  head.reserve(nv);
  std::vector<std::int32_t> next(nv, -1), remap(nv, -1);
  std::vector<Vec3> out;
  out.reserve(nv);
  const double tol2 = tol * tol;
  auto find_in_cell = [&](std::uint64_t k, const Vec3& v) -> std::int32_t {
    auto it = head.find(k);
    if (it == head.end()) return -1;
    for (std::int32_t j = it->second; j >= 0; j = next[static_cast<std::size_t>(j)])
      if ((out[static_cast<std::size_t>(j)] - v).squaredNorm() <= tol2) return j;
    return -1;
  };
  for (std::size_t i = 0; i < nv; ++i) {
    const Vec3& v = mesh.vertices[i];
    std::int64_t c3[3];
    cidx(v, c3);
    std::int32_t found = find_in_cell(key(c3), v);
    if (found < 0) {
      for (int dx = -1; dx <= 1 && found < 0; ++dx)
        for (int dy = -1; dy <= 1 && found < 0; ++dy)
          for (int dz = -1; dz <= 1 && found < 0; ++dz) {
            if (!dx && !dy && !dz) continue;
            const std::int64_t n3[3] = {c3[0] + dx, c3[1] + dy, c3[2] + dz};
            if (n3[0] < 0 || n3[1] < 0 || n3[2] < 0) continue;
            found = find_in_cell(key(n3), v);
          }
    }
    if (found >= 0) {
      remap[i] = found;
    } else {
      const std::int32_t id = static_cast<std::int32_t>(out.size());
      out.push_back(v);
      auto [it, ins] = head.emplace(key(c3), id);
      if (!ins) { next[static_cast<std::size_t>(id)] = it->second; it->second = id; }
      remap[i] = id;
    }
  }
  const index_t merged = static_cast<index_t>(nv) - static_cast<index_t>(out.size());
  mesh.vertices.swap(out);
  for (Tri& t : mesh.triangles)
    for (int k = 0; k < 3; ++k) t[static_cast<std::size_t>(k)] = remap[static_cast<std::size_t>(t[static_cast<std::size_t>(k)])];
  return merged;
}

TriangleMesh read_stl(const std::string& path, double weld_tol_rel) {
  const std::string text = slurp(path);
  TriangleMesh mesh;
  bool binary = false;
  if (text.size() >= 84) {
    std::uint32_t nt = 0;
    std::memcpy(&nt, text.data() + 80, 4);
    if (84 + 50ull * nt == text.size()) binary = true;
  }
  if (!binary && text.compare(0, 5, "solid") != 0) fail("not an STL file", path);
  if (binary) {
    std::uint32_t nt = 0;
    std::memcpy(&nt, text.data() + 80, 4);
    if (3ull * nt > kMaxIndex) fail("mesh file: triangle count out of range", path);
    mesh.vertices.resize(3ull * nt);
    mesh.triangles.resize(nt);
    const char* p = text.data() + 84;
    for (std::uint32_t i = 0; i < nt; ++i, p += 50)
      for (int k = 0; k < 3; ++k) {
        float v[3];
        std::memcpy(v, p + 12 + 12 * k, 12);
        if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) fail("non-finite vertex coordinate", path);
        mesh.vertices[3ull * i + static_cast<std::size_t>(k)] = Vec3(v[0], v[1], v[2]);
        mesh.triangles[i][static_cast<std::size_t>(k)] = static_cast<std::int32_t>(3ull * i + static_cast<std::size_t>(k));
      }
  } else {
    Cursor c(text);
    std::vector<Vec3> pts;
    while (!c.eof()) {
      const std::string_view w = c.word();
      if (w.empty()) break;
      if (w == "vertex") {
        const double x = need_real(c, "x", path), y = need_real(c, "y", path), z = need_real(c, "z", path);
        pts.emplace_back(x, y, z);
      }
    }
    if (pts.size() % 3 != 0) fail("ASCII STL: vertex count not a multiple of 3", path);
    if (pts.size() > kMaxIndex) fail("mesh file: vertex count out of range", path);
    mesh.vertices = std::move(pts);
    mesh.triangles.resize(mesh.vertices.size() / 3);
    for (std::size_t i = 0; i < mesh.triangles.size(); ++i)
      mesh.triangles[i] = {static_cast<std::int32_t>(3 * i), static_cast<std::int32_t>(3 * i + 1), static_cast<std::int32_t>(3 * i + 2)};
  }
  if (mesh.triangles.empty()) fail("STL contains no triangles", path);
  Vec3 lo, hi;
  mesh.bounding_box(lo, hi);
  weld_vertices(mesh, weld_tol_rel * (hi - lo).norm());
  return mesh;
}

TriangleMesh read_obj(const std::string& path) {
  const std::string text = slurp(path);
  Cursor c(text);
  TriangleMesh mesh;
  std::vector<std::int32_t> poly;
  while (!c.eof()) {
    c.skip_blanks();
    if (c.eof()) break;
    const char ch = *c.p;
    if (ch == 'v' && c.p + 1 < c.end && (c.p[1] == ' ' || c.p[1] == '\t')) {
      ++c.p;
      const double x = need_real(c, "x", path), y = need_real(c, "y", path), z = need_real(c, "z", path);
      if (mesh.vertices.size() >= kMaxIndex) fail("mesh file: vertex count out of range", path);
      mesh.vertices.emplace_back(x, y, z);
      c.skip_line();
    } else if (ch == 'f' && c.p + 1 < c.end && (c.p[1] == ' ' || c.p[1] == '\t')) {
      ++c.p;
      poly.clear();
      for (;;) {
        c.skip_blanks();
        if (c.eof() || *c.p == '\n') break;
        std::int64_t idx = 0;
        auto r = std::from_chars(c.p, c.end, idx);
        if (r.ec != std::errc()) fail("parse error (face index)", path);
        c.p = r.ptr;
        while (c.p < c.end && *c.p != ' ' && *c.p != '\t' && *c.p != '\n' && *c.p != '\r') ++c.p;  // skip /vt/vn
        const std::int64_t nv = static_cast<std::int64_t>(mesh.vertices.size());
        const std::int64_t id = idx > 0 ? idx - 1 : nv + idx;
        if (id < 0 || id >= nv) fail("OBJ face index out of range", path);
        poly.push_back(static_cast<std::int32_t>(id));
      }
      for (std::size_t k = 1; k + 1 < poly.size(); ++k) mesh.triangles.push_back({poly[0], poly[k], poly[k + 1]});
      c.skip_line();
    } else {
      c.skip_line();
    }
  }
  if (mesh.triangles.empty()) fail("OBJ contains no faces", path);
  return mesh;
}

TriangleMesh load_mesh(const std::string& path, double scale) {
  std::string ext;
  const auto dot = path.find_last_of('.');
  if (dot != std::string::npos) ext = path.substr(dot);
  for (char& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  TriangleMesh m;
  if (ext == ".msh") m = read_gmsh(path);
  else if (ext == ".stl") m = read_stl(path);
  else if (ext == ".obj") m = read_obj(path);
  else throw std::runtime_error("unsupported mesh extension '" + ext + "' (use .msh, .stl, .obj)");
  m.scale(scale);
  if (!m.vertices.empty()) {
    Vec3 lo, hi;
    m.bounding_box(lo, hi);  // areas and distances must stay finite
    if (!std::isfinite((hi - lo).squaredNorm())) throw std::runtime_error("mesh coordinates out of range [" + path + "]");
  }
  m.remove_degenerate_triangles();
  m.remove_unused_vertices();
  m.compute_geometry();
  return m;
}

void write_obj(const std::string& path, const TriangleMesh& mesh) {
  File f(std::fopen(path.c_str(), "w"));
  if (!f) throw std::runtime_error("cannot write " + path);
  for (const Vec3& v : mesh.vertices) (void)std::fprintf(f.get(), "v %.17g %.17g %.17g\n", v[0], v[1], v[2]);
  for (const Tri& t : mesh.triangles) (void)std::fprintf(f.get(), "f %d %d %d\n", t[0] + 1, t[1] + 1, t[2] + 1);
  const bool failed = std::ferror(f.get()) != 0;  // a full disk shows here or when the buffer is flushed by fclose
  if (std::fclose(f.release()) != 0 || failed) throw std::runtime_error("cannot write " + path);
}

}  // namespace rka::geometry

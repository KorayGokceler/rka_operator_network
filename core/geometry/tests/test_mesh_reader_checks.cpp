// Mesh files that are wrong on purpose: they must be refused with a message, not read.
#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

#include "rka/geometry/io.hpp"

using namespace rka::geometry;

namespace {

std::string write_file(const std::string& name, const std::string& body) {
  const auto p = std::filesystem::temp_directory_path() / ("rka_reader_" + name);
  std::ofstream(p, std::ios::binary) << body;
  return p.string();
}

// one triangle, Gmsh 2.2; `tag` is the tag of the first node
std::string msh22(const std::string& tag, const std::string& x = "0", const std::string& n_nodes = "3") {
  return "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n" + n_nodes + "\n" + tag + " " + x +
         " 0 0\n2 1 0 0\n3 0 1 0\n$EndNodes\n$Elements\n1\n1 2 0 " + tag + " 2 3\n$EndElements\n";
}
// the same, Gmsh 4.1; `max_tag` is the maximum node tag of the header
std::string msh41(const std::string& tag, const std::string& max_tag = "3", const std::string& n_nodes = "3",
                  const std::string& n_block = "3") {
  return "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 " + n_nodes + " 1 " + max_tag + "\n2 1 0 " + n_block + "\n" + tag +
         "\n2\n3\n0 0 0\n1 0 0\n0 1 0\n$EndNodes\n$Elements\n1 1 1 1\n2 1 2 1\n1 " + tag + " 2 3\n$EndElements\n";
}

void expect_refused(const std::string& name, const std::string& body, const std::string& what) {
  const std::string path = write_file(name, body);
  try {
    load_mesh(path);
    ADD_FAILURE() << name << ": the file was accepted";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find(what), std::string::npos) << e.what();
  }
}

}  // namespace

TEST(Io, ReaderCheckFilesAreOtherwiseValid) {
  EXPECT_EQ(read_gmsh(write_file("ok22.msh", msh22("1"))).triangles.size(), 1u);
  EXPECT_EQ(read_gmsh(write_file("ok41.msh", msh41("1"))).triangles.size(), 1u);
}

TEST(Io, RejectsNegativeTag22) {
  expect_refused("neg22.msh", msh22("-1"), "negative node tag");
  expect_refused("neg22b.msh", msh22("-7"), "negative node tag");
}

TEST(Io, RejectsNegativeTag41) {
  expect_refused("neg41.msh", msh41("-1"), "negative node tag");
  expect_refused("neg41b.msh", msh41("-7"), "negative node tag");
}

TEST(Io, RejectsHugeCount) {
  expect_refused("count22.msh", msh22("1", "0", "4000000000"), "node count out of range");
  expect_refused("count22n.msh", msh22("1", "0", "-3"), "node count out of range");
  expect_refused("count41.msh", msh41("1", "3", "4000000000000000000"), "node count out of range");
  expect_refused("block41.msh", msh41("1", "3", "3", "4000000000"), "block nodes out of range");
  expect_refused("elem22.msh", "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n0\n$EndNodes\n$Elements\n99999999999\n", "element count");
  expect_refused("elem41.msh", "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n0 0 0 0\n$EndNodes\n$Elements\n1 1 1 1\n2 1 1 999999999999\n",
                 "block elements out of range");
}

TEST(Io, HighTagIsReadSparse) {
  // a tag far above the declared maximum (or far above the node count) must not size the lookup table
  for (const std::string tag : {"1000000000000", "9223372036854775000"}) {
    const TriangleMesh a = read_gmsh(write_file("high22.msh", msh22(tag)));
    ASSERT_EQ(a.triangles.size(), 1u);
    EXPECT_EQ(a.vertices.size(), 3u);
    const TriangleMesh b = read_gmsh(write_file("high41.msh", msh41(tag)));
    ASSERT_EQ(b.triangles.size(), 1u);
    EXPECT_EQ(b.triangles[0][0], 0);
  }
}

TEST(Io, RejectsNonFinite) {
  for (const std::string bad : {"nan", "inf", "-inf"}) {
    expect_refused("nan22.msh", msh22("1", bad), "non-finite");
    expect_refused("nan.obj", "v " + bad + " 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", "non-finite");
    expect_refused("nan.stl", "solid s\nfacet normal 0 0 1\nouter loop\nvertex " + bad +
                                  " 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid s\n",
                   "non-finite");
  }
  std::string stl(84 + 50, '\0');  // binary STL, one triangle with a NaN corner
  const std::uint32_t n = 1;
  std::memcpy(stl.data() + 80, &n, 4);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::memcpy(stl.data() + 84 + 12, &nan, 4);
  expect_refused("nan_binary.stl", stl, "non-finite");
  expect_refused("huge.obj", "v 1e300 0 0\nv -1e300 0 0\nv 0 1 0\nf 1 2 3\n", "coordinates out of range");
}

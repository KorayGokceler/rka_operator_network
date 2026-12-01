#pragma once
// One-call mesh preparation for the solver: orientation fix, topology, RWG basis, statistics.
#include <string>
#include <vector>

#include "rka/geometry/mesh.hpp"
#include "rka/geometry/rwg.hpp"
#include "rka/geometry/topology.hpp"

namespace rka::geometry {

struct PrepareOptions {
  bool fix_orientation = true;   // make orientation consistent and outward for closed components
  bool strict_manifold = false;  // throw on non-manifold edges instead of warning
};

// Holds mesh + topology + RWG basis + statistics. Do not copy/move after handing references of
// `mesh` / `rwg` to an Assembler (those keep references).
struct PreparedMesh {
  TriangleMesh mesh;
  MeshTopology topo;
  RwgBasis rwg;
  MeshStats stats;
  OrientationReport orientation;
  std::vector<std::string> warnings;
};

PreparedMesh prepare_mesh(TriangleMesh mesh, const PrepareOptions& opt = {});

// load_mesh() + prepare_mesh().
PreparedMesh load_prepared_mesh(const std::string& path, double scale = 1.0, const PrepareOptions& opt = {});

}  // namespace rka::geometry

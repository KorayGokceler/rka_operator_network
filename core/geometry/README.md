# core/geometry  (`rka_geometry`, alias `rka::geometry`, namespace `rka::geometry`)

Triangle surface meshes, readers, generators, edge topology, orientation handling and the RWG basis set.
Depends only on `rka::common` (Eigen). Memory layout is SoA / compact: `vertices` = `std::vector<Vec3>`,
`triangles` = `std::vector<std::array<int32_t,3>>`, RWG data = parallel `std::vector<int32_t|double>`.

## API (headers in `include/rka/geometry/`)

| Header | Content |
|---|---|
| `mesh.hpp` | `TriangleMesh{vertices, triangles, area, centroid, normal}`, `compute_geometry()`, `bounding_box`, `scale`, `remove_unused_vertices`, `remove_degenerate_triangles`, `signed_volume`, `total_area` |
| `io.hpp` | `read_gmsh` (ASCII v2.2 / v4.0 / v4.1, only element type 2, other types ignored, non-contiguous node tags OK), `read_stl` (ASCII + binary, welded with `weld_tol_rel*bbox_diag`), `read_obj` (fan split of polygons, negative indices), `load_mesh(path, scale)` (dispatch on extension, drops degenerate triangles / unused vertices, computes geometry), `weld_vertices`, `write_obj` |
| `generators.hpp` | `icosphere(R, level)` (20*4^level tri), `geodesic_sphere(R, freq)` (20*freq^2 tri, any freq), `sphere_by_edge_length(R, h)`, `plate(lx, ly, nx, ny)` (z = 0, normal +z), `box(lx,ly,lz,nx,ny,nz)`, `cube(side, n)`. Closed meshes have outward normals. |
| `topology.hpp` | `MeshTopology build_topology(mesh)` (sort based, O(Nt log Nt)): unique edges, `edge_tris`, `edge_ntri`, `tri_edges`, counts of boundary / non-manifold / interior edges, `closed()`. `is_consistently_oriented`, `orient_surface` (BFS orientation propagation over manifold edges + per closed component signed-volume test -> outward), `MeshStats compute_stats` (n_vertices, n_triangles, n_edges, n_unknowns, closed, bbox, min/mean/max edge length, area, volume), `to_string(MeshStats)` |
| `rwg.hpp` | `RwgBasis build_rwg(mesh, topo)` and the evaluation helpers `f(mesh,n,side,r)`, `div(mesh,n,side)`, `edge_midpoint`, `rwg_of(t,i)`, `sign_in(n,t)` |
| `prepare.hpp` | `prepare_mesh(mesh)` / `load_prepared_mesh(path, scale)` -> `PreparedMesh{mesh, topo, rwg, stats, orientation, warnings}` (fix orientation, topology, RWG, stats in one call) |

Typical use:
```cpp
auto pm = geometry::load_prepared_mesh("body.msh", 1e-3);   // mm -> m
// pm.stats.closed, pm.stats.n_unknowns, pm.stats.edge_max, pm.warnings ...
mom::Assembler A(pm.mesh, pm.rwg, k);                       // keeps references: pm must outlive A
```

## Conventions
* Local edge `i` of a triangle is the edge OPPOSITE to local vertex `i` (joins vertices `i+1 -> i+2`).
  `MeshTopology::tri_edges[t][i]` and `RwgBasis::tri_rwg[3*t+i]` use this numbering (`tri_rwg` = -1 if the edge
  carries no unknown). Free vertex of the RWG in a triangle = local vertex `i`.
* Edges (and hence RWG unknowns) are numbered in order of first appearance while scanning triangles; unknown
  index = RWG index (`n`), as required by docs/CONVENTIONS.md.
* RWG: `T+` = the lower-numbered of the two triangles, `T-` the other. `f_n = +l_n/(2A+)(r-p+)` on T+,
  `-l_n/(2A-)(r-p-)` on T-; `div f_n = +l_n/A+`, `-l_n/A-`. `edge_v0 -> edge_v1` is counter-clockwise in T+.
* Boundary edges (1 triangle) of open surfaces and non-manifold edges (>= 3 triangles, junctions: out of scope)
  carry NO unknown. `build_rwg` does not throw for non-manifold edges unless `RwgOptions::strict_manifold`;
  `prepare_mesh` reports a warning (or throws with `strict_manifold`).
* Orientation: open components keep the orientation of their lowest-index triangle; closed components are made
  outward. After `orient_surface` flips triangles the topology is stale -> rebuild (`prepare_mesh` does it).
* Gmsh binary `.msh` is rejected with an explicit error message (save as ASCII).

## Performance (2 cores, Release)
722,000-triangle closed mesh (1,083,000 unknowns): `build_topology` 0.3 s, `build_rwg + orient_surface +
compute_stats` 0.1 s; reading a 288,000-triangle ASCII .msh: 0.06 s.

## Tests (`tests/test_geometry.cpp`)
Generator counts / Euler characteristic / outward normals, orientation repair, non-manifold detection, RWG flux
continuity and divergence, round trips of OBJ / STL (ASCII+binary) / Gmsh v2.2 / v4.1, REAL Gmsh 4.15 files
(`tests/data`, contain line/point elements and an `$Entities` section), large-mesh timing.

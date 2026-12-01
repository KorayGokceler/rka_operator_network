#pragma once
// RWG-Galerkin EFIE / MFIE / CFIE matrix assembly for PEC bodies.
#include <span>
#include <vector>

#include "rka/geometry/mesh.hpp"
#include "rka/geometry/rwg.hpp"
#include "rka/mom/options.hpp"
#include "rka/quadrature/singular.hpp"
#include "rka/quadrature/triangle_rules.hpp"
#include "rka/types.hpp"

namespace rka::mom {

// Local (triangle-pair) contribution: z[i][j] is the integral for the unsigned local functions
//   f_i(r) = l_i/(2 A_T) (r - v_i)  on the test triangle,  f_j on the source triangle
// (l_i = length of the edge opposite vertex i). Multiply by the RWG orientation signs
// (+1 if the triangle is T+, -1 if T-) of the two basis functions to obtain matrix entries.
struct PairBlock {
  cplx z[3][3];
};

// The Assembler keeps REFERENCES to mesh and rwg: both must outlive it and mesh.compute_geometry()
// must have been called. All const methods are thread safe (no mutable state).
//
// Matrix = wE * Z_EFIE + wH * Z_MFIE with (wE, wH) = (1,0) EFIE, (0,1) MFIE, (alpha, (1-alpha) eta0) CFIE.
class Assembler {
public:
  Assembler(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, double k,
            Formulation form = Formulation::Auto, double alpha = 0.5, const AssemblyOptions& opt = {});

  index_t size() const { return rwg_.size(); }
  double k() const { return k_; }
  double alpha() const { return alpha_; }
  Formulation formulation() const { return form_; }  // resolved (never Auto)
  bool closed_surface() const { return closed_; }
  double weight_efie() const { return wE_; }
  double weight_mfie() const { return wH_; }
  const AssemblyOptions& options() const { return opt_; }
  const geometry::TriangleMesh& mesh() const { return mesh_; }
  const geometry::RwgBasis& rwg() const { return rwg_; }

  // Single matrix entry Z(m, n) (slow: 4 triangle pairs). Thread safe.
  cplx entry(index_t m, index_t n) const;

  // Arbitrary block Z(rows, cols) -> out (resized to rows.size() x cols.size(), overwritten).
  // Work is done per triangle pair and shared between the up-to-3x3 basis pairs. Thread safe; serial
  // inside (parallelise over blocks in the caller).
  void fill_block(std::span<const index_t> rows, std::span<const index_t> cols, MatrixXc& out) const;

  // Full dense matrix, OpenMP parallel over test triangles.
  MatrixXc assemble_dense() const;
  void assemble_dense(MatrixXc& Z) const;

  // Triangle-pair integrals (see PairBlock). Thread safe. For EFIE the result is exactly symmetric:
  // triangle_pair(t,s)[i][j] == triangle_pair(s,t)[j][i].
  void triangle_pair(index_t t, index_t s, PairBlock& out) const;

private:
  void compute_pair(index_t t, index_t s, bool need_e, bool need_h, PairBlock* ze, PairBlock* zh) const;
  void pair_total(index_t t, index_t s, PairBlock& out) const;

  const geometry::TriangleMesh& mesh_;
  const geometry::RwgBasis& rwg_;
  double k_;
  double alpha_;
  Formulation form_;
  bool closed_;
  double wE_, wH_;
  AssemblyOptions opt_;
  const quad::TriRule *near_outer_, *sing_outer_, *vert_outer_, *near_inner_, *mid_, *far_;
  std::vector<double> hmax_;            // longest edge per triangle
  std::vector<std::int32_t> active_;    // triangles carrying at least one RWG
};

}  // namespace rka::mom

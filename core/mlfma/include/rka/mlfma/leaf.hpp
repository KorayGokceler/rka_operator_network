#pragma once
// Leaf-level radiation (aggregation) and receiving (disaggregation) kernels.
//
// For unknown n with quadrature points r_q (basis_quadrature, `np` points per triangle, T+ first) and weighted
// basis vectors wf_q, relative to the centre c of its leaf box (rho = r - c):
//   source pattern    S_n(khat) = sum_q wf_q exp(+jk khat.rho_q)                       (transverse part -> theta/phi)
//   receive pattern   y_m = scale * int_{S^2} sum_p wf_p . Y_tri(p)(khat) exp(-jk khat.rho_p) d^2khat
//        Y_tri = wE eta0 I(khat) - wH [ I (n.khat) - khat (n.I) ]   (n = normal of the test triangle holding point p)
// where I(khat) is the incoming (transverse) field of the box. The points are stored once, in internal (Morton) order.
#include <complex>
#include <vector>

#include "rka/geometry/mesh.hpp"
#include "rka/geometry/rwg.hpp"
#include "rka/mlfma/octree.hpp"
#include "rka/mlfma/sampling.hpp"
#include "rka/types.hpp"

namespace rka::mlfma {

struct LeafData {
  int np = 0;                  // quadrature points per triangle
  bool normals = false;        // MFIE part present (triangle normals stored)
  std::size_t N = 0;
  std::vector<float> pts;      // [N][2*np][6]: k*rho (3), wf (3)
  std::vector<float> nrm;      // [N][6]: normal of T+ and T- (only with `normals`)
  double max_kr = 0;           // max |k rho|
  double max_rho = 0;          // max |rho| [m]
  std::size_t bytes() const { return (pts.capacity() + nrm.capacity()) * sizeof(float); }
};

// Points of all unknowns in internal order, relative to the centre of the leaf box of each unknown.
void build_leaf_data(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, const Octree& tree, double k, int np, bool normals,
                     int num_threads, LeafData& out);

struct LeafScratch {
  std::vector<float> fa, fb;
  std::vector<double> da, db;
};

// Number of angle halvings required by the polynomial sin/cos for |k rho| <= max_kr (2: |arg| <= 4).
int sincos_halvings(double max_kr);

// slab (4 planes of g.S entries of type R) = pattern of the box from the coefficients x[u0..u1) (internal order).
// R = float: single precision arithmetic, R = double: double precision arithmetic (needed when the levels above amplify
// rounding noise, see translation_noise_ratio).
template <class R>
void leaf_aggregate(const LeafData& d, const SphereGrid& g, int nd, const std::complex<float>* x, int u0, int u1, R* slab, LeafScratch& sc);

// yout[u0..u1) = scale * (receive integral) from the incoming-field slab. ce = wE*eta0, ch = wH (0 -> EFIE only).
template <class R>
void leaf_receive(const LeafData& d, const SphereGrid& g, int nd, const R* islab, int u0, int u1, double ce, double ch, double scale,
                  std::complex<double>* yout, LeafScratch& sc);

// The same two kernels for a block vector (rka/linear_operator.hpp, internal order): the patterns of the basis functions are
// evaluated once and applied to all kLanes vectors.  Block slabs: [sample][4 planes][kLanes] float.
void leaf_aggregate_block(const LeafData& d, const SphereGrid& g, int nd, const float* x, int u0, int u1, float* slab, LeafScratch& sc);
void leaf_receive_block(const LeafData& d, const SphereGrid& g, int nd, const float* islab, int u0, int u1, double ce, double ch, double scale,
                        float* yout, LeafScratch& sc);

}  // namespace rka::mlfma

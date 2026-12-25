#pragma once
// Sphere sampling grids (Gauss-Legendre in theta x uniform in phi), truncation numbers and the local
// Lagrange interpolation / anterpolation tables used for aggregation and disaggregation.
//
// Pattern slab layout (one box, one level): 4 planes of S = nth*nph floats,
//   [theta re][theta im][phi re][phi im],  sample index s = ring*nph + j  (ring = theta index, j = phi index).
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "rka/solver/block_vec.hpp"
#include "rka/types.hpp"

namespace rka::mlfma {

// L = ceil(kd + 1.8 d0^(2/3) (kd)^(1/3)), at least min_L.   kd = k * (box diagonal), d0 = digits.
int truncation_number(double k, double d, int digits, int min_L = 4);

// Per-sample tables in storage precision R (Sp entries, padding = 0).
template <class R>
struct GridTab {
  std::vector<R> kx, ky, kz;     // unit vector k-hat
  std::vector<R> thx, thy, thz;  // theta-hat
  std::vector<R> phx, phy;       // phi-hat (z component = 0)
  std::vector<R> omega;          // quadrature weight: wth * 2 pi / nph
};

struct SphereGrid {
  int L = 0, nth = 0, nph = 0;
  std::size_t S = 0;   // nth * nph
  std::size_t Sp = 0;  // S padded to a multiple of 16 (the tables have Sp entries, padding = 0)
  std::vector<double> ct, st, th, wth;  // per ring: cos(theta), sin(theta), theta (ascending), GL weight (sum 2)
  std::vector<double> phi;              // per column
  GridTab<float> f;                     // single precision tables (filled if want_float)
  GridTab<double> d;                    // double precision tables (filled if want_double)
  template <class R>
  const GridTab<R>& tab() const {
    if constexpr (std::is_same_v<R, float>) return f; else return d;
  }
  SphereGrid() = default;
  explicit SphereGrid(int L, bool want_float = true, bool want_double = true);
  std::size_t bytes() const;
  double ring_omega(int ring) const { return wth[static_cast<std::size_t>(ring)] * 2.0 * PI / nph; }
};

// Local Lagrange interpolation from a child grid to a parent grid (theta first, then phi), with the
// pole continuation f(-theta, phi) = -f(theta, phi + pi) for the (theta, phi) vector components.
struct InterpTables {
  int p = 0;   // theta stencil size (even)
  int pp = 0;  // phi stencil size (even)
  int nthc = 0, mc = 0, nthp = 0, mp = 0;
  std::vector<std::int32_t> th_src;  // [nthp * p] child ring
  std::vector<std::uint8_t> th_flip; // [nthp * p] 1: read column (j + mc/2) mod mc
  std::vector<double> th_w;          // [nthp * p] weights (sign of the flip folded in)
  std::vector<std::int32_t> ph_start;  // [mp] start index in the periodically extended child row (length mc + p)
  std::vector<double> ph_w;            // [p * mp] weights, k-major
  // transposed theta stencil (for anterpolation): entries grouped by child ring
  std::vector<std::int32_t> tr_ptr;    // [nthc + 1]
  std::vector<std::int32_t> tr_ring;   // parent ring
  std::vector<std::uint8_t> tr_flip;
  std::vector<double> tr_w;
  std::size_t bytes() const;
};

InterpTables make_interp_tables(const SphereGrid& child, const SphereGrid& parent, int p_theta, int p_phi = 0);

template <class R>
struct ScratchBuf {
  std::vector<R> a, b, c;
};
struct InterpScratch {  // sized lazily by the functions
  ScratchBuf<float> sf;
  ScratchBuf<double> sd;
};

// parent += phase .* Interp(child). `phase` (optional) = [re S_parent][im S_parent].  Slabs as described above.
// Child / parent storage precision Rc / Rp in {float, double}; the arithmetic is done in double if either is double.
template <class Rc, class Rp>
void interp_accumulate(const InterpTables& t, const SphereGrid& child, const SphereGrid& parent, const Rc* child_slab,
                       const Rp* phase, Rp* parent_slab, InterpScratch& sc);

// child += (1/omega_child) * Interp^T( omega_parent .* conj(phase) .* parent )  (adjoint of interp_accumulate w.r.t. the
// quadrature inner products).
template <class Rc, class Rp>
void anterp_accumulate(const InterpTables& t, const SphereGrid& child, const SphereGrid& parent, const Rp* parent_slab,
                       const Rp* phase, Rc* child_slab, InterpScratch& sc);

// interp_accumulate / anterp_accumulate for block slabs [sample][4 planes][kLanes] (single precision).
void interp_accumulate_block(const InterpTables& t, const SphereGrid& child, const SphereGrid& parent, const float* child_slab,
                             const float* phase, float* parent_slab, solver::AlignedBuf& scratch);
void anterp_accumulate_block(const InterpTables& t, const SphereGrid& child, const SphereGrid& parent, const float* parent_slab,
                             const float* phase, float* child_slab, solver::AlignedBuf& scratch);

}  // namespace rka::mlfma

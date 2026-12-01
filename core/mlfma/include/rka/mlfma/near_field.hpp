#pragma once
// Near-field matrix: all interactions between unknowns of the same or touching leaf boxes, computed with mom::Assembler
// (triangle-pair integrals shared inside fill_block), stored row-major in the ORIGINAL unknown order with sorted columns.
#include <functional>
#include <string>

#include <Eigen/SparseCore>

#include "rka/mlfma/octree.hpp"
#include "rka/mom/assembler.hpp"
#include "rka/types.hpp"

namespace rka::mlfma {

// nnz per row of unknown m = number of unknowns in the leaf boxes touching the box of m.
std::int64_t near_field_nnz(const Octree& tree);

template <class Scalar>
void build_near_field(const mom::Assembler& A, const Octree& tree, int num_threads, Eigen::SparseMatrix<Scalar, Eigen::RowMajor>& out,
                      const std::function<void(double)>& progress = {});

// y = A x (double precision vectors, OpenMP).
template <class Scalar>
void near_field_apply(const Eigen::SparseMatrix<Scalar, Eigen::RowMajor>& A, const cplx* x, cplx* y, int num_threads);

}  // namespace rka::mlfma

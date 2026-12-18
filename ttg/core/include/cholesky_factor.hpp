// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef CPU_CHOLESKY_FACTOR_H
#define CPU_CHOLESKY_FACTOR_H

#pragma once

#include <vector>

using Tiled_vector_matrix = std::vector<std::vector<double>>;

namespace cpu
{

/**
 * @brief Right-looking tiled Cholesky as an asynchronous TTG task graph (load → POTRF → TRSM → SYRK/GEMM → result).
 *
 * Only the execution (invoke → fence) is timed, not the graph construction.
 *
 * @param tiles  flat lower-triangular tile data of this rank (mutated in-place)
 * @param N      tile size
 * @return elapsed factorization time in seconds
 */
double right_looking_cholesky_tiled_ttg(Tiled_vector_matrix &tiles, int N);

/**
 * @brief Right-looking tiled Cholesky with a ttg::fence() after each POTRF, TRSM and SYRK/GEMM phase.
 *
 * Edge-less tasks work directly on the shared tile storage. Only the execution is timed, not the task construction.
 *
 * @param tiles  flat lower-triangular tile data (mutated in-place)
 * @return elapsed factorization time in seconds
 */
double right_looking_cholesky_tiled_ttg_sync(Tiled_vector_matrix &tiles);

}  // end of namespace cpu
#endif  // end of CPU_CHOLESKY_FACTOR_H

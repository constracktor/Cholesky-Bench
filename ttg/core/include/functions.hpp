// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef CPU_FUNCTIONS_H
#define CPU_FUNCTIONS_H

#pragma once

#include <vector>

using Tiled_vector_matrix = std::vector<std::vector<double>>;

namespace cpu
{

/**
 * @brief Run the TTG dataflow Cholesky variant and return wall-clock time in seconds.
 * @param tiled_matrix     flat lower-triangular tile data of this rank (mutated in-place)
 * @param tile_size        tile size
 * @return elapsed time in seconds
 */
double cholesky_flow(Tiled_vector_matrix &tiled_matrix, int tile_size);

/**
 * @brief Run the barrier-synchronized TTG Cholesky variant and return wall-clock time in seconds.
 * @param tiled_matrix     flat lower-triangular tile data (mutated in-place)
 * @return elapsed time in seconds
 */
double cholesky_flow_sync(Tiled_vector_matrix &tiled_matrix);

}  // namespace cpu
#endif  // end of CPU_FUNCTIONS_H

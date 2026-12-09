// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef CPU_FUNCTIONS_H
#define CPU_FUNCTIONS_H

#pragma once

#include <string>
#include <vector>

using Tiled_vector_matrix = std::vector<std::vector<double>>;

namespace cpu
{

/**
 * @brief Run a Cholesky variant and return wall-clock time in seconds.
 * @param tiled_matrix     flat lower-triangular tile data (mutated in-place)
 * @param variant          async_future, sync_future, loop_one, loop_two or loop_flat
 * @return elapsed time in seconds
 */
double cholesky(Tiled_vector_matrix &tiled_matrix, const std::string &variant);

}  // namespace cpu
#endif  // end of CPU_FUNCTIONS_H

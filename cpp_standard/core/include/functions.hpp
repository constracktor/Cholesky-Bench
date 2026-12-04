// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef CPU_FUNCTIONS_H
#define CPU_FUNCTIONS_H

#pragma once

#include "task_backend.hpp"
#include <string>
#include <vector>

using Tiled_void_matrix = std::vector<std_backend::future<void>>;
using Tiled_vector_matrix = std::vector<std::vector<double>>;
using Tiled_future_matrix = std::vector<std_backend::future<std::vector<double>>>;

namespace cpu
{

/**
 * @brief Run the vector-future Cholesky variants and return wall-clock time in seconds.
 * @param tiled_matrix     futurized flat lower-triangular tile data (mutated in-place)
 * @param variant          task async (async_future) and task sync (sync_future)
 * @return elapsed time in seconds
 */
double cholesky_future(Tiled_future_matrix &tiled_matrix, const std::string &variant);

/**
 * @brief Run the fork-join Cholesky variants and return wall-clock time in seconds.
 * @param tiled_matrix     flat lower-triangular tile data (mutated in-place)
 * @param variant          fork-join (loop_one), nested fork-join (loop_two) or flat fork-join (loop_flat)
 * @return elapsed time in seconds
 */
double cholesky_loop(Tiled_vector_matrix &tiled_matrix, const std::string &variant);

/**
 * @brief Run the void-future Cholesky variant and return wall-clock time in seconds.
 * @param tiled_matrix     flat lower-triangular tile data (mutated in-place)
 * @param dep_tiles        matching void futures
 * @return elapsed time in seconds
 */
double cholesky_void(Tiled_vector_matrix &tiled_matrix, Tiled_void_matrix &dep_tiles);

/**
 * @brief Run the plain std::async Cholesky variants and return wall-clock time in seconds.
 * @param tiled_matrix     flat lower-triangular tile data (mutated in-place)
 * @param variant          async_future_naive or sync_future_naive
 * @return elapsed time in seconds
 */
double cholesky_naive(Tiled_vector_matrix &tiled_matrix, const std::string &variant);

}  // namespace cpu
#endif  // end of CPU_FUNCTIONS_H

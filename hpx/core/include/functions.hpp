// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef CPU_FUNCTIONS_H
#define CPU_FUNCTIONS_H

#pragma once

#include <hpx/future.hpp>
#include <string>
#include <vector>

using Tiled_void_matrix = std::vector<hpx::shared_future<void>>;
using Tiled_vector_matrix = std::vector<std::vector<double>>;
using Tiled_future_matrix = std::vector<hpx::shared_future<std::vector<double>>>;

namespace cpu
{

/**
 * @brief Run the vector-future Cholesky variants on all localities and return the wall-clock time in seconds
 *        measured on this locality between two barriers. Each locality generates the tiles it owns.
 * @param problem_size     total dimension of the matrix
 * @param n_tiles          tiles per dimension
 * @param variant          task async (async_future, any number of localities) and task sync (sync_future, one locality)
 * @param owner_placed     place tasks and tiles on the owner thread within each locality
 * @param L                factorized lower-triangular tiles gathered from all localities (only with ENABLE_VALIDATION)
 * @return elapsed time in seconds
 */
double cholesky_future(std::size_t problem_size,
                       std::size_t n_tiles,
                       const std::string &variant,
                       bool owner_placed,
                       Tiled_vector_matrix &L);

/**
 * @brief Run the fork-join Cholesky variants and return wall-clock time in seconds.
 * @param tiled_matrix     flat lower-triangular tile data (mutated in-place)
 * @param variant          fork-join (loop_one), nested fork-join (loop_two) and flat fork-join (loop_flat)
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

}  // namespace cpu
#endif  // end of CPU_FUNCTIONS_H

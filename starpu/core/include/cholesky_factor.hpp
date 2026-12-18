// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef CPU_CHOLESKY_FACTOR_H
#define CPU_CHOLESKY_FACTOR_H

#pragma once

#include <cstddef>
#include <starpu.h>
#include <vector>

using Tiled_vector_matrix = std::vector<std::vector<double>>;
using Tile_handles = std::vector<starpu_data_handle_t>;

namespace cpu
{

/**
 * @brief Register the lower-triangle tiles with StarPU and StarPU-MPI (owner rank from placement::owner_rank).
 *        No copy; handles wrap the existing tile memory, tiles this rank does not hold get no home memory.
 *        With DISABLE_COMPUTATION, void handles are registered instead since the tiles are empty.
 * @param tiles     flat lower-triangular tile data
 * @param handles   output handles (n_tiles * n_tiles; upper triangle stays nullptr)
 * @param tile_size rows/columns per tile
 */
void register_tiles(Tiled_vector_matrix &tiles, Tile_handles &handles, std::size_t tile_size);

/**
 * @brief Submit the right-looking tiled Cholesky as a StarPU sequential task flow.
 *        Dependencies are inferred by StarPU from the access modes. Every rank submits the whole flow; StarPU-MPI
 *        executes each task on the owner of the tile it writes. This call does not wait for completion.
 * @param handles     tile handles from register_tiles
 * @param n_tiles     tiles per dimension
 */
void submit_right_looking_cholesky(Tile_handles &handles, std::size_t n_tiles);

/**
 * @brief Same task flow with a barrier (over all ranks) after each phase (POTRF, TRSM, SYRK/GEMM) of every step.
 */
void submit_right_looking_cholesky_sync(Tile_handles &handles, std::size_t n_tiles);

/**
 * @brief Unregister the lower-triangle tile handles (waits for pending tasks on them).
 * @param handles tile handles from register_tiles
 * @param n_tiles tiles per dimension
 */
void unregister_tiles(Tile_handles &handles, std::size_t n_tiles);

}  // end of namespace cpu
#endif  // end of CPU_CHOLESKY_FACTOR_H

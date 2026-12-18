// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "functions.hpp"

#include "cholesky_factor.hpp"
#include "tile_generation.hpp"
#include <chrono>
#include <cmath>
#include <starpu_mpi.h>

namespace cpu
{

double cholesky_stf(Tiled_vector_matrix &tiled_matrix, std::size_t tile_size, bool synchronize)
{
    const std::size_t n_tiles = static_cast<std::size_t>(std::sqrt(static_cast<double>(tiled_matrix.size())) + 0.5);
    Tile_handles handles(n_tiles * n_tiles, nullptr);
    register_tiles(tiled_matrix, handles, tile_size);

    starpu_mpi_barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();
    ///////////////////////////////////////////////////////////////////////////
    // Launch Cholesky decomposition: K = L * L^T
    if (synchronize)
    {
        submit_right_looking_cholesky_sync(handles, n_tiles);
    }
    else
    {
        submit_right_looking_cholesky(handles, n_tiles);
    }
    // Synchronize: wait for all submitted tasks on all ranks
    starpu_mpi_wait_for_all(MPI_COMM_WORLD);
    starpu_mpi_barrier(MPI_COMM_WORLD);
    ///////////////////////////////////////////////////////////////////////////
    auto stop = std::chrono::high_resolution_clock::now();

#ifdef ENABLE_VALIDATION
    // Bring every tile of the factor to rank 0 (written back to its home memory at unregistration)
    for (std::size_t i = 0; i < n_tiles; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            starpu_mpi_get_data_on_node(MPI_COMM_WORLD, handles[i * n_tiles + j], 0);
        }
    }
#endif
    unregister_tiles(handles, n_tiles);
    return (stop - start).count() / 1e9;
}

}  // end of namespace cpu

// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "tile_generation.hpp"

#include "placement.hpp"
#include <thread>

#ifndef DISABLE_COMPUTATION
#include <random>
#endif

std::vector<double> gen_tile(std::size_t row, std::size_t col, std::size_t N, std::size_t n_tiles)
{
#ifdef DISABLE_COMPUTATION
    // No-op path for task-overhead measurements: return an empty tile.
    (void) row;
    (void) col;
    (void) N;
    (void) n_tiles;
    return {};
#else
    std::size_t i_global, j_global;
    double random_value;
    // Create random generator
    size_t seed = row * n_tiles + col;
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> distribute(0, 1);
    // Preallocate required memory
    std::vector<double> tile;
    tile.resize(N * N);
    // Compute entries
    // Check for diagonal tile
    if (row == col)
    {
        for (std::size_t i = 0; i < N; i++)
        {
            i_global = N * row + i;
            for (std::size_t j = 0; j <= i; j++)
            {
                j_global = N * col + j;
                random_value = distribute(generator);

                if (i_global == j_global)
                {
                    random_value += N * n_tiles;
                }
                tile[i * N + j] = random_value;
                tile[j * N + i] = random_value;
            }
        }
    }
    else
    {
        for (std::size_t i = 0; i < N; i++)
        {
            for (std::size_t j = 0; j < N; j++)
            {
                random_value = distribute(generator);
                tile[i * N + j] = random_value;
            }
        }
    }
    return tile;
#endif
}

Tiled_vector_matrix gen_tiled_matrix(std::size_t problem_size, std::size_t n_tiles, bool owner_placed)
{
    // Tiled data structure
    Tiled_vector_matrix tiled_matrix;
    // Preallocate memory
    tiled_matrix.resize(n_tiles * n_tiles);  // No reserve because of triangular structure

#ifdef DISABLE_COMPUTATION
    // No-op path: leave all inner vectors empty.
    (void) problem_size;
#else
    std::size_t tile_size = problem_size / n_tiles;
    // One thread per worker generates the tiles the worker owns. With owner placement the thread is bound to the
    // worker's CPU (first touch puts the pages in its NUMA domain); otherwise it is unbound and the tiles are
    // dealt out round-robin.
    const int n_workers = static_cast<int>(starpu_cpu_worker_get_count());
    std::vector<std::thread> threads;
    for (int w = 0; w < n_workers; ++w)
    {
        threads.emplace_back(
            [&, w]
            {
                if (owner_placed)
                {
                    placement::bind_to_worker(w);
                }
                for (std::size_t i = 0; i < n_tiles; i++)
                {
                    for (std::size_t j = 0; j <= i; j++)
                    {
                        const int owner = owner_placed ? placement::owner_worker(i, j)
                                                       : static_cast<int>((i * n_tiles + j) % n_workers);
                        if (owner == w)
                        {
                            tiled_matrix[i * n_tiles + j] = gen_tile(i, j, tile_size, n_tiles);
                        }
                    }
                }
            });
    }
    for (auto &t : threads)
    {
        t.join();
    }
#endif

    return tiled_matrix;
}

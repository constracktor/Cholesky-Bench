// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "tile_generation.hpp"

#ifndef DISABLE_COMPUTATION
#include <random>
#endif
#include <omp.h>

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

std::size_t numa_domains(std::size_t n_threads)
{
    // Domains = OpenMP places (OMP_PLACES=numa_domains, OMP_PROC_BIND=spread,close). Call outside parallel regions.
    // One domain unless the places are equal-sized with >= 2 threads each (task_domain needs a second worker per team).
    const std::size_t places = omp_get_num_places();
    if (places < 2 || n_threads % places != 0 || n_threads / places < 2)
    {
        return 1;
    }
    for (std::size_t p = 1; p < places; ++p)
    {
        if (omp_get_place_num_procs(p) != omp_get_place_num_procs(0))
        {
            return 1;
        }
    }
    return places;
}

Tiled_vector_matrix gen_tiled_matrix(std::size_t problem_size, std::size_t n_tiles, bool owner_placed)
{
    // Tiled data structure
    Tiled_vector_matrix tiled_matrix;
    // Preallocate memory
    tiled_matrix.resize(n_tiles * n_tiles);  // No reserve because of triangular structure
    ///////////////////////////////////////////////////////////////////////////
    // Launch synchronous assembly
#ifdef DISABLE_COMPUTATION
    // No-op path: leave all inner vectors empty.
    (void) problem_size;
    (void) owner_placed;
#else
    std::size_t tile_size = problem_size / n_tiles;
    if (owner_placed)
    {
        // First touch by the owning domain: tile row i belongs to team i % n_domains
        const std::size_t n_threads = omp_get_max_threads();
        const std::size_t n_domains = numa_domains(n_threads);
        const std::size_t per_domain = n_threads / n_domains;
        omp_set_max_active_levels(2);
#pragma omp parallel num_threads(n_domains)
        {
            const std::size_t domain = omp_get_thread_num();
#pragma omp parallel for num_threads(per_domain) collapse(2)
            for (std::size_t i = domain; i < n_tiles; i += n_domains)
            {
                for (std::size_t j = 0; j < i + 1; ++j)
                {
                    tiled_matrix[i * n_tiles + j] = gen_tile(i, j, tile_size, n_tiles);
                }
            }
        }
        return tiled_matrix;
    }
#pragma omp parallel for collapse(2)
    for (std::size_t i = 0; i < n_tiles; ++i)
    {
        for (std::size_t j = 0; j < i + 1; ++j)
        {
            tiled_matrix[i * n_tiles + j] = gen_tile(i, j, tile_size, n_tiles);
        }
    }
#endif

    return tiled_matrix;
}

// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "tile_generation.hpp"

#include <hpx/algorithm.hpp>
#include <hpx/modules/topology.hpp>
#include <hpx/runtime.hpp>
#include <hpx/runtime_distributed.hpp>
#ifndef DISABLE_COMPUTATION
#include <random>
#endif

namespace
{
// Worker thread that owns tile (row, col): the rows of this locality are distributed cyclically over the NUMA domains
// and the columns over the threads within a domain. Consecutive worker threads are assumed to share a NUMA domain
// (--hpx:bind=compact).
std::size_t tile_owner(std::size_t global_row, std::size_t col)
{
    static const std::size_t n_localities = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t row = global_row / n_localities;
    static const std::size_t n_threads = hpx::get_num_worker_threads();
    static const std::size_t n_domains = [&]
    {
        const std::size_t d = hpx::threads::create_topology().get_number_of_numa_nodes();
        return (d > 0 && n_threads % d == 0) ? d : std::size_t{ 1 };
    }();
    const std::size_t per_domain = n_threads / n_domains;
    return (row % n_domains) * per_domain + (col + row / n_domains) % per_domain;
}

bool owner_placed_tiles = true;
}  // namespace

std::uint32_t tile_locality(std::size_t row)
{
    static const std::uint32_t n_localities = hpx::get_num_localities(hpx::launch::sync);
    return static_cast<std::uint32_t>(row % n_localities);
}

void set_tile_placement(bool owner_placed) { owner_placed_tiles = owner_placed; }

hpx::launch::async_policy tile_policy(std::size_t row, std::size_t col)
{
    if (!owner_placed_tiles)
    {
        return hpx::launch::async;
    }
    return hpx::execution::experimental::with_hint(
        hpx::launch::async, hpx::threads::thread_schedule_hint(static_cast<std::int16_t>(tile_owner(row, col))));
}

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
    if (owner_placed)
    {
        std::vector<hpx::future<void>> done;
        done.reserve(n_tiles * (n_tiles + 1) / 2);
        for (std::size_t i = 0; i < n_tiles; ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
            {
                done.push_back(
                    hpx::async(tile_policy(i, j),
                               [&, i, j] { tiled_matrix[i * n_tiles + j] = gen_tile(i, j, tile_size, n_tiles); }));
            }
        }
        hpx::wait_all(done);
    }
    else
    {
        hpx::experimental::for_loop(
            hpx::execution::par,
            std::size_t{ 0 },
            n_tiles,
            [&](std::size_t i)
            {
                hpx::experimental::for_loop(
                    hpx::execution::par,
                    std::size_t{ 0 },
                    i + 1,
                    [&](std::size_t j) { tiled_matrix[i * n_tiles + j] = gen_tile(i, j, tile_size, n_tiles); });
            });
    }
#endif

    return tiled_matrix;
}

Tiled_future_matrix gen_futurized_tiled_matrix(std::size_t problem_size, std::size_t n_tiles)
{
    // Tiled data structure
    Tiled_future_matrix tiled_matrix;
    // Preallocate memory
    tiled_matrix.resize(n_tiles * n_tiles);  // No reserve because of triangular structure

#ifdef DISABLE_COMPUTATION
    // No-op path: populate the lower triangle with ready futures of empty vectors.
    (void) problem_size;
    for (std::size_t i = 0; i < n_tiles; i++)
    {
        if (tile_locality(i) != hpx::get_locality_id())
        {
            continue;
        }
        for (std::size_t j = 0; j <= i; j++)
        {
            tiled_matrix[i * n_tiles + j] = hpx::make_ready_future(std::vector<double>{}).share();
        }
    }
#else
    std::size_t tile_size = problem_size / n_tiles;
    for (std::size_t i = 0; i < n_tiles; i++)
    {
        if (tile_locality(i) != hpx::get_locality_id())
        {
            continue;
        }
        for (std::size_t j = 0; j <= i; j++)
        {
            tiled_matrix[i * n_tiles + j] = hpx::async(tile_policy(i, j), &gen_tile, i, j, tile_size, n_tiles);
        }
    }
    // Synchronize
    hpx::wait_all(tiled_matrix);
#endif

    return tiled_matrix;
}

Tiled_void_matrix gen_void_tiled_matrix(std::size_t n_tiles)
{
    // Tiled data structure
    Tiled_void_matrix dep_tiles;
    // Preallocate memory
    dep_tiles.resize(n_tiles * n_tiles);  // No reserve because of triangular structure

    for (std::size_t i = 0; i < n_tiles; i++)
    {
        for (std::size_t j = 0; j <= i; j++)
        {
            dep_tiles[i * n_tiles + j] = hpx::make_ready_future();
        }
    }
    return dep_tiles;
}

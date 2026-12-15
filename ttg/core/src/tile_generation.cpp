// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "tile_generation.hpp"

#include <cassert>
#include <optional>
#include <ttg.h>
#include <ttg/util/multiindex.h>
#include <tuple>
#include <vector>

#ifndef DISABLE_COMPUTATION
#include <hwloc.h>
#include <random>
#endif

namespace
{
#ifndef DISABLE_COMPUTATION
// Spread the pages of the tile storage round-robin over all NUMA nodes while the tiles are generated (the pages are
// first touched by the generating thread). Without this (--placement none), every tile lives on the NUMA node of the generating thread
// and the memory-bound tasks of all other NUMA domains compete for one node's memory bandwidth. If the memory policy
// cannot be set (e.g. no NUMA support), it is ignored.
struct InterleavePolicy
{
    InterleavePolicy()
    {
        hwloc_topology_init(&topo);
        hwloc_topology_load(topo);
        hwloc_set_membind(topo,
                          hwloc_topology_get_topology_nodeset(topo),
                          HWLOC_MEMBIND_INTERLEAVE,
                          HWLOC_MEMBIND_THREAD | HWLOC_MEMBIND_BYNODESET);
    }

    ~InterleavePolicy()
    {
        hwloc_set_membind(topo,
                          hwloc_topology_get_topology_nodeset(topo),
                          HWLOC_MEMBIND_DEFAULT,
                          HWLOC_MEMBIND_THREAD | HWLOC_MEMBIND_BYNODESET);
        hwloc_topology_destroy(topo);
    }

    InterleavePolicy(const InterleavePolicy &) = delete;
    InterleavePolicy &operator=(const InterleavePolicy &) = delete;

    hwloc_topology_t topo;
};
#else
struct InterleavePolicy
{ };
#endif
}  // namespace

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

Tiled_vector_matrix gen_tiled_matrix(std::size_t problem_size, std::size_t n_tiles, bool interleave)
{
    // Memory policy for the tile pages: interleaved over the NUMA nodes or the default (first touch)
    std::optional<InterleavePolicy> numa_interleave;
    if (interleave)
    {
        numa_interleave.emplace();
    }
    // Tiled data structure
    Tiled_vector_matrix tiled_matrix;
    // Preallocate memory
    tiled_matrix.resize(n_tiles * n_tiles);  // No reserve because of triangular structure

#ifdef DISABLE_COMPUTATION
    // No-op path: leave all inner vectors empty.
    (void) problem_size;
#else
    std::size_t tile_size = problem_size / n_tiles;
    if (interleave)
    {
        // The main thread generates all tiles; their pages are spread by the interleave policy.
        for (std::size_t i = 0; i < n_tiles; i++)
        {
            for (std::size_t j = 0; j <= i; j++)
            {
                tiled_matrix[i * n_tiles + j] = gen_tile(i, j, tile_size, n_tiles);
            }
        }
    }
    else
    {
        // TTG tasks generate the tiles in parallel on the PaRSEC workers (first touch, no memory policy).
        auto generate = [&tiled_matrix, tile_size, n_tiles](const ttg::MultiIndex<2> &key, std::tuple<> &out)
        {
            (void) out;
            tiled_matrix[key[0] * n_tiles + key[1]] = gen_tile(key[0], key[1], tile_size, n_tiles);
        };
        auto op_generate = ttg::make_tt<ttg::MultiIndex<2>>(generate, ttg::edges(), ttg::edges(), "Generate tile");
        const bool connected = ttg::make_graph_executable(op_generate.get());
        assert(connected);
        (void) connected;
        ttg::execute();
        if (ttg::default_execution_context().rank() == 0)
        {
            for (std::size_t i = 0; i < n_tiles; i++)
            {
                for (std::size_t j = 0; j <= i; j++)
                {
                    op_generate->invoke(ttg::MultiIndex<2>{ i, j });
                }
            }
        }
        ttg::fence();
    }
#endif

    return tiled_matrix;
}

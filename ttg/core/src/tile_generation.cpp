// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "tile_generation.hpp"

#include <cassert>
#include <ttg.h>
#include <ttg/util/multiindex.h>
#include <tuple>
#include <vector>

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

int tile_owner(std::size_t row) { return static_cast<int>(row % ttg::default_execution_context().size()); }

Tiled_vector_matrix gen_tiled_matrix(std::size_t problem_size, std::size_t n_tiles)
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
    // TTG tasks generate the tiles in parallel on the PaRSEC workers of the owning rank (first touch).
    auto generate = [&tiled_matrix, tile_size, n_tiles](const ttg::MultiIndex<2> &key, std::tuple<> &out)
    {
        (void) out;
        tiled_matrix[key[0] * n_tiles + key[1]] = gen_tile(key[0], key[1], tile_size, n_tiles);
    };
    auto op_generate = ttg::make_tt<ttg::MultiIndex<2>>(generate, ttg::edges(), ttg::edges(), "Generate tile");
    op_generate->set_keymap([](const ttg::MultiIndex<2> &key) { return tile_owner(key[0]); });
    const bool connected = ttg::make_graph_executable(op_generate.get());
    assert(connected);
    (void) connected;
    ttg::execute();
    for (std::size_t i = 0; i < n_tiles; i++)
    {
        if (tile_owner(i) == ttg::default_execution_context().rank())
        {
            for (std::size_t j = 0; j <= i; j++)
            {
                op_generate->invoke(ttg::MultiIndex<2>{ i, j });
            }
        }
    }
    ttg::fence();
#endif

    return tiled_matrix;
}

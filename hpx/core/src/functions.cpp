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
#include <hpx/future.hpp>
#include <hpx/hpx.hpp>
#include <utility>

namespace cpu
{

namespace
{
constexpr double nanoseconds_per_second = 1e9;

double elapsed_seconds(std::chrono::high_resolution_clock::time_point start)
{
    return (std::chrono::high_resolution_clock::now() - start).count() / nanoseconds_per_second;
}

// Wait on the lower-triangle futures of this locality only: the upper-triangle slots are
// default-constructed (invalid) and waiting on them is undefined.
template <typename Matrix>
void wait_lower_triangle(Matrix &tiles)
{
    const std::size_t n_tiles = static_cast<std::size_t>(std::sqrt(tiles.size()));
    for (std::size_t i = 0; i < n_tiles; ++i)
    {
        if (tile_locality(i) != hpx::get_locality_id())
        {
            continue;
        }
        for (std::size_t j = 0; j <= i; ++j)
        {
            tiles[i * n_tiles + j].wait();
        }
    }
}

// All localities meet here
void synchronize_localities()
{
    static hpx::distributed::barrier barrier("cholesky_barrier");
    barrier.wait();
}
}  // namespace

// Runs on every locality: generate the owned tiles and factorize between two barriers.
// Returns the elapsed time and, with ENABLE_VALIDATION, the owned tiles of L.
std::pair<double, Tiled_vector_matrix>
cholesky_future_locality(std::size_t problem_size, std::size_t n_tiles, const std::string &variant, bool owner_placed)
{
    set_tile_placement(owner_placed);
    auto tiled_matrix = gen_futurized_tiled_matrix(problem_size, n_tiles);
    prepare_remote_tiles(tiled_matrix);
    synchronize_localities();
    auto start = std::chrono::high_resolution_clock::now();
    ///////////////////////////////////////////////////////////////////////////
    // Launch Cholesky decomposition: K = L * L^T
    right_looking_cholesky_tiled(to_variant(variant), tiled_matrix);
    wait_lower_triangle(tiled_matrix);
    synchronize_localities();
    ///////////////////////////////////////////////////////////////////////////
    const double elapsed = elapsed_seconds(start);
    Tiled_vector_matrix L;
#ifdef ENABLE_VALIDATION
    L.resize(n_tiles * n_tiles);
    for (std::size_t i = 0; i < n_tiles; ++i)
    {
        if (tile_locality(i) != hpx::get_locality_id())
        {
            continue;
        }
        for (std::size_t j = 0; j <= i; ++j)
        {
            L[i * n_tiles + j] = tiled_matrix[i * n_tiles + j].get();
        }
    }
#endif
    release_remote_tiles();
    return { elapsed, L };
}
}  // namespace cpu

HPX_PLAIN_ACTION(cpu::cholesky_future_locality, cholesky_future_locality_action)

namespace cpu
{
double cholesky_future(std::size_t problem_size,
                       std::size_t n_tiles,
                       const std::string &variant,
                       bool owner_placed,
                       Tiled_vector_matrix &L)
{
    const auto localities = hpx::find_all_localities();
    std::vector<hpx::future<std::pair<double, Tiled_vector_matrix>>> runs;
    for (const auto &locality : localities)
    {
        runs.push_back(
            hpx::async<cholesky_future_locality_action>(locality, problem_size, n_tiles, variant, owner_placed));
    }
    double elapsed = 0.0;
    L.resize(n_tiles * n_tiles);
    for (std::size_t l = 0; l < localities.size(); ++l)
    {
        auto [locality_elapsed, tiles] = runs[l].get();
        if (localities[l] == hpx::find_here())
        {
            elapsed = locality_elapsed;
        }
        for (std::size_t t = 0; t < tiles.size(); ++t)
        {
            if (!tiles[t].empty())
            {
                L[t] = std::move(tiles[t]);
            }
        }
    }
    return elapsed;
}

double cholesky_loop(Tiled_vector_matrix &tiled_matrix, const std::string &variant)
{
    auto start = std::chrono::high_resolution_clock::now();
    ///////////////////////////////////////////////////////////////////////////
    // Launch Cholesky decomposition: K = L * L^T
    right_looking_cholesky_tiled_loop(to_variant(variant), tiled_matrix);
    ///////////////////////////////////////////////////////////////////////////
    return elapsed_seconds(start);
}

double cholesky_void(Tiled_vector_matrix &tiled_matrix, Tiled_void_matrix &dep_tiles)
{
    auto start = std::chrono::high_resolution_clock::now();
    ///////////////////////////////////////////////////////////////////////////
    // Launch Cholesky decomposition: K = L * L^T
    right_looking_cholesky_tiled_void(tiled_matrix, dep_tiles);
    wait_lower_triangle(dep_tiles);
    ///////////////////////////////////////////////////////////////////////////
    return elapsed_seconds(start);
}

}  // end of namespace cpu

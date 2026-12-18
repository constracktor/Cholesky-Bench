// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef CPU_CHOLESKY_FACTOR_H
#define CPU_CHOLESKY_FACTOR_H

#pragma once

#include <hpx/future.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using Tiled_vector_matrix = std::vector<std::vector<double>>;
using Tiled_future_matrix = std::vector<hpx::shared_future<std::vector<double>>>;
using Tiled_void_matrix = std::vector<hpx::shared_future<void>>;

namespace cpu
{
enum class Variant { async_future, sync_future, loop_one, loop_two, loop_flat, async_void };

inline Variant to_variant(const std::string &s)
{
    if (s == "async_future")
    {
        return Variant::async_future;
    }
    if (s == "sync_future")
    {
        return Variant::sync_future;
    }
    if (s == "loop_one")
    {
        return Variant::loop_one;
    }
    if (s == "loop_two")
    {
        return Variant::loop_two;
    }
    if (s == "loop_flat")
    {
        return Variant::loop_flat;
    }
    if (s == "async_void")
    {
        return Variant::async_void;
    }

    throw std::invalid_argument("Unknown Variant: " + std::string(s));
}

/**
 * @brief Turn the tiles owned by other localities into futures of their final value, set when the owner sends it.
 *        Call on every locality before any locality starts the factorization; no-op on one locality.
 * @param ft_tiles     futurized flat lower-triangular tile data
 */
void prepare_remote_tiles(Tiled_future_matrix &ft_tiles);

/**
 * @brief Drop the futures of remote tiles; call on every locality after all localities finished the factorization.
 */
void release_remote_tiles();

/**
 * @brief Right-looking tiled Cholesky using vector futures for dependency tracking.
 *        Each locality creates the tasks writing its own tiles; async_future runs on any number of localities,
 *        sync_future on one.
 * @param variant      choose between async_future or sync_future
 * @param ft_tiles     futurized flat lower-triangular tile data (mutated in-place)
 */
void right_looking_cholesky_tiled(Variant variant, Tiled_future_matrix &ft_tiles);

/**
 * @brief Right-looking tiled Cholesky using fork-join.
 * @param variant   choose between loop_one, loop_two and loop_flat
 * @param tiles     flat lower-triangular tile data (mutated in-place)
 */
void right_looking_cholesky_tiled_loop(Variant variant, Tiled_vector_matrix &tiles);

/**
 * @brief Right-looking tiled Cholesky using void futures for dependency tracking.
 *        Tile data lives in @p tiles (no copies); @p dep_tiles carries only completion signals.
 * @param tiles     flat lower-triangular tile data (mutated in-place)
 * @param dep_tiles matching void futures
 */
void right_looking_cholesky_tiled_void(Tiled_vector_matrix &tiles, Tiled_void_matrix &dep_tiles);

}  // end of namespace cpu
#endif  // end of CPU_CHOLESKY_FACTOR_H

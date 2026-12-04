// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef CPU_CHOLESKY_FACTOR_H
#define CPU_CHOLESKY_FACTOR_H

#pragma once

#include "task_backend.hpp"
#include <stdexcept>
#include <string>
#include <vector>

using Tiled_vector_matrix = std::vector<std::vector<double>>;
using Tiled_future_matrix = std::vector<std_backend::future<std::vector<double>>>;
using Tiled_void_matrix = std::vector<std_backend::future<void>>;

namespace cpu
{
enum class Variant {
    async_future,
    sync_future,
    loop_one,
    loop_two,
    loop_flat,
    async_void,
    async_future_naive,
    sync_future_naive
};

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
    if (s == "async_future_naive")
    {
        return Variant::async_future_naive;
    }
    if (s == "sync_future_naive")
    {
        return Variant::sync_future_naive;
    }

    throw std::invalid_argument("Unknown Variant: " + s);
}

/**
 * @brief Right-looking tiled Cholesky using std_backend::future<vector> for dependency tracking.
 * @param variant      choose between async_future or sync_future
 * @param ft_tiles     futurized flat lower-triangular tile data (mutated in-place)
 */
void right_looking_cholesky_tiled(Variant variant, Tiled_future_matrix &ft_tiles);

/**
 * @brief Right-looking tiled Cholesky using fork-join (std_backend::parallel_for).
 * @param variant   choose between loop_one, loop_two and loop_flat
 * @param tiles     flat lower-triangular tile data (mutated in-place)
 */
void right_looking_cholesky_tiled_loop(Variant variant, Tiled_vector_matrix &tiles);

/**
 * @brief Right-looking tiled Cholesky using std_backend::future<void> for dependency tracking.
 *        Tile data lives in @p tiles (no copies); @p dep_tiles carries only completion signals.
 * @param tiles     flat lower-triangular tile data (mutated in-place)
 * @param dep_tiles matching void futures
 */
void right_looking_cholesky_tiled_void(Tiled_vector_matrix &tiles, Tiled_void_matrix &dep_tiles);

/**
 * @brief Right-looking tiled Cholesky with plain std::async tasks (one OS thread per task with libstdc++, no custom
 *        runtime).
 * @param variant   async_future_naive (dependencies via futures) or sync_future_naive (barrier after each phase)
 * @param tiles     flat lower-triangular tile data (mutated in-place)
 */
void right_looking_cholesky_tiled_naive(Variant variant, Tiled_vector_matrix &tiles);

}  // end of namespace cpu
#endif  // end of CPU_CHOLESKY_FACTOR_H

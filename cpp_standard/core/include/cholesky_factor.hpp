// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef CPU_CHOLESKY_FACTOR_H
#define CPU_CHOLESKY_FACTOR_H

#pragma once

#include <stdexcept>
#include <string>
#include <vector>

using Tiled_vector_matrix = std::vector<std::vector<double>>;

namespace cpu
{
enum class Variant { async_future, sync_future, loop_one, loop_two, loop_flat };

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

    throw std::invalid_argument("Unknown Variant: " + s);
}

/**
 * @brief Right-looking tiled Cholesky.
 *        Task modes (async_future, sync_future): one std::async task per tile operation.
 *        Loop modes (loop_one, loop_two, loop_flat): std::for_each with std::execution::par.
 * @param variant   async_future, sync_future, loop_one, loop_two or loop_flat
 * @param tiles     flat lower-triangular tile data (mutated in-place)
 */
void right_looking_cholesky_tiled(Variant variant, Tiled_vector_matrix &tiles);

}  // end of namespace cpu
#endif  // end of CPU_CHOLESKY_FACTOR_H

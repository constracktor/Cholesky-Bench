// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "cholesky_factor.hpp"

#include "adapter_cblas_fp64.hpp"
#include "tile_generation.hpp"
#include <cmath>
#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/hpx.hpp>
#include <iostream>

namespace cpu
{
namespace
{
// Final tiles owned by other localities, set when the owner sends them
std::vector<hpx::promise<std::vector<double>>> remote_tiles;
}  // namespace

void receive_tile(std::size_t index, std::vector<double> tile) { remote_tiles[index].set_value(std::move(tile)); }
}  // namespace cpu

HPX_PLAIN_ACTION(cpu::receive_tile, receive_tile_action)

namespace cpu
{

// Robust integer square root for exact squares
inline std::size_t isqrt_exact(std::size_t x)
{
    return static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(x))));
}

void prepare_remote_tiles(Tiled_future_matrix &ft_tiles)
{
    const std::size_t n_tiles = isqrt_exact(ft_tiles.size());
    remote_tiles.clear();
    if (hpx::get_num_localities(hpx::launch::sync) == 1)
    {
        return;
    }
    remote_tiles.resize(ft_tiles.size());
    for (std::size_t i = 0; i < n_tiles; i++)
    {
        if (tile_locality(i) == hpx::get_locality_id())
        {
            continue;
        }
        for (std::size_t j = 0; j <= i; j++)
        {
            ft_tiles[i * n_tiles + j] = remote_tiles[i * n_tiles + j].get_future();
        }
    }
}

void release_remote_tiles() { remote_tiles.clear(); }

// Send the final tile (row, col) to the other localities owning a later row: only those read it
void send_final_tile(
    std::size_t row, std::size_t col, std::size_t n_tiles, const hpx::shared_future<std::vector<double>> &tile)
{
    static const std::size_t n_localities = hpx::get_num_localities(hpx::launch::sync);
    std::vector<hpx::id_type> readers;
    std::vector<bool> seen(n_localities, false);
    seen[hpx::get_locality_id()] = true;
    for (std::size_t r = row + 1; r < n_tiles && readers.size() + 1 < n_localities; r++)
    {
        const std::uint32_t locality = tile_locality(r);
        if (!seen[locality])
        {
            seen[locality] = true;
            readers.push_back(hpx::naming::get_id_from_locality_id(locality));
        }
    }
    if (readers.empty())
    {
        return;
    }
    tile.then(
        [readers, index = row * n_tiles + col](const hpx::shared_future<std::vector<double>> &f)
        {
            for (const auto &reader : readers)
            {
                hpx::post<receive_tile_action>(reader, index, f.get());
            }
        });
}

// Tiled Cholesky Algorithm
void right_looking_cholesky_tiled(Variant variant, Tiled_future_matrix &ft_tiles)
{
    // Parameters: tasks run on the locality owning the tile they write
    const std::uint32_t here = hpx::get_locality_id();
    const std::size_t n_tiles = isqrt_exact(ft_tiles.size());
    std::size_t first_row = 0;
    while (first_row < n_tiles && tile_locality(first_row) != here)
    {
        first_row++;
    }
    if (first_row == n_tiles)
    {
        return;
    }
    const int N = static_cast<int>(isqrt_exact(ft_tiles[first_row * n_tiles + first_row].get().size()));
    // Variants
    switch (variant)
    {
            // Asynchronous variants
        case Variant::async_future:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                if (tile_locality(k) == here)
                {
                    // POTRF: Compute Cholesky factor L
                    ft_tiles[k * n_tiles + k] = hpx::dataflow(tile_policy(k, k), f_potrf, ft_tiles[k * n_tiles + k], N);
                    send_final_tile(k, k, n_tiles, ft_tiles[k * n_tiles + k]);
                }
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    if (tile_locality(m) != here)
                    {
                        continue;
                    }
                    // TRSM:  Solve X * L^T = A
                    ft_tiles[m * n_tiles + k] = hpx::dataflow(
                        tile_policy(m, k),
                        f_trsm,
                        ft_tiles[k * n_tiles + k],
                        ft_tiles[m * n_tiles + k],
                        N,
                        N,
                        Blas_trans,
                        Blas_right);
                    send_final_tile(m, k, n_tiles, ft_tiles[m * n_tiles + k]);
                }
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    if (tile_locality(m) != here)
                    {
                        continue;
                    }
                    // SYRK:  A = A - B * B^T
                    ft_tiles[m * n_tiles + m] = hpx::dataflow(
                        tile_policy(m, m), f_syrk, ft_tiles[m * n_tiles + m], ft_tiles[m * n_tiles + k], N);
                    for (std::size_t n = k + 1; n < m; n++)
                    {
                        // GEMM: C = C - A * B^T
                        ft_tiles[m * n_tiles + n] = hpx::dataflow(
                            tile_policy(m, n),
                            f_gemm,
                            ft_tiles[m * n_tiles + k],
                            ft_tiles[n * n_tiles + k],
                            ft_tiles[m * n_tiles + n],
                            N,
                            N,
                            N,
                            Blas_no_trans,
                            Blas_trans);
                    }
                }
            }
            break;
            // Synchronous variants
        case Variant::sync_future:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                ft_tiles[k * n_tiles + k] = hpx::dataflow(tile_policy(k, k), f_potrf, ft_tiles[k * n_tiles + k], N);
                ft_tiles[k * n_tiles + k].get();
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    // TRSM:  Solve X * L^T = A
                    ft_tiles[m * n_tiles + k] = hpx::dataflow(
                        tile_policy(m, k),
                        f_trsm,
                        ft_tiles[k * n_tiles + k],
                        ft_tiles[m * n_tiles + k],
                        N,
                        N,
                        Blas_trans,
                        Blas_right);
                }
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    ft_tiles[m * n_tiles + k].get();
                }
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    // SYRK:  A = A - B * B^T
                    ft_tiles[m * n_tiles + m] = hpx::dataflow(
                        tile_policy(m, m), f_syrk, ft_tiles[m * n_tiles + m], ft_tiles[m * n_tiles + k], N);
                    for (std::size_t n = k + 1; n < m; n++)
                    {
                        // GEMM: C = C - A * B^T
                        ft_tiles[m * n_tiles + n] = hpx::dataflow(
                            tile_policy(m, n),
                            f_gemm,
                            ft_tiles[m * n_tiles + k],
                            ft_tiles[n * n_tiles + k],
                            ft_tiles[m * n_tiles + n],
                            N,
                            N,
                            N,
                            Blas_no_trans,
                            Blas_trans);
                    }
                }
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    for (std::size_t n = k + 1; n <= m; n++)
                    {
                        ft_tiles[m * n_tiles + n].get();
                    }
                }
            }
            break;
        default: std::cout << "Variant not supported.\n"; break;
    }
}

void right_looking_cholesky_tiled_loop(Variant variant, Tiled_vector_matrix &tiles)
{
    // Parameters
    const int N = static_cast<int>(isqrt_exact(tiles[0].size()));
    const std::size_t n_tiles = isqrt_exact(tiles.size());

    // Variants
    switch (variant)
    {
        case Variant::loop_one:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                potrf(tiles[k * n_tiles + k], N);

                hpx::experimental::for_loop(
                    hpx::execution::par,
                    k + 1,
                    n_tiles,
                    [&](std::size_t m)
                    {
                        // TRSM:  Solve X * L^T = A
                        trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                    });

                // Triangular work: dynamic scheduling for load balance
                hpx::experimental::for_loop(
                    hpx::execution::par.with(hpx::execution::experimental::dynamic_chunk_size(1)),
                    k + 1,
                    n_tiles,
                    [&](std::size_t m)
                    {
                        hpx::experimental::for_loop(
                            hpx::execution::seq,
                            k + 1,
                            m + 1,
                            [&](std::size_t n)
                            {
                                if (n == m)
                                {
                                    // SYRK: A = A - B * B^T
                                    syrk(tiles[m * n_tiles + m], tiles[m * n_tiles + k], N);
                                }
                                else
                                {
                                    // GEMM: C = C - A * B^T
                                    gemm(tiles[m * n_tiles + k],
                                         tiles[n * n_tiles + k],
                                         tiles[m * n_tiles + n],
                                         N,
                                         N,
                                         N,
                                         Blas_no_trans,
                                         Blas_trans);
                                }
                            });
                    });
            }
            break;
        case Variant::loop_two:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                potrf(tiles[k * n_tiles + k], N);

                hpx::experimental::for_loop(
                    hpx::execution::par,
                    k + 1,
                    n_tiles,
                    [&](std::size_t m)
                    {
                        // TRSM:  Solve X * L^T = A
                        trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                    });

                // Triangular work: dynamic scheduling for load balance
                hpx::experimental::for_loop(
                    hpx::execution::par.with(hpx::execution::experimental::dynamic_chunk_size(1)),
                    k + 1,
                    n_tiles,
                    [&](std::size_t m)
                    {
                        hpx::experimental::for_loop(
                            hpx::execution::par,
                            k + 1,
                            m + 1,
                            [&](std::size_t n)
                            {
                                if (n == m)
                                {
                                    // SYRK: A = A - B * B^T
                                    syrk(tiles[m * n_tiles + m], tiles[m * n_tiles + k], N);
                                }
                                else
                                {
                                    // GEMM: C = C - A * B^T
                                    gemm(tiles[m * n_tiles + k],
                                         tiles[n * n_tiles + k],
                                         tiles[m * n_tiles + n],
                                         N,
                                         N,
                                         N,
                                         Blas_no_trans,
                                         Blas_trans);
                                }
                            });
                    });
            }
            break;
        case Variant::loop_flat:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                potrf(tiles[k * n_tiles + k], N);

                hpx::experimental::for_loop(
                    hpx::execution::par,
                    k + 1,
                    n_tiles,
                    [&](std::size_t m)
                    {
                        // TRSM:  Solve X * L^T = A
                        trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                    });

                // Collapsed triangular (m, n) iteration space, scheduled dynamically
                const std::size_t r = n_tiles - k - 1;
                const std::size_t P = r * (r + 1) / 2;
                hpx::experimental::for_loop(
                    hpx::execution::par.with(hpx::execution::experimental::dynamic_chunk_size(1)),
                    std::size_t(0),
                    P,
                    [&](std::size_t p)
                    {
                        std::size_t t = static_cast<std::size_t>((std::sqrt(8.0 * double(p) + 1.0) - 1.0) / 2.0);
                        while (t * (t + 1) / 2 > p)
                        {
                            --t;
                        }
                        while ((t + 1) * (t + 2) / 2 <= p)
                        {
                            ++t;
                        }
                        const std::size_t m = k + 1 + t;
                        const std::size_t n = k + 1 + (p - t * (t + 1) / 2);
                        if (n == m)
                        {
                            syrk(tiles[m * n_tiles + m], tiles[m * n_tiles + k], N);
                        }
                        else
                        {
                            gemm(tiles[m * n_tiles + k],
                                 tiles[n * n_tiles + k],
                                 tiles[m * n_tiles + n],
                                 N,
                                 N,
                                 N,
                                 Blas_no_trans,
                                 Blas_trans);
                        }
                    });
            }
            break;
        default: std::cout << "Variant not supported.\n"; break;
    }
}

void right_looking_cholesky_tiled_void(Tiled_vector_matrix &tiles, Tiled_void_matrix &dep_tiles)
{
    // Tile parameters
    const int N = static_cast<int>(isqrt_exact(tiles[0].size()));
    const std::size_t n_tiles = isqrt_exact(tiles.size());

    for (std::size_t k = 0; k < n_tiles; k++)
    {
        // POTRF: Compute Cholesky factor L
        dep_tiles[k * n_tiles + k] =
            hpx::dataflow(tile_policy(k, k), potrf_f, dep_tiles[k * n_tiles + k], std::ref(tiles[k * n_tiles + k]), N);

        for (std::size_t m = k + 1; m < n_tiles; m++)
        {
            // TRSM: Solve X * L^T = A
            dep_tiles[m * n_tiles + k] = hpx::dataflow(
                tile_policy(m, k),
                trsm_f,
                dep_tiles[k * n_tiles + k],  // dep on L
                dep_tiles[m * n_tiles + k],  // dep on A
                std::ref(tiles[k * n_tiles + k]),
                std::ref(tiles[m * n_tiles + k]),
                N,
                N,
                Blas_trans,
                Blas_right);
        }

        for (std::size_t m = k + 1; m < n_tiles; m++)
        {
            // SYRK: A = A - B * B^T
            dep_tiles[m * n_tiles + m] = hpx::dataflow(
                tile_policy(m, m),
                syrk_f,
                dep_tiles[m * n_tiles + m],  // dep on A
                dep_tiles[m * n_tiles + k],  // dep on B
                std::ref(tiles[m * n_tiles + m]),
                std::cref(tiles[m * n_tiles + k]),
                N);

            for (std::size_t n = k + 1; n < m; n++)
            {
                // GEMM: C[m,n] = C[m,n] - A[m,k] * B[n,k]^T
                dep_tiles[m * n_tiles + n] = hpx::dataflow(
                    tile_policy(m, n),
                    gemm_f,
                    dep_tiles[m * n_tiles + k],  // dep on A
                    dep_tiles[n * n_tiles + k],  // dep on B
                    dep_tiles[m * n_tiles + n],  // dep on C
                    std::cref(tiles[m * n_tiles + k]),
                    std::cref(tiles[n * n_tiles + k]),
                    std::ref(tiles[m * n_tiles + n]),
                    N,
                    N,
                    N,
                    Blas_no_trans,
                    Blas_trans);
            }
        }
    }
}

}  // end of namespace cpu

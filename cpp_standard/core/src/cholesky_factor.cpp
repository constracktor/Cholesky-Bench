// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "cholesky_factor.hpp"

#include "adapter_cblas_fp64.hpp"
#include "task_backend.hpp"
#include <cmath>
#include <functional>
#include <future>
#include <iostream>
#include <semaphore>

namespace cpu
{

// Robust integer square root for exact squares
inline std::size_t isqrt_exact(std::size_t x)
{
    return static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(x))));
}

// Tiled Cholesky Algorithm
void right_looking_cholesky_tiled(Variant variant, Tiled_future_matrix &ft_tiles)
{
    // Parameters
    const int N = static_cast<int>(isqrt_exact(ft_tiles[0].get().size()));
    const std::size_t n_tiles = isqrt_exact(ft_tiles.size());
    // Variants
    switch (variant)
    {
            // Asynchronous variants
        case Variant::async_future:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                ft_tiles[k * n_tiles + k] = std_backend::dataflow_on_tile(k, k, f_potrf, ft_tiles[k * n_tiles + k], N);
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    // TRSM:  Solve X * L^T = A
                    ft_tiles[m * n_tiles + k] = std_backend::dataflow_on_tile(
                        m,
                        k,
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
                    // SYRK:  A = A - B * B^T
                    ft_tiles[m * n_tiles + m] = std_backend::dataflow_on_tile(
                        m, m, f_syrk, ft_tiles[m * n_tiles + m], ft_tiles[m * n_tiles + k], N);
                    for (std::size_t n = k + 1; n < m; n++)
                    {
                        // GEMM: C = C - A * B^T
                        ft_tiles[m * n_tiles + n] = std_backend::dataflow_on_tile(
                            m,
                            n,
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
                ft_tiles[k * n_tiles + k] = std_backend::dataflow_on_tile(k, k, f_potrf, ft_tiles[k * n_tiles + k], N);
                // Synchronize
                ft_tiles[k * n_tiles + k].get();

                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    // TRSM:  Solve X * L^T = A
                    ft_tiles[m * n_tiles + k] = std_backend::dataflow_on_tile(
                        m,
                        k,
                        f_trsm,
                        ft_tiles[k * n_tiles + k],
                        ft_tiles[m * n_tiles + k],
                        N,
                        N,
                        Blas_trans,
                        Blas_right);
                }
                // Synchronize
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    ft_tiles[m * n_tiles + k].get();
                }

                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    // SYRK:  A = A - B * B^T
                    ft_tiles[m * n_tiles + m] = std_backend::dataflow_on_tile(
                        m, m, f_syrk, ft_tiles[m * n_tiles + m], ft_tiles[m * n_tiles + k], N);
                    for (std::size_t n = k + 1; n < m; n++)
                    {
                        // GEMM: C = C - A * B^T
                        ft_tiles[m * n_tiles + n] = std_backend::dataflow_on_tile(
                            m,
                            n,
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
                // Synchronize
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

                std_backend::parallel_for(
                    k + 1,
                    n_tiles,
                    [&](std::size_t m)
                    {
                        // TRSM:  Solve X * L^T = A
                        trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                    });

                std_backend::parallel_for(
                    k + 1,
                    n_tiles,
                    [&](std::size_t m)
                    {
                        // trailing update row m, sequential inner sweep
                        for (std::size_t n = k + 1; n <= m; n++)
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
                        }
                    });
            }
            break;
        case Variant::loop_two:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                potrf(tiles[k * n_tiles + k], N);

                std_backend::parallel_for(
                    k + 1,
                    n_tiles,
                    [&](std::size_t m)
                    {
                        // TRSM:  Solve X * L^T = A
                        trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                    });

                std_backend::parallel_for(
                    k + 1,
                    n_tiles,
                    [&](std::size_t m)
                    {
                        // trailing update row m, parallel inner sweep (nested)
                        std_backend::parallel_for(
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

                std_backend::parallel_for(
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
                std_backend::parallel_for(
                    0,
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
        dep_tiles[k * n_tiles + k] = std_backend::dataflow_on_tile(
            k, k, potrf_f, dep_tiles[k * n_tiles + k], std::ref(tiles[k * n_tiles + k]), N);

        for (std::size_t m = k + 1; m < n_tiles; m++)
        {
            // TRSM: Solve X * L^T = A
            dep_tiles[m * n_tiles + k] = std_backend::dataflow_on_tile(
                m,
                k,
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
            dep_tiles[m * n_tiles + m] = std_backend::dataflow_on_tile(
                m,
                m,
                syrk_f,
                dep_tiles[m * n_tiles + m],  // dep on A
                dep_tiles[m * n_tiles + k],  // dep on B
                std::ref(tiles[m * n_tiles + m]),
                std::cref(tiles[m * n_tiles + k]),
                N);

            for (std::size_t n = k + 1; n < m; n++)
            {
                // GEMM: C[m,n] = C[m,n] - A[m,k] * B[n,k]^T
                dep_tiles[m * n_tiles + n] = std_backend::dataflow_on_tile(
                    m,
                    n,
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

void right_looking_cholesky_tiled_naive(Variant variant, Tiled_vector_matrix &tiles)
{
    // Tile parameters
    const int N = static_cast<int>(isqrt_exact(tiles[0].size()));
    const std::size_t n_tiles = isqrt_exact(tiles.size());
    // At most one BLAS call per worker thread at a time, as in the other modes: OpenBLAS has a fixed number of
    // per-call buffers (2 x its NUM_THREADS) and corrupts memory when more threads call it at once. A task takes a
    // slot only around its BLAS call, never while it waits for its inputs.
    std::counting_semaphore<> blas(static_cast<std::ptrdiff_t>(std_backend::thread_count()));

    switch (variant)
    {
        case Variant::async_future_naive:
            {
                // done[i * n_tiles + j]: the last task that wrote tile (i, j); a task waits for the tasks it depends on
                std::vector<std::shared_future<void>> done(n_tiles * n_tiles);
                auto wait = [](const std::shared_future<void> &f)
                {
                    if (f.valid())
                    {
                        f.get();
                    }
                };
                for (std::size_t k = 0; k < n_tiles; k++)
                {
                    // POTRF: Compute Cholesky factor L
                    done[k * n_tiles + k] =
                        std::async(std::launch::async,
                                   [&tiles, &blas, wait, N, k, n_tiles, dep_a = done[k * n_tiles + k]]
                                   {
                                       wait(dep_a);
                                       blas.acquire();
                                       potrf(tiles[k * n_tiles + k], N);
                                       blas.release();
                                   })
                            .share();
                    for (std::size_t m = k + 1; m < n_tiles; m++)
                    {
                        // TRSM: Solve X * L^T = A
                        done[m * n_tiles + k] =
                            std::async(
                                std::launch::async,
                                [&tiles,
                                 &blas,
                                 wait,
                                 N,
                                 k,
                                 m,
                                 n_tiles,
                                 dep_l = done[k * n_tiles + k],
                                 dep_a = done[m * n_tiles + k]]
                                {
                                    wait(dep_l);
                                    wait(dep_a);
                                    blas.acquire();
                                    trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                                    blas.release();
                                })
                                .share();
                    }
                    for (std::size_t m = k + 1; m < n_tiles; m++)
                    {
                        // SYRK: A = A - B * B^T
                        done[m * n_tiles + m] =
                            std::async(std::launch::async,
                                       [&tiles,
                                        &blas,
                                        wait,
                                        N,
                                        k,
                                        m,
                                        n_tiles,
                                        dep_b = done[m * n_tiles + k],
                                        dep_a = done[m * n_tiles + m]]
                                       {
                                           wait(dep_b);
                                           wait(dep_a);
                                           blas.acquire();
                                           syrk(tiles[m * n_tiles + m], tiles[m * n_tiles + k], N);
                                           blas.release();
                                       })
                                .share();
                        for (std::size_t n = k + 1; n < m; n++)
                        {
                            // GEMM: C = C - A * B^T
                            done[m * n_tiles + n] =
                                std::async(
                                    std::launch::async,
                                    [&tiles,
                                     &blas,
                                     wait,
                                     N,
                                     k,
                                     m,
                                     n,
                                     n_tiles,
                                     dep_a = done[m * n_tiles + k],
                                     dep_b = done[n * n_tiles + k],
                                     dep_c = done[m * n_tiles + n]]
                                    {
                                        wait(dep_a);
                                        wait(dep_b);
                                        wait(dep_c);
                                        blas.acquire();
                                        gemm(tiles[m * n_tiles + k],
                                             tiles[n * n_tiles + k],
                                             tiles[m * n_tiles + n],
                                             N,
                                             N,
                                             N,
                                             Blas_no_trans,
                                             Blas_trans);
                                        blas.release();
                                    })
                                    .share();
                        }
                    }
                }
                // Synchronize
                for (const auto &f : done)
                {
                    wait(f);
                }
                break;
            }
        case Variant::sync_future_naive:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                std::async(std::launch::async,
                           [&]
                           {
                               blas.acquire();
                               potrf(tiles[k * n_tiles + k], N);
                               blas.release();
                           })
                    .get();

                // TRSM: Solve X * L^T = A
                std::vector<std::future<void>> phase;
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    phase.push_back(std::async(
                        std::launch::async,
                        [&, m]
                        {
                            blas.acquire();
                            trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                            blas.release();
                        }));
                }
                // Synchronize
                for (auto &f : phase)
                {
                    f.get();
                }
                phase.clear();

                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    // SYRK: A = A - B * B^T
                    phase.push_back(std::async(std::launch::async,
                                               [&, m]
                                               {
                                                   blas.acquire();
                                                   syrk(tiles[m * n_tiles + m], tiles[m * n_tiles + k], N);
                                                   blas.release();
                                               }));
                    for (std::size_t n = k + 1; n < m; n++)
                    {
                        // GEMM: C = C - A * B^T
                        phase.push_back(std::async(std::launch::async,
                                                   [&, m, n]
                                                   {
                                                       blas.acquire();
                                                       gemm(tiles[m * n_tiles + k],
                                                            tiles[n * n_tiles + k],
                                                            tiles[m * n_tiles + n],
                                                            N,
                                                            N,
                                                            N,
                                                            Blas_no_trans,
                                                            Blas_trans);
                                                       blas.release();
                                                   }));
                    }
                }
                // Synchronize
                for (auto &f : phase)
                {
                    f.get();
                }
            }
            break;
        default: std::cout << "Variant not supported.\n"; break;
    }
}

}  // end of namespace cpu

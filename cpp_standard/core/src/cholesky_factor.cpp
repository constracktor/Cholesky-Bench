// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "cholesky_factor.hpp"

#include "adapter_cblas_fp64.hpp"
#include <algorithm>
#include <cmath>
#include <execution>
#include <future>
#include <iostream>
#include <numeric>
#include <semaphore>
#include <thread>
#include <utility>

namespace cpu
{

// Robust integer square root for exact squares
inline std::size_t isqrt_exact(std::size_t x)
{
    return static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(x))));
}

// Tiled Cholesky Algorithm
void right_looking_cholesky_tiled(Variant variant, Tiled_vector_matrix &tiles)
{
    // Tile parameters
    const int N = static_cast<int>(isqrt_exact(tiles[0].size()));
    const std::size_t n_tiles = isqrt_exact(tiles.size());
    // At most one BLAS call per hardware thread at a time in the task modes: OpenBLAS has a fixed number of per-call
    // buffers (2 x its NUM_THREADS) and corrupts memory when more threads call it at once. A task takes a slot only
    // around its BLAS call, never while it waits for its inputs.
    const std::ptrdiff_t blas_slots = std::max<std::ptrdiff_t>(1, std::thread::hardware_concurrency());

    // Variants
    switch (variant)
    {
            // Asynchronous tasks: every task waits on the futures of the tasks it depends on
        case Variant::async_future:
            {
                std::counting_semaphore<> blas(blas_slots);
                // done[i * n_tiles + j]: the last task that wrote tile (i, j)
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
            // Synchronous tasks: barrier after each POTRF, TRSM and SYRK/GEMM phase
        case Variant::sync_future:
            {
                std::counting_semaphore<> blas(blas_slots);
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
            }
            // Fork-join: parallel loop over rows, sequential trailing-update sweep per row
        case Variant::loop_one:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                potrf(tiles[k * n_tiles + k], N);

                // Rows k + 1, ..., n_tiles - 1
                std::vector<std::size_t> rows(n_tiles - k - 1);
                std::iota(rows.begin(), rows.end(), k + 1);

                std::for_each(std::execution::par,
                              rows.begin(),
                              rows.end(),
                              [&](std::size_t m)
                              {
                                  // TRSM:  Solve X * L^T = A
                                  trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                              });

                std::for_each(std::execution::par,
                              rows.begin(),
                              rows.end(),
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
            // Nested fork-join: parallel loop over rows, inner parallel loop over the columns of each row
        case Variant::loop_two:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                potrf(tiles[k * n_tiles + k], N);

                // Rows k + 1, ..., n_tiles - 1
                std::vector<std::size_t> rows(n_tiles - k - 1);
                std::iota(rows.begin(), rows.end(), k + 1);

                std::for_each(std::execution::par,
                              rows.begin(),
                              rows.end(),
                              [&](std::size_t m)
                              {
                                  // TRSM:  Solve X * L^T = A
                                  trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                              });

                std::for_each(std::execution::par,
                              rows.begin(),
                              rows.end(),
                              [&](std::size_t m)
                              {
                                  // Columns k + 1, ..., m of row m
                                  std::vector<std::size_t> cols(m - k);
                                  std::iota(cols.begin(), cols.end(), k + 1);
                                  // trailing update row m, parallel inner sweep (nested)
                                  std::for_each(std::execution::par,
                                                cols.begin(),
                                                cols.end(),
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
            // Flat fork-join: one parallel loop over all (m, n) tiles of the trailing update
        case Variant::loop_flat:
            for (std::size_t k = 0; k < n_tiles; k++)
            {
                // POTRF: Compute Cholesky factor L
                potrf(tiles[k * n_tiles + k], N);

                // Rows k + 1, ..., n_tiles - 1
                std::vector<std::size_t> rows(n_tiles - k - 1);
                std::iota(rows.begin(), rows.end(), k + 1);

                std::for_each(std::execution::par,
                              rows.begin(),
                              rows.end(),
                              [&](std::size_t m)
                              {
                                  // TRSM:  Solve X * L^T = A
                                  trsm(tiles[k * n_tiles + k], tiles[m * n_tiles + k], N, N, Blas_trans, Blas_right);
                              });

                // Collapsed triangular (m, n) iteration space of the trailing update
                std::vector<std::pair<std::size_t, std::size_t>> trailing;
                for (std::size_t m = k + 1; m < n_tiles; m++)
                {
                    for (std::size_t n = k + 1; n <= m; n++)
                    {
                        trailing.emplace_back(m, n);
                    }
                }

                std::for_each(std::execution::par,
                              trailing.begin(),
                              trailing.end(),
                              [&](const std::pair<std::size_t, std::size_t> &mn)
                              {
                                  const std::size_t m = mn.first;
                                  const std::size_t n = mn.second;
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
            }
            break;
        default: std::cout << "Variant not supported.\n"; break;
    }
}

}  // end of namespace cpu

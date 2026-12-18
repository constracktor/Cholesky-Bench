// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "cholesky_factor.hpp"

#include "adapter_cblas_fp64.hpp"
#include "tile_generation.hpp"
#include <cmath>
#include <starpu_mpi.h>
#include <stdexcept>

namespace cpu
{
namespace
{
// StarPU CPU implementations. Tiles are square N x N row-major matrices; buffers[i] is the
// matrix interface of the i-th handle passed to starpu_task_insert (see modes below).
#ifndef DISABLE_COMPUTATION
inline double *tile_ptr(void *buffer) { return reinterpret_cast<double *>(STARPU_MATRIX_GET_PTR(buffer)); }

inline int tile_dim(void *buffer) { return static_cast<int>(STARPU_MATRIX_GET_NX(buffer)); }
#endif

void potrf_cpu(void *buffers[], void *)
{
#ifndef DISABLE_COMPUTATION
    potrf(tile_ptr(buffers[0]), tile_dim(buffers[0]));
#else
    (void) buffers;
#endif
}

void trsm_cpu(void *buffers[], void *)
{
#ifndef DISABLE_COMPUTATION
    const int N = tile_dim(buffers[0]);
    trsm(tile_ptr(buffers[0]), tile_ptr(buffers[1]), N, N, Blas_trans, Blas_right);
#else
    (void) buffers;
#endif
}

void syrk_cpu(void *buffers[], void *)
{
#ifndef DISABLE_COMPUTATION
    syrk(tile_ptr(buffers[1]), tile_ptr(buffers[0]), tile_dim(buffers[0]));
#else
    (void) buffers;
#endif
}

void gemm_cpu(void *buffers[], void *)
{
#ifndef DISABLE_COMPUTATION
    const int N = tile_dim(buffers[0]);
    gemm(tile_ptr(buffers[0]), tile_ptr(buffers[1]), tile_ptr(buffers[2]), N, N, N, Blas_no_trans, Blas_trans);
#else
    (void) buffers;
#endif
}

struct Codelets
{
    starpu_codelet potrf;
    starpu_codelet trsm;
    starpu_codelet syrk;
    starpu_codelet gemm;

    Codelets()
    {
        init(potrf, potrf_cpu, "cholesky_potrf", 1);
        potrf.modes[0] = STARPU_RW;

        init(trsm, trsm_cpu, "cholesky_trsm", 2);
        trsm.modes[0] = STARPU_R;
        trsm.modes[1] = STARPU_RW;

        init(syrk, syrk_cpu, "cholesky_syrk", 2);
        syrk.modes[0] = STARPU_R;
        syrk.modes[1] = STARPU_RW;

        init(gemm, gemm_cpu, "cholesky_gemm", 3);
        gemm.modes[0] = STARPU_R;
        gemm.modes[1] = STARPU_R;
        gemm.modes[2] = STARPU_RW;
    }

    static void init(starpu_codelet &cl, starpu_cpu_func_t func, const char *name, int nbuffers)
    {
        starpu_codelet_init(&cl);
        cl.where = STARPU_CPU;
        cl.cpu_funcs[0] = func;
        cl.nbuffers = nbuffers;
        cl.name = name;
    }
};

// Constructed on first use, after which the codelets are immutable.
Codelets &codelets()
{
    static Codelets cls;
    return cls;
}

// Submit a task through StarPU-MPI. It runs on the rank owning the tile it writes (the RW handle), restricted there
// to the NUMA domain owning tile row `row`; the other ranks only send or receive the tiles it needs.
template <typename... Args>
void insert_task(starpu_codelet *cl, std::size_t row, Args... args)
{
    starpu_task *task = starpu_mpi_task_build(MPI_COMM_WORLD, cl, args..., 0);
    if (task != nullptr)
    {
        placement::place_task(task, row);
        STARPU_CHECK_RETURN_VALUE(starpu_task_submit(task), "starpu_task_submit");
    }
    starpu_mpi_task_post_build(MPI_COMM_WORLD, cl, args..., 0);
}

std::size_t isqrt_exact(std::size_t n)
{
    const std::size_t r = static_cast<std::size_t>(std::sqrt(static_cast<double>(n)) + 0.5);
    if (r * r != n)
    {
        throw std::invalid_argument("size is not a perfect square: " + std::to_string(n));
    }
    return r;
}
}  // namespace

void register_tiles(Tiled_vector_matrix &tiles, Tile_handles &handles, std::size_t tile_size)
{
    const std::size_t n_tiles = isqrt_exact(tiles.size());
    handles.assign(n_tiles * n_tiles, nullptr);
    for (std::size_t i = 0; i < n_tiles; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            const std::size_t idx = i * n_tiles + j;
#ifndef DISABLE_COMPUTATION
            // Tiles not held by this rank get no home memory; StarPU allocates a buffer when one is received
            const bool held = !tiles[idx].empty();
            const uint32_t N = static_cast<uint32_t>(tile_size);
            starpu_matrix_data_register(
                &handles[idx],
                held ? STARPU_MAIN_RAM : -1,
                held ? reinterpret_cast<uintptr_t>(tiles[idx].data()) : 0,
                N,
                N,
                N,
                sizeof(double));
#else
            // tiles are empty in no-op builds; keep only the dependency structure
            (void) tile_size;
            starpu_void_data_register(&handles[idx]);
#endif
            // The tile index is the communication tag
            starpu_mpi_data_register(handles[idx], static_cast<starpu_mpi_tag_t>(idx), placement::owner_rank(i));
        }
    }
}

void submit_right_looking_cholesky(Tile_handles &handles, std::size_t n_tiles)
{
    Codelets &cl = codelets();
    for (std::size_t k = 0; k < n_tiles; k++)
    {
        // POTRF: Compute Cholesky factor L
        insert_task(&cl.potrf, k, STARPU_RW, handles[k * n_tiles + k]);

        for (std::size_t m = k + 1; m < n_tiles; m++)
        {
            // TRSM: Solve X * L^T = A
            insert_task(&cl.trsm, m, STARPU_R, handles[k * n_tiles + k], STARPU_RW, handles[m * n_tiles + k]);
        }

        for (std::size_t m = k + 1; m < n_tiles; m++)
        {
            // SYRK: A = A - B * B^T
            insert_task(&cl.syrk, m, STARPU_R, handles[m * n_tiles + k], STARPU_RW, handles[m * n_tiles + m]);

            for (std::size_t n = k + 1; n < m; n++)
            {
                // GEMM: C = C - A * B^T
                insert_task(&cl.gemm,
                            m,
                            STARPU_R,
                            handles[m * n_tiles + k],
                            STARPU_R,
                            handles[n * n_tiles + k],
                            STARPU_RW,
                            handles[m * n_tiles + n]);
            }
        }
    }
}

void submit_right_looking_cholesky_sync(Tile_handles &handles, std::size_t n_tiles)
{
    Codelets &cl = codelets();
    for (std::size_t k = 0; k < n_tiles; k++)
    {
        // POTRF: Compute Cholesky factor L
        insert_task(&cl.potrf, k, STARPU_RW, handles[k * n_tiles + k]);
        starpu_mpi_wait_for_all(MPI_COMM_WORLD);

        for (std::size_t m = k + 1; m < n_tiles; m++)
        {
            // TRSM: Solve X * L^T = A
            insert_task(&cl.trsm, m, STARPU_R, handles[k * n_tiles + k], STARPU_RW, handles[m * n_tiles + k]);
        }
        starpu_mpi_wait_for_all(MPI_COMM_WORLD);

        for (std::size_t m = k + 1; m < n_tiles; m++)
        {
            // SYRK: A = A - B * B^T
            insert_task(&cl.syrk, m, STARPU_R, handles[m * n_tiles + k], STARPU_RW, handles[m * n_tiles + m]);

            for (std::size_t n = k + 1; n < m; n++)
            {
                // GEMM: C = C - A * B^T
                insert_task(&cl.gemm,
                            m,
                            STARPU_R,
                            handles[m * n_tiles + k],
                            STARPU_R,
                            handles[n * n_tiles + k],
                            STARPU_RW,
                            handles[m * n_tiles + n]);
            }
        }
        starpu_mpi_wait_for_all(MPI_COMM_WORLD);
    }
}

void unregister_tiles(Tile_handles &handles, std::size_t n_tiles)
{
    for (std::size_t i = 0; i < n_tiles; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            starpu_data_unregister(handles[i * n_tiles + j]);
            handles[i * n_tiles + j] = nullptr;
        }
    }
}

}  // end of namespace cpu

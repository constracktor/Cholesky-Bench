// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "tile_generation.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <starpu_mpi.h>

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

#ifndef DISABLE_COMPUTATION
namespace
{
struct GenTile
{
    Tiled_vector_matrix *matrix;
    std::size_t row, col, tile_size, n_tiles;
};

void gen_tile_cpu(void *[], void *cl_arg)
{
    const auto *t = static_cast<const GenTile *>(cl_arg);
    (*t->matrix)[t->row * t->n_tiles + t->col] = gen_tile(t->row, t->col, t->tile_size, t->n_tiles);
}
}  // namespace
#endif

Tiled_vector_matrix gen_tiled_matrix(std::size_t problem_size, std::size_t n_tiles, bool owner_placed)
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
    // One StarPU task per tile. With owner placement it runs on the worker that owns the tile; StarPU binds its
    // workers to cores, so the first touch puts the pages in the owner's NUMA domain. Otherwise the scheduler
    // chooses the worker.
    starpu_codelet cl;
    starpu_codelet_init(&cl);
    cl.where = STARPU_CPU;
    cl.cpu_funcs[0] = gen_tile_cpu;
    cl.nbuffers = 0;
    cl.name = "gen_tile";
    std::vector<GenTile> args;
    args.reserve(n_tiles * (n_tiles + 1) / 2);  // the tasks point into this vector
    for (std::size_t i = 0; i < n_tiles; i++)
    {
        for (std::size_t j = 0; j <= i; j++)
        {
            // Each rank generates only its own tiles
            if (placement::owner_rank(i) != starpu_mpi_world_rank())
            {
#ifdef ENABLE_VALIDATION
                // rank 0 collects the whole factor for the residual check
                if (starpu_mpi_world_rank() == 0)
                {
                    tiled_matrix[i * n_tiles + j].resize(tile_size * tile_size);
                }
#endif
                continue;
            }
            args.push_back({ &tiled_matrix, i, j, tile_size, n_tiles });
            starpu_task *task = starpu_task_create();
            task->cl = &cl;
            task->cl_arg = &args.back();
            if (owner_placed)
            {
                task->execute_on_a_specific_worker = 1;
                task->workerid = placement::owner_worker(i, j);
            }
            STARPU_CHECK_RETURN_VALUE(starpu_task_submit(task), "starpu_task_submit");
        }
    }
    starpu_task_wait_for_all();
#endif

    return tiled_matrix;
}

namespace placement
{
namespace
{
struct Domain
{
    std::vector<int> workers;
    std::vector<std::uint32_t> mask;  // bitmap of the workers, as starpu_task::workerids
};

std::vector<Domain> domains;

constexpr int mask_word_bits = 32;  // bits per word of starpu_task::workerids

// Whether tasks are restricted to the NUMA domain of the tile they write (--placement owner)
bool owner_placed_tasks = true;

// NUMA node of every worker, found by probe_node; -1 if StarPU could not tell
std::vector<int> node_of_worker;

// Runs on every CPU worker: StarPU reports the NUMA node of a page this worker allocated and touched itself, which
// is the node the worker sits on (first touch)
void probe_node(void *)
{
    char *page = static_cast<char *>(std::aligned_alloc(4096, 4096));
    page[0] = 1;
    const long nodes = starpu_get_memory_location_bitmap(page, 4096);
    node_of_worker[starpu_worker_get_id()] = nodes > 0 ? std::countr_zero(static_cast<unsigned long>(nodes)) : -1;
    std::free(page);
}

int n_ranks = 1;

// Index of a tile row among the rows of its owner rank
std::size_t local_row(std::size_t row) { return row / static_cast<std::size_t>(n_ranks); }

const Domain &domain_of_tile(std::size_t row)
{
    return domains[local_row(row) % domains.size()];  // domains is never empty
}
}  // namespace

int owner_rank(std::size_t row) { return static_cast<int>(row % static_cast<std::size_t>(n_ranks)); }

void init()
{
    n_ranks = starpu_mpi_world_size();
    const int n = std::max(static_cast<int>(starpu_cpu_worker_get_count()), 1);
    node_of_worker.assign(starpu_worker_get_count(), 0);
    starpu_execute_on_each_worker(probe_node, nullptr, STARPU_CPU);
    // One NUMA domain if StarPU could not tell the node of some worker
    const bool known =
        std::all_of(node_of_worker.begin(), node_of_worker.begin() + n, [](int node) { return node >= 0; });
    std::map<int, std::vector<int>> by_node;
    for (int w = 0; w < n; ++w)
    {
        by_node[known ? node_of_worker[w] : 0].push_back(w);
    }
    const std::size_t words = (static_cast<std::size_t>(n) + mask_word_bits - 1) / mask_word_bits;
    domains.clear();
    for (auto &[node, workers] : by_node)
    {
        Domain d;
        d.workers = std::move(workers);
        d.mask.assign(words, 0);
        for (int w : d.workers)
        {
            d.mask[w / mask_word_bits] |= std::uint32_t{ 1 } << (w % mask_word_bits);
        }
        domains.push_back(std::move(d));
    }
}

int owner_worker(std::size_t row, std::size_t col)
{
    const Domain &d = domain_of_tile(row);
    return d.workers[(col + local_row(row) / domains.size()) % d.workers.size()];
}

void set_placement(bool owner_placed) { owner_placed_tasks = owner_placed; }

void place_task(starpu_task *task, std::size_t row)
{
    if (!owner_placed_tasks)
    {
        return;
    }
    // The mask is owned by this module and outlives every task.
    const Domain &d = domain_of_tile(row);
    task->workerids = const_cast<std::uint32_t *>(d.mask.data());
    task->workerids_len = static_cast<unsigned>(d.mask.size());
}

}  // namespace placement

// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "cholesky_factor.hpp"

#include "adapter_cblas_fp64.hpp"
#include "tile_generation.hpp"
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <ttg.h>
#include <ttg/util/multiindex.h>
#include <tuple>
#include <utility>
#include <vector>

// Sending a tile to another rank: the length travels as metadata, the doubles as one contiguous block.
template <>
struct ttg::SplitMetadataDescriptor<std::vector<double>>
{
    std::size_t get_metadata(const std::vector<double> &t) { return t.size(); }

    auto get_data(std::vector<double> &t)
    {
        return std::array<ttg::iovec, 1>{ { { t.size() * sizeof(double), t.data() } } };
    }

    auto create_from_metadata(const std::size_t &size) { return std::vector<double>(size); }
};

namespace cpu
{

namespace
{

// A tile is a row-major N×N block, as produced by gen_tile() and consumed by the BLAS wrappers.
using Tile = std::vector<double>;

// Task identifiers
using Key1 = ttg::MultiIndex<1>;  // POTRF(k)
using Key2 = ttg::MultiIndex<2>;  // TRSM(m,k) / SYRK(k,m) / result
using Key3 = ttg::MultiIndex<3>;  // GEMM(m,n,k)

// Integer square root for exact squares.
inline std::size_t isqrt_exact(std::size_t x)
{
    return static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(x))));
}

// Source task (one per rank, key: rank): sends every lower-triangular tile of the rank to the first task that uses it.
auto make_load(Tiled_vector_matrix &tiles,
               const std::size_t nt,
               ttg::Edge<Key1, Tile> &to_potrf,
               ttg::Edge<Key2, Tile> &to_trsm,
               ttg::Edge<Key2, Tile> &to_syrk,
               ttg::Edge<Key3, Tile> &to_gemm)
{
    auto f =
        [&tiles,
         nt](const Key1 &key,
             std::tuple<ttg::Out<Key1, Tile>, ttg::Out<Key2, Tile>, ttg::Out<Key2, Tile>, ttg::Out<Key3, Tile>> &out)
    {
        for (std::size_t i = 0; i < nt; ++i)
        {
            if (tile_owner(i) != static_cast<int>(key[0]))
            {
                continue;
            }
            for (std::size_t j = 0; j <= i; ++j)
            {
                // Move the tile into the graph; the result task moves the factor back into the same slot.
                Tile &tile = tiles[i * nt + j];
                if (i == 0 && j == 0)
                {
                    ttg::send<0>(Key1{ 0 }, std::move(tile), out);  // POTRF(0)
                }
                else if (i == j)
                {
                    ttg::send<2>(Key2{ 0, i }, std::move(tile), out);  // SYRK(0, i) starts the update chain
                }
                else if (j == 0)
                {
                    ttg::send<1>(Key2{ i, 0 }, std::move(tile), out);  // TRSM(i, 0)
                }
                else
                {
                    ttg::send<3>(Key3{ i, j, 0 }, std::move(tile), out);  // GEMM(i, j, 0) starts the update chain
                }
            }
        }
    };
    return ttg::make_tt<Key1>(
        f,
        ttg::edges(),
        ttg::edges(to_potrf, to_trsm, to_syrk, to_gemm),
        "Load Matrix",
        {},
        { "POTRF", "TRSM", "SYRK", "GEMM" });
}

// POTRF: factorize the diagonal tile, then feed the TRSM of every tile below it.
auto make_potrf(const std::size_t nt,
                const int N,
                ttg::Edge<Key1, Tile> &input,          // from load / the last SYRK of the tile
                ttg::Edge<Key2, Tile> &output_trsm,    // to TRSM
                ttg::Edge<Key2, Tile> &output_result)  // to result
{
    auto f = [=](const Key1 &key, Tile &&tile_kk, std::tuple<ttg::Out<Key2, Tile>, ttg::Out<Key2, Tile>> &out)
    {
        const std::size_t K = key[0];
        potrf(tile_kk, N);

        std::vector<Key2> keylist;  // TRSM(m, K) for every m below the diagonal
        keylist.reserve(nt - K);
        for (std::size_t m = K + 1; m < nt; ++m)
        {
            keylist.push_back(Key2{ m, K });
        }
        ttg::broadcast<0, 1>(std::make_tuple(Key2{ K, K }, keylist), std::move(tile_kk), out);
    };
    return ttg::make_tt(
        f,
        ttg::edges(input),
        ttg::edges(output_result, output_trsm),
        "POTRF",
        { "tile_kk" },
        { "output_result", "output_trsm" });
}

// TRSM: solve an off-diagonal tile against the diagonal factor, then feed the SYRK and GEMMs that use it.
auto make_trsm(const std::size_t nt,
               const int N,
               ttg::Edge<Key2, Tile> &input_kk,       // from POTRF
               ttg::Edge<Key2, Tile> &input_mk,       // from load / the last GEMM of the tile
               ttg::Edge<Key2, Tile> &output_diag,    // to SYRK
               ttg::Edge<Key3, Tile> &output_row,     // to GEMM (left operand)
               ttg::Edge<Key3, Tile> &output_col,     // to GEMM (right operand)
               ttg::Edge<Key2, Tile> &output_result)  // to result
{
    auto f =
        [=](const Key2 &key,
            const Tile &tile_kk,
            Tile &&tile_mk,
            std::tuple<ttg::Out<Key2, Tile>, ttg::Out<Key2, Tile>, ttg::Out<Key3, Tile>, ttg::Out<Key3, Tile>> &out)
    {
        const std::size_t M = key[0];
        const std::size_t K = key[1];

        // Solve X * L_kk^T = A_mk
        trsm(tile_kk, tile_mk, N, N, Blas_trans, Blas_right);

        std::vector<Key3> keylist_row;  // GEMM(M, n, K) for K < n < M
        keylist_row.reserve(M - K);
        std::vector<Key3> keylist_col;  // GEMM(m, M, K) for m > M
        keylist_col.reserve(nt - M - 1);
        for (std::size_t n = K + 1; n < M; ++n)
        {
            keylist_row.push_back(Key3{ M, n, K });
        }
        for (std::size_t m = M + 1; m < nt; ++m)
        {
            keylist_col.push_back(Key3{ m, M, K });
        }

        ttg::broadcast<0, 1, 2, 3>(
            std::make_tuple(key, Key2{ K, M }, keylist_row, keylist_col), std::move(tile_mk), out);
    };
    return ttg::make_tt(
        f,
        ttg::edges(input_kk, input_mk),
        ttg::edges(output_result, output_diag, output_row, output_col),
        "TRSM",
        { "tile_kk", "tile_mk" },
        { "output_result", "output_diag", "output_row", "output_col" });
}

// SYRK: A_mm -= L_mk * L_mk^T. The diagonal tile travels down a chain over k; the last update hands it to POTRF.
auto make_syrk(const int N,
               ttg::Edge<Key2, Tile> &input_mk,      // from TRSM
               ttg::Edge<Key2, Tile> &input_kk,      // from load / the previous SYRK
               ttg::Edge<Key1, Tile> &output_potrf,  // to POTRF
               ttg::Edge<Key2, Tile> &output_syrk)   // to the next SYRK
{
    auto f = [=](const Key2 &key,
                 const Tile &tile_mk,
                 Tile &&tile_kk,
                 std::tuple<ttg::Out<Key1, Tile>, ttg::Out<Key2, Tile>> &out)
    {
        const std::size_t K = key[0];
        const std::size_t M = key[1];

        syrk(tile_kk, tile_mk, N);

        if (M == K + 1)
        {
            ttg::send<0>(Key1{ K + 1 }, std::move(tile_kk), out);  // fully updated: factorize next
        }
        else
        {
            ttg::send<1>(Key2{ K + 1, M }, std::move(tile_kk), out);  // next update
        }
    };
    return ttg::make_tt(
        f,
        ttg::edges(input_mk, input_kk),
        ttg::edges(output_potrf, output_syrk),
        "SYRK",
        { "tile_mk", "tile_kk" },
        { "output_potrf", "output_syrk" });
}

// GEMM: A_mn -= L_mk * L_nk^T. The tile travels down a chain over k; the last update hands it to its TRSM.
auto make_gemm(const int N,
               ttg::Edge<Key3, Tile> &input_mk,     // from TRSM (row)
               ttg::Edge<Key3, Tile> &input_nk,     // from TRSM (column)
               ttg::Edge<Key3, Tile> &input_mn,     // from load / the previous GEMM
               ttg::Edge<Key2, Tile> &output_trsm,  // to TRSM
               ttg::Edge<Key3, Tile> &output_gemm)  // to the next GEMM
{
    auto f = [=](const Key3 &key,
                 const Tile &tile_mk,
                 const Tile &tile_nk,
                 Tile &&tile_mn,
                 std::tuple<ttg::Out<Key2, Tile>, ttg::Out<Key3, Tile>> &out)
    {
        const std::size_t M = key[0];
        const std::size_t Ncol = key[1];
        const std::size_t K = key[2];
        assert(M != Ncol && M > K && Ncol > K);

        gemm(tile_mk, tile_nk, tile_mn, N, N, N, Blas_no_trans, Blas_trans);

        if (Ncol == K + 1)
        {
            ttg::send<0>(Key2{ M, Ncol }, std::move(tile_mn), out);  // fully updated: solve next
        }
        else
        {
            ttg::send<1>(Key3{ M, Ncol, K + 1 }, std::move(tile_mn), out);  // next update
        }
    };
    return ttg::make_tt(
        f,
        ttg::edges(input_mk, input_nk, input_mn),
        ttg::edges(output_trsm, output_gemm),
        "GEMM",
        { "input_mk", "input_nk", "input_mn" },
        { "output_trsm", "output_gemm" });
}

// Sink task: moves each finished tile back into the flat storage.
auto make_result(Tiled_vector_matrix &tiles, const std::size_t nt, ttg::Edge<Key2, Tile> &result)
{
    auto f = [&tiles, nt](const Key2 &key, Tile &&tile, std::tuple<> &out)
    {
        (void) out;
        tiles[key[0] * nt + key[1]] = std::move(tile);
    };
    return ttg::make_tt(f, ttg::edges(result), ttg::edges(), "Result", { "result" }, {});
}

}  // namespace

double right_looking_cholesky_tiled_ttg(Tiled_vector_matrix &tiles, const int N)
{
    const std::size_t n_tiles = isqrt_exact(tiles.size());

    // An edge may have several producers: the load task and the chain task feed the same input.
    ttg::Edge<Key1, Tile> syrk_potrf("syrk_potrf");
    ttg::Edge<Key2, Tile> result("result"), potrf_trsm("potrf_trsm"), trsm_syrk("trsm_syrk"), gemm_trsm("gemm_trsm"),
        syrk_syrk("syrk_syrk");
    ttg::Edge<Key3, Tile> gemm_gemm("gemm_gemm"), trsm_gemm_row("trsm_gemm_row"), trsm_gemm_col("trsm_gemm_col");

    auto op_load = make_load(tiles, n_tiles, syrk_potrf, gemm_trsm, syrk_syrk, gemm_gemm);
    auto op_potrf = make_potrf(n_tiles, N, syrk_potrf, potrf_trsm, result);
    auto op_trsm = make_trsm(n_tiles, N, potrf_trsm, gemm_trsm, trsm_syrk, trsm_gemm_row, trsm_gemm_col, result);
    auto op_syrk = make_syrk(N, trsm_syrk, syrk_syrk, syrk_potrf, syrk_syrk);
    auto op_gemm = make_gemm(N, trsm_gemm_row, trsm_gemm_col, gemm_gemm, gemm_trsm, gemm_gemm);
    auto op_result = make_result(tiles, n_tiles, result);

    // Each task runs on the rank that owns the tile it writes; TTG moves the tiles between ranks along the edges.
    op_load->set_keymap([](const Key1 &key) { return static_cast<int>(key[0]); });
    op_potrf->set_keymap([](const Key1 &key) { return tile_owner(key[0]); });
    op_trsm->set_keymap([](const Key2 &key) { return tile_owner(key[0]); });
    op_syrk->set_keymap([](const Key2 &key) { return tile_owner(key[1]); });
    op_gemm->set_keymap([](const Key3 &key) { return tile_owner(key[0]); });
#ifdef ENABLE_VALIDATION
    op_result->set_keymap([](const Key2 &) { return 0; });  // the residual is computed on rank 0
#else
    op_result->set_keymap([](const Key2 &key) { return tile_owner(key[0]); });
#endif

    auto connected = ttg::make_graph_executable(op_load.get());
    assert(connected);
    (void) connected;

    // Time only the asynchronous factorization (invoke -> fence), not the graph construction above.
    // make_graph_executable and fence both synchronize all ranks, so the time covers the factorization on all ranks.
    auto start = std::chrono::high_resolution_clock::now();
    ttg::execute();
    op_load->invoke(Key1{ static_cast<std::size_t>(ttg::default_execution_context().rank()) });
    ttg::fence();
    auto stop = std::chrono::high_resolution_clock::now();
    return (stop - start).count() / 1e9;
}

namespace
{

// Barrier-synchronized variant: edge-less tasks that work directly on the shared tile storage. The caller runs
// one phase (all POTRF, TRSM or update tasks of a step) at a time and fences in between.
auto make_potrf_sync(Tiled_vector_matrix &tiles, const std::size_t nt, const int N)
{
    auto f = [&tiles, nt, N](const Key1 &key, std::tuple<> &out)
    {
        (void) out;
        potrf(tiles[key[0] * nt + key[0]], N);
    };
    return ttg::make_tt<Key1>(f, ttg::edges(), ttg::edges(), "POTRF sync");
}

auto make_trsm_sync(Tiled_vector_matrix &tiles, const std::size_t nt, const int N)
{
    auto f = [&tiles, nt, N](const Key2 &key, std::tuple<> &out)
    {
        (void) out;
        const std::size_t M = key[0];
        const std::size_t K = key[1];
        trsm(tiles[K * nt + K], tiles[M * nt + K], N, N, Blas_trans, Blas_right);
    };
    return ttg::make_tt<Key2>(f, ttg::edges(), ttg::edges(), "TRSM sync");
}

auto make_syrk_sync(Tiled_vector_matrix &tiles, const std::size_t nt, const int N)
{
    auto f = [&tiles, nt, N](const Key2 &key, std::tuple<> &out)
    {
        (void) out;
        const std::size_t M = key[0];
        const std::size_t K = key[1];
        syrk(tiles[M * nt + M], tiles[M * nt + K], N);
    };
    return ttg::make_tt<Key2>(f, ttg::edges(), ttg::edges(), "SYRK sync");
}

auto make_gemm_sync(Tiled_vector_matrix &tiles, const std::size_t nt, const int N)
{
    auto f = [&tiles, nt, N](const Key3 &key, std::tuple<> &out)
    {
        (void) out;
        const std::size_t M = key[0];
        const std::size_t Ncol = key[1];
        const std::size_t K = key[2];
        gemm(tiles[M * nt + K], tiles[Ncol * nt + K], tiles[M * nt + Ncol], N, N, N, Blas_no_trans, Blas_trans);
    };
    return ttg::make_tt<Key3>(f, ttg::edges(), ttg::edges(), "GEMM sync");
}

}  // namespace

double right_looking_cholesky_tiled_ttg_sync(Tiled_vector_matrix &tiles)
{
    const std::size_t n_tiles = isqrt_exact(tiles.size());
    const int N = static_cast<int>(isqrt_exact(tiles[0].size()));

    auto op_potrf = make_potrf_sync(tiles, n_tiles, N);
    auto op_trsm = make_trsm_sync(tiles, n_tiles, N);
    auto op_syrk = make_syrk_sync(tiles, n_tiles, N);
    auto op_gemm = make_gemm_sync(tiles, n_tiles, N);

    for (auto *op : { static_cast<ttg::TTBase *>(op_potrf.get()),
                      static_cast<ttg::TTBase *>(op_trsm.get()),
                      static_cast<ttg::TTBase *>(op_syrk.get()),
                      static_cast<ttg::TTBase *>(op_gemm.get()) })
    {
        const bool connected = ttg::make_graph_executable(op);
        assert(connected);
        (void) connected;
    }

    // Time the execution only, not the graph construction above.
    auto start = std::chrono::high_resolution_clock::now();
    ttg::execute();
    const bool root = (ttg::default_execution_context().rank() == 0);
    for (std::size_t k = 0; k < n_tiles; k++)
    {
        // POTRF: Compute Cholesky factor L
        if (root)
        {
            op_potrf->invoke(Key1{ k });
        }
        // Synchronize
        ttg::fence();

        // TRSM:  Solve X * L^T = A
        if (root)
        {
            for (std::size_t m = k + 1; m < n_tiles; m++)
            {
                op_trsm->invoke(Key2{ m, k });
            }
        }
        // Synchronize
        ttg::fence();

        if (root)
        {
            for (std::size_t m = k + 1; m < n_tiles; m++)
            {
                // SYRK:  A = A - B * B^T
                op_syrk->invoke(Key2{ m, k });
                for (std::size_t n = k + 1; n < m; n++)
                {
                    // GEMM: C = C - A * B^T
                    op_gemm->invoke(Key3{ m, n, k });
                }
            }
        }
        // Synchronize
        ttg::fence();
    }
    auto stop = std::chrono::high_resolution_clock::now();
    return (stop - start).count() / 1e9;
}

}  // end of namespace cpu

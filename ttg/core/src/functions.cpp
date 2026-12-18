// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "functions.hpp"

#include "cholesky_factor.hpp"

namespace cpu
{

double cholesky_flow(Tiled_vector_matrix &tiled_matrix, int tile_size)
{
    // Cholesky decomposition: K = L * L^T (the timing is done inside, graph construction excluded)
    return right_looking_cholesky_tiled_ttg(tiled_matrix, tile_size);
}

double cholesky_flow_sync(Tiled_vector_matrix &tiled_matrix)
{
    return right_looking_cholesky_tiled_ttg_sync(tiled_matrix);
}

}  // end of namespace cpu

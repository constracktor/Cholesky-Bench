// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "functions.hpp"
#include "tile_generation.hpp"
#ifdef ENABLE_VALIDATION
#include "validate.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <starpu.h>
#include <starpu_mpi.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
// "--name value" or "--name=value" for every name in `known`; -h/--help prints `usage`.
// Any other argument, a missing value or a repeated option ends the program.
std::map<std::string, std::string>
parse_args(int argc, char *argv[], const std::vector<std::string> &known, const std::string &usage)
{
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        const std::string name = arg.substr(0, arg.find('='));
        std::string error;
        if (arg == "-h" || arg == "--help")
        {
            std::cout << "Usage: " << argv[0] << " " << usage << "\n";
            std::exit(0);
        }
        if (std::find(known.begin(), known.end(), name) == known.end())
        {
            error = arg.rfind("--", 0) == 0 ? "Unknown option: " + name : "Unexpected argument: '" + arg + "'";
        }
        else if (name == arg && i + 1 >= argc)
        {
            error = "Missing value for " + name;
        }
        else if (args.count(name))
        {
            error = "Repeated option: " + name;
        }
        if (!error.empty())
        {
            std::cerr << error << std::endl;
            std::exit(1);
        }
        args[name] = name == arg ? argv[++i] : arg.substr(name.size() + 1);
    }
    return args;
}

// Positive integer (0 too if allow_zero), whole string, at most 2^40; anything else ends the program.
std::size_t to_size(const std::map<std::string, std::string> &args,
                    const std::string &name,
                    std::size_t fallback,
                    bool allow_zero = false)
{
    const auto it = args.find(name);
    if (it == args.end())
    {
        return fallback;
    }
    const std::string &val = it->second;
    std::size_t pos = 0, value = 0;
    try
    {
        value = std::stoull(val, &pos);
    }
    catch (const std::exception &)
    { }
    if (pos == 0 || pos != val.size() || !std::isdigit(static_cast<unsigned char>(val[0]))
        || (value == 0 && !allow_zero) || value > (std::size_t(1) << 40))
    {
        std::cerr << "Invalid value for " << name << ": '" << val << "'" << std::endl;
        std::exit(1);
    }
    return value;
}
}  // namespace

int main(int argc, char *argv[])
{
    ///////////////////////////////////////////////////////////////////////////
    // cmdline arguments
    const auto args = parse_args(
        argc,
        argv,
        { "--loop", "--size_start", "--size_stop", "--tiles_start", "--tiles_stop", "--threads", "--placement" },
        "[--loop N] [--size_start N] [--size_stop N] [--tiles_start N] [--tiles_stop N] "
        "[--threads N] [--placement owner|none]");
    const std::size_t LOOP = to_size(args, "--loop", 1);

    const std::size_t START_SIZE = to_size(args, "--size_start", 32);
    const std::size_t STOP_SIZE = to_size(args, "--size_stop", 128);
    const std::size_t STEP_SIZE = 2;

    const std::size_t START_TILES = to_size(args, "--tiles_start", 16);
    const std::size_t STOP_TILES = to_size(args, "--tiles_stop", 32);
    const std::size_t STEP_TILES = 2;

    const std::size_t nthreads = to_size(args, "--threads", 0, true);  // 0: let the runtime decide

    // Tile/task placement: owner (tiles generated on and tasks restricted to the NUMA domain of the tile owner) or none
    const std::string PLACEMENT = args.count("--placement") ? args.at("--placement") : "owner";
    if (PLACEMENT != "owner" && PLACEMENT != "none")
    {
        std::cerr << "Unknown --placement '" << PLACEMENT << "' (expected owner or none)" << std::endl;
        return 1;
    }
    const bool OWNER_PLACED = PLACEMENT == "owner";

    ///////////////////////////////////////////////////////////////////////////
    // Initialize StarPU: CPU workers only. The scheduler is chosen via the
    // STARPU_SCHED environment variable (default: lws).
    // The submitting (main) thread gets a core of its own: with all cores occupied by workers it is starved and
    // task submission becomes the bottleneck. StarPU then uses one worker less than the cores it may use.
    // Only done for larger thread counts (with few workers it would leave none or too few).
    // This default can be overridden via the environment (STARPU_MAIN_THREAD_BIND).
    if (nthreads == 0 ? std::thread::hardware_concurrency() >= 8 : nthreads >= 8)
    {
        setenv("STARPU_MAIN_THREAD_BIND", "1", 0);
    }
    starpu_conf conf;
    starpu_conf_init(&conf);
    conf.ncuda = 0;
    conf.nopencl = 0;
    if (nthreads > 0)
    {
        conf.ncpus = static_cast<int>(nthreads);
    }
    // StarPU-MPI initializes MPI as well; tiles are distributed over the ranks (see placement)
    STARPU_CHECK_RETURN_VALUE(starpu_mpi_init_conf(&argc, &argv, 1, MPI_COMM_WORLD, &conf), "starpu_mpi_init_conf");
    const int rank = starpu_mpi_world_rank();
    placement::init();
    placement::set_placement(OWNER_PLACED);

    // STARPU_NCPU in the environment overrides --threads, so always report the actual worker count.
    const std::size_t reported_threads = static_cast<std::size_t>(starpu_cpu_worker_get_count());
    if (rank == 0)
    {
        std::cout << "[starpu] scheduler=" << starpu_sched_get_sched_policy()->policy_name
                  << " workers=" << reported_threads << " ranks=" << starpu_mpi_world_size()
                  << " placement=" << PLACEMENT << std::endl;
    }

    // nothing to run if no size in the range is divisible by a tile count in the range
    bool any_combination = false;
    for (std::size_t n_tiles = START_TILES; n_tiles <= STOP_TILES; n_tiles = n_tiles * STEP_TILES)
    {
        for (std::size_t size = START_SIZE; size <= STOP_SIZE; size = size * STEP_SIZE)
        {
            any_combination = any_combination || (size >= n_tiles && size % n_tiles == 0);
        }
    }
    if (!any_combination)
    {
        std::cerr << "No problem size in the range is divisible by a tile count in the range" << std::endl;
        starpu_mpi_shutdown();
        return 1;
    }

    // print and write results (rank 0 only)
    bool HEADER_FLAG = true;
    std::string runtime_file_path = "runtimes_starpu_cholesky_";
    if (START_TILES != STOP_TILES)
    {
        runtime_file_path += std::string("tile_");
    }
    if (START_SIZE != STOP_SIZE)
    {
        runtime_file_path += std::string("size_");
    }
    if (!OWNER_PLACED)
    {
        runtime_file_path += std::string("noplace_");
    }
    runtime_file_path += std::to_string(LOOP) + std::string(".txt");
    std::ofstream runtime_file;
    if (rank == 0)
    {
        runtime_file.open(runtime_file_path, std::ios_base::app);
    }

    for (std::size_t n_tiles = START_TILES; n_tiles <= STOP_TILES; n_tiles = n_tiles * STEP_TILES)
    {
        for (std::size_t size = START_SIZE; size <= STOP_SIZE; size = size * STEP_SIZE)
        {
            for (std::size_t l = 0; l < LOOP; l++)
            {
                if (size < n_tiles || size % n_tiles != 0)
                {
                    continue;
                }
                // header for output file
                std::string header = "threads;problem_size;tile_size;n_tiles";
                // runtime config and values
                std::string values = std::to_string(reported_threads);
                values += std::string(";") + std::to_string(size);
                values += std::string(";") + std::to_string(size / n_tiles);
                values += std::string(";") + std::to_string(n_tiles);
#ifdef ENABLE_VALIDATION
                // Relative residual ||A - L L^T||_F / ||A||_F
                constexpr double residual_tol = 1e-10;
                auto report_residual = [&](const std::string &mode, double residual)
                {
                    std::cout << "[validate] mode=" << mode << " size=" << size << " n_tiles=" << n_tiles
                              << " residual=" << residual << std::endl;
                    if (!(residual <= residual_tol))  // catches NaN too
                    {
                        std::cerr << "Validation warning: variant '" << mode << "' residual " << residual
                                  << " exceeds tolerance " << residual_tol << " (size=" << size
                                  << ", n_tiles=" << n_tiles << ")" << std::endl;
                    }
                };
#endif
                ///////////////////////////////////////////////////////////////////////////
                // StarPU sequential task flow (asynchronous)
                {
                    auto tiled_matrix = gen_tiled_matrix(size, n_tiles, OWNER_PLACED);
                    auto cholesky_cpu = cpu::cholesky_stf(tiled_matrix, size / n_tiles);

                    header += ";stf";
                    values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                    if (rank == 0)
                    {
                        double residual = cpu::cholesky_residual(size, n_tiles, tiled_matrix);
                        report_residual("stf", residual);
                    }
#endif
                }
                ///////////////////////////////////////////////////////////////////////////
                // StarPU sequential task flow with a barrier after each phase (single rank only)
                if (starpu_mpi_world_size() == 1)
                {
                    auto tiled_matrix = gen_tiled_matrix(size, n_tiles, OWNER_PLACED);
                    auto cholesky_cpu = cpu::cholesky_stf(tiled_matrix, size / n_tiles, true);

                    header += ";stf_sync";
                    values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                    if (rank == 0)
                    {
                        double residual = cpu::cholesky_residual(size, n_tiles, tiled_matrix);
                        report_residual("stf_sync", residual);
                    }
#endif
                }
                ///////////////////////////////////////////////////////////////////////////
                if (rank != 0)
                {
                    continue;
                }
                // print/write header only once
                if (HEADER_FLAG)
                {
                    HEADER_FLAG = false;
                    std::cout << header << std::endl;
                    runtime_file << header << std::endl;
                }
                // print/write runtimes
                std::cout << values << std::endl;
                runtime_file << values << std::endl;
            }
        }
    }

    runtime_file.close();

    starpu_mpi_shutdown();
    return 0;
}

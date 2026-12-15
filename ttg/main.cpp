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
#include <hwloc.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <ttg.h>
#include <vector>

namespace
{
std::size_t physical_core_count()
{
    hwloc_topology_t topo;
    hwloc_topology_init(&topo);
    hwloc_topology_load(topo);
    int cores = hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_CORE);
    hwloc_topology_destroy(topo);
    return (cores > 0) ? static_cast<std::size_t>(cores) : 1;
}

// Minimal command-line lookup accepting both "--name value" and "--name=value".
// Returns nullptr if the option is absent.
const char *find_arg(int argc, char **argv, const std::string &name)
{
    const char *found = nullptr;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        const char *value = nullptr;
        if (arg == name)
        {
            if (i + 1 >= argc)
            {
                std::cerr << "Missing value for " << name << std::endl;
                std::exit(1);
            }
            value = argv[i + 1];
        }
        else if (arg.size() > name.size() && arg.compare(0, name.size(), name) == 0 && arg[name.size()] == '=')
        {
            value = argv[i] + name.size() + 1;
        }
        if (value)
        {
            if (found)
            {
                std::cerr << "Repeated option " << name << std::endl;
                std::exit(1);
            }
            found = value;
        }
    }
    return found;
}

std::size_t arg_value(int argc, char **argv, const std::string &name, std::size_t fallback, bool allow_zero = false)
{
    const char *value = find_arg(argc, argv, name);
    if (!value)
    {
        return fallback;
    }
    const std::string text = value;
    try
    {
        std::size_t pos = 0;
        auto result = static_cast<std::size_t>(std::stoull(text, &pos));
        if ((result == 0 && !allow_zero) || result > (std::size_t(1) << 40) || pos != text.size()
            || !std::isdigit(static_cast<unsigned char>(text[0])))
        {
            throw std::invalid_argument("not a valid integer");
        }
        return result;
    }
    catch (const std::exception &)
    {
        std::cerr << "Invalid value for " << name << ": '" << text << "'" << std::endl;
        std::exit(1);
    }
}
}  // namespace

int main(int argc, char *argv[])
{
    ///////////////////////////////////////////////////////////////////////////
    // cmdline arguments
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help")
        {
            std::cout << "Usage: " << argv[0]
                      << " [--loop N] [--size_start N] [--size_stop N] [--tiles_start N] [--tiles_stop N] [--threads N]"
                         " [--placement interleave|none]\n";
            return 0;
        }
    }
    const std::size_t LOOP = arg_value(argc, argv, "--loop", 1);

    const std::size_t START_SIZE = arg_value(argc, argv, "--size_start", 32);
    const std::size_t STOP_SIZE = arg_value(argc, argv, "--size_stop", 128);
    const std::size_t STEP_SIZE = 2;

    const std::size_t START_TILES = arg_value(argc, argv, "--tiles_start", 16);
    const std::size_t STOP_TILES = arg_value(argc, argv, "--tiles_stop", 32);
    const std::size_t STEP_TILES = 2;

    const std::size_t nthreads = arg_value(argc, argv, "--threads", 0, true);  // 0: let the runtime decide

    // Tile memory placement: interleave (tile pages spread over all NUMA nodes) or none (pages stay on the NUMA node
    // of the generating thread)
    const char *placement_arg = find_arg(argc, argv, "--placement");
    const std::string PLACEMENT = placement_arg ? placement_arg : "interleave";
    if (PLACEMENT != "interleave" && PLACEMENT != "none")
    {
        std::cerr << "Unknown --placement '" << PLACEMENT << "' (expected interleave or none)" << std::endl;
        return 1;
    }
    const bool INTERLEAVE = PLACEMENT == "interleave";

    // Pass all other args to TTG's parser.
    static const std::vector<std::string> own_args = { "--threads",     "--loop",       "--size_start", "--size_stop",
                                                       "--tiles_start", "--tiles_stop", "--placement" };
    std::vector<char *> ttg_argv = { argv[0] };
    for (int i = 1; i < argc; ++i)
    {
        const std::string name = std::string(argv[i]).substr(0, std::string(argv[i]).find('='));
        if (std::find(own_args.begin(), own_args.end(), name) != own_args.end())
        {
            if (name == argv[i])
            {
                ++i;  // skip the value
            }
        }
        else
        {
            ttg_argv.push_back(argv[i]);
        }
    }
    ttg_argv.push_back(nullptr);  // PaRSEC and MPI walk argv until they find a null pointer
    int ttg_argc = static_cast<int>(ttg_argv.size()) - 1;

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
        return 1;
    }

    // Bind PaRSEC's worker threads to physical cores (PaRSEC requires opt-in; an explicit setting wins).
    setenv("PARSEC_MCA_bind_threads", "1", 0);

    ttg::initialize(ttg_argc, ttg_argv.data(), nthreads > 0 ? static_cast<int>(nthreads) : -1);
    const bool is_root = (ttg::default_execution_context().rank() == 0);

    // Report the workers PaRSEC actually started (PARSEC_MCA settings may override --threads)
    std::size_t reported_threads = 0;
    {
        auto *context = ttg::default_execution_context().impl().context();
        for (int vp = 0; vp < context->nb_vp; ++vp)
        {
            reported_threads += static_cast<std::size_t>(context->virtual_processes[vp]->nb_cores);
        }
    }
    if (reported_threads == 0)
    {
        reported_threads = (nthreads > 0) ? nthreads : physical_core_count();
    }
    if (is_root)
    {
        std::cout << "[ttg] workers=" << reported_threads << " placement=" << PLACEMENT << std::endl;
    }

    // print and write results
    bool HEADER_FLAG = true;
    std::string runtime_file_path = "runtimes_ttg_cholesky_";
    if (START_TILES != STOP_TILES)
    {
        runtime_file_path += std::string("tile_");
    }
    if (START_SIZE != STOP_SIZE)
    {
        runtime_file_path += std::string("size_");
    }
    if (!INTERLEAVE)
    {
        runtime_file_path += std::string("noplace_");
    }
    runtime_file_path += std::to_string(LOOP) + std::string(".txt");
    std::ofstream runtime_file;
    if (is_root)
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
                // TTG dataflow (asynchronous)
                {
                    auto tiled_matrix = gen_tiled_matrix(size, n_tiles, INTERLEAVE);
                    auto cholesky_cpu = cpu::cholesky_flow(tiled_matrix);

                    header += ";flow";
                    values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                    double residual = cpu::cholesky_residual(size, n_tiles, tiled_matrix);
                    if (is_root)
                    {
                        report_residual("flow", residual);
                    }
#endif
                }
                ///////////////////////////////////////////////////////////////////////////
                // TTG tasks with a fence after each phase
                {
                    auto tiled_matrix = gen_tiled_matrix(size, n_tiles, INTERLEAVE);
                    auto cholesky_cpu = cpu::cholesky_flow_sync(tiled_matrix);

                    header += ";flow_sync";
                    values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                    double residual = cpu::cholesky_residual(size, n_tiles, tiled_matrix);
                    if (is_root)
                    {
                        report_residual("flow_sync", residual);
                    }
#endif
                }
                ///////////////////////////////////////////////////////////////////////////
                // print/write header only once
                if (is_root)
                {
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
    }

    if (is_root)
    {
        runtime_file.close();
    }

    ttg::finalize();
    return 0;
}

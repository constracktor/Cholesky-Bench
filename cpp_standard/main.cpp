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
#include <fstream>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace
{

// Minimal command-line parser. Accepts both
// "--key value" and "--key=value" spellings for the options below.
struct Options
{
    std::size_t loop = 1;
    std::size_t size_start = 32;
    std::size_t size_stop = 128;
    std::size_t tiles_start = 16;
    std::size_t tiles_stop = 32;
};

[[noreturn]] void usage_and_exit(const char *prog, int code)
{
    (code == 0 ? std::cout : std::cerr)
        << "Usage: " << prog << " [options]\n"
        << "  --loop=N          Number of repetitions (default 1)\n"
        << "  --size_start=N    Start problem size (default 32)\n"
        << "  --size_stop=N     Stop problem size (default 128)\n"
        << "  --tiles_start=N   Start tiles per dimension (default 16)\n"
        << "  --tiles_stop=N    Stop tiles per dimension (default 32)\n";
    std::exit(code);
}

std::size_t parse_size(const std::string &key, const std::string &val, const char *prog)
{
    try
    {
        std::size_t pos = 0;
        auto value = static_cast<std::size_t>(std::stoull(val, &pos));
        if (value == 0 || value > (std::size_t(1) << 40) || pos != val.size()
            || !std::isdigit(static_cast<unsigned char>(val[0])))
        {
            throw std::invalid_argument("zero");
        }
        return value;
    }
    catch (const std::exception &)
    {
        std::cerr << "Invalid value for --" << key << ": '" << val << "'\n";
        usage_and_exit(prog, 1);
    }
}

Options parse_args(int argc, char *argv[])
{
    Options opt;
    std::vector<std::string> seen;
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help")
        {
            usage_and_exit(argv[0], 0);
        }
        if (arg.rfind("--", 0) != 0)
        {
            std::cerr << "Unexpected argument: '" << arg << "'\n";
            usage_and_exit(argv[0], 1);
        }
        // Split "--key=value"; otherwise consume the next argv as the value.
        std::string key, val;
        auto eq = arg.find('=');
        if (eq != std::string::npos)
        {
            key = arg.substr(2, eq - 2);
            val = arg.substr(eq + 1);
        }
        else
        {
            key = arg.substr(2);
            if (i + 1 >= argc)
            {
                std::cerr << "Missing value for --" << key << "\n";
                usage_and_exit(argv[0], 1);
            }
            val = argv[++i];
        }
        if (std::find(seen.begin(), seen.end(), key) != seen.end())
        {
            std::cerr << "Repeated option: --" << key << "\n";
            usage_and_exit(argv[0], 1);
        }
        seen.push_back(key);

        if (key == "loop")
        {
            opt.loop = parse_size(key, val, argv[0]);
        }
        else if (key == "size_start")
        {
            opt.size_start = parse_size(key, val, argv[0]);
        }
        else if (key == "size_stop")
        {
            opt.size_stop = parse_size(key, val, argv[0]);
        }
        else if (key == "tiles_start")
        {
            opt.tiles_start = parse_size(key, val, argv[0]);
        }
        else if (key == "tiles_stop")
        {
            opt.tiles_stop = parse_size(key, val, argv[0]);
        }
        else
        {
            std::cerr << "Unknown option: --" << key << "\n";
            usage_and_exit(argv[0], 1);
        }
    }
    return opt;
}

}  // namespace

int main(int argc, char *argv[])
{
    ///////////////////////////////////////////////////////////////////////////
    // cmdline arguments
    const Options opt = parse_args(argc, argv);
    ///////////////////////////////////////////////////////////////////////////
    // configuration
    const std::size_t LOOP = opt.loop;

    const std::size_t START_SIZE = opt.size_start;
    const std::size_t STOP_SIZE = opt.size_stop;
    const std::size_t STEP_SIZE = 2;

    const std::size_t START_TILES = opt.tiles_start;
    const std::size_t STOP_TILES = opt.tiles_stop;
    const std::size_t STEP_TILES = 2;

    // The task modes start one std::async task per tile operation (one OS thread each with libstdc++); above this
    // many tiles they are skipped ("nan")
    constexpr std::size_t MAX_TASK_TILES = 128;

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

    // print and write results
    bool HEADER_FLAG = true;
    std::string runtime_file_path = "runtimes_cpp_standard_cholesky_";
    if (START_TILES != STOP_TILES)
    {
        runtime_file_path += std::string("tile_");
    }
    if (START_SIZE != STOP_SIZE)
    {
        runtime_file_path += std::string("size_");
    }
    runtime_file_path += std::to_string(LOOP) + std::string(".txt");
    std::ofstream runtime_file;
    runtime_file.open(runtime_file_path, std::ios_base::app);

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
                // std::thread::hardware_concurrency() counts all hardware threads of the machine, not the affinity mask
                std::string values = std::to_string(std::thread::hardware_concurrency());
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
                // tasks ("nan" when skipped or when the system refuses to create another thread)
                std::vector<std::string> task_modes = { "async_future", "sync_future" };
                for (const auto &mode : task_modes)
                {
                    header += ";" + mode;
                    if (n_tiles > MAX_TASK_TILES)
                    {
                        values += ";nan";
                        continue;
                    }
                    try
                    {
                        auto tiled_matrix = gen_tiled_matrix(size, n_tiles);
                        auto cholesky_cpu = cpu::cholesky(tiled_matrix, mode);

                        values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                        double residual = cpu::cholesky_residual(size, n_tiles, tiled_matrix);
                        report_residual(mode, residual);
#endif
                    }
                    catch (const std::system_error &)
                    {
                        values += ";nan";
                    }
                    catch (const std::bad_alloc &)
                    {
                        values += ";nan";
                    }
                }
                ///////////////////////////////////////////////////////////////////////////
                // loops
                std::vector<std::string> loop_modes = { "loop_one", "loop_two", "loop_flat" };
                for (const auto &mode : loop_modes)
                {
                    auto tiled_matrix = gen_tiled_matrix(size, n_tiles);
                    auto cholesky_cpu = cpu::cholesky(tiled_matrix, mode);

                    header += ";" + mode;
                    values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                    double residual = cpu::cholesky_residual(size, n_tiles, tiled_matrix);
                    report_residual(mode, residual);
#endif
                }
                ///////////////////////////////////////////////////////////////////////////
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
    return 0;
}

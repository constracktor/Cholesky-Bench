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
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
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
    const auto args =
        parse_args(argc,
                   argv,
                   { "--loop", "--size_start", "--size_stop", "--tiles_start", "--tiles_stop" },
                   "[--loop N] [--size_start N] [--size_stop N] [--tiles_start N] [--tiles_stop N]");
    ///////////////////////////////////////////////////////////////////////////
    // configuration
    const std::size_t LOOP = to_size(args, "--loop", 1);

    const std::size_t START_SIZE = to_size(args, "--size_start", 32);
    const std::size_t STOP_SIZE = to_size(args, "--size_stop", 128);
    const std::size_t STEP_SIZE = 2;

    const std::size_t START_TILES = to_size(args, "--tiles_start", 16);
    const std::size_t STOP_TILES = to_size(args, "--tiles_stop", 32);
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

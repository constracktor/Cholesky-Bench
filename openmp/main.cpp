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
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
// Positive integer, whole string; anything else ends the program.
std::size_t parse_size(const std::string &key, const std::string &val)
{
    try
    {
        std::size_t pos = 0;
        auto value = static_cast<std::size_t>(std::stoull(val, &pos));
        if (value == 0 || value > (std::size_t(1) << 40) || pos != val.size()
            || !std::isdigit(static_cast<unsigned char>(val[0])))
        {
            throw std::invalid_argument("not a positive integer");
        }
        return value;
    }
    catch (const std::exception &)
    {
        std::cerr << "Invalid value for --" << key << ": '" << val << "'" << std::endl;
        std::exit(1);
    }
}
}  // namespace

int main(int argc, char *argv[])
{
    ///////////////////////////////////////////////////////////////////////////
    // cmdline arguments
    std::size_t loop = 1;
    std::size_t size_start = 32, size_stop = 128;
    std::size_t tiles_start = 16, tiles_stop = 32;
    const std::vector<std::string> modes = { "for_collapse", "for_naive", "task_naive",
                                             "task_depend",  "task_prio", "task_domain" };
    bool modes_given = false;
    std::string only_modes;

    std::vector<std::string> seen;
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help")
        {
            std::cout
                << "Usage: " << argv[0]
                << " [--loop N] [--size_start N] [--size_stop N] [--tiles_start N] [--tiles_stop N] [--modes a,b]\n";
            return 0;
        }
        if (arg.rfind("--", 0) != 0)
        {
            std::cerr << "Unexpected argument: '" << arg << "'" << std::endl;
            return 1;
        }
        // "--key=value" or "--key value"
        std::string key = arg.substr(2), val;
        auto eq = key.find('=');
        if (eq != std::string::npos)
        {
            val = key.substr(eq + 1);
            key = key.substr(0, eq);
        }
        else
        {
            if (i + 1 >= argc)
            {
                std::cerr << "Missing value for --" << key << std::endl;
                return 1;
            }
            val = argv[++i];
        }
        if (std::find(seen.begin(), seen.end(), key) != seen.end())
        {
            std::cerr << "Repeated option: --" << key << std::endl;
            return 1;
        }
        seen.push_back(key);

        if (key == "loop")
        {
            loop = parse_size(key, val);
        }
        else if (key == "size_start")
        {
            size_start = parse_size(key, val);
        }
        else if (key == "size_stop")
        {
            size_stop = parse_size(key, val);
        }
        else if (key == "tiles_start")
        {
            tiles_start = parse_size(key, val);
        }
        else if (key == "tiles_stop")
        {
            tiles_stop = parse_size(key, val);
        }
        else if (key == "modes")
        {
            modes_given = true;
            only_modes = std::string(",") + val + ",";
        }
        else
        {
            std::cerr << "Unknown option: --" << key << std::endl;
            return 1;
        }
    }
    if (modes_given)
    {
        // every comma-separated name must be a known mode
        std::size_t begin = 1;
        while (begin < only_modes.size())
        {
            const std::size_t end = only_modes.find(',', begin);
            const std::string name = only_modes.substr(begin, end - begin);
            if (std::find(modes.begin(), modes.end(), name) == modes.end())
            {
                std::cerr << "Unknown mode '" << name << "' in --modes" << std::endl;
                return 1;
            }
            begin = end + 1;
        }
    }
    ///////////////////////////////////////////////////////////////////////////
    // configuration
    const std::size_t LOOP = loop;

    const std::size_t START_SIZE = size_start;
    const std::size_t STOP_SIZE = size_stop;
    const std::size_t STEP_SIZE = 2;

    const std::size_t START_TILES = tiles_start;
    const std::size_t STOP_TILES = tiles_stop;
    const std::size_t STEP_TILES = 2;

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
    std::string runtime_file_path = "runtimes_openmp_cholesky_";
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
                std::string values = std::to_string(omp_get_max_threads());
                values += std::string(";") + std::to_string(size);
                values += std::string(";") + std::to_string(size / n_tiles);
                values += std::string(";") + std::to_string(n_tiles);
                ///////////////////////////////////////////////////////////////////////////
                for (const auto &mode : modes)
                {
                    if (!only_modes.empty() && only_modes.find("," + mode + ",") == std::string::npos)
                    {
                        continue;
                    }
                    auto tiled_matrix = gen_tiled_matrix(size, n_tiles, mode == "task_domain");
                    auto cholesky_cpu = cpu::cholesky(tiled_matrix, mode);

                    header += ";" + mode;
                    values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                    // Validate by computing relative residual ||A - L L^T||_F / ||A||_F
                    constexpr double residual_tol = 1e-10;
                    const double residual = cpu::cholesky_residual(size, n_tiles, tiled_matrix);
                    std::cout << "[validate] mode=" << mode << " size=" << size << " n_tiles=" << n_tiles
                              << " residual=" << residual << std::endl;
                    if (!(residual <= residual_tol))  // catches NaN too
                    {
                        std::cerr << "Validation warning: variant '" << mode << "' residual " << residual
                                  << " exceeds tolerance " << residual_tol << " (size=" << size
                                  << ", n_tiles=" << n_tiles << ")" << std::endl;
                    }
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

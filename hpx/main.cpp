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
#include <cctype>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <hpx/hpx_main.hpp>
#include <hpx/runtime_distributed.hpp>
#include <iostream>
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
    using namespace hpx::program_options;
    options_description opts;
    opts.add_options()("loop", value<std::string>()->default_value("1"), "Number of repetitions")(
        "size_start", value<std::string>()->default_value("32"), "Start problem size")(
        "size_stop", value<std::string>()->default_value("128"), "Stop problem size")(
        "tiles_start", value<std::string>()->default_value("16"), "Start tiles per dimension")(
        "tiles_stop", value<std::string>()->default_value("32"), "Stop tiles per dimension")(
        "placement", value<std::string>()->default_value("owner"), "Task/tile placement: owner or none")(
        "help,h", "Print the options");
    variables_map vm;
    try
    {
        // no abbreviations: --lo must not match --loop
        store(command_line_parser(argc, argv)
                  .options(opts)
                  .style(command_line_style::default_style & ~command_line_style::allow_guessing)
                  .run(),
              vm);
        notify(vm);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Invalid command line: " << e.what() << std::endl;
        return 1;
    }
    if (vm.count("help"))
    {
        std::cout << opts << std::endl;
        return 0;
    }
    ///////////////////////////////////////////////////////////////////////////
    // configuration
    const std::size_t LOOP = parse_size("loop", vm["loop"].as<std::string>());
    const std::string PLACEMENT = vm["placement"].as<std::string>();
    if (PLACEMENT != "owner" && PLACEMENT != "none")
    {
        std::cerr << "Unknown --placement '" << PLACEMENT << "' (expected owner or none)" << std::endl;
        return 1;
    }
    const bool OWNER_PLACED = PLACEMENT == "owner";
    set_tile_placement(OWNER_PLACED);
    const bool SINGLE_LOCALITY = hpx::get_num_localities(hpx::launch::sync) == 1;

    const std::size_t START_SIZE = parse_size("size_start", vm["size_start"].as<std::string>());
    const std::size_t STOP_SIZE = parse_size("size_stop", vm["size_stop"].as<std::string>());
    const std::size_t STEP_SIZE = 2;

    const std::size_t START_TILES = parse_size("tiles_start", vm["tiles_start"].as<std::string>());
    const std::size_t STOP_TILES = parse_size("tiles_stop", vm["tiles_stop"].as<std::string>());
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
    std::string runtime_file_path = "runtimes_hpx_cholesky_";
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
                std::string values = std::to_string(hpx::get_num_worker_threads());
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
                // futurized: async_future runs on all localities, the other modes on one only
                std::vector<std::string> f_modes = { "async_future" };
                if (SINGLE_LOCALITY)
                {
                    f_modes.push_back("sync_future");
                }
                for (const auto &mode : f_modes)
                {
                    Tiled_vector_matrix L;
                    auto cholesky_cpu = cpu::cholesky_future(size, n_tiles, mode, OWNER_PLACED, L);

                    header += ";" + mode;
                    values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                    double residual = cpu::cholesky_residual(size, n_tiles, L);
                    report_residual(mode, residual);
#endif
                }
                ///////////////////////////////////////////////////////////////////////////
                // loop
                std::vector<std::string> loop_modes;
                if (SINGLE_LOCALITY)
                {
                    loop_modes = { "loop_one", "loop_two", "loop_flat" };
                }
                for (const auto &mode : loop_modes)
                {
                    auto tiled_matrix = gen_tiled_matrix(size, n_tiles);
                    auto cholesky_cpu = cpu::cholesky_loop(tiled_matrix, mode);

                    header += ";" + mode;
                    values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                    double residual = cpu::cholesky_residual(size, n_tiles, tiled_matrix);
                    report_residual(mode, residual);
#endif
                }
                ///////////////////////////////////////////////////////////////////////////
                // void-futures: tile data comes from gen_tiled_matrix (generated on the
                // owner threads unless --placement=none); only the dependency-future matrix is variant-specific.
                if (SINGLE_LOCALITY)
                {
                    auto tiles = gen_tiled_matrix(size, n_tiles, OWNER_PLACED);
                    auto dep_tiles = gen_void_tiled_matrix(n_tiles);
                    auto cholesky_cpu = cpu::cholesky_void(tiles, dep_tiles);

                    header += ";async_void";
                    values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                    double residual = cpu::cholesky_residual(size, n_tiles, tiles);
                    report_residual("async_void", residual);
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

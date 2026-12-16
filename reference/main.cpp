// Copyright (c) 2026 Alexander Strack
//
// SPDX-License-Identifier: BSL-1.0
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "functions.hpp"
#include "matrix_generation.hpp"
#ifdef ENABLE_VALIDATION
#include "validate.hpp"
#endif
#ifdef ENABLE_PLASMA
#include <plasma.h>
#endif
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <omp.h>
#include <stdexcept>
#include <string>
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
                   { "--loop", "--size_start", "--size_stop", "--plasma_nb", "--tiles_start", "--tiles_stop" },
                   "[--loop N] [--size_start N] [--size_stop N] [--plasma_nb N]");
    const std::size_t plasma_nb = to_size(args, "--plasma_nb", 512);  // PLASMA tile size (only used with ENABLE_PLASMA)
    if (plasma_nb > 65'536)
    {
        std::cerr << "Invalid value for --plasma_nb: '" << plasma_nb << "' (at most 65536)" << std::endl;
        return 1;
    }
    to_size(args, "--tiles_start", 1);  // accepted and ignored: no tiling axis
    to_size(args, "--tiles_stop", 1);
    ///////////////////////////////////////////////////////////////////////////
    // configuration
    const std::size_t LOOP = to_size(args, "--loop", 1);

    const std::size_t START_SIZE = to_size(args, "--size_start", 32);
    const std::size_t STOP_SIZE = to_size(args, "--size_stop", 128);
    const std::size_t STEP_SIZE = 2;

    // print and write results
    bool HEADER_FLAG = true;
    std::string runtime_file_path = "runtimes_reference_cholesky_";
    if (START_SIZE != STOP_SIZE)
    {
        runtime_file_path += std::string("size_");
    }
#ifdef ENABLE_PLASMA
    // PLASMA's tile size is not part of the output columns: results for another nb go to their own file
    if (plasma_nb != 512)
    {
        runtime_file_path += std::string("nb") + std::to_string(plasma_nb) + std::string("_");
    }
#endif
    runtime_file_path += std::to_string(LOOP) + std::string(".txt");
    std::ofstream runtime_file;
    runtime_file.open(runtime_file_path, std::ios_base::app);

#ifdef ENABLE_PLASMA
    if (plasma_init() != 0)
    {
        throw std::runtime_error("plasma_init() failed");
    }
    // Fixed tile size instead of PLASMA's built-in tuning table (nb=256 for dpotrf).
    if (plasma_set(PlasmaTuning, PlasmaDisabled) != PlasmaSuccess
        || plasma_set(PlasmaNb, static_cast<int>(plasma_nb)) != PlasmaSuccess)
    {
        throw std::runtime_error("plasma_set(PlasmaNb) failed");
    }
#endif

    for (std::size_t size = START_SIZE; size <= STOP_SIZE; size = size * STEP_SIZE)
    {
        for (std::size_t l = 0; l < LOOP; l++)
        {
            std::string header = "threads;problem_size;tile_size;n_tiles";
            std::string values = std::to_string(omp_get_max_threads());
            values += std::string(";") + std::to_string(size);
            values += std::string(";") + std::to_string(size);
            values += std::string(";") + std::to_string(1);
            ///////////////////////////////////////////////////////////////////
            // Reference modes:
            std::vector<std::string> modes = {};
#ifdef ENABLE_LAPACKE
            modes.push_back("lapacke");
#endif
#ifdef ENABLE_PLASMA
            modes.push_back("plasma");
#endif

            for (const auto &mode : modes)
            {
                header += ";" + mode;
                std::size_t mode_size = size;

                // PLASMA's triangular descriptor allocation overflows int32 for
                // N>65280 with nb=256 or 512. Clamp to 65280 for sizes in (65280, 65536].
                if (mode == "plasma" && mode_size > 65'280 && mode_size <= 65'536)
                {
                    mode_size = 65'280;
                }

                std::vector<double> matrix = gen_matrix(mode_size);
                // NaN guard
                double cholesky_cpu = std::numeric_limits<double>::quiet_NaN();
                try
                {
                    cholesky_cpu = cpu::cholesky(matrix, mode_size, mode);
                }
                catch (const std::exception &e)
                {
                    std::cerr << "Error: variant '" << mode << "' failed at size=" << mode_size << ": " << e.what()
                              << ". Recording NaN and continuing." << std::endl;
                    values += ";nan";
                    continue;
                }

                values += ";" + std::to_string(cholesky_cpu);

#ifdef ENABLE_VALIDATION
                // Validate by computing relative residual ||A - L L^T||_F / ||A||_F
                constexpr double residual_tol = 1e-10;
                const double residual = cpu::cholesky_residual(mode_size, matrix);
                std::cout << "[validate] mode=" << mode << " size=" << mode_size << " residual=" << residual
                          << std::endl;
                if (!(residual <= residual_tol))  // catches NaN too
                {
                    std::cerr << "Validation warning: variant '" << mode << "' residual " << residual
                              << " exceeds tolerance " << residual_tol << " (size=" << mode_size << ")" << std::endl;
                }
#endif
            }
            ///////////////////////////////////////////////////////////////////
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

    runtime_file.close();

#ifdef ENABLE_PLASMA
    plasma_finalize();
#endif

    return 0;
}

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
    std::size_t plasma_nb = 512;  // PLASMA tile size (only used when built with ENABLE_PLASMA; 512 is the default)

    std::vector<std::string> seen;
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help")
        {
            std::cout << "Usage: " << argv[0] << " [--loop N] [--size_start N] [--size_stop N] [--plasma_nb N]\n";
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
        else if (key == "plasma_nb")
        {
            plasma_nb = parse_size(key, val);
            if (plasma_nb > 65'536)
            {
                std::cerr << "Invalid value for --plasma_nb: '" << val << "' (at most 65536)" << std::endl;
                return 1;
            }
        }
        else if (key == "tiles_start" || key == "tiles_stop")
        {
            parse_size(key, val);  // accepted and ignored: no tiling axis
        }
        else
        {
            std::cerr << "Unknown option: --" << key << std::endl;
            return 1;
        }
    }
    ///////////////////////////////////////////////////////////////////////////
    // configuration
    const std::size_t LOOP = loop;

    const std::size_t START_SIZE = size_start;
    const std::size_t STOP_SIZE = size_stop;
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
                // N>65280 with the default nb=256. Clamp to 65280 for sizes in (65280, 65536].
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

#!/bin/bash
# Usage: compile.sh
#
# CMake project options can be overridden via environment variables
# (defaults match the project's CMakeLists.txt defaults):
#   ENABLE_MKL          ON|OFF  (default OFF) - link Intel oneMKL instead of OpenBLAS
#   ENABLE_VALIDATION   ON|OFF  (default OFF) - residual check after each factorization
#   DISABLE_COMPUTATION ON|OFF  (default OFF) - replace BLAS/tile-gen with no-ops
#
# Examples:
#   ./compile.sh
#   ENABLE_MKL=ON ./compile.sh
#   ENABLE_VALIDATION=ON ./compile.sh
#   DISABLE_COMPUTATION=ON ./compile.sh
################################################################################
set -e # Exit immediately if a command exits with a non-zero status.

################################################################################
# CMake project options (env-var overridable; defaults match CMakeLists.txt)
################################################################################
: "${ENABLE_MKL:=OFF}"
: "${ENABLE_VALIDATION:=OFF}"
: "${DISABLE_COMPUTATION:=OFF}"

for var in ENABLE_MKL ENABLE_VALIDATION DISABLE_COMPUTATION; do
  case "${!var}" in
  ON | OFF) ;;
  *)
    echo "Error: $var must be ON or OFF (got '${!var}')." >&2
    exit 1
    ;;
  esac
done

if [[ "$ENABLE_VALIDATION" == "ON" && "$DISABLE_COMPUTATION" == "ON" ]]; then
  echo "Error: ENABLE_VALIDATION and DISABLE_COMPUTATION are mutually exclusive:" >&2
  echo "       residual validation needs a real factorization to check against." >&2
  exit 1
fi

################################################################################
# Configurations
################################################################################
if command -v spack &>/dev/null; then
  echo "Spack command found. Loading libraries."
  # Get current hostname
  HOSTNAME=$(hostname -s)

  if [[ "$HOSTNAME" == "ipvs-epyc1" ]]; then
    module load gcc/14.2.0
    export CC=gcc
    export CXX=g++
    spack load --first openmpi@5.0.5%gcc@14.2.0
    spack load --first boost@1.86.0%gcc@14.2.0 +serialization
    spack load --first openblas@0.3.28%gcc@14.2.0 threads=none

  elif [[ "$HOSTNAME" == "nasrin0" || "$HOSTNAME" == "nasrin1" ]]; then
    module load gcc/14.2.0
    spack load --first openmpi@5.0.5%gcc@14.2.0 arch=linux-almalinux9-zen2
    spack load --first boost@1.86.0%gcc@14.2.0 +serialization arch=linux-almalinux9-zen3
    spack load --first openblas@0.3.28%gcc@14.2.0 arch=linux-almalinux9-zen3 threads=none

  else
    echo "Hostname is $HOSTNAME — no action taken."
  fi
else
  echo "Spack command not found. Exiting."
fi

################################################################################
# Compile code
################################################################################
rm -rf build && mkdir build && cd build

echo "CMake options:"
echo "  ENABLE_MKL          = $ENABLE_MKL"
echo "  ENABLE_VALIDATION   = $ENABLE_VALIDATION"
echo "  DISABLE_COMPUTATION = $DISABLE_COMPUTATION"

cmake -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_MKL="$ENABLE_MKL" \
  -DENABLE_VALIDATION="$ENABLE_VALIDATION" \
  -DDISABLE_COMPUTATION="$DISABLE_COMPUTATION" \
  -DCMAKE_DISABLE_FIND_PACKAGE_Doxygen=ON \
  -DBUILD_TESTING=OFF ..
make -j
cd ..

# Example
# ./build/cholesky_ttg \
# --threads 128 \
# --loop 1 \
# --size_start 65536 \
# --size_stop 65536 \
# --tiles_start 64 \
# --tiles_stop 64

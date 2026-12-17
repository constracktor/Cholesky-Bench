#!/usr/bin/env bash
# Checks that all runtime directories follow the conventions of the root README.
# Run from anywhere: ./scripts/check_consistency.sh
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

TILED="openmp hpx cpp_standard starpu ttg"
ALL="$TILED reference"
fail=0

check() { # description, command...
  local desc="$1"
  shift
  if ! "$@" >/dev/null 2>&1; then
    echo "FAIL: $desc"
    fail=1
  fi
}

for r in $ALL; do
  if [ ! -d "$r" ]; then
    echo "FAIL: directory $r is missing"
    fail=1
    continue
  fi
  # build and run scripts
  check "$r/run.sh: SBATCH resources" \
    bash -c "grep -Eq '^#SBATCH --nodes=1\$' $r/run.sh && grep -Eq '^#SBATCH --ntasks=1\$' $r/run.sh && grep -Eq '^#SBATCH --cpus-per-task=128\$' $r/run.sh && grep -Eq '^#SBATCH --time=144:00:00\$' $r/run.sh && grep -Eq '^#SBATCH --exclusive\$' $r/run.sh"
  check "$r/run.sh: job name and logs use 'cholesky_$r'" \
    bash -c "grep -Eq '^#SBATCH --job-name=cholesky_$r\$' $r/run.sh && grep -Eq '^#SBATCH --output=logs/cholesky_${r}_%j.out\$' $r/run.sh && grep -Eq '^#SBATCH --error=logs/cholesky_${r}_%j.err\$' $r/run.sh"
  check "$r/run.sh: starts build/cholesky_$r" grep -Eq "build/cholesky_$r\"? " "$r/run.sh"
  check "$r/CMakeLists.txt: CMake 3.23 and C++20" \
    bash -c "grep -q 'cmake_minimum_required(VERSION 3.23)' $r/CMakeLists.txt && grep -q 'CMAKE_CXX_STANDARD 20' $r/CMakeLists.txt"
  check "$r/CMakeLists.txt: executable cholesky_$r" grep -q "add_executable(cholesky_$r " "$r/CMakeLists.txt"
  check "$r/compile.sh: Release build, GCC 16.2.0, OpenBLAS develop e4a2fad" \
    bash -c "grep -q 'CMAKE_BUILD_TYPE=Release' $r/compile.sh && grep -q 'gcc@16.2.0' $r/compile.sh && grep -q 'openblas@git.e4a2fad16213d5b69f0aa36e9b9bf220edc7f17f=develop' $r/compile.sh"
  check "$r/compile.sh: ENABLE_MKL and ENABLE_VALIDATION" \
    bash -c "grep -q 'ENABLE_MKL' $r/compile.sh && grep -q 'ENABLE_VALIDATION' $r/compile.sh"
  # driver
  check "$r/main.cpp: result file runtimes_${r}_cholesky_" grep -q "runtimes_${r}_cholesky_" "$r/main.cpp"
  check "$r/main.cpp: result header" grep -q 'threads;problem_size;tile_size;n_tiles' "$r/main.cpp"
  check "$r/main.cpp: size and tile ranges double each step" grep -q 'STEP_SIZE = 2' "$r/main.cpp"
  check "$r/main.cpp: validation tolerance 1e-10" grep -q 'residual_tol = 1e-10' "$r/main.cpp"
  check "$r/main.cpp: default --loop 1" grep -Eq 'loop\b[^;]*\b1\b' "$r/main.cpp"
  check "$r/main.cpp: default --size_start 32" grep -Eq 'size_start\b[^;]*\b32\b' "$r/main.cpp"
  check "$r/main.cpp: default --size_stop 128" grep -Eq 'size_stop\b[^;]*\b128\b' "$r/main.cpp"
  check "$r/README.md exists" test -f "$r/README.md"
  # common README outline: Variants, Dependencies, Build, Run in this order
  check "$r/README.md: sections Variants, Dependencies, Build, Run in order" \
    bash -c "awk '/^\`\`\`/ {f = !f} !f && /^## / {print}' $r/README.md | head -4 | tr '\n' '|' | grep -q '^## Variants|## Dependencies|## Build|## Run|\$'"
  check "$r/main.cpp: strict positive integer values" grep -q 'std::size_t(1) << 40' "$r/main.cpp"
  check "$r/main.cpp: repeated options rejected" grep -Eq 'Repeated option|Invalid command line' "$r/main.cpp"
  check "$r/main.cpp: missing values rejected" grep -Eq 'Missing value for|Invalid command line' "$r/main.cpp"
  check "CI workflow for $r" test -f ".github/workflows/ci-$r.yml"
done

for r in $TILED; do
  [ -d "$r" ] || continue  # reported above
  check "$r/compile.sh: DISABLE_COMPUTATION" grep -q -- '-DDISABLE_COMPUTATION=' "$r/compile.sh"
  check "$r/compile.sh: validation and disabled computation are exclusive" \
    grep -q '"\$ENABLE_VALIDATION" == "ON" && "\$DISABLE_COMPUTATION" == "ON"' "$r/compile.sh"
  check "$r/CMakeLists.txt: validation and disabled computation are exclusive" \
    grep -q 'ENABLE_VALIDATION AND DISABLE_COMPUTATION' "$r/CMakeLists.txt"
  check "$r/main.cpp: skips sizes not divisible by the tile count" \
    grep -Eq 'if \(size < n_tiles \|\| size % n_tiles != 0\)' "$r/main.cpp"
  check "$r/main.cpp: default --tiles_start 16" grep -Eq 'tiles_start\b[^;]*\b16\b' "$r/main.cpp"
  check "$r/main.cpp: default --tiles_stop 32" grep -Eq 'tiles_stop\b[^;]*\b32\b' "$r/main.cpp"
  check "$r/main.cpp: tile counts double each step" grep -q 'STEP_TILES = 2' "$r/main.cpp"
done

# One version per package across the workflows and the build and run scripts (name@x.y.z, module gcc/x.y.z)
dups=$( (grep -rhoE '\b[a-z][a-z0-9-]*@[0-9][0-9.]*[0-9]' .github/workflows ./*/compile.sh;
  grep -rhoE 'module load gcc/[0-9.]*[0-9]' ./*/compile.sh ./*/run.sh | sed 's|module load gcc/|gcc@|') |
  sort -u | awk -F@ '{ v[$1] = v[$1] " " $2; n[$1]++ } END { for (k in n) if (n[k] > 1) print k ":" v[k] }')
if [ -n "$dups" ]; then
  echo "FAIL: more than one version of a package:"
  echo "$dups"
  fail=1
fi

if [ "$fail" -eq 0 ]; then
  echo "All consistency checks passed."
else
  exit 1
fi

#!/usr/bin/env bash
# Disable the StarPU Python interface in the local Spack starpu recipe. The interface is not used here and its build
# fails when the Python found by configure has no setuptools. Safe to run repeatedly.
set -euo pipefail

pkg="$(spack location -p starpu)/package.py"
if grep -q -- '--disable-starpupy' "$pkg"; then
  echo "StarPU Python interface already disabled in $pkg"
  exit 0
fi
sed -i 's/config_args = \["--disable-build-doc", "--enable-blas-lib=none", "--disable-mlr"\]/config_args = ["--disable-build-doc", "--enable-blas-lib=none", "--disable-mlr", "--disable-starpupy"]/' "$pkg"
grep -q -- '--disable-starpupy' "$pkg" || {
  echo "Failed to disable the StarPU Python interface in $pkg" >&2
  exit 1
}
echo "Disabled the StarPU Python interface in $pkg"

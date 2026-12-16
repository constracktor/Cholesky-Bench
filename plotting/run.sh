#!/bin/bash
# Creates a Python environment (once) and draws all plots from the result files found.
# Result files are searched in the runtime directories of the repository, in the repository root
# and in plotting/data/.
# Usage: ./run.sh [--data DIR...] [--mode median|mean] [--ymax N] [--metric flops|runtime] ...
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
if [ ! -f plot_env/.installed ]; then
  python3 -m venv plot_env
  source plot_env/bin/activate
  pip3 install --no-cache-dir -r requirements.txt
  touch plot_env/.installed
else
  source plot_env/bin/activate
fi
python3 plot_tile_size.py "$@"
python3 plot_problem_size.py "$@"

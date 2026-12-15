#!/bin/bash
#SBATCH --job-name=cholesky_ttg
#SBATCH --output=logs/cholesky_ttg_%j.out
#SBATCH --error=logs/cholesky_ttg_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=144:00:00
#SBATCH --exclusive
#
# Usage: run.sh [placement...]
#   placement: interleave | none   (default: both; tile pages interleaved over the NUMA nodes, or first touch)
#
# Submit examples:
#   sbatch run.sh
#   sbatch run.sh none

# Load modules
module load gcc/16.2.0

PLACEMENTS="${*:-interleave none}"

# Resolve directory where the script is located
SCRIPT_DIR="$(pwd)"

# Run executable, once per placement
for PLACEMENT in $PLACEMENTS; do
  srun --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_ttg" \
    --threads 128 \
    --placement "$PLACEMENT" \
    --loop 20 \
    --size_start 65536 \
    --size_stop 65536 \
    --tiles_start 4 \
    --tiles_stop 1024
done

#!/bin/bash
#SBATCH --job-name=cholesky_hpx
#SBATCH --output=logs/cholesky_hpx_%j.out
#SBATCH --error=logs/cholesky_hpx_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=144:00:00
#SBATCH --exclusive
#
# Usage: run.sh [placement...]
#   placement: owner | none   (default: both; tasks and tiles on the tile owner, or no placement)
#
# Submit examples:
#   sbatch run.sh
#   sbatch run.sh none

# Load modules
module load gcc/14.2.0

PLACEMENTS="${*:-owner none}"

# Resolve directory where the script is located
SCRIPT_DIR="$(pwd)"

# Run executable, once per placement
for PLACEMENT in $PLACEMENTS; do
  srun --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_hpx" \
    --hpx:threads=128 \
    --hpx:bind=compact \
    --placement="$PLACEMENT" \
    --loop=20 \
    --size_start=65536 \
    --size_stop=65536 \
    --tiles_start=4 \
    --tiles_stop=1024
done

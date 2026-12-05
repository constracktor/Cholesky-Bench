#!/bin/bash
#SBATCH --job-name=cholesky_std
#SBATCH --output=logs/cholesky_std_%j.out
#SBATCH --error=logs/cholesky_std_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=144:00:00
#SBATCH --exclusive
#
# Usage: run.sh [placement]
#   placement: owner | none   (default: owner; tasks and tiles on the tile owner, or no placement)
#
# Submit examples:
#   sbatch run.sh
#   sbatch run.sh none

# Load modules
module load gcc/14.2.0

PLACEMENT="${1:-owner}"

# Submit from the cpp_standard directory
SCRIPT_DIR="$(pwd)"

# The worker pool has one thread per CPU in the affinity mask (128 here); CHOLESKY_THREADS=N overrides it.

# Run executable
srun --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_std" \
  --placement="$PLACEMENT" \
  --loop=20 \
  --size_start=65536 \
  --size_stop=65536 \
  --tiles_start=4 \
  --tiles_stop=1024

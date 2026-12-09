#!/bin/bash
#SBATCH --job-name=cholesky_cpp_standard
#SBATCH --output=logs/cholesky_cpp_standard_%j.out
#SBATCH --error=logs/cholesky_cpp_standard_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=144:00:00
#SBATCH --exclusive
#
# Usage: sbatch run.sh

# Load modules
module load gcc/14.2.0

# Submit from the cpp_standard directory
SCRIPT_DIR="$(pwd)"

# Run executable
srun --cpu-bind=cores "$SCRIPT_DIR/build/cholesky_cpp_standard" \
  --loop=20 \
  --size_start=65536 \
  --size_stop=65536 \
  --tiles_start=4 \
  --tiles_stop=1024

#!/bin/bash
# Use consecutive array IDs starting at zero and a shared work directory.
#
#   sbatch --array=0-63 examples/slurm/tokenize_array.sbatch omat24.yaml
#
# After all shards finish, run from the same directory:
#   envtok index  --config omat24.yaml
#   envtok select --config omat24.yaml --min-support 100
#
# To retry a failed shard, keep its original index and total shard count.
#SBATCH --job-name=envtok-tokenize
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=envtok-tokenize-%A_%a.log
set -euo pipefail

CONFIG="${1:?usage: sbatch --array=0-N tokenize_array.sbatch CONFIG}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

envtok -v tokenize --config "${CONFIG}" \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --num-shards "${SLURM_ARRAY_TASK_COUNT}"

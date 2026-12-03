#!/bin/bash -l
#SBATCH --job-name=tialzr-air-cascade
#SBATCH --partition=apollo
#SBATCH --constraint=a2019
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:55:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
export LC_ALL=C
if ! lscpu | grep -F 'Gold 6254' >/dev/null; then
    echo "Expected Xeon Gold 6254, refusing to compile on this host" >&2
    exit 2
fi
bash "$SLURM_SUBMIT_DIR/graph.sbatch"

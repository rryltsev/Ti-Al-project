#!/bin/bash
#SBATCH --job-name=tialzr-finalcpu
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:12:00
#SBATCH --output=post-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export MPLCONFIGDIR="$SLURM_SUBMIT_DIR/mpl-cache"
sha256sum --quiet --check payload.sha256
/home6/u3129/mlip-research/envs/grace_ft_a100/bin/python -u finalize.py
sha256sum --check comparison.complete

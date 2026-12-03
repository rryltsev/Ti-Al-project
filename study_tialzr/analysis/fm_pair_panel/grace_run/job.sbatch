#!/bin/bash
#SBATCH --job-name=TiFM-Grace
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:20:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
umask 077
ulimit -c 0
export CONDA_PREFIX=/home/u2626/.conda/envs/ase_project_grace_upd
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TF_CPP_MIN_LOG_LEVEL=2
export CUDA_VISIBLE_DEVICES="" TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK" TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/cache/$SLURM_JOB_ID"
sha256sum -c input.sha256
srun --cpu-bind=cores "$CONDA_PREFIX/bin/python" -Bu evaluate.py "$@"

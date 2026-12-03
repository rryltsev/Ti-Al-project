#!/bin/bash
#SBATCH --job-name=pair-air-extra
#SBATCH --account=imet-2026-2
#SBATCH --partition=v100
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
sha256sum -c secondary_inputs.sha256
source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_deepmd_fit_dp4
first=/misc/home6/u2626/tial-fm-panel-20261203-air-01
accepted="$first/job-21040084"
export CUDA_HOME=/opt/cuda-13.0 CXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export TMPDIR="/tmp/u2626-air-secondary-$SLURM_JOB_ID"
mkdir -m 700 "$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
python "$first/evaluate.py" predictions "$accepted/air-t2.pt2" secondary_inputs.extxyz predictions.jsonl --acceptance "$accepted/acceptance.json"
sha256sum predictions.jsonl > results.sha256

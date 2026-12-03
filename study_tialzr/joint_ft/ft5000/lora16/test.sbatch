#!/bin/bash
#SBATCH --job-name=tialzr-lora16-5k-test
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum --quiet -c payload.sha256
source "$R/runtime.sh"
export CUDA_HOME=/opt/cuda-13.0 CXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0 DP_TRITON_INFER=2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv > hardware.txt
python "$R/warmup.py"
python "$R/evaluate.py" predictions "$R/winner.pt2" "$R/data/test-geometry.extxyz" test.jsonl --acceptance "$R/acceptance.json"
sha256sum warmup.json test.jsonl hardware.txt >results.sha256
date -Is >completed.txt

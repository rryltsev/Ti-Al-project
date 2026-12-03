#!/bin/bash
#SBATCH --job-name=joint-air-lora16-export
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40G
#SBATCH --time=01:00:00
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
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
export XDG_CACHE_HOME="/tmp/${USER}-lora16-export-$SLURM_JOB_ID"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
model=$(python -c 'import json; print(json.load(open("export-source.json"))["merged"])')
cd "$R"
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
mkdir results
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv > hardware.txt
DP_TRITON_INFER=0 python "$R/export_worker.py" native "$model"
timeout 2400 dp --pt freeze -c "$model" -o adapted.pt2 >freeze.log 2>&1
python "$R/export_worker.py" accept adapted.pt2
python "$R/evaluate.py" predictions adapted.pt2 "$R/data/validation.extxyz" results/finetuned-validation.jsonl --acceptance results/finetuned-acceptance.json
python "$R/export_worker.py" lock
python "$R/evaluate.py" predictions adapted.pt2 "$R/data/test_geometry.extxyz" results/finetuned-test.jsonl --acceptance results/finetuned-acceptance.json
sha256sum results/* adapted.pt2 freeze.log hardware.txt > results.sha256
date -Is > completed.txt

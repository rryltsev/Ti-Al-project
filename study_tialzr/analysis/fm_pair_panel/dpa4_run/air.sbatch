#!/bin/bash
#SBATCH --job-name=pair-air-1203
#SBATCH --account=imet-2026-2
#SBATCH --partition=v100
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum -c inputs.sha256
source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_deepmd_fit_dp4
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME=/opt/cuda-13.0 CXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
export TMPDIR="/tmp/u2626-air-panel-$SLURM_JOB_ID"
mkdir -m 700 "$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
PRE=/misc/home6/u2626/ml_models/deepmd/dpa4/models/DPA4-Air-OMat24-v20260805.pt
echo "7ac5fb696fc057229ceebc33f31f7a96b2f3616ac5b63a512acd1848f2d41a09  $PRE" | sha256sum -c -
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv > hardware.txt
date -Is
DP_TRITON_INFER=0 python "$R/evaluate.py" reference "$PRE" "$R/probes.extxyz" reference.json
date -Is
timeout 1800 dp --pt freeze -c "$PRE" -o air-t2.pt2 > freeze.log 2>&1
python "$R/evaluate.py" accept air-t2.pt2 "$R/probes.extxyz" acceptance.json --reference reference.json
python "$R/evaluate.py" predictions air-t2.pt2 "$R/evaluation.extxyz" predictions.jsonl --acceptance acceptance.json
python "$R/evaluate.py" predictions air-t2.pt2 "$R/unlabelled10.extxyz" unlabelled.jsonl --acceptance acceptance.json
sha256sum predictions.jsonl unlabelled.jsonl acceptance.json air-t2.pt2 > results.sha256
date -Is

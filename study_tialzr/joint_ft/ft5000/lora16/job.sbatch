#!/bin/bash
#SBATCH --job-name=tialzr-lora16-5000
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40G
#SBATCH --time=01:20:00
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
export DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0 DP_TRITON_INFER=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="/tmp/${USER}-lora16-5000-$SLURM_JOB_ID"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
export LORA_BASE="$PRE"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv >hardware.txt
sha256sum "$PRE" "$AIR_CONFIG" > source.sha256
python "$R/prepare_joint.py" "$R/data" "$AIR_CONFIG" "$PRE"
python "$R/train.py" --pt train input.json --init-model "$PRE" >train.log 2>&1
for step in $(seq 500 500 5000); do
    point=$(printf "milestones/%04d" "$step")
    test -s "$point/milestone.json" && test -s "checkpoints/model.ckpt-$step.pt"
done
sha256sum milestones/*/* checkpoints/model.ckpt-*.pt initial-equivalence.json parameters.json source_counts.json input.json training-summary.json lcurve.out train.log hardware.txt source.sha256 > results.sha256
date -Is > completed.txt

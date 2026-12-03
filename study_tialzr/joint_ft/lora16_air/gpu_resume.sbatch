#!/bin/bash
#SBATCH --job-name=joint-air-lora16-gpu
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40G
#SBATCH --time=00:45:00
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
export XDG_CACHE_HOME="/tmp/${USER}-lora-gpu-$SLURM_JOB_ID" TORCHINDUCTOR_COMPILE_THREADS=4
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
prior=$(cat predecessor.txt)
test ! -s "$prior/training-summary.json"
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv > hardware.txt
sha256sum "$PRE" "$AIR_CONFIG" >source.sha256
python "$R/prepare_joint.py" "$R/data" "$AIR_CONFIG" "$PRE"
checkpoint=$(python "$R/locate_checkpoint.py" "$prior")
test -s "$checkpoint"
mkdir -p restart-origin/checkpoints
cp "$checkpoint" restart-origin/checkpoints/
cp "$prior/parameters.json" restart-origin/parameters.json
cp "$prior/initial-equivalence.json" initial-equivalence.json
export LORA_BASE="$PRE" LORA_SAVE_FREQ=50 LORA_GPU_HANDOFF=1
export LORA_RESTART="$PWD/restart-origin/checkpoints/$(basename "$checkpoint")"
sha256sum "$checkpoint" "$LORA_RESTART" > handoff-source.sha256
python "$R/train.py" --pt train input.json --init-model "$PRE" >train.log 2>&1
test -s training-summary.json
cp merged-reference.json gpu-final-reference.json
DEVICE=cpu CUDA_VISIBLE_DEVICES="" DP_CUDA_INFER=0 python "$R/cpu_reference.py" adapted.pt gpu-final-reference.json merged-reference.json
sha256sum adapter.pt adapted.pt checkpoints/model.ckpt-1000.pt parameters.json training-summary.json initial-equivalence.json final-equivalence.json merged-reference.json gpu-final-reference.json source_counts.json source.sha256 input.json lcurve.out hardware.txt train.log restart-details.json restart-equivalence.json restart-gpu-reference.json restart-cpu-reference.json gpu-handoff-ready.json continue-authorized.json handoff-source.sha256 > results.sha256
date -Is > completed.txt

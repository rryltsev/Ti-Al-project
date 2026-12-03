#!/bin/bash
#SBATCH --job-name=tialzr-air-ft
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40G
#SBATCH --time=02:00:00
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
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
export TMPDIR="/tmp/${USER}-tialzr-air-ft-$SLURM_JOB_ID"
mkdir -m 700 "$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
echo "7ac5fb696fc057229ceebc33f31f7a96b2f3616ac5b63a512acd1848f2d41a09  $PRE" | sha256sum -c -
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
mkdir results
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv > hardware.txt
sha256sum "$AIR_CONFIG" "$PRE" > source.sha256
date -Is
python "$R/prepare_joint.py" "$R/data" "$AIR_CONFIG" "$PRE"
DP_TRITON_INFER=0 python "$R/train_joint.py" --pt train input.json --init-model "$PRE" > train.log 2>&1
test -s adapted.pt
test -s training_summary.json
date -Is
timeout 2100 dp --pt freeze -c adapted.pt -o adapted.pt2 >freeze.log 2>&1
if [[ ! -f "$PRE_EXPORT" ]]; then
  timeout 2100 dp --pt freeze -c "$PRE" -o pretrained.pt2 >freeze-pretrained.log 2>&1
  PRE_EXPORT="$PWD/pretrained.pt2"
fi
for name in pretrained finetuned; do
  if [[ "$name" == pretrained ]]; then model="$PRE_EXPORT"; native="$PRE"; else model="$PWD/adapted.pt2"; native="$PWD/adapted.pt"; fi
  if [[ "$name" == finetuned ]]; then
    DP_TRITON_INFER=0 python "$R/evaluate.py" reference "$native" "$R/data/train.extxyz" "results/$name-reference.json"
  fi
  python "$R/evaluate.py" accept "$model" "$R/data/train.extxyz" "results/$name-acceptance.json" --reference "results/$name-reference.json"
  python "$R/evaluate.py" predictions "$model" "$R/data/validation.extxyz" "results/$name-validation.jsonl" --acceptance "results/$name-acceptance.json"
done
python "$R/lock_selection.py" "$R/data/validation.extxyz"
for name in pretrained finetuned; do
  if [[ "$name" == pretrained ]]; then model="$PRE_EXPORT"; else model="$PWD/adapted.pt2"; fi
  python "$R/evaluate.py" predictions "$model" "$R/data/test_geometry.extxyz" "results/$name-test.jsonl" --acceptance "results/$name-acceptance.json"
done
sha256sum results/* adapted.pt adapted.pt2 checkpoints/model.ckpt-1000.pt input.json training_summary.json freeze.log source.sha256 > results.sha256
date -Is > completed.txt

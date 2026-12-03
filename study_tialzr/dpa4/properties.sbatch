#!/bin/bash
#SBATCH --job-name=tialzr-neo-prop
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
R="$PWD"
MAIN="$R/../execution-$1"
test -s "$MAIN/comparison.complete"
test ! -f "$R/../run_properties.py"
sha256sum --check payload.sha256
mkdir "execution-$SLURM_JOB_ID"
cd "execution-$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0 DP_TRITON_INFER=2
export TMPDIR="/tmp/u3129-tialzr-neo-$SLURM_JOB_ID"
mkdir -m 700 "$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
source /home/u3129/miniconda3/etc/profile.d/conda.sh
conda activate lammps_deepmd_dpa4
export CUDA_HOME=/opt/cuda-13.0
export CXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
PRE_EXPORT="/home6/u3129/mlip-research/runs/inference-neo-triton2-20261112-01/exports/dpa4-neo-pt2-triton2.pt2"
for candidate in pretrained finetuned; do
  model="$PRE_EXPORT"; if [[ "$candidate" == finetuned ]]; then model="$MAIN/adapted.pt2"; fi
  python "$R/evaluate.py" predictions "$model" "$R/legacy_test.extxyz" "$candidate-legacy_test.jsonl" --acceptance "$MAIN/results/$candidate-acceptance.json"
done
for candidate in pretrained finetuned; do
  model="$PRE_EXPORT"; if [[ "$candidate" == finetuned ]]; then model="$MAIN/adapted.pt2"; fi
  python "$R/properties.py" "$model" "$MAIN/results/$candidate-acceptance.json" "$R/references/benchmark.json" "$candidate-properties.json"
done
date -Is > properties.complete

#!/bin/bash
#SBATCH --job-name=tialzr-neo
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
mkdir "execution-$SLURM_JOB_ID"
cd "execution-$SLURM_JOB_ID"
R="$SLURM_SUBMIT_DIR"
DATA="$R/data"
mkdir results
PRE="/home6/u3129/tial-testsets/pretrained-neo-20261022-01/DPA4-Neo-OMat24-v20260805.pt"
PRE_EXPORT="/home6/u3129/mlip-research/runs/inference-neo-triton2-20261112-01/exports/dpa4-neo-pt2-triton2.pt2"
echo "fd7f34ae28f921201e4a0328ddf56179892752084f8363e7796038201471c989  $PRE" | sha256sum -c
echo "8ce4b9a8d4bb9e406965b8fdcaed915f8ec963e0716f8319bdcda628335e3ce1  $PRE_EXPORT" | sha256sum -c
(cd "$R"; sha256sum --check payload.sha256)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1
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
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv > hardware.txt
for phase in prepare check_baseline fit freeze check_adapted validate test; do
  date -Is | tee -a stages.log
  echo "$phase" | tee -a stages.log
  case "$phase" in
    prepare)
      python "$R/prepare.py" "$DATA" ;;
    check_baseline)
      DP_TRITON_INFER=0 python "$R/evaluate.py" reference "$PRE" "$DATA/train.extxyz" results/pretrained-reference.json
      python "$R/evaluate.py" accept "$PRE_EXPORT" "$DATA/train.extxyz" results/pretrained-acceptance.json --reference results/pretrained-reference.json ;;
    fit)
      DP_TRITON_INFER=0 python "$R/train.py" --pt train input.json --finetune "$PRE" >train.log 2>&1
      test -s adapted.pt && test -s training_summary.json ;;
    freeze)
      timeout 1200 dp --pt freeze -c adapted.pt -o adapted.pt2 > freeze.log 2>&1 ;;
    check_adapted)
      DP_TRITON_INFER=0 python "$R/evaluate.py" reference adapted.pt "$DATA/train.extxyz" results/finetuned-reference.json
      python "$R/evaluate.py" accept adapted.pt2 "$DATA/train.extxyz" results/finetuned-acceptance.json --reference results/finetuned-reference.json ;;
    validate)
      for candidate in pretrained finetuned; do
        model="$PRE_EXPORT"; if [[ "$candidate" == finetuned ]]; then model="adapted.pt2"; fi
        for split in train validation; do
          python "$R/evaluate.py" predictions "$model" "$DATA/$split.extxyz" "results/$candidate-$split.jsonl" --acceptance "results/$candidate-acceptance.json"
        done
      done
      python "$R/lock_selection.py" "$DATA/validation.extxyz" ;;
    test)
      test -s results/selection.json
      for candidate in pretrained finetuned; do
        model="$PRE_EXPORT"; if [[ "$candidate" == finetuned ]]; then model="adapted.pt2"; fi
        python "$R/evaluate.py" predictions "$model" "$DATA/test.extxyz" "results/$candidate-test.jsonl" --acceptance "results/$candidate-acceptance.json"
      done ;;
  esac
done
date -Is > comparison.complete
if [[ -f "$R/run_properties.py" ]]; then
  for candidate in pretrained finetuned; do
    echo "properties $candidate" | tee -a stages.log
    model="$PRE_EXPORT"; if [[ "$candidate" == finetuned ]]; then model="adapted.pt2"; fi
    python "$R/evaluate.py" properties "$model" "$R/references/benchmark.json" "results/$candidate-properties.json" --acceptance "results/$candidate-acceptance.json"
  done
  date -Is > properties.complete
fi

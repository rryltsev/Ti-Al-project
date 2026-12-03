#!/bin/bash
#SBATCH --job-name=tialzr-air-pilot
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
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
ulimit -c 0
R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum --quiet -c payload.sha256
case "$(id -un)" in
  u2626) source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_deepmd_fit_dp4 ;;
  u3129) source /home/u3129/miniconda3/etc/profile.d/conda.sh; conda activate lammps_deepmd_dpa4 ;;
esac
export CUDA_HOME=/opt/cuda-13.0 CXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
export TMPDIR="/tmp/${USER}-air-retest-$SLURM_JOB_ID"
mkdir -m 700 "$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > hardware.txt
for candidate in pretrained finetuned; do
  ac="$R/accepted/$candidate-acceptance.json"
  model="$R/models/$candidate.pt2"
  if [[ ! -f "$model" ]]; then model=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$ac"); fi
  python "$R/worker.py" warmup "$candidate"
  for split in test legacy_test train validation; do
    python "$R/evaluate.py" predictions "$model" "$R/data/$split.extxyz" "$candidate-$split.jsonl" --acceptance "$ac"
  done
  python "$R/properties.py" "$model" "$ac" "$R/references/benchmark.json" "$candidate-properties.json"
  python "$R/worker.py" gamma "$candidate"
done
date -Is > completed.txt
sha256sum *.json *.jsonl hardware.txt completed.txt > results.sha256

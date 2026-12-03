#!/bin/bash
#SBATCH --job-name=tialzr-lora16-5k-val
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40G
#SBATCH --time=03:00:00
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
export XDG_CACHE_HOME="/tmp/${USER}-lora16-5k-validation-$SLURM_JOB_ID" TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$R/persist"
source_dir=$(cat training-workdir.txt)
(cd "$source_dir" && test -s completed.txt && sha256sum --quiet -c results.sha256)
cd "$R/persist"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv >hardware.txt
for step in $(seq 500 500 5000); do
    point=$(printf "%04d" "$step")
    mkdir -p "$point"
    cd "$point"
    if [[ -s accepted.sha256 ]] && sha256sum --quiet -c accepted.sha256; then
        cd ..
        continue
    fi
    source_model="$source_dir/milestones/$point/merged.pt"
    DP_TRITON_INFER=0 python "$R/validate.py" native "$step" "$source_model"
    timeout 2400 dp --pt freeze -c "$source_model" -o adapted.pt2 >freeze.log 2>&1
    python "$R/validate.py" accept "$step" adapted.pt2
    python "$R/evaluate.py" predictions adapted.pt2 "$R/data/validation.extxyz" validation.jsonl --acceptance acceptance.json
    sha256sum adapted.pt2 freeze.log acceptance.json runtime-reference.json validation.jsonl >accepted.sha256
    cd ..
done
python "$R/validate.py" lock
sha256sum ????/* selection.json hardware.txt >results.sha256
date -Is >completed.txt

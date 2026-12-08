#!/bin/bash -l
#SBATCH --job-name=tialzr-v4-prop
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=properties-%j.out
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_deepmd_fit_dp4
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export DP_INTRA_OP_PARALLELISM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTER_OP_PARALLELISM_THREADS=1
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export CUDA_HOME=/opt/cuda-13.0 CXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/u2626-tialzr-properties-$SLURM_JOB_ID"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
sha256sum --quiet -c property_inputs/SHA256SUMS
python run_v4_properties.py check
for model in pretrained lora16; do
    srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus-per-task=a100:1 python run_v4_properties.py "$model"
done
python run_v4_properties.py score

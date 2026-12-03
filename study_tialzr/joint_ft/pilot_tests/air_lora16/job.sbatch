#!/bin/bash -l
#SBATCH --job-name=tialzr-l16-pilot
#SCHEDULER
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum --quiet -c payload.sha256
source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_deepmd_fit_dp4
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export DP_INTRA_OP_PARALLELISM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTER_OP_PARALLELISM_THREADS=1
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
export XDG_CACHE_HOME="$PWD/cache" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
if [[ -f "$R/cpu-target" ]]; then
  GCC=/home/u2626/.conda/envs/gcc15
  export DEVICE=cpu CUDA_VISIBLE_DEVICES="" DP_CUDA_INFER=0
  export PATH="$GCC/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$GCC/lib:${LD_LIBRARY_PATH:-}"
  export CC="$GCC/bin/x86_64-conda-linux-gnu-gcc" CXX="$GCC/bin/x86_64-conda-linux-gnu-g++"
  lscpu > hardware.txt
  srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores python "$R/worker.py"
else
  export CUDA_HOME=/opt/cuda-13.0 CXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
  export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > hardware.txt
  srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus-per-task=a100:1 python "$R/worker.py"
fi
date -Is > completed.txt
sha256sum lora16-*.json lora16-*.jsonl hardware.txt completed.txt > results.sha256

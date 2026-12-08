#!/bin/bash
# Shared u2626 DPA4 environment. Each stage chooses its Triton level explicitly.
[[ "$(id -un)" == u2626 ]] || { echo "Expected u2626" >&2; return 1; }
source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_deepmd_fit_dp4
export CUDA_HOME=/opt/cuda-13.0 CXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" DP_INTRA_OP_PARALLELISM_THREADS="$OMP_NUM_THREADS"
export DP_INTER_OP_PARALLELISM_THREADS=1 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="/tmp/u2626-tialzr-neo-v4-${SLURM_JOB_ID:?}"
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_COMPILE_THREADS="$OMP_NUM_THREADS"
export MAX_JOBS="$OMP_NUM_THREADS"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

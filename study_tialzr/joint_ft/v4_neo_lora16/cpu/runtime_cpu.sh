#!/bin/bash
# Source from the CPU-only stages on the selected u2626 account.
[[ "$(id -un)" == u2626 ]] || { echo "Expected u2626" >&2; return 1; }
source /misc/home4/u2626/SOFT/anaconda3/bin/activate /home/u2626/.conda/envs/ase_deepmd_fit_dp4
gcc_prefix=/home/u2626/.conda/envs/gcc15
export CC="$gcc_prefix/bin/x86_64-conda-linux-gnu-gcc" CXX="$gcc_prefix/bin/x86_64-conda-linux-gnu-g++"
[[ -x "$CC" && -x "$CXX" ]] || { echo "Missing CPU compiler" >&2; return 1; }
export PATH="$gcc_prefix/bin:$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$gcc_prefix/lib:${LD_LIBRARY_PATH:-}"
export DEVICE=cpu CUDA_VISIBLE_DEVICES="" DP_CUDA_INFER=0
export DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" DP_INTRA_OP_PARALLELISM_THREADS="$OMP_NUM_THREADS"
export DP_INTER_OP_PARALLELISM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=3
export TMPDIR="${SLURM_TMPDIR:-/tmp}/u2626-neo-v4-cpu-${SLURM_JOB_ID:?}"
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export TRITON_HOME="$TMPDIR/triton"
export TRITON_CACHE_DIR="$TRITON_HOME/cache"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

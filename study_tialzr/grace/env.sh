source /home6/u3129/mlip-research/envs/grace_ft_a100/activate-grace.sh
export PYTHONDONTWRITEBYTECODE=1
export TF_USE_LEGACY_KERAS=1
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/${USER}-tialzr/${SLURM_JOB_ID}"
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS="$TF_NUM_INTRAOP_THREADS"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="$XLA_FLAGS --xla_cpu_multi_thread_eigen=false"
mkdir -p "$XDG_CACHE_HOME"
ulimit -c 0

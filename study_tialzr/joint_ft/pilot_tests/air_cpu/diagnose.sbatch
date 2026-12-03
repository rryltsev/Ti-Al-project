#!/bin/bash -l
#SBATCH --job-name=tialzr-air-cpu-probe
#SBATCH --partition=debug
#SBATCH --nodelist=tesla31
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:12:00
#SBATCH --output=slurm-%j.out
set -e
umask 077
ulimit -c 0
R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum -c --quiet payload.sha256
BASE=$(cat parent.path)
ENV=/home/u2626/.conda/envs/ase_deepmd_fit_dp4
GCC=/home/u2626/.conda/envs/gcc15
source /misc/home4/u2626/SOFT/anaconda3/bin/activate "$ENV"
export PATH="$GCC/bin:$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:$GCC/lib:${LD_LIBRARY_PATH:-}"
export CC="$GCC/bin/x86_64-conda-linux-gnu-gcc" CXX="$GCC/bin/x86_64-conda-linux-gnu-g++"
export CUDA_VISIBLE_DEVICES="" DEVICE=cpu DP_TRITON_INFER=2 DP_CUDA_INFER=0 DP_TF32_INFER=0 DP_AMP_INFER=0
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
export TORCH_SHOW_CPP_STACKTRACES=1 PYTHONFAULTHANDLER=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$PWD/cache" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_HOME="$PWD/cache/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_HOME"
export PYTHONPATH="$BASE"
cmd=("$ENV/bin/python" "$R/diagnose.py" "$BASE" "$BASE/persist/finetuned.pt2" "$BASE/persist/finetuned-native.json")
if "${cmd[@]}" > probe.log 2>&1; then date -Is > passed.txt; exit 0; fi
if command -v gdb >/dev/null; then
    gdb -q -batch -ex 'set pagination off' -ex run -ex 'bt 30' --args "${cmd[@]}" > gdb.log 2>&1 || true
fi
exit 1

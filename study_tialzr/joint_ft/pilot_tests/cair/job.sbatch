#!/bin/bash -l
#SBATCH --job-name=tialzr-cair-test
#SBATCH --partition=debug
#SBATCH --nodelist=tesla31
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:25:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum --quiet -c payload.sha256
source "$R/runtime.sh"
source "$ACTIVATE" "$ENV"
export PATH="$GCC/bin:$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:$GCC/lib:${LD_LIBRARY_PATH:-}"
export CC="$GCC/bin/x86_64-conda-linux-gnu-gcc" CXX="$GCC/bin/x86_64-conda-linux-gnu-g++"
export CUDA_VISIBLE_DEVICES="" DP_TRITON_INFER=2 DP_CUDA_INFER=0 DP_TF32_INFER=0 DP_AMP_INFER=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export DP_INTRA_OP_PARALLELISM_THREADS="$OMP_NUM_THREADS" DP_INTER_OP_PARALLELISM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
lscpu > hardware.txt
pids=()
for name in pretrained finetuned; do
    mkdir -p "$PWD/cache-$name/inductor" "$PWD/cache-$name/triton"
    XDG_CACHE_HOME="$PWD/cache-$name" TORCHINDUCTOR_CACHE_DIR="$PWD/cache-$name/inductor" TRITON_HOME="$PWD/cache-$name/triton" \
        srun --exact --exclusive -N1 -n1 -c4 --mem=10G --cpu-bind=cores "$ENV/bin/python" "$R/benchmark.py" "$name" >"$name.log" 2>&1 &
    pids+=("$!")
done
failed=0
for worker in "${pids[@]}"; do
    wait "$worker" || failed=1
done
test "$failed" = 0
sha256sum *.json *.jsonl *.log hardware.txt > results.sha256
date -Is > completed.txt

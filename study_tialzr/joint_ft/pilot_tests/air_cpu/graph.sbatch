#!/bin/bash -l
#SBATCH --job-name=tialzr-air-graph
#SBATCH --partition=debug
#SBATCH --nodelist=tesla31
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=01:29:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
export R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum -c --quiet payload.sha256
export ENV=/home/u2626/.conda/envs/ase_deepmd_fit_dp4
GCC=/home/u2626/.conda/envs/gcc15
source /misc/home4/u2626/SOFT/anaconda3/bin/activate "$ENV"
export PATH="$GCC/bin:$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:$GCC/lib:${LD_LIBRARY_PATH:-}"
export CC="$GCC/bin/x86_64-conda-linux-gnu-gcc" CXX="$GCC/bin/x86_64-conda-linux-gnu-g++"
export CUDA_VISIBLE_DEVICES="" DEVICE=cpu DP_TRITON_INFER=2 DP_CUDA_INFER=0 DP_TF32_INFER=0 DP_AMP_INFER=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
mkdir -p persist
cd persist
exec 9>worker.lock
flock -n 9
lscpu >hardware.txt
pids=()
for name in pretrained finetuned; do
    if ! "$ENV/bin/python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get(sys.argv[2]) else 1)' "$R/operations.json" "$name"; then continue; fi
    srun --exact --exclusive -N1 -n1 -c4 --mem=28G --cpu-bind=cores bash "$R/graph_stage.sh" "$name" > "$name-$SLURM_JOB_ID.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" = 0
sha256sum *.json *.pt2 hardware.txt >results.sha256
for file in *.jsonl; do if [[ -f "$file" ]]; then sha256sum "$file" >>results.sha256; fi; done
date -Is >completed.txt

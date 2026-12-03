#!/bin/bash -l
#SBATCH --job-name=tialzr-air-cpu
#SBATCH --partition=debug
#SBATCH --nodelist=tesla31
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=52G
#SBATCH --time=01:29:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum -c --quiet payload.sha256
ENV=/home/u2626/.conda/envs/ase_deepmd_fit_dp4
GCC=/home/u2626/.conda/envs/gcc15
source /misc/home4/u2626/SOFT/anaconda3/bin/activate "$ENV"
export PATH="$GCC/bin:$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:$GCC/lib:${LD_LIBRARY_PATH:-}"
export CC="$GCC/bin/x86_64-conda-linux-gnu-gcc" CXX="$GCC/bin/x86_64-conda-linux-gnu-g++"
export CUDA_VISIBLE_DEVICES="" DEVICE=cpu DP_TRITON_INFER=2 DP_CUDA_INFER=0 DP_TF32_INFER=0 DP_AMP_INFER=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export DP_INTRA_OP_PARALLELISM_THREADS="$OMP_NUM_THREADS" DP_INTER_OP_PARALLELISM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=3
mkdir -p persist
cd persist
exec 9>worker.lock
flock -n 9
export XDG_CACHE_HOME="$PWD/cache" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_HOME="$PWD/cache/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_HOME"
lscpu > hardware.txt
for name in finetuned pretrained; do
    if ! "$ENV/bin/python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get(sys.argv[2]) else 1)' "$R/operations.json" "$name"; then continue; fi
    source_model=$("$ENV/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$R/accepted/$name-reference.json")
    if [[ -s "$R/reuse.json" && ! -s "$name.pt2" ]]; then
        "$ENV/bin/python" "$R/reuse_cpu.py" "$R/reuse.json" "$name" "$source_model"
    fi
    if [[ ! -s "$name-native.json" ]]; then
        DP_TRITON_INFER=0 "$ENV/bin/python" "$R/worker.py" "$name" native
    fi
    if [[ ! -s "$name.pt2" ]]; then
        "$ENV/bin/dp" --pt freeze -c "$source_model" -o "$name-building.pt2" > "$name-freeze-$SLURM_JOB_ID.log" 2>&1
        mv "$name-building.pt2" "$name.pt2"
    fi
    "$ENV/bin/python" "$R/worker.py" "$name" accepted
done
sha256sum *.json *.pt2 hardware.txt > results.sha256
for file in *.jsonl; do if [[ -f "$file" ]]; then sha256sum "$file" >>results.sha256; fi; done
date -Is > completed.txt

#!/bin/bash -l
#SBATCH --job-name=tialzr-cair-ft
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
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
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTRA_OP_PARALLELISM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTER_OP_PARALLELISM_THREADS=1
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS" TORCHINDUCTOR_COMPILE_THREADS=2
test -x "$CXX"
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
mkdir results
export XDG_CACHE_HOME="$PWD/cache" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_HOME="$PWD/cache/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_HOME"
echo "ff596ce704c9b4bc7149fbb0a0f12df611924cccb045917e8abb95b6a6cd4ad8  $PRE" | sha256sum --check
echo "e916352fb7cc81bad5cc040e0205b093ab5cb3d9c7e3d5e11b642221e565583a  $CONFIG" | sha256sum --check
lscpu > hardware.txt
"$ENV/bin/python" "$R/prepare.py" "$R/data" "$CONFIG" "$PRE"
DP_TRITON_INFER=0 "$ENV/bin/python" "$R/train.py" --pt-expt train input.json --skip-neighbor-stat --init-model "$PRE" >train.log 2>&1
test -s adapted.pt
test -s training_summary.json
for name in pretrained finetuned; do
    if [[ "$name" == pretrained ]]; then checkpoint="$PRE"; model="$PWD/pretrained.pt2"; else checkpoint="$PWD/adapted.pt"; model="$PWD/adapted.pt2"; fi
    "$ENV/bin/dp" --pt-expt freeze -c "$checkpoint" -o "$model" >"freeze-$name.log" 2>&1
    "$ENV/bin/python" "$R/score.py" accept "$checkpoint" "$model" "$R/data/train.extxyz" "results/$name-acceptance.json"
    "$ENV/bin/python" "$R/score.py" score "$model" "results/$name-acceptance.json" "$R/data/validation.extxyz" "results/$name-validation.jsonl"
done
"$ENV/bin/python" "$R/lock_selection.py" "$R/data/validation.extxyz"
for name in pretrained finetuned; do
    if [[ "$name" == pretrained ]]; then model="$PWD/pretrained.pt2"; else model="$PWD/adapted.pt2"; fi
    "$ENV/bin/python" "$R/score.py" score "$model" "results/$name-acceptance.json" "$R/data/test_geometry.extxyz" "results/$name-test.jsonl"
done
sha256sum results/* adapted.pt adapted.pt2 pretrained.pt2 checkpoints/*-1000.pt input.json training_summary.json published_config.sha256 > results.sha256
date -Is > completed.txt

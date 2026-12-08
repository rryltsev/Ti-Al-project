#!/bin/bash
#SBATCH --job-name=tazr-v4-neo-eval
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=eval-%j.out
set -eo pipefail
umask 077
R=${RUN_ROOT:-$PWD}
cd "$R"
export R
source "$R/runtime.sh"
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export NVIDIA_TF32_OVERRIDE=0
mkdir -p "$R/selection"
exec 9>"$R/selection/evaluation.lock"
flock -n 9 || { echo "Another evaluation is active."; exit 1; }

run_eval() {
    echo "$(date -Is) $*"
    python -u "$R/evaluate_neo.py" "$R" "$@"
}

freeze_model() {
    local src=$1 target=$2 name=$3 tmp="$R/selection/$3-$SLURM_JOB_ID.pending.pt2"
    echo "$(date -Is) DP_TRITON_INFER=$DP_TRITON_INFER dp --pt freeze -c $src -o $tmp"
    timeout --kill-after=60 1200 dp --pt freeze -c "$src" -o "$tmp" >"$R/selection/$name-freeze-$SLURM_JOB_ID.log" 2>&1
    test -s "$tmp"
    {
        sha256sum "$src"
        printf '%s  %s\n' "$(sha256sum "$tmp" | cut -d' ' -f1)" "$target"
    } >"$R/selection/$name-freeze.sha256.pending"
    mv "$R/selection/$name-freeze.sha256.pending" "$R/selection/$name-freeze.sha256"
    mv "$tmp" "$target"
}

echo "fd7f34ae28f921201e4a0328ddf56179892752084f8363e7796038201471c989  $R/base.pt" | sha256sum -c -
test -s "$R/training/completed.txt"
(cd "$R/training" && sha256sum --quiet -c results.sha256)
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv >"$R/selection/hardware-$SLURM_JOB_ID.txt"
if [[ ! -f "$R/selection/selection.json" ]]; then
    if [[ ! -e "$R/base.pt2" ]]; then
        freeze_model "$R/base.pt" "$R/base.pt2" pretrained
    elif [[ -f "$R/selection/pretrained-freeze.sha256" ]]; then
        sha256sum -c "$R/selection/pretrained-freeze.sha256"
    else
        echo "8ce4b9a8d4bb9e406965b8fdcaed915f8ec963e0716f8319bdcda628335e3ce1  $R/base.pt2" | sha256sum -c -
    fi
    if [[ ! -e "$R/selection/lora16.pt2" ]]; then
        freeze_model "$R/training/adapted.pt" "$R/selection/lora16.pt2" lora16
    else
        sha256sum -c "$R/selection/lora16-freeze.sha256"
    fi
    for model in pretrained lora16; do
        DP_TRITON_INFER=0 run_eval reference "$model"
        run_eval accept "$model"
        run_eval score "$model" validation
    done
fi
run_eval lock
for split in test external; do
    for model in pretrained lora16; do
        run_eval score "$model" "$split"
    done
done
date -Is >"$R/selection/evaluation.complete"

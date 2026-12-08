#!/bin/bash
#SBATCH --job-name=tazr-cpu-base
#SBATCH --partition=apollo
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --constraint=a2019
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=baseline-%j.out
set -eo pipefail
umask 077
ulimit -c 0
export R="${SLURM_SUBMIT_DIR:?}"
cd "$R"
source "$R/runtime_cpu.sh"
source "$R/freeze_cpu.sh"
export DP_TRITON_INFER=2
mkdir -p "$R/selection"
mkdir "$R/selection/pretrained.lockdir"
trap 'rmdir "$R/selection/pretrained.lockdir"' EXIT
printf '%s  %s\n' fd7f34ae28f921201e4a0328ddf56179892752084f8363e7796038201471c989 "$R/base.pt" | sha256sum -c -
{ hostname; lscpu; "$CXX" --version; } > "$R/selection/pretrained-cpu-hardware-$SLURM_JOB_ID.txt"
DP_TRITON_INFER=0 python "$R/evaluate_neo.py" "$R" reference pretrained
freeze_cpu "$R/base.pt" "$R/base.pt2" pretrained
python "$R/evaluate_neo.py" "$R" accept pretrained
test -s "$R/selection/pretrained-acceptance.json"
date -Is > "$R/selection/pretrained-accepted.complete"

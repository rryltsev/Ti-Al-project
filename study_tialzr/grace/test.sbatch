#!/bin/bash
#SBATCH --job-name=taz-grace-test
#SBATCH --partition=apollo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=9G
#SBATCH --time=00:40:00
#SBATCH --array=0-3%4
#SBATCH --output=test-%A_%a.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
best=$(python -c 'import json; print(json.load(open("selection.json"))["best_finetuned"])')
splits=(test legacy_test test legacy_test)
names=(pretrained pretrained finetuned finetuned)
split="${splits[$SLURM_ARRAY_TASK_ID]}"
name="${names[$SLURM_ARRAY_TASK_ID]}"
args=()
if [[ "$name" == finetuned ]]; then
  args+=(--checkpoint "models/$best/checkpoint")
fi
python -u evaluate.py "data/$split.extxyz" "predictions/$name/$split.jsonl.gz" "${args[@]}"

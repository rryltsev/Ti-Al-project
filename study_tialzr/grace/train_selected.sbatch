#!/bin/bash
#SBATCH --job-name=taz-grace-trscore
#SBATCH --partition=apollo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=9G
#SBATCH --time=00:35:00
#SBATCH --array=0-3%4
#SBATCH --output=trscore-%A_%a.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
best=$(python -c 'import json; print(json.load(open("selection.json"))["best_finetuned"])')
python -u evaluate.py data/train.extxyz "predictions/finetuned/train-$SLURM_ARRAY_TASK_ID.jsonl.gz" --shard "$SLURM_ARRAY_TASK_ID" --shards 4 --checkpoint "models/$best/checkpoint"

#!/bin/bash
#SBATCH --job-name=taz-grace-base
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=9G
#SBATCH --time=00:40:00
#SBATCH --array=0-3%4
#SBATCH --output=baseline-%A_%a.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
for split in train validation; do
  python -u evaluate.py data/$split.extxyz predictions/pretrained/$split-$SLURM_ARRAY_TASK_ID.jsonl.gz --shard "$SLURM_ARRAY_TASK_ID" --shards 4
done

#!/bin/bash
#SBATCH --job-name=taz-grace-val
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=9G
#SBATCH --time=00:35:00
#SBATCH --array=0-2%3
#SBATCH --output=validation-%A_%a.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
models=(ridge001 ridge1 ridge100)
model="${models[$SLURM_ARRAY_TASK_ID]}"
python -u evaluate.py data/validation.extxyz "predictions/$model/validation.jsonl.gz" --checkpoint "models/$model/checkpoint"

#!/bin/bash
#SBATCH --job-name=taz-grace-feat
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=9G
#SBATCH --time=01:30:00
#SBATCH --array=0-7%6
#SBATCH --output=features-%A_%a.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
export FEATURE_SHARDS=8
python -u head_features.py

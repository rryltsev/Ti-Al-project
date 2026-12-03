#!/bin/bash
#SBATCH --job-name=taz-grace-select
#SBATCH --partition=apollo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=select-%j.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
python -u select_head.py

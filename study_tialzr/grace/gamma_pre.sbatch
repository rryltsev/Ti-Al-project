#!/bin/bash
#SBATCH --job-name=taz-grace-G0
#SBATCH --partition=apollo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=01:10:00
#SBATCH --array=0-5%4
#SBATCH --output=gamma-pre-%A_%a.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
python -u gamma_worker.py pretrained

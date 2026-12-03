#!/bin/bash
#SBATCH --job-name=taz-grace-Pft
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --time=01:20:00
#SBATCH --array=0-3%4
#SBATCH --output=properties-ft-%A_%a.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
python -u property_worker.py finetuned

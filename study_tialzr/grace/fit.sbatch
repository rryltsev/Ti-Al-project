#!/bin/bash
#SBATCH --job-name=taz-grace-fit
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:12:00
#SBATCH --output=fit-%j.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
python -u fit_head.py

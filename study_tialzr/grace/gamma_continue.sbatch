#!/bin/bash
#SBATCH --job-name=taz-grace-Gfix
#SBATCH --partition=apollo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:20:00
#SBATCH --output=gamma-continue-%j.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
python -u gamma_continue.py

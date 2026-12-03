#!/bin/bash
#SBATCH --job-name=taz-grace-probe
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:18:00
#SBATCH --output=probe-%j.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
python -u probe.py

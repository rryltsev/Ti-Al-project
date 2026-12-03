#!/bin/bash
#SBATCH --job-name=taz-grace-enc
#SBATCH --partition=apollo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=19G
#SBATCH --time=02:20:00
#SBATCH --output=encoder-%j.log
set -eo pipefail
umask 077
source env.sh
export CUDA_VISIBLE_DEVICES=""
python -u train_encoder.py
python -u evaluate.py data/validation.extxyz predictions/encoder/validation.jsonl.gz --checkpoint models/encoder/checkpoint

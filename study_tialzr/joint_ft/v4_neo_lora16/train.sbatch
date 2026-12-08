#!/bin/bash
#SBATCH --job-name=tialzr-v4-neo-r16
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=train-%j.out
set -eo pipefail
umask 077
ulimit -c 0
R="$SLURM_SUBMIT_DIR"
cd "$R"
source "$R/runtime.sh"
export DP_TRITON_INFER=0
export NEO_BASE="${NEO_BASE:-$R/base.pt}"
mkdir training
cd training
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv > hardware.txt
python "$R/prepare.py" "$R/data" "$NEO_BASE"
python "$R/train.py" --pt train input.json --init-model "$PWD/initialization.pt" >train.log 2>&1
test -s training-summary.json
sha256sum adapted.pt adapter.pt checkpoints/model.ckpt-1000.pt training-summary.json \
  initial-equivalence.json final-equivalence.json parameters.json input.json source_counts.json \
  lcurve.out train.log hardware.txt > results.sha256
date -Is > completed.txt

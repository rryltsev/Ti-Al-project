#!/bin/bash -l
#SBATCH --job-name=cair-ft5000
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:29:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
export R="$SLURM_SUBMIT_DIR"
cd "$R"
sha256sum -c --quiet payload.sha256
source "$R/runtime.sh"
sha256sum -c --quiet original.sha256
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
lscpu > hardware.txt
"$ENV/bin/python" "$R/prepare.py" "$R"
DP_TRITON_INFER=0 "$ENV/bin/python" "$R/train.py" --pt-expt train input.json --skip-neighbor-stat --init-model "$PRE" >train.log 2>&1
test -s training_summary.json
for step in $(seq 500 500 5000); do test -s "checkpoints/model.ckpt-$step.pt"; done
sha256sum checkpoints/model.ckpt-*.pt adapted.pt training_summary.json lcurve.out train.log source_counts.json input.json hardware.txt > results.sha256
date -Is > completed.txt

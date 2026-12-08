#!/bin/bash
#SBATCH --job-name=tialzr-v4-cpu-prop
#SBATCH --partition=apollo
#SBATCH --constraint=a2019
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --output=properties-%j.out
set -eo pipefail
umask 077
ulimit -c 0
R=$SLURM_SUBMIT_DIR
cd "$R"
source "$R/runtime_cpu.sh"
export DP_TRITON_INFER=2
test -s selection/evaluation.complete
sha256sum --quiet -c property_inputs/SHA256SUMS
python run_v4_properties.py check
for model in pretrained lora16; do
    python run_v4_properties.py "$model"
done
python run_v4_properties.py score
date -Is >property_results/properties.complete

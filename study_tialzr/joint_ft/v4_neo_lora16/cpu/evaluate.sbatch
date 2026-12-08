#!/bin/bash
#SBATCH --job-name=tialzr-v4-cpu-eval
#SBATCH --partition=apollo
#SBATCH --constraint=a2019
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=eval-%j.out
set -eo pipefail
umask 077
ulimit -c 0
R=$SLURM_SUBMIT_DIR
cd "$R"
source "$R/runtime_cpu.sh"
source "$R/freeze_cpu.sh"
export DP_TRITON_INFER=2
mkdir -p selection
mkdir "$R/selection/evaluation.lockdir"
trap 'rmdir "$R/selection/evaluation.lockdir"' EXIT
test -s training/completed.txt
(cd training && sha256sum --quiet -c results.sha256)
test -s selection/pretrained-acceptance.json
if [[ ! -f selection/selection.json ]]; then
    freeze_cpu "$R/training/adapted.pt" "$R/selection/lora16.pt2" lora16
    DP_TRITON_INFER=0 python evaluate_neo.py "$R" reference lora16
    python evaluate_neo.py "$R" accept lora16
    for model in pretrained lora16; do
        python evaluate_neo.py "$R" score "$model" validation
    done
fi
python evaluate_neo.py "$R" lock
for split in test external; do
    for model in pretrained lora16; do
        python evaluate_neo.py "$R" score "$model" "$split"
    done
done
date -Is >selection/evaluation.complete

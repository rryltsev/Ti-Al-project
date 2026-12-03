#!/bin/bash -l
#SBATCH --job-name=cair-ft5000-val
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=01:29:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
export R="$SLURM_SUBMIT_DIR"
cd "$R"
sha256sum -c --quiet payload.sha256
source "$R/runtime.sh"
source "$R/training.sh"
export TRAIN
test -s "$TRAIN/completed.txt"
(cd "$TRAIN" && sha256sum -c --quiet results.sha256)
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
export OUT="$PWD"
lscpu >hardware.txt
for worker in 0 1; do
    srun --exact --exclusive -N1 -n1 -c4 --mem=12G --cpu-bind=cores bash "$R/check_series.sh" "$worker" >"worker-$worker.log" 2>&1 &
    pids[$worker]=$!
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" = 0
"$ENV/bin/python" "$R/choose.py" "$R" "$OUT"
step=$("$ENV/bin/python" -c 'import json;print(json.load(open("selection.json"))["selected_step"])')
if [[ "$step" = 0 ]]; then
    cp "$R/archives/pretrained-test.jsonl" selected-test.jsonl
else
    "$ENV/bin/python" "$R/score.py" score "$OUT/step-$step/model.pt2" "$OUT/step-$step/acceptance.json" "$R/test-geometry.extxyz" selected-test.jsonl >test.log 2>&1
fi
test "$(wc -l <selected-test.jsonl)" = 87
sha256sum step-*/{native.pt,model.pt2,acceptance.json,validation.jsonl,freeze.log,accept.log,validation.log,source.sha256} metrics/* selection.json selected-test.jsonl worker-*.log hardware.txt >results.sha256
date -Is > completed.txt

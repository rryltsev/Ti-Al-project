#!/bin/bash
#SBATCH --job-name=tialzr-air-5k
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum --quiet -c payload.sha256
source "$R/runtime.sh"
export CUDA_HOME=/opt/cuda-13.0 CXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
export TMPDIR="/tmp/${USER}-air-ft5000-$SLURM_JOB_ID"
mkdir -m 700 "$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
echo "7ac5fb696fc057229ceebc33f31f7a96b2f3616ac5b63a512acd1848f2d41a09  $PRE" | sha256sum -c -
echo "0e5317895549379bcc5442560a074b11f1a0bfd65fd18d9b739eda59704f8709  $AIR_CONFIG" | sha256sum -c -
export BASELINE_PT2="$PRE_EXPORT"
test -s "$BASELINE_PT2"
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
mkdir results
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv > hardware.txt
python "$R/prepare_joint.py" "$R/data" "$AIR_CONFIG" "$PRE"
python - <<'PY'
import json
from pathlib import Path
path = Path("input.json")
cfg = json.loads(path.read_bytes())
train = cfg["training"]
assert (train["numb_steps"], train["save_freq"], train["max_ckpt_keep"]) == (1000, 500, 2)
train.update(numb_steps=5000, max_ckpt_keep=10)
path.write_text(json.dumps(cfg, indent=2) + "\n")
PY
DP_TRITON_INFER=0 python "$R/train_joint.py" --pt train input.json --init-model "$PRE" >train.log 2>&1
python - <<'PY'
import json
from pathlib import Path
assert json.loads(Path("training_summary.json").read_bytes())["steps"] == 5000
assert all(Path(f"checkpoints/model.ckpt-{s}.pt").stat().st_size > 0 for s in range(500, 5001, 500))
PY
date -Is > training-completed.txt
for step in $(seq 500 500 5000); do
    native="checkpoints/model.ckpt-$step.pt"
    out="results/$step"
    mkdir "$out"
    echo "$(date -Is) validating $step"
    DP_TRITON_INFER=0 python "$R/evaluate.py" reference "$native" "$R/data/train.extxyz" "$out/reference.json"
    timeout 2100 dp --pt freeze -c "$native" -o "$out/adapted.pt2" >"$out/freeze.log" 2>&1
    python "$R/evaluate.py" accept "$out/adapted.pt2" "$R/data/train.extxyz" "$out/acceptance.json" --reference "$out/reference.json"
    python "$R/evaluate.py" predictions "$out/adapted.pt2" "$R/data/validation.extxyz" "$out/validation.jsonl" --acceptance "$out/acceptance.json"
done
python "$R/select_checkpoint.py"
step=$(python -c 'import json; print(json.load(open("results/selection.json"))["selected_step"])')
if [[ "$step" = 0 ]]; then
    model="$BASELINE_PT2"
    proof="$R/pretrained-acceptance.json"
else
    model="results/$step/adapted.pt2"
    proof="results/$step/acceptance.json"
fi
python "$R/evaluate.py" predictions "$model" "$R/data/test_geometry.extxyz" results/selected-test.jsonl --acceptance "$proof"
sha256sum checkpoints/model.ckpt-*.pt results/*/{adapted.pt2,reference.json,acceptance.json,validation.jsonl} results/selection.json results/validation.csv results/selected-test.jsonl lcurve.out input.json training_summary.json adapted.pt hardware.txt > results.sha256
date -Is > completed.txt

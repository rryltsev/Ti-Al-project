#!/bin/bash
#SBATCH --job-name=air-lora-val500
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40G
#SBATCH --time=01:29:00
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
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export DP_TRITON_INFER=2 DP_TF32_INFER=0 DP_AMP_INFER=0 DP_COMPILE_INFER=0
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
export TMPDIR="/tmp/${USER}-air-val500-$SLURM_JOB_ID"
mkdir -m 700 "$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
W=$PWD
AIR=/misc/home6/u2626/tialzr-joint-air-ft-20261203-02/job-21040209/checkpoints/model.ckpt-500.pt
LORA=/misc/home6/u2626/tialzr-joint-v2-lora16-air-ft-20261203-01/job-21040231/checkpoints/model.ckpt-500.pt
RESTORE=/misc/home6/u2626/tialzr-joint-v2-lora16-air-verify-500-20261203-01/job-21040254
M=$RESTORE/restart-merged.pt
printf '%s  %s\n' 57eff58448b52eb9435ff54344d333c231654a05f3d89808160a36acf3ab6605 "$AIR" \
  847a8a951ad643a5620e9d8564d4c16eb22f6f96bcb5b44b42c31eaa03c1e7e3 "$LORA" \
  ec933c824d87d2e85a525d3ee7bb74d9c0fe8cf8da71334cc18b17947f784c78 "$M" > source.sha256
sha256sum -c source.sha256
for proof in restore-verified.json restart-equivalence.json; do cmp "$R/proof/$proof" "$RESTORE/$proof"; done
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > hardware.txt
python - "$AIR" "$LORA" "$M" <<'PY'
import json,sys,torch
from pathlib import Path
assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name()
for i, path in enumerate(sys.argv[1:]):
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    step = int(state["_extra_state"]["train_infos"]["step"])
    assert step == 499, (path,step)
    adapter_parts = {"A_by_l", "A_m0", "A_m", "B_by_l", "B_m0", "B_m"}
    adapters = [k for k in state if adapter_parts.intersection(k.split("."))]
    assert bool(adapters) == (i == 1), (path,adapters)
restore_dir = Path(sys.argv[3]).parent
eq = json.loads((restore_dir / "restart-equivalence.json").read_text())
proof = json.loads((restore_dir / "restore-verified.json").read_text())
assert eq["passed"] and min(len(eq["checks"]), proof["restored_parameter_tensors"]) >= 5
assert proof["checkpoint"] == sys.argv[2] and proof["applied_updates"] == 0 and proof["completed_updates"] == 500
PY
for model in air lora16; do
    mkdir "$W/$model"
    cd "$W/$model"
    if [[ "$model" == air ]]; then native="$AIR"; else native="$M"; fi
    echo "$(date -Is) $model native"
    DP_TRITON_INFER=0 python "$R/evaluate.py" reference "$native" "$R/data/train.extxyz" reference.json
    # 'model' is the reserved prefix of binary supplemental graphs in this backend.
    timeout 2200 dp --pt freeze -c "$native" -o adapted.pt2 >freeze.log 2>&1
    echo "$(date -Is) $model frozen"
    python "$R/evaluate.py" accept adapted.pt2 "$R/data/train.extxyz" acceptance.json --reference reference.json
    python "$R/evaluate.py" predictions adapted.pt2 "$R/data/validation.extxyz" validation.jsonl --acceptance acceptance.json
    python "$R/score_holdout.py" "$R/data/validation.extxyz" score --prediction "$model" validation.jsonl
    echo "$(date -Is) $model scored"
done
cd "$W"
sha256sum {air,lora16}/{adapted.pt2,reference.json,acceptance.json,validation.jsonl,score/metrics.csv,score/frames.csv,score/input_sha256.json,freeze.log} source.sha256 hardware.txt > results.sha256
date -Is > completed.txt

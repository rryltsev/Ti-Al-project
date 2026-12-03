#!/bin/bash -l
#SBATCH --job-name=cair-val500
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
R="$SLURM_SUBMIT_DIR"
cd "$R"
sha256sum --quiet -c payload.sha256
source "$R/runtime.sh"
source "$ACTIVATE" "$ENV"
export PATH="$GCC/bin:$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:$GCC/lib:${LD_LIBRARY_PATH:-}"
export CC="$GCC/bin/x86_64-conda-linux-gnu-gcc" CXX="$GCC/bin/x86_64-conda-linux-gnu-g++"
export CUDA_VISIBLE_DEVICES="" DEVICE=cpu DP_TRITON_INFER=2 DP_CUDA_INFER=0 DP_TF32_INFER=0 DP_AMP_INFER=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTRA_OP_PARALLELISM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTER_OP_PARALLELISM_THREADS=1
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS" TORCHINDUCTOR_COMPILE_THREADS=2
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
export XDG_CACHE_HOME="$PWD/cache" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_HOME="$PWD/cache/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_HOME"
sha256sum --quiet -c "$R/source.sha256"
cp "$CHECKPOINT" checkpoint-with-optimizer.pt
echo "$DIGEST  checkpoint-with-optimizer.pt" | sha256sum --quiet -c -
lscpu > hardware.txt
"$ENV/bin/python" -c 'import torch; p=torch.load("checkpoint-with-optimizer.pt",map_location="cpu",weights_only=True); s=p["model"]; assert s["_extra_state"]["train_infos"]["step"] == 500 and p["optimizer"]["state"]; torch.save(s,"native.pt")'
"$ENV/bin/dp" --pt-expt freeze -c native.pt -o step500.pt2 >freeze.log 2>&1
"$ENV/bin/python" "$R/score.py" accept native.pt step500.pt2 "$R/train.extxyz" acceptance.json >accept.log 2>&1
"$ENV/bin/python" "$R/score.py" score step500.pt2 acceptance.json "$R/validation.extxyz" validation.jsonl >validation.log 2>&1
test "$(wc -l <validation.jsonl)" = 51
sha256sum checkpoint-with-optimizer.pt native.pt step500.pt2 freeze.log acceptance.json accept.log validation.jsonl validation.log hardware.txt > results.sha256
date -Is > completed.txt

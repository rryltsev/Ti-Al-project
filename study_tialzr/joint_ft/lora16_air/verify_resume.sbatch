#!/bin/bash -l
#SBATCH --job-name=joint-lora-verify-resume
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:12:00
#SBATCH --output=slurm-%j.out
set -eo pipefail
umask 077
ulimit -c 0
R=$SLURM_SUBMIT_DIR
cd "$R"
sha256sum --quiet -c payload.sha256
source "$R/runtime.sh"
GCC=/home/u2626/.conda/envs/gcc15
export PATH="$GCC/bin:$CONDA_PREFIX/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$GCC/lib:${LD_LIBRARY_PATH:-}"
export CC="$GCC/bin/x86_64-conda-linux-gnu-gcc" CXX="$GCC/bin/x86_64-conda-linux-gnu-g++"
export CUDA_VISIBLE_DEVICES="" DEVICE=cpu DP_TRITON_INFER=0 DP_CUDA_INFER=0 DP_TF32_INFER=0 DP_AMP_INFER=0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export DP_INTRA_OP_PARALLELISM_THREADS="$OMP_NUM_THREADS" DP_INTER_OP_PARALLELISM_THREADS=1
prior=$(cat predecessor.txt)
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
export LORA_BASE="$PRE" LORA_SAVE_FREQ=50
export LORA_RESTART=$(python "$R/locate_checkpoint.py" "$prior")
test -s "$LORA_RESTART"
python "$R/prepare_joint.py" "$R/data" "$AIR_CONFIG" "$PRE"
python "$R/verify_resume.py" --pt train input.json --init-model "$PRE" >verify.log 2>&1
test -s restore-verified.json
sha256sum restore-verified.json restart-equivalence.json > results.sha256
date -Is > completed.txt

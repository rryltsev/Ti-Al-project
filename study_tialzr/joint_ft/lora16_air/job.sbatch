#!/bin/bash -l
#SBATCH --job-name=joint-air-lora16-fit
#SBATCH --partition=debug
#SBATCH --exclude=tesla31,tesla32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=28G
#SBATCH --time=01:29:00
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
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export DP_INTRA_OP_PARALLELISM_THREADS="$OMP_NUM_THREADS" DP_INTER_OP_PARALLELISM_THREADS=1
mkdir "job-$SLURM_JOB_ID"
cd "job-$SLURM_JOB_ID"
lscpu > hardware.txt
sha256sum "$PRE" "$AIR_CONFIG" > source.sha256
python "$R/prepare_joint.py" "$R/data" "$AIR_CONFIG" "$PRE"
python "$R/train.py" --pt train input.json --init-model "$PRE" > train.log 2>&1
test -s training-summary.json
sha256sum adapter.pt adapted.pt checkpoints/model.ckpt-1000.pt parameters.json training-summary.json initial-equivalence.json final-equivalence.json merged-reference.json source_counts.json source.sha256 input.json lcurve.out hardware.txt train.log > results.sha256
date -Is > completed.txt

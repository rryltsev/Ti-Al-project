#!/bin/bash -l
#SBATCH -J panel-cair
#SBATCH -p apollo
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
set -eo pipefail
ROOT="$PWD"
ENV=/home/u2626/.conda/envs/ase_deepmd_fit_dp4
GCC=/home/u2626/.conda/envs/gcc15
source /misc/home4/u2626/SOFT/anaconda3/bin/activate "$ENV"
export PATH="$GCC/bin:$ENV/bin:$PATH"
export CC="$GCC/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$GCC/bin/x86_64-conda-linux-gnu-g++"
export LD_LIBRARY_PATH="$ENV/lib:$GCC/lib:${LD_LIBRARY_PATH:-}"
export XDG_CACHE_HOME="$ROOT/cache" TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor" TRITON_HOME="$ROOT/cache/triton"
export CUDA_VISIBLE_DEVICES="" DP_TRITON_INFER=2 DP_CUDA_INFER=0 DP_TF32_INFER=0 DP_AMP_INFER=0
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTRA_OP_PARALLELISM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTER_OP_PARALLELISM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=2 PYTHONUNBUFFERED=1
MODEL=/misc/home6/u2626/ml_models/deepmd/dpa4c/models/DPA4C-Air-OMat24-v20260819.pt
mkdir -p "$XDG_CACHE_HOME" "$TRITON_HOME"
echo "host=$(hostname) id=$(id -un) job=$SLURM_JOB_ID"
sha256sum "$MODEL" evaluation.extxyz
"$ENV/bin/dp" --pt-expt freeze -c "$MODEL" -o model.pt2
"$ENV/bin/python" evaluate_panel.py "$MODEL" "$ROOT/model.pt2" "$ROOT/evaluation.extxyz"

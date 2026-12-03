#!/bin/bash -l
#SBATCH -J panel-cair-more
#SBATCH -p debug,apollo
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
set -eo pipefail
ENV=/home/u2626/.conda/envs/ase_deepmd_fit_dp4
GCC=/home/u2626/.conda/envs/gcc15
source /misc/home4/u2626/SOFT/anaconda3/bin/activate "$ENV"
export PATH="$GCC/bin:$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:$GCC/lib:${LD_LIBRARY_PATH:-}"
export CC="$GCC/bin/x86_64-conda-linux-gnu-gcc" CXX="$GCC/bin/x86_64-conda-linux-gnu-g++"
export TORCHINDUCTOR_COMPILE_THREADS=2
export XDG_CACHE_HOME="$PWD/cache" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_HOME="$PWD/cache/triton"
export CUDA_VISIBLE_DEVICES="" DP_TRITON_INFER=2 DP_CUDA_INFER=0 DP_TF32_INFER=0 DP_AMP_INFER=0
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTRA_OP_PARALLELISM_THREADS="$SLURM_CPUS_PER_TASK" DP_INTER_OP_PARALLELISM_THREADS=1
export PYTHONUNBUFFERED=1
MODEL=/misc/home6/u2626/ml_models/deepmd/dpa4c/models/DPA4C-Air-OMat24-v20260819.pt
mkdir -p "$XDG_CACHE_HOME" "$TRITON_HOME"
INPUT=/misc/home6/u2626/tial-fm-panel-20261203-air-secondary-01/secondary_inputs.extxyz
echo "c01c8b6fdf1577113095e14defb0970f1964de57af21d27dd6630db2689e55c7  $INPUT" | sha256sum --check
lscpu | grep -E '^Model name|^Flags'
"$ENV/bin/python" -c 'import torch,deepmd; print("torch=",torch.__version__,"CPU capability=",torch.backends.cpu.get_cpu_capability())'
"$ENV/bin/dp" --pt-expt freeze -c "$MODEL" -o model.pt2
"$ENV/bin/python" ../evaluate_panel.py "$MODEL" "$PWD/model.pt2" "$INPUT"

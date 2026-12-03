#!/bin/bash
#SBATCH --job-name=air-pilot-diag
#SBATCH --partition=v100
#SBATCH --account=imet-2026-2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=slurm-%j.out
set -o pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum --quiet -c payload.sha256 || exit 1
date -Is
hostname
echo "Slurm allocated ${SLURM_JOB_GPUS:-unset}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cat /proc/driver/nvidia/version
for d in /sys/module/nvidia/version /proc/driver/nvidia/gpus/*/information; do
  if [[ -r "$d" ]]; then cat "$d"; fi
done
which nvidia-smi
echo "Default NVIDIA libraries"
ldconfig -p | grep -E 'lib(nvidia-ml|cuda)\.so' 
for library in $(ldconfig -p | awk '/lib(nvidia-ml|cuda)\.so/ {print $NF}' | sort -u); do
  readlink -f "$library"
done
nvidia-smi -L; echo "System NVML rc=$?"
env -u LD_LIBRARY_PATH nvidia-smi -L; echo "Clean library path NVML rc=$?"
echo "Installed driver-library files"
for d in /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/nvidia /usr/local/nvidia /usr/local/cuda/compat /opt/cuda-13.0/compat /opt/nvidia; do
  if [[ -d "$d" ]]; then find "$d" -maxdepth 5 \( -name 'libcuda.so*' -o -name 'libnvidia-ml.so*' \) -print; fi
done
source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_deepmd_fit_dp4
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
echo "Accepted environment"
nvidia-smi -L; echo "Conda NVML rc=$?"
srun --ntasks=1 --cpus-per-task=2 --gpus-per-task=a100:1 python -u -c '
import ctypes as ct, os, torch
print("Slurm:",os.environ.get("SLURM_STEP_GPUS"), "CUDA_VISIBLE_DEVICES:",os.environ.get("CUDA_VISIBLE_DEVICES"))
with open("/proc/driver/nvidia/version") as f: print(f.read().strip())
lib=ct.CDLL("libcuda.so.1")
api=ct.c_int()
print("cuDriverGetVersion",lib.cuDriverGetVersion(ct.byref(api)),api.value)
rc=lib.cuInit(0)
err=ct.c_char_p()
lib.cuGetErrorString(rc,ct.byref(err))
print("CUDA initialization",rc,err.value)
print("PyTorch",torch.__version__,"CUDA",torch.version.cuda)
print("Torch device count",torch.cuda.device_count())
try:
    torch.cuda.init()
    print("Torch GPU",torch.cuda.get_device_name(), "single tensor",torch.ones(1,device="cuda").cpu())
except Exception as e:
    print(type(e).__name__, str(e))
'
date -Is

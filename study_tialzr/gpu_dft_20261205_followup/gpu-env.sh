# NVHPC 25.9
NVHPC=/misc/home4/u2626/SOFT/nvidia_hpc_sdk/Linux_x86_64/25.9

# Exact HPC-X Open MPI installation used to build VASP
HPCX=$NVHPC/comm_libs/hpcx
OMPI=$NVHPC/comm_libs/13.0/hpcx/hpcx-2.24/ompi

# Runtime paths
export PATH=$HPCX/bin:$NVHPC/compilers/bin:$PATH
export LD_LIBRARY_PATH=$HPCX/lib:$OMPI/lib:$NVHPC/compilers/lib:${LD_LIBRARY_PATH:-}

# QD library
QD=$NVHPC/compilers/extras/qd/lib
export LD_LIBRARY_PATH=$QD:$LD_LIBRARY_PATH

# HDF5 1.14.6
HDF5=/misc/home4/u2626/SOFT/hdf5-nvhpc
export LD_LIBRARY_PATH=$HDF5/lib:$LD_LIBRARY_PATH

# Conda environment with TensorFlow / GRACE
source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_project_grace_upd

TF_LIB_PATH=/home/u2626/.conda/envs/ase_project_grace_upd/lib/python3.11/site-packages/tensorflow
export LD_LIBRARY_PATH=$TF_LIB_PATH:$LD_LIBRARY_PATH

# Open MPI runtime prefix
export OPAL_PREFIX=$OMPI

# OpenMP: 8 CPU threads for one MPI rank
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_STACKSIZE=2048m
export OMP_PLACES=cores
export OMP_PROC_BIND=close

# VASP executable
VASP=/misc/home4/u2626/SOFT/vasp.6.6.1_gpu_grace/bin/vasp_std

echo "===== SLURM ALLOCATION ====="
echo "JOB_ID=$SLURM_JOB_ID"
echo "PARTITION=$SLURM_JOB_PARTITION"
echo "NODELIST=$SLURM_JOB_NODELIST"
echo "NTASKS=$SLURM_NTASKS"
echo "CPUS_PER_TASK=$SLURM_CPUS_PER_TASK"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "GPU_REQUEST=a100:${SLURM_GPUS_ON_NODE:-0}"

# --- Automatic HCA detection with HCOLL fallback ---
HCOLL_MAIN_IB=""

for port in /sys/class/infiniband/*/ports/*; do
    [ -r "$port/state" ] || continue
    [ -r "$port/link_layer" ] || continue

    STATE=$(cat "$port/state")
    LINK_LAYER=$(cat "$port/link_layer")

    if [[ "$STATE" == *ACTIVE* && "$LINK_LAYER" == "InfiniBand" ]]; then
        DEVICE=$(basename "$(dirname "$(dirname "$port")")")
        PORT=${port##*/}
        HCOLL_MAIN_IB="${DEVICE}:${PORT}"
        break
    fi
done

if [[ -n "$HCOLL_MAIN_IB" ]]; then
    export HCOLL_MAIN_IB
    echo "HCOLL: enabled, HCA=$HCOLL_MAIN_IB"
    MPI_HCOLL_ARGS=(-x HCOLL_MAIN_IB)
else
    export OMPI_MCA_coll_hcoll_enable=0
    echo "HCOLL: disabled, no active InfiniBand HCA"
    MPI_HCOLL_ARGS=()
fi


export VASP OMPI

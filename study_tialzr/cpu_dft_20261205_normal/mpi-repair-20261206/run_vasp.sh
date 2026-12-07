#!/bin/bash
#SBATCH -t 1200
#SBATCH -n 16
#SBATCH --nodes=1-1
#SBATCH --ntasks-per-node=16
#SBATCH --mincpus=16
#SBATCH --cpus-per-task=1
#SBATCH -p apollo
#SBATCH --mem-per-cpu=4G
#SBATCH --job-name=vasp_grace
#SBATCH --output=slurm-%j.out
#SBATCH --signal=B:USR1@300
#SBATCH --no-requeue
set -eo pipefail
intel=/misc/umt_shared/opt/intel/compilers_and_libraries_2020.0.166/linux
mpi=/misc/umt_shared/opt/intel/compilers_and_libraries_2017.2.174/linux/mpi/intel64
export I_MPI_ROOT="${mpi%/intel64}"
export PATH="$mpi/bin:$intel/bin/intel64:$PATH"
export LD_LIBRARY_PATH="$mpi/lib/release:$mpi/lib:$intel/compiler/lib/intel64_lin:$intel/mkl/lib/intel64:${LD_LIBRARY_PATH:-}"
export I_MPI_F90=ifort
source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_project_grace_upd
export LD_LIBRARY_PATH="/home/u2626/.conda/envs/ase_project_grace_upd/lib/python3.11/site-packages/tensorflow:/home/u2626/_scratch2/home4/SOFT/hdf5/lib:$LD_LIBRARY_PATH"
export FORT_BUFFERED=false OMP_NUM_THREADS=1 SLURM_EXPORT_ENV=ALL
exec /misc/home4/u2626/.conda/envs/ase_project_grace_upd/bin/python -Bu /misc/home6/u2626/sacred_anchor_dataset/logs/tialzr_recovery_20261202/cpu-normal-20261205/mpi-repair-20261206/launch.py

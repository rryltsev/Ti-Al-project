#!/bin/bash
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --gres=gpu:a100:2
#SBATCH --time=20:00:00
#SBATCH --dependency=afterany:21050606
#SBATCH --signal=B:USR1@480
#SBATCH --output=block-%j.log
#SBATCH --error=block-%j.log
#SBATCH --no-requeue
set -eo pipefail
umask 077
cd /misc/home6/u2626/tialzr-gpu-dft-20261205-followup-01
[[ $(id -un) == u2626 && "$SLURM_JOB_PARTITION" == v100 && "$SLURM_NTASKS" == 2 && "$SLURM_CPUS_PER_TASK" == 8 ]]
source ./gpu-env.sh
export SLURM_EXPORT_ENV=ALL
unset SBATCH_EXPORT SBATCH_EXPORT_FILE
ldd "$VASP" > "ldd-$SLURM_JOB_ID.log"
if grep -F 'not found' "ldd-$SLURM_JOB_ID.log"; then exit 3; fi
exec /misc/home4/u2626/.conda/envs/ase_project_grace_upd/bin/python -Bu worker.py

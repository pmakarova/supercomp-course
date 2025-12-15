#!/bin/bash
#SBATCH --job-name=heat_python_mpi
#SBATCH --output=python_mpi_%j.out
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=28
#SBATCH --time=00:10:00
#SBATCH --partition=tornado

echo "Date              = $(date)"
echo "Hostname          = $(hostname -s)"
echo "Working Directory = $(pwd)"
echo ""
echo "Number of Nodes Allocated = $SLURM_JOB_NUM_NODES"
echo "Number of Tasks Allocated = $SLURM_NTASKS"

module load mpi/openmpi/4.1.6/gcc/11
module load python/3.12

for procs in 1 2 4 8 16 28 56 112; do
    echo "=== Running with $procs processes ==="
    mpiexec -n $procs python3 heat2d_mpi.py
    echo ""
done
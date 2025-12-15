#!/bin/bash
#SBATCH --job-name=heat_mpi
#SBATCH --output=mpi_%j.out
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=28
#SBATCH --time=04:00:00
#SBATCH --partition=tornado

module load mpi/openmpi/4.1.6/gcc/11
mpicc -O3 heat2d_mpi.c -o heat2d_mpi

for p in 1 2 4 8 14 28 56 112; do
    echo "=== Running with $p procs ==="
    mpirun -np $p ./heat2d_mpi
done
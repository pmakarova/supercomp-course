#!/bin/bash
#SBATCH --job-name=heat_omp
#SBATCH --output=openmp_%j.out
#SBATCH --cpus-per-task=48
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --partition=tornado

echo "Date              = $(date)"
echo "Hostname          = $(hostname -s)"
echo "Working Directory = $(pwd)"
echo ""
echo "CPUs per task = $SLURM_CPUS_PER_TASK"

module load mpi/openmpi/4.1.6/gcc/11
mpicc -std=c99 -O3 -fopenmp -o heat2d_openmp heat2d_openmp.c -lm

echo "=== OpenMP Scaling Study ==="
for threads in 1 2 4 8 16 24 32 48; do
    echo "=== Running with $threads threads ==="
    export OMP_NUM_THREADS=$threads
    time ./heat2d_openmp $threads
    echo ""
done

#!/bin/bash
#SBATCH --job-name=heat_pthreads
#SBATCH --output=pthreads_%j.out
#SBATCH --cpus-per-task=48
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --partition=tornado

echo "Date              = $(date)"
echo "Hostname          = $(hostname -s)"
echo "Working Directory = $(pwd)"
echo ""
echo "CPUs per task = $SLURM_CPUS_PER_TASK"

gcc -std=gnu99 -O3 -pthread -o heat2d_pthreads heat2d_pthreads.c -lm

for threads in 1 2 4 8 16 24 32 48; do
    echo "=== Running with $threads threads ==="
    time -p ./heat2d_pthreads $threads
    echo ""
done
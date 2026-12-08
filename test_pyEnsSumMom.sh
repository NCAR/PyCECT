#!/bin/bash
#PBS -A NCGD0067
#PBS -N ensSumMom
#PBS -q main
#PBS -l select=16:mpiprocs=3
#PBS -l walltime=2:00:00
#PBS -j oe


module load conda
conda activate npl

mpiexec -n 48 -ppn 3 python -u pyEnsSumMom6.py --verbose --indir /glade/derecho/scratch/abaker/mom6/short_ensfiles --jsonfile mom6_ensemble.json --ntsteps 48 --esize 120 --sumfile  /glade/derecho/scratch/abaker/mom6/1day_120_mom6_ensemble_sum.nc  --mach derecho

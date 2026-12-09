#!/bin/sh

#PBS -A NTDD0004
#PBS -N mom-CECT
#PBS -q main
#PBS -l select=1:ncpus=1:mpiprocs=1
#PBS -l walltime=0:45:00
#PBS -j oe

module load conda
conda activate npl

export TMPDIR=/glade/derecho/scratch/$USER/temp
mkdir -p $TMPDIR

#test evey file
python pyCECT.py --mom --sumfile /glade/derecho/scratch/abaker/mom6/std_1yr_40_mom6_ensemble_sum.nc --indir /glade/campaign/cisl/asap/abaker/mom6/4yr_monthly_ensfiles --input_glob 0001-12

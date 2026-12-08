#!/bin/sh
#PBS -A NTDD0004
#PBS -N ensSum
#PBS -q main
#PBS -l select=20:ncpus=32:mpiprocs=32
#PBS -l walltime=0:20:00
#PBS -j oe
#PBS -M abaker@ucar.edu

module load conda
conda activate npl

export TMPDIR=/glade/derecho/scratch/$USER/temp
mkdir -p $TMPDIR

mpiexec -n 640 -ppn 32 python pyEnsSum.py --esize 2200 --indir /glade/campaign/cisl/asap/pycect_sample_data/cam6_4_215/uf_files> --sumfile cam_audit_sum.nc  --tslice 0 --tag cam6_4_215 --compset FHISTC --res ne30 --mach derecho --verbose --jsonfile empty_excluded.json

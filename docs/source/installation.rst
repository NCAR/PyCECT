============
Installation
============

The pyCECT tools are Python scripts that are run directly from a copy of the
repository (there is no separate install step).

1. Get the code:

   ``git clone https://github.com/NCAR/PyCECT.git``

   (or download a release from https://github.com/NCAR/PyCECT/releases)

2. Set up a Python 3 environment with these packages (see ``requirements.txt``):

   * numpy
   * scipy
   * netcdf4
   * mpi4py

   On NCAR's Derecho machine, the NCAR Python Library (NPL) environment has all of these:

   ``module load conda``

   ``conda activate npl``

   Elsewhere, you can create a conda environment from the file in the repository:

   ``conda env create -f ci/environment.yml``

   ``conda activate pycect``

   Note that mpi4py needs an MPI library. The summary-file tools (pyEnsSum.py,
   pyEnsSumPop.py, and pyEnsSumMPAS.py) run in parallel with MPI by default
   (use ``--mpi_disable`` to run in serial). pyCECT.py runs in serial.

3. Check that the scripts run:

   ``python pyCECT.py -h``

   ``python pyEnsSum.py -h``

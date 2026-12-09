
pyEnsSumMom6 (experimental)
=============================

.. warning::

   MOM-ECT (pyEnsSumMom6.py and ``pyCECT.py --mom``) is under development.
   It has been tested on a limited set of cases. Options, defaults, and the
   summary file format may change in future releases, so summary files made
   now may need to be regenerated. Please contact us with any questions or
   issues.

The verification tools in the CECT suite all require an *ensemble summary
file*, which contains statistics describing the ensemble distribution.
pyEnsSumMom6 can be used to create a MOM6 (ocean component) ensemble summary
file. For each variable, the summary file contains the ensemble mean and
standard deviation at every grid point for each timeslice.

(Note: to generate a summary file for UF-CAM-ECT/CAM-ECT, POP-ECT or MPAS-ECT,
you must use pyEnsSum.py, pyEnsSumPop.py, or pyEnsSumMPAS.py, each of which
have their own corresponding instructions.)


To use pyEnsSumMom6:
--------------------------

1. On NCAR's Derecho machine:

   An example script is given in ``test_pyEnsSumMom.sh``.  Modify as needed and do:

   ``qsub test_pyEnsSumMom.sh``

   Note that the python environment is loaded in the script:

   ``module load conda``

   ``conda activate npl``

2.  Otherwise you need these packages (see ``requirements.txt``):

         * numpy
         * scipy
         * netcdf4
         * mpi4py

3. To see all options (and defaults):

   ``python pyEnsSumMom6.py -h``


Notes:
----------------

1. The json file (``--jsonfile``, default ``mom6_ensemble.json``) lists the
   variables to include in the summary file, grouped by where they are on the
   MOM6 grid:

   * ``Var_zl_yh_xh``: layer variables at tracer points (e.g., thetao, so)
   * ``Var_zi_yh_xh``: interface variables at tracer points (e.g., e)
   * ``Var_zl_yh_xq``: layer variables at u points (e.g., uo)
   * ``Var_zl_yq_xh``: layer variables at v points (e.g., vo)

   Each group must contain at least one variable. The provided
   ``mom6_ensemble.json`` uses thetao, so, e, uo, and vo.

2. The ensemble files can be organized in one of two ways:

   * *Monthly files (the default):* one file per member per month, with file
     names that end in the year and month (``YYYY-MM.nc``) and that sort by
     member first (all months for member 0, then member 1, ...). Each month is
     one timeslice. Choose the months with ``--nyear``, ``--nmonth``,
     ``--start_year``, and ``--start_month`` (defaults: 1 year of 12 months,
     starting in year 1, month 1).

   * *Files with several time steps:* one file per member, each with ``<num>``
     time steps. Use ``--ntsteps <num>``. Each time step is one timeslice, and
     ``--nyear``, ``--nmonth``, ``--start_year``, and ``--start_month`` are ignored.

3. When running in parallel (the default), the number of MPI tasks must equal
   the number of timeslices (``--nyear`` x ``--nmonth``, or ``--ntsteps``). Each
   task holds every member of its timeslice in memory, so use only a few tasks
   per node (``test_pyEnsSumMom.sh`` uses 3 per node). Use ``--mpi_disable`` to
   run in serial.

4. ``--esize`` (default 40) is the number of ensemble members. If ``--indir``
   contains more members than this, the first ``--esize`` members are used,
   or use ``--rand`` (and optionally ``--seed <num>``) to pick them at random.
   The members used are recorded in the summary file.

5. The summary file stores the time units and calendar of the ensemble, so
   pyCECT.py can test runs whose time uses a different reference date.

6. Note that ``--tag``, ``--res``, and ``--mach`` only affect the metadata in the
   summary file.


Example:
----------------------------------------
(Note: this example is based on test_pyEnsSumMom.sh; replace the paths with your own.)

*To generate a summary file for a 120 member ensemble whose files each contain 48 time steps:*

  ``mpiexec -n 48 -ppn 3 python pyEnsSumMom6.py --verbose --indir /path/to/ensemble_files --jsonfile mom6_ensemble.json --ntsteps 48 --esize 120 --sumfile mom6_ensemble_sum.nc --mach derecho``

*To generate a summary file for a 40 member ensemble from one year of monthly files (12 MPI tasks, one per month):*

  ``mpiexec -n 12 -ppn 3 python pyEnsSumMom6.py --verbose --indir /path/to/ensemble_files --jsonfile mom6_ensemble.json --nyear 1 --nmonth 12 --esize 40 --sumfile mom6_ensemble_sum.nc --mach derecho``

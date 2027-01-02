=======================
Resistivity Calculation
=======================

Use ``cal_mode: resistivity`` for a metal. **QTrans** computes the
:ref:`conductivity tensor <theory_conductivity>` at the requested
temperature and obtains the :ref:`resistivity <theory_resistivity>` by
matrix inversion. To reuse an input from the
:ref:`conductivity tutorial <tutorial-conductivity>`, change
``basic.cal_mode`` and choose a fresh output directory.

Bulk fcc Al
-----------

Save the following input as ``rho.yaml`` in the Al example directory
``tutorials/Al/openmx/resistivity/``. The paths assume the input data
are in ``../data/``. The coarse meshes illustrate the workflow. Check convergence
with respect to sampling, broadening and energy windows before comparing
with experiment.

.. code-block:: yaml

    basic:
      cal_mode: 'resistivity'
      graph_data_path_uc: ../data/graph_data.npz
      nao_max: 14
      Ham_type: openmx
      outdir: ./rho_300K

    advanced:
      read_sparse_grad_mat: True

    phonon:
      supercell_matrix: [[3.0, 0.0, 0.0], [0, 3, 0], [0, 0, 3]]
      unitcell_filename: ../data/Al-pri.vasp
      force_infos_filename: ../data/FORCE_SETS

    epc:
      grad_mat_path: ../data/grad_mat_sparse.npy
      mat_info_sc_path: ../data/mat_info_sc.npy
      cell_range_cut: [2,2,2]
      phonon_frequency_cutoff: 0.5

    transport:
      k_size: [16,16,16]
      q_size: [16,16,16]
      bands_indices: '1-6'
      temperature: 300.0
      smeark: 40
      smearq: 40
      gauss_type: 0
      e_thr: 120

    conductivity:
      mob_level: erta
      over_band_edge: 0.2

Run the calculation from that directory.

.. code-block:: bash

    mpirun -np 8 QTrans_run --config rho.yaml

The default solver is ERTA. For an iterative calculation, set
:ref:`mob_level <cal_mob_level>` to ``ibte`` and check that the iterations
converge. The solver settings belong in the ``conductivity`` block.

Reading the result
------------------

The log and ``rho_300K/resistivity.dat`` give the Cartesian tensor.

* For bulk Al, the three diagonal entries in :math:`\mu\Omega\,\mathrm{cm}`
  should agree by cubic symmetry. Off-diagonal entries should be nearly
  zero. In anisotropic metals, use the appropriate tensor component.
* For a sheet in the xy plane, set ``advanced.system_2D: true`` and use
  one k and q point along z. The in-plane result is a two-by-two sheet
  resistance tensor in ohms per square.

Transport spectra
-----------------

To obtain ``a2f.dat`` separately, change ``basic.cal_mode`` to
``transport_spectrum``, choose a new ``basic.outdir``, and replace the
``conductivity`` block with the following optional grid settings.

.. code-block:: yaml

    transport_spectrum:
      omega_range: [0, 50]
      omega_step: 0.05

For nonmagnetic Al, the columns are phonon energy in meV,
:math:`\alpha_{\mathrm{tr}}^2F(\omega)`, and :math:`\alpha^2F(\omega)`.
See :ref:`theory_transport_spectrum` for the definitions.

.. note::

    Older inputs may contain a ``resistivity`` block. This block is ignored
    with a warning in resistivity calculations. Remove ``ziman_nc`` and move
    any spectral grid settings to a separate ``transport_spectrum`` run.

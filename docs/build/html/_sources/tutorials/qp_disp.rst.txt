.. _tutorial-dispersion:

============================
Dispersion of Quasiparticle
============================

In this tutorial, we introduce the calculation of quasiparticle dispersion using **QTrans**.

-------------------------------------
Electronic dispersion of Si
-------------------------------------

This tutorial illustrates the calculation of the electron dispersion of the semiconductor Si.
The Si tutorial is located in ``tutorials/Si/openmx/ele-band/``.
All necessary data files are available in ``tutorials/Si/openmx/data/``.

Enter ``tutorials/Si/openmx/ele-band/``, where you will find the input file ``input-ele.yaml`` and
the ``ref/`` folder containing reference outputs:

.. code-block:: none

    cd tutorials/Si/openmx/ele-band/ && ls
    input-ele.yaml ref/

In the input file ``input-ele.yaml``, we specify ``cal_mode: 'band'`` to calculate the electronic band structure.
If the tags ``high_symmetry_points`` and ``high_symmetry_labels`` are not provided, **QTrans** will automatically
generate high-symmetry points and the corresponding k-path.
These tags can also be manually specified to customize the band path.
Here we comment out these two tags to use the automatically generated k-path.
The number of k-points along the path, ``nks_path``, is set to 1000 to ensure better resolution.

The complete ``input-ele.yaml`` is:

.. code-block:: yaml

    basic:
      cal_mode: 'band'
      graph_data_path_uc: ../data/graph_data.npz
      nao_max: 14
      Ham_type: openmx
      outdir: './'

    dispersion:
      nks_path: 1000

We are ready to launch the **QTrans** calculation with:

.. code-block:: none

    mpirun -np 8 QTrans_run --config ./input-ele.yaml > ele_band.out

After the calculation, **QTrans** will generate two output files: ``bands.dispersion`` and ``high_symmetry_path.dat``.
``bands.dispersion`` contains the band structure data with the following format:

.. code-block:: none

    # k_label: $GAMMA$ $X$ $U$ $K$ $GAMMA$ $L$ $W$ $X$
    # k_node: 0.0000000000  0.0973729602  0.1317995005  0.1914280173  0.2947076380  0.3790350952  0.4478881757  0.4965746558
    # k_path    band_1(eV)    band_2(eV)    band_3(eV)    ...
    0.0000000000    -15.0936100706    -3.1638046320    -3.1638046162    ...
    0.0004968008    -15.0935005007    -3.1644929458    -3.1643020545    ...
    ...

The first line contains the high-symmetry k-point labels, and the second line gives the corresponding positions along the band path.
The third comment line names the columns. Each data row contains the distance along the path
followed by the energies in eV at that k-point. Nonmagnetic and noncollinear calculations
write one column per selected band. Collinear calculations write adjacent spin pairs
in the order ``band_1_up(eV)``, ``band_1_down(eV)``, ``band_2_up(eV)``, ``band_2_down(eV)``, and so on.
Band numbers follow the original one-based indices selected by ``dispersion_select_index``
for ordinary paths. With ``disp_renormalize``, they follow the active ``bands_indices`` instead.
All high-symmetry k-point labels and their fractional coordinates are listed in the file ``ele_band.out``.

Older files repeat the path in separate blocks for each band. To plot the new matrix
directly, read all columns after the first without reshaping the rows.

.. code-block:: python

    import matplotlib.pyplot as plt
    import numpy as np

    data = np.loadtxt("bands.dispersion", ndmin=2)
    plt.plot(data[:, 0], data[:, 1:])

``high_symmetry_path.dat`` stores the fractional coordinates of each k-point in the following format:

.. code-block:: none

    # nks = 1000
    0.0000000000    0.0000000000    0.0000000000
    0.0025510204    0.0000000000    0.0025510204
    ...
    ...

One should note that the energy values for each band shown here are obtained directly from solving the Hamiltonian,
and are not shifted relative to the Fermi level. The Fermi level can be determined separately through a DOS calculation,
see the :ref:`DOS of Quasiparticle <tutorial-dos>` section. Use the VBM obtained from the same electronic data as the reference energy.
The band structure is shifted accordingly and plotted in Figure 1.

.. figure:: ../_static/band_Si.png
   :alt: band_Si.png
   :width: 600px
   :height: 600px
   :scale: 75 %

   **Figure 1:**  Calculated electron dispersion of Si. The Fermi level is aligned
   with the valence band maximum (VBM).

-------------------------------------
Phonon dispersion of Si
-------------------------------------

This tutorial illustrates the calculation of the phonon dispersion of the semiconductor Si.
The Si tutorial is located in ``tutorials/Si/openmx/ph-band/``.
All necessary data files are available in ``tutorials/Si/openmx/data/``.

Enter ``tutorials/Si/openmx/ph-band/``, where you will find the input file ``input-ph.yaml`` and
the ``ref/`` folder containing reference outputs:

.. code-block:: none

    cd tutorials/Si/openmx/ph-band/ && ls
    input-ph.yaml ref/

In the input file ``input-ph.yaml``, we specify ``cal_mode: 'phonon'`` to calculate the phonon band structures.
The ``phonon`` block supplies the structure and force data for the dynamical matrix.
Here we also use the automatically generated high-symmetry path.
The number of k-points along the path, ``nks_path``, is set to 1000 to ensure better resolution.

The complete ``input-ph.yaml`` is:

.. code-block:: yaml

    basic:
      cal_mode: 'phonon'
      graph_data_path_uc: ../data/graph_data.npz
      nao_max: 14
      Ham_type: openmx
      outdir: './'

    phonon:
      supercell_matrix: [[4.0, 0.0, 0.0], [0, 4, 0], [0, 0, 4]]
      unitcell_filename: ../data/Si-pri.vasp
      force_infos_filename: ../data/FORCE_SETS

    dispersion:
      nks_path: 1000

Launch the **QTrans** calculation with:

.. code-block:: none

    mpirun -np 8 QTrans_run --config ./input-ph.yaml > ph_band.out

After the calculation, **QTrans** generates two output files: ``phbands.dispersion`` and ``high_symmetry_path.dat``,
similar to the case of electronic band dispersion. For a line path, the first two comments
give the q-point labels and node positions. The third comment and data rows look like this:

.. code-block:: none

    # q_path    branch_1(meV)    branch_2(meV)    branch_3(meV)    ...
    0.0000000000    -0.0000004370    0.0000010943    0.0000013335    ...
    0.0004968008    0.1920437727    0.1920437727    0.3273187469    ...
    ...

Each row contains the path distance and one energy in meV per selected phonon branch.
The header retains the original one-based branch numbers. The ``disp_renormalize`` and
``disp_lambda`` workflows output all branches. Negative values are preserved.
The same plotting example works with ``phbands.dispersion`` in place of ``bands.dispersion``.

We can also plot the phonon dispersion of Si, as shown in Figure 2.

.. figure:: ../_static/band_Si_ph.png
   :alt: band_Si_ph.png
   :width: 600px
   :height: 600px
   :scale: 75 %

   **Figure 2:**  Calculated phonon dispersion of Si.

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
    0.0000000000    -15.0936100706
    0.0004968008    -15.0935005007
    0.0009936016    -15.0931717829
    ...
    ...

The first line contains the high-symmetry k-point labels, and the second line gives the corresponding positions along the band path.
The remaining lines list the k-point distance (first column) and the energy values (second column).
For collinear magnetic materials, the file includes three columns: the k-point distance (first column),
the spin-up energy values (second column), and the spin-down energy values (third column).
All high-symmetry k-point labels and their fractional coordinates are listed in the file ``ele_band.out``.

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
similar to the case of electronic band dispersion. However, the unit of energy in ``phbands.dispersion`` is meV.

We can also plot the phonon dispersion of Si, as shown in Figure 2.

.. figure:: ../_static/band_Si_ph.png
   :alt: band_Si_ph.png
   :width: 600px
   :height: 600px
   :scale: 75 %

   **Figure 2:**  Calculated phonon dispersion of Si.

.. _electron-self-energy-modes:

Electron self-energy by phonon branch and q
------------------------------------------

Merge this fragment into a complete band-renormalization
input containing the original structure, phonons, gradients, band selection,
and integration meshes:

.. code-block:: yaml

    basic:
      cal_mode: band
      outdir: ./new_mode_run
    advanced:
      read_sparse_grad_mat: True
      magnetic_type: none
      soc_switch: False
    dispersion:
      disp_renormalize: True
      band_grid_mode: False
    phonon:
      apply_correction: False
      quadrupole_correction: False
    transport:
      bands_indices: '55-57'
    self-energy:
      SE_type: electron
      SE_mode_resolved: True
      SE_mode_k_indices: [1]  # Example: choose the required path indices, starting at 1.
      SE_mode_bands: [56]     # Absolute initial band number; retain final bands 55-57.
      SE_mode_energies_eV: [-0.200, 0.0, 0.010]  # [min, max, step] in eV; null saves the full grid.
      SE_erange: [-0.200, 0.0, 0.005]

The new option defaults to ``False``. It saves all branches and does not alter
the initial/final band selection, phonon cutoff, occupations, or q weights.
The initial and final electron bands still share ``transport.bands_indices``;
do not reduce that selection to one initial band if other final bands are
needed. Only the nonmagnetic, no-SOC, sparse, no-long-range-correction band
path is supported for this output. Unsupported input combinations fail
explicitly, including ``band_grid_mode: True``.

The NPZ file is ``<outdir>/self_energy/electron_self_energy_modes.npz``.
Existing ``electron-se-N.dat`` and ``electron.spectrum`` files retain their
format. An existing NPZ or qnu directory is never overwritten; all MPI ranks report the error.
If writing fails after exclusive creation, a partial file is retained and the
run fails. Use a new output directory on retry.

.. list-table:: NPZ fields (load with ``allow_pickle=False``)
   :header-rows: 1
   :widths: 26 28 46

   * - Field
     - Shape / dtype
     - Meaning
   * - ``sigma_mode_eV``
     - ``(Nk, Nb, 3Nat, NE)``, complex128
     - Branch contributions, summed over q and final electron bands.
   * - ``sigma_total_eV``
     - ``(Nk, Nb, NE)``, complex128
     - Independently accumulated total self-energy.
   * - ``energies_eV``
     - ``(NE,)``, float64
     - Sampled energies relative to the Fermi energy.
   * - ``bare_energies_eV``
     - ``(Nk, Nb)``, float64
     - Bare band energies relative to the same Fermi energy.
   * - ``kpoints_frac``
     - ``(Nk, 3)``, float64
     - Fractional reciprocal coordinates in input path order.
   * - ``bands_1based``
     - ``(Nb,)``, int64
     - Absolute electron band numbers, starting at 1.
   * - ``branches_1based``
     - ``(3Nat,)``, int64
     - Phonon branch numbers, starting at 1.
   * - ``initial_state_mask``
     - ``(Nk, Nb)``, bool
     - Initial window selection before electronic degeneracy averaging.
   * - ``metadata_json``
     - Unicode scalar
     - Code/input identity, numerical parameters, conventions, MPI statistics.

Every branch already subtracts its zero-energy real part:

.. math::

    \widetilde\Sigma^{(\nu)}(E)
    = \Sigma^{(\nu)}(E) - \operatorname{Re}\Sigma^{(\nu)}(0).

Do not repeat this subtraction. The imaginary part retains the retarded
convention. The electronic degeneracy average uses the same groups and
``1e-6 Hartree`` tolerance for total and branch contributions. Near a window
edge, averaging can produce nonzero values where ``initial_state_mask`` is
false; do not reapply this mask after reading the file.

Branch numbers are frequency-sorted independently at every q point
(``frequency_sorted_at_each_q``), without tracking eigenvector continuity.
Within a degenerate phonon subspace, individual contributions depend on the
chosen eigenvectors; the sum over the subspace is the appropriate invariant.
The NPZ has already summed over q. Use the HDF5 shards below for a q-resolved map.

.. code-block:: python

    import json
    import numpy as np

    with np.load("new_mode_run/self_energy/electron_self_energy_modes.npz",
                 allow_pickle=False) as data:
        np.testing.assert_allclose(
            data["sigma_mode_eV"].sum(axis=2), data["sigma_total_eV"],
            atol=1e-10, rtol=1e-8)
        metadata = json.loads(str(data["metadata_json"]))

The example tolerance is used for small regression fixtures. The spectral
function is nonlinear in self-energy: reconstruct it from the desired sum
of self-energies, rather than adding or subtracting individual spectra.
This feature alone does not identify the physical origin of a kink.

Each rank allocates ``16 * Nk * Nb * (3 * Nat) * NE`` additional bytes for
complex128 branch data. MPI reductions are chunked, but the array itself
remains resident; root also needs temporary space for unit conversion and
writing. For ``(301, 3, 36, 41)``, the primary array is about 20.3 MiB per rank.
Kernel timings and actual OpenMP thread counts are included for every rank.
The metadata temperature is in K; energy parameters are in eV. The input
hash describes canonical JSON of the original configuration dictionary,
not the bytes of the YAML file. Source and loaded-extension hashes are
recorded separately; rebuilding the extension is required after C changes.

Selected-state qnu output
^^^^^^^^^^^^^^^^^^^^^^^^^

The same ``SE_mode_resolved`` option now always writes
both the original NPZ and selected-state qnu output. Explicit nonempty
``SE_mode_k_indices`` and ``SE_mode_bands`` lists are required. Their Cartesian
product is flattened into a state axis: first k, all requested bands, then
the next k. Input order is retained. Indices in input are 1-based; saved
path and energy-grid indices are 0-based, while absolute band and branch
numbers remain 1-based.

Each rank writes its owned q points to
``self_energy/electron_self_energy_qnu/rank_RRRRRR.h5`` using serial HDF5;
parallel HDF5 is not required. Ranks with no q points write no shard. The
``manifest.json`` in that directory lists the shards and their q counts.
It is published only after local integration, independent sum checks,
global q coverage checks, the original NPZ, and shard metadata all succeed.
Treat a missing manifest as incomplete output, even if individual shards
have ``complete`` attributes. Failed files are retained; retry in a new
output directory.

.. list-table:: HDF5 fields
   :header-rows: 1
   :widths: 35 25 40

   * - Field
     - Shape
     - Meaning
   * - ``sigma_qnu_weighted_eV``
     - ``(Nstate, Nq_local, 3Nat, NE_saved)``, complex128
     - Final-band summed, weighted, zero-referenced, electronically averaged contribution.
   * - ``state_k_indices_0based``, ``state_bands_1based``
     - ``(Nstate,)``
     - Original path and absolute initial band identities.
   * - ``state_kpoints_frac``, ``bare_energies_eV``
     - ``(Nstate, 3)``, ``(Nstate,)``
     - Original fractional coordinates and bare energies relative to the same Fermi level.
   * - ``energies_eV``, ``energy_indices_in_full_grid_0based``, ``full_energies_eV``
     - ``(NE_saved,)``, ``(NE_saved,)``, ``(NE_full,)``
     - Output energies and their mapping to the unchanged calculation grid.
   * - ``q_indices_global_0based``, ``qpoints_frac``, ``q_weights``
     - ``(Nq_local,)``, ``(Nq_local, 3)``, ``(Nq_local,)``
     - Global q identities, original fractional coordinates and actual integration weights.
   * - ``phonon_energies_eV``, ``phonon_included_mask``
     - ``(Nq_local, 3Nat)``
     - Frequencies as energies and the original frequency-cutoff mask.
   * - ``branches_1based``
     - ``(3Nat,)``
     - Branch numbers, frequency-sorted independently at each q.
   * - ``initial_state_mask_pre_sym``
     - ``(Nstate,)``
     - Coverage before electronic averaging; do not multiply it into saved self-energies.
   * - ``final_state_channel_count_pre_sym``
     - ``(Nstate, Nq_local, 3Nat)``, int64
     - Number of retained final bands before electronic averaging; zero for excluded initial states.
   * - ``sigma_branch_reference_eV``, ``sigma_total_reference_eV``
     - ``(Nstate, 3Nat, NE_saved)``, ``(Nstate, NE_saved)``
     - Independent full-q results at the same states and energies, repeated in each shard.
   * - ``symmetry_k_indices_0based``, ``symmetry_bands_1based``, ``symmetry_bare_energies_eV``, ``symmetry_initial_state_mask_pre_sym``
     - Selected k, all configured bands and their bare energies / masks
     - Reconstruct the original electronic averaging, including overlapping averaging sets.
   * - ``reciprocal_lattice_without_2pi_Bohr_inverse``
     - ``(3, 3)``
     - Internal Cartesian coordinates are row fractional vectors multiplied by this matrix, without 2 pi.
   * - ``metadata_json``
     - UTF-8 string scalar
     - Manifest content, original configuration, code identity, physical conventions and measured sum errors.

The saved complex contribution is

.. math::

    C_{n\mathbf{k};\mathbf{q}\nu}(E)
    = w_{\mathbf{q}}\left[s^R_{n\mathbf{k};\mathbf{q}\nu}(E)
      - \operatorname{Re}s^R_{n\mathbf{k};\mathbf{q}\nu}(0)\right],

followed by the original linear electronic average at each q and branch.
Do not multiply by the q weights or subtract the zero reference again.
Only the real part at zero is subtracted, evaluated analytically even when
the grid omits zero. The imaginary part retains the retarded sign.
The complete original energy window controls channel filtering even when
only a few energies are saved. Full-q contributions sum to the independent
branch reference, and summing branches also recovers the total reference.
The runtime checks real and imaginary parts separately with ``atol=1e-10 eV``
and ``rtol=1e-8``. The manifest records absolute errors and relative errors
with a ``1e-12 eV`` scale floor. Channel counts describe selection before
averaging; a zero count may coexist with a nonzero averaged contribution.

For ``q_split_mode: hash-cyclic``, local order is not global q order. Use
``q_indices_global_0based`` when assembling a map; never concatenate shards
and assume grid order. To verify sums without loading the entire output:

.. code-block:: python

    import json
    from pathlib import Path
    import h5py
    import numpy as np

    folder = Path("new_mode_run/self_energy/electron_self_energy_qnu")
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["complete"]
    branch_sum = None
    for shard in manifest["shards"]:
        with h5py.File(folder / shard["file"], "r") as data:
            sigma = data["sigma_qnu_weighted_eV"]
            if branch_sum is None:
                branch_sum = np.zeros((sigma.shape[0], sigma.shape[2], sigma.shape[3]), complex)
                branch_ref = data["sigma_branch_reference_eV"][:]
                total_ref = data["sigma_total_reference_eV"][:]
            for start in range(0, sigma.shape[1], 128):
                branch_sum += sigma[:, start:start + 128].sum(axis=1)
    for actual, target in ((branch_sum, branch_ref), (branch_sum.sum(axis=1), total_ref)):
        np.testing.assert_allclose(actual.real, target.real, atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(actual.imag, target.imag, atol=1e-10, rtol=1e-8)

The uncompressed complex data requires
``16 * Nstate * Nq * (3 * Nat) * NE_saved`` bytes, plus coordinates, masks,
counts and references. With the supplied ``q_size: [64,64,83]`` and 41 energy
points, ``Nq=339968``; assuming 36 branches, one electronic state needs about
7.48 GiB for complex data alone (all 301 k and three bands would need about
6.59 TiB). Select a few states, and optionally E points, before production.
The single-q buffer retains all configured initial bands only at selected k,
and writes bounded q tiles; no full global q self-energy array is allocated.

Developer validation
^^^^^^^^^^^^^^^^^^^^

Build baseline and updated extensions in separate new directories. From the
repository root, after activating a suitable environment and compiler:

.. code-block:: bash

    set -e
    mkdir -p build
    mode_build=$(mktemp -d "$PWD/build/self_energy_modes_XXXXXXXX")
    python setup.py build_ext --build-lib "$mode_build/lib" --build-temp "$mode_build/temp"
    export MODE_TEST_NATIVE_LIB="$mode_build/lib"
    export MODE_TEST_RESULTS="$mode_build/results"
    export PYTHONDONTWRITEBYTECODE=1
    export MKL_THREADING_LAYER=SEQUENTIAL
    export OPENBLAS_NUM_THREADS=1
    OMP_NUM_THREADS=1 python tests/run_self_energy_modes.py
    OMP_NUM_THREADS=2 python tests/run_self_energy_modes.py
    OMP_NUM_THREADS=4 python tests/run_self_energy_modes.py
    OMP_NUM_THREADS=1 mpiexec -n 2 python tests/run_self_energy_modes_mpi.py
    OMP_NUM_THREADS=1 mpiexec -n 3 python tests/run_self_energy_modes_mpi.py

``MODE_TEST_BASELINE_ONLY=1`` runs the old 17-argument batch API and writes
``baseline.npz``; point ``MODE_TEST_BASELINE_FILE`` at that file when testing
the updated extension. Tests assert the loaded package/extension paths,
retain each run's JSON/logs/NPZ in a new directory, and use an independent
dense NumPy EPC/Fan reference. Fixtures cover complex waves and eigenvectors,
real CSR gradients, unequal weights, nonzero Fermi energy, 65 energy points,
degenerate window-edge states, overlapping electronic averages, sparse energy
selection, a grid without zero, full global q identities, HDF5 tile boundaries,
empty MPI slices, exclusive output, and injected kernel/IO/manifest failures.
The test fixture restores the requested OpenMP setting using PyTorch after
imports, because dependencies can change the shared runtime's thread count;
the native kernel's returned count verifies the actual threads used.

For this WSL Conda environment, first run
``source /home/jacquesrui/softwares/miniconda3/etc/profile.d/conda.sh`` and
``conda activate QTrans``; set ``CC=x86_64-conda-linux-gnu-gcc`` for the build.
``MKL_THREADING_LAYER`` is
set only for the test processes; no shell or Conda configuration is modified.
To run a complete input against a separately built extension, keep
``MODE_TEST_NATIVE_LIB`` set and select the local package explicitly:

.. code-block:: bash

    PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python -c \
      'import os; from pathlib import Path; import qtrans; qtrans.__path__.insert(0, str(Path(os.environ["MODE_TEST_NATIVE_LIB"]) / "qtrans")); from qtrans.cli import calculator_main; calculator_main()' \
      --config input.yaml

Two existing scalar-path defects are also corrected :
SOC/noncollinear and long-range sparse fallbacks now pass final energies
relative to the Fermi energy, and the scalar energy-loop index is local to
each OpenMP worker. These fixes can change previous scalar-path results,
including runs with branch output disabled. The branch-output feature does
not extend its supported configurations to those paths.

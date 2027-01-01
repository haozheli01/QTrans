.. _workflow:

========
Workflow
========

**QTrans** connects electronic-structure and phonon data to electron-phonon
coupling (EPC) and transport properties through two stages: **preparation**
(``QTrans_prep``) and **calculation** (``QTrans_run``). Preparation produces
reusable real-space datasets; calculation evaluates the selected property
using these datasets and the requested sampling meshes.

.. important::

   Dense implementations and features with sparse counterparts are generally
   no longer maintained and are not recommended for use. Please use their
   sparse counterparts. The calculator uses sparse EPC gradients by default.

.. figure:: /_static/intro.png
   :alt: QTrans workflow from atomic displacements and electronic Hamiltonians to phonons, EPC matrix elements, and transport properties.
   :width: 75%
   :align: center

   Figure 1. Overview of the **QTrans** workflow. Electronic Hamiltonians are obtained
   from first-principles calculations or machine learning predictions.
   Together with phonon data and real-space gradients, they provide the
   ingredients for EPC and transport calculations.

Preparation
-----------

1. Prepare the reference cell and electronic data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Choose a unit cell and obtain its Hamiltonian and overlap matrices using a
supported electronic-structure interface. Run ``QTrans_prep`` with
``prep_mode: graph-pack`` to convert the outputs into
``graph_data_QTrans.npz``. This unit-cell dataset supplies the electronic
structure for the calculation stage. HamGNN predictions can supply the
Hamiltonians together with graph data containing the corresponding structure,
basis, and overlap information. See :ref:`tutorial_obtain_hs` for examples.

Use a consistent reference cell, atom ordering, orbital basis, magnetic
setting, and spin-orbit coupling setting throughout the workflow.

2. Generate displaced supercells
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run ``prep_mode: grad-epc`` without ``grad_epc.graph_data_sc_path`` to
generate the structures needed for finite differences. QTrans writes the
reference cell as ``QT.UNITCELL`` and creates a ``perturb`` directory
containing the unperturbed and displaced supercell inputs and
``mat_info_sc.npy``. This mapping file connects the supercell to the unit cell.

The supercell size and displacement amplitude are controlled by
:ref:`epc_sc_matrix <prep_epc_sc_matrix>` and
:ref:`epc_sc_disp <prep_epc_sc_disp>`. Choose a supercell large enough to
capture the real-space coupling and check convergence for the target property.

3. Construct the EPC gradients
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Obtain Hamiltonian and overlap data for the generated supercells through DFT
calculations followed by ``graph-pack``, or through the prediction workflow.
Preserve the structure ordering from the displacement generation step.

Run ``grad-epc`` again, providing ``graph_data_sc_path`` and
``mat_info_sc_path`` in the ``grad_epc`` block. For predicted Hamiltonians,
also set ``use_prediction: True`` and supply ``pred_H_sc_path``.
**QTrans** constructs the real-space EPC gradients, including the overlap
contributions required by the atomic-orbital basis, and writes
``grad_mat.npy`` and ``grad_mat_sparse.npy`` to ``outdir``.
See :ref:`tutorial-epc-grad-prep` for the complete procedure.

4. Prepare phonon data
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Prepare harmonic force data compatible with Phonopy. The calculator accepts
force sets, force constants, or a Phonopy YAML file through
:ref:`force_infos_filename <cal_force_infos_filename>`. For force-set and
force-constant inputs, specify the corresponding unit cell and phonon
supercell matrix as well. The phonon supercell can differ from the EPC
supercell, provided both describe the same reference crystal.

The optional ``prep_mode: vasp-ph`` provides a VASP-based route for preparing
phonon force sets. Existing compatible phonon data can be used directly.

.. important::

   Phonopy uses different physical units for different calculator interfaces.
   **QTrans** loads ``FORCE_SETS`` using Phonopy's default VASP convention:
   displacements in angstroms and forces in eV/angstrom. When using
   ``FORCE_SETS`` generated through a non-VASP interface, convert its values
   to these units before supplying it to **QTrans**. The file format alone does
   not identify the unit convention.

The relevant
`Phonopy interface conventions <https://phonopy.github.io/phonopy/interfaces.html>`_
are summarized below. These are interface conventions, rather than
alternative unit systems selected automatically by **QTrans**.

.. list-table:: 
   :header-rows: 1
   :widths: 16 20 16 22 26

   * - Interface
     - Length
     - Atomic mass
     - Force
     - Force constants
   * - VASP
     - angstrom
     - amu
     - eV/angstrom
     - eV/angstrom\ :sup:`2`
   * - SIESTA
     - bohr
     - amu
     - eV/angstrom
     - eV/(angstrom bohr)
   * - ABACUS
     - bohr
     - amu
     - eV/angstrom
     - eV/(angstrom bohr)

For example, in ``FORCE_SETS`` generated through Phonopy's ABACUS interface,
multiply the displacement vectors in bohr by approximately ``0.529177`` to
convert them to angstroms. Forces already expressed in eV/angstrom remain
unchanged. If converting force constants instead, divide values in
eV/(angstrom bohr) by the same factor to obtain eV/angstrom\ :sup:`2`.
Always check the units of the actual source data before conversion.
For a step-by-step Al example using VASP or ABACUS, see
:ref:`tutorial-phonon-prep`.

Data passed to calculation
--------------------------

The following configuration keys in the ``QTrans_run`` YAML file connect
the prepared datasets to the calculator.

.. list-table:: 
   :header-rows: 1
   :widths: 28 40 32

   * - Dataset
     - Input key
     - Purpose
   * - Unit-cell graph data
     - ``basic.graph_data_path_uc``
     - Electronic Hamiltonian, overlap, and structure
   * - Reference cell and phonon force data
     - ``phonon.unitcell_filename``, ``phonon.force_infos_filename``,
       ``phonon.supercell_matrix``
     - Phonon frequencies and eigenvectors
   * - ``grad_mat_sparse.npy`` (recommended); ``grad_mat.npy`` (legacy)
     - ``epc.grad_mat_path``
     - Real-space EPC gradients
   * - ``mat_info_sc.npy``
     - ``epc.mat_info_sc_path``
     - Supercell-to-unit-cell mapping for the gradients

The recommended defaults are:

.. code-block:: yaml

   advanced:
     read_sparse_grad_mat: True
   epc:
     grad_mat_path: ./grad_mat_sparse.npy

Set ``epc.grad_mat_path`` explicitly if the sparse file is elsewhere.
To use legacy ``grad_mat.npy`` data, explicitly set
``advanced.read_sparse_grad_mat: False`` and provide the dense file path.
The gradient matrix and mapping must come from the same preparation. Each
calculation loads the datasets it requires; a bare electronic band
calculation does not need EPC gradients.

Calculation
-----------

Select the target property with ``basic.cal_mode``, supply the prepared data
paths, and configure sampling, temperature, and property-specific settings.
Both command-line programs read YAML configuration files:

.. code-block:: bash

   QTrans_prep --config input_prep.yaml > preparation.out
   QTrans_run --config input_calc.yaml > calculation.out

These commands illustrate the two entry points. The preparation sequence
above uses separate configurations for structure generation, graph packing,
and gradient construction. To run the calculator with MPI, use, for example:

.. code-block:: bash

   mpirun -np 8 QTrans_run --config input_calc.yaml > calculation.out

Internally, **QTrans** reads the configuration, loads the required electronic,
phonon, and gradient data, and dispatches the selected calculation. For EPC
calculations, it combines electronic states, phonon modes, and real-space
gradients to obtain coupling matrix elements at the requested k and q points.
The selected workflow evaluates the observable and writes results to
``basic.outdir``.

Typical choices are:

* ``band``, ``phonon``, and ``dos`` for inspecting dispersions and densities
  of states; see :ref:`tutorial-dispersion` and :ref:`tutorial-dos`.
* ``epc`` for coupling matrix elements along a path;
  see :ref:`tutorial-epc-path`.
* ``conductivity`` for conductivity and mobility;
  see :ref:`tutorial-conductivity`.
* ``resistivity`` for metallic resistivity tensors and ``transport_spectrum``
  for Eliashberg transport spectra. See :doc:`tutorials/resist`.
* ``superconductivity`` for superconducting properties.
  See :ref:`tutorial-superconductivity`.
* ``breakdown`` for intrinsic dielectric breakdown;
  see :doc:`tutorials/breakdown`.

These modes are separate calculations using shared prepared data. An EPC
path calculation is useful for inspection but is not a required preliminary
run for transport calculations.

Before interpreting transport results, check the electronic and phonon
dispersions and converge supercell sizes, k- and q-point sampling, energy
windows, and smearing parameters as appropriate. Once the underlying
datasets are converged, reuse them for different temperatures, carrier
concentrations, and calculation modes. See :doc:`input_keywords` for input
details and :doc:`tutorials` for complete examples.

Reading the timing report
-------------------------

Both ``QTrans_run`` and ``QTrans_prep`` print the local start time and end
with a ``TIME STATISTICS`` table, start and finish timestamps, and total
wall time. Timing is automatic. The command-line total includes YAML loading,
module imports, initialization, calculation and the final timing exchange.
For example, the first ``grad-epc`` step generates supercells during
``_initial_grad_epc``, inside initialization.

The log groups calls by their parent stage in a tree. Times include
child calls, external programs and any MPI waits inside that stage. Divide
the row time by the job wall time to obtain ``PER/%``. Nested rows overlap,
so their percentages can add up to more than 100%.

* In serial runs, ``TIME/s`` is cumulative wall time in seconds.
* In MPI runs, ``MAX/s`` and ``MEAN/s`` summarize the cumulative times of
  the ``RANKS`` processes that executed the stage. ``MAX_RANK`` identifies
  the slowest participant. Its time determines ``PER/%``, its call count
  appears in ``CALLS``, and ``AVG/s`` is its average time per call.
  The slowest rank can differ between rows, so avoid subtracting their
  maxima. MPI timings include waiting for other ranks.
* For batched matrix assembly and diagonalization, ``CALLS`` counts blocks
  of k or q points.

Rank 0 writes full-precision statistics to ``time.json`` in ``basic.outdir``,
combining calls to the same module and function across all parents.
Subsequent runs use ``time-1.json``, ``time-2.json`` and
so on. Each record in ``timings`` contains the module, function, timings,
call count and rank statistics. In serial runs both ``max_s`` and ``mean_s``
equal the cumulative time.

Caught errors can produce a partial report with ``status`` set to
``failed``. Check ``reporting_ranks`` for the number of processes included.
Startup errors can occur before an output directory is available. In that
case, consult the log. Abrupt termination may prevent any final report.

.. _electron_cache_stats:

Electronic state statistics
---------------------------

The ``electronic_states`` timing includes automatic electronic solves and
state reuse. The ``_solve_phonons`` timing covers dynamical matrix assembly
and diagonalization. These times overlap the enclosing workflow timings.

With :ref:`electron_cache_mem <cal_electron_cache_mem>` enabled, the
``ELECTRON STATE CACHE`` summary and the ``electron_cache`` JSON object
describe the local caches across participating ranks.

* ``requests`` counts selected wavefunction points, including initial and
  final states. ``hits`` counts resident results and ``duplicates`` counts
  repeated misses solved once within a batch. Their sum divided by
  ``requests`` gives ``hit_rate``, or null if there were no requests.
  ``evictions`` counts displaced wavefunction records.
* ``energy_lookups`` and ``energy_hits`` count queries and available energy
  records in the local screening table. ``screened`` counts excluded final
  points. A point is retained when its energy is unknown or any spin or
  band could contribute. An extra 1e-7 Hartree margin protects the window
  boundary. The usual transition tests still apply to retained states.
  ``inactive`` counts k–q pairs skipped using the initial band mask in
  the scalar and spinor sparse electron self-energy workflow.
* Event counts are sums across ranks. ``peak_bytes`` is the largest
  estimated per-rank storage. Only counters are gathered. High hit rates
  require repeated points within a rank. They can vary with the mesh,
  energy window and MPI partition.

.. _epc_cache_stats:

EPC cache statistics
--------------------

For workflows using initial EPC projection, rank 0 prints
``EPC PROJECTION CACHE`` and writes an ``epc_cache`` object in the timing
JSON file. Counters cover one run. They are collected during the existing
timing exchange. See :ref:`epc_cache_mem <cal_epc_cache_mem>` for sizing.

* ``hits`` counts reuse of a stored initial state. Each ``misses`` event
  builds one state, including the first use. The global ``hit_rate`` is
  total hits divided by total lookups across ranks, or null for no lookups.
  Dense lookups are per band pair. Filtered sparse lookups are per active
  initial state in a k–q batch, shared by the selected final bands.
* ``uncached`` counts builds that could not be retained in a full batch
  cache. ``evictions`` counts entries displaced to insert another state.
  ``budget_fallbacks`` and ``unsupported_fallbacks`` count calls that bypassed
  projection, including an explicit zero budget or unavailable extension.
  Fallback calls do not enter the hit rate.
* A fixed-k sparse path builds selected states directly and reuses them
  across q. ``path_builds`` counts the states and ``path_uses`` counts
  state–q uses, excluding skipped near-Gamma points. These operations
  do not perform dictionary lookups.
* ``budget_mib`` is the configured per-rank budget. ``peak_states``,
  ``peak_bytes``, ``state_bytes`` and ``capacity`` are rank maxima for
  resident state count, projection payload bytes, bytes per state and
  estimated state capacity, respectively. Payload excludes keys, temporary
  arrays and solver memory. ``reporting_ranks`` counts ranks with counters.

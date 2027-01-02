============================
Keywords of QTrans_run
============================

Structure of the input data
---------------------------

We use a ``yaml`` file as the input configuration.
For different ``cal_mode`` values, the program requires different input blocks.
However, the parameters in **basic** block must always be defined in the input file.
The format is as follows:

.. code-block:: none

    basic:
        cal_mode: <cal_mode>
        graph_data_path_uc: <graph_data_path_uc>
        nao_max: <nao_max>
        Ham_type: <Ham_type>
        outdir: <outdir>

    block_name1:
        key1: value1
        key2: value2
    
    block_name2:
        key3: value3
        key4: value4

Keywords
---------------------------

.. _cal_title_keywords:

Blocks
^^^^^^^^^^^^

    .. container:: left-align-text

        **Block <basic>:**
        
            :ref:`cal_mode <cal_cal_mode>`,
            :ref:`graph_data_path_uc <cal_graph_data_path_uc>`,
            :ref:`nao_max <cal_nao_max>`,
            :ref:`Ham_type <cal_Ham_type>`,
            :ref:`outdir <cal_outdir>`

        **Block <advanced>:**

            :ref:`read_sparse_grad_mat <cal_read_sparse_grad_mat>`,
            :ref:`electron_solver <cal_electron_solver>`,
            :ref:`k_batch_mem <cal_k_batch_mem>`,
            :ref:`electron_cache_mem <cal_electron_cache_mem>`,
            :ref:`epc_cache_mem <cal_epc_cache_mem>`,
            :ref:`epc_mesh_reuse <cal_epc_mesh_reuse>`,
            :ref:`soc_switch <cal_soc_switch>`,
            :ref:`magnetic_type <cal_magnetic_type>`,
            :ref:`magnetic_tolerance <cal_magnetic_tolerance>`,
            :ref:`moment_similar_tolerence <cal_moment_similar_tolerence>`,
            :ref:`doping_charge <cal_doping_charge>`,
            :ref:`system_2D <cal_system_2D>`,
            :ref:`tetra_integral <cal_tetra_integral>`
        
        **Block <dos>:**

            :ref:`dos_qp <cal_dos_qp>`,
            :ref:`dos_npoints <cal_dos_npoints>`,
            :ref:`dos_erange <cal_dos_erange>`,
            :ref:`dos_mesh_size <cal_dos_mesh_size>`,
            :ref:`dos_smear <cal_dos_smear>`,
            :ref:`dos_gauss_type <cal_dos_gauss_type>`
        
        **Block <dispersion>:**

            :ref:`disp_renormalize <cal_disp_renormalize>`,
            :ref:`disp_lambda <cal_disp_lambda>`,
            :ref:`high_symmetry_points <cal_high_symmetry_points>`,
            :ref:`high_symmetry_labels <cal_high_symmetry_labels>`,
            :ref:`nks_path <cal_nks_path>`,
            :ref:`dispersion_select_index <cal_dispersion_select_index>`,
            :ref:`epc_path_fix_k <cal_epc_path_fix_k>`,
            :ref:`save_eigen_vectors <cal_save_eigen_vectors>`,
        
        **Block <phonon>:**

            :ref:`supercell_matrix <cal_supercell_matrix>`,
            :ref:`unitcell_filename <cal_unitcell_filename>`,
            :ref:`force_infos_filename <cal_force_infos_filename>`,
            :ref:`apply_correction <cal_apply_correction>`,
            :ref:`quadrupole_correction <cal_quadrupole_correction>`,
            :ref:`Q_file <cal_Q_file>`,
            :ref:`BECs <cal_BECs>`,
            :ref:`DL <cal_DL>`,
            :ref:`thickness <cal_thickness>`,
            :ref:`chiral_projection <cal_chiral_projection>`

        **Block <epc>:**

            :ref:`grad_mat_path <cal_grad_mat_path>`,
            :ref:`mat_info_sc_path <cal_mat_info_sc_path>`,
            :ref:`cell_range_cut <cal_cell_range_cut>`,
            :ref:`phonon_frequency_cutoff <cal_phonon_frequency_cutoff>`,
            :ref:`LRC_taylor_order <cal_LRC_taylor_order>`,
            :ref:`q_cut <cal_q_cut>`

        **Block <transport>:**

            :ref:`k_size <cal_k_size>`,
            :ref:`q_size <cal_q_size>`,
            :ref:`bands_indices <cal_bands_indices>`,
            :ref:`fermi_maxiter <cal_fermi_maxiter>`,
            :ref:`fermi_shift <cal_fermi_shift>`,
            :ref:`temperature <cal_temperature>`,
            :ref:`smeark <cal_smeark>`,
            :ref:`smearq <cal_smearq>`,
            :ref:`gauss_type <cal_gauss_type>`,
            :ref:`e_thr <cal_e_thr>`,
            :ref:`is_hole <cal_is_hole>`,
            :ref:`mode_resolved <cal_mode_resolved>`

        **Block <conductivity>:**

            :ref:`over_band_edge <cal_over_band_edge_conductivity>`,
            :ref:`MC_sampling <cal_MC_sampling>`,
            :ref:`polar_split <cal_polar_split>`,
            :ref:`cauchy_scale <cal_cauchy_scale>`,
            :ref:`sampling_seed <cal_sampling_seed>`,
            :ref:`nsamples <cal_nsamples>`,
            :ref:`ncarrier <cal_ncarrier_conductivity>`,
            :ref:`mob_level <cal_mob_level>`,
            :ref:`polar_rate_path <cal_polar_rate_path>`,
            :ref:`rmp_rate_path <cal_rmp_rate_path>`,
            :ref:`epc_rate_path <cal_epc_rate_path>`,
            :ref:`scattering_channel_dir <cal_scattering_channel_dir>`,
            :ref:`ibte_error <cal_ibte_error>`,
            :ref:`ibte_cycle <cal_ibte_cycle>`

        **Block <superconductivity>:**

            :ref:`sc_method <cal_sc_method>`,
            :ref:`pairing_mesh_reuse <cal_pairing_mesh_reuse>`,
            :ref:`mus <cal_mus>`,
            :ref:`omega_range <cal_omega_range_sc>`,
            :ref:`omega_step <cal_omega_step_sc>`

        **Block <pomega>:**

            :ref:`omega_range <cal_omega_range_sc>`,
            :ref:`omega_step <cal_omega_step_sc>`,
            :ref:`pomega_restart <cal_pomega_restart>`

        **Block <breakdown>**

            :ref:`fbd_erange <cal_fbd_erange>`,
            :ref:`fbd_rate_file <cal_fbd_rate_file>`,
            :ref:`fbd_effective_mass <cal_fbd_effective_mass>`,
            :ref:`fbd_exp_bandgap <cal_fbd_exp_bandgap>`

        **Block <transport_spectrum>**

            :ref:`omega_range <cal_omega_range_transport_spectrum>`,
            :ref:`omega_step <cal_omega_step_transport_spectrum>`

        **Block <boltzmann>**

            :ref:`over_band_edge <cal_over_band_edge_boltzmann>`,
            :ref:`ncarrier <cal_ncarrier_boltzmann>`,
            :ref:`temperature_lat <cal_temperature_lat>`,
            :ref:`time_step <cal_time_step>`,
            :ref:`energy_step <cal_energy_step>`,
            :ref:`num_step <cal_num_step>`,
            :ref:`norm_dist <cal_norm_dist>`,
            :ref:`boltz_solver <cal_boltz_solver>`,
            :ref:`output_step <cal_output_step>`,
            :ref:`efield <cal_efield>`

        **Block <self-energy>**

            :ref:`SE_type <cal_SE_type>`,
            :ref:`SE_mode_resolved <cal_SE_mode_resolved>`,
            :ref:`SE_erange <cal_SE_erange>`,
            :ref:`over_band_edge <cal_over_band_edge_self_energy>`,
            :ref:`ncarrier <cal_ncarrier_self_energy>`


basic block
^^^^^^^^^^^^^^

.. _cal_cal_mode:
.. param-card:: cal_mode
   :options: 'band' | 'phonon' | 'dos' | 'epc' | 'superconductivity' | 'pomega' | 'conductivity' | </br>
    'breakdown' | 'resistivity' | 'transport_spectrum' | 'boltzmann'
   :default: <b><i>MUST SET BY USER</i></b>
   :block: basic

    Calculation mode. For metals, use ``resistivity`` for the resistivity
    tensor or ``transport_spectrum`` for the Eliashberg spectra.
    See :doc:`../tutorials/resist` for input examples.

:ref:`Back to top <cal_title_keywords>`

.. _cal_graph_data_path_uc:
.. param-card:: graph_data_path_uc
   :options: <b><i>*STRING*</i></b>
   :default: <b><i>MUST SET BY USER</i></b>
   :block: basic

    Path to the graph data of the unit cell.

:ref:`Back to top <cal_title_keywords>`

.. _cal_nao_max:
.. param-card:: nao_max
   :options: 13 | 14 | 15 | 19 | 26 | 27 | 40
   :default: <b><i>MUST SET BY USER</i></b>
   :block: basic

    Determines which predefined atomic orbital basis set to use,
    based on the specified integer value and :ref:`Ham_type <cal_Ham_type>`.
    The basis set is specified as {**Ham_type**}_{**nao_max**}.
    More details can be found in :ref:`Input Keywords/Atomic Orbital Basis Definition <ao_define_title>`.

    .. list-table:: Atomic Orbital Basis
        :header-rows: 0
        :stub-columns: 0
        :class: custom-table center-align-text 
        :name: cal-orbit-basis-table
        
        * - openmx_14
          - **OpenMX** basis set specifying a maximum of **14** orbitals per element
        * - openmx_19
          - **OpenMX** basis set specifying a maximum of **19** orbitals per element
        * - openmx_26
          - **OpenMX** basis set specifying a maximum of **26** orbitals per element
        * - siesta_13
          - **SIESTA** basis set specifying a maximum of **13** orbitals per element
        * - siesta_19
          - **SIESTA** basis set specifying a maximum of **19** orbitals per element
        * - abacus_13
          - **ABACUS** basis set specifying a maximum of **13** orbitals per element
        * - abacus_15
          - **ABACUS** basis set specifying a maximum of **15** orbitals per element
        * - abacus_27
          - **ABACUS** basis set specifying a maximum of **27** orbitals per element
        * - abacus_40
          - **ABACUS** basis set specifying a maximum of **40** orbitals per element

:ref:`Back to top <cal_title_keywords>`


.. _cal_Ham_type:
.. param-card:: Ham_type
   :options: 'openmx' | 'siesta' | 'abacus'
   :default: <b><i>MUST SET BY USER</i></b>
   :block: basic

    The DFT software used to prepare input data for **QTrans**.

:ref:`Back to top <cal_title_keywords>`

.. _cal_outdir:
.. param-card:: outdir
   :options: <b><i>*STRING*</i></b>
   :default: <b><i>MUST SET BY USER</i></b>
   :block: basic

    The output directory.

:ref:`Back to top <cal_title_keywords>`


advanced block
^^^^^^^^^^^^^^

.. _cal_read_sparse_grad_mat:
.. param-card:: read_sparse_grad_mat
   :options: True | False
   :default: True
   :block: advanced

    If **True** (the default), the program reads the sparse gradient matrix.
    Use a sparse file such as ``grad_mat_sparse.npy`` for
    :ref:`grad_mat_path <cal_grad_mat_path>`.

    Dense implementations and features with sparse counterparts are generally
    no longer maintained and are not recommended for use. Please use their
    sparse counterparts. For legacy dense data, explicitly set this parameter
    to **False** and set ``epc.grad_mat_path`` to the dense file, typically
    ``./grad_mat.npy``.

:ref:`Back to top <cal_title_keywords>`

.. _cal_electron_solver:
.. param-card:: electron_solver
   :options: 'auto' | 'legacy'
   :default: 'auto'
   :block: advanced

    Controls electronic energies and wavefunctions across calculator modes.
    With **auto**, the solver shares Fourier phases between the Hamiltonian
    and overlap for small batches of k points. Collinear calculations share
    the overlap between the two spin channels and solve each channel
    independently. Noncollinear and SOC calculations keep the full complex
    spinor Hamiltonian, including its spin-mixing terms. The orbital overlap
    is repeated on the two diagonal spin blocks at each k point.
    Large sparse real-space matrices may be stored in CSR form. Only exact
    zeros are omitted. The solver retains the full orbital basis even when
    a calculation requests only a few bands.

    The solver uses a generalized Hermitian eigensolver for Hermitian
    k-space matrices and preserves the original transformation for asymmetric
    inputs. Energy-only requests skip eigenvector output. For wavefunctions,
    a gap of at most 1e-5 eV adjacent to a requested band triggers the
    original solver at that k point. This protects band-resolved quantities
    against changes of basis within a nearly degenerate subspace. For
    collinear spins the gap is checked within each requested spin channel.
    If both of the first two k points in a spinor wavefunction request
    trigger this safeguard, the remaining points in that request use the
    original solver directly. Energy-only requests remain independent.

    Select **legacy** to reproduce the original per-point assembly and
    full-spectrum Torch solver. This setting affects only electronic states.
    It does not change the spin support of individual workflows or disable
    EPC projections. Numerical results from different solvers can
    differ by roundoff or by arbitrary eigenvector phases.

    .. code-block:: yaml

        advanced:
          electron_solver: auto

:ref:`Back to top <cal_title_keywords>`

.. _cal_k_batch_mem:
.. param-card:: k_batch_mem
   :options: Positive integer (MiB)
   :default: 256
   :block: advanced

    Per-rank budget for batching electronic wavefunctions in supported
    calculations. The orbital count sets the batch size. The automatic
    solver also uses this value to size its internal matrix blocks and
    limits the optional CSR coefficient cache to half this budget. A single
    k point, returned arrays and eigensolver workspace can require extra
    memory. Initial EPC projections have a separate budget.

:ref:`Back to top <cal_title_keywords>`

.. _cal_electron_cache_mem:
.. param-card:: electron_cache_mem
   :options: Non-negative integer (MiB)
   :default: 32
   :block: advanced

    Per-rank budget for reusing selected electronic states within a run
    with :ref:`electron_solver <cal_electron_solver>` set to **auto**.
    The cache grows on demand. Seven eighths of the budget hold energies
    and wavefunctions. The remainder holds energy records for screening,
    including selected bands from an existing Fermi-level calculation.
    Each store evicts the least recently used records when full.
    The estimate includes an allowance for metadata. Returned arrays,
    temporary solver memory and initial EPC projections are separate.

    Reuse requires identical Cartesian coordinates and the same ordered
    band selection, including spin channels. The cache keeps reciprocal
    translations distinct. Replacing H, S or the translation array resets
    the cache. Treat these arrays as immutable during a run.

    Use zero to disable this cache and its energy screening. The existing
    mesh lookup in supported transport and superconductivity calculations
    remains available. See :ref:`Electronic state statistics <electron_cache_stats>`.

    .. code-block:: yaml

        advanced:
          electron_cache_mem: 32

:ref:`Back to top <cal_title_keywords>`

.. _cal_epc_mesh_reuse:
.. param-card:: epc_mesh_reuse
   :options: True | False
   :default: True
   :block: advanced

    Share electronic states across regular q grids. Each rank keeps its
    local phonon modes and q weights. QTrans distributes distinct unwrapped
    k+q points separately, returns selected states to the requesting ranks,
    and groups initial states to reuse electron-phonon projections.

    Supported nonmagnetic calculations use the **auto** electronic solver
    without SOC. The following workflows use sparse gradients, except for
    **pomega**, which only needs electronic energies.

    * **band** with **disp_renormalize** and electron self-energy supports
      arbitrary k paths and optional :ref:`SE_mode_resolved <cal_SE_mode_resolved>`.
      The Fermi mesh does not determine the path spacing. If no two active
      path points differ by an integer number of q steps along every axis,
      QTrans processes projection tiles locally without exchanging waves.
      The self-energy uses the probe energy range and phonon frequencies.
    * **superconductivity** additionally requires
      :ref:`pairing_mesh_reuse <cal_pairing_mesh_reuse>`.
    * **transport_spectrum** retains the velocity factors and the Fermi
      window. If the selected initial states exceed the batch budget,
      QTrans broadcasts the initial states one rank at a time.
    * **conductivity** and **resistivity** retain the ERTA or IBTE energy
      windows and phonon matching. Commensurate meshes can preselect pairs
      with the IBZ table. Final scattering rates use directly solved energies.
    * **pomega** exchanges only the energies needed for the phase-space sum.

    Monte Carlo transport, long-range scattering corrections and spinor
    calculations retain their existing loops. A restart that already
    contains the requested strengths bypasses the electronic sweep.

    .. code-block:: yaml

        advanced:
          epc_mesh_reuse: True
          q_split_mode: hash-cyclic
          epc_cache_mem: 256
          k_batch_mem: 256

    Set **epc_mesh_reuse** to **False** for a comparison with the original
    loops. Use a fresh output directory. Changing the execution order can
    affect floating-point rounding, particularly for degenerate bands.
    Small grids or few repeated states may give little speedup. The local
    :ref:`electron_cache_mem <cal_electron_cache_mem>` budget is independent
    of distributed state reuse.

:ref:`Back to top <cal_title_keywords>`

.. _cal_epc_cache_mem:
.. param-card:: epc_cache_mem
   :options: Non-negative integer (MiB)
   :default: 256
   :block: advanced

    Per-rank budget for initial electron-phonon projections. Use zero to
    disable preprojection and evaluate the contractions directly. This budget
    is independent of :ref:`k_batch_mem <cal_k_batch_mem>`. For example,
    to increase projection reuse without changing wavefunction batches:

    .. code-block:: yaml

        advanced:
          k_batch_mem: 256
          epc_cache_mem: 512

    For filtered sparse calculations, half the budget is reserved for
    cached states and half for projection temporaries. Two collinear spin
    channels share the budget equally. A complex double precision state
    uses 16 × (number of cells) × (number of orbitals) × (3 × number of
    atoms) bytes. Fixed-k sparse paths instead check that all selected
    projections and phased initial waves fit together. Dense calculations
    use the cut cell list and include the wave and phase keys in sizing.

    In spinor calculations, sparse EPC paths and grids, electron and phonon
    self-energies, and transport spectra preserve the complex gradient even when
    the cache is disabled or too small. Older real-only contractions in
    EPC paths, electron self-energies and resistivity could misread complex
    gradients. Recheck affected results obtained with those routines.

    Both budgets apply per MPI rank. Allow additional memory for gradients,
    electronic solvers, MPI and other arrays. If a projection does not fit,
    the corresponding calculation can fall back to the original kernel.
    See :ref:`EPC cache statistics <epc_cache_stats>` for diagnostics.

:ref:`Back to top <cal_title_keywords>`

.. _cal_soc_switch:
.. param-card:: soc_switch
   :options: True | False
   :default: False
   :block: advanced

    If **True**, the system will be treated with spin-orbit coupling (SOC).

:ref:`Back to top <cal_title_keywords>`

.. _cal_magnetic_type:
.. param-card:: magnetic_type
   :options: 'none' | 'collinear' | 'nc'
   :default: 'none'
   :block: advanced

    Specifies the magnetic configuration of the system.

    .. list-table:: Magnetic Configuration
        :header-rows: 0
        :stub-columns: 0
        :class: custom-table center-align-text 
        :name: cal-magnetic-conf-table
        
        * - 'none'
            - Non-magnetic
        * - 'collinear'
            - Collinear spin configuration
        * - 'nc'
            - Non-collinear spin configuration

:ref:`Back to top <cal_title_keywords>`

.. _cal_magnetic_tolerance:
.. param-card:: magnetic_tolerance
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.01
   :block: advanced

    Threshold (in Bohr magneton) for identifying magnetic atoms.

:ref:`Back to top <cal_title_keywords>`

.. _cal_moment_similar_tolerence:
.. param-card:: moment_similar_tolerence
   :options: <b><i>*FLOAT*</i></b>
   :default: -1.0
   :block: advanced

    Threshold (in Bohr magneton) to judge if two atomic magnetic moments
    are similar enough to be considered identical.

:ref:`Back to top <cal_title_keywords>`

.. _cal_doping_charge:
.. param-card:: doping_charge
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.0
   :block: advanced

    The extra charge (in elementary charge) in the system.
    Negative values indicate electron doping.
    The Fermi level is adjusted accordingly using the rigid-band approximation.

:ref:`Back to top <cal_title_keywords>`

.. _cal_system_2D:
.. param-card:: system_2D
   :options: True | False
   :default: False
   :block: advanced

    If **True**, the system will be treated as 2D system.

:ref:`Back to top <cal_title_keywords>`

.. _cal_tetra_integral:
.. param-card:: tetra_integral
   :options: True | False
   :default: False
   :block: advanced

    If **True**, the program uses the tetrahedron method for
    Brillouin zone integration. Currently, it is only supported
    when :ref:`cal_mode <cal_cal_mode>` is set to **'dos'**.

:ref:`Back to top <cal_title_keywords>`

dos block
^^^^^^^^^^^^^^

.. _cal_dos_qp:
.. param-card:: dos_qp
   :options: 'electron' | 'phonon'
   :default: 'electron'
   :block: dos

    Specifies the particle whose density of states (DOS) is to be calculated.

:ref:`Back to top <cal_title_keywords>`

.. _cal_dos_npoints:
.. param-card:: dos_npoints
   :options: <b><i>*INT*</i></b>
   :default: 1000
   :block: dos

    Specifies the number of energy sampling points
    used in the density of states (DOS) calculation.  
    The energy range defined in :ref:`dos_erange <cal_dos_erange>`
    is sampled uniformly at this number of points, including both endpoints
    (giving ``dos_npoints - 1`` intervals).

:ref:`Back to top <cal_title_keywords>`

.. _cal_dos_erange:
.. param-card:: dos_erange
   :options: <b><i>*LIST[FLOAT, FLOAT]*</i></b>
   :default: None
   :block: dos

    Specifies the energy range (in eV), given as **[min, max]**,
    over which the density of states (DOS) is calculated.

:ref:`Back to top <cal_title_keywords>`

.. _cal_dos_mesh_size:
.. param-card:: dos_mesh_size
   :options: <b><i>*LIST[INT, INT, INT]*</i></b>
   :default: [32, 32, 32]
   :block: dos

    Specifies the size of the reciprocal-space **k**-point sampling grid
    used for density of states (DOS) calculations.

:ref:`Back to top <cal_title_keywords>`

.. _cal_dos_smear:
.. param-card:: dos_smear
   :options: <b><i>*FLOAT*</i></b>
   :default: 10.0
   :block: dos

    Specifies the smearing parameter for density of states (DOS) calculations.
    Read :ref:`tutorials/smearing method <tutorial-smearing>` for more details.

:ref:`Back to top <cal_title_keywords>`

.. _cal_dos_gauss_type:
.. param-card:: dos_gauss_type
   :options: -99 | -1 | <b><i>*UNSIGNED INT*</i></b>
   :default: 0
   :block: dos

    Electronic DOS uses a Fermi-level search and accepts only ``0`` and ``-99``.
    Broadened phonon DOS also supports ``-1`` and orders ``1`` through ``10``.
    Unsupported selectors cause a configuration error.
    Read :ref:`tutorials/smearing method <tutorial-smearing>` for more details.

:ref:`Back to top <cal_title_keywords>`


dispersion block
^^^^^^^^^^^^^^^^^^

.. _cal_disp_renormalize:
.. param-card:: disp_renormalize
   :options: True | False
   :default: False
   :block: dispersion

    If **True**, calculate the spectral function along the selected electron
    or phonon path. For electrons, see the path-specific behavior of
    :ref:`epc_mesh_reuse <cal_epc_mesh_reuse>`.
    For phonons, QTrans integrates electronic transitions
    over the k mesh at each path point and writes ``phonon.spectrum`` and
    ``self_energy/phonon-se-*.dat``. The sparse phonon self-energy path
    supports scalar and spinor wavefunctions, including SOC. Separate
    collinear spin channels are unsupported for sparse phonon self-energy.

:ref:`Back to top <cal_title_keywords>`

.. _cal_disp_lambda:
.. param-card:: disp_lambda
   :options: True | False
   :default: False
   :block: dispersion

    If **True**, the electron-phonon coupling strength along the phonon dispersion will be calculated.

:ref:`Back to top <cal_title_keywords>`

.. _cal_high_symmetry_points:
.. param-card:: high_symmetry_points
   :options: <b><i>*LIST[LIST[FLOAT, FLOAT, FLOAT]]*</i></b>
   :default: None
   :block: dispersion

    The high-symmetry points used to calculate the dispersion relation.  
    Formatted as: **[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]**.

:ref:`Back to top <cal_title_keywords>`

.. _cal_high_symmetry_labels:
.. param-card:: high_symmetry_labels
   :options: <b><i>*LIST[STRINGS]*</i></b>
   :default: None
   :block: dispersion

    The  labels of the high-symmetry points
    used to calculate the dispersion relation.  
    Formatted as: ['**G**', '**L**'].

:ref:`Back to top <cal_title_keywords>`

.. _cal_nks_path:
.. param-card:: nks_path
   :options: <b><i>*INT*</i></b>
   :default: 200
   :block: dispersion

    Specifies the number of **k**-points sampled
    along the path for the dispersion relation calculation.

:ref:`Back to top <cal_title_keywords>`

.. _cal_dispersion_select_index:
.. param-card:: dispersion_select_index
   :options: <b><i>*STRING*</i></b> | <b><i>LIST[INTS]</i></b>
   :default: None
   :block: dispersion

    Specifies the band or branch indices 
    for the dispersion relation calculation.
    Read :ref:`tutorials/Dispersion of Quasiparticle <tutorial-dispersion>`
    and :ref:`tutorials/EPC Path <tutorial-epc-path>`
    for more details.

:ref:`Back to top <cal_title_keywords>`

.. _cal_epc_path_fix_k:
.. param-card:: epc_path_fix_k
   :options: <b><i>*LIST[FLOAT, FLOAT, FLOAT]*</i></b>
   :default: None
   :block: dispersion

    Specifies the fixed **k**-point for the EPC path calculation.
    Read :ref:`tutorials/EPC Path <tutorial-epc-path>`
    for more details.

:ref:`Back to top <cal_title_keywords>`

.. _cal_save_eigen_vectors:
.. param-card:: save_eigen_vectors
   :options: 'none' | 'ascii'
   :default: 'none'
   :block: dispersion

    Specifies the format used to save eigenvectors
    after solving the quasiparticle eigenproblem.

   .. list-table:: Eigenvectors Saving Format
        :header-rows: 0
        :stub-columns: 0
        :class: custom-table center-align-text
        :name: cal-eigenvec-save-table

        * - 'none'
          - Do not save the eigenvectors.
        * - 'ascii'
          - Save eigenvectors in ASCII format.

:ref:`Back to top <cal_title_keywords>`

phonon block
^^^^^^^^^^^^^^

.. _cal_supercell_matrix:
.. param-card:: supercell_matrix
   :options: <b><i>*LIST[LISTS[FLOAT, FLOAT, FLOAT]]*</i></b>
   :default: None
   :block: phonon

    Specifies the :math:`3 \times 3` matrix used to construct the supercell
    from the unit cell for phonon calculations with the Phonopy package.

:ref:`Back to top <cal_title_keywords>`

.. _cal_unitcell_filename:
.. param-card:: unitcell_filename
   :options: <b><i>*STRING*</i></b>
   :default: './POSCAR'
   :block: phonon

    The unit cell POSCAR file used for phonon calculations with the Phonopy package.

:ref:`Back to top <cal_title_keywords>`

.. _cal_force_infos_filename:
.. param-card:: force_infos_filename
   :options: <b><i>*STRING*</i></b>
   :default: './FORCE_SETS'
   :block: phonon

    Path to the phonon force data loaded by Phonopy. Supported inputs are
    extensionless text ``FORCE_SETS`` or ``FORCE_CONSTANTS`` files,
    force-constant files ending in ``.h5`` or ``.hdf5``, and Phonopy
    ``.yaml`` files containing the required structure and force data.

    For text inputs, the first line distinguishes ``FORCE_SETS`` (one field)
    from ``FORCE_CONSTANTS`` (two fields). These files are read using the
    default VASP unit convention: displacements in angstrom, forces in
    eV/angstrom, and force constants in eV/angstrom squared. A filename
    does not identify or convert units. See
    :ref:`Phonon Force Data Preparation <tutorial-phonon-prep>` for the
    workflow and the conversion required for ABACUS-generated force sets.

    QTrans reuses the configured Phonopy dynamical matrix across q points
    and sizes the temporary blocks for a target of 64 MiB, with at least
    one point per block. Returned eigenvectors and LAPACK workspace require
    additional memory. Phonon DOS and ordinary phonon dispersions without
    eigenvector output use an eigenvalue-only solver. Near zero the full
    solver preserves the sign of soft modes. EPC calculations retain the
    phonon eigenvectors.

:ref:`Back to top <cal_title_keywords>`

.. _cal_apply_correction:
.. param-card:: apply_correction
   :options: True | False
   :default: False
   :block: phonon

    If **True**, the system is treated as polar,
    and the non-analytic correction to the phonon frequencies is included.
    In addition, the dipole contribution to the long-range electron-phonon
    coupling matrix elements is included.

:ref:`Back to top <cal_title_keywords>`

.. _cal_quadrupole_correction:
.. param-card:: quadrupole_correction
   :options: True | False
   :default: False
   :block: phonon

    Controls whether the long-range dynamical quadrupole contribution is included in the electron–phonon coupling matrix
    elements. When set to True, QTrans reads the dynamical quadrupole tensors from ``Q_file``. This parameter can be set 
    independently of ``apply_correction``. Enabling both parameters includes the long-range dipole and quadrupole contributions; 
    enabling only ``quadrupole_correction`` includes the quadrupole contribution alone.

:ref:`Back to top <cal_title_keywords>`

.. _cal_Q_file:
.. param-card:: Q_file
   :options: <b><i>*STRING*</i></b>
   :default: './quadrupole.fmt'
   :block: phonon

    
    Specifies the path to the dynamical quadrupole tensor file. The file is read only when ``quadrupole_correction`` is True.
    The structure of ``Q_file`` is:

    .. code-block:: text

        atom  dir    Qxx      Qyy      Qzz      Qyz      Qxz      Qxy
        1     1      ******   ******   ******   ******   ******   ******
        1     2      ******   ******   ******   ******   ******   ******
        1     3      ******   ******   ******   ******   ******   ******
        2     1      ******   ******   ******   ******   ******   ******
        2     2      ******   ******   ******   ******   ******   ******
        2     3      ******   ******   ******   ******   ******   ******
        ......

    ``******`` represents a quadrupole-tensor component.

    The file should contain a header beginning with atom, followed by :math:`3 \times N` consecutive data rows, where :math:`N` is the number of
    atoms in the unit cell. Each atom occupies three rows corresponding to displacements along the Cartesian x, y, and z 
    directions (dir = 1, 2, 3). Atoms must appear in the same order as in the unit cell used for the calculation. Value 
    of the quadrupoles is in units of :math:`e \cdot \mathrm{bohr}`. Quadrupole tensors can be obtained using `ABINIT software <https://docs.abinit.org/topics/longwave/>`_.

:ref:`Back to top <cal_title_keywords>`

.. _cal_BECs:
.. param-card:: BECs
   :options: <b><i>*LIST[LISTS[LISTS[FLOAT, FLOAT, FLOAT]]]*</i></b>
   :default: None
   :block: phonon

    The Born effective charge used for long-range corrections in polar system.
    Should be a :math:`\text{number_of_atoms} \times 3 \times 3` tensor.

:ref:`Back to top <cal_title_keywords>`

.. _cal_DL:
.. param-card:: DL
   :options: <b><i>*LIST[LISTS[FLOAT, FLOAT, FLOAT]]*</i></b>
   :default: None
   :block: phonon

    The dielectric constant matrix used for long-range corrections in polar system.  
    Should be a :math:`3 \times 3` matrix.

:ref:`Back to top <cal_title_keywords>`

.. _cal_thickness:
.. param-card:: thickness
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.0
   :block: phonon

    The effective thickness used for long-range corrections in 2D polar system.

:ref:`Back to top <cal_title_keywords>`

.. _cal_chiral_projection:
.. param-card:: chiral_projection
   :options: True | False
   :default: False
   :block: phonon

    If **True**, the phonon eigenvectors will be projected onto
    XY-chiral phonon modes.

:ref:`Back to top <cal_title_keywords>`

epc block
^^^^^^^^^^^^^^

.. _cal_grad_mat_path:
.. param-card:: grad_mat_path
   :options: <b><i>*STRING*</i></b>
   :default: './grad_mat_sparse.npy'
   :block: epc

    Path to the Hamiltonian gradient matrix generated by **QTrans**.
    The default points to the recommended sparse file and matches
    :ref:`read_sparse_grad_mat <cal_read_sparse_grad_mat>`, which defaults to
    **True**. Set the path explicitly if the file is elsewhere. Legacy dense
    files require both their own path and ``advanced.read_sparse_grad_mat: False``.
    Read :ref:`tutorials/EPC Gradient Matrix Preparation <tutorial-epc-grad-prep>`
    for more details.

:ref:`Back to top <cal_title_keywords>`

.. _cal_mat_info_sc_path:
.. param-card:: mat_info_sc_path 
   :options: <b><i>*STRING*</i></b>
   :default: './mat_info_sc.npy'
   :block: epc

    Path to the file containing the mappings
    between supercells and the unit cell, generated by **QTrans**.
    Read :ref:`tutorials/EPC Gradient Matrix Preparation <tutorial-epc-grad-prep>`
    for more details.

:ref:`Back to top <cal_title_keywords>`

.. _cal_cell_range_cut:
.. param-card:: cell_range_cut
   :options: <b><i>*LIST[INT, INT, INT]*</i></b>
   :default: [2, 2, 2]
   :block: epc

    Specifies the range of supercell lattice vectors to be
    included in the summation when calculating the electron phonon coupling matrix.
    The supercell with lattice vector which is beyond this value will be neglected.

:ref:`Back to top <cal_title_keywords>`

.. _cal_phonon_frequency_cutoff:
.. param-card:: phonon_frequency_cutoff
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.5
   :block: epc

    Phonon energy cutoff (in meV).
    Phonon modes with energies below this threshold will be ignored in the related calculation.

:ref:`Back to top <cal_title_keywords>`

.. _cal_LRC_taylor_order:
.. param-card:: LRC_taylor_order
   :options: 0 | 1
   :default: 0
   :block: epc

    The taylor expansion order used in
    long-range correction of electron phonon coupling matrix
    in polar system.
    Read :ref:`Theory/Electron Phonon Coupling <theory_epc>`
    for more details.

:ref:`Back to top <cal_title_keywords>`

.. _cal_q_cut:
.. param-card:: q_cut
   :options: <b><i>*FLOAT*</i></b>
   :default: 100.0
   :block: epc

    Specifies the cutoff for applying long-range corrections:
    only q-points with magnitudes smaller than this value will be included. 
    The unit is the length of the first reciprocal lattice vector.

:ref:`Back to top <cal_title_keywords>`


transport block
^^^^^^^^^^^^^^^^^

.. _cal_k_size:
.. param-card:: k_size
   :options: <b><i>*LIST[INT, INT, INT]*</i></b>
   :default: [32, 32, 32]
   :block: transport

    The size of **k** grid for integral over Brillouin Zone (BZ).

:ref:`Back to top <cal_title_keywords>`

.. _cal_q_size:
.. param-card:: q_size
   :options: <b><i>*LIST[INT, INT, INT]*</i></b>
   :default: [32, 32, 32]
   :block: transport

    The size of **q** grid for integral over Brillouin Zone (BZ).

:ref:`Back to top <cal_title_keywords>`

.. _cal_bands_indices:
.. param-card:: bands_indices
   :options: <b><i>*STRING* or LIST[INT]*</i></b>
   :default: None
   :block: transport

    Specifies the band indices relevant to transport property calculations.  
    Band indices start from 1.

    This parameter accepts either:
   
    - A string defining ranges, e.g. ``'1-6'`` or ``'1-3,5,7-8'``  
    - A list of integers, e.g. ``[1, 2, 3]`` or ``[5]``

:ref:`Back to top <cal_title_keywords>`

.. _cal_fermi_maxiter:
.. param-card:: fermi_maxiter
   :options: <b><i>*INT*</i></b>
   :default: 100
   :block: transport

    Maximum number of iterations for the bisection method used in Fermi level calculation.

:ref:`Back to top <cal_title_keywords>`

.. _cal_fermi_shift:
.. param-card:: fermi_shift
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.0
   :block: transport

    Manual shift of the Fermi level (in eV).

:ref:`Back to top <cal_title_keywords>`

.. _cal_temperature:
.. param-card:: temperature
   :options: <b><i>*FLOAT*</i></b>
   :default: 300.0
   :block: transport

    Temperature of the system, in Kelvin.

:ref:`Back to top <cal_title_keywords>`

.. _cal_smeark:
.. param-card:: smeark
   :options: <b><i>*FLOAT*</i></b>
   :default: 25
   :block: transport

    Smearing width (in meV) applied to the delta function in the summation over electronic states.

:ref:`Back to top <cal_title_keywords>`

.. _cal_smearq:
.. param-card:: smearq
   :options: <b><i>*FLOAT*</i></b>
   :default: 25
   :block: transport

    Energy broadening (in meV). In scattering-rate calculations, it broadens
    the energy-conservation delta function involving the electronic energy
    difference and phonon absorption or emission. In superconductivity and
    transport spectra, it broadens the phonon-energy delta function on the
    spectral energy grid. It is a numerical width, not a phonon temperature.

:ref:`Back to top <cal_title_keywords>`

.. _cal_gauss_type:
.. param-card:: gauss_type
   :options: <b><i>*INT*</i></b>
   :default: 0
   :block: transport

    Fermi-level searches require ``0`` or ``-99``. Delta kernels alone also
    support ``-1`` and orders ``1`` through ``10``. Unsupported selectors
    cause a configuration error. Read :ref:`tutorials/Smearing method <tutorial-smearing>`
    for more details.

:ref:`Back to top <cal_title_keywords>`

.. _cal_e_thr:
.. param-card:: e_thr
   :options: <b><i>*FLOAT*</i></b>
   :default: 75
   :block: transport

    Energy threshold for the match table (in meV). Typically three times of the smearing width applied to the delta function.

:ref:`Back to top <cal_title_keywords>`

.. _cal_is_hole:
.. param-card:: is_hole
   :options: True | False
   :default: False
   :block: transport

    If True, the carriers are assumed to be holes in transport calculations.

:ref:`Back to top <cal_title_keywords>`

.. _cal_mode_resolved:
.. param-card:: mode_resolved
   :options: True | False
   :default: False
   :block: transport

    If **True**, the mode-resolved scattering rate will be saved.

:ref:`Back to top <cal_title_keywords>`


conductivity block
^^^^^^^^^^^^^^^^^^^

.. _cal_over_band_edge_conductivity:
.. param-card:: over_band_edge
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.2
   :block: conductivity

    Specifies the energy cutoff (in eV) for selecting electronic states.
    For metals, it is the half-width of the window around the Fermi level.
    For semiconductors, it is the energy extent into the conduction band
    from the CBM, or into the valence band from the VBM.
    This selection limits the states included in transport-related calculations.

:ref:`Back to top <cal_title_keywords>`

.. _cal_MC_sampling:
.. param-card:: MC_sampling
   :options: 'none' | 'uniform' | 'Cauchy'
   :default: 'none'
   :block: conductivity

    Specifies the type of importance sampling used in Monte Carlo integration.  

    - ``none``: No importance sampling.  
    - ``uniform``: Uniform random sampling.  
    - ``Cauchy``: Cauchy-distributed sampling, which emphasizes sampling near singularities.

:ref:`Back to top <cal_title_keywords>`

.. _cal_polar_split:
.. param-card:: polar_split
   :options: 'none' | 'polar' | 'rmp'
   :default: 'none'
   :block: conductivity

    Specifies whether to separate the polar and non-polar contributions to the scattering rate. 

    - ``none``: No splitting is applied.  
    - ``polar``: Computes only the polar (long-range) part of the scattering rate.  
    - ``rmp``: Computes only the remainder (non-polar) part.

    See :ref:`theory/Electron Phonon Coupling <theory_epc>`
    for more details.

:ref:`Back to top <cal_title_keywords>`

.. _cal_cauchy_scale:
.. param-card:: cauchy_scale
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.035
   :block: conductivity

    The scale parameter :math:`\gamma` of the Cauchy distribution used for importance sampling.  
    This is only effective when ``MC_sampling: cauchy``.

    The probability density function is given by:

    .. math::

        f(x) = \frac{1}{\pi} \cdot \frac{\gamma}{x^2 + \gamma^2}

    where :math:`\gamma` is the scale parameter.

:ref:`Back to top <cal_title_keywords>`

.. _cal_sampling_seed:
.. param-card:: sampling_seed
   :options: <b><i>*INT*</i></b>
   :default: 1
   :block: conductivity

    Random seed used for Monte Carlo sampling to ensure reproducibility.

:ref:`Back to top <cal_title_keywords>`

.. _cal_nsamples:
.. param-card:: nsamples
   :options: <b><i>*INT*</i></b>
   :default: 1000000
   :block: conductivity

    The number of sampling **q** points in the Monte Carlo integration.
    This is effective for both ``MC_sampling: cauchy`` and
    ``MC_sampling: uniform``; it is unused for regular-grid sampling.

:ref:`Back to top <cal_title_keywords>`

.. _cal_ncarrier_conductivity:
.. param-card:: ncarrier
   :options: <b><i>*FLOAT*</i></b>
   :default: 10000000000000000.0
   :block: conductivity

    The carrier concentration in :math:`\mathrm{cm}^{-3}` for a three-dimensional
    system, or :math:`\mathrm{cm}^{-2}` when ``advanced.system_2D: True``.

:ref:`Back to top <cal_title_keywords>`

.. _cal_mob_level:
.. param-card:: mob_level
   :options: 'erta' | 'ibte'
   :default: 'erta'
   :block: conductivity

    Selects the solver for ``conductivity`` and ``resistivity`` calculations.

    - ``erta``: Self-energy relaxation time approximation.  
    - ``ibte``: Iterative Boltzmann Transport Equation approach.

    See :ref:`theory/Conductivity Calculation <tutorial-conductivity>`
    for more details.

:ref:`Back to top <cal_title_keywords>`

.. _cal_polar_rate_path:
.. param-card:: polar_rate_path
   :options: None | <b><i>*STRING*</i></b>
   :default: None
   :block: conductivity

    Path to the precomputed scattering rate file for the polar part of the interaction.

:ref:`Back to top <cal_title_keywords>`

.. _cal_rmp_rate_path:
.. param-card:: rmp_rate_path
   :options: None | <b><i>*STRING*</i></b>
   :default: None
   :block: conductivity

    Path to the precomputed scattering rate file for the remainder (non-polar) part of the interaction.

:ref:`Back to top <cal_title_keywords>`

.. _cal_epc_rate_path:
.. param-card:: epc_rate_path
   :options: None | <b><i>*STRING*</i></b>
   :default: None
   :block: conductivity

    Path to the precomputed total scattering rate file.

.. _cal_scattering_channel_dir:
.. param-card:: scattering_channel_dir
   :options: None | <b><i>*STRING*</i></b>
   :default: None
   :block: conductivity

    Path to the folder containing the precomputed scattering channels required for iterative Boltzmann transport equation calculations.

:ref:`Back to top <cal_title_keywords>`

.. _cal_ibte_error:
.. param-card:: ibte_error
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.00001
   :block: conductivity

    Absolute convergence threshold for the iterative Boltzmann Transport
    Equation (IBTE). The maximum change in tensor components between
    consecutive iterations is compared with this value. Use S/m for bulk
    metals, S for two-dimensional metals and :math:`\mathrm{cm}^2/(\mathrm{V}\,\mathrm{s})`
    for semiconductor mobility. This parameter is only effective when
    ``mob_level: ibte``.

:ref:`Back to top <cal_title_keywords>`

.. _cal_ibte_cycle:
.. param-card:: ibte_cycle
   :options: <b><i>*INT*</i></b>
   :default: 200
   :block: conductivity

    Maximum number of iterations allowed in the IBTE calculation loop.

:ref:`Back to top <cal_title_keywords>`

superconductivity block
^^^^^^^^^^^^^^^^^^^^^^^^

.. _cal_sc_method:
.. param-card:: sc_method
   :options: 'allen_dynes'
   :default: 'allen_dynes'
   :block: superconductivity

    Specifies the method used for superconductivity calculation.

    - ``allen_dynes``: Allen-Dynes modified McMillan equation

:ref:`Back to top <cal_title_keywords>`

.. _cal_pairing_mesh_reuse:
.. param-card:: pairing_mesh_reuse
   :options: True | False
   :default: True
   :block: superconductivity

    Reuse final electronic states across MPI ranks when building the pairing
    spectrum for Allen–Dynes or isotropic FSR Eliashberg calculations.
    Both this flag and :ref:`epc_mesh_reuse <cal_epc_mesh_reuse>` must be enabled. This
    requires a nonmagnetic, non-SOC regular mesh, sparse gradients, the
    automatic electronic solver and the native batch path. Other cases use
    the original loop over q points.

    QTrans identifies equal **unwrapped** k+q sums using integer grid
    addresses. In the advanced block, ``q_split_mode: hash-cyclic`` (default)
    distributes q points across ranks in a deterministic shuffled order.
    Use ``q_split_mode: contiguous`` for consecutive q ranges. Both layouts
    keep the original q order in the restart file. The q partition controls
    phonons and EPC accumulation. Electronic work is distributed independently.

    When each k dimension is divisible by its corresponding q dimension,
    screening uses the existing
    energy table. Other meshes use an energy-only calculation at each
    distinct final point before requesting candidate wavefunctions. The
    original energy window is applied to the returned states.

    The :ref:`epc_cache_mem <cal_epc_cache_mem>` budget controls initial
    projection tiles. :ref:`k_batch_mem <cal_k_batch_mem>` guides the sizes of
    solver batches and exchange buffers. These are per-rank budgets and do
    not limit total process memory. Large groups may need multiple passes.
    The separate :ref:`electron_cache_mem <cal_electron_cache_mem>` cache
    still matches exact Cartesian coordinates locally.

    Use **False** to compare against the original q loop, for example when
    few addresses repeat or communication dominates. Different orders of
    floating-point operations can change the last digits. Verify the band
    window near degeneracies. An EPC restart bypasses both paths.

    .. code-block:: yaml

        superconductivity:
          pairing_mesh_reuse: True

:ref:`Back to top <cal_title_keywords>`

.. _cal_mus:
.. param-card:: mus
   :options: <b><i>*LIST[FLOAT, FLOAT, FLOAT]*</i></b>
   :default: [0.05, 0.25, 0.01]
   :block: superconductivity

    Dimensionless Coulomb pseudopotentials :math:`\mu^*` for the Allen-Dynes
    formula. Supply ``[start, stop, step]`` as three finite numbers with
    ``0 <= start < stop`` and ``step > 0``.

    The grid includes ``stop`` only when a whole number of steps reaches it
    in decimal arithmetic. For example, ``[0.10, 0.20, 0.05]`` gives 0.10,
    0.15 and 0.20, while ``[0.10, 0.19, 0.05]`` gives 0.10 and 0.15.
    The default grid contains 21 values from 0.05 through 0.25.

:ref:`Back to top <cal_title_keywords>`

.. _cal_omega_range_sc:
.. param-card:: omega_range
   :options: <b><i>*LIST[FLOAT, FLOAT]*</i></b>
   :default: [0, 100]
   :block: superconductivity

    Specifies the energy range (in meV),
    given as **[min, max]**,
    over which the Eliashberg spectrum function will be calculated.

:ref:`Back to top <cal_title_keywords>`

.. _cal_omega_step_sc:
.. param-card:: omega_step
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.01
   :block: superconductivity

    Specifies the energy step (in meV)
    used for the Eliashberg spectral function.

:ref:`Back to top <cal_title_keywords>`

pomega block
^^^^^^^^^^^^^

.. _cal_omega_range_po:
.. param-card:: omega_range
   :options: <b><i>*LIST[FLOAT, FLOAT]*</i></b>
   :default: [0.0, 100.0]
   :block: pomega

    Specifies the energy range (in meV),
    given as **[min, max]**,
    over which the frequency-dependent nesting function will be calculated.

:ref:`Back to top <cal_title_keywords>`

.. _cal_omega_step_po:
.. param-card:: omega_step
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.01
   :block: pomega

    Specifies the energy step (in meV)
    used for the frequency-dependent nesting function.

:ref:`Back to top <cal_title_keywords>`

.. _cal_pomega_restart:
.. param-card:: pomega_restart
   :options: True | False
   :default: False
   :block: pomega

    If True, the Pomega calculation will be restarted from '{self.outdir}/Pomega_restart.npz'.

:ref:`Back to top <cal_title_keywords>`


breakdown block
^^^^^^^^^^^^^^^^

.. _cal_fbd_erange:
.. param-card:: fbd_erange
   :options: <b><i>*LIST[FLOAT, FLOAT, FLOAT]*</i></b>
   :default: [0.0, 1.0, 0.01]
   :block: breakdown

    Specifies the energy range and step (in eV),
    given as **[min, max, step]**,
    over which the breakdown properties will be calculated.
    The energy is referenced to the conduction band minimum.

:ref:`Back to top <cal_title_keywords>`

.. _cal_fbd_rate_file:
.. param-card:: fbd_rate_file
   :options: None | <b><i>*STRING*</i></b>
   :default: None
   :block: breakdown

    Path to a previously generated **QTrans** breakdown rate file. If not
    ``None``, the scattering and energy-loss rates are read from this file
    instead of being recomputed.

    The file must have six whitespace-separated columns:
    ``ik_ibz``, ``ibnd``, ``weight_k``, ``enk``, ``scattering_rate``, and
    ``energy_loss_rate``. Indices are zero-based and must match the current
    irreducible k-point ordering and band selection. Energy and rates use
    internal atomic units: Hartree, Hartree, and Hartree squared,
    respectively (with atomic time and hbar = 1). Comment lines start with
    ``#``. Duplicate index pairs are rejected; omitted states remain unavailable.

    Reuse a file only with compatible structures, bands, k-point grids,
    temperature, phonon data, and broadening settings. Older files expressed
    in eV, 1/ps, and eV/ps require unit conversion before reuse.

:ref:`Back to top <cal_title_keywords>`

.. _cal_fbd_effective_mass:
.. param-card:: fbd_effective_mass
   :options: <b><i>*FLOAT*</i></b>
   :default: 1.0
   :block: breakdown

    The electron effective mass (in :math:`m_\text{e}`)
    in intrinsic breakdown field strength formula.


:ref:`Back to top <cal_title_keywords>`

.. _cal_fbd_exp_bandgap:
.. param-card:: fbd_exp_bandgap
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.0
   :block: breakdown

    The band gap value (in eV)
    in intrinsic breakdown field strength formula.

:ref:`Back to top <cal_title_keywords>`

transport_spectrum block
^^^^^^^^^^^^^^^^^^^^^^^^

.. _cal_omega_range_transport_spectrum:
.. param-card:: omega_range
   :options: <b><i>*LIST[FLOAT,FLOAT]*</i></b>
   :default: [0, 100]
   :block: transport_spectrum

    Phonon energy range in meV for the spectra in ``a2f.dat``.

:ref:`Back to top <cal_title_keywords>`

.. _cal_omega_step_transport_spectrum:
.. param-card:: omega_step
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.01
   :block: transport_spectrum

    Positive energy spacing in meV for the spectral grid.

:ref:`Back to top <cal_title_keywords>`

boltzmann block
^^^^^^^^^^^^^^^^

.. _cal_over_band_edge_boltzmann:
.. param-card:: over_band_edge
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.2
   :block: boltzmann

    Specifies the energy cutoff (in eV) for selecting electronic states.
    For metals, it is the half-width of the window around the Fermi level.
    For semiconductors, it is the energy extent into the conduction band
    from the CBM, or into the valence band from the VBM.
    This selection limits the states included in Boltzmann calculations.

:ref:`Back to top <cal_title_keywords>`

.. _cal_ncarrier_boltzmann:
.. param-card:: ncarrier
   :options: <b><i>*FLOAT*</i></b>
   :default: 10000000000000000.0
   :block: boltzmann

    The carrier concentration in :math:`\mathrm{cm}^{-3}` for a three-dimensional
    system, or :math:`\mathrm{cm}^{-2}` when ``advanced.system_2D: True``.

:ref:`Back to top <cal_title_keywords>`

.. _cal_temperature_lat:
.. param-card:: temperature_lat
   :options: <b><i>*FLOAT*</i></b>
   :default: 300.0
   :block: boltzmann

    Temperature of the lattice system, in Kelvin.

:ref:`Back to top <cal_title_keywords>`

.. _cal_time_step:
.. param-card:: time_step
   :options: <b><i>*FLOAT*</i></b>
   :default: 1.0
   :block: boltzmann

    Time step for solving the real-time Boltzmann equation, in femtosecond.

:ref:`Back to top <cal_title_keywords>`

.. _cal_energy_step:
.. param-card:: energy_step
   :options: <b><i>*FLOAT*</i></b>
   :default: 1.0
   :block: boltzmann

    Energy step for solving the real-time Boltzmann equation, in meV.

:ref:`Back to top <cal_title_keywords>`

.. _cal_num_step:
.. param-card:: num_step
   :options: <b><i>*INT*</i></b>
   :default: 100
   :block: boltzmann

    Number of steps for solving the real-time Boltzmann equation.

:ref:`Back to top <cal_title_keywords>`

.. _cal_norm_dist:
.. param-card:: norm_dist
   :options: True | False
   :default: False
   :block: boltzmann

    If True, the distribution will be normalized after each iteration when solving the real-time Boltzmann transport equation.

:ref:`Back to top <cal_title_keywords>`

.. _cal_boltz_solver:
.. param-card:: boltz_solver
    :options: 'euler' | 'rk4'
    :default: 'euler'
    :block: boltzmann

    Solution method for the real-time Boltzmann transport equation.

:ref:`Back to top <cal_title_keywords>`

.. _cal_output_step:
.. param-card:: output_step
   :options: <b><i>*INT*</i></b>
   :default: 1
   :block: boltzmann

    Number of steps between outputs when solving the real-time Boltzmann equation.

:ref:`Back to top <cal_title_keywords>`

.. _cal_efield:
.. param-card:: efield
    :options: <b><i>*LIST[FLOAT,FLOAT,FLOAT]*</i></b>
    :default: [0.0,0.0,0.0]
    :block: boltzmann

    The external electric field strength used when solving the real-time Boltzmann equation, in V/cm.

:ref:`Back to top <cal_title_keywords>`

self-energy block
^^^^^^^^^^^^^^^^^^

.. _cal_SE_type:
.. param-card:: SE_type
   :options: 'electron' | 'phonon'
   :default: 'electron'
   :block: self-energy

    Selects the quasiparticle for the self-energy. The **band** workflow
    selects electrons and the **phonon** workflow selects phonons.

:ref:`Back to top <cal_title_keywords>`

.. _cal_SE_mode_resolved:
.. param-card:: SE_mode_resolved
   :options: True, False
   :default: False
   :block: self-energy

    Save the complex electron self-energy contribution from
    every phonon branch in ``<outdir>/self_energy/electron_self_energy_modes.npz``.
    This option is independent of ``transport.mode_resolved``.

    Requires ``cal_mode: band``, ``disp_renormalize: True``,
    ``band_grid_mode: False``, ``SE_type: electron``, sparse gradients,
    ``magnetic_type: none``, ``soc_switch: False``, and both phonon long-range
    correction flags set to ``False``. Unsupported combinations are rejected
    from the original input, before workflow-specific overrides.

    All ``3 * natoms`` branches are saved after the q sum and electronic
    degeneracy average. Existing total self-energy and spectrum formats are
    preserved. The NPZ is created exclusively; use a new output directory for
    each run.

:ref:`Back to top <cal_title_keywords>`

.. _cal_SE_erange:
.. param-card:: SE_erange
    :options: <b><i>*LIST[FLOAT,FLOAT,FLOAT]*</i></b>
    :default: [0.0,0.0,0.0]
    :block: self-energy

    Specifies the energy range (in eV), given as **[min, max, step]**, over which the spectral function will be calculated.

:ref:`Back to top <cal_title_keywords>`

.. _cal_over_band_edge_self_energy:
.. param-card:: over_band_edge
   :options: <b><i>*FLOAT*</i></b>
   :default: 0.2
   :block: self-energy

    Specifies the width (in eV) of the energy window centered around 
    the Fermi level or band edge. This window determines the range of 
    electronic states included in self-energy calculations.

:ref:`Back to top <cal_title_keywords>`

.. _cal_ncarrier_self_energy:
.. param-card:: ncarrier
   :options: <b><i>*FLOAT*</i></b>
   :default: 10000000000000000.0
   :block: self-energy

    The carrier concentration in :math:`\text{cm}^{-3}`.

:ref:`Back to top <cal_title_keywords>`

==============
Release Notes
==============

1.1.0 (December 31, 2026)
-------------------------

* The default :ref:`electron_solver <cal_electron_solver>` now batches
  Hamiltonian and overlap assembly for nonmagnetic systems without SOC.
  Workflows can request just the energies or wavefunctions they need
  while retaining the full orbital basis. Existing inputs work unchanged.
* For band-resolved wavefunctions, the solver uses the original algorithm
  at k points with nearly degenerate target bands. Collinear and spinor
  calculations also retain the original solver. Set ``electron_solver``
  to ``legacy`` in the ``advanced`` block to compare results.
* EPC calculations reuse initial-state projections across phonon branches.
  :ref:`epc_cache_mem <cal_epc_cache_mem>` controls their memory budget
  separately from :ref:`k_batch_mem <cal_k_batch_mem>`. EPC path output
  reuses the phonon frequencies already computed by each MPI rank.
* Phonon self-energies now support sparse gradients for nonmagnetic
  systems without SOC. The calculation applies the initial-state energy
  window relative to the Fermi level and writes the self-energy and
  spectrum along the selected q path.

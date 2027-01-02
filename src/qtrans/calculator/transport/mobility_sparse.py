"""Bounded non-spin sparse EPC transport loop.

This module is called only by the conductivity/mobility sparse guard in
``scattering.py``.  Other transport physics keeps its established path.
"""


from qtrans.calculator.electrons import electron_states
from qtrans.calculator.epc_projection import SparseProjector
from qtrans.calculator.epc_mesh import StateSelection, mesh_enabled, run_mesh
from qtrans.calculator.registry import CONDUCTIVITY_MODES
from qtrans.core.constants import QTcts
from qtrans.core.timing import section
from qtrans.core.logging import time_logger
from qtrans.extensions import prepare_sparse_grad_cache
from qtrans.extensions import scattering_rate_cal_EPC_helper_sparse_batch
from qtrans.numerics.distributions import bose_weight, fermi_weight
from qtrans.parallel.mpi import allreduce_array_in_place_chunks
from qtrans.parallel.mpi import iter_bcast_array_by_rank_chunks
from qtrans.core.batch import get_k_batch_size
from qtrans.core.electron_cache import window_candidates
import numpy as np


_MPI_BUDGET = 256 * 1024 ** 2
_CHANNEL_DTYPE = [('ik', int), ('ikpq_ibz', int), ('ikpq_fbz', int),
                  ('iband', int), ('jband', int), ('trans_prob', float)]
_Q_PHASE_BLOCK_SIZE = 4096


def validate_commensurate_lookup(calculator, k_ibz, k_fbz, grid2ir, q_frac):
    """Return a reason to use direct solves, or ``None`` for a safe lookup.

    ``k_ibz`` and ``k_fbz`` are Cartesian; ``q_frac`` is fractional.  This
    checks both mesh origins and the two independently built IBZ row maps.
    """
    mesh = np.asarray(calculator.k_size, dtype=int)
    qmesh = np.asarray(calculator.q_size, dtype=int)
    if (mesh.shape != (3,) or qmesh.shape != (3,) or
            np.any(mesh < 1) or np.any(qmesh < 1)):
        return 'invalid k or q mesh dimensions'
    nfull = int(np.prod(mesh))
    k_ibz = np.asarray(k_ibz)
    k_fbz = np.asarray(k_fbz)
    q_frac = np.asarray(q_frac)
    mapped = np.asarray(grid2ir) if grid2ir is not None else None
    ibte_map = np.asarray(calculator.ir_indices)
    if (k_ibz.ndim != 2 or k_ibz.shape[1] != 3 or
            k_fbz.shape != (nfull, 3) or q_frac.ndim != 2 or
            q_frac.shape[1] != 3 or mapped is None or
            mapped.shape != (nfull,) or ibte_map.shape != (nfull,)):
        return 'incomplete full k mesh or IBZ map'
    if (np.any(mapped < 0) or np.any(mapped >= len(k_ibz)) or
            np.any(ibte_map < 0) or np.any(ibte_map >= len(k_ibz)) or
            not np.array_equal(mapped, ibte_map)):
        return 'IBZ mapping row order differs'
    if getattr(calculator, 'MC_sampling', 'none') != 'none':
        return 'q points use Monte Carlo sampling'
    if np.any(mesh % qmesh != 0):
        return 'q mesh does not divide k mesh'
    for name, kpoints in (('FBZ', k_fbz), ('IBZ', k_ibz)):
        # The mesh builder uses ``k_frac @ rec_latt``.  Invert that same
        # matrix here: ``_car2frac`` uses stored ``latt.T`` whose roundtrip
        # residual reaches 7.87e-6 mesh units on the MoS2 270x270 grid.
        frac = np.linalg.solve(calculator.graph_data.rec_latt.T,
                               kpoints.T).T
        scaled = np.mod(frac, 1.0) * mesh[None, :]
        if not np.allclose(scaled, np.rint(scaled), atol=1e-8, rtol=0):
            return f'{name} k coordinates have a shifted or off-grid origin'
    full_indices = calculator._get_kpq_BZ_index(k_fbz)
    if not np.array_equal(full_indices, np.arange(nfull)):
        return 'FBZ integer indexing differs'
    ibz_indices = calculator._get_kpq_BZ_index(k_ibz)
    if (np.any(ibz_indices < 0) or np.any(ibz_indices >= nfull) or
            not np.array_equal(mapped[ibz_indices], np.arange(len(k_ibz)))):
        return 'IBZ representatives do not match energy table rows'
    qscaled = np.mod(q_frac, 1.0) * qmesh[None, :]
    if not np.allclose(qscaled, np.rint(qscaled), atol=1e-8, rtol=0):
        return 'q coordinates have a shifted or off-grid origin'
    return None


def _inside_window(eigs, threshold, is_metal, is_hole, margin=0.0):
    if is_metal:
        return ((eigs >= threshold[0] - margin) &
                (eigs <= threshold[1] + margin))
    if is_hole:
        return eigs >= threshold - margin
    return eigs <= threshold + margin


def _candidate_indices(calculator, eig_k, eig_kpq, freq, initial_mask,
                       threshold, is_metal):
    """Conservative table prefilter; exact match is rebuilt after the solve."""
    # The MoS2 270x270 geometry spot check found up to 2.107e-6 Ha between
    # a direct solve and its symmetry-mapped IBZ energy.  The wider margin
    # only admits extra candidates; the direct solve rebuilds exact masks
    # and match tables before any physical contribution is accumulated.
    margin = max(1e-4, abs(calculator.e_thr) * 1e-4)
    final_mask = _inside_window(eig_kpq, threshold, is_metal,
                                calculator.is_hole, margin)
    active = initial_mask.any(axis=1) & final_mask.any(axis=1)
    if not np.any(active):
        return np.empty(0, dtype=int)
    # One frequency row per pair in mesh order, or one common q per batch.
    freq = np.atleast_2d(freq)[:, None, None, :]
    valid_freq = freq >= calculator.phonon_frequency_cutoff
    if not np.any(valid_freq):
        return np.empty(0, dtype=int)
    diff = np.abs(np.abs(eig_k[:, :, None] - eig_kpq[:, None, :])[:, :, :, None]
                  - freq)
    matched = np.any((diff < calculator.e_thr + margin) &
                     valid_freq, axis=(1, 2, 3))
    return np.flatnonzero(active & matched)


def _collect_useful_k_wave_table(k_grid_all, eigen_local, wave_local,
                                 comm, chunk_bytes=_MPI_BUDGET):
    """Collect the selected initial-k table once before q-block processing."""
    local = np.ascontiguousarray(wave_local)
    if local.ndim != 3:
        raise ValueError('Sparse mobility wave table must be rank-3.')
    counts = [len(chunk) for chunk in k_grid_all]
    if comm is None:
        if len(k_grid_all) != 1 or eigen_local.shape[1] != counts[0]:
            raise ValueError('Initial-k data do not match the serial k split.')
        return (np.ascontiguousarray(k_grid_all[0]),
                np.ascontiguousarray(eigen_local.T), local.copy())
    rank = comm.Get_rank()
    if eigen_local.shape[1] != counts[rank]:
        raise ValueError('Initial-k eigenvalues do not match the local k split.')
    nbands = int(eigen_local.shape[0])
    nrows = int(sum(counts))
    starts = np.insert(np.cumsum(counts[:-1], dtype=np.int64), 0, 0)
    k_global = np.concatenate(k_grid_all, axis=0) if nrows else np.empty((0, 3))
    eig_global = np.empty((nrows, nbands), dtype=eigen_local.dtype)
    wave_global = np.empty((nrows,) + local.shape[1:], dtype=local.dtype)
    for owner, offset, wave_chunk in iter_bcast_array_by_rank_chunks(
            local, comm, chunk_bytes=chunk_bytes):
        count = len(wave_chunk)
        if rank == owner:
            eig_chunk = np.ascontiguousarray(
                eigen_local[:, offset:offset + count].T)
        else:
            eig_chunk = np.empty((count, nbands), dtype=eigen_local.dtype)
        comm.Bcast(eig_chunk, root=owner)
        start = int(starts[owner] + offset)
        wave_global[start:start + count] = wave_chunk
        eig_global[start:start + count] = eig_chunk
    return np.ascontiguousarray(k_global), eig_global, wave_global


def scattering_rate_sparse_none_batched(calculator, k_grid, q_grid,
                                        band_indice, band_edge_energy,
                                        mob_level='erta', is_metal=False,
                                        is_rmp=False):
    """Calculate sparse mobility rates with bounded q/k tiles.

    Local q ownership, weights and global indices are fixed before entry.
    The shared sweep computes phases as needed. The original q loop keeps
    its bounded phase table for unsupported meshes and long-range terms.
    """
    nbands = len(band_indice)
    nks = len(k_grid)
    nbranches = calculator._get_nbranches()
    mode_resolved = bool(calculator.mode_resolved)
    is_ibte = mob_level == 'ibte'
    use_lr_batch = (
        calculator.cal_mode in CONDUCTIVITY_MODES
        and not is_metal
        and calculator.spinor_mode == 'none'
        and getattr(calculator, 'magnetic_type', None) == 'none'
        and not calculator.soc_switch
        and calculator.read_sparse_grad_mat
        and getattr(calculator, 'LRC_taylor_order', None) == 0)
    rate_all = np.full((nbands, nks), np.inf)
    rate_resolved = (np.full((nbands, nks, nbranches), np.inf)
                     if mode_resolved else None)
    (threshold, k_grid_all, eigen, wave_local, vnks, q_local, weight_local,
     freq_grid, phon_vecs, apply_correction) = calculator._transport_prepare(
         k_grid, q_grid, band_indice, band_edge_energy, is_metal)
    q_indices = getattr(calculator, '_mobility_q_global_indices',
                        np.arange(len(q_local)))
    table = getattr(calculator, '_mobility_kpq_energy_ibz', None)
    grid2ir = getattr(calculator, '_mobility_grid2ir_idx', None)
    if table is not None and (table.ndim != 2 or table.shape[1] != nbands or
                              grid2ir is None):
        raise RuntimeError('Sparse mobility k+q lookup has inconsistent shape.')

    with section("MPI", "collect_initial_states"):
        k_global, eig_global, wave_global = _collect_useful_k_wave_table(
            k_grid_all, eigen, wave_local, calculator.comm,
            chunk_bytes=_MPI_BUDGET)
    if len(k_global) != nks or len(eig_global) != nks:
        raise RuntimeError('Collected useful-k table has an inconsistent size.')
    batch_size = get_k_batch_size(calculator)
    initial_mask = np.asarray(
        _inside_window(eig_global, threshold, is_metal,
                       calculator.is_hole), dtype=bool)
    for global_k in range(nks):
        rate_all[initial_mask[global_k], global_k] = 0.0
        if mode_resolved:
            rate_resolved[initial_mask[global_k], global_k, :] = 0.0
    phase_k_all = np.ascontiguousarray(np.exp(
        QTcts.JTWOPI *
        (k_global @ calculator.nbr_shift_of_cell_sc.T)))
    mass = np.ascontiguousarray(calculator.atomic_mass, dtype=np.float64)
    channels = []
    nq = len(q_local)
    logger = (time_logger(nq, 'scattering_rate_cal_epc_sparse')
              if calculator.rank == 0 and nq else None)
    cache = prepare_sparse_grad_cache(calculator.grad_mat)
    projector = SparseProjector(calculator, calculator.grad_mat, cache=cache)

    def accumulate(iq, ids, eig_kpq, wave_kpq, freq, phvec, phase_q, bose_q):
        """Rebuild physical masks from solved energies on both execution paths."""
        q = q_local[iq]
        mask_kpq = _inside_window(eig_kpq, threshold, is_metal,
                                  calculator.is_hole)
        matches = np.ascontiguousarray(np.stack([
            calculator._get_match_table(
                eig_global[index], eig_kpq[row], freq)
            for row, index in enumerate(ids)]))
        exact = mask_kpq.any(axis=1) & matches.any(axis=(1, 2, 3))
        if not np.any(exact):
            return
        selected = ids[exact]
        eig_kpq = np.ascontiguousarray(eig_kpq[exact])
        wave_kpq = np.ascontiguousarray(wave_kpq[exact])
        mask_kpq = np.ascontiguousarray(mask_kpq[exact])
        matches = np.ascontiguousarray(matches[exact])
        eig_in = np.ascontiguousarray(eig_global[selected])
        wave_in = np.ascontiguousarray(wave_global[selected])
        mask_in = np.ascontiguousarray(initial_mask[selected])
        phase_in = np.ascontiguousarray(phase_k_all[selected])
        phase_out = np.ascontiguousarray(
            phase_in * phase_q[None, :])
        corr = np.zeros(
            (len(selected), nbands, nbands, nbranches),
            dtype=np.complex128)
        if apply_correction[iq]:
            if use_lr_batch:
                corr = calculator._get_LR_correction_kq_batch(
                    q, freq, phvec, matches, mask_in,
                    k_global[selected], wave_in, wave_kpq)
            else:
                for row, index in enumerate(selected):
                    corr[row] = calculator._get_LR_correction_kq(
                        q, freq, phvec, matches[row], mask_in[row],
                        k_global[index], wave_in[row], wave_kpq[row],
                        return_tmp1=False)
        corr = np.ascontiguousarray(corr, dtype=np.complex128)
        rate_batch = np.zeros((len(selected), nbands), dtype=np.float64)
        resolved_batch = (
            np.zeros((len(selected), nbands, nbranches), dtype=np.float64)
            if mode_resolved else None)
        trans_batch = (
            np.zeros((len(selected), nbands, nbands), dtype=np.float64)
            if is_ibte else None)
        # Use global k indices after both filters. Row numbers within
        # this q-dependent batch do not identify the initial states.
        projected = projector.args(
            selected, phase_in, phase_out, wave_in, wave_kpq,
            freq, phvec, initial=mask_in, final=mask_kpq, matches=matches)
        scattering_rate_cal_EPC_helper_sparse_batch(
            freq, mass, phvec, phase_in, phase_out, cache,
            wave_in, wave_kpq, mask_in, mask_kpq, matches,
            eig_in, eig_kpq,
            bose_q,
            np.ascontiguousarray(fermi_weight(
                eig_kpq - calculator.efermi,
                calculator.temperature)),
            corr, rate_batch, resolved_batch, trans_batch,
            np.ascontiguousarray(fermi_weight(
                eig_in - calculator.efermi,
                calculator.temperature)),
            calculator.inv_smearq, float(weight_local[iq]),
            int(is_rmp), int(is_ibte), *projected)
        del projected
        if is_ibte:
            bz_indices = calculator._get_kpq_BZ_index(k_global[selected] + q)
        for row, index in enumerate(selected):
            ik = int(index)
            rate_all[:, ik] += rate_batch[row]
            if mode_resolved:
                rate_resolved[:, ik, :] += resolved_batch[row]
            if is_ibte:
                fbz = int(bz_indices[row])
                ibz = int(calculator.ir_indices[fbz])
                for ib in np.flatnonzero(mask_in[row]):
                    for jb in np.flatnonzero(mask_kpq[row]):
                        channels.append((
                            ik, int(q_indices[iq]), ibz, fbz,
                            int(ib), int(jb),
                            float(trans_batch[row, ib, jb])))

    def accept(energy, margin):
        return _inside_window(energy, threshold, is_metal, calculator.is_hole,
                              margin).any(axis=1)

    def filter_pairs(ids, iqs):
        # The IBZ table is only a conservative pair-specific prefilter.
        # It does not replace final energies in the scattering kernel.
        keep = np.zeros(len(ids), dtype=bool)
        for start in range(0, len(ids), batch_size):
            sl = slice(start, start + batch_size)
            i, j = ids[sl], iqs[sl]
            bz = calculator._get_kpq_BZ_index(k_global[i] + q_local[j])
            selected = _candidate_indices(
                calculator, eig_global[i], table[grid2ir[bz]], freq_grid[j],
                initial_mask[i], threshold, is_metal)
            keep[start + selected] = True
        return keep

    def mesh_batch(iq, ids, energy, waves):
        q = q_local[iq]
        freq = np.ascontiguousarray(freq_grid[iq], dtype=float)
        if not np.any(freq >= calculator.phonon_frequency_cutoff):
            return
        atomic = np.exp(QTcts.JTWOPI * (calculator.graph_data.pos @ q))
        phvec = np.ascontiguousarray(atomic[None, :, None] * phon_vecs[iq])
        phase_q = np.exp(QTcts.JTWOPI * (calculator.nbr_shift_of_cell_sc @ q))
        bose_q = np.ascontiguousarray(bose_weight(freq, calculator.temperature))
        accumulate(iq, ids, energy, waves, freq, phvec, phase_q, bose_q)

    def legacy_sweep():
        qblocks = (nq + _Q_PHASE_BLOCK_SIZE - 1) // _Q_PHASE_BLOCK_SIZE
        for qblock in range(qblocks):
            qstart = qblock * _Q_PHASE_BLOCK_SIZE
            qstop = min(qstart + _Q_PHASE_BLOCK_SIZE, nq)
            qblock_points = np.ascontiguousarray(q_local[qstart:qstop])
            q_phases = np.ascontiguousarray(np.exp(
                QTcts.JTWOPI *
                (calculator.nbr_shift_of_cell_sc @ qblock_points.T)).T)
            atomic_phases = np.ascontiguousarray(np.exp(
                QTcts.JTWOPI *
                (calculator.graph_data.pos @ qblock_points.T)).T)
            # Complete every k batch for one q before advancing progress.
            for iq_block, q in enumerate(qblock_points):
                iq = qstart + iq_block
                freq = np.ascontiguousarray(freq_grid[iq], dtype=np.float64)
                if not np.any(freq >= calculator.phonon_frequency_cutoff):
                    if logger is not None:
                        logger.step(iq + 1)
                    continue
                phvec = np.ascontiguousarray(
                    atomic_phases[iq_block][None, :, None] * phon_vecs[iq])
                bose_q = np.ascontiguousarray(bose_weight(
                    freq, calculator.temperature))
                for start in range(0, nks, batch_size):
                    stop = min(start + batch_size, nks)
                    mask_k = initial_mask[start:stop]
                    active = np.flatnonzero(mask_k.any(axis=1))
                    if not active.size:
                        continue
                    ik_active = start + active
                    k_active = np.ascontiguousarray(k_global[ik_active])
                    eig_active = np.ascontiguousarray(eig_global[ik_active])
                    mask_active = np.ascontiguousarray(mask_k[active])
                    kpq = np.ascontiguousarray(k_active + q)
                    if table is not None:
                        bz_indices = calculator._get_kpq_BZ_index(kpq)
                        eig_prefilter = np.ascontiguousarray(
                            table[grid2ir[bz_indices]])
                        selected = _candidate_indices(
                            calculator, eig_active, eig_prefilter, freq,
                            mask_active, threshold, is_metal)
                    else:
                        lower, upper = (threshold if is_metal else
                                        (threshold, np.inf) if calculator.is_hole else (-np.inf, threshold))
                        selected = window_candidates(calculator, kpq, band_indice, lower, upper)
                    if not selected.size:
                        continue
                    eig_raw, wave_raw = electron_states(calculator, kpq[selected], band_indice)
                    eig_kpq = np.ascontiguousarray(eig_raw.T)
                    wave_kpq = np.ascontiguousarray(wave_raw)
                    accumulate(iq, ik_active[selected], eig_kpq, wave_kpq,
                               freq, phvec, q_phases[iq_block], bose_q)
                if logger is not None:
                    logger.step(iq + 1)

    try:
        stats = None
        if (mesh_enabled(calculator) and not is_rmp
                and not calculator.apply_correction and not calculator.quadrupole_correction
                and np.array_equal(band_indice, calculator.bands_indices)):
            policy = StateSelection(accept, pair_filter=filter_pairs if table is not None else None)
            stats = run_mesh(calculator, k_global, q_local, policy, mesh_batch,
                             projector=projector, costs=initial_mask.sum(axis=1))
        if stats is None:
            legacy_sweep()
    finally:
        del projector, cache

    rate_all *= QTcts.TWOPI
    with section("MPI", "reduce_rates"):
        allreduce_array_in_place_chunks(rate_all, calculator.comm)
        if mode_resolved:
            allreduce_array_in_place_chunks(rate_resolved, calculator.comm)
        if calculator.comm is not None:
            calculator.comm.Barrier()
    if calculator.rank == 0 and mode_resolved:
        with section("IO", "write_resolved_rates"):
            np.save('rate_mode_resolved.npy', rate_resolved)
    rate_all[np.abs(rate_all) < QTcts.TENPM160] = np.inf
    if is_ibte:
        channels.sort(key=lambda item: (item[0], item[1], item[4], item[5]))
        records = [(ik, ibz, fbz, ib, jb, probability)
                   for ik, _, ibz, fbz, ib, jb, probability in channels]
        return rate_all, eigen, vnks, np.array(records, dtype=_CHANNEL_DTYPE)
    return rate_all, eigen, vnks

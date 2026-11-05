"""Selected-state qnu output, using independent serial HDF5 files per rank."""

from pathlib import Path
import json
from numbers import Real

import h5py
import numpy as np

from qtrans.core.constants import QTcts
from qtrans.core.errors import InputParameterError


def qnu_output_path(calculator):
    return Path(calculator.outdir) / 'self_energy' / 'electron_self_energy_qnu'


def validate_selection(parameters):
    """Validate user syntax before loading any physics input files."""
    for key in ('SE_mode_k_indices', 'SE_mode_bands'):
        values = parameters.get(key)
        if (not isinstance(values, (list, tuple, np.ndarray)) or
                np.ndim(values) != 1 or len(values) == 0 or
                any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                    or v <= 0 or v > np.iinfo(np.int64).max for v in values) or
                len(set(values)) != len(values)):
            raise InputParameterError(5307, 'self-energy', key,
                                      'Provide a nonempty list of distinct positive integers.')
    values = parameters.get('SE_mode_energies_eV')
    if values is not None:
        if (not isinstance(values, (list, tuple, np.ndarray)) or np.ndim(values) != 1 or
                len(values) == 0 or any(isinstance(v, (bool, np.bool_)) or
                not isinstance(v, Real) or
                not np.isfinite(v) for v in values)):
            raise InputParameterError(5307, 'self-energy', 'SE_mode_energies_eV',
                                      'Provide finite energy values in eV or null.')


class QnuWriter:
    """Keep one selected-k/all-band single-q buffer and a bounded write tile."""

    def __init__(self, calculator, kpoints, qpoints, q_indices, weights, frequencies,
                 energies, bare, initial_mask, chunk_bytes=64 * 1024**2):
        self.calculator = calculator
        self.file = None
        parameters = {key: getattr(calculator, key, None) for key in
                      ('SE_mode_k_indices', 'SE_mode_bands', 'SE_mode_energies_eV')}
        validate_selection(parameters)
        self.k_indices = np.asarray(parameters['SE_mode_k_indices'], dtype=np.int64) - 1
        if np.any(self.k_indices >= len(kpoints)):
            raise ValueError('SE_mode_k_indices exceeds the electronic path length.')
        bands = np.asarray(calculator.bands_indices) + 1
        selected_bands = parameters['SE_mode_bands']
        if not np.isin(selected_bands, bands).all():
            raise ValueError('SE_mode_bands must be contained in transport.bands_indices.')
        band_positions = np.array([np.flatnonzero(bands == b)[0] for b in selected_bands])
        energy_eV = energies * QTcts.HARTREEtoEV
        requested = parameters['SE_mode_energies_eV']
        if requested is None:
            self.energy_indices = np.arange(len(energies), dtype=np.int64)
        else:
            matches = np.abs(np.asarray(requested)[:, None] - energy_eV) <= 1e-9
            if not np.all(matches.sum(axis=1) == 1):
                raise ValueError('SE_mode_energies_eV must uniquely match SE_erange within 1e-9 eV.')
            self.energy_indices = np.argmax(matches, axis=1).astype(np.int64)
            if len(np.unique(self.energy_indices)) != len(self.energy_indices):
                raise ValueError('SE_mode_energies_eV selects duplicate energy grid points.')
        self.state_k = np.repeat(self.k_indices, len(band_positions))
        self.state_band = np.tile(band_positions, len(self.k_indices))
        self.buffer_k = np.repeat(np.arange(len(self.k_indices)), len(band_positions))
        self.q_indices = np.asarray(q_indices, dtype=np.int64)
        self.nq = len(q_indices)
        self.nbranch = frequencies.shape[1]
        self.buffer = np.zeros((len(self.k_indices), len(bands), self.nbranch,
                                len(self.energy_indices)), dtype=np.complex128)
        k_lookup = np.full(len(kpoints), -1, dtype=np.int64)
        k_lookup[self.k_indices] = np.arange(len(self.k_indices))
        energy_lookup = np.full(len(energies), -1, dtype=np.int64)
        energy_lookup[self.energy_indices] = np.arange(len(self.energy_indices))
        self.descriptor = (k_lookup, energy_lookup, self.buffer)
        shape = (len(self.state_k), self.nbranch, len(self.energy_indices))
        self.branch_sum = np.zeros(shape, dtype=np.complex128)
        record_bytes = int(np.prod(shape)) * 16
        self.chunk_q = max(1, min(self.nq or 1, 256, chunk_bytes // max(record_bytes, 1)))
        self.tile = np.empty((shape[0], self.chunk_q, shape[1], shape[2]), dtype=np.complex128)
        self.count_tile = np.empty((shape[0], self.chunk_q, shape[1]), dtype=np.int64)
        self.pending = 0
        self.written = 0
        self.bare = bare[self.k_indices]
        self.static = {
            'state_k_indices_0based': self.state_k,
            'state_bands_1based': bands[self.state_band],
            'state_kpoints_frac': kpoints[self.state_k],
            'bare_energies_eV': bare[self.state_k, self.state_band] * QTcts.HARTREEtoEV,
            'energies_eV': energy_eV[self.energy_indices],
            'energy_indices_in_full_grid_0based': self.energy_indices,
            'full_energies_eV': energy_eV,
            'branches_1based': np.arange(1, self.nbranch + 1),
            'q_indices_global_0based': self.q_indices,
            'qpoints_frac': qpoints[self.q_indices],
            'q_weights': weights,
            'phonon_energies_eV': frequencies * QTcts.HARTREEtoEV,
            'phonon_included_mask': frequencies >= calculator.phonon_frequency_cutoff,
            'initial_state_mask_pre_sym': initial_mask[self.state_k, self.state_band],
            'symmetry_k_indices_0based': self.k_indices,
            'symmetry_bands_1based': bands,
            'symmetry_bare_energies_eV': self.bare * QTcts.HARTREEtoEV,
            'symmetry_initial_state_mask_pre_sym': initial_mask[self.k_indices],
            'reciprocal_lattice_without_2pi_Bohr_inverse': calculator.graph_data.rec_latt,
        }

    def open(self):
        if self.nq == 0:
            return
        path = qnu_output_path(self.calculator) / f'rank_{self.calculator.rank:06d}.h5'
        self.file = h5py.File(path, 'x')
        self.file.attrs['complete'] = False
        for name, value in self.static.items():
            self.file.create_dataset(name, data=value)
        self.file.create_dataset('sigma_qnu_weighted_eV',
                                 shape=(len(self.state_k), self.nq, self.nbranch,
                                        len(self.energy_indices)), dtype=np.complex128,
                                 chunks=(1, self.chunk_q, self.nbranch, len(self.energy_indices)))
        self.file.create_dataset('final_state_channel_count_pre_sym',
                                 shape=(len(self.state_k), self.nq, self.nbranch), dtype=np.int64)

    def append(self, iq, match_table, initial_mask):
        if iq != self.written + self.pending:
            raise RuntimeError('Local qnu records must follow the owned q order.')
        # Preserve the original (possibly overlapping) electronic averaging sets.
        for branch in range(self.nbranch):
            self.buffer[:, :, branch, :] = self.calculator._self_energy_symmetrize(
                self.bare, self.buffer[:, :, branch, :])
        selected = self.buffer[self.buffer_k, self.state_band]
        self.branch_sum += selected
        self.tile[:, self.pending] = selected * QTcts.HARTREEtoEV
        counts = match_table[self.state_k].sum(axis=1)
        counts *= initial_mask[self.state_k, self.state_band, None]
        self.count_tile[:, self.pending] = counts
        self.pending += 1
        if self.pending == self.chunk_q:
            self.flush()

    def flush(self):
        if self.pending:
            self.file['sigma_qnu_weighted_eV'][:, self.written:self.written + self.pending] = self.tile[:, :self.pending]
            self.file['final_state_channel_count_pre_sym'][:, self.written:self.written + self.pending] = self.count_tile[:, :self.pending]
            self.written += self.pending
            self.pending = 0

    def close(self, success=False):
        if self.file is not None:
            try:
                if success:
                    self.flush()
                    if self.written != self.nq:
                        raise RuntimeError('Incomplete local qnu coverage.')
                    self.file.attrs['complete'] = True
            finally:
                self.file.close()
                self.file = None


def verify_qnu_sums(writer, modes, total):
    """Check independent accumulators in eV, after MPI and electronic averaging."""
    selected_modes = modes[writer.state_k, writer.state_band][..., writer.energy_indices]
    selected_total = total[writer.state_k, writer.state_band][..., writer.energy_indices]
    errors = {}
    for name, actual, reference in (
            ('branch', writer.branch_sum, selected_modes),
            ('total', writer.branch_sum.sum(axis=1), selected_total)):
        actual = actual * QTcts.HARTREEtoEV
        reference = reference * QTcts.HARTREEtoEV
        result = {}
        for part in ('real', 'imag'):
            a, b = getattr(actual, part), getattr(reference, part)
            delta = np.abs(a - b)
            if (not np.isfinite(a).all() or not np.isfinite(b).all() or
                    np.any(delta > 1e-10 + 1e-8 * np.abs(b))):
                raise RuntimeError(f'qnu {name} {part} sum differs from the independent accumulator.')
            result['max_abs_' + part] = float(np.max(delta, initial=0))
            result['max_relative_' + part] = float(np.max(
                delta / np.maximum(np.abs(b), 1e-12), initial=0))
        errors[name] = result
    errors.update(atol_eV=1e-10, rtol=1e-8, relative_scale_floor_eV=1e-12)
    return errors


def write_manifest(calculator, payload):
    """Root publishes completion only after all shards and the old NPZ succeed."""
    from .self_energy_modes import _json_text

    context = calculator._electron_self_energy_qnu
    path = qnu_output_path(calculator)
    seen = np.zeros(context['q_count'], dtype=bool)
    shards = []
    for rank, count in enumerate(context['rank_q_counts']):
        if count == 0:
            continue
        name = f'rank_{rank:06d}.h5'
        with h5py.File(path / name, 'r') as stream:
            ids = stream['q_indices_global_0based'][:]
            if (not stream.attrs['complete'] or len(ids) != count or
                    np.any(ids < 0) or np.any(ids >= len(seen)) or
                    len(np.unique(ids)) != len(ids) or seen[ids].any()):
                raise RuntimeError('Invalid or duplicate global q coverage.')
            seen[ids] = True
        shards.append({'rank': rank, 'file': name, 'q_count': count})
    if not seen.all():
        raise RuntimeError('Missing global q indices.')
    metadata = json.loads(str(payload['metadata_json']))
    metadata.update(schema_version=1, complete=True, q_coverage='full',
                    sigma_qnu_axes=['state', 'q', 'phonon_branch', 'energy'],
                    q_weight_applied=True,
                    zero_reference='subtract_Re_s_at_E_zero_per_qnu',
                    electronic_symmetrization='post', summed_axes=['final_electron_band'],
                    coordinate_convention='row_fractional_vectors @ reciprocal_lattice; no_2pi',
                    channel_count_convention='pre_sym; zero for excluded initial states',
                    reference_npz='../electron_self_energy_modes.npz', shards=shards,
                    rank_q_counts=context['rank_q_counts'],
                    qnu_sum_errors_eV=context['errors'],
                    selection=context['selection'],
                    original_configuration=getattr(calculator, '_self_energy_modes_input', None))
    metadata.update(q_weight_sum_full=metadata['q_weight_sum'],
                    q_grid_kind='full_BZ', q_generation='Monkhorst_Pack',
                    retarded_imaginary_sign='nonpositive',
                    electronic_average_algorithm='original_self_energy_symmetrize_in_band_order')
    # Store the same conventions in each shard as a JSON string dataset.
    for shard in shards:
        with h5py.File(path / shard['file'], 'r+') as stream:
            stream.create_dataset('metadata_json', data=_json_text(metadata),
                                  dtype=h5py.string_dtype('utf-8'))
            k, band, energy = context['state_k'], context['state_band'], context['energy_indices']
            stream.create_dataset('sigma_branch_reference_eV',
                                  data=payload['sigma_mode_eV'][k, band][..., energy])
            stream.create_dataset('sigma_total_reference_eV',
                                  data=payload['sigma_total_eV'][k, band][..., energy])
    with (path / 'manifest.json').open('x', encoding='utf-8') as stream:
        stream.write(_json_text(metadata) + '\n')

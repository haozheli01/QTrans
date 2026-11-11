"""Run small native and Python regressions; retain logs and data in a new folder.

Set MODE_TEST_NATIVE_LIB to the build-lib directory containing qtrans/_native*.
Optional MODE_TEST_BASELINE_FILE selects the NPZ from a baseline-only run.
"""

import copy
from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import h5py

from self_energy_modes_support import (
    ROOT, Fixture, _native, np, QTcts, arguments, assert_close, batch,
    error_metrics, expected, identity, new_output, reference, sample, save_json,
    valid_configuration, verify_qnu_output,
)
from qtrans.calculator.config import _ConfigMixin
from qtrans.calculator.spectra import spectrum, self_energy_qnu
from qtrans.calculator.spectra.self_energy_modes import (
    check_mode_output, validate_mode_configuration, write_mode_output,
)
from qtrans.calculator.spectra.self_energy_qnu import QnuWriter
from qtrans.config import load_configuration
from qtrans.core.errors import InputParameterError


RESULTS = new_output('serial_')
METRICS = {}


class NativeModesTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Fixture(new_output('native_'))

    def test_independent_formula_and_total(self):
        modes, total, stats = batch(self.fixture)
        target = expected(self.fixture)
        assert_close(modes, target)
        assert_close(modes.sum(axis=2), total)
        _, old_api_total, _ = batch(self.fixture, resolved=False)
        np.testing.assert_array_equal(old_api_total, total)
        self.assertEqual(stats[0]['omega_tile'], 64)
        self.assertEqual(stats[0]['threads'], min(int(os.environ.get('OMP_NUM_THREADS', '1')), 4))
        METRICS.update(formula=error_metrics(modes, target),
                       mode_sum=error_metrics(modes.sum(axis=2), total),
                       switch=error_metrics(total, old_api_total), native_statistics=stats)
        if os.environ.get('MODE_TEST_BASELINE_FILE'):
            with np.load(os.environ['MODE_TEST_BASELINE_FILE'], allow_pickle=False) as data:
                assert_close(total, data['total'])
                METRICS['baseline'] = error_metrics(total, data['total'])

    def test_retarded_sign_zero_reference_and_cutoff(self):
        modes, _, _ = batch(self.fixture)
        self.assertLessEqual(modes.imag.max(), 1e-13)
        self.assertLess(np.abs(modes[..., 32].real).max(), 1e-12)
        np.testing.assert_array_equal(modes[:, :, 0], 0)
        self.assertGreater(np.abs(modes.imag).max(), 0.)

    def test_scalar_matches_independent_formula(self):
        cache_context = _native.prepare_grad_mat(self.fixture.grad_mat)
        try:
            for iq in range(2):
                data = sample(self.fixture, iq)
                target = reference(self.fixture, data)
                for ik in range(4):
                    output = np.zeros((3, 6, 65), dtype=np.complex128)
                    _native.electron_self_energy_cal_EPC_helper_sparse(
                        data['freq'], data['mass'], data['phon'], data['phase_k'][ik].copy(),
                        data['phase_kpq'][ik].copy(), self.fixture.grad_mat,
                        data['wave'][ik].copy(), data['final_wave'][ik].copy(),
                        data['inside'][ik].copy(), np.repeat(data['match'][ik][None], 3, axis=0),
                        data['final'][ik].copy(), data['bose'], data['fermi'][ik].copy(),
                        np.zeros((3, 3, 6), dtype=np.complex128), output,
                        data['energy'], data['weight'], data['eta'])
                    assert_close(output, target[ik])
        finally:
            _native.free_grad_mat_context(cache_context)

    def test_accumulates_into_output_and_accepts_none(self):
        data = sample(self.fixture, 0)
        cache = _native.prepare_sparse_grad_cache(self.fixture.grad_mat)
        total = np.zeros((4, 3, 65), dtype=np.complex128)
        modes = np.zeros((4, 3, 6, 65), dtype=np.complex128)
        args = arguments(self.fixture, data, cache, total)
        for _ in range(2):
            _native.electron_self_energy_cal_EPC_helper_sparse_batch(*args, modes)
        assert_close(modes, 2 * reference(self.fixture, data))
        saved = total.copy()
        total.fill(0)
        _native.electron_self_energy_cal_EPC_helper_sparse_batch(*args, None)
        assert_close(2 * total, saved)

    def test_rejects_invalid_mode_buffers(self):
        data = sample(self.fixture, 0)
        total = np.zeros((4, 3, 65), dtype=np.complex128)
        args = arguments(self.fixture, data, _native.prepare_sparse_grad_cache(self.fixture.grad_mat), total)
        readonly = np.zeros((4, 3, 6, 65), dtype=np.complex128)
        readonly.flags.writeable = False
        cases = [np.zeros((4, 3, 6, 65)), np.zeros((4, 3, 65), dtype=complex),
                 np.zeros((4, 3, 5, 65), dtype=complex),
                 np.zeros((4, 3, 6, 130), dtype=complex)[..., ::2], readonly,
                 np.zeros((4, 3, 6, 65), dtype=complex, order='F'),
                 np.zeros((4, 3, 6, 65), dtype=np.dtype(np.complex128).newbyteorder('S'))]
        for buffer in cases:
            with self.subTest(shape=buffer.shape, strides=buffer.strides):
                with self.assertRaises((ValueError, TypeError)):
                    _native.electron_self_energy_cal_EPC_helper_sparse_batch(*args, buffer)
        np.testing.assert_array_equal(total, 0)

    def test_rejects_output_alias(self):
        data = sample(self.fixture, 0)
        modes = np.zeros((4, 3, 6, 65), dtype=np.complex128)
        total = modes.reshape(-1)[:4 * 3 * 65].reshape(4, 3, 65)
        args = arguments(self.fixture, data, _native.prepare_sparse_grad_cache(self.fixture.grad_mat), total)
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            _native.electron_self_energy_cal_EPC_helper_sparse_batch(*args, modes)

    def test_empty_k_and_all_filtered(self):
        for nk in (0, 4):
            data = sample(self.fixture, 0, nk=nk)
            data['inside'].fill(False)
            total = np.zeros((nk, 3, 65), dtype=np.complex128)
            modes = np.zeros((nk, 3, 6, 65), dtype=np.complex128)
            args = arguments(self.fixture, data, _native.prepare_sparse_grad_cache(self.fixture.grad_mat), total)
            _native.electron_self_energy_cal_EPC_helper_sparse_batch(*args, modes)
            np.testing.assert_array_equal(total, 0)
            np.testing.assert_array_equal(modes, 0)

    def test_qnu_selection_preserves_full_energy_filter_and_accumulators(self):
        cache = _native.prepare_sparse_grad_cache(self.fixture.grad_mat)
        total = np.zeros((4, 3, 65), dtype=complex)
        modes = np.zeros((4, 3, 6, 65), dtype=complex)
        k_lookup = np.array([1, -1, -1, 0], dtype=np.int64)
        e_lookup = np.full(65, -1, dtype=np.int64)
        e_lookup[[64, 0, 32]] = [0, 1, 2]
        output = np.zeros((2, 3, 6, 3), dtype=complex)
        for iq in range(2):
            output.fill(0)
            data = sample(self.fixture, iq)
            args = arguments(self.fixture, data, cache, total)
            _native.electron_self_energy_cal_EPC_helper_sparse_batch(
                *args, modes, (k_lookup, e_lookup, output))
            assert_close(output, reference(self.fixture, data)[[3, 0]][..., [64, 0, 32]])
        old_modes, old_total, _ = batch(self.fixture)
        np.testing.assert_array_equal(total, old_total)
        np.testing.assert_array_equal(modes, old_modes)
        # Descriptor also works independently of the original branch output.
        output.fill(0)
        _native.electron_self_energy_cal_EPC_helper_sparse_batch(
            *args, None, (k_lookup, e_lookup, output))
        assert_close(output, reference(self.fixture, data)[[3, 0]][..., [64, 0, 32]])

    def test_qnu_rejects_invalid_descriptors_before_writing(self):
        data = sample(self.fixture, 0)
        total = np.zeros((4, 3, 65), dtype=complex)
        args = arguments(self.fixture, data, _native.prepare_sparse_grad_cache(self.fixture.grad_mat), total)
        k = np.array([0, -1, -1, -1], dtype=np.int64)
        e = np.full(65, -1, dtype=np.int64)
        e[32] = 0
        output = np.zeros((1, 3, 6, 1), dtype=complex)
        readonly = output.copy()
        readonly.flags.writeable = False
        cases = [(), (k, e), [k, e, output],
                 (k.astype(np.int32), e, output), (k.byteswap().newbyteorder(), e, output),
                 (k, e[:-1], output), (np.array([0, 0, -1, -1], dtype=np.int64), e, output),
                 (np.array([2, -1, -1, -1], dtype=np.int64), e, output),
                 (np.full(4, -1, dtype=np.int64), e, output),
                 (k, e, readonly), (k, e, output.real.copy()),
                 (k, e, output.byteswap().newbyteorder()),
                 (k, e, np.zeros((1, 3, 6, 2), dtype=complex)[..., ::2]),
                 (k, e, total.ravel()[:18].reshape(1, 3, 6, 1)),
                 (k, e, data['phon'].ravel()[:18].reshape(1, 3, 6, 1))]
        # Noncontiguous singleton slices can be contiguous; use a real stride.
        cases[-3] = (k, np.arange(65, dtype=np.int64),
                     np.zeros((1, 3, 6, 130), dtype=complex)[..., ::2])
        for descriptor in cases:
            with self.subTest(descriptor=str(descriptor)[:80]):
                with self.assertRaises((ValueError, TypeError)):
                    _native.electron_self_energy_cal_EPC_helper_sparse_batch(*args, None, descriptor)
        np.testing.assert_array_equal(total, 0)

    def test_qnu_rejects_sparse_cache_alias_before_writing(self):
        data = sample(self.fixture, 0)
        total = np.zeros((4, 3, 65), dtype=complex)
        args = arguments(self.fixture, data,
                         _native.prepare_sparse_grad_cache(self.fixture.grad_mat), total)
        # A cache owns its CSR arrays through the capsule.  The qnu buffer must
        # not be allowed to reuse that storage, even when the Python objects
        # are distinct views.
        backing = np.zeros(36, dtype=np.float64)
        indices = np.zeros(36, dtype=np.int32)
        indptr = np.array([0, 8, 16, 24, 32, 36], dtype=np.int32)
        grad = {(0, 0, 0, 0): (backing, indices, indptr)}
        cache = _native.prepare_sparse_grad_cache(grad)
        output = backing.view(np.complex128).reshape(1, 3, 6, 1)
        k = np.array([0, -1, -1, -1], dtype=np.int64)
        e = np.full(65, -1, dtype=np.int64)
        e[32] = 0
        with self.assertRaisesRegex(ValueError, 'sparse gradient'):
            _native.electron_self_energy_cal_EPC_helper_sparse_batch(
                *arguments(self.fixture, data, cache, total), None, (k, e, output))

    def test_qnu_empty_k(self):
        data = sample(self.fixture, 0, nk=0)
        total = np.zeros((0, 3, 65), dtype=complex)
        args = arguments(self.fixture, data, _native.prepare_sparse_grad_cache(self.fixture.grad_mat), total)
        _native.electron_self_energy_cal_EPC_helper_sparse_batch(
            *args, None, (np.empty(0, dtype=np.int64), np.arange(65, dtype=np.int64),
                          np.zeros((0, 3, 6, 65), dtype=complex)))


class ConfigurationTests(unittest.TestCase):
    def test_supported_configuration_and_default_off(self):
        self.assertTrue(validate_mode_configuration(valid_configuration()))
        self.assertFalse(validate_mode_configuration({}))

    def test_rejects_unsupported_combinations_before_loading(self):
        cases = [('basic', 'cal_mode', 'phonon'), ('basic', 'cal_mode', 'dos'),
                 ('dispersion', 'disp_renormalize', False), ('dispersion', 'band_grid_mode', True),
                 ('advanced', 'read_sparse_grad_mat', False), ('advanced', 'soc_switch', True),
                 ('advanced', 'magnetic_type', 'collinear'), ('advanced', 'magnetic_type', 'nc'),
                 ('phonon', 'apply_correction', True), ('phonon', 'quadrupole_correction', True),
                 ('self-energy', 'SE_type', 'phonon')]
        for block, key, value in cases:
            config = valid_configuration()
            config[block][key] = value
            with self.subTest(block=block, key=key, value=value):
                with self.assertRaises(InputParameterError):
                    # Must fail before trying to load the missing graph input.
                    _ConfigMixin()._parse_input(config)
                config['self-energy']['SE_mode_resolved'] = False
                self.assertFalse(validate_mode_configuration(config))

    def test_strict_boolean(self):
        for value in ('True', 1, None, []):
            config = valid_configuration()
            config['self-energy']['SE_mode_resolved'] = value
            with self.assertRaises(InputParameterError):
                validate_mode_configuration(config)

    def test_required_qnu_selection_syntax(self):
        for key in ('SE_mode_k_indices', 'SE_mode_bands'):
            for value in (None, [], [0], [-1], [True], [1.0], [1, 1], '1', [[1]], [2**64]):
                config = valid_configuration()
                config['self-energy'][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(InputParameterError):
                    validate_mode_configuration(config)
        for value in ([], [0.], [0., 1.], [0., 1., .1, .2],
                      ['0', 1., .1], [float('nan'), 1., .1], [0., float('inf'), .1],
                      [0., 1., float('nan')], [0., 1., float('inf')],
                      [True, 1., .1], [[0., 1., .1]], [0., 1., 1j],
                      [0., 1., complex(1, 0)], [1., 0., .1], [0., 1., 0.],
                      [0., 1., -.1], 'None'):
            config = valid_configuration()
            config['self-energy']['SE_mode_energies_eV'] = value
            with self.subTest(value=value), self.assertRaises(InputParameterError):
                validate_mode_configuration(config)

    def test_qnu_energy_range_yaml(self):
        folder = new_output('selection_yaml_')
        for name, token, expected in [('null', 'null', None),
                                      ('range', '[-0.1, 0.1, 0.05]', [-.1, .1, .05]),
                                      ('point', '[0.0, 0.0, 0.01]', [0., 0., .01]),
                                      ('python_none', 'None', 'None')]:
            path = folder / (name + '.yaml')
            with path.open('x') as stream:
                stream.write('self-energy:\n  SE_mode_energies_eV: ' + token + '\n')
            value = load_configuration(path)['self-energy']['SE_mode_energies_eV']
            self.assertEqual(value, expected)
            config = valid_configuration()
            config['self-energy']['SE_mode_energies_eV'] = value
            with self.subTest(token=token):
                if name == 'python_none':
                    with self.assertRaises(InputParameterError):
                        validate_mode_configuration(config)
                else:
                    self.assertTrue(validate_mode_configuration(config))


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Fixture(new_output('integration_'))

    def run_calculation(self):
        return spectrum.spectrum_function_cal(self.fixture, self.fixture.kpoints, self.fixture.qpoints, True)

    def test_preparation_averaging_mask_units_and_output(self):
        bare, energies, total, spectral = self.run_calculation()
        self.assertEqual(bare.shape, (4, 3))
        payload = self.fixture._electron_self_energy_modes
        modes = payload['sigma_mode_eV'] / QTcts.HARTREEtoEV
        assert_close(modes, expected(self.fixture, symmetrize=True))
        assert_close(modes.sum(axis=2), total)
        self.assertFalse(payload['initial_state_mask'][0, 2])
        self.assertTrue(payload['initial_state_mask'][0, 1])
        self.assertGreater(np.abs(modes[0, 2]).max(), 0.)
        metadata = json.loads(str(payload['metadata_json']))
        self.assertAlmostEqual(metadata['temperature_K'], 120.)
        self.assertAlmostEqual(metadata['q_weight_sum'], 1.)
        self.assertEqual(metadata['initial_bands_1based'], [1, 3, 5])
        gamma = -total.imag
        rebuilt = np.sum(gamma / ((energies[None, None] - bare[:, :, None] - total.real)**2 + gamma**2), axis=1) / np.pi
        np.testing.assert_allclose(spectral, rebuilt)
        np.testing.assert_array_equal(payload['kpoints_frac'], self.fixture.kpoints)
        self.assertIsNone(self.fixture._grad_mat_context)
        self.assertIsNone(self.fixture._sparse_grad_cache)
        METRICS['integration'] = error_metrics(modes, expected(self.fixture, symmetrize=True))
        write_mode_output(self.fixture)
        path = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_modes.npz'
        METRICS['example_npz'] = str(path)
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['sigma_mode_eV'], payload['sigma_mode_eV'])
            np.testing.assert_array_equal(saved['branches_1based'], np.arange(1, 7))
            self.assertEqual(saved['sigma_mode_eV'].dtype, np.complex128)
        self.assertIsNone(self.fixture._electron_self_energy_modes)
        METRICS['qnu'] = verify_qnu_output(self.fixture)

    def test_qnu_sparse_energy_range_without_zero_on_grid(self):
        self.fixture.SE_erange = np.array([-.0315, .0315, .001])
        self.fixture.SE_mode_energies_eV = np.array([-.0315, .0315, .021]) * QTcts.HARTREEtoEV
        self.run_calculation()
        write_mode_output(self.fixture)
        verify_qnu_output(self.fixture)
        path = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu/by_q/rank_000000.h5'
        with h5py.File(path, 'r') as stream:
            np.testing.assert_array_equal(stream['energy_indices_in_full_grid_0based'][:],
                                          [0, 21, 42, 63])
            np.testing.assert_allclose(stream['energies_eV'][:],
                                       np.array([-.0315, -.0105, .0105, .0315]) * QTcts.HARTREEtoEV,
                                       rtol=0, atol=1e-12)
            self.assertEqual(stream['sigma_qnu_weighted_eV'].shape[-1], 4)

    def test_qnu_energy_range_single_point(self):
        self.fixture.SE_mode_k_indices = [2]
        self.fixture.SE_mode_bands = [1]
        self.fixture.SE_mode_energies_eV = [0., 0., .01]
        self.run_calculation()
        write_mode_output(self.fixture)
        verify_qnu_output(self.fixture)
        path = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu/by_q/rank_000000.h5'
        with h5py.File(path, 'r') as stream:
            np.testing.assert_array_equal(stream['energy_indices_in_full_grid_0based'][:], [32])
            np.testing.assert_allclose(stream['energies_eV'][:], [0.], rtol=0, atol=1e-12)
            self.assertEqual(stream['sigma_qnu_weighted_eV'].shape[-1], 1)

    def test_seven_energy_files_with_small_tiles_and_batches(self):
        self.fixture.SE_mode_energies_eV = np.array([-.003, .003, .001]) * QTcts.HARTREEtoEV
        self.run_calculation()
        with patch.object(self_energy_qnu, '_EXPORT_TILE_BYTES', 128), \
                patch.object(self_energy_qnu, '_ENERGY_FILES_PER_BATCH', 2):
            write_mode_output(self.fixture)
        verify_qnu_output(self.fixture)
        folder = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu'
        manifest = json.loads((folder / 'manifest.json').read_text())
        self.assertEqual(len(manifest['energy_files']), 7)
        self.assertEqual([entry['energy_index_in_full_grid_0based']
                          for entry in manifest['energy_files']], list(range(29, 36)))

    def test_close_energies_keep_unique_names_and_exact_values(self):
        # All three display as zero at six decimal places; grid IDs must distinguish them.
        self.fixture.SE_erange = np.array([-1e-10, 1e-10, 1e-10])
        self.run_calculation()
        write_mode_output(self.fixture)
        verify_qnu_output(self.fixture)
        folder = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu'
        manifest = json.loads((folder / 'manifest.json').read_text())
        names = [entry['file'] for entry in manifest['energy_files']]
        self.assertEqual(len(set(names)), 3)
        self.assertTrue(all(name.startswith('Sigma_qnu_E_0.000000eV_i') for name in names))
        self.assertLess(manifest['energy_files'][0]['energy_eV'], 0)
        self.assertGreater(manifest['energy_files'][-1]['energy_eV'], 0)

    def test_qnu_selection_bounds_and_energy_matching(self):
        for key, value in [('SE_mode_k_indices', [5]), ('SE_mode_bands', [2]),
                           ('SE_mode_energies_eV', [1., 1.1, .1]),
                           ('SE_mode_energies_eV', [-.1, .1, .1]),
                           ('SE_mode_energies_eV', [0., .001, .0005])]:
            fixture = Fixture(new_output('invalid_selection_'))
            setattr(fixture, key, value)
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                spectrum.spectrum_function_cal(fixture, fixture.kpoints, fixture.qpoints, True)
            self.assertIsNone(fixture._grad_mat_context)
            self.assertIsNone(fixture._sparse_grad_cache)

    def test_qnu_chunk_boundaries_and_zero_channels(self):
        self.fixture.qpoints = np.array([[0., 0., 0.], [1/3, 0., 0.], [2/3, 0., 0.]])
        self.fixture.q_size = np.array([3, 1, 1])
        self.fixture.weight_q = np.array([.2, .3, .5])
        self.fixture.phonon_frequency_cutoff = 1.
        def writer(*args, **kwargs):
            return QnuWriter(*args, chunk_bytes=4 * 6 * 65 * 16 * 2, **kwargs)
        with patch.object(spectrum, 'QnuWriter', side_effect=writer):
            result = self.run_calculation()
        np.testing.assert_array_equal(result[2], 0)
        write_mode_output(self.fixture)
        verify_qnu_output(self.fixture)

    def test_qnu_overlapping_electronic_averages(self):
        # The original algorithm gives {0,1}, then {1,2}, using original values.
        # Its overlapping sets must not be replaced by a transitive partition.
        bare = np.tile([0., .75e-6, 1.5e-6], (4, 1))
        data = sample(self.fixture, 0)
        writer = QnuWriter(self.fixture, self.fixture.kpoints, self.fixture.qpoints,
                           np.arange(2), self.fixture.weight_q,
                           np.ones((2, 6)) * .01, data['energy'], bare, data['inside'])
        (Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu/by_q').mkdir(parents=True)
        writer.open()
        try:
            writer.buffer[:] = np.array([2, 4, 10])[None, :, None, None]
            writer.append(0, data['match'], data['inside'])
            np.testing.assert_array_equal(writer.buffer[:, :, 0, 0], [[3, 7, 7], [3, 7, 7]])
        finally:
            writer.close()

    def test_qnu_io_failure_leaves_no_manifest_and_releases_resources(self):
        for method in ('open', 'flush'):
            self.fixture = Fixture(new_output('qnu_failure_' + method + '_'))
            with patch.object(QnuWriter, method, side_effect=OSError('injected qnu ' + method)):
                with self.assertRaisesRegex(RuntimeError, 'injected qnu ' + method):
                    self.run_calculation()
            self.assertIsNone(self.fixture._self_energy_qnu_writer)
            self.assertIsNone(self.fixture._grad_mat_context)
            self.assertIsNone(self.fixture._sparse_grad_cache)
            self.assertFalse((Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu/manifest.json').exists())

    def test_qnu_manifest_rejects_duplicate_global_indices(self):
        import h5py
        self.run_calculation()
        path = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu'
        with h5py.File(path / 'by_q/rank_000000.h5', 'r+') as stream:
            stream['q_indices_global_0based'][1] = 0
        with self.assertRaisesRegex(RuntimeError, 'duplicate global q'):
            write_mode_output(self.fixture)
        self.assertFalse((path / 'manifest.json').exists())

    def split_pending_shards(self, groups=((1,), (0,))):
        """Reshard generated fixture data in reverse q order without changing source files."""
        source = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu/by_q/rank_000000.h5'
        self.fixture.outdir = str(new_output('resharded_'))
        destination = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu/by_q'
        destination.mkdir(parents=True)
        q_fields = {'q_indices_global_0based', 'qpoints_frac', 'q_weights',
                    'phonon_energies_eV', 'phonon_included_mask'}
        state_q_fields = {'sigma_qnu_weighted_eV', 'final_state_channel_count_pre_sym'}
        with h5py.File(source, 'r') as old:
            for rank, ids in enumerate(groups):
                with h5py.File(destination / f'rank_{rank:06d}.h5', 'x') as shard:
                    shard.attrs['complete'] = True
                    for name, dataset in old.items():
                        if name in q_fields:
                            data = np.take(dataset[:], ids, axis=0)
                        elif name in state_q_fields:
                            data = np.take(dataset[:], ids, axis=1)
                        else:
                            data = dataset[()]
                        shard.create_dataset(name, data=data)
        self.fixture._electron_self_energy_qnu['rank_q_counts'] = [len(ids) for ids in groups]
        return destination

    def test_reordered_shards_restore_global_q_order(self):
        self.fixture.SE_mode_energies_eV = [0., 0., .01]
        self.run_calculation()
        self.split_pending_shards()
        write_mode_output(self.fixture)
        verify_qnu_output(self.fixture)

    def test_noncontiguous_q_scatter_with_multiple_states_and_energies(self):
        self.fixture.qpoints = np.array([[i / 5, 0., 0.] for i in range(5)])
        self.fixture.q_size = np.array([5, 1, 1])
        self.fixture.weight_q = np.array([.05, .1, .2, .25, .4])
        self.fixture.SE_mode_energies_eV = np.array([-.003, .003, .001]) * QTcts.HARTREEtoEV
        self.run_calculation()
        self.split_pending_shards(groups=((4, 0, 2), (3, 1)))
        write_mode_output(self.fixture)
        verify_qnu_output(self.fixture)

    def test_unsorted_local_q_records_restore_global_q_order(self):
        self.fixture.SE_mode_energies_eV = [0., 0., .01]
        self.run_calculation()
        path = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu/by_q/rank_000000.h5'
        with h5py.File(path, 'r+') as stream:
            for name in ('q_indices_global_0based', 'qpoints_frac', 'q_weights',
                         'phonon_energies_eV', 'phonon_included_mask'):
                stream[name][:] = stream[name][:][::-1]
            for name in ('sigma_qnu_weighted_eV', 'final_state_channel_count_pre_sym'):
                stream[name][:] = stream[name][:][:, ::-1]
        write_mode_output(self.fixture)
        verify_qnu_output(self.fixture)

    def test_cross_shard_state_mismatch_rejected(self):
        self.fixture.SE_mode_energies_eV = [0., 0., .01]
        self.run_calculation()
        path = self.split_pending_shards()
        with h5py.File(path / 'rank_000001.h5', 'r+') as stream:
            stream['state_bands_1based'][0] += 1
        with self.assertRaisesRegex(RuntimeError, 'state_bands_1based'):
            write_mode_output(self.fixture)
        self.assertFalse((path.parent / 'manifest.json').exists())

    def test_missing_or_unfinished_shards_rejected(self):
        for case in ('missing_q', 'missing_file', 'incomplete'):
            self.fixture = Fixture(new_output('invalid_shard_' + case + '_'))
            self.fixture.SE_mode_energies_eV = [0., 0., .01]
            self.run_calculation()
            folder = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu'
            context = self.fixture._electron_self_energy_qnu
            if case == 'missing_q':
                context['q_count'] += 1
            elif case == 'missing_file':
                context['q_count'] += 1
                context['rank_q_counts'].append(1)
            else:
                with h5py.File(folder / 'by_q/rank_000000.h5', 'r+') as stream:
                    stream.attrs['complete'] = False
            with self.subTest(case=case), self.assertRaises(RuntimeError):
                write_mode_output(self.fixture)
            self.assertFalse((folder / 'manifest.json').exists())

    def test_energy_outputs_detect_corrupt_sigma(self):
        self.fixture.SE_mode_energies_eV = [0., 0., .01]
        self.run_calculation()
        folder = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu'
        with h5py.File(folder / 'by_q/rank_000000.h5', 'r+') as stream:
            stream['sigma_qnu_weighted_eV'][0, 0, 1, 0] += .01
        with self.assertRaises(RuntimeError):
            write_mode_output(self.fixture)
        self.assertFalse((folder / 'manifest.json').exists())
        for path in folder.glob('Sigma_qnu_E_*.h5'):
            with h5py.File(path, 'r') as stream:
                self.assertFalse(stream.attrs['complete'])

    def test_energy_output_conflicts_preserve_existing_files(self):
        for common in (True, False):
            self.fixture = Fixture(new_output('export_conflict_'))
            self.fixture.SE_mode_energies_eV = [0., 0., .01]
            self.run_calculation()
            folder = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu'
            filename = 'Sigma_qnu_common.h5' if common else 'Sigma_qnu_E_0.000000eV_i000032.h5'
            target = folder / filename
            with target.open('xb') as stream:
                stream.write(b'existing-output-sentinel')
            with self.subTest(common=common), self.assertRaises(RuntimeError):
                write_mode_output(self.fixture)
            self.assertEqual(target.read_bytes(), b'existing-output-sentinel')
            self.assertFalse((folder / 'manifest.json').exists())

    def test_energy_write_failure_leaves_no_completion_marker(self):
        self.fixture.SE_mode_energies_eV = [0., 0., .01]
        self.run_calculation()
        folder = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_qnu'
        original = h5py.Dataset.__setitem__

        def fail_sigma(dataset, *args, **kwargs):
            if Path(dataset.file.filename).name.startswith('Sigma_qnu_E_'):
                raise OSError('injected energy write failure')
            return original(dataset, *args, **kwargs)

        with patch.object(h5py.Dataset, '__setitem__', new=fail_sigma):
            with self.assertRaisesRegex(RuntimeError, 'injected energy write failure'):
                write_mode_output(self.fixture)
        self.assertIsNone(self.fixture._electron_self_energy_modes)
        self.assertIsNone(self.fixture._electron_self_energy_qnu)
        self.assertFalse((folder / 'manifest.json').exists())
        for path in folder.glob('Sigma_qnu_E_*.h5'):
            with h5py.File(path, 'r') as stream:
                self.assertFalse(stream.attrs['complete'])

    def test_disabled_and_enabled_return_same_total_and_spectrum(self):
        enabled = self.run_calculation()
        self.fixture.SE_mode_resolved = False
        disabled = self.run_calculation()
        for before, after in zip(enabled, disabled):
            np.testing.assert_array_equal(before, after)
        self.assertIsNone(self.fixture._electron_self_energy_modes)

    def test_scalar_fallbacks_use_relative_final_energies(self):
        self.fixture.SE_mode_resolved = False
        target = expected(self.fixture, symmetrize=True).sum(axis=2)
        for spin, correction in [('nc', False), ('none', True)]:
            with self.subTest(spin=spin, correction=correction):
                self.fixture.spinor_mode = spin
                self.fixture.apply_correction = correction
                # Long-range fixture uses zero correction to isolate the EF shift.
                result = spectrum.spectrum_function_cal(
                    self.fixture, self.fixture.kpoints, self.fixture.qpoints, is_metal=False)
                assert_close(result[2], target)

    def test_uniform_scalar_weights(self):
        self.fixture.weight_q = .5
        result = self.run_calculation()
        assert_close(result[2], expected(self.fixture, symmetrize=True).sum(axis=2))

    def test_preflight_and_exclusive_write(self):
        self.run_calculation()
        payload = self.fixture._electron_self_energy_modes
        write_mode_output(self.fixture)
        path = Path(self.fixture.outdir) / 'self_energy/electron_self_energy_modes.npz'
        original = path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'already exists'):
            check_mode_output(self.fixture)
        self.fixture._electron_self_energy_modes = payload
        with self.assertRaisesRegex(RuntimeError, 'FileExistsError'):
            write_mode_output(self.fixture)
        self.assertEqual(path.read_bytes(), original)

    def test_preparation_and_kernel_errors_release_resources(self):
        for name in ('_compute_phonon_spectrum', '_elec_cal_torch'):
            with self.subTest(name=name), patch.object(self.fixture, name, side_effect=ValueError('injected local failure')):
                with self.assertRaisesRegex(RuntimeError, 'injected local failure'):
                    self.run_calculation()
        with patch.object(spectrum, 'electron_self_energy_cal_EPC_helper_sparse_batch', side_effect=ValueError('injected kernel failure')):
            with self.assertRaisesRegex(RuntimeError, 'injected kernel failure'):
                self.run_calculation()
        self.assertIsNone(self.fixture._grad_mat_context)
        self.assertIsNone(self.fixture._sparse_grad_cache)
        self.assertIsNone(self.fixture._electron_self_energy_modes)

    def test_write_error_is_reported_and_payload_released(self):
        self.run_calculation()
        with patch('qtrans.calculator.spectra.self_energy_modes.np.savez', side_effect=OSError('injected disk failure')):
            with self.assertRaisesRegex(RuntimeError, 'injected disk failure'):
                write_mode_output(self.fixture)
        self.assertIsNone(self.fixture._electron_self_energy_modes)


def main():
    if os.environ.get('MODE_TEST_BASELINE_ONLY') == '1':
        fixture = Fixture(RESULTS)
        _, total, stats = batch(fixture, resolved=False)
        assert_close(total, expected(fixture).sum(axis=2))
        with (RESULTS / 'baseline.npz').open('xb') as stream:
            np.savez(stream, total=total)
        save_json(RESULTS / 'validation.json', dict(identity(), native_statistics=stats,
                  formula=error_metrics(total, expected(fixture).sum(axis=2)), baseline=str(RESULTS / 'baseline.npz')))
        print(RESULTS)
        return
    with (RESULTS / 'unittest.log').open('x') as log, redirect_stdout(log), redirect_stderr(log):
        suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    save_json(RESULTS / 'validation.json', dict(identity(), tests_run=result.testsRun,
              successful=result.wasSuccessful(), metrics=METRICS))
    print(RESULTS)
    if not result.wasSuccessful():
        print((RESULTS / 'unittest.log').read_text()[-9000:])
        raise SystemExit(1)


if __name__ == '__main__':
    main()

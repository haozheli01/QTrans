"""MPI integration, empty partitions, bounded reduction, and failure propagation."""

from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
from unittest.mock import patch

import h5py

os.environ['MODE_TEST_MPI'] = '1'
from self_energy_modes_support import (
    Fixture, np, QTcts, assert_close, expected, identity, new_output, save_json,
    error_metrics, verify_qnu_output,
)
from mpi4py import MPI
from qtrans.calculator.spectra import spectrum
from qtrans.calculator.spectra.self_energy_modes import check_mode_output, write_mode_output
from qtrans.calculator.spectra.self_energy_qnu import QnuWriter
from qtrans.calculator.workflows.dispersion import _DispersionMixin
from qtrans.parallel.mpi import allreduce_array_in_place_chunks


COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()
RESULTS = Path(COMM.bcast(str(new_output(f'mpi_{SIZE}_')) if RANK == 0 else None, root=0))
METRICS = {}


def fixture_for(name, nk=2):
    path = Path(COMM.bcast(str(new_output(name + '_')) if RANK == 0 else None, root=0))
    return Fixture(path, comm=COMM, nk=nk)


def calculate(fixture):
    # Force multiple reductions with tiny, non-dividing chunks.
    with patch.object(spectrum, 'allreduce_array_in_place_chunks',
                      side_effect=lambda data, comm: allreduce_array_in_place_chunks(data, comm, chunk_bytes=257)):
        return spectrum.spectrum_function_cal(fixture, fixture.kpoints, fixture.qpoints, True)


def expect_collective_error(action, message):
    caught = None
    try:
        action()
    except RuntimeError as error:
        caught = str(error)
    messages = COMM.allgather(caught)
    assert all(text is not None and message in text for text in messages), messages
    assert all(text == messages[0] for text in messages), messages


def verify_splits():
    prior = None
    for split in ('contiguous', 'hash-cyclic'):
        fixture = fixture_for(split)
        fixture.q_split_mode = split
        bare, energies, total, spectral = calculate(fixture)
        target = expected(fixture, symmetrize=True)
        assert_close(total, target.sum(axis=2))
        if prior is not None:
            assert_close(total, prior)
        prior = total
        assert fixture._grad_mat_context is None and fixture._sparse_grad_cache is None
        if RANK == 0:
            payload = fixture._electron_self_energy_modes
            modes = payload['sigma_mode_eV'] / QTcts.HARTREEtoEV
            assert_close(modes, target)
            assert_close(modes.sum(axis=2), total)
            metadata = json.loads(str(payload['metadata_json']))
            assert sum(item['q_count'] for item in metadata['rank_statistics']) == 2
            if SIZE > 2:
                assert any(item['q_count'] == 0 for item in metadata['rank_statistics'])
            gamma = -total.imag
            rebuilt = (gamma / ((energies[None, None] - bare[:, :, None] - total.real)**2 + gamma**2)).sum(axis=1) / np.pi
            np.testing.assert_allclose(spectral, rebuilt)
            METRICS[split] = dict(error_metrics(modes, target), rank_statistics=metadata['rank_statistics'])
        else:
            assert spectral is None and fixture._electron_self_energy_modes is None
        write_mode_output(fixture)
        if RANK == 0:
            METRICS[split]['qnu'] = verify_qnu_output(fixture)
        expect_collective_error(lambda: check_mode_output(fixture), 'already exists')
        # Retry after the preflight moment to exercise exclusive creation itself.
        fixture._electron_self_energy_modes = payload if RANK == 0 else None
        expect_collective_error(lambda: write_mode_output(fixture), 'FileExistsError')
        assert fixture._electron_self_energy_modes is None


def verify_failures():
    for label in ('phonon', 'electron', 'cache', 'kernel', 'average'):
        fixture = fixture_for('failure_' + label)
        target_rank = 1 if label == 'kernel' else SIZE - 1
        if label in ('phonon', 'electron', 'average'):
            method = {'phonon': '_compute_phonon_spectrum',
                      'electron': '_compute_electron_properties',
                      'average': '_self_energy_symmetrize'}[label]
            owner = fixture
        else:
            method = {'cache': 'prepare_sparse_grad_cache',
                      'kernel': 'electron_self_energy_cal_EPC_helper_sparse_batch'}[label]
            owner = spectrum
        original = getattr(owner, method)

        def injected(*args, **kwargs):
            if RANK == target_rank:
                raise ValueError('injected ' + label + ' failure')
            return original(*args, **kwargs)

        with patch.object(owner, method, side_effect=injected):
            expect_collective_error(lambda: calculate(fixture), 'injected ' + label)
        assert getattr(fixture, '_grad_mat_context', None) is None
        assert fixture._sparse_grad_cache is None
        assert fixture._electron_self_energy_modes is None

    fixture = fixture_for('write_failure')
    calculate(fixture)
    with patch('qtrans.calculator.spectra.self_energy_modes.np.savez', side_effect=OSError('injected write failure')):
        expect_collective_error(lambda: write_mode_output(fixture), 'injected write failure')
    assert fixture._electron_self_energy_modes is None
    METRICS['collective_failure_stages'] = ['phonon', 'electron', 'cache', 'kernel', 'average', 'write']

    for method in ('open', 'append', 'flush'):
        fixture = fixture_for('qnu_' + method + '_failure')
        original = getattr(QnuWriter, method)

        def injected(writer, *args, **kwargs):
            if RANK == 1:
                raise OSError('injected qnu ' + method + ' failure')
            return original(writer, *args, **kwargs)

        with patch.object(QnuWriter, method, new=injected):
            expect_collective_error(lambda: calculate(fixture), 'injected qnu ' + method)
        assert fixture._self_energy_qnu_writer is None
        assert fixture._grad_mat_context is None and fixture._sparse_grad_cache is None
        if RANK == 0:
            assert not (Path(fixture.outdir) / 'self_energy/electron_self_energy_qnu/manifest.json').exists()
    fixture = fixture_for('manifest_failure')
    calculate(fixture)
    with patch('qtrans.calculator.spectra.self_energy_qnu.write_manifest',
               side_effect=OSError('injected manifest failure')):
        expect_collective_error(lambda: write_mode_output(fixture), 'injected manifest failure')
    assert fixture._electron_self_energy_modes is None and fixture._electron_self_energy_qnu is None
    METRICS['collective_failure_stages'] += ['qnu_open', 'qnu_append', 'qnu_flush', 'manifest']

    for label, prefix in (('common_output', 'Sigma_qnu_common'),
                          ('energy_output', 'Sigma_qnu_E_')):
        fixture = fixture_for(label + '_failure')
        fixture.SE_mode_energies_eV = [0., 0., .01]
        calculate(fixture)
        original_file = h5py.File

        def fail_export(filename, mode='r', *args, **kwargs):
            if RANK == 0 and mode == 'x' and Path(filename).name.startswith(prefix):
                raise OSError('injected ' + label + ' failure')
            return original_file(filename, mode, *args, **kwargs)

        with patch.object(h5py, 'File', side_effect=fail_export):
            expect_collective_error(lambda: write_mode_output(fixture), 'injected ' + label)
        assert fixture._electron_self_energy_modes is None
        assert fixture._electron_self_energy_qnu is None
        if RANK == 0:
            folder = Path(fixture.outdir) / 'self_energy/electron_self_energy_qnu'
            assert not (folder / 'manifest.json').exists()
        METRICS['collective_failure_stages'].append(label)


def verify_band_workflow():
    fixture = fixture_for('band_workflow')
    fixture.cal_mode = 'band'
    fixture.band_grid_mode = False
    fixture.disp_renormalize = True
    fixture.disp_nesting = False
    fixture.high_symmetry_k_vecs = fixture.kpoints
    fixture.high_symmetry_k_dist = np.arange(len(fixture.kpoints), dtype=float)
    fixture.graph_data.num_electrons = 2
    fixture.doping_charge = fixture.fermi_shift = 0.
    fixture.gauss_type = 0
    fixture._get_monkhorst_pack = lambda *args, **kwargs: fixture.qpoints.copy()
    fixture._get_ir_reciprocal_mesh = lambda *args, **kwargs: (fixture._frac2car(fixture.kpoints), np.full(len(fixture.kpoints), 1 / len(fixture.kpoints)))
    fixture._get_fermi_level_metal = lambda *args, **kwargs: .37
    fixture._get_is_metal = lambda *args, **kwargs: True
    fixture._print_mesh_mpi_check = lambda *args, **kwargs: None
    fixture._output_dispersion = lambda *args, **kwargs: None
    _DispersionMixin.plot_band(fixture)
    if RANK == 0:
        path = Path(fixture.outdir)
        with np.load(path / 'self_energy/electron_self_energy_modes.npz', allow_pickle=False) as data:
            assert_close(data['sigma_mode_eV'] / QTcts.HARTREEtoEV, expected(fixture, symmetrize=True))
        assert (path / 'electron.spectrum').is_file()
        assert (path / 'self_energy/electron-se-1.dat').is_file()
        verify_qnu_output(fixture)
        METRICS['band_workflow_output'] = str(path)


def main():
    try:
        with (RESULTS / f'rank_{RANK}.log').open('x') as log, redirect_stdout(log), redirect_stderr(log):
            verify_splits()
            verify_failures()
            verify_band_workflow()
        COMM.Barrier()
        if RANK == 0:
            save_json(RESULTS / 'validation.json', dict(identity(), mpi_size=SIZE,
                      mpi_library=MPI.Get_library_version(), successful=True, metrics=METRICS))
            print(RESULTS)
    except Exception:
        import traceback
        with (RESULTS / f'failure_rank_{RANK}.txt').open('x') as stream:
            traceback.print_exc(file=stream)
        print(f'Rank {RANK} failed; see {RESULTS}', flush=True)
        COMM.Abort(1)


if __name__ == '__main__':
    main()

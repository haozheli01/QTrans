"""Deterministic fixtures and an independent NumPy Fan self-energy reference."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import qtrans

NATIVE_LIB = Path(os.environ['MODE_TEST_NATIVE_LIB']).resolve()
qtrans.__path__.insert(0, str(NATIVE_LIB / 'qtrans'))
from qtrans import _native

assert Path(qtrans.__file__).resolve() == ROOT / 'src/qtrans/__init__.py'
assert Path(_native.__file__).resolve().parent == NATIVE_LIB / 'qtrans'

import mpi4py
if os.environ.get('MODE_TEST_MPI') != '1':
    mpi4py.rc.initialize = False

from qtrans.core.constants import QTcts
from qtrans.calculator.spectra.self_energy import _SelfEnergyMixin
from qtrans.calculator.transport.common import _TransportCommonMixin

ATOL_EV = 1e-10
RTOL = 1e-8


def valid_configuration():
    return {
        'basic': {'cal_mode': 'band'},
        'advanced': {'read_sparse_grad_mat': True, 'magnetic_type': 'none', 'soc_switch': False},
        'dispersion': {'disp_renormalize': True, 'band_grid_mode': False},
        'phonon': {'apply_correction': False, 'quadrupole_correction': False},
        'self-energy': {'SE_type': 'electron', 'SE_mode_resolved': True,
                        'SE_mode_k_indices': [2, 1], 'SE_mode_bands': [5, 1]},
    }


def new_output(prefix):
    base = Path(os.environ.get('MODE_TEST_RESULTS', ROOT / 'build/self_energy_modes_validation'))
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base)).resolve()


class Fixture(_SelfEnergyMixin, _TransportCommonMixin):
    """Use real preparation/symmetrization with analytic electron/phonon inputs."""

    def __init__(self, outdir, comm=None, nk=4):
        self.comm = comm
        self.rank = 0 if comm is None else comm.Get_rank()
        self.rank_size = 1 if comm is None else comm.Get_size()
        self.outdir = str(outdir)
        self.cal_mode = 'self-energy'
        self.SE_type = 'electron'
        self.SE_mode_resolved = True
        self.SE_mode_k_indices = [2, 1]
        self.SE_mode_bands = [5, 1]
        self.SE_mode_energies_eV = None
        self.read_sparse_grad_mat = True
        self.spinor_mode = self.magnetic_type = 'none'
        self.soc_switch = False
        self.apply_correction = self.quadrupole_correction = False
        self.LRC_taylor_order = 0
        self.q_cut = 1.0
        self.natoms, self.norbs = 2, 5
        self.bands_indices = np.array([0, 2, 4], dtype=np.int64)
        self.atomic_mass = np.array([1700., 2900.])
        self.temperature = 120. * QTcts.KELVINtoHARTREE
        self.efermi = .37
        self.over_band_edge = .02
        self.SE_erange = np.array([-.032, .032, .001])
        self.smeark, self.e_thr, self.phonon_frequency_cutoff = .0007, .002, .001
        self.k_size = np.array([2, 2, 1])
        self.q_size = np.array([2, 1, 1])
        self.q_split_mode = 'contiguous'
        self.weight_q = np.array([.27, .73])
        self.kpoints = np.array([[0., 0., 0.], [.2, .1, 0.], [.3, .1, .1], [.1, .4, .2]])[:nk]
        self.qpoints = np.array([[0., 0., 0.], [.5, 0., 0.]])
        self.graph_data = SimpleNamespace(
            pos=np.array([[0., 0., 0.], [.31, .12, .17]]),
            rec_latt=np.array([[1.2, .2, 0.], [0., .9, .1], [.1, 0., 1.1]]))
        self.nbr_shift_of_cell_sc = np.array([[0., 0., 0.], [.8, .2, .1]])
        self._self_energy_modes_input = valid_configuration()
        rng = np.random.default_rng(4512)
        self.wave_basis = np.linalg.qr(rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)))[0].T
        self.phon_basis = np.linalg.qr(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))[0].T.reshape(6, 2, 3)
        self.grad_mat = {}
        self.dense_grad = {}
        for atom in range(2):
            for direction in range(3):
                for cell in range(2):
                    key = (cell, 1 - cell, atom, direction)
                    dense = rng.normal(scale=.09, size=(5, 5))
                    dense[rng.random((5, 5)) < .45] = 0.
                    csr = csr_matrix(dense)
                    self.grad_mat[key] = (csr.data.copy(), csr.indices.astype(np.int32), csr.indptr.astype(np.int32))
                    self.dense_grad[key] = dense
        # Imports in this environment reset the shared OpenMP runtime to one
        # thread. Restore the requested test setting and check native statistics.
        import torch
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))

    def _frac2car(self, points):
        return np.asarray(points).reshape(-1, 3) @ self.graph_data.rec_latt

    def _elec_cal_torch(self, points):
        points = np.asarray(points).reshape(-1, 3)
        base = np.array([-.013, .07, .0199998, .08, .0200002])
        shifted = base[:, None] + .001 * np.sin(points[:, 0])[None, :]
        phase = np.exp(1j * (points @ np.array([.7, -.3, .2]))[:, None] * np.arange(5)[None, :])
        waves = self.wave_basis[None, :, :] * phase[:, None, :]
        return shifted + self.efermi, np.ascontiguousarray(waves)

    def _phonon_cal(self, points):
        points = np.asarray(points).reshape(-1, 3)
        freq = np.array([0., .004, .008, .011, .015, .019])[None, :] * (1 + .2 * points[:, 0, None])
        phon = self.phon_basis[None, :, :, :] * np.exp(1j * points[:, 0, None, None, None] * np.arange(6)[None, :, None, None])
        return freq, phon.reshape(len(points), 6, 6)

    def _get_LR_correction_kq(self, *args, **kwargs):
        return np.zeros((3, 3, 6), dtype=np.complex128)


def sample(fixture, iq, nk=None):
    """Produce C inputs without calling the production preparation or match mask."""
    k = fixture._frac2car(fixture.kpoints if nk is None else fixture.kpoints[:nk])
    q_frac = fixture.qpoints[iq:iq + 1]
    q = fixture._frac2car(q_frac)[0]
    eig, waves = fixture._elec_cal_torch(k)
    final, final_waves = fixture._elec_cal_torch(k + q)
    initial = eig[fixture.bands_indices].T - fixture.efermi
    final = final[fixture.bands_indices].T - fixture.efermi
    freq, phon = fixture._phonon_cal(q_frac)
    freq = freq[0]
    phon = phon[0].reshape(6, 2, 3)
    phon = phon * np.exp(2j * np.pi * (fixture.graph_data.pos @ q))[None, :, None]
    energies = np.arange(fixture.SE_erange[0], fixture.SE_erange[1] + fixture.SE_erange[2] / 10, fixture.SE_erange[2])
    initial_mask = np.abs(initial) <= fixture.over_band_edge
    match = np.zeros((len(k), 3, 6), dtype=bool)
    for ik in range(len(k)):
        for m in range(3):
            for branch in range(6):
                match[ik, m, branch] = (freq[branch] >= fixture.phonon_frequency_cutoff and
                    final[ik, m] - freq[branch] - fixture.e_thr < max(energies) and
                    final[ik, m] + freq[branch] + fixture.e_thr > min(energies))
    bose = np.zeros(6)
    positive = freq > 0
    bose[positive] = 1 / np.expm1(freq[positive] / fixture.temperature)
    fermi = 1 / (np.exp(final / fixture.temperature) + 1)
    weight = np.asarray(fixture.weight_q)
    return dict(freq=np.ascontiguousarray(freq), mass=fixture.atomic_mass,
                phon=np.ascontiguousarray(phon),
                phase_k=np.ascontiguousarray(np.exp(2j * np.pi * (k @ fixture.nbr_shift_of_cell_sc.T))),
                phase_kpq=np.ascontiguousarray(np.exp(2j * np.pi * ((k + q) @ fixture.nbr_shift_of_cell_sc.T))),
                wave=np.ascontiguousarray(waves[:, fixture.bands_indices, :]),
                final_wave=np.ascontiguousarray(final_waves[:, fixture.bands_indices, :]),
                inside=np.ascontiguousarray(initial_mask), match=match,
                final=np.ascontiguousarray(final), bose=bose, fermi=np.ascontiguousarray(fermi),
                energy=energies, weight=float(weight if weight.ndim == 0 else weight[iq]),
                eta=fixture.smeark, initial=initial)


def arguments(fixture, data, cache, total):
    return [data['freq'], data['mass'], data['phon'], data['phase_k'], data['phase_kpq'],
            cache, data['wave'], data['final_wave'], data['inside'], data['match'],
            data['final'], data['bose'], data['fermi'], total, data['energy'],
            data['weight'], data['eta']]


def reference(fixture, data):
    """Dense EPC contraction and retarded Fan formula, independently evaluated."""
    nk, nb = data['final'].shape
    output = np.zeros((nk, nb, 6, len(data['energy'])), dtype=np.complex128)
    for ik in range(nk):
        for n in range(nb):
            if not data['inside'][ik, n]:
                continue
            for m in range(nb):
                for branch, frequency in enumerate(data['freq']):
                    if not data['match'][ik, m, branch]:
                        continue
                    g = 0j
                    for (icell, jcell, atom, direction), gradient in fixture.dense_grad.items():
                        electronic = np.vdot(data['final_wave'][ik, m], gradient @ data['wave'][ik, n])
                        phase = np.conj(data['phase_kpq'][ik, icell]) * data['phase_k'][ik, jcell]
                        g += electronic * phase * data['phon'][branch, atom, direction] / np.sqrt(2 * data['mass'][atom] * abs(frequency))
                    f, b, xi = data['fermi'][ik, m], data['bose'][branch], data['final'][ik, m]
                    z = data['energy'] - xi + 1j * data['eta']
                    fan = (b + 1 - f) / (z - frequency) + (b + f) / (z + frequency)
                    at_zero = (b + 1 - f) / (-xi - frequency + 1j * data['eta']) + (b + f) / (-xi + frequency + 1j * data['eta'])
                    output[ik, n, branch] += data['weight'] * abs(g)**2 * (fan - at_zero.real)
    return output


def expected(fixture, symmetrize=False):
    modes = sum(reference(fixture, sample(fixture, iq)) for iq in range(len(fixture.qpoints)))
    if symmetrize:
        # The fixture has only one near-degenerate pair: selected bands 1 and 2.
        # Their membership is fixed independently of the production averaging.
        avg = (modes[:, 1].copy() + modes[:, 2].copy()) / 2
        modes[:, 1] = modes[:, 2] = avg
    return modes


def batch(fixture, resolved=True):
    modes = np.zeros((len(fixture.kpoints), 3, 6, 65), dtype=np.complex128)
    total = np.zeros((len(fixture.kpoints), 3, 65), dtype=np.complex128)
    cache = _native.prepare_sparse_grad_cache(fixture.grad_mat)
    stats = []
    for iq in range(len(fixture.qpoints)):
        args = arguments(fixture, sample(fixture, iq), cache, total)
        stats.append(_native.electron_self_energy_cal_EPC_helper_sparse_batch(
            *args, *([modes] if resolved else [])))
    return modes, total, stats


def error_metrics(actual, target):
    delta = (actual - target) * QTcts.HARTREEtoEV
    return {'max_abs_real_eV': float(np.max(np.abs(delta.real), initial=0)),
            'max_abs_imag_eV': float(np.max(np.abs(delta.imag), initial=0))}


def assert_close(actual, target):
    np.testing.assert_allclose(actual.real * QTcts.HARTREEtoEV,
                               target.real * QTcts.HARTREEtoEV, atol=ATOL_EV, rtol=RTOL)
    np.testing.assert_allclose(actual.imag * QTcts.HARTREEtoEV,
                               target.imag * QTcts.HARTREEtoEV, atol=ATOL_EV, rtol=RTOL)


def identity():
    return {'python_package': qtrans.__file__, 'native': _native.__file__,
            'native_sha256': hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
            'python': sys.version, 'numpy': np.__version__,
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS')}


def save_json(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2)


def verify_qnu_output(fixture):
    """Check shared metadata, exact energy slices, and independent qnu sums."""
    import h5py
    folder = Path(fixture.outdir) / 'self_energy/electron_self_energy_qnu'
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert manifest['complete'] and manifest['schema_version'] == 2
    assert manifest['common_file'] == 'Sigma_qnu_common.h5'
    assert not list(folder.glob('rank_*.h5'))
    seen = []
    assembled = None
    with h5py.File(folder / manifest['common_file'], 'r') as common, \
            np.load(folder.parent / 'electron_self_energy_modes.npz', allow_pickle=False) as saved:
        assert common.attrs['complete'] and common.attrs['schema_version'] == 2
        metadata = json.loads(common['metadata_json'][()])
        assert metadata['q_weight_applied'] and metadata['q_coverage'] == 'full'
        assert metadata['sigma_qnu_axes'] == ['state', 'q', 'phonon_branch']
        assert metadata['shard_sigma_qnu_axes'] == ['state', 'q', 'phonon_branch', 'energy']
        assert 'sigma_qnu_weighted_eV' not in common
        np.testing.assert_array_equal(common['q_indices_global_0based'][:],
                                      np.arange(len(fixture.qpoints)))
        np.testing.assert_array_equal(common['qpoints_frac'][:], fixture.qpoints)
        q_fields = ('qpoints_frac', 'q_weights', 'phonon_energies_eV', 'phonon_included_mask')
        static_fields = ('state_k_indices_0based', 'state_bands_1based', 'state_kpoints_frac',
                         'bare_energies_eV', 'energies_eV', 'energy_indices_in_full_grid_0based',
                         'full_energies_eV', 'branches_1based', 'initial_state_mask_pre_sym',
                         'symmetry_k_indices_0based', 'symmetry_bands_1based',
                         'symmetry_bare_energies_eV', 'symmetry_initial_state_mask_pre_sym',
                         'reciprocal_lattice_without_2pi_Bohr_inverse')
        for shard in manifest['shards']:
            assert Path(shard['file']).parent == Path('by_q')
            with h5py.File(folder / shard['file'], 'r') as stream:
                assert stream.attrs['complete']
                shard_metadata = json.loads(stream['metadata_json'][()])
                assert shard_metadata['reference_npz'] == '../../electron_self_energy_modes.npz'
                assert shard_metadata['common_file'] == '../Sigma_qnu_common.h5'
                for key in ('q_weight_applied', 'zero_reference', 'electronic_symmetrization',
                            'branch_index_convention', 'energy_reference'):
                    assert shard_metadata[key] == metadata[key]
                ids = stream['q_indices_global_0based'][:]
                seen.extend(ids.tolist())
                k = stream['state_k_indices_0based'][:]
                bands = stream['state_bands_1based'][:]
                b = np.array([np.flatnonzero(fixture.bands_indices == band - 1)[0] for band in bands])
                e = stream['energy_indices_in_full_grid_0based'][:]
                values = stream['sigma_qnu_weighted_eV'][:]
                actual = values / QTcts.HARTREEtoEV
                if assembled is None:
                    assembled = np.zeros((len(k), len(fixture.qpoints), 6, len(e)), dtype=complex)
                assembled[:, ids] = values
                for key in static_fields:
                    np.testing.assert_array_equal(stream[key][()], common[key][()])
                for key in q_fields:
                    np.testing.assert_array_equal(stream[key][:], common[key][:][ids])
                np.testing.assert_array_equal(stream['final_state_channel_count_pre_sym'][:],
                    common['final_state_channel_count_pre_sym'][:][:, ids])
                np.testing.assert_array_equal(stream['qpoints_frac'][:], fixture.qpoints[ids])
                np.testing.assert_array_equal(stream['state_kpoints_frac'][:], fixture.kpoints[k])
                for local, iq in enumerate(ids):
                    data = sample(fixture, iq)
                    target = reference(fixture, data)
                    average = (target[:, 1].copy() + target[:, 2].copy()) / 2
                    target[:, 1] = target[:, 2] = average
                    assert_close(actual[:, local], target[k, b][..., e])
                    assert_close(stream['phonon_energies_eV'][local] / QTcts.HARTREEtoEV, data['freq'])
                    np.testing.assert_array_equal(stream['phonon_included_mask'][local],
                                                  data['freq'] >= fixture.phonon_frequency_cutoff)
                    counts = data['match'][k].sum(axis=1) * data['inside'][k, b, None]
                    np.testing.assert_array_equal(stream['final_state_channel_count_pre_sym'][:, local], counts)
                    assert stream['q_weights'][local] == data['weight']
                branch_reference = saved['sigma_mode_eV'][k, b][..., e]
                total_reference = saved['sigma_total_eV'][k, b][..., e]
                np.testing.assert_array_equal(stream['sigma_branch_reference_eV'][:], branch_reference)
                np.testing.assert_array_equal(stream['sigma_total_reference_eV'][:], total_reference)
        np.testing.assert_array_equal(common['sigma_branch_reference_eV'][:], branch_reference)
        np.testing.assert_array_equal(common['sigma_total_reference_eV'][:], total_reference)
        energy_files = manifest['energy_files']
        assert len(energy_files) == len(e)
        assert {entry['file'] for entry in energy_files} == {
            entry.name for entry in folder.glob('Sigma_qnu_E_*.h5')}
        for index, entry in enumerate(energy_files):
            assert Path(entry['file']).parent == Path('.')
            assert entry['energy_index_in_full_grid_0based'] == e[index]
            assert entry['energy_eV'] == common['energies_eV'][index]
            with h5py.File(folder / entry['file'], 'r') as energy_file:
                assert set(energy_file) == {'sigma_qnu_weighted_eV', 'energy_eV',
                                          'energy_index_in_full_grid_0based'}
                assert energy_file.attrs['complete'] and energy_file.attrs['schema_version'] == 2
                assert energy_file.attrs['common_file'] == manifest['common_file']
                assert energy_file['energy_eV'].shape == ()
                assert energy_file['energy_eV'][()] == entry['energy_eV']
                assert energy_file['energy_index_in_full_grid_0based'].shape == ()
                assert energy_file['energy_index_in_full_grid_0based'][()] == e[index]
                dataset = energy_file['sigma_qnu_weighted_eV']
                assert dataset.dtype == np.complex128
                assert dataset.shape == assembled.shape[:-1]
                assert dataset.chunks is None and dataset.compression is None
                np.testing.assert_array_equal(dataset[:], assembled[..., index])
    assert sorted(seen) == list(range(len(fixture.qpoints)))
    assert_close(assembled.sum(axis=1) / QTcts.HARTREEtoEV, branch_reference / QTcts.HARTREEtoEV)
    assert_close(assembled.sum(axis=(1, 2)) / QTcts.HARTREEtoEV, total_reference / QTcts.HARTREEtoEV)
    assert assembled.imag.max() <= 1e-13
    return metadata['qnu_sum_errors_eV']

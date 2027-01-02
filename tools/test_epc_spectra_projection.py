"""Check the projected sparse spectrum kernels against the original native calls."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from mpi4py import MPI

from qtrans.calculator.epc_projection import SparseProjector
from qtrans.calculator.spectra import spectrum
from qtrans.calculator.superconductivity import pairing_spectrum as pairing
from qtrans.extensions import prepare_sparse_grad_cache
from qtrans.core.electron_cache import electron_cache
from qtrans.core.timing import JobTimer


class Model:
    rank, rank_size, comm = 0, 1, None
    spinor_mode, soc_switch = 'none', False
    k_batch_mem, read_sparse_grad_mat = 8, True
    apply_correction = quadrupole_correction = False
    natoms, norbs = 1, 2
    graph_data = SimpleNamespace(pos=np.array([[.15, .2, .1]]))
    nbr_shift_of_cell_sc = np.array([[0., 0., 0.], [1., -.25, 0.]])
    atomic_mass = np.array([1.7])
    bands_indices = np.arange(2)
    phonon_frequency_cutoff = .01
    inv_smeark, smeark, efermi, temperature, e_thr = 25., .04, .01, .02, .07
    SE_erange = (-.08, .08, .02)
    outdir = '.'
    weight_k = np.array([.2, .3, .5])
    weight_q = np.array([.3, .7])
    k = np.array([[.04, .2, .1], [.35, .1, .1], [-.11, -.2, .1]])
    q = np.array([[.2, .05, .0], [-.15, .3, .1]])
    freq = np.array([[.004, .01, .04], [.02, .03, .05]])

    def __init__(self):
        rng = np.random.default_rng(120)
        self.grad_mat = {key: (rng.normal(size=3), np.array([0, 1, 0], np.int32),
                               np.array([0, 2, 3], np.int32)) for key in
                         [(0, 1, 0, 0), (0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 2)]}
        self.vec = rng.normal(size=(2, 3, 1, 3)) + 1j*rng.normal(size=(2, 3, 1, 3))
        self.eigen, self.waves = self._elec_cal_torch(self.k)

    def _elec_cal_torch(self, k):
        x = k.reshape(-1, 3)[:, 0]
        waves = np.array([[1.+.7j, .5j], [.6j, 1.-.3j]]) + x[:, None, None]
        return np.array([.3*x, .35*x+.055]), waves

    def _get_LR_correction_kq(self, q, freq, phonons, match, *args, **kwargs):
        return match * (.2+.1j)

    def _self_energy_symmetrize(self, eigen, values):
        return values

    def _transport_prepare(self, *args):
        return [self.k], self.eigen, self.waves, self.q, self.weight_q, self.freq, self.vec

    def _get_nbranches(self):
        return 3

    def _print_mesh_mpi_check(self, *args):
        pass


class SpectraTest(unittest.TestCase):
    def test_phonon_self_energy_sparse(self):
        for spinor in (False, True):
            with self.subTest(spinor=spinor):
                self.check_phonon_self_energy(spinor)

    def check_phonon_self_energy(self, spinor):
        from qtrans.calculator.epc import _EPCMixin
        from qtrans.calculator.transport.common import _TransportCommonMixin

        c = Model()
        c.comm = MPI.COMM_SELF
        c.cell_cut_list = [0, 1]
        c.quadrupole_correction = True
        c._get_match_table = _TransportCommonMixin._get_match_table.__get__(c)
        c._epc_cal_element = _EPCMixin._epc_cal_element.__get__(c)
        sparse = c.grad_mat
        if spinor:
            c.spinor_mode, c.soc_switch = 'nc', True
            sparse = {key: (data + 1j * data[::-1], idx, ptr)
                      for key, (data, idx, ptr) in sparse.items()}
        dense = np.zeros((2, 2, 2, 2, 1, 3), dtype=complex if spinor else float)
        for (i, j, atom, direction), (data, _, _) in sparse.items():
            dense[i, j, :, :, atom, direction] = [[data[0], data[1]], [data[2], 0.]]
        c._transport_prepare = lambda *a, **kw: (
            [-.2, .2], [c.k], c.eigen, c.waves, c.q, None,
            c.freq, c.vec, np.array([True, False]))
        # Test coherent LRC interference, both cache states and an arbitrary
        # shared energy offset for the Fermi level and the eigenvalues.
        def run(use_sparse, budget):
            c.epc_cache_mem = budget
            c.grad_mat = sparse if use_sparse else dense
            c.read_sparse_grad_mat = use_sparse
            result = spectrum._spectrum_function_phonon(c, c.k, c.q)
            self.assertGreater(np.linalg.norm(result[-2]), 0.)
            return result[-2:]
        expected = run(False, 0)
        for sparse_enabled in (False, True):
            for budget in (0, 1):
                for actual, ref in zip(run(sparse_enabled, budget), expected):
                    np.testing.assert_allclose(actual, ref, rtol=1.e-11, atol=1.e-11)
        original = c._elec_cal_torch
        c.eigen += 2.
        c.efermi += 2.
        c._elec_cal_torch = lambda k: (original(k)[0] + 2., original(k)[1])
        for actual, ref in zip(run(True, 1), expected):
            np.testing.assert_allclose(actual, ref, rtol=1.e-10, atol=1.e-10)

    def test_spinor_electron_self_energy_against_dense(self):
        from qtrans.calculator.epc import _EPCMixin
        from qtrans.calculator.transport.common import _TransportCommonMixin

        c = Model()
        c.comm, c.spinor_mode, c.soc_switch = MPI.COMM_SELF, 'nc', True
        c._frac2car = np.asarray
        c.cell_cut_list = [0, 1]
        c._get_match_table = _TransportCommonMixin._get_match_table.__get__(c)
        c._epc_cal_element = _EPCMixin._epc_cal_element.__get__(c)
        sparse = {key: (data + 1j * data[::-1], idx, ptr)
                  for key, (data, idx, ptr) in c.grad_mat.items()}
        dense = np.zeros((2, 2, 2, 2, 1, 3), complex)
        for (i, j, atom, axis), (data, _, _) in sparse.items():
            dense[i, j, :, :, atom, axis] = [[data[0], data[1]], [data[2], 0.]]
        active = np.array([True, False])
        def correction(q, freq, modes, matches, initial, k, left, right, return_tmp1=False):
            corr = matches * (.2 + .1j)
            if return_tmp1:
                return corr, np.einsum('jm,in->jimn', right.conj(), left)
            return corr

        c._get_LR_correction_kq = correction
        c._transport_prepare = lambda *a, **kw: (
            [-.06, .06], c.k, c.eigen, c.waves, None, [c.q], c.freq, c.vec, active)
        prepared = ([-.06, .06], c.k, c.eigen, c.waves, c.q, c.weight_q, c.freq, c.vec, active)
        c.grad_mat, c.epc_cache_mem = dense, 0
        reference = spectrum._spectrum_function_electron_epc_dense(c, c.k, c.q)[2]
        self.assertGreater(abs(reference).max(), 0.)
        c.grad_mat = sparse
        with patch.object(spectrum, '_prepare_electron_epc_self_energy_q_parallel',
                          return_value=prepared):
            for c.epc_cache_mem in (0, 1):
                actual = spectrum._spectrum_function_electron_epc_sparse(c, c.k, c.q)[2]
                np.testing.assert_allclose(actual, reference, rtol=1.e-11, atol=1.e-11)

    def test_pairing_filtered_batches(self):
        c = Model()
        cache = prepare_sparse_grad_cache(c.grad_mat)
        projector = SparseProjector(c, c.grad_mat, cache=cache)
        self.assertTrue(projector.enabled)
        phases = np.exp(2j*np.pi*(c.nbr_shift_of_cell_sc @ c.k.T))
        for c.gauss_type in (0, -1):
            for q, freq, vec in zip(c.q, c.freq, c.vec):
                args = c, q, freq, vec, c.k, c.eigen, c.waves, c.weight_k, phases
                ref = pairing._sparse_epc_q_none_batched(*args, batch_size=2, grad_cache=cache)
                with patch.object(projector, 'args', wraps=projector.args) as calls:
                    actual = pairing._sparse_epc_q_none_batched(
                        *args, batch_size=2, grad_cache=cache, projector=projector)
                    self.assertTrue(calls.called)
                self.assertTrue(np.any(ref))
                np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-12)

    def test_screened_pairing_preserves_original_indices(self):
        c = Model()
        c.graph_data = SimpleNamespace(pos=c.graph_data.pos, H_cell=None, S_cell=None,
                                       nbr_shift_of_cell=None)
        c._timer = JobTimer(None)
        c.electron_cache_mem = 1
        c.gauss_type = 0
        grad = prepare_sparse_grad_cache(c.grad_mat)
        q = c.q[0]
        phases = np.exp(2j*np.pi*(c.nbr_shift_of_cell_sc @ c.k.T))
        args = c, q, c.freq[0], c.vec[0], c.k, c.eigen, c.waves, c.weight_k, phases
        expected = pairing._sparse_epc_q_none_batched(*args, grad_cache=grad)
        energies, _ = c._elec_cal_torch(c.k + q)
        cache = electron_cache(c)
        cache.remember(c.k + q, c.bands_indices, energies)
        with patch.object(c, '_elec_cal_torch', wraps=c._elec_cal_torch) as solve:
            actual = pairing._sparse_epc_q_none_batched(*args, grad_cache=grad)
        self.assertEqual(cache.stats.screened, 1)
        np.testing.assert_array_equal(solve.call_args.args[0], (c.k + q)[[0, 2]])
        self.assertTrue(np.any(expected))
        np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-12)

    def test_lambda_scalar(self):
        c = Model()
        c.comm = MPI.COMM_SELF
        calculate = pairing._PairingSpectrumMixin._lambda_cal_epc_sparse
        with patch.object(SparseProjector, 'args', return_value=()):
            _, ref = calculate(c, c.k, c.q)
        _, actual = calculate(c, c.k, c.q)
        self.assertTrue(np.any(ref))
        np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-12)

    def test_collinear_caches_are_independent(self):
        c = Model()
        c.spinor_mode = 'collinear'
        c.grad_mat = [c.grad_mat, {key: (2*data, idx, ptr)
                                  for key, (data, idx, ptr) in c.grad_mat.items()}]
        def solve(k):
            eigen, waves = Model._elec_cal_torch(c, k)
            return np.tile(eigen, (2, 1)), np.tile(waves, (1, 2, 1))

        c._elec_cal_torch = solve
        c._get_match_table = lambda omega, eig, freq, **kw: spectrum._get_batch_epc_match_table(
            omega, eig[None], freq, c.phonon_frequency_cutoff, c.e_thr)[0]
        prepared = ((-.06, .06), c.k, np.stack([c.eigen]*2), np.stack([c.waves]*2),
                    c.q, c.weight_q, c.freq, c.vec, np.zeros(len(c.q), bool))
        calculate = spectrum._spectrum_function_electron_epc_collinear_sparse
        with patch.object(spectrum, '_prepare_electron_epc_self_energy_q_parallel', return_value=prepared):
            with patch.object(SparseProjector, 'args', return_value=()):
                ref = calculate(c, c.k, c.q, is_metal=True)[2]
            actual = calculate(c, c.k, c.q, is_metal=True)[2]
        self.assertTrue(np.any(ref))
        np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual[1], 4*actual[0], rtol=1e-12, atol=1e-12)

    def test_mesh_self_energy_path(self):
        # An inactive interior k, nonuniform q weights and a repeated endpoint
        # check compact native rows and scatter back to the original k axis.
        for z in (.125, .11):
            c = Model()
            c.SE_mode_resolved = True
            c.magnetic_type, c.electron_solver = 'none', 'auto'
            c.q_size = np.array([4, 1, 1])
            c.graph_data = SimpleNamespace(pos=c.graph_data.pos, rec_latt=np.eye(3))
            c._frac2car = lambda p: p
            k = np.array([[-.125, 0., 0.], [.5, 0., 0.], [z, 0., 0.]])
            if z == .125:
                k = np.concatenate((k, k[:1]))
            q = np.array([[.25, 0., 0.], [0., 0., 0.]])
            eigen, waves = c._elec_cal_torch(k)
            prepared = ((-.06, .06), k, eigen, waves, q, c.weight_q, c.freq, c.vec,
                        np.zeros(2, dtype=bool))
            def run(enabled):
                c.epc_mesh_reuse = enabled
                c._sparse_grad_cache = prepare_sparse_grad_cache(c.grad_mat)
                with patch.object(spectrum, '_prepare_electron_epc_self_energy_q_parallel',
                                  return_value=prepared), patch.object(spectrum, 'mode_metadata', return_value={}):
                    result = spectrum._spectrum_function_electron_epc_sparse(c, k, q)
                return result[2], result[3], c._electron_self_energy_modes

            ref, ref_a, old = run(False)
            total, spectral, new = run(True)
            self.assertTrue(np.any(total))
            self.assertFalse(new['initial_state_mask'][1].any())
            self.assertEqual(c._epc_mesh_stats[0], (len(k)-1)*len(q))
            self.assertEqual(c._epc_mesh_stats[1], 3 if z == .125 else 4)
            np.testing.assert_allclose(total, ref, rtol=1.e-12, atol=1.e-12)
            np.testing.assert_allclose(spectral, ref_a, rtol=1.e-12, atol=1.e-12)
            for name in ('sigma_mode_eV', 'sigma_total_eV', 'initial_state_mask', 'kpoints_frac'):
                np.testing.assert_allclose(new[name], old[name], rtol=1.e-12, atol=1.e-12)
            np.testing.assert_allclose(new['sigma_mode_eV'].sum(axis=2), new['sigma_total_eV'],
                                       rtol=1.e-12, atol=1.e-12)

    def test_self_energy_total_and_modes(self):
        c = Model()
        def calculate():
            c._sparse_grad_cache = prepare_sparse_grad_cache(c.grad_mat)
            prepared = ((-.06, .06), c.k, c.eigen, c.waves, c.q, c.weight_q, c.freq, c.vec,
                        np.array([c.apply_correction, False]))
            with patch.object(spectrum, '_prepare_electron_epc_self_energy_q_parallel',
                              return_value=prepared), patch.object(spectrum, 'mode_metadata', return_value={}):
                result = spectrum._spectrum_function_electron_epc_sparse(c, c.k, c.q)
            return result[2], c._electron_self_energy_modes

        for c.SE_mode_resolved, c.apply_correction in ((False, False), (False, True), (True, False)):
            with patch.object(SparseProjector, 'args', return_value=()):
                ref, ref_modes = calculate()
            actual, modes = calculate()
            self.assertTrue(np.any(ref))
            np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-12)
            if c.SE_mode_resolved:
                np.testing.assert_allclose(modes['sigma_mode_eV'], ref_modes['sigma_mode_eV'],
                                           rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(modes['sigma_mode_eV'].sum(axis=2), modes['sigma_total_eV'],
                                           rtol=1e-12, atol=1e-12)

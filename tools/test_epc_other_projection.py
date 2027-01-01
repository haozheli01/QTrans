"""Compare complete sparse rate, rtBTE and transport-spectrum outputs with the pair kernels."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from scipy.sparse import csr_matrix

from qtrans.calculator.epc_projection import SparseProjector
from qtrans.calculator.transport.common import _TransportCommonMixin
from qtrans.calculator.transport.realtime_bte import _RealtimeBTEMixin
from qtrans.calculator.transport.transport_spectrum import _TransportSpectrumMixin
from qtrans.calculator.workflows.breakdown import _BreakdownMixin


class Model(_BreakdownMixin, _RealtimeBTEMixin, _TransportSpectrumMixin, _TransportCommonMixin):
    comm = MPI.COMM_SELF
    rank, rank_size = 0, 1
    natoms, norbs = 1, 3
    k_batch_mem = 1
    read_sparse_grad_mat = True
    atomic_mass = np.array([2.])
    graph_data = SimpleNamespace(pos=np.array([[.3, -.4, .2]]))
    nbr_shift_of_cell_sc = np.array([[0., 0., 0.], [1.001, .1, 0.]])
    bands_indices = np.arange(3)
    k_size = [2, 1, 1]
    ir_indices = np.arange(2)
    points = np.array([[0., 0., 0.], [.5, 0., 0.]])
    weight_k = 0.5
    temperature = .01
    efermi = 0.
    e_thr = .065
    inv_smearq = inv_smeark = 20.
    omega_range = [0., .10]
    omega_step = .01
    phonon_frequency_cutoff = .02
    adv_cal = is_hole = soc_switch = False

    def __init__(self, mode, collinear=False):
        self.cal_mode = mode
        self.spinor_mode = 'collinear' if collinear else 'none'
        rng = np.random.default_rng(982)
        gradients = []
        for _ in range(2 if collinear else 1):
            grad = {}
            for i, j, d in [(0, 0, 0), (0, 1, 0), (1, 0, 2)]:
                matrix = csr_matrix(np.tril(rng.normal(size=(3, 3))))
                grad[(i, j, 0, d)] = (matrix.data, matrix.indices, matrix.indptr)
            gradients.append(grad)
        self.grad_mat = gradients if collinear else gradients[0]
        self.energies = np.array([[-.01, .08], [.02, .01], [.15, -.03]])
        if collinear:
            self.energies = np.vstack((self.energies, self.energies[::-1] + .005))
        self.waves = rng.normal(size=(2, len(self.energies), 3)) + 1j * rng.normal(
            size=(2, len(self.energies), 3))
        self.vectors = rng.normal(size=(2, 3, 1, 3)) + 1j * rng.normal(size=(2, 3, 1, 3))

    def _car2frac(self, points):
        return points.copy()

    def _elec_cal_torch(self, point):
        idx = self._get_kpq_BZ_index(point)
        return self.energies[:, idx], self.waves[idx]

    def _transport_prepare(self, k, q, bands, edge, is_metal):
        freq = np.array([[.01, .02, .03], [.04, .01, .06]])
        weights = np.array([.3, .7])
        bounds = [-self.e_thr, self.e_thr]
        if is_metal:
            eig, waves = self.energies, self.waves
            if self.spinor_mode == 'collinear':
                eig = eig.reshape(2, 3, 2)
                waves = waves.reshape(2, 2, 3, 3).swapaxes(0, 1)
            speed = np.ones(waves.shape[:-3] + (3,))
            return (bounds, [k], eig, waves, waves.real, q, weights, freq, self.vectors, speed)
        if self.cal_mode == 'boltzmann':
            bounds = self.e_thr
        return (bounds, [k], self.energies, self.waves, q, weights, freq, self.vectors,
                np.array([False, True]))

    def _get_LR_correction_kq(self, q, freq, vec, matches, *args, **kwargs):
        return np.full(matches.shape, .2 - .5j)

    def _vel_nk_cal_from_HS(self, energies, waves, kpq, **kwargs):
        return -.5 * waves.real


class ProjectionTest(unittest.TestCase):
    def run_both(self, method, *args):
        # Verify that these small fixtures reach the new kernel before testing the fallback.
        project = SparseProjector.args
        used = []

        def record(*args, **kwargs):
            result = project(*args, **kwargs)
            used.append(bool(result))
            return result

        with redirect_stdout(StringIO()):
            with patch.object(SparseProjector, 'args', record):
                actual = method(Model.points, Model.points, *args)
            with patch.object(SparseProjector, 'args', return_value=()):
                expected = method(Model.points, Model.points, *args)
        self.assertTrue(any(used))
        return actual, expected

    def test_breakdown(self):
        c = Model('breakdown')
        for c.mode_resolved in (False, True):
            actual, expected = self.run_both(c.scattering_rate_cal_epc_fbd_sparse,
                                             c.bands_indices, 0.)
            np.testing.assert_allclose(actual[0], expected[0], rtol=1e-12, atol=1e-12)
            if c.mode_resolved:
                np.testing.assert_allclose(actual[1], expected[1], rtol=1e-12, atol=1e-12)
                self.assertTrue(np.any(actual[1]))
            else:
                self.assertIsNone(actual[1])

    def test_realtime_channels_and_long_range_remainder(self):
        c = Model('boltzmann')
        for remainder in (False, True):
            actual, expected = self.run_both(c.dynamics_setup_sparse, c.bands_indices, 0., remainder)
            self.assertGreater(len(actual[2]), 0)
            for key in actual[2].dtype.names:
                if key == 'g2':
                    np.testing.assert_allclose(actual[2][key], expected[2][key], rtol=1e-12, atol=1e-12)
                else:
                    np.testing.assert_array_equal(actual[2][key], expected[2][key])

    def test_spinor_transport_spectra_against_dense(self):
        from qtrans.calculator.epc import _EPCMixin

        c = Model('transport_spectrum')
        c.spinor_mode, c.soc_switch = 'nc', True
        c.cell_cut_list, c.quadrupole_correction = [0, 1], False
        c._epc_cal_element = _EPCMixin._epc_cal_element.__get__(c)
        sparse = {key: (data + 1j * data[::-1], idx, ptr)
                  for key, (data, idx, ptr) in c.grad_mat.items()}
        dense = np.zeros((2, 2, 3, 3, 1, 3), complex)
        for (i, j, atom, axis), data in sparse.items():
            dense[i, j, :, :, atom, axis] = csr_matrix(data, shape=(3, 3)).toarray()
        c.grad_mat, c.epc_cache_mem = dense, 0
        args = c.points, c.points, 1.5
        reference = c.transport_eliashberg_function_cal_epc_iso_dense(*args)
        c.grad_mat = sparse
        for c.epc_cache_mem in (0, 1):
            actual = c.transport_eliashberg_function_cal_epc_iso_sparse(*args)
            for i in (1, 2):
                self.assertGreater(abs(reference[i]).max(), 0.)
                np.testing.assert_allclose(actual[i], reference[i], rtol=1.e-12, atol=1.e-12)

    def test_transport_spectra(self):
        for collinear in (False, True):
            c = Model('transport_spectrum', collinear)
            if collinear:
                method = c.transport_eliashberg_function_cal_epc_iso_collinear_sparse
                dos = [1.5, 2.]
            else:
                method = c.transport_eliashberg_function_cal_epc_iso_sparse
                dos = 1.5
            actual, expected = self.run_both(method, dos)
            for values, ref in zip(actual, expected):
                np.testing.assert_allclose(values, ref, rtol=1e-12, atol=1e-12)
            self.assertTrue(np.any(actual[1]))
            self.assertTrue(np.any(actual[2]))

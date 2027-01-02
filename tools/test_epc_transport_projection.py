"""Compare sparse conductivity and collinear rates with the original C kernels."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from scipy.sparse import csr_matrix

from qtrans.calculator.epc_projection import SparseProjector
from qtrans.calculator.transport.common import _TransportCommonMixin
from qtrans.calculator.transport.scattering import _ScatteringMixin


class TransportModel(_TransportCommonMixin, _ScatteringMixin):
    rank = 0
    rank_size = 1
    comm = MPI.COMM_SELF
    natoms = 1
    norbs = 2
    k_batch_mem = 4
    mode_resolved = read_sparse_grad_mat = True
    soc_switch = is_hole = False
    cal_mode = 'conductivity'
    temperature = .03
    inv_smearq = 60.
    phonon_frequency_cutoff = .01
    e_thr = .022
    ir_indices = np.arange(12) % 4
    graph_data = SimpleNamespace(pos=np.array([[.13, -.02, .1]]))
    nbr_shift_of_cell_sc = np.array([[0., 0., 0.], [.9, .1, 0.]])
    k = np.array([[0., 0., 0.], [.25, 0., 0.], [.5, 0., 0.]])
    q = np.array([[.25, .1, 0.], [.5, .3, 0.], [.75, .2, 0.]])

    def __init__(self, spin):
        self.spinor_mode = spin
        self.efermi = .01 if spin == 'none' else np.array([.01, .02])
        rng = np.random.default_rng(712)

        def gradient():
            result = {}
            for key in [(0, 1, 0, 0), (1, 0, 0, 1), (1, 1, 0, 1)]:
                matrix = csr_matrix(rng.normal(size=(2, 2)))
                result[key] = matrix.data, matrix.indices, matrix.indptr
            return result

        self.grad_mat = gradient() if spin == 'none' else [gradient(), gradient()]
        self.vectors = rng.normal(size=(3, 3, 1, 3)) + 1j * rng.normal(size=(3, 3, 1, 3))
        self.atomic_mass = np.array([2.])

    def _get_kpq_BZ_index(self, points):
        return np.rint(points[:, 0] * 4).astype(int)

    def _elec_cal_torch(self, points):
        x = np.atleast_2d(points)[:, 0]
        # The removed rows change with q. Reusing a local row number as a
        # projection cache key would mix different initial states.
        e = np.where(x == .25, .3, .025 * x)
        energies = np.array([e, e + .028])
        waves = np.exp(1j * x[:, None, None] * np.array([[1., -2.], [3., 4.]]))
        if self.spinor_mode == 'collinear':
            energies = np.vstack([energies, energies + .004])
            waves = np.concatenate([waves, waves.conj()], axis=1)
        return energies, waves

    def _transport_prepare(self, k, q, bands, edge, metal):
        energies, waves = self._elec_cal_torch(k)
        threshold = .045
        if self.spinor_mode == 'collinear':
            energies = energies.reshape(2, 2, len(k))
            waves = waves.reshape(len(k), 2, 2, 2).swapaxes(0, 1)
            threshold = np.array([threshold, .04])
        freq = np.array([[.002, .013, .023], [.004, .012, .027], [.005, .017, .024]])
        return (threshold, [k], energies, waves, None, q, np.array([.1, .3, .6]),
                freq, self.vectors, np.array([True, False, True]))

    def _get_LR_correction_kq(self, q, freq, phvec, matches, *args, **kwargs):
        return np.where(matches, .2 + .3j, 0.j)


class TransportProjectionTest(unittest.TestCase):
    def test_ibte_scattering(self):
        for spin in ('none', 'collinear'):
            with self.subTest(spin=spin):
                model = TransportModel(spin)
                method = (model.scattering_rate_cal_epc_sparse if spin == 'none'
                          else model.scattering_rate_cal_epc_collinear_sparse)
                args = model.k, model.q, np.arange(2), 0.
                projected = []
                original = SparseProjector.args

                def checked_project(*inputs, **kwargs):
                    values = original(*inputs, **kwargs)
                    projected.append(bool(values))
                    return values

                with patch.object(np, 'save') as save:
                    with patch.object(SparseProjector, 'args', return_value=()):
                        reference = method(*args, mob_level='ibte', is_rmp=True)
                    expected_modes = save.call_args.args[1]
                    save.reset_mock()
                    with patch.object(SparseProjector, 'args', checked_project):
                        result = method(*args, mob_level='ibte', is_rmp=True)
                    self.assertGreater(sum(projected), 1)
                    modes = save.call_args.args[1]
                np.testing.assert_allclose(result[0], reference[0], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(modes, expected_modes, rtol=1e-12, atol=1e-12)
                self.assertTrue(np.any(np.isfinite(result[0])))
                self.assertTrue(np.any(np.isinf(result[0])))
                actual_channels = result[-1] if spin == 'collinear' else [result[-1]]
                expected_channels = reference[-1] if spin == 'collinear' else [reference[-1]]
                for actual, expected in zip(actual_channels, expected_channels):
                    self.assertGreater(len(expected), 0)
                    for name in expected.dtype.names:
                        if name == 'trans_prob':
                            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-12, atol=1e-12)
                        else:
                            np.testing.assert_array_equal(actual[name], expected[name])

    def test_shared_mesh_ibte(self):
        model = TransportModel('none')
        model.graph_data = SimpleNamespace(pos=model.graph_data.pos, rec_latt=np.eye(3))
        model._frac2car = lambda p: p
        model.q_size = model.k_size = np.array([4, 1, 1])
        model.bands_indices = np.arange(2)
        model.magnetic_type, model.electron_solver = 'none', 'auto'
        model.apply_correction = model.quadrupole_correction = False
        q = np.array([[0., 0., 0.], [.25, 0., 0.], [.5, 0., 0.]])
        args = model.k, q, model.bands_indices, 0.
        prepared = model._transport_prepare(*args, False)[:-1] + (np.zeros(3, bool),)
        with patch.object(model, '_transport_prepare', return_value=prepared), patch.object(np, 'save') as save:
            model.epc_mesh_reuse = False
            reference = model.scattering_rate_cal_epc_sparse(*args, mob_level='ibte')
            ref_modes = save.call_args.args[1]
            model.epc_mesh_reuse = True
            actual = model.scattering_rate_cal_epc_sparse(*args, mob_level='ibte')
            self.assertLess(model._epc_mesh_stats[1], model._epc_mesh_stats[0])
            self.assertTrue(len(reference[-1]))
            np.testing.assert_allclose(save.call_args.args[1], ref_modes, rtol=1.e-12, atol=1.e-12)
            np.testing.assert_allclose(actual[0], reference[0], rtol=1.e-12, atol=1.e-12)
            for key in reference[-1].dtype.names:
                np.testing.assert_allclose(actual[-1][key], reference[-1][key], rtol=1.e-12, atol=1.e-12)

    def test_complex_soc_scattering(self):
        model = TransportModel('none')
        model.spinor_mode, model.soc_switch = 'nc', True
        model.grad_mat = {key: (data * (1. + .7j), col, ptr)
                          for key, (data, col, ptr) in model.grad_mat.items()}
        args = model.k, model.q, np.arange(2), 0.
        with patch.object(SparseProjector, 'args', return_value=()):
            ref = model.scattering_rate_cal_epc_sparse(*args, mob_level='ibte')
        actual = model.scattering_rate_cal_epc_sparse(*args, mob_level='ibte')
        np.testing.assert_allclose(actual[0], ref[0], rtol=1e-12, atol=1e-12)
        self.assertGreater(len(ref[-1]), 0)
        np.testing.assert_allclose(actual[-1]['trans_prob'], ref[-1]['trans_prob'],
                                   rtol=1e-12, atol=1e-12)

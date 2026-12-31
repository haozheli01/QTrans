"""Regression tests for the electronic solver and calculator band layouts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.linalg import eigh

from qtrans.calculator import QTransCalculator
from qtrans.calculator.electrons import (
    band_energies, band_states, electron_energies, final_states, point_states,
)
from qtrans.config import apply_defaults
from qtrans.core.defaults import calculator_default_parameters
from qtrans.core.errors import InputParameterError
from qtrans.numerics.electronic import FourierMatrices
from qtrans.numerics.sparse import build_reciprocal_from_sparseMat


def model(n=32):
    c = QTransCalculator.__new__(QTransCalculator)
    apply_defaults(c, calculator_default_parameters)
    c.spinor_mode, c.norbs, c.rank = 'none', n, 1
    rng = np.random.default_rng(123)
    h = rng.normal(size=(n, n)) / n
    s = h / n
    c.graph_data = SimpleNamespace(
        H_cell=np.stack([np.diag(np.arange(n, dtype=float)), h, h.T]),
        S_cell=np.stack([np.eye(n), s, s.T]),
        nbr_shift_of_cell=np.array([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.]]))
    return c


class ElectronicTest(unittest.TestCase):
    def setUp(self):
        self.c = model()
        self.k = np.random.default_rng(42).uniform(-1, 1, (17, 3))

    def test_default_and_legacy(self):
        c = self.c
        self.assertEqual(c.electron_solver, 'auto')
        c._parse_input_optional({'advanced': {'electron_solver': 'Legacy'}}, 'advanced')
        c._initial_advanced()
        self.assertEqual(c.electron_solver, 'legacy')
        for x, y in zip(c._elec_cal_torch(self.k), c._elec_cal_legacy(self.k)):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(hasattr(c, '_fourier_matrices'))
        for bad in ('fast', None, 1, True):
            c.electron_solver = bad
            with self.assertRaises(InputParameterError):
                c._initial_advanced()

    def test_full_partial_repeated_and_energy_only(self):
        c, k = self.c, self.k
        graph = c.graph_data
        e0, v0 = c._elec_cal_legacy(k)
        h, s = [build_reciprocal_from_sparseMat(a, k, graph.nbr_shift_of_cell)
                for a in (graph.H_cell, graph.S_cell)]
        for bands in (np.arange(c.norbs), [5, 3, 5], [0], [31], [31, 1]):
            e, v = band_states(c, k, bands)
            self.assertEqual(v.shape, (len(k), len(bands), c.norbs))
            np.testing.assert_allclose(e, e0[bands], atol=1.e-12, rtol=0)
            np.testing.assert_allclose(electron_energies(c, k, bands), e, atol=1.e-12, rtol=0)
            vec = v.swapaxes(1, 2)
            residual = h @ vec - (s @ vec) * e.T[:, None, :]
            self.assertLess(abs(residual).max(), 1.e-12)
            overlap = v0[:, bands].conj() @ s @ vec
            np.testing.assert_allclose(abs(overlap), np.equal.outer(bands, bands)[None]
                                       * np.ones_like(overlap.real), atol=1.e-11, rtol=0)

    def test_drivers(self):
        with patch('qtrans.numerics.electronic.eigh', wraps=eigh) as f:
            e, v = self.c._elec_cal_torch(self.k[0], bands=[5], values_only=True)
            self.assertIsNone(v)
            self.assertEqual(e.shape, (1, 1))
            self.assertEqual(f.call_args.kwargs['subset_by_index'], (5, 5))
            self.assertTrue(f.call_args.kwargs['eigvals_only'])
            point_states(self.c, self.k[0], [4, 6])
            self.assertEqual(f.call_args.kwargs['subset_by_index'], (3, 7))
            self.c._elec_cal_torch(self.k[0])
            self.assertEqual(f.call_args.kwargs['driver'], 'gvd')

    def test_pomega_uses_energies_only(self):
        c = self.c
        c.cal_mode = 'pomega'
        bands = np.array([4, 3])
        with patch('qtrans.numerics.electronic.eigh', wraps=eigh) as solve:
            for grid in (self.k[:1], self.k[:0]):
                energies, waves, velocities, speed = c._compute_electron_properties(
                    grid, bands, None, len(bands))
                self.assertEqual(energies.shape, (2, len(grid)))
                self.assertEqual((waves, velocities, speed), (None, None, None))
            solve.assert_called_once()
            self.assertTrue(solve.call_args.kwargs['eigvals_only'])
            self.assertEqual(solve.call_args.kwargs['subset_by_index'], (3, 4))

    def test_empty_and_invalid(self):
        c = self.c
        for k, bands, shape in [(self.k[:0], [1], (0, 1, 32)), (self.k, [], (17, 0, 32))]:
            e, v = band_states(c, k, bands)
            self.assertEqual(v.shape, shape)
            self.assertEqual(e.shape, shape[1::-1])
        for bad in [[-1], [32], [1.5], [True], [[1]]]:
            with self.assertRaises((ValueError, IndexError)):
                band_states(c, self.k, bad)
        with self.assertRaises(ValueError):
            electron_energies(c, [0., np.nan, 0.])
        c.graph_data.S_cell[0] *= -1
        with self.assertRaises(np.linalg.LinAlgError):
            electron_energies(c, self.k)

    def test_boundary_degeneracy(self):
        c = self.c
        c.graph_data.S_cell[1:] = 0.
        c.graph_data.H_cell[1:] = 0.
        c.graph_data.H_cell[0, 5, 5] = 4. + 1.e-8
        with patch.object(c, '_elec_cal_legacy', wraps=c._elec_cal_legacy) as old:
            point_states(c, self.k[0], [3, 4])
            point_states(c, self.k[0], [5])
            point_states(c, self.k[0], [2, 6])
            self.assertEqual(old.call_count, 2)

    def test_sparse_assembly_and_cache(self):
        c = self.c
        graph = c.graph_data
        for a in (graph.H_cell, graph.S_cell):
            a[1:] = 0.
        graph.H_cell[1, 0, 0] = graph.H_cell[2, 0, 0] = 1.e-18
        m = FourierMatrices(graph, 1024**2)
        m.consider_sparse = True
        c._fourier_matrices, c.k_batch_mem = m, 1
        e = electron_energies(c, self.k, [0])
        self.assertTrue(m.sparse)
        self.assertEqual(m.coefficients[0].nnz, 33)
        self.assertLess(m.cache_bytes, m.budget)
        self.assertIs(c._fourier_matrices, m)
        graph.H_cell = graph.H_cell.copy()
        graph.H_cell[0, 0, 0] += 0.5
        np.testing.assert_allclose(electron_energies(c, self.k, [0]), e + 0.5)
        self.assertIsNot(c._fourier_matrices, m)
        m = FourierMatrices(graph, 1)
        m._prepare()
        self.assertFalse(m.sparse)
        self.assertEqual(len(list(m.blocks(self.k, graph.nbr_shift_of_cell))), len(self.k))

    def test_asymmetric_and_nonfinite(self):
        c = self.c
        c.graph_data.H_cell[0, 0, 6] += 1.e-6
        e0, v0 = c._elec_cal_legacy(self.k)
        bands = [5, 6]
        with patch('qtrans.numerics.electronic.eigh') as direct:
            e, v = band_states(c, self.k, bands)
            np.testing.assert_allclose(e, e0[bands], rtol=0, atol=1.e-12)
            np.testing.assert_allclose(np.abs(v), np.abs(v0[:, bands]), atol=1.e-11)
            np.testing.assert_allclose(electron_energies(c, self.k), e0, atol=1.e-12)
            direct.assert_not_called()
        for a in (c.graph_data.H_cell, c.graph_data.S_cell):
            saved = a[1, 0, 1]
            a[1, 0, 1] = np.nan
            with self.assertRaises(ValueError):
                electron_energies(c, self.k)
            a[1, 0, 1] = saved

    def test_collinear_channels(self):
        c, k = self.c, self.k
        g = c.graph_data
        c.spinor_mode = 'collinear'
        g.H_cell = np.stack([g.H_cell, 2 * g.H_cell])
        e0, v0 = c._elec_cal_legacy(k)
        bands = np.array([3, 1])
        with patch.object(c, '_elec_cal_legacy', wraps=c._elec_cal_legacy) as old:
            e, v = band_states(c, k, bands)
            np.testing.assert_allclose(e, band_energies(c, k, bands), atol=1.e-12, rtol=0)
            for spin in range(2):
                ids = bands + spin * c.norbs
                np.testing.assert_allclose(e[spin], e0[ids], atol=1.e-12, rtol=0)
                np.testing.assert_allclose(abs(v[spin]), abs(v0[:, ids]), atol=1.e-11, rtol=0)
            for ids in ([35, 1, 63, 35, 0], [32], [31], np.arange(64)):
                w, u = c._elec_cal_torch(k, bands=ids)
                np.testing.assert_allclose(w, e0[ids], atol=1.e-12, rtol=0)
                np.testing.assert_allclose(abs(u), abs(v0[:, ids]), atol=1.e-11, rtol=0)
            old.assert_not_called()

    def test_final_states_keep_q_order(self):
        c, k, q = self.c, self.k[0], self.k
        c.spinor_mode, c.k_batch_mem = 'collinear', 1
        c.graph_data.H_cell = np.stack([c.graph_data.H_cell, 2 * c.graph_data.H_cell])
        bands = np.array([3, 1])
        expected = band_states(c, k + q, bands)
        with patch.object(c, '_elec_cal_torch', wraps=c._elec_cal_torch) as solve:
            states = list(final_states(c, k, q, bands))
            self.assertEqual([len(call.args[0]) for call in solve.call_args_list], [16, 1])
            self.assertEqual(list(final_states(c, k, q[:0], bands)), [])
        for i, (e, v) in enumerate(states):
            np.testing.assert_allclose(e, expected[0][..., i], rtol=0, atol=1.e-12)
            np.testing.assert_allclose(abs(v), abs(expected[1][:, i]), rtol=0, atol=1.e-11)

    def test_collinear_gap_is_channel_local(self):
        c, k = self.c, self.k[:1]
        g = c.graph_data
        c.spinor_mode = 'collinear'
        g.H_cell = np.stack([g.H_cell, g.H_cell])
        g.H_cell[:, 1:] = 0.
        g.S_cell[1:] = 0.
        g.H_cell[1, 0, 6, 6] = 5.
        with patch.object(c, '_elec_cal_legacy', wraps=c._elec_cal_legacy) as old:
            band_states(c, k, [2])
            c._elec_cal_torch(k, bands=[5])
            old.assert_not_called()
            band_states(c, k, [5])
            old.assert_called_once()

    def test_mixed_spinors(self):
        c, k = self.c, self.k
        c.spinor_mode = 'nc'
        g = c.graph_data
        n = c.norbs
        c.norbs *= 2
        h = np.kron(np.eye(2), g.H_cell).astype(complex)
        h[0, n:, n:] += .3 * np.eye(n)
        h[0, :n, n:] = (.2 + .05j) * np.eye(n)
        h[0, n:, :n] = h[0, :n, n:].conj().T
        h[1, 2, n + 5] = .07j
        h[2, n + 5, 2] = -.07j
        g.H_cell = h
        e0, v0 = c._elec_cal_legacy(k)
        hk = build_reciprocal_from_sparseMat(h, k, g.nbr_shift_of_cell)
        sk = np.kron(np.eye(2), build_reciprocal_from_sparseMat(g.S_cell, k, g.nbr_shift_of_cell))
        with patch.object(c, '_elec_cal_legacy', wraps=c._elec_cal_legacy) as old:
            for bands in ([5, 3, 5], [0, 63], np.arange(64)):
                e, v = band_states(c, k, bands)
                np.testing.assert_allclose(e, e0[bands], atol=1.e-12, rtol=0)
                np.testing.assert_allclose(electron_energies(c, k, bands), e, atol=1.e-12, rtol=0)
                vec = v.swapaxes(1, 2)
                residual = hk @ vec - (sk @ vec) * e.T[:, None, :]
                self.assertLess(abs(residual).max(), 1.e-12)
                overlap = v0[:, bands].conj() @ sk @ vec
                np.testing.assert_allclose(abs(overlap), np.equal.outer(bands, bands)[None]
                                           * np.ones_like(overlap.real), atol=1.e-11, rtol=0)
            old.assert_not_called()

    def test_spinor_doublet_and_complex_csr(self):
        c, k = self.c, self.k
        g = c.graph_data
        c.spinor_mode = 'nc'
        c.norbs *= 2
        g.S_cell[1:] = 0.
        g.H_cell[1:] = 0.
        h = np.kron(np.eye(2), g.H_cell).astype(complex)
        h[0, 2, 3] = h[0, 35, 34] = .2j
        h[0, 3, 2] = h[0, 34, 35] = -.2j
        g.H_cell = h
        e0, v0 = c._elec_cal_legacy(k)
        c._fourier_matrices = FourierMatrices(g, c.k_batch_mem * 1024**2)
        c._fourier_matrices.consider_sparse = True
        with patch.object(c, '_elec_cal_legacy', wraps=c._elec_cal_legacy) as old:
            np.testing.assert_allclose(electron_energies(c, k, [4]), e0[[4]], atol=1.e-12, rtol=0)
            self.assertTrue(c._fourier_matrices.sparse)
            old.assert_not_called()
            with patch('qtrans.numerics.electronic.eigh', wraps=eigh) as direct:
                e, v = band_states(c, k, [4])
                self.assertEqual(direct.call_count, 2)
            np.testing.assert_array_equal(e, e0[[4]])
            np.testing.assert_array_equal(v, v0[:, [4]])
            self.assertEqual(old.call_count, len(k))
            # This choice must not leak to the next energy-only request.
            electron_energies(c, k, [4])
            self.assertEqual(old.call_count, len(k))


if __name__ == '__main__':
    unittest.main()

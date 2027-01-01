"""Regression tests for job-local electron reuse and bounded phonon blocks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from qtrans.calculator.electrons import band_states, electron_energies, window_states
from qtrans.calculator.phonons import _PhononKernelMixin
from qtrans.core.constants import QTcts
from qtrans.core.electron_cache import electron_cache, window_candidates
from qtrans.core.errors import InputParameterError
from qtrans.core.timing import JobTimer, section
if __package__:
    from .test_electronic import model
else:
    from test_electronic import model


class ReuseTest(unittest.TestCase):
    def setUp(self):
        self.c = model()
        self.c._timer = JobTimer(None)
        self.c.electron_cache_mem = 1
        self.k = np.random.default_rng(21).random((4, 3))
        self.bands = np.array([4, 1, 4])

    def test_electronic_timing_counts_blocks_and_skips_hits(self):
        timer = self.c._timer
        with timer.active():
            band_states(self.c, self.k, self.bands)
            band_states(self.c, self.k, self.bands)
        self.assertEqual(timer.records["Electron", "electronic_states"][1], 2)
        for name in ("assemble_hs", "solve_blocks"):
            self.assertEqual(timer.records["Electron", name][1], 1)

    def test_serial_collective_helper(self):
        timer = self.c._timer
        with timer.active(), section("MPI", "collect"):
            with section("IO", "write"):
                pass
        self.assertEqual(list(timer.records), [("IO", "write")])

    def test_copy_order_and_exact_keys(self):
        c, k, b = self.c, self.k, self.bands
        e, v = band_states(c, k[[0, 1, 0]], b)
        ref = e.copy(), v.copy()
        e.fill(0)
        v.fill(0)
        for x, y in zip(band_states(c, k[[1, 0]], b), (ref[0][:, [1, 0]], ref[1][[1, 0]])):
            np.testing.assert_array_equal(x, y)
        stats = electron_cache(c).stats
        self.assertEqual((stats.duplicates, stats.hits), (1, 2))
        other = k[0].copy()
        other[0] = np.nextafter(other[0], 1.)
        band_states(c, np.array([other, k[0], k[0]+[1., 0., 0.]]), b)
        band_states(c, k[0], b[::-1][:2])
        self.assertEqual(stats.hits, 3)
        c.graph_data.H_cell = 2 * c.graph_data.H_cell
        en, _ = band_states(c, k[0], b)
        np.testing.assert_allclose(en, 2 * ref[0][:, :1], atol=1.e-12)
        self.assertEqual(electron_cache(c).stats.hits, 0)

    def test_eviction_and_disable(self):
        c = self.c
        cache = electron_cache(c)
        cache.states.budget = 3000
        band_states(c, self.k, self.bands)
        self.assertEqual(cache.stats.evictions, 3)
        self.assertLessEqual(cache.stats.peak_bytes, 1024**2)
        self.assertEqual(window_candidates(c, self.k, self.bands, 9., 10.).size, 0)
        c.electron_cache_mem = 0
        self.assertIsNone(electron_cache(c))
        np.testing.assert_array_equal(window_candidates(c, self.k, self.bands, 9., 10.), np.arange(4))
        c.electron_cache_mem = -1
        with self.assertRaises(InputParameterError):
            c._initial_advanced()

    def test_energy_only_and_original_indices(self):
        c, k = self.c, self.k
        c.bands_indices = self.bands
        electron_energies(c, k[:2])
        self.assertEqual(electron_cache(c).stats.requests, 0)
        states = list(window_states(c, np.zeros(3), k, self.bands, 8., 10.))
        self.assertEqual([i for i, _ in states], [2, 3])
        self.assertEqual(electron_cache(c).stats.screened, 2)
        self.assertEqual(electron_cache(c).stats.requests, 2)
        edge = states[0][1][0][0] + 1.e-9
        self.assertEqual(window_candidates(c, k[2:3], self.bands, edge, edge).size, 1)

    def test_collinear_and_spinor(self):
        c, k = self.c, self.k
        h = c.graph_data.H_cell
        c.spinor_mode = 'collinear'
        c.graph_data.H_cell = np.stack([h, 3*h])
        e, v = band_states(c, k, [3])
        np.testing.assert_array_equal(window_candidates(c, k, [3], [6., 8.], [7., 10.]), np.arange(4))
        self.assertEqual(window_candidates(c, k, [3], [6., 3.], [7., 4.]).size, 0)
        np.testing.assert_array_equal(band_states(c, k, [3])[1], v)
        c.spinor_mode = 'nc'
        c.norbs *= 2
        c.graph_data.H_cell = np.kron(np.eye(2), h).astype(complex)
        first = band_states(c, k, [2, 3])
        with patch.object(c, '_elec_cal_legacy', side_effect=AssertionError):
            for x, y in zip(first, band_states(c, k, [2, 3])):
                np.testing.assert_array_equal(x, y)
        self.assertEqual(electron_cache(c).stats.hits, 4)


class Matrix:
    def __init__(self):
        self.data = np.zeros((3, 3), complex)
        self.calls = 0

    def run(self, q):
        self.calls += 1
        self.data[:] = np.diag([-1., 0., 1. + q[0]])
        self.data[0, 2] = 1j*q[1]
        self.data[2, 0] = -1j*q[1]

    @property
    def dynamical_matrix(self):
        return self.data


class PhononTest(unittest.TestCase):
    def test_signed_modes_and_buffer_reuse(self):
        c = _PhononKernelMixin()
        c.natoms = 1
        dm = Matrix()
        c.phonon = SimpleNamespace(dynamical_matrix=dm)
        q = np.random.default_rng(33).random((7, 3))
        timer = JobTimer(None)
        with timer.active(), patch('qtrans.calculator.phonons._WORK_BYTES', 576):
            f, v = c._phonon_cal(q)
        self.assertEqual(dm.calls, 7)
        for name in ("dynamical_matrices", "diagonalize_blocks"):
            self.assertEqual(timer.records["Phonon", name][1], 4)
        with patch('numpy.linalg.eigh', wraps=np.linalg.eigh) as fallback:
            only, no_vec = c._phonon_cal(q, values_only=True)
            self.assertEqual(fallback.call_count, len(q))
        self.assertIsNone(no_vec)
        np.testing.assert_allclose(f, only, atol=1.e-12)
        self.assertTrue((f[:, 0] < 0.).all())
        for point, freq, vec in zip(q, f, v):
            dm.run(point)
            w = np.sign(freq) * (freq / QTcts.PHONOPYtoHARTREE)**2
            np.testing.assert_allclose(dm.data @ vec.T, vec.T * w, atol=1.e-12)
        self.assertEqual(c._phonon_cal(q[:0])[1].shape, (0, 3, 3))
        c.phonon = SimpleNamespace(get_dynamical_matrix_at_q=lambda point: np.eye(3))
        with patch('numpy.linalg.eigh', side_effect=AssertionError):
            np.testing.assert_allclose(c._phonon_cal(q, values_only=True)[0], QTcts.PHONOPYtoHARTREE)

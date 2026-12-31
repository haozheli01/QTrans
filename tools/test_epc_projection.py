"""Sparse EPC path regressions. Run against a freshly built qtrans._native."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from qtrans.calculator.epc import _EPCMixin
from qtrans.extensions import epc_project_initial_sparse, prepare_sparse_grad_cache


def blocks(rng):
    gradient = {}
    for key in [(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 1, 2), (2, 1, 1, 1)]:
        matrix = rng.normal(size=(4, 4))
        matrix[abs(matrix) < 0.7] = 0
        csr = csr_matrix(matrix)
        gradient[key] = (csr.data, csr.indices, csr.indptr)
    return gradient


class Model(_EPCMixin):
    natoms = 2
    norbs = 4
    k_batch_mem = 1
    epc_cache_mem = 1
    graph_data = SimpleNamespace(pos=np.array([[0., 0., 0.], [.3, .4, .1]]))
    nbr_shift_of_cell_sc = np.array([[0., 0., 0.], [1., .1, 0.], [0., -1., .2]])
    atomic_mass = np.array([1., 2.])
    phonon_frequency_cutoff = .02
    apply_correction = quadrupole_correction = system_2D = False
    LRC_taylor_order = 1
    q_cut = .3

    def __init__(self, spin='none'):
        self.spinor_mode = spin
        rng = np.random.default_rng(315)
        self.grad_mat = blocks(rng)
        rows = self.norbs
        if spin == 'collinear':
            self.grad_mat = [self.grad_mat, blocks(rng)]
            rows *= 2
        self.waves = rng.normal(size=(rows, 4)) + 1j * rng.normal(size=(rows, 4))
        self.vectors = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))

    def _frac2car(self, points):
        return points.reshape(-1, 3)

    def _elec_cal_torch(self, k):
        waves = self.waves + k[0] * self.waves.conj()
        return np.arange(len(waves))[:, None], waves[None]

    def _phonon_cal(self, q):
        w = np.array([0., .01, .02, .03, -.04, .04])
        return np.tile(w, (len(q), 1)), np.tile(self.vectors, (len(q), 1, 1))

    def _get_LR_correction_2D(self, pair, k, q, factors, vectors):
        return (1. + 2.j) * pair.sum() * np.sum(factors[:, None] * vectors)

    def _get_LR_correction_3D(self, pair, k, q, factors, vectors, order):
        return order * 1j * self._get_LR_correction_2D(pair, k, q, factors, vectors)


class ProjectionTest(unittest.TestCase):
    k = np.array([.45, .01, -.2])
    q = np.array([[0., 0., 0.], [1.e-8, 0., 0.], [.1, .2, 0.], [.4, .1, .2]])
    bands = (np.array([3, 0]), np.array([2, 1, 3]))

    def test_path_output_reuses_signed_frequencies(self):
        from qtrans.calculator.workflows.epc import _EPCPlotMixin
        for spin in ('none', 'collinear', 'nc'):
            c = Model(spin)
            c.rank, c.rank_size, c.comm = 0, 1, None
            c.high_symmetry_k_vecs, c.epc_path_fix_k = self.q, self.k
            c.dispersion_select_index = self.bands
            c.epc_grid_mode, c.read_sparse_grad_mat = False, True
            freq, _ = c._phonon_cal(self.q)
            expected = c.epc_cal_path(self.k, self.q, *self.bands, is_sparse=True)
            with patch.object(c, '_phonon_cal', wraps=c._phonon_cal) as phonons, \
                    patch.object(c, '_output_dispersion', create=True) as output:
                _EPCPlotMixin.plot_epc(c)
                phonons.assert_called_once()
                np.testing.assert_array_equal(output.call_args.args[0], expected)
                np.testing.assert_array_equal(output.call_args.kwargs['epc_frequencies'], freq)

    def test_complex_initial_projection(self):
        rng = np.random.default_rng(21)
        gradient = blocks(rng)
        x = rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))
        expected = np.zeros((2, 3, 4, 6), complex)
        for (i, j, atom, direction), data in gradient.items():
            matrix = csr_matrix(data, shape=(4, 4)).toarray()
            expected[:, i, :, 3 * atom + direction] += x[:, j] @ matrix.T
        cache = prepare_sparse_grad_cache(gradient)
        np.testing.assert_allclose(epc_project_initial_sparse(cache, x, 2), expected, atol=1e-14)
        np.testing.assert_array_equal(epc_project_initial_sparse(prepare_sparse_grad_cache({}), x, 2), 0)
        for invalid, atoms in [(x, 1), (x.real.copy(), 2), (x[:, ::-1], 2),
                               (x[:1, :1], 2), (np.zeros((2, 3, 3), complex), 2)]:
            with self.assertRaises(ValueError):
                epc_project_initial_sparse(cache, invalid, atoms)

    def test_path_against_pair_kernel(self):
        for spin in ('none', 'collinear', 'nc'):
            for correction in ('off', '2D', '3D'):
                for symm in (True, False):
                    with self.subTest(spin=spin, correction=correction, symm=symm):
                        c = Model(spin)
                        c.apply_correction = c.system_2D = correction == '2D'
                        c.quadrupole_correction = correction == '3D'
                        with patch('qtrans.calculator.epc.epc_project_initial_sparse',
                                   wraps=epc_project_initial_sparse) as project:
                            actual = c.epc_cal_path(self.k, self.q, *self.bands, symm, True)
                            self.assertEqual(project.call_count, 2 if spin == 'collinear' else 1)
                            c.epc_cache_mem = 0
                            reference = c.epc_cal_path(self.k, self.q, *self.bands, symm, True)
                            self.assertEqual(project.call_count, 2 if spin == 'collinear' else 1)
                        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-13)
                        np.testing.assert_array_equal(actual[..., :2, :, :, :], 0)
                        np.testing.assert_array_equal(actual[..., :2], 0)
                        self.assertTrue(np.any(actual[..., 2] > 0))

    def test_reuse_only_k_independent_data(self):
        c = Model()
        with patch.object(c, '_phonon_cal', wraps=c._phonon_cal) as phonons:
            prepared = c._prepare_epc_path(self.q, 2, True)
            results = [c.epc_cal_path(k, self.q, *self.bands, is_sparse=True, _prepared=prepared)
                       for k in (self.k, -self.k)]
            self.assertEqual(phonons.call_count, 1)
        self.assertFalse(np.allclose(*results))
        for k, actual in zip((self.k, -self.k), results):
            c.epc_cache_mem = 0
            np.testing.assert_allclose(actual, c.epc_cal_path(k, self.q, *self.bands, is_sparse=True),
                                       rtol=1e-12, atol=1e-13)

    def test_spinor_path_against_direct_dense_sum(self):
        from qtrans.core.timing import JobTimer
        c = Model('nc')
        c.phonon_frequency_cutoff = .015
        c.cell_cut_list = [0, 1, 2]
        rng = np.random.default_rng(135)
        gradient = {}
        dense = np.zeros((3, 3, 4, 4, 2, 3), complex)
        for key, (data, indices, ptr) in c.grad_mat.items():
            i, j, atom, axis = key
            gradient[key] = (data + 1j * rng.normal(size=len(data)), indices, ptr)
            dense[i, j, :, :, atom, axis] = csr_matrix(gradient[key], shape=(4, 4)).toarray()
        for correction in ('off', '2D', '3D'):
            c.apply_correction = c.system_2D = correction == '2D'
            c.quadrupole_correction = correction == '3D'
            c.grad_mat, c.epc_cache_mem = dense, 0
            expected = c.epc_cal_path(self.k, self.q, *self.bands, False, False)
            self.assertGreater(expected.max(), 0.)
            c.grad_mat = gradient
            for budget in (0, 1):
                c._timer = JobTimer(None)
                c.epc_cache_mem = budget
                actual = c.epc_cal_path(self.k, self.q, *self.bands, False, True)
                np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-13)
                stats = c._timer.epc_cache
                self.assertEqual((stats.path_builds, stats.path_uses), (2 * budget, 4 * budget))
                self.assertEqual(stats.budget_fallbacks, 1 - budget)

    def test_dense_cut_cells_and_complex_gradients(self):
        for spin in ('none', 'nc', 'collinear'):
            c = Model(spin)
            c.cell_cut_list = [0, 2]
            rng = np.random.default_rng(62)
            g = rng.normal(size=(2, 2, 4, 4, 2, 3))
            if spin == 'nc':
                g = g + 1j * rng.normal(size=g.shape)
            c.grad_mat = np.stack([g, 2*g]) if spin == 'collinear' else g
            c.quadrupole_correction = True
            expected = c.epc_cal_path(self.k, self.q, *self.bands)
            c.epc_cache_mem = 0
            ref = c.epc_cal_path(self.k, self.q, *self.bands)
            np.testing.assert_allclose(expected, ref, rtol=1e-12, atol=1e-13)

    def test_filtered_state_cache_and_budget(self):
        from qtrans.calculator.epc_projection import SparseProjector
        c = Model()
        phase = np.exp(2j*np.pi * (c.nbr_shift_of_cell_sc @ self.k))
        freq, vec = c._phonon_cal(self.q)
        p = SparseProjector(c, c.grad_mat)
        waves = c.waves[:2]
        mask = np.zeros((2, 2, 6), bool)
        mask[1, 0, 3] = mask[0, 1, 2] = True
        args = (5, phase, phase, waves, waves, freq[1], vec[1].reshape(6,2,3))
        with patch('qtrans.calculator.epc_projection.epc_project_initial_sparse',
                   wraps=epc_project_initial_sparse) as apply:
            out, = p.args(*args, final=[True, False], matches=mask)
            self.assertEqual(set(p.states), {(5, 1)})
            np.testing.assert_array_equal(out[0], 0.)
            p.args(*args, matches=mask)
            p.args(*args, matches=mask)
            self.assertEqual(apply.call_count, 2)
        c.epc_cache_mem = 0
        self.assertEqual(SparseProjector(c, c.grad_mat).args(*args), ())


class ProjectionBudgetTest(unittest.TestCase):
    def test_independent_budgets_and_validation(self):
        from qtrans.calculator import QTransCalculator
        from qtrans.calculator.epc_projection import SparseProjector
        from qtrans.config import apply_defaults
        from qtrans.core.batch import get_k_batch_size
        from qtrans.core.defaults import calculator_default_parameters
        from qtrans.core.errors import InputParameterError

        c = QTransCalculator.__new__(QTransCalculator)
        apply_defaults(c, calculator_default_parameters)
        c.norbs, c.rank, c.atomic_mass = 374, 1, np.ones(12)
        self.assertEqual((c.k_batch_mem, c.epc_cache_mem), (256, 256))
        c._parse_input_optional({'advanced': {'epc_cache_mem': 512}}, 'advanced')
        c._initial_advanced()
        self.assertEqual(get_k_batch_size(c), 119)
        self.assertEqual(SparseProjector(c, {}).budget, 512 * 1024**2)
        c.k_batch_mem = 512
        self.assertEqual(get_k_batch_size(c), 239)
        self.assertEqual(SparseProjector(c, {}).budget, 512 * 1024**2)
        for bad in (-1, True, 1.5, '256', None):
            c.epc_cache_mem = bad
            with self.assertRaises(InputParameterError):
                c._initial_advanced()
        c.epc_cache_mem = 0
        c._initial_advanced()
        self.assertFalse(SparseProjector(c, {}).enabled)

    def test_sparse_capacity_misses_and_fallback(self):
        from qtrans.calculator.epc_projection import SparseProjector
        c = Model()
        # 1000 cells make one state fit in half of 1 MiB and two in half of 2 MiB.
        phase = np.ones((1, 1000), complex)
        freq, vec = c._phonon_cal(ProjectionTest.q)
        args = ([0], phase, phase, c.waves[None, :2], c.waves[None, :2],
                freq[0], vec[0].reshape(6, 2, 3))
        for budget, expected in [(1, (1, 3, 2)), (2, (2, 2, 0))]:
            c.epc_cache_mem = budget
            p = SparseProjector(c, c.grad_mat)
            one, = p.args(*args)
            two, = p.args(*args)
            np.testing.assert_array_equal(one, two)
            stats = p.stats
            self.assertEqual((stats.hits, stats.misses, stats.uncached), expected)
            self.assertEqual(stats.peak_bytes, budget * 1000 * 4 * 6 * 16)
            self.assertEqual(stats.capacity, budget)
        c.epc_cache_mem = 0
        p = SparseProjector(c, c.grad_mat)
        self.assertEqual(p.args(*args), ())
        self.assertEqual(p.stats.budget_fallbacks, 1)
        self.assertEqual(p.stats.misses, 0)

    def test_sparse_spin_and_path_accounting(self):
        from qtrans.calculator.epc_projection import SparseProjector
        from qtrans.core.timing import JobTimer
        c = Model('collinear')
        c._timer = JobTimer(None)
        phase = np.ones(3, complex)
        freq, vec = c._phonon_cal(ProjectionTest.q)
        for p in SparseProjector.for_spins(c):
            p.args(0, phase, phase, c.waves[:2], c.waves[:1],
                   freq[0], vec[0].reshape(6, 2, 3))
        self.assertEqual(c._timer.epc_cache.peak_states, 4)
        self.assertEqual(c._timer.epc_cache.peak_bytes, 4 * 3 * 4 * 6 * 16)
        c._timer = JobTimer(None)
        c.epc_cal_path(ProjectionTest.k, ProjectionTest.q, *ProjectionTest.bands, is_sparse=True)
        s = c._timer.epc_cache
        self.assertEqual((s.path_builds, s.path_uses), (4, 8))
        self.assertEqual(s.hits + s.misses, 0)

    def test_dense_counts(self):
        from qtrans.core.timing import JobTimer
        c = Model()
        c._timer = JobTimer(None)
        c.cell_cut_list = [0, 2]
        c.grad_mat = np.ones((2, 2, 4, 4, 2, 3))
        c.epc_cal_path(ProjectionTest.k, ProjectionTest.q, *ProjectionTest.bands)
        s = c._timer.epc_cache
        self.assertEqual((s.hits, s.misses, s.peak_states), (10, 2, 2))
        self.assertEqual(s.peak_bytes, 2 * 2 * 4 * 6 * 16)

    def test_rank_weighting(self):
        from qtrans.core.epc_cache import CacheStats, summarize_cache
        a = CacheStats(256, hits=1, misses=3, peak_bytes=100)
        b = CacheStats(256, hits=9, misses=7, peak_bytes=200)
        result = summarize_cache([a, b])
        self.assertEqual(result['peak_bytes'], 200)
        self.assertEqual(result['hit_rate'], .5)
        self.assertIsNone(summarize_cache([CacheStats(0)])['hit_rate'])

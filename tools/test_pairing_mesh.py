"""Run serially or under MPI. No electronic structure files required."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from mpi4py import MPI

from qtrans.calculator import epc_mesh as pm
from qtrans.calculator.superconductivity.pairing_mesh import pairing_selection
from qtrans.parallel.mpi import get_q_rank_index_parts

COMM = MPI.COMM_WORLD


class AddressTest(unittest.TestCase):
    def test_input(self):
        from qtrans.calculator import QTransCalculator
        from qtrans.config import apply_defaults
        from qtrans.core.defaults import calculator_default_parameters
        from qtrans.core.errors import InputParameterError

        for value in (True, False, 'False', 0, None):
            calc = QTransCalculator.__new__(QTransCalculator)
            apply_defaults(calc, calculator_default_parameters)
            self.assertIs(calc.pairing_mesh_reuse, True)
            calc.rank = 0
            calc._parse_input_optional(
                {'superconductivity': {'pairing_mesh_reuse': value}}, 'superconductivity')
            if isinstance(value, bool):
                calc._initial_superconductivity()
                self.assertIs(calc.pairing_mesh_reuse, value)
            else:
                with self.assertRaises(InputParameterError):
                    calc._initial_superconductivity()

    def test_screening_margin(self):
        x = np.zeros((1, 3))
        y = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]) / 4
        mesh = pm.MeshAddresses.build([3]*3, [4]*3, x, y)
        calc = SimpleNamespace(_frac2car=lambda a: a, efermi=.2, e_thr=.1, bands_indices=[0])
        keys = mesh.initial[0] + mesh.phonon
        values = np.array([[.3, .1 - pm.SCREEN_MARGIN/2, .3 + 2*pm.SCREEN_MARGIN]])
        with patch.object(pm, 'electron_energies', return_value=values):
            mask, table = pm._candidates(calc, mesh, keys, pairing_selection(calc), 3)
            np.testing.assert_array_equal(mask, [True, True, False])
            self.assertIsNone(table)

    def test_unwrapped_anisotropic(self):
        k = np.array([6, 4, 1])
        q = np.array([4, 3, 1])
        x = np.array([[3, 0, 0], [0, 0, 0], [-1, 2, 0]]) / k
        y = np.array([[2, 0, 0], [0, 0, 0], [-1, 1, 0]]) / q
        m = pm.MeshAddresses.build(k, q, x, y)
        keys = m.initial[:, None] + m.phonon
        self.assertNotEqual(keys[0, 0], keys[1, 1])  # G and Gamma
        self.assertEqual(keys[0, 1], keys[1, 0])
        self.assertEqual(m.residue[0], m.residue[1])
        addr = m.unpack(keys.ravel()) / m.denominator
        np.testing.assert_allclose(addr, (x[:, None] + y).reshape(-1, 3), atol=1e-15)
        self.assertIsNone(pm.MeshAddresses.build(k, q, x + .0001, y))
        groups = list(m.groups(1))
        self.assertEqual(sorted(map(len, groups)), [1, 2])
        self.assertEqual([a.tolist() for a in pm.projection_tiles(
            np.arange(5), [1, 2, 3, 1, 1], 2)], [[0], [1], [2], [3, 4]])

    def test_aligned_lookup(self):
        k = np.array([4, 6, 2])
        q = np.array([2, 3, 1])
        x = np.array([[2, -2, 1], [-1, 1, 0]]) / k
        y = np.array([[1, 1, 0], [0, -1, 0]]) / q
        m = pm.MeshAddresses.build(k, q, x, y)
        keys = (m.initial[:, None] + m.phonon).ravel()
        calc = SimpleNamespace(efermi=0, e_thr=10)
        table = np.arange(48)[:, None]
        keep, energies = pm._candidates(calc, m, keys, pairing_selection(calc, table, np.arange(48)), 1)
        np.testing.assert_array_equal(energies[:, 0], [24, 34, 13, 23])
        self.assertFalse(keep.any())


class ExchangeTest(unittest.TestCase):
    def run_case(self, comm, split, narrow=False, empty=False, failure=False):
        size = comm.Get_size() if comm else 1
        rank = comm.Get_rank() if comm else 0
        k = np.array([6, 1, 1])
        q = np.array([4, 1, 1])
        x = np.array([[i, 0, 0] for i in range(-2, 4)]) / k
        y = np.array([[i, 0, 0] for i in range(-1, 3)]) / q
        partitions = get_q_rank_index_parts(y, size, split, q)
        local = y[partitions[rank]]
        mesh = pm.MeshAddresses.build(k, q, x, local)
        proj = SimpleNamespace(states={})
        calc = SimpleNamespace(comm=comm, rank=rank, rank_size=size, k_batch_mem=1,
                               bands_indices=[0, 1], norbs=2, efermi=0., e_thr=.5,
                               _frac2car=lambda a: a)
        energy_calls, wave_calls, events = [], [], {}

        def energies(c, pts, bands):
            if failure and rank == 0:
                raise ValueError('test failure on one owner')
            energy_calls.extend(np.rint(pts[:, 0]*12).astype(int))
            e = np.full(len(pts), 2.) if empty else pts[:, 0]
            return np.array([e, e + 2])

        def states(c, pts, bands):
            wave_calls.extend(np.rint(pts[:, 0]*12).astype(int))
            e = pts[:, 0]
            return np.array([e, e+2]), np.broadcast_to(
                (e + 1j*e)[:, None, None], (len(e), 2, 2)).copy()

        def accumulate(iq, ids, en, waves):
            for i, ik in enumerate(ids):
                self.assertNotIn((ik, iq), events)
                events[ik, iq] = en[i, 0], waves[i, 1, 1]

        # Exercise multiple disjoint pair and wave ranges with tiny limits.
        pair_blocks, wave_ranges = pm._pair_blocks, pm._wave_ranges
        def pairs(c, m, group, limit):
            return pair_blocks(c, m, group, 3 if narrow else limit)
        def ranges(comm, out, req, limit):
            return wave_ranges(comm, out, req, 2 if narrow else limit)

        with patch.object(pm, 'electron_energies', energies), patch.object(
                pm, 'electron_states', states), patch.object(
                pm, '_pair_blocks', pairs), patch.object(pm, '_wave_ranges', ranges):
            stats = pm._sweep(calc, mesh, np.ones(len(x), int),
                                           proj, 1, pairing_selection(calc), accumulate)
        if comm:
            energy_calls = sum(comm.allgather(energy_calls), [])
            wave_calls = sum(comm.allgather(wave_calls), [])
        raw = np.rint((x[:, None, 0] + y[:, 0])*12).astype(int)
        expected = np.unique(raw)
        candidates = [] if empty else expected[abs(expected) <= 6].tolist()
        self.assertEqual(sorted(energy_calls), expected.tolist())
        self.assertEqual(sorted(wave_calls), candidates)
        self.assertEqual(stats.tolist(), [raw.size, len(expected), len(candidates)])
        expected_events = {}
        for ik, row in enumerate(raw[:, partitions[rank]]):
            for iq, a in enumerate(row):
                if not empty and abs(a) < 6:
                    expected_events[ik, iq] = (a/12, (1+1j)*(a/12))
        self.assertEqual(events, expected_events)

    def test_empty_mesh(self):
        c = SimpleNamespace(rank=COMM.rank, comm=COMM, norbs=1, k_batch_mem=1, bands_indices=[0])
        mesh = pm.MeshAddresses.build([2]*3, [3]*3, np.empty((0, 3)), np.zeros((1, 3)))
        stats = pm._sweep(c, mesh, [], None, 1, pairing_selection(c), self.fail)
        self.assertEqual(stats.tolist(), [0, 0, 0])

    def test_serial(self):
        self.run_case(None, 'contiguous', narrow=True)

    def test_mpi(self):
        self.run_case(COMM, 'hash-cyclic')
        self.run_case(COMM, 'contiguous', narrow=True)
        self.run_case(COMM, 'hash-cyclic', empty=True)

    def test_failure(self):
        with self.assertRaisesRegex((ValueError, RuntimeError), 'test failure'):
            self.run_case(COMM, 'hash-cyclic', failure=True)


class SharedMeshTest(unittest.TestCase):
    def setUp(self):
        self.c = SimpleNamespace(
            rank=COMM.rank, rank_size=COMM.size, comm=COMM, k_batch_mem=1,
            k_size=np.array([4, 1, 1]), q_size=np.array([4, 1, 1]),
            graph_data=SimpleNamespace(rec_latt=np.eye(3)), _frac2car=lambda x: x,
            epc_mesh_reuse=True, spinor_mode='none', magnetic_type='none',
            electron_solver='auto', soc_switch=False, bands_indices=[0], norbs=1)
        self.x = np.array([[-1., 0, 0], [0, 0, 0], [1., 0, 0]]) / 4
        self.q = np.array_split(self.x, COMM.size)[COMM.rank]
        self.projector = SimpleNamespace(enabled=False, states={})

    def test_advanced_flag(self):
        from qtrans.calculator import QTransCalculator
        from qtrans.config import apply_defaults
        from qtrans.core.defaults import calculator_default_parameters
        from qtrans.core.errors import InputParameterError
        calc = QTransCalculator.__new__(QTransCalculator)
        apply_defaults(calc, calculator_default_parameters)
        calc.rank = COMM.rank
        self.assertIs(calc.epc_mesh_reuse, True)
        calc.epc_mesh_reuse = False
        calc._initial_advanced()
        self.assertFalse(pm.mesh_enabled(calc))
        calc.epc_mesh_reuse = 'yes'
        with self.assertRaises(InputParameterError):
            calc._initial_advanced()

    def test_collective_fallback(self):
        q = self.q.copy()
        if COMM.rank == 0:
            q[0, 0] += 1.e-8
        self.assertIsNone(pm.run_mesh(self.c, self.x, q, pm.StateSelection(self.fail), self.fail))
        for field, invalid in [('MC_sampling', 'uniform'), ('soc_switch', True),
                               ('electron_solver', 'legacy'), ('spinor_mode', 'nc')]:
            self.assertFalse(pm.mesh_enabled(SimpleNamespace(**{**vars(self.c), field: invalid})))

    def test_energy_only(self):
        seen = []
        def add(iq, ids, e, waves):
            self.assertIsNone(waves)
            for ik, energy in zip(ids, e[:, 0]):
                self.assertEqual(energy, self.x[ik, 0] + self.q[iq, 0])
                seen.append((iq, ik))
        policy = pm.StateSelection(lambda e, margin: e[:, 0] >= 0, energies_only=True)
        with patch.object(pm, 'electron_energies', lambda c, p, b: p[:, :1].T), patch.object(
                pm, 'electron_states', side_effect=AssertionError('unexpected wave solve')):
            result = pm.run_mesh(self.c, self.x, self.q, policy, add)
        self.assertEqual(result.tolist(), [9, 5, 3])
        self.assertEqual(sorted(seen), [(j, i) for j, q in enumerate(self.q)
                                         for i, k in enumerate(self.x) if k[0]+q[0] >= 0])

    def test_pair_filter_and_final_mask(self):
        # Table candidates must use direct energies after the wave solve.
        seen = []
        policy = pm.StateSelection(lambda e, m: e[:, 0] <= .25,
                                   pair_filter=lambda i, j: i != 1)
        def add(iq, ids, e, waves):
            seen.extend((iq, i) for i in ids)
        with patch.object(pm, 'electron_energies', side_effect=AssertionError('unexpected prepass')), patch.object(
                pm, 'electron_states', self.states):
            result = pm.run_mesh(self.c, self.x, self.q, policy, add)
        self.assertEqual(result.tolist(), [9, 5, 5])
        self.assertEqual(sorted(seen), [(j, i) for j, q in enumerate(self.q)
                                         for i in [0, 2] if self.x[i, 0]+q[0] <= .25])

    @staticmethod
    def states(c, points, bands):
        return points[:, :1].T, (1j * points[:, :1, None])

    def test_disjoint_beta_path(self):
        # Fermi mesh and path are independent. Do not round or all-to-all.
        k = np.zeros((301, 3))
        k[:, 2] = np.linspace(.125, .175, len(k))
        for nz in (62, 83):
            path = pm.PathAddresses.from_path(k, self.q, [4, 1, nz])
            self.assertEqual(len(path.origins), len(k))
        with patch.object(pm, '_exchange', side_effect=AssertionError('unexpected MPI exchange')), patch.object(
                pm, 'electron_states', self.states):
            result = pm.run_mesh(self.c, k, self.q, pm.StateSelection(lambda e, m: e[:, 0] >= 0),
                                 lambda *args: None, projector=self.projector, path_frac=k)
        self.assertEqual(result.tolist(), [903, 903, 602])

    def test_shared_path_and_duplicate_endpoint(self):
        k = np.array([[.125, 0, 0], [.375, 0, 0], [.125, 0, 0], [-.375, 0, 0]])
        seen = []
        def add(iq, ids, e, waves):
            target = k[ids, 0] + self.q[iq, 0]
            np.testing.assert_array_equal(e[:, 0], target)
            np.testing.assert_array_equal(waves[:, 0, 0], 1j * target)
            seen.extend((iq, i) for i in ids)
        with patch.object(pm, 'electron_energies', lambda c, p, b: p[:, :1].T), patch.object(
                pm, 'electron_states', self.states):
            stats = pm.run_mesh(self.c, k, self.q, pm.StateSelection(lambda e, m: e[:, 0] > -2),
                                add, projector=self.projector, path_frac=k)
        self.assertEqual(stats.tolist(), [12, 6, 6])
        self.assertEqual(sorted(seen), [(j, i) for j in range(len(self.q)) for i in range(len(k))])
        k[2, 0] = np.nextafter(k[0, 0], 1.)
        self.assertEqual(len(pm.PathAddresses.from_path(k, self.q, self.c.q_size).origins), 2)


if __name__ == '__main__':
    unittest.main()

"""Run with python -B -m unittest discover -s tools -p test_gradient_symmetry.py."""
import unittest
from types import SimpleNamespace

import numpy as np

from qtrans.numerics import gradient_symmetry as gs


class MockGraph(SimpleNamespace):
    def __getitem__(self, name):
        return getattr(self, name)


def graph(on, off, indices, shifts, species):
    return MockGraph(Hon=np.asarray(on), Hoff=np.asarray(off),
                     Son=np.asarray(on), Soff=np.asarray(off),
                     z=np.asarray(species), edge_index=np.asarray(indices,int),
                     cell_shift=np.array(shifts).reshape(-1, 3))


class SymmetryTest(unittest.TestCase):
    def test_grid(self):
        # Inversion through the centre of a 3x3x3 box of primitive origins
        # involves a 2/3 shift, incompatible with a 100-point real-space grid.
        cell = np.diag([2., 3., 5.])
        for fft, expected in [([99]*3,3),([100]*3,6)]:
            ops = gs.operations(cell, [[0,0,0]], [12], [3]*3, [2]*3, fft)
            self.assertEqual(len({s for s,_ in gs.central_plan(ops).values()}), expected)

    def test_real_harmonics(self):
        angle = np.pi/3
        q = np.array([[np.cos(angle), -np.sin(angle), 0],
                      [np.sin(angle), np.cos(angle), 0], [0,0,-1.]])
        d = gs.orbital_rotation(q,[1,2,2,1])
        np.testing.assert_allclose(d@d,gs.orbital_rotation(q@q,[1,2,2,1]),atol=1.e-14)
        np.testing.assert_allclose(d.T@d,np.eye(len(d)),atol=1.e-14)
        swap = np.eye(3)[[2,1,0]]
        # ABACUS p functions are z, -x, -y.
        np.testing.assert_array_equal(gs.orbital_rotation(swap, [0,1]),
                                      [[0,-1,0],[-1,0,0],[0,0,1]])
        with self.assertRaises(ValueError):
            gs.orbital_rotation(2*swap, [1,1])

    def test_noncentrosymmetric_displacements(self):
        # Two inequivalent atoms at general positions in a triclinic P1 cell.
        cell = [[4.,0,0], [.2,5.,0], [.4,.7,6.]]
        f = [[0,0,0],[.23,.34,.45]]
        ops = gs.operations(cell, f, [12,5], [1,3,5])
        plan = gs.central_plan(ops)
        self.assertEqual(sorted(s for s, _ in plan.values()), list(range(1,13)))
        forward = gs.central_plan(ops, forward=True)
        self.assertEqual(sorted(forward), list(range(1,7)))

    def test_cubic_subgroup(self):
        ops = gs.operations(np.eye(3), [[0,0,0]], [12], [3,3,5])
        self.assertEqual({s for s, _ in gs.central_plan(ops).values()}, {1,3})
        q, _ = np.linalg.qr(np.random.default_rng(17).normal(size=(3,3)))
        r = np.eye(3)[[1,0,2]]
        shells = [2,1,2,1,1,1,1]
        d = gs.orbital_rotation(q, shells)
        np.testing.assert_allclose(d @ d.T, np.eye(len(d)), atol=1.e-12)
        np.testing.assert_allclose(d @ gs.orbital_rotation(r, shells),
                                   gs.orbital_rotation(q@r, shells), atol=1.e-12)

    def test_image_before_cut(self):
        # Inversion about site 0 sends f_1=1/2 to -1/2. Only R=-1 survives.
        info = dict(s2u_list=[0,1], species=[1,2], p2s_indices=[0,1],
                    cell_index_map={(0,0,0):0}, cell_shift_of_each_atom=np.zeros((2,3),int))
        ops = gs.operations(np.diag([2.,3.,5.]), [[0,0,0],[.5,0,0]], [1,2], [1]*3)
        inv = next(o for o in ops if np.allclose(o.cart,-np.eye(3)))
        data = graph([[2],[3]],[[5],[7],[5],[7]],[[0,0,1,1],[1,1,0,0]],
                     [[0,0,0],[-1,0,0],[0,0,0],[1,0,0]],[1,2])
        args = (data,info,inv,0,[[1],[1]],[[0],[0]],'H')
        full = gs.rotated_block(*args,batch=1)
        np.testing.assert_array_equal(full,[[2,7],[7,3]])
        np.testing.assert_array_equal(gs.rotated_block(*args,pivot_rows=True),full[:1])

    def test_streamed_gradient(self):
        # A single s+p site. A signed x displacement changes the s-px block.
        info = dict(s2u_list=[0],species=[12],p2s_indices=[0],
                    cell_index_map={(0,0,0):0},cell_shift_of_each_atom=np.zeros((1,3),int))
        ops = gs.operations(np.diag([2.,2.,5.]),[[0,0,0]],[12],[1]*3)
        plan = gs.central_plan(ops)
        graphs = {}
        for i in (0,1,3):
            h = np.eye(4)
            if i:
                p = {1:2,3:1}[i]
                h[0,p] = h[p,0] = .02
            data = graph([h.flatten()],np.empty((0,16)),[[],[]],[],[12])
            data.Son = np.eye(4).reshape(1,-1)
            graphs[i] = data
        onsite = np.zeros((1,3,4,4))
        onsite[0,0,0,0]=.125
        for a,d,g in gs.central_gradients(graphs,plan,info,[[1,1]],[np.arange(4)],.01,onsite):
            expected = np.zeros((4,4))
            p = (2,3,1)[d]
            expected[0,p] = expected[p,0] = 2.
            expected[0,0] = .25 if d==0 else 0.
            np.testing.assert_allclose(g,expected,atol=1.e-14)

    def test_mgb2(self):
        cell = [[1.5, -1.5*np.sqrt(3), 0], [1.5, 1.5*np.sqrt(3), 0], [0, 0, 3.5]]
        fractional = [[0, 0, 0], [2/3, 1/3, .5], [1/3, 2/3, .5]]
        ops = gs.operations(cell, fractional, [12, 5, 5], [5, 5, 5])
        plan = gs.central_plan(ops)
        self.assertEqual(len(plan), 18)
        self.assertEqual({seed for seed, _ in plan.values()}, {1, 2, 3, 4, 5, 6, 8})

    def test_4h_sic(self):
        # A 6_3 screw maps the third carbon site to the fourth without
        # changing the sign of a z displacement.
        a = 3.09
        cell = [[a, 0, 0], [-a/2, a*np.sqrt(3)/2, 0], [0, 0, 10.12]]
        carbon = np.array([[1/6, 5/6, .25], [5/6, 1/6, .75],
                           [.5, .5, 0], [.5, .5, .5]])
        fractional = np.vstack((carbon, carbon + [0, 0, .188]))
        ops = gs.operations(cell, fractional, [6]*4 + [14]*4, [3, 3, 1])
        central = gs.central_plan(ops)
        forward = gs.central_plan(ops, forward=True)
        self.assertEqual(len({seed for seed, _ in central.values()}), 20)
        self.assertEqual(len({seed for seed, _ in forward.values()}), 16)
        for target, source in ((12, 9), (36, 33)):
            seed, op = central[target]
            self.assertEqual(seed, source)
            self.assertEqual(op.atoms[2], 3)
            np.testing.assert_allclose(op.cart[:, 2], [0, 0, 1], atol=1.e-12)


if __name__ == "__main__":
    unittest.main()

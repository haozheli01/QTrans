"""Serial grad-epc regression. Run with the installed checkout and unittest."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Data

from qtrans import QTransPreparer
from qtrans.core.constants import QTcts
from qtrans.io.abacus import read_abacus_input
from qtrans.preparer.gradient_plan import match_graphs, restore_plan

STRUCTURE = """ATOMIC_SPECIES
Mg 24.305 Mg.upf

NUMERICAL_ORBITAL
custom.orb

LATTICE_CONSTANT
1.0

LATTICE_VECTORS
6 0 0
0 6 0
0 0 6

ATOMIC_POSITIONS
Direct
Mg
0
1
0 0 0
"""


class CartesianPreparation(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="qtrans-grad-"))
        (self.root / "STRU").write_text(STRUCTURE)
        (self.root / "Mg.upf").write_text("fixture")
        (self.root / "custom.orb").write_text(
            "Element Mg\nNumber of Sorbital--> 4\nNumber of Porbital--> 2\nNumber of Dorbital--> 1\n")

    def job(self, folder, *, material=None, **params):
        root = str(self.root)
        config = dict(
            basic=dict(prep_mode="grad-epc", outdir=str(self.root/folder)),
            material=dict(nao_max=15, DFT_software="abacus", struct_path=str(self.root/"STRU"),
                          **(material or {})),
            software_path=dict(abacus_dftdata_dir=root, abacus_orb_dir=root),
            grad_epc=dict(epc_sc_matrix=[1, 1, 1], **params))
        with redirect_stdout(StringIO()):
            return QTransPreparer(config)

    def generate(self, folder, **params):
        job = self.job(folder, **params)
        path = Path(job.outdir)/"perturb"
        files = sorted(path.glob("QTepc-*.dat"))
        return job, files, path/"mat_info_sc.npy"

    def graph(self, path, with_images=True):
        _, cell, pos, _ = read_abacus_input(str(path))
        pos *= QTcts.ANGtoBOHR
        # An anisotropic equilibrium offset must cancel before rotation.
        h = np.diag(np.arange(15, dtype=float))
        h[0, 4:7] = h[4:7, 0] = np.array([.1, -.3, .4]) + pos[0, [2, 0, 1]]*[1, -1, -1]
        h[0, 0] = np.sum(pos**2)
        images = np.vstack([np.eye(3), -np.eye(3)]) if with_images else np.empty((0, 3))
        return Data(cell=torch.tensor(cell*QTcts.ANGtoBOHR)[None],
                    z=torch.tensor([12]), pos=torch.tensor(pos),
                    edge_index=torch.zeros(2, len(images), dtype=torch.long),
                    cell_shift=torch.tensor(images, dtype=torch.long),
                    Hon=torch.tensor(h.reshape(1, -1)), Son=torch.eye(15).reshape(1, -1),
                    Hoff=torch.zeros(len(images), 225), Soff=torch.zeros(len(images), 225))

    def gradient(self, method, reduced):
        tag = method + str(reduced)
        kwargs = dict(grad_symmetry=reduced, fd_method=method)
        _, files, info = self.generate(tag, **kwargs)
        self.assertEqual(len(files), 2 if reduced else (7 if method == "central" else 4))
        if reduced:
            files.reverse()
        archive = self.root/(tag+".npz")
        with archive.open("xb") as f:
            np.savez(f, graph={i: self.graph(p, method == "central") for i, p in enumerate(files)})
        # Reduced inputs carry the method across stages.
        if reduced:
            kwargs = {}
        job = self.job(tag+"out", graph_data_sc_path=str(archive), mat_info_sc_path=str(info), **kwargs)
        onsite = {12: {(0, 0, 0): {i: np.eye(15)*i*.01 for i in (1, 2, 3)}}}
        with patch.object(job, "_gen_dSon", return_value=onsite), redirect_stdout(StringIO()):
            job.run()
        return np.load(Path(job.outdir)/"grad_mat.npy")

    def test_cubic_full_and_reduced(self):
        for method in ("central", "forward"):
            with self.subTest(method=method):
                full = self.gradient(method, False)
                reduced = self.gradient(method, True)
                self.assertEqual(full.shape, (1, 1, 15, 15, 1, 3))
                np.testing.assert_allclose(reduced, full, atol=1.e-12)
                expected = 0 if method == "central" else .01*QTcts.ANGtoBOHR
                np.testing.assert_allclose(reduced[0, 0, 0, 0, 0], expected, atol=1.e-10)

    def test_defaults_and_fallback(self):
        job, files, info = self.generate("auto")
        self.assertTrue(job.grad_symmetry)
        self.assertEqual(job.fd_method, "central")
        self.assertEqual(len(files), 2)
        for label, kwargs in (("off", dict(grad_symmetry=False)),
                              ("prediction", dict(use_prediction=True)),
                              ("forces", dict(gen_force_constants=True))):
            legacy, paths, old = self.generate(label, **kwargs)
            self.assertEqual(legacy.fd_method, "forward")
            self.assertEqual(len(paths), 4)
            self.assertNotIn("grad_symmetry", np.load(old, allow_pickle=True).item())
        with self.assertRaisesRegex(ValueError, "requires grad_symmetry"):
            self.job("disabled", grad_symmetry=False, graph_data_sc_path="missing.npz",
                     mat_info_sc_path=str(info))
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.job("invalid", grad_symmetry="false")

    def test_magnetic_and_soc_fallback(self):
        for label, material in (("magnetic", {"magnetic_type": "collinear"}),
                                ("soc", {"soc_switch": True})):
            with self.subTest(label=label):
                job, files, info = self.generate(label, material=material)
                self.assertEqual(job.fd_method, "forward")
                self.assertEqual(len(files), 4)
                self.assertNotIn("grad_symmetry", np.load(info, allow_pickle=True).item())

    def test_stale_inputs(self):
        _, files, info = self.generate("mixed", grad_symmetry=False, fd_method="central")
        original = {path: path.read_bytes() for path in files + [info]}
        with self.assertRaisesRegex(ValueError, "Other QTepc inputs"):
            self.generate("mixed")
        for path, contents in original.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_sparse_threshold(self):
        job, _, _ = self.generate("sparse")
        dense = np.zeros((2, 2, 1, 1, 1, 3))
        dense[:, :, 0, 0, 0, 1] = np.array([[1, -2], [-2, 0]]) * job.grad_sparse_thr
        result = job._gen_grad_mat_sparse_from_dense(dense, "none")
        self.assertEqual(set(result), {(0, 1, 0, 1), (1, 0, 0, 1)})
        for values, indices, ptr in result.values():
            np.testing.assert_array_equal(values, [-2 * job.grad_sparse_thr])
            np.testing.assert_array_equal(indices, [0])
            np.testing.assert_array_equal(ptr, [0, 1])

    def test_legacy_mapping_without_flag(self):
        _, files, info = self.generate("old", grad_symmetry=False)
        archive = self.root/"old.npz"
        with archive.open("xb") as f:
            np.savez(f, graph={i: self.graph(p) for i, p in enumerate(files)})
        job = self.job("reload", graph_data_sc_path=str(archive), mat_info_sc_path=str(info))
        self.assertIsNone(job.gradient_plan)
        self.assertEqual(job.fd_method, "forward")
        job._load_gradient_dataset()
        self.assertEqual(len(job.graph_dataset), 4)

    def test_manually_initialized_preparer(self):
        # Legacy clients may set individual fields without applying YAML defaults.
        _, files, info = self.generate("manual", grad_symmetry=False)
        archive = self.root / "manual.npz"
        with archive.open("xb") as f:
            np.savez(f, graph={i: self.graph(p) for i, p in enumerate(files)})
        job = QTransPreparer()
        job.rank = 0
        job.natoms_uc = 1
        job.atoms_label = ["Mg"]
        job.nao_max = 15
        job.basis_label = "abacus_15"
        job.dSon_delta_r = .001
        job.epc_sc_auto_length = 10.
        job.epc_sc_disp = .01
        job.fd_method = "forward"
        job.use_prediction = False
        job.graph_data_sc_path = str(archive)
        job.mat_info_sc_path = str(info)
        with redirect_stdout(StringIO()):
            job._initial_grad_epc()
            job._load_gradient_dataset()
        self.assertIsNone(job.gradient_plan)
        self.assertEqual(len(job.graph_dataset), 4)

    def test_bad_graphs_and_mapping(self):
        job, files, path = self.generate("plan")
        info = np.load(path, allow_pickle=True).item()
        args = (info, job.unitcell_latt, job.atoms_pos_frac, [12], "central")
        plan = restore_plan(*args, job.epc_sc_disp)
        with self.assertRaisesRegex(ValueError, "disp"):
            restore_plan(*args, 2*job.epc_sc_disp)
        with self.assertRaisesRegex(ValueError, "fd_method"):
            restore_plan(*args[:-1], "forward", job.epc_sc_disp)
        with self.assertRaisesRegex(ValueError, "atom order"):
            restore_plan(info, job.unitcell_latt, job.atoms_pos_frac, [6],
                         "central", job.epc_sc_disp)
        g0, g1 = map(self.graph, files)
        for graphs, message in (([g0], "Missing"), ([g0, g0], "Duplicate")):
            with self.assertRaisesRegex(ValueError, message):
                match_graphs(graphs, info, plan)
        with self.assertRaisesRegex(ValueError, "nao_max"):
            match_graphs([g0, g1], info, plan, nao_max=40)
        g1.pos *= 2
        with self.assertRaisesRegex(ValueError, "magnitude"):
            match_graphs([g0, g1], info, plan)


if __name__ == "__main__":
    unittest.main()

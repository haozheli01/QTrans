"""Mechanically extracted QTrans methods."""

from pymatgen.core.periodic_table import Element
from qtrans.core.timing import section, timed
from qtrans.core.constants import QTcts
from qtrans.core.errors import InputParameterError
from qtrans.data.basis import basis_def_dicts
from qtrans.io.abacus import read_abacus_input
from qtrans.io.abacus import write_abacus_input
from qtrans.io.abacus import read_abacus_image_shifts, correct_abacus_graph_images
from qtrans.io.openmx import write_openmx_input
from qtrans.io.species_settings import read_abacus_shells
from qtrans.numerics.gradient_symmetry import central_gradients
from qtrans.numerics.sparse import build_sparse_matrix
from qtrans.numerics.sparse import build_sparse_matrix_collinear_split
from qtrans.numerics.sparse import build_sparse_matrix_soc
from scipy.sparse import csr_matrix
import json
import math
import numpy as np
import os
import re
from pathlib import Path
import subprocess
import tempfile


class _GradientMixin:
    def _extract_mat_info_sc(self, mat_info_sc:dict):
        try:       
            cell_shift_array = mat_info_sc['cell_shift_array'] # shape: (ncells, 3)
            cell_index_map = mat_info_sc['cell_index_map'] # len: (ncells, )
            s2u_list = mat_info_sc['s2u_list'] # shape: (natoms_sc, )
            cell_shift_of_each_atom_in_sc = mat_info_sc['cell_shift_of_each_atom'] # len: (natoms_sc, 3)
            p2s_indices = mat_info_sc['p2s_indices'] # shape: (natoms_uc, )
        except:
            raise InputParameterError(1010, "grad_epc", "mat_info_sc_path")
        return cell_shift_array, cell_index_map, s2u_list, cell_shift_of_each_atom_in_sc, p2s_indices

    def _gen_pred_Hon_Hoff_sc(self):
        # Calculate the length of H for each structure
        nstructs_sc = self.natoms_uc * 3 + 1
        len_H = []
        for i in range(nstructs_sc):
            if self.spinor_mode == 'collinear':
                len_H.append(len(self.graph_dataset[i].Hon)*2)
                len_H.append(len(self.graph_dataset[i].Hoff)*2)
            elif self.spinor_mode == 'nc':
                len_H.append((len(self.graph_dataset[i].Hon)+len(self.graph_dataset[i].Hoff))*2)
            else:
                len_H.append(len(self.graph_dataset[i].Hon))
                len_H.append(len(self.graph_dataset[i].Hoff))
        try:
            pred_Hon_sc, pred_Hoff_sc = [], []
            idx = 0
            if self.spinor_mode == 'nc':
                pred_iHon_sc, pred_iHoff_sc = [], []
                for i in range(0, len(len_H)):
                    Hon_length = len(self.graph_dataset[i].Hon)
                    Hoff_length = len(self.graph_dataset[i].Hoff)
                    H_real = self.pred_H_sc[idx:idx+len_H[i]//2] # Hon, Hoff
                    H_imag = self.pred_H_sc[idx+len_H[i]//2:idx+len_H[i]] # iHon, iHoff

                    pred_Hon_sc.append(H_real[:Hon_length])
                    pred_Hoff_sc.append(H_real[Hon_length:])
                    pred_iHon_sc.append(H_imag[:Hon_length])
                    pred_iHoff_sc.append(H_imag[Hon_length:])
                    idx = idx + len_H[i]
            else:
                for i in range(0, len(len_H), 2):
                    pred_Hon_sc.append(self.pred_H_sc[idx:idx+len_H[i]])
                    idx = idx + len_H[i]
                    pred_Hoff_sc.append(self.pred_H_sc[idx:idx+len_H[i+1]])
                    idx = idx + len_H[i+1]
        except:
            raise InputParameterError(1012, "grad_epc", "pred_H_sc_path")
        if self.spinor_mode == 'nc':
            return  pred_Hon_sc, pred_Hoff_sc, pred_iHon_sc, pred_iHoff_sc
        else:
            return  pred_Hon_sc, pred_Hoff_sc

    def _gen_S_reduced_and_cell_index_map_000(self, data, cell_shift, edge_index, species,
                                              cell_shift_of_each_atom_in_sc, s2u_list_reduced, cell_index_map_reduced, orb_mask_mat):
        Son = data.Son.numpy().reshape(-1, self.nao_max, self.nao_max)
        Soff = data.Soff.numpy().reshape(-1, self.nao_max, self.nao_max)
        ncells = len(cell_index_map_reduced)
        # shape: (ncells, natoms_sc, nao_max, natoms_sc, nao_max)
        S_cell, _, _, cell_index_map, _ = build_sparse_matrix(
            species, cell_shift, self.nao_max, Son, Soff, edge_index, return_raw_mat=True)
        cell_index_map_000 = cell_index_map[(0,0,0)]
        S_000 = S_cell[cell_index_map_000] # shape: (natoms_sc, nao_max, natoms_sc, nao_max)
        del S_cell
        S_reduced = np.zeros((ncells, ncells, self.natoms_uc, self.nao_max, self.natoms_uc, self.nao_max))
        for i, Ci in enumerate(cell_shift_of_each_atom_in_sc): # ncells
            iatom = s2u_list_reduced[i]
            Ci = cell_index_map_reduced[tuple(Ci.tolist())]
            for j, Cj in enumerate(cell_shift_of_each_atom_in_sc): # ncells
                jatom = s2u_list_reduced[j]
                Cj = cell_index_map_reduced[tuple(Cj.tolist())]
                S_reduced[Ci,Cj,iatom,:,jatom,:] = S_000[i,:,j,:]
        S_reduced = S_reduced.reshape(ncells, ncells, self.natoms_uc*self.nao_max, self.natoms_uc*self.nao_max)
        S_reduced = S_reduced[:, :, orb_mask_mat > 0] # shape: (ncells, ncells, norbs, norbs)
        S_reduced = S_reduced.reshape(ncells, ncells, self.norbs, self.norbs)
        return S_reduced, cell_index_map_000

    def _gen_H_reduced(self, Hon, Hoff, cell_index_map_000, cell_shift, edge_index,
                       species, cell_shift_of_each_atom_in_sc, s2u_list_reduced, cell_index_map_reduced, orb_mask_mat, spinor_mode:str):
        ncells = len(cell_index_map_reduced)
        if spinor_mode == 'collinear':
            H_cell, _, _, _, _ = build_sparse_matrix_collinear_split(
                species, cell_shift, self.nao_max, Hon, Hoff, edge_index, return_raw_mat=True)
            H_000 = H_cell[:,cell_index_map_000]
            del H_cell
            H_reduced = np.zeros((2, ncells, ncells, self.natoms_uc, self.nao_max, self.natoms_uc, self.nao_max))
            for i, Ci in enumerate(cell_shift_of_each_atom_in_sc): # ncells
                iatom = s2u_list_reduced[i]
                Ci = cell_index_map_reduced[tuple(Ci.tolist())]
                for j, Cj in enumerate(cell_shift_of_each_atom_in_sc): # ncells
                    ja = s2u_list_reduced[j]
                    Cj = cell_index_map_reduced[tuple(Cj.tolist())]
                    H_reduced[:,Ci,Cj,iatom,:,ja,:] = H_000[:,i,:,j,:]
            H_reduced = H_reduced.reshape(2, ncells, ncells, self.natoms_uc*self.nao_max, self.natoms_uc*self.nao_max)
            H_reduced = H_reduced[:, :, :, orb_mask_mat > 0] # shape: (2, ncells, ncells, norbs, norbs)
            H_reduced = H_reduced.reshape(2, ncells, ncells, self.norbs, self.norbs)
        else:
            H_cell, _, _, _, _ = build_sparse_matrix(
                species, cell_shift, self.nao_max, Hon, Hoff, edge_index, return_raw_mat=True)
            H_000 = H_cell[cell_index_map_000]
            del H_cell
            H_reduced = np.zeros((ncells, ncells, self.natoms_uc, self.nao_max, self.natoms_uc, self.nao_max))
            for i, Ci in enumerate(cell_shift_of_each_atom_in_sc): # ncells
                ia = s2u_list_reduced[i]
                Ci = cell_index_map_reduced[tuple(Ci.tolist())]
                for j, Cj in enumerate(cell_shift_of_each_atom_in_sc): # ncells
                    ja = s2u_list_reduced[j]
                    Cj = cell_index_map_reduced[tuple(Cj.tolist())]
                    H_reduced[Ci,Cj,ia,:,ja,:] = H_000[i,:,j,:]
            H_reduced = H_reduced.reshape(ncells, ncells, self.natoms_uc*self.nao_max, self.natoms_uc*self.nao_max)
            H_reduced = H_reduced[:, :, orb_mask_mat > 0] # shape: (ncells, ncells, norbs, norbs)
            H_reduced = H_reduced.reshape(ncells, ncells, self.norbs, self.norbs)
        return H_reduced

    def _gen_H_reduced_soc(self, Hon, Hoff, iHon, iHoff, cell_index_map_000, cell_shift, edge_index,
                       species, cell_shift_of_each_atom_in_sc, s2u_list_reduced, cell_index_map_reduced, orb_mask_mat, spinor_mode:str):
        ncells = len(cell_index_map_reduced)
        H_cell, _, _, _, _ = build_sparse_matrix_soc(
            species, cell_shift, self.nao_max, Hon, Hoff, iHon, iHoff, edge_index, return_raw_mat=True)
        H_000 = H_cell[cell_index_map_000]
        del H_cell
        H_reduced = np.zeros((ncells, ncells, 2, self.natoms_uc, self.nao_max, 2, self.natoms_uc, self.nao_max), dtype=complex)
        for i, Ci in enumerate(cell_shift_of_each_atom_in_sc): # ncells
            ia = s2u_list_reduced[i]
            Ci = cell_index_map_reduced[tuple(Ci.tolist())]
            for j, Cj in enumerate(cell_shift_of_each_atom_in_sc): # ncells
                ja = s2u_list_reduced[j]
                Cj = cell_index_map_reduced[tuple(Cj.tolist())]
                H_reduced[Ci,Cj,:,ia,:,:,ja,:] = H_000[:,i,:,:,j,:]
        H_reduced = H_reduced.reshape(ncells, ncells, 2*self.natoms_uc*self.nao_max, 2*self.natoms_uc*self.nao_max)
        H_reduced = H_reduced[:, :, orb_mask_mat > 0] # shape: (ncells, ncells, norbs_soc*norbs_soc)
        norbs_soc = int(math.sqrt(H_reduced.size/(ncells*ncells)))
        H_reduced = H_reduced.reshape(ncells, ncells, norbs_soc, norbs_soc)
        return H_reduced

    @timed("Gradient")
    def _gen_dS_dH(self, H_all:np.ndarray, S_all:np.ndarray):
        nabla_H = []
        nabla_S = []
        if self.fd_method == 'central':
            for i in range(1, 3 * self.natoms_uc + 1):
                dH = H_all[i] - H_all[i + 3 * self.natoms_uc]
                dH = dH / (2 * self.epc_sc_disp)
                dS = S_all[i] - S_all[i + 3 * self.natoms_uc]
                dS = dS / (2 * self.epc_sc_disp)
                nabla_H.append(dH)
                nabla_S.append(dS)
        else:
            for i in range(1, 3 * self.natoms_uc + 1):
                dH = H_all[i] - H_all[0]
                dH = dH / self.epc_sc_disp
                dS = S_all[i] - S_all[0]
                dS = dS / self.epc_sc_disp
                nabla_H.append(dH)
                nabla_S.append(dS)
        nabla_H = np.stack(nabla_H, -1).reshape(*dH.shape, self.natoms_uc, 3)
        nabla_S = np.stack(nabla_S, -1).reshape(*dS.shape, self.natoms_uc, 3)
        H_unperturb = H_all[0].copy()
        S_unperturb = S_all[0].copy()
        del H_all, S_all
        return nabla_H, nabla_S, H_unperturb, S_unperturb

    @staticmethod
    def _run_dSon_command(command, folder, log_name, outputs):
        """Keep the parent working directory intact and check this run's artifacts."""
        log_path = folder / log_name
        try:
            with log_path.open("w") as log:
                subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"{command[0]} returned {exc.returncode}; see {log_path}") from exc
        except OSError as exc:
            raise RuntimeError(f"Cannot run {command[0]}: {exc}; log: {log_path}") from exc
        for name in outputs:
            path = folder / name
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"{command[0]} produced no usable {name}; see {log_path}")

    @timed("External")
    def _calculate_dSon_overlap(self, folder, atoms):
        if self.DFT_software == "openmx":
            write_openmx_input(str(folder / "openmx.dat"), atoms, self.scf_uc_kpt,
                               self.openmx_dftdata_dir, spinor_mode="none", cwd="./",
                               xc_func=self.xc_functional, species_settings=self.species_settings)
            self._run_dSon_command([self.openmx_pp_path, "openmx.dat"], folder,
                                   "log.out", ["overlap.scfout"])
            self._run_dSon_command([self.openmx_read_path, "overlap.scfout"], folder,
                                   "read_openmx.out", ["HS.json"])
        elif self.DFT_software == "abacus":
            for name in ("STRU", "INPUT", "KPT"):
                write_abacus_input(str(folder / name), atoms, self.scf_uc_kpt, write_mode=name,
                                   spinor_mode="none", dSon_cal=True, species_settings=self.species_settings,
                                   pseudo_dir=self.abacus_dftdata_dir, orbital_dir=self.abacus_orb_dir)
            self._run_dSon_command([self.abacus_pp_path], folder, "dSon.out", [
                "OUT.QTrans/running_scf.log", "OUT.QTrans/data-SR-sparse_SPIN0.csr",
            ])
            self._gen_dSon_json_abacus(str(folder), basis_def_dicts[self.basis_label])
        else:
            raise ValueError(f"Unsupported dSon backend: {self.DFT_software}")

    def _read_dSon(self, path, norbs):
        """Extract central-cell derivatives for the three displaced copies of atom 0."""
        with path.open() as f:
            graph = json.load(f)
        edges = np.asarray(graph["edge_index"])
        shifts = np.asarray(graph["cell_shift"])
        if edges.ndim != 2 or edges.shape[0] != 2 or shifts.shape != (edges.shape[1], 3):
            raise ValueError("Invalid edge_index or cell_shift dimensions")
        if not np.isin(edges, [0, 1, 2, 3]).all() or not np.isfinite(shifts).all():
            raise ValueError("Invalid atom index or non-finite cell shift")
        onsite = np.asarray(graph["Son"], dtype=float)
        offsite = np.asarray(graph["Soff"], dtype=float)
        if onsite.size != 4 * norbs**2 or offsite.size != edges.shape[1] * norbs**2:
            raise ValueError(f"Expected {norbs} x {norbs} overlap matrices for 4 atoms and {edges.shape[1]} edges")
        onsite = onsite.reshape(4, norbs, norbs)
        offsite = offsite.reshape(-1, norbs, norbs)
        if not np.isfinite(onsite).all() or not np.isfinite(offsite).all():
            raise ValueError("Non-finite overlap matrix")

        central = (edges[0] == 0) & (shifts == 0).all(axis=1)
        derivatives = {}
        for target, axis in enumerate("xyz", start=1):
            matches = np.flatnonzero(central & (edges[1] == target))
            if len(matches) != 1:
                raise ValueError(f"Expected one central-cell {axis} edge, found {len(matches)}")
            derivative = (offsite[matches[0]] - onsite[0]) / self.dSon_delta_r
            if not np.isfinite(derivative).all():
                raise ValueError(f"Non-finite {axis} derivative")
            derivatives[target] = derivative
        return {(0, 0, 0): derivatives}

    @timed("Gradient")
    def _gen_dSon(self, dSon_dir:str):
        if not np.isfinite(self.dSon_delta_r) or self.dSon_delta_r <= 0:
            raise ValueError("dSon_delta_r must be finite and positive")
        root = Path(dSon_dir)
        root.mkdir(exist_ok=True)
        dSon = {}
        elements, first_indices = np.unique(self.atoms_label, return_index=True)
        for element, index in zip(elements, first_indices):
            folder = root / element
            try:
                folder.mkdir()
            except FileExistsError:
                # Isolate retries from stale output, even if a command exits zero prematurely.
                folder = Path(tempfile.mkdtemp(prefix="run-", dir=str(folder)))
            print(f"Computing dSon for {element} in {folder}", flush=True)
            lattice = np.array(self.unitcell_latt)
            positions = np.tile(np.dot([0.5, 0.5, 0.5], lattice), (4, 1))
            positions[1:] += np.eye(3) * self.dSon_delta_r
            atoms = {"chemical_symbols": [element] * 4, "positions": positions, "cell": lattice}
            try:
                self._calculate_dSon_overlap(folder, atoms)
                norbs = self.atomic_orb_len_list[index]
                dSon[Element(element).Z] = self._read_dSon(folder / "HS.json", norbs)
            except Exception as exc:
                raise RuntimeError(f"Error(3005): dSon failed for {element} in {folder}: {exc}") from exc
            print(f"Finished on-site overlap gradient calculation for element: {element}.")
        return dSon

    def _gen_dSbar(self, nabla_S, dSon, cell_index_map_reduced):
        ncells = len(cell_index_map_reduced)
        atomic_numbers = [Element(each).Z for each in self.atoms_label]
        orb2atom_idx = np.repeat(np.arange(self.natoms_uc), repeats=self.atomic_orb_len_list, axis=0)
        dSbar = np.zeros_like(nabla_S) # shape: (ncells, ncells, norbs, norbs, natoms, 3)
        center_cell_idx = cell_index_map_reduced[(0,0,0)]
        over_orbs_tmp = np.arange(self.norbs)
        dSbar[center_cell_idx,:,over_orbs_tmp,:,orb2atom_idx[over_orbs_tmp],:] = -nabla_S[center_cell_idx,:,over_orbs_tmp,:,orb2atom_idx[over_orbs_tmp],:]
        start = 0
        for iatom in range(self.natoms_uc):
            dSbar[center_cell_idx,center_cell_idx,start:start+self.atomic_orb_len_list[iatom],start:start+self.atomic_orb_len_list[iatom],iatom,0] = dSon[atomic_numbers[iatom]][(0,0,0)][1] # x
            dSbar[center_cell_idx,center_cell_idx,start:start+self.atomic_orb_len_list[iatom],start:start+self.atomic_orb_len_list[iatom],iatom,1] = dSon[atomic_numbers[iatom]][(0,0,0)][2] # y
            dSbar[center_cell_idx,center_cell_idx,start:start+self.atomic_orb_len_list[iatom],start:start+self.atomic_orb_len_list[iatom],iatom,2] = dSon[atomic_numbers[iatom]][(0,0,0)][3] # z
            start += self.atomic_orb_len_list[iatom]
        dSbar = np.swapaxes(dSbar, axis1=1, axis2=2).reshape(ncells*self.norbs, ncells*self.norbs, self.natoms_uc, 3)
        return dSbar

    @timed("Gradient")
    def _gen_grad_mat_dense(self, H_unperturb, S_unperturb, nabla_H, nabla_S, dSon, cell_index_map_reduced, spinor_mode:str):
        ncells = len(cell_index_map_reduced)
        S_den = np.swapaxes(S_unperturb, axis1=1, axis2=2).reshape(ncells*self.norbs, ncells*self.norbs)
        S_den_inv = np.linalg.inv(S_den)
        dSbar = self._gen_dSbar(nabla_S, dSon, cell_index_map_reduced)
        if spinor_mode == 'collinear':
            # build dense matrix
            H_den = np.swapaxes(H_unperturb, axis1=2, axis2=3).reshape(2, ncells*self.norbs, ncells*self.norbs)
            # tmp1 shape: (2, ncells*norbs, ncells*norbs)
            tmp1 = np.einsum('ij, mjk->mik', S_den_inv, H_den)
            sum1 = []
            for iatom in range(self.natoms_uc):
                for idir in range(3):
                    sum1.append(np.einsum('ij, mjk->mik', dSbar[:,:,iatom, idir], tmp1))
            sum1 = np.stack(sum1, axis=-1).reshape(2, ncells*self.norbs, ncells*self.norbs, self.natoms_uc, 3)
            sum2 = np.swapaxes(sum1, axis1=1, axis2=2)
            grad_mat = (sum1+sum2).reshape(2, ncells, self.norbs, ncells, self.norbs, self.natoms_uc, 3)
            grad_mat = np.swapaxes(grad_mat, axis1=2, axis2=3) # shape: (2, ncells, ncells, norbs, norbs, natoms_uc, 3)
        elif spinor_mode == 'nc':
            # build dense matrix
            H_den = np.swapaxes(H_unperturb, axis1=1, axis2=2).reshape(ncells*self.norbs*2, ncells*self.norbs*2)
            I = np.identity(2, dtype=complex)

            # # from (ncells, ncells, norbs, norbs) to (ncells, ncells, 2, norbs, 2, norbs)
            # S_tmp = np.einsum('ijkl,ab->ijakbl', S_unperturb, I)
            # # from (ncells, ncells, 2, norbs, 2, norbs) to (ncells, ncells, 2*norbs, 2*norbs)
            # S_tmp = S_tmp.reshape(ncells, ncells, self.norbs*2, self.norbs*2)
            # # from (ncells, ncells, 2*norbs, 2*norbs) to (ncells*2*norbs, ncells*2*norbs)
            # S_tmp = np.swapaxes(S_tmp, axis1=1, axis2=2).reshape(ncells*self.norbs*2, ncells*self.norbs*2)
            # S_den_inv_nc = np.linalg.inv(S_tmp)

            # lhz: more efficient way to get S_den_inv_nc without building the huge dense matrix S_tmp
            # shape: (ncells, norbs, ncells, norbs) --> (ncells, ncells, norbs, norbs)
            S_inv_tmp = S_den_inv.reshape(ncells, self.norbs, ncells, self.norbs).swapaxes(1, 2)
            # from (ncells, ncells, norbs, norbs) to (ncells, ncells, 2, norbs, 2, norbs)
            S_den_inv_nc = np.einsum('ijkl,ab->ijakbl', S_inv_tmp, I)
            # from (ncells, ncells, 2, norbs, 2, norbs) to (ncells, ncells, 2*norbs, 2*norbs)
            S_den_inv_nc = S_den_inv_nc.reshape(ncells, ncells, self.norbs*2, self.norbs*2)
            # from (ncells, ncells, 2*norbs, 2*norbs) to (ncells*2*norbs, ncells*2*norbs)
            S_den_inv_nc = np.swapaxes(S_den_inv_nc, axis1=1, axis2=2).reshape(ncells*self.norbs*2, ncells*self.norbs*2)

            tmp1 = np.dot(S_den_inv_nc, H_den) # shape: (ncells*norbs*2, ncells*norbs*2)
            sum1 = []
            dSbar_tmp = dSbar.reshape(ncells, self.norbs, ncells, self.norbs, self.natoms_uc, 3).swapaxes(1,2) # shape: (ncells, ncells, norbs, norbs, natoms_uc, 3)
            dSbar_nc = np.einsum('ijklmn,ab->ijakblmn', dSbar_tmp, I) # shape: (ncells, ncells, 2, norbs, 2, norbs, natoms_uc, 3)
            dSbar_nc = dSbar_nc.reshape(ncells, ncells, self.norbs*2, self.norbs*2, self.natoms_uc, 3) # shape: (ncells, ncells, 2*norbs, 2*norbs, natoms_uc, 3)
            dSbar_nc = dSbar_nc.swapaxes(1,2).reshape(ncells*self.norbs*2, ncells*self.norbs*2, self.natoms_uc, 3) # shape: (ncells*norbs*2, ncells*norbs*2, natoms_uc, 3)
            for iatom in range(self.natoms_uc):
                for idir in range(3):
                    sum1.append(np.dot(dSbar_nc[:,:,iatom, idir], tmp1))
            sum1 = np.stack(sum1, axis=-1).reshape(ncells*self.norbs*2, ncells*self.norbs*2, self.natoms_uc, 3)
            sum2 = np.swapaxes(sum1.conj(), axis1=0, axis2=1) # TEST
            grad_mat = (sum1+sum2).reshape(ncells, self.norbs*2, ncells, self.norbs*2, self.natoms_uc, 3)
            grad_mat = np.swapaxes(grad_mat, axis1=1, axis2=2) # shape: (ncells, ncells, 2*norbs, 2*norbs, natoms_uc, 3)
        else:
            # build dense matrix
            H_den = np.swapaxes(H_unperturb, axis1=1, axis2=2).reshape(ncells*self.norbs, ncells*self.norbs)
            tmp1 = np.dot(S_den_inv, H_den)
            sum1 = []
            for iatom in range(self.natoms_uc):
                for idir in range(3):
                    sum1.append(np.dot(dSbar[:,:,iatom, idir], tmp1))
            sum1 = np.stack(sum1, axis=-1).reshape(ncells*self.norbs, ncells*self.norbs, self.natoms_uc, 3)
            sum2 = np.swapaxes(sum1, axis1=0, axis2=1)
            grad_mat = (sum1+sum2).reshape(ncells, self.norbs, ncells, self.norbs, self.natoms_uc, 3)
            grad_mat = np.swapaxes(grad_mat, axis1=1, axis2=2) # shape: (ncells, ncells, norbs, norbs, natoms_uc, 3)
        grad_mat += nabla_H
        return grad_mat

    @timed("Gradient")
    def _gen_grad_mat_sparse_from_dense(self, grad_mat:np.ndarray, spinor_mode:str):
        ncells = grad_mat.shape[1]
        if spinor_mode == 'collinear':
            grad_mat_dict = [dict(), dict()]
            for ispin in range(2):
                for icell in range(ncells):
                    for jcell in range(ncells):
                        for iatom in range(self.natoms_uc):
                            for idir in range(3):
                                grad_mat_small = grad_mat[ispin, icell, jcell, :, :, iatom, idir]
                                filtered_array = np.where(np.abs(grad_mat_small) > self.grad_sparse_thr, grad_mat_small, 0.0)
                                sparse_matrix = csr_matrix(filtered_array)
                                if sparse_matrix.nnz > 0:
                                    grad_mat_dict[ispin][(icell,jcell,iatom,idir)] = (sparse_matrix.data.copy(), sparse_matrix.indices.copy(), sparse_matrix.indptr.copy())
        else:
            grad_mat_dict = dict()
            for icell in range(ncells):
                for jcell in range(ncells):
                    for iatom in range(self.natoms_uc):
                        for idir in range(3):
                            grad_mat_small = grad_mat[icell, jcell, :, :, iatom, idir]
                            filtered_array = np.where(np.abs(grad_mat_small) > self.grad_sparse_thr, grad_mat_small, 0.0)
                            sparse_matrix = csr_matrix(filtered_array)
                            if sparse_matrix.nnz > 0:
                                grad_mat_dict[(icell,jcell,iatom,idir)] = (sparse_matrix.data.copy(), sparse_matrix.indices.copy(), sparse_matrix.indptr.copy())
        return grad_mat_dict

    @timed("Gradient")
    def _gen_symmetry_gradient(self, dSon):
        """Stream signed responses into the standard dense gradient layout."""
        shells = {}
        for symbol in dict.fromkeys(self.atoms_label):
            path = Path(self.abacus_orb_dir) / self.species_settings[symbol]["orbital"]
            channels = read_abacus_shells(path, symbol)
            shells[symbol] = tuple(channels.get(c, 0) for c in "spdfghi")
        species = self.mat_info_sc["species"]
        padding = [np.sort(basis_def_dicts[self.basis_label][z]) for z in species]
        onsite = [[dSon[z][(0, 0, 0)][axis] for axis in (1, 2, 3)] for z in species]
        gradients = central_gradients(
            self.graph_dataset, self.gradient_plan, self.mat_info_sc,
            [shells[s] for s in self.atoms_label], padding, self.epc_sc_disp, onsite,
            forward=self.fd_method == "forward")
        nc = len(self.mat_info_sc["cell_index_map"])
        n = self.norbs
        dense = np.empty((nc, nc, n, n, self.natoms_uc, 3))
        for atom, axis, matrix in gradients:
            if not np.isfinite(matrix).all():
                raise ValueError(f"Non-finite gradient for atom {atom+1}, direction {axis}")
            dense[..., atom, axis] = matrix.reshape(nc, n, nc, n).swapaxes(1, 2)
        del self.graph_dataset
        return dense

    def _gen_grad_mat_epc(self):
        # This function is serial
        # Note: xxx_path include filename, xxx_dir is a folder.
        work_dir = os.path.abspath(self.outdir)
        dSon_dir = os.path.join(work_dir, 'dSon')
        grad_mat_path = os.path.join(work_dir, 'grad_mat.npy')
        grad_mat_sparse_path = os.path.join(work_dir, 'grad_mat_sparse.npy')
        _, cell_index_map_reduced, s2u_list_reduced, cell_shift_of_each_atom_in_sc, p2s_indices = self._extract_mat_info_sc(self.mat_info_sc)

        # Validate all external calculations before loading the large supercell arrays.
        dSon = self._gen_dSon(dSon_dir)
        print("Loading supercell data for gradient calculation.", flush=True)
        self._load_gradient_dataset()

        if self.gradient_plan is not None:
            grad_mat = self._gen_symmetry_gradient(dSon)
        else:
            grad_mat = self._gen_full_gradient(dSon, cell_index_map_reduced, s2u_list_reduced,
                                               cell_shift_of_each_atom_in_sc, p2s_indices)
        with section("IO", "save_gradient"):
            np.save(file=grad_mat_path, arr=grad_mat)
        grad_mat_dict = self._gen_grad_mat_sparse_from_dense(grad_mat, self.spinor_mode)
        with section("IO", "save_gradient"):
            np.save(file=grad_mat_sparse_path, arr=grad_mat_dict)
        print("Finished computing the gradient matrix.")

    def _gen_full_gradient(self, dSon, cell_index_map_reduced, s2u_list_reduced,
                           cell_shift_of_each_atom_in_sc, p2s_indices):
        # get orbits mask matrix
        orb_mask_mat = self.orb_mask[:,None] * self.orb_mask[None,:]   # shape: [natoms_uc*nao_max, natoms_uc*nao_max]
        if self.spinor_mode == 'collinear':
            H_reshape_shape = (-1, 2, self.nao_max, self.nao_max)
        elif self.spinor_mode == 'nc':
            H_reshape_shape = (-1, 2 * self.nao_max, 2 * self.nao_max)
        else:
            H_reshape_shape = (-1, self.nao_max, self.nao_max)
        ######################################## Gather H and S ########################################
        with section("Gradient", "assemble_HS"):
            if self.use_prediction:
                if self.spinor_mode == 'nc':
                    pred_Hon_sc, pred_Hoff_sc, pred_iHon_sc, pred_iHoff_sc = self._gen_pred_Hon_Hoff_sc()
                else:
                    pred_Hon_sc, pred_Hoff_sc = self._gen_pred_Hon_Hoff_sc()
            H_all = []
            S_all = []
            if self.gen_force_constants:
                atomic_forces = []
            for idx, data in enumerate(self.graph_dataset):
                cell_shift = data.cell_shift.numpy()
                edge_index = data.edge_index.numpy()
                species = data.z.numpy()
                if self.gen_force_constants and (idx > 0):
                    try:
                        atomic_forces.append(data.atomic_forces.numpy())
                    except:
                        raise RuntimeError("Error(3007): The graph data must contains atomic forces when you need to generate FORCE_SETS.")
                S_reduced, cell_index_map_000 = self._gen_S_reduced_and_cell_index_map_000(
                    data, cell_shift, edge_index, species,
                    cell_shift_of_each_atom_in_sc, s2u_list_reduced, cell_index_map_reduced, orb_mask_mat)
                S_all.append(S_reduced)
                if self.use_prediction:
                    if self.spinor_mode == 'nc':
                        Hon = pred_Hon_sc[idx].reshape(*H_reshape_shape)
                        Hoff = pred_Hoff_sc[idx].reshape(*H_reshape_shape)
                        iHon = pred_iHon_sc[idx].reshape(*H_reshape_shape)
                        iHoff = pred_iHoff_sc[idx].reshape(*H_reshape_shape)
                    else:
                        Hon = pred_Hon_sc[idx].reshape(*H_reshape_shape)
                        Hoff = pred_Hoff_sc[idx].reshape(*H_reshape_shape)
                else:
                    Hon = data.Hon.numpy().reshape(*H_reshape_shape)
                    Hoff = data.Hoff.numpy().reshape(*H_reshape_shape)
                    if self.spinor_mode == 'nc':
                        iHon = data.iHon.numpy().reshape(*H_reshape_shape)
                        iHoff = data.iHoff.numpy().reshape(*H_reshape_shape)
                if self.spinor_mode == 'nc':
                    orb_mask_soc = np.concatenate([self.orb_mask, self.orb_mask], axis=0) # shape: (2*natoms_uc*nao_max, )
                    orb_mask_soc = orb_mask_soc[:,None] * orb_mask_soc[None,:]   # shape: (2*natoms_uc*nao_max, 2*natoms_uc*nao_max)
                    H_reduced = self._gen_H_reduced_soc(Hon, Hoff, iHon, iHoff,
                                                    cell_index_map_000, cell_shift, edge_index, species,
                                                    cell_shift_of_each_atom_in_sc, s2u_list_reduced, cell_index_map_reduced,
                                                    orb_mask_soc, self.spinor_mode)
                else:
                    H_reduced = self._gen_H_reduced(Hon, Hoff,
                                                    cell_index_map_000, cell_shift, edge_index, species,
                                                    cell_shift_of_each_atom_in_sc, s2u_list_reduced, cell_index_map_reduced,
                                                    orb_mask_mat, self.spinor_mode)
                H_all.append(H_reduced)
            del self.graph_dataset
            H_all = np.stack(H_all, 0)
            S_all = np.stack(S_all, 0)
        ####################################### FORCE SETS #######################################
        if self.gen_force_constants:
            atomic_forces = np.stack(atomic_forces, 0) # shape (natoms_uc*3, natoms_sc, 3)
            self._gen_force_constants_from_force(atomic_forces, p2s_indices)
            print("FORCE_CONSTANTS generated successfully.")
        print("Hamiltonian and overlap matrices gathered successfully.")
        ######################################## dS and dH ########################################
        nabla_H, nabla_S, H_unperturb, S_unperturb = self._gen_dS_dH(H_all, S_all)
        print("Finished computing gradients of Hamiltonian and overlap.")
        ######################################## Gradient matrix calculation ########################################
        grad_mat = self._gen_grad_mat_dense(H_unperturb, S_unperturb,
                                            nabla_H, nabla_S, dSon,
                                            cell_index_map_reduced, self.spinor_mode)
        return grad_mat

    def prep_grad_mat_epc(self):
        if self.graph_data_sc_path:
            error = None
            if self.rank == 0:
                try:
                    self._gen_grad_mat_epc()
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            if self.comm is not None:
                error = self.comm.bcast(error, root=0)
            if error is not None:
                raise RuntimeError(f"Gradient preparation failed on rank 0: {error}")
        else:
            pass

    def _gen_dSon_json_abacus(self, folder:str, basis_def:dict):
        # Define paths for the required files
        output_folder_path = os.path.join(folder, 'OUT.QTrans')
        stru_file_path = os.path.join(folder, 'STRU')

        # Read crystal structure parameters
        try:
            species, lattice, positions, magmoms = read_abacus_input(stru_file_path)
            atomic_numbers = [Element(iatom).Z for iatom in species]
            lattice = lattice * QTcts.ANGtoBOHR # convert to atomic unit
            positions = positions * QTcts.ANGtoBOHR # convert to atomic unit
        except Exception as e:
            raise RuntimeError(f"{folder}: failed reading STRU {stru_file_path}: {e}") from e
        images = read_abacus_image_shifts(
            os.path.join(output_folder_path, 'running_scf.log'),
            stru_file_path, species, lattice, positions)
        
        # Load sparse overlap matrices
        SR = os.path.join(output_folder_path, 'data-SR-sparse_SPIN0.csr')
        # Generate graphs for overlap
        graphS = self.get_abacus_hamiltonian_graph(SR, atomic_numbers, lattice, positions, basis_def,
                                                    graph={}, skip=False, tojson=True)
        correct_abacus_graph_images(graphS, images, lattice)
        graphS.pop('_abacus_csr_step')
        
        # Output file name
        filename = os.path.join(folder, 'HS.json')
        graphS["Son"] = graphS.pop("Hon")
        graphS["Soff"] = graphS.pop("Hoff")

        # Keep the existing list format and comma/newline serialization.
        formatted_content = re.sub(r', *"', ',\n"', json.dumps(graphS, separators=[',', ':']))
        with open(filename, 'w') as f:
            f.write(formatted_content)

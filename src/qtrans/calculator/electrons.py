"""Electronic states and band layouts shared across calculator workflows."""

from qtrans.numerics.electronic import solve_electronic, transformed_eigh
from qtrans.core.electron_cache import electron_cache, spin_bands, window_candidates
from qtrans.core.timing import section
from qtrans.core.batch import get_k_batch_size
from qtrans.data.basis import basis_def_dicts
from qtrans.numerics.sparse import build_reciprocal_from_sparseMat
from qtrans.numerics.sparse import build_reciprocal_from_sparseMat_collinear_split
from qtrans.numerics.sparse import build_reciprocal_from_sparseMat_soc
from scipy.linalg import block_diag
from scipy.linalg import eigh
import numpy as np
import torch


def electron_states(calculator, k_grid, bands=None, *, values_only=False):
    """Request compact band axes, supporting existing one-argument providers."""
    if isinstance(calculator, _ElectronMixin):
        return calculator._elec_cal_torch(k_grid, bands=bands, values_only=values_only)
    energy, waves = calculator._elec_cal_torch(k_grid)
    if bands is not None:
        energy = energy[bands]
        if not values_only:
            waves = waves[:, bands]
    return energy, None if values_only else waves


def electron_energies(calculator, k_grid, bands=None):
    return electron_states(calculator, k_grid, bands, values_only=True)[0]


def band_energies(calculator, k_grid, bands):
    if calculator.spinor_mode != 'collinear':
        return electron_energies(calculator, k_grid, bands)
    e = electron_energies(calculator, k_grid, spin_bands(calculator, bands))
    return np.stack(np.split(e, 2))


def band_states(calculator, k_grid, bands):
    """Select the same physical band numbers for each collinear spin."""
    if calculator.spinor_mode != 'collinear':
        return electron_states(calculator, k_grid, bands)
    indices = spin_bands(calculator, bands)
    e, v = electron_states(calculator, k_grid, indices)
    return np.stack(np.split(e, 2)), np.stack(np.split(v, 2, axis=1))


def point_states(calculator, point, bands):
    """Single-k states with the singleton k axis removed."""
    e, v = band_states(calculator, point, bands)
    return e[..., 0], v[..., 0, :, :]


def final_states(calculator, k, q_grid, bands):
    """Yield final states in q order, amortizing setup over bounded k+q batches."""
    if not isinstance(calculator, _ElectronMixin) or getattr(calculator, 'electron_solver', 'auto') == 'legacy':
        for q in q_grid:
            yield point_states(calculator, k + q, bands)
        return
    # Leave room for the two collinear channels and the stacked output.
    copies = 4 if calculator.spinor_mode == 'collinear' else 2
    width = max(1, get_k_batch_size(calculator, max_batch=64 * copies) // copies)
    for start in range(0, len(q_grid), width):
        points = k + q_grid[start:start + width]
        energies, waves = band_states(calculator, points, bands)
        for i in range(len(points)):
            yield energies[..., i], waves[..., i, :, :]


def window_states(calculator, k, q_grid, bands, lower, upper):
    """Yield original q indices, omitting only known out-of-window points."""
    for start in range(0, len(q_grid), 1024):
        block = q_grid[start:start + 1024]
        ids = window_candidates(calculator, k + block, bands, lower, upper)
        for i, state in zip(ids, final_states(calculator, k, block[ids], bands)):
            yield start + i, state


class _ElectronMixin:
    def _elec_cal_torch(self, k_grid, *, bands=None, values_only=False):
        """Preserve the original full-band API and flattened spin ordering."""
        points = np.asarray(k_grid, dtype=np.float64).reshape(-1, 3)
        count = self.norbs * (2 if self.spinor_mode == 'collinear' else 1)
        full = bands is None
        if full:
            bands = np.arange(count)
        else:
            bands = np.asarray(bands)
            if bands.ndim != 1 or (bands.size and bands.dtype.kind not in 'iu'):
                raise ValueError('Expected one-dimensional integer band indices.')
            if np.any(bands < 0) or np.any(bands >= count):
                raise IndexError('Electronic band index out of range.')
            bands = bands.astype(np.intp, copy=False)
        if not np.isfinite(points).all():
            raise ValueError('Electronic k points must be finite.')
        if (len(points) and len(bands) and
                (getattr(self, 'electron_solver', 'auto') == 'legacy'
                 or self.graph_data.H_cell.dtype not in (np.float64, np.complex128)
                 or self.graph_data.S_cell.dtype != np.float64)):
            with section("Electron", "legacy_solve"):
                e, v = self._elec_cal_legacy(points)
            if full:
                return e, None if values_only else v
            return e[bands], None if values_only else v[:, bands]
        energies = np.empty((len(bands), len(points)))
        waves = None if values_only else np.empty(
            (len(points), len(bands), self.norbs), dtype=np.complex128)
        if len(points) and len(bands):
            track = (not full if not values_only else getattr(self, 'bands_indices', None) is not None)
            cache = electron_cache(self) if track else None
            with section("Electron", "electronic_states"):
                if cache is not None and not values_only:
                    cache.solve(solve_electronic, self, points, bands, energies, waves)
                else:
                    solve_electronic(self, points, bands, values_only, energies, waves)
                    if cache is not None:
                        # Reuse the Fermi-level calculation without retaining full spectra.
                        selected = spin_bands(self, self.bands_indices) if full else bands
                        cache.remember(points, selected, energies[selected] if full else energies)
        return energies, waves

    def _elec_cal_legacy(self, k_grid):
        k_vec = k_grid.reshape(-1, 3)
        if self.spinor_mode == 'nc':
            eigen = []
            eigen_vecs = []
            for ik in range(len(k_vec)):
                # SK shape: (1, norbs/2, norbs/2) to (norbs/2, norbs/2)
                SK = build_reciprocal_from_sparseMat(self.graph_data.S_cell, k_vec[[ik]], self.graph_data.nbr_shift_of_cell)
                SK = np.squeeze(SK, axis=0)
                I = np.identity(2, dtype=SK.dtype)
                SK = np.kron(I,SK)
                # HK shape: (1, norbs, norbs) to (norbs, norbs)
                HK = build_reciprocal_from_sparseMat(self.graph_data.H_cell, k_vec[[ik]], self.graph_data.nbr_shift_of_cell)
                HK = np.squeeze(HK, axis=0)
                L = np.linalg.cholesky(SK)
                L_t = np.transpose(L.conj())
                L_inv = np.linalg.inv(L)
                L_t_inv = np.linalg.inv(L_t)
                Hs_np = np.matmul(np.matmul(L_inv, HK), L_t_inv)
                Hs = torch.from_numpy(Hs_np).to(torch.complex128).contiguous()
                w, v = torch.linalg.eigh(Hs)
                # The first eigen value is related to the v[:, 0]
                v = np.matmul(L_t_inv, v.numpy())
                eigen.append(w.numpy())
                eigen_vecs.append(v)
            eigen = np.swapaxes(np.array(eigen), 0, 1) # (norbs, nks)
            eigen_vecs = np.array(eigen_vecs) # (nks, norbs, norbs)
            eigen_vecs = np.swapaxes(eigen_vecs, -1, -2)
        elif self.spinor_mode == 'collinear':
            eigen = []
            eigen_vecs = []
            for ik in range(len(k_vec)):
                # SK shape: (1, norbs, norbs) to (norbs, norbs)
                SK = build_reciprocal_from_sparseMat(self.graph_data.S_cell, k_vec[[ik]], self.graph_data.nbr_shift_of_cell)
                SK = np.squeeze(SK, axis=0)
                # HK shape: (2, 1, norbs, norbs) to (2, norbs, norbs)
                HK = build_reciprocal_from_sparseMat_collinear_split(self.graph_data.H_cell, k_vec[[ik]], self.graph_data.nbr_shift_of_cell)
                HK = np.squeeze(HK, axis=1)
                L = np.linalg.cholesky(SK)
                L_t = np.transpose(L.conj())
                L_inv = np.linalg.inv(L)
                L_t_inv = np.linalg.inv(L_t)
                Hs_list = []
                for ispin in range(2):
                    Hs = np.matmul(np.matmul(L_inv, HK[ispin]), L_t_inv)
                    Hs_list.append(Hs)
                Hs_np = np.stack(Hs_list, axis=0)
                Hs = torch.from_numpy(Hs_np).to(torch.complex128).contiguous()
                # w shape: (2, norbs)
                # v shape: (2, norbs, norbs)
                w, v = torch.linalg.eigh(Hs)
                # The first eigen value is related to the v[ispin, :, 0]
                v = np.matmul(L_t_inv[None, :, :], v.numpy())
                eigen.append(w.numpy())
                eigen_vecs.append(v)
            eigen = np.array(eigen)
            eigen = eigen.reshape(-1, 2*self.norbs)
            eigen = np.swapaxes(eigen, 0, 1) # (2*norbs, nks)
            eigen_vecs = np.array(eigen_vecs) # (nks, 2, norbs, norbs)
            eigen_vecs = np.swapaxes(eigen_vecs, -1, -2) # (nks, 2, norbs, norbs)
            eigen_vecs = eigen_vecs.reshape(-1, 2*self.norbs, self.norbs) # (nks, 2*norbs, norbs)
        else:
            eigen = []
            eigen_vecs = []
            for ik in range(len(k_vec)):
                SK = build_reciprocal_from_sparseMat(self.graph_data.S_cell, k_vec[[ik]], self.graph_data.nbr_shift_of_cell)
                SK = np.squeeze(SK, axis=0)
                HK = build_reciprocal_from_sparseMat(self.graph_data.H_cell, k_vec[[ik]], self.graph_data.nbr_shift_of_cell)
                HK = np.squeeze(HK, axis=0)
                w, v = transformed_eigh(HK, SK)
                eigen.append(w)
                eigen_vecs.append(v)
            eigen = np.swapaxes(np.array(eigen), 0, 1) # (norbs, nks)
            eigen_vecs = np.array(eigen_vecs) # (nks, norbs, norbs)
            eigen_vecs = np.swapaxes(eigen_vecs, -1, -2)
        return eigen, eigen_vecs

    def _elec_cal(self, k_grid):
        k_vec = k_grid.reshape(-1, 3)
        SK = build_reciprocal_from_sparseMat(self.graph_data.S_cell, k_vec, self.graph_data.nbr_shift_of_cell)
        # Calculate the electron wave function
        if self.spinor_mode == 'nc':
            HK = build_reciprocal_from_sparseMat_soc(self.graph_data.H_cell, k_vec, self.graph_data.nbr_shift_of_cell)
            I = np.identity(2, dtype=SK.dtype)
            SK = np.kron(I,SK)

            # diagonalization
            eigen = []
            eigen_vecs = []
            for ik in range(len(k_vec)):
                w, v = eigh(a=HK[0, ik], b=SK[ik])
                eigen.append(w)
                eigen_vecs.append(v)
                
            eigen = np.swapaxes(np.array(eigen), 0, 1) # (norbs, nk)
            eigen_vecs = np.array(eigen_vecs) # (nk, norbs, norbs)
            eigen_vecs = np.swapaxes(eigen_vecs, -1, -2)
            
            lamda = np.einsum('nai, nij, naj -> na', np.conj(eigen_vecs), SK, eigen_vecs).real
            lamda = 1/np.sqrt(lamda) # shape: (nk, norbs)
            eigen_vecs = eigen_vecs*lamda[:,:,None]

        elif self.spinor_mode == 'collinear':
            # HK shape: (2, nks, norbs, norbs)
            HK = build_reciprocal_from_sparseMat_collinear_split(self.graph_data.H_cell, k_vec, self.graph_data.nbr_shift_of_cell)
            _, nks, norbs, _ = HK.shape
            # diagonalization
            eigen = []
            eigen_vecs = []
            for ik in range(nks):
                w_up, v_up = eigh(a=HK[0, ik], b=SK[ik])
                w_down, v_down = eigh(a=HK[1, ik], b=SK[ik])
                eigen.append([w_up, w_down])
                eigen_vecs.append([v_up, v_down])

            eigen = np.array(eigen)
            eigen = eigen.reshape(nks, 2*norbs)
            eigen = np.swapaxes(np.array(eigen), 0, 1) # (2*norbs, nks)
            eigen_vecs = np.array(eigen_vecs) # (nks, 2, norbs, norbs)
            eigen_vecs = np.swapaxes(eigen_vecs, -1, -2) # (nks, 2, norbs, norbs)
            eigen_vecs = eigen_vecs.reshape(nks, 2*norbs, norbs) # (nks, 2*norbs, norbs)
            
            lamda = np.einsum('nai, nij, naj -> na', np.conj(eigen_vecs), SK, eigen_vecs).real
            lamda = 1.0 / np.sqrt(lamda) # shape: (nks, 2*norbs)
            eigen_vecs = eigen_vecs * lamda[:,:,None]

        else:
            HK = build_reciprocal_from_sparseMat(self.graph_data.H_cell, k_vec, self.graph_data.nbr_shift_of_cell)
        
            # diagonalization
            eigen = []
            eigen_vecs = []
            for ik in range(len(k_vec)):
                w, v = eigh(a=HK[ik], b=SK[ik])
                eigen.append(w)
                eigen_vecs.append(v)
                
            eigen = np.swapaxes(np.array(eigen), 0, 1) # (norbs, nk)
            eigen_vecs = np.array(eigen_vecs) # (nk, norbs, norbs)
            eigen_vecs = np.swapaxes(eigen_vecs, -1, -2)
            
            lamda = np.einsum('nai, nij, naj -> na', np.conj(eigen_vecs), SK, eigen_vecs).real
            lamda = 1/np.sqrt(lamda) # shape: (nk, norbs)
            eigen_vecs = eigen_vecs*lamda[:,:,None]
        
        return eigen, eigen_vecs

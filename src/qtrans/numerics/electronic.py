"""Batched Fourier assembly and generalized Hermitian solves for scalar electrons."""

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.sparse import csr_matrix

from qtrans.core.batch import DEFAULT_K_BATCH_MEM_MIB
from qtrans.core.constants import QTcts

# This is a solver compatibility guard, not an energy window or a band average.
_NEAR_GAP = 1.e-5 / QTcts.HARTREEtoEV


def transformed_eigh(h, s, values_only=False):
    """Reproduce the original use of both triangles of H before diagonalization."""
    lower = np.linalg.cholesky(s)
    inv = np.linalg.inv(lower)
    adj_inv = np.linalg.inv(lower.conj().T)
    standard = inv @ np.ascontiguousarray(h) @ adj_inv
    tensor = torch.from_numpy(standard).to(torch.complex128).contiguous()
    if values_only:
        return torch.linalg.eigvalsh(tensor).numpy(), None
    w, v = torch.linalg.eigh(tensor)
    return w.numpy(), adj_inv @ v.numpy()


class FourierMatrices:
    """Reuse real-space coefficients while the calculator owns this H/S pair."""

    def __init__(self, graph, budget):
        self.sources = (graph.H_cell, graph.S_cell)
        self.budget = budget
        self.n = graph.H_cell.shape[-1]
        self.coefficients = [a.reshape(len(a), -1).T for a in self.sources]
        self.sparse = False
        self.cache_bytes = 0
        # CSR helps large sparse problems, but conversion alone can cost more
        # than a short path. Defer the one-time scan until several points arrive.
        self.points = 0
        self.consider_sparse = sum(a.nbytes for a in self.sources) >= 16 * 1024**2

    def matches(self, graph, budget):
        return (self.sources[0] is graph.H_cell and self.sources[1] is graph.S_cell
                and self.budget == budget)

    def _prepare(self):
        self.consider_sparse = False
        nnz = sum(np.count_nonzero(a) for a in self.coefficients)
        size = sum(a.size for a in self.coefficients)
        # Allow 64-bit indices and reserve half the budget for assembly.
        estimate = 16 * nnz + 16 * (self.n**2 + 1)
        if nnz > 0.25 * size or estimate > self.budget // 2:
            return
        self.coefficients = [csr_matrix(a) for a in self.coefficients]
        self.cache_bytes = sum(a.data.nbytes + a.indices.nbytes + a.indptr.nbytes
                               for a in self.coefficients)
        self.sparse = True

    def blocks(self, points, shifts):
        self.points += len(points)
        if self.consider_sparse and self.points >= 16:
            self._prepare()
        # The previous block may still be alive when the generator advances.
        # Budget two sets of H, S, phases and their transposed real views.
        per_point = 64 * (self.n**2 + len(shifts))
        width = max(1, min(8, (self.budget - self.cache_bytes) // per_point))
        for start in range(0, len(points), width):
            k = points[start:start + width]
            phase = np.exp(2j * np.pi * (k @ shifts.T))
            # Interleave cos and sin columns so one real multiply per matrix
            # produces complex128 entries without upcasting all coefficients.
            p = np.ascontiguousarray(phase.T).view(np.float64)
            h, s = (np.ascontiguousarray(a @ p).view(np.complex128).T.reshape(
                len(k), self.n, self.n) for a in self.coefficients)
            yield start, h, s


def solve_scalar(calculator, points, bands, values_only, energies, waves):
    """Fill (band,k) energies and optionally (k,band,orbital) wavefunctions."""
    graph = calculator.graph_data
    budget = int(getattr(calculator, 'k_batch_mem', DEFAULT_K_BATCH_MEM_MIB)) * 1024**2
    matrices = getattr(calculator, '_fourier_matrices', None)
    if matrices is None or not matrices.matches(graph, budget):
        matrices = FourierMatrices(graph, budget)
        calculator._fourier_matrices = matrices

    # Subset drivers still reduce the full matrix. For wide windows a full
    # divide-and-conquer solve followed by indexing is usually faster.
    n = matrices.n
    pad = 0 if values_only else 1
    lo = max(0, int(bands.min()) - pad)
    hi = min(n - 1, int(bands.max()) + pad)
    if hi - lo + 1 <= n // 4:
        options = dict(driver='gvx', subset_by_index=(lo, hi))
    else:
        options = dict(driver='gvd')
        lo = 0
    take = bands - lo
    # Examine only gaps touching requested bands, including window boundaries.
    gaps = np.union1d(take[take > 0] - 1, take[bands < n - 1])
    for start, h, s in matrices.blocks(points, graph.nbr_shift_of_cell):
        for i, (a, b) in enumerate(zip(h, s), start):
            # LAPACK reads only one triangle. Do not silently discard a
            # materially different upper half on imperfect input graphs.
            defect = np.maximum(np.max(np.abs(a - a.conj().T)),
                                np.max(np.abs(b - b.conj().T)))
            if not np.isfinite(defect):
                raise ValueError('Non-finite electronic Hamiltonian or overlap.')
            if defect > 1.e-12:
                # Some OpenMX graphs contain small asymmetric terms. Reuse the
                # fast Fourier assembly but preserve the old transformation.
                w, v = transformed_eigh(a, b, values_only)
                if values_only:
                    energies[:, i] = w[bands]
                    continue
                w, v = w[lo:], v[:, lo:]
            else:
                # A finite defect above already excludes NaNs and infinities.
                result = eigh(a, b, eigvals_only=values_only, check_finite=False, **options)
                if values_only:
                    energies[:, i] = result[take]
                    continue
                w, v = result
            if not np.any(np.diff(w)[gaps] <= _NEAR_GAP):
                energies[:, i] = w[take]
                waves[i] = v[:, take].T
                continue
            # A degenerate eigenbasis is not unique. Keep the original gauge
            # for per-band observables, including a window cutting a multiplet.
            w, v = calculator._elec_cal_legacy(points[i:i + 1])
            energies[:, i] = w[bands, 0]
            waves[i] = v[0, bands]

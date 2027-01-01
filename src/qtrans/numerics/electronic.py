"""Batched Fourier assembly and generalized Hermitian solves for scalar, collinear and spinor states."""

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.sparse import csr_matrix

from qtrans.core.batch import DEFAULT_K_BATCH_MEM_MIB
from qtrans.core.constants import QTcts
from qtrans.core.timing import section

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
        # Collinear H has two independent channels. A spinor H is one
        # coupled matrix, with a smaller, spin-independent overlap.
        h, s = self.sources
        channels = tuple(h) if h.ndim == 4 else (h,)
        self.coefficients = [a.reshape(len(a), -1).T for a in (*channels, s)]
        self.entries = sum(a.shape[0] for a in self.coefficients)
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
        counts = [np.count_nonzero(a) for a in self.coefficients]
        nnz = sum(counts)
        size = sum(a.size for a in self.coefficients)
        # Allow 64-bit indices and reserve half the budget for assembly.
        estimate = sum((a.dtype.itemsize + 8) * count + 8 * (a.shape[0] + 1)
                       for a, count in zip(self.coefficients, counts))
        if nnz > 0.25 * size or estimate > self.budget // 2:
            return
        self.coefficients = [csr_matrix(a) for a in self.coefficients]
        self.cache_bytes = sum(a.data.nbytes + a.indices.nbytes + a.indptr.nbytes
                               for a in self.coefficients)
        self.sparse = True

    def blocks(self, points, shifts):
        self.points += len(points)
        if self.consider_sparse and self.points >= 16:
            with section("Electron", "prepare_fourier"):
                self._prepare()
        # The previous block may still be alive when the generator advances.
        # Budget two sets of H, S, phases and their transposed real views.
        per_point = 32 * self.entries + 64 * len(shifts)
        width = max(1, min(8, (self.budget - self.cache_bytes) // per_point))
        for start in range(0, len(points), width):
            k = points[start:start + width]
            with section("Electron", "assemble_hs"):
                phase = np.exp(2j * np.pi * (k @ shifts.T))
                # Interleave cos and sin columns so one real multiply per matrix
                # produces complex128 entries without upcasting all coefficients.
                p = np.ascontiguousarray(phase.T).view(np.float64)
                # Complex spin mixing needs the original phase, including sin.
                blocks = []
                for a in self.coefficients:
                    data = a @ phase.T if a.dtype.kind == 'c' else a @ p
                    blocks.append(np.ascontiguousarray(data).view(np.complex128).T)
                overlap = blocks.pop().reshape(len(k), *self.sources[1].shape[-2:])
            yield start, [b.reshape(len(k), self.n, self.n) for b in blocks], overlap


def _band_window(n, bands, values_only):
    """Choose the driver and guard bands within one independent spectrum."""
    # Subset drivers still reduce the full matrix. For wide windows a full
    # divide-and-conquer solve followed by indexing is usually faster.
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
    return lo, take, gaps, options


def _solve_point(h, overlap, channels, values_only, energies, waves):
    """Return False if a requested eigenvector needs the original gauge."""
    # LAPACK reads only one triangle. On asymmetric input retain the old
    # transformation, sharing the inverse overlap factor between both spins.
    defect = np.max(np.abs(overlap - overlap.conj().T))
    for spin, _, _ in channels:
        a = h[spin]
        defect = np.maximum(defect, np.max(np.abs(a - a.conj().T)))
    if not np.isfinite(defect):
        raise ValueError('Non-finite electronic Hamiltonian or overlap.')
    asymmetric = defect > 1.e-12
    if asymmetric:
        selected = [h[spin] for spin, _, _ in channels]
        batch = selected[0][None] if len(selected) == 1 else np.stack(selected)
        full_e, full_v = transformed_eigh(batch, overlap, values_only)
    for j, (spin, rows, window) in enumerate(channels):
        lo, take, gaps, options = window
        if asymmetric:
            w = full_e[j, lo:]
            if not values_only:
                v = full_v[j, :, lo:]
        else:
            result = eigh(h[spin], overlap, eigvals_only=values_only, check_finite=False, **options)
            if values_only:
                energies[rows] = result[take]
                continue
            w, v = result
        if not values_only:
            if np.any(np.diff(w)[gaps] <= _NEAR_GAP):
                return False
            waves[rows] = v[:, take].T
        energies[rows] = w[take]
    return True


def solve_electronic(calculator, points, bands, values_only, energies, waves):
    """Fill (band,k) energies and optional (k,band,orbital) wavefunctions."""
    graph = calculator.graph_data
    budget = int(getattr(calculator, 'k_batch_mem', DEFAULT_K_BATCH_MEM_MIB)) * 1024**2
    matrices = getattr(calculator, '_fourier_matrices', None)
    if matrices is None or not matrices.matches(graph, budget):
        matrices = FourierMatrices(graph, budget)
        calculator._fourier_matrices = matrices

    n = matrices.n
    # Preserve arbitrary order and duplicates in the flattened up/down API.
    # Coincident energies in opposite collinear channels do not mix.
    if calculator.spinor_mode == 'collinear':
        channels = []
        for spin in range(2):
            rows = np.flatnonzero(bands // n == spin)
            if rows.size:
                window = _band_window(n, bands[rows] - spin * n, values_only)
                channels.append((spin, rows, window))
    else:
        channels = [(0, slice(None), _band_window(n, bands, values_only))]

    spinor = calculator.spinor_mode == 'nc'
    first_degenerate = False
    for start, h, s in matrices.blocks(points, graph.nbr_shift_of_cell):
        with section("Electron", "solve_blocks"):
            for j, overlap in enumerate(s):
                i = start + j
                if spinor:
                    # Expand S only at the current k, never in real space.
                    overlap = np.kron(np.eye(2), overlap)
                if _solve_point([block[j] for block in h], overlap, channels, values_only,
                                energies[:, i], None if values_only else waves[i]):
                    continue
                # Reproduce the original gauge even if the window cuts a multiplet.
                # In centrosymmetric nonmagnetic SOC systems every k can be paired.
                # Avoid a second solve at every point of such a wave request.
                if spinor and i == 0:
                    first_degenerate = True
                paired = first_degenerate and i == 1
                for index in range(i, len(points) if paired else i + 1):
                    w, v = calculator._elec_cal_legacy(points[index:index + 1])
                    energies[:, index] = w[bands, 0]
                    waves[index] = v[0, bands]
                if paired:
                    return

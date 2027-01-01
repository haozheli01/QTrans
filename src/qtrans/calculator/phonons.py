"""Shared phonon solver for fractional q coordinates."""

import numpy as np

from qtrans.core.constants import QTcts
from qtrans.core.timing import section, timed


# Limit temporary complex matrices independently of the requested output.
_WORK_BYTES = 64 * 1024**2


class _PhononKernelMixin:
    def _phonon_cal(self, q_grid, *, values_only=False):
        return self._solve_phonons(q_grid, values_only=values_only, batch=False)

    def _phonon_cal_q_batch(self, q_grid):
        # Keep the established conductivity backend. For other callers use
        # dm.run, including at Gamma where NAC can rotate degenerate vectors.
        return self._solve_phonons(q_grid, values_only=False, batch=True)

    @timed("Phonon")
    def _solve_phonons(self, q_grid, *, values_only, batch):
        points = np.ascontiguousarray(np.asarray(q_grid, dtype=float).reshape(-1, 3))
        n = 3 * self.natoms
        freq = np.empty((len(points), n))
        vectors = None if values_only else np.empty((len(points), n, n), complex)
        if not len(points):
            return freq, vectors

        # Phonopy setters prepare a new object when force constants or NAC
        # change. Reuse it within the call, including its Gonze dataset.
        dm = getattr(self.phonon, 'dynamical_matrix', None)
        if dm is None and hasattr(self.phonon, '_set_dynamical_matrix'):
            self.phonon._set_dynamical_matrix()
            dm = self.phonon.dynamical_matrix
        solver = None
        if batch and dm is not None:
            try:
                from phonopy.harmonic.dynamical_matrix import run_dynamical_matrix_solver_c as solver
            except ImportError:
                pass
        reuse = callable(getattr(dm, 'run', None)) and hasattr(type(dm), 'dynamical_matrix')
        width = max(1, min(4096, _WORK_BYTES // (16 * n * n * (1 if values_only else 2))))
        for start in range(0, len(points), width):
            block = points[start:start + width]
            with section("Phonon", "dynamical_matrices"):
                if solver is not None:
                    matrices = solver(dm, block)
                else:
                    matrices = np.empty((len(block), n, n), complex)
                    for i, q in enumerate(block):
                        if reuse:
                            dm.run(q)
                            # Copy before run() can overwrite the same buffer.
                            matrices[i] = dm.dynamical_matrix
                        else:
                            matrices[i] = self.phonon.get_dynamical_matrix_at_q(q)
            with section("Phonon", "diagonalize_blocks"):
                if values_only:
                    w = np.linalg.eigvalsh(matrices)
                    # sqrt amplifies roundoff around zero. Preserve the original
                    # signed acoustic/soft modes without clipping imaginary ones.
                    scale = np.max(np.abs(w), axis=1)
                    weak = np.min(np.abs(w), axis=1) <= np.sqrt(np.finfo(float).eps) * scale
                    for i in np.flatnonzero(weak):
                        w[i] = np.linalg.eigh(matrices[i])[0]
                else:
                    w, v = np.linalg.eigh(matrices)
                    vectors[start:start + len(block)] = v.swapaxes(1, 2)
                    del v
            del matrices
            freq[start:start + len(block)] = np.sqrt(np.abs(w)) * np.sign(w) * QTcts.PHONOPYtoHARTREE
        return freq, vectors

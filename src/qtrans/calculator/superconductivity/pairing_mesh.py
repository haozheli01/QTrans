"""Superconducting energy selection for the shared regular-mesh sweep."""

import numpy as np

from qtrans.calculator.epc_mesh import StateSelection


def pairing_selection(calc, table=None, mapping=None):
    def accept(energy, margin):
        distance = abs(energy - calc.efermi)
        if margin:
            return (distance <= calc.e_thr + margin).any(axis=1)
        return (distance < calc.e_thr).any(axis=1)

    def lookup(mesh, keys):
        # Only the established commensurate pairing table is periodic.
        # Eigenvectors still use unwrapped addresses.
        grid = mesh.unpack(keys) % mesh.denominator
        fbz = np.ravel_multi_index(grid.T, mesh.denominator, order='F')
        return table[mapping[fbz]]

    return StateSelection(accept, lookup=lookup if table is not None else None)

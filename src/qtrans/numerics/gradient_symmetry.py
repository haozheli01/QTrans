"""Crystal symmetry for Cartesian finite differences in scalar ABACUS LCAO.

All rotations act on column vectors. Preserve the actual primitive images
throughout, including when transforming both legs of a periodic graph.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import factorial

import numpy as np
import spglib
from scipy.linalg import block_diag, solve
from scipy.special import lpmv


@dataclass(frozen=True, eq=False)
class Operation:
    cart: np.ndarray            # column vector convention
    direct: np.ndarray          # primitive fractional
    supercell: np.ndarray       # supercell fractional
    atoms: np.ndarray           # source -> target primitive atom
    shifts: np.ndarray          # W f_i + t = f_{p(i)} + shifts_i
    aligned: np.ndarray         # FFT alignment when pivoting on each atom


def _grid(triple):
    grid = np.asarray(triple)
    if grid.shape != (3,) or not np.issubdtype(grid.dtype, np.integer) or (grid <= 0).any():
        raise ValueError('Expected three positive grid integers')
    return grid


def _integer(matrix):
    return np.allclose(matrix, np.rint(matrix), atol=1.e-8, rtol=0)


def operations(lattice, fractional, species, size, kmesh=None, fft=None, symprec=1.e-5):
    """Find crystallographic operations compatible with the requested grids.

    lattice has rows in Angstrom. Omitting a grid deliberately skips its check.
    This is a geometric filter. Check the actual electronic state separately.
    """
    lattice = np.asarray(lattice, float)
    f = np.asarray(fractional, float)
    z = np.asarray(species, int)
    size = _grid(size)
    if (size % 2 == 0).any():
        raise ValueError('QTrans requires odd supercell dimensions')
    sym = spglib.get_symmetry((lattice, f, z), symprec=symprec)
    if sym is None:
        raise ValueError('spglib could not resolve the symmetry')
    ops = []
    for w, t in zip(sym['rotations'], sym['translations']):
        ws = w * size[None, :] / size[:, None]
        if not _integer(ws):
            continue
        ws = np.rint(ws).astype(int)
        if kmesh is not None:
            k = _grid(kmesh)
            if not _integer(np.linalg.inv(ws).T * k[:, None] / k[None, :]):
                continue
        q = lattice.T @ w @ np.linalg.inv(lattice.T)
        if not np.allclose(q.T @ q, np.eye(3), atol=1.e-7, rtol=0):
            continue
        delta = (f @ w.T + t)[:, None] - f[None, :]
        matches = (np.linalg.norm((delta - delta.round()) @ lattice, axis=2) < symprec)
        matches &= z[:, None] == z[None, :]
        if not (np.all(matches.sum(0) == 1) and np.all(matches.sum(1) == 1)):
            raise ValueError('Ambiguous atom mapping')
        p = matches.argmax(1)
        shifts = np.rint(delta[np.arange(len(f)), p]).astype(int)
        aligned = np.ones(len(f), bool)
        if fft is not None:
            g = _grid(fft)
            if not _integer(ws * g[:, None] / g[None, :]):
                continue
            # Bring the perturbed atom back to the central cell in the SCF box.
            center = size // 2
            offset = (center - w @ center + t - shifts) * g / size
            aligned = np.max(abs(offset - offset.round()), axis=1) < 1.e-6
        ops.append(Operation(q, w, ws, p, shifts, aligned))
    # In a nonprimitive cell several operations can have Q=I. Prefer the
    # true identity so an explicitly computed displacement always maps to itself.
    return sorted(ops, key=lambda op: (np.linalg.norm(op.cart - np.eye(3)),
                                      np.count_nonzero(op.atoms != np.arange(len(z)))))


def central_plan(ops, *, forward=False):
    """Return {full SCF index: (representative, operation)}. Add pristine 0 separately."""
    if not ops:
        raise ValueError("Missing identity operation")
    n = len(ops[0].atoms)
    plan = {}
    count = (3 if forward else 6) * n
    for index in range(count):
        if index+1 in plan:
            continue
        atom, axis = divmod(index % (3*n), 3)
        for op in ops:
            if not op.aligned[atom]:
                continue
            vector = op.cart[:, axis] * (1 if index < 3*n else -1)
            if not np.allclose(vector, vector.round(), atol=1.e-7, rtol=0):
                continue
            d = np.argmax(abs(vector))
            target = 3*op.atoms[atom] + d + 1 + (3*n if vector[d] < 0 else 0)
            if target <= count:
                plan.setdefault(target, (index+1, op))
    if len(plan) != count:
        raise ValueError('Operations do not cover all signed displacements')
    return plan


def edge_map(op, pivot, info):
    """Return target atom and image shift for every source supercell atom.

    For edge i -> j+R use R' = W_sc R + wrap[j] - wrap[i] BEFORE the R'=0 cut.
    """
    cells = np.asarray(info['cell_shift_of_each_atom'])
    atoms = np.asarray(info['s2u_list'])
    size = np.ptp(cells, axis=0) + 1
    mapped = cells @ op.direct.T + op.shifts[atoms] - op.shifts[pivot]
    wrap = (mapped + size//2) // size
    lookup = {(a, *r): i for i, (a, r) in enumerate(zip(atoms, cells))}
    target = np.array([lookup[(a, *r)] for a, r in zip(op.atoms[atoms], mapped - wrap*size)])
    if len(np.unique(target)) != len(cells):
        raise ValueError('Supercell map is not bijective')
    return target, wrap


def _harmonics(ell, points):
    """ABACUS real Y_lm in order 0, +1, -1, ... with p = (z, -x, -y)."""
    x, y, z = points.T
    phi = np.arctan2(y, x)
    values = []
    for m in range(ell + 1):
        norm = (2*ell + 1) * factorial(ell-m) / (4*np.pi * factorial(ell+m))
        radial = np.sqrt(norm * (2 if m else 1)) * lpmv(m, ell, z.clip(-1, 1))
        values.append(radial * np.cos(m*phi))
        if m:
            values.append(radial * np.sin(m*phi))
    return np.array(values)


@lru_cache(maxsize=512)
def _angular_rotation(rotation, ell):
    # Product of two degree-l harmonics. This quadrature is exact through
    # degree 2l, including for rotations mixing z with x/y and reflections.
    q = np.asarray(rotation).reshape(3, 3)
    z, weights = np.polynomial.legendre.leggauss(ell + 1)
    nphi = 2*ell + 1
    phi = np.arange(nphi) * (2*np.pi / nphi)
    z = np.repeat(z, nphi)
    xy = np.sqrt(1-z*z) * np.tile(np.exp(1j*phi), ell+1)
    xyz = np.column_stack((xy.real, xy.imag, z))
    weights = np.repeat(weights, nphi) * (2*np.pi / nphi)
    block = (_harmonics(ell, xyz @ q.T) * weights) @ _harmonics(ell, xyz).T
    block[abs(block) < 1.e-13] = 0
    unit = abs(abs(block)-1) < 1.e-13
    block[unit] = np.sign(block[unit])
    return block


def orbital_rotation(q, shells):
    """Real harmonic representation, repeated for each radial function."""
    if not np.allclose(q.T @ q, np.eye(3), atol=1.e-7, rtol=0):
        raise ValueError("Expected an orthogonal operation")
    blocks = []
    for ell, count in enumerate(shells):
        if count:
            blocks.extend([_angular_rotation(tuple(q.ravel()), ell)] * count)
    return block_diag(*blocks)


def rotated_block(graph, info, op, pivot, shells, padding, field, batch=512, pivot_rows=False):
    """Return a QTrans R'=0 dense H (Ha) or S, rows ordered by (cell, orbital).

    graph is a single nonmagnetic packed ABACUS graph. shells and padding
    contain one entry per primitive atom, with active padded indices in file
    order. For large systems stream one matrix at a time.
    """
    if field not in ('H', 'S') or batch < 1:
        raise ValueError('Expected H or S and a positive batch size')
    if hasattr(graph, 'iHon') or hasattr(graph, 'spin_vec'):
        raise ValueError('Only nonmagnetic scalar ABACUS graphs are supported')
    if len(shells) != len(info['species']) or len(padding) != len(shells):
        raise ValueError('Expected shell counts and padding for every primitive atom')
    atoms = np.asarray(info['s2u_list'])
    dst, wrap = edge_map(op, pivot, info)
    edges = np.asarray(graph.edge_index)
    images = np.asarray(graph.cell_shift)
    if (edges.ndim != 2 or edges.shape[0] != 2 or images.shape != (edges.shape[1], 3)
            or not np.issubdtype(edges.dtype, np.integer) or not _integer(images)
            or np.any(edges < 0) or np.any(edges >= len(atoms))):
        raise ValueError("Invalid graph edge or periodic image")
    i, j = edges
    shifts = np.rint(images).astype(int) @ op.supercell.T + wrap[j] - wrap[i]
    keep = np.flatnonzero((shifts == 0).all(1))
    indices = np.arange(len(atoms))
    i, j = np.r_[i[keep], indices], np.r_[j[keep], indices]
    if len(np.unique(i*len(atoms)+j)) != len(i):
        raise ValueError('Duplicate edges in rotated R=0 block')
    if not np.array_equal(np.asarray(graph.z), np.asarray(info['species'])[atoms]):
        raise ValueError('Supercell species or atom order mismatch')
    start = np.r_[0, np.cumsum([len(mask) for mask in padding])]
    ci = np.array([info['cell_index_map'][tuple(r)] for r in info['cell_shift_of_each_atom']])
    base = (ci*start[-1] + start[atoms])[dst]
    dim = len(info['cell_index_map'])*start[-1]
    if pivot_rows:
        center = info["p2s_indices"][pivot]
        row_base = base[center]
        nrows = len(padding[pivot])
    else:
        row_base, nrows = 0, dim
    result = np.zeros((nrows, dim))
    off = np.asarray(graph[field+'off'])
    on = np.asarray(graph[field+'on'])
    if np.iscomplexobj(off) or np.iscomplexobj(on):
        raise ValueError('Expected real ABACUS matrices')
    width = int(np.sqrt(on[0].size))
    if off.size != len(shifts)*width**2 or on.size != len(atoms)*width**2:
        raise ValueError('Expected scalar, square orbital blocks')
    off = off.reshape(len(shifts), width, width)
    on = on.reshape(len(atoms), width, width)
    masks = [np.asarray(m, int) for m in padding]
    rotations = [orbital_rotation(op.cart, shell) for shell in shells]
    for a, mask in enumerate(masks):
        if (rotations[a].shape[0] != len(mask) or len(set(mask)) != len(mask)
                or np.any(mask < 0) or np.any(mask >= width)
                or not np.array_equal(mask, masks[op.atoms[a]])
                or tuple(shells[a]) != tuple(shells[op.atoms[a]])):
            raise ValueError('Incompatible basis on symmetry-related atoms')
    for a, left in enumerate(rotations):
        if pivot_rows and a != pivot:
            continue
        for b, right in enumerate(rotations):
            ids = np.flatnonzero((atoms[i] == a) & (atoms[j] == b))
            if pivot_rows:
                ids = ids[i[ids] == center]
            for k in range(0, len(ids), batch):
                ids_batch = ids[k:k+batch]
                split = np.searchsorted(ids_batch, len(keep))
                raw = np.concatenate((off[keep[ids_batch[:split]]], on[i[ids_batch[split:]]]))
                sub = raw[:, masks[a][:, None], masks[b]]
                rows = base[i[ids_batch], None] - row_base + np.arange(len(left))
                cols = base[j[ids_batch], None] + np.arange(len(right))
                result[rows[:, :, None], cols[:, None, :]] = left @ sub @ right.T
    return result


def central_gradients(graphs, plan, info, shells, padding, step, onsite, *, forward=False):
    """Yield (atom, axis, G) one matrix at a time for a reduced Cartesian plan.

    graphs is keyed by ORIGINAL QTrans configuration number, including zero.
    step is in Bohr. onsite[a][axis] is the unpadded dSon matrix (1/Bohr).
    G is in Ha/Bohr, flattened over (cell, orbital) on each leg. The caller
    must verify identical SCF settings and actual displacements before use.
    """
    n = len(shells)
    if not np.isfinite(step) or step <= 0 or set(plan) != set(range(1, (3 if forward else 6)*n+1)):
        raise ValueError('Expected a positive step and complete signed plan')
    if {0, *(i for i, _ in plan.values())} - set(graphs):
        raise ValueError('Missing pristine or representative graphs')
    ident = plan[1][1]
    if (not np.allclose(ident.cart, np.eye(3)) or
            not np.array_equal(ident.atoms, np.arange(n))):
        raise ValueError('First representative must use the identity operation')

    def block(index, op, pivot, field):
        return rotated_block(graphs[index], info, op, pivot, shells, padding,
                             field, pivot_rows=(index != 0 and field == 'S'))

    h0 = block(0, ident, 0, 'H')
    s0 = block(0, ident, 0, 'S')
    x = solve(s0, h0)
    start = np.r_[0, np.cumsum([len(mask) for mask in padding])]
    center = info['cell_index_map'][(0, 0, 0)]
    for index in range(1, 3*n+1):
        a, axis = divmod(index-1, 3)
        sl = slice(center*start[-1]+start[a], center*start[-1]+start[a+1])
        dh = np.zeros_like(h0)
        ds = np.zeros_like(s0[sl])
        terms = [(1, index)] if forward else [(1, index), (-1, index+3*n)]
        for sign, key in terms:
            seed, op = plan[key]
            pivot = (seed-1) % (3*n) // 3
            h = block(seed, op, pivot, 'H')
            s = block(seed, op, pivot, 'S')
            # Rotate the change, cancelling grid-dependent equilibrium offsets.
            if op is ident:
                h -= h0
                s -= s0[sl]
            else:
                h -= block(0, op, pivot, 'H')
                s -= rotated_block(graphs[0], info, op, pivot, shells, padding,
                                   'S', pivot_rows=True)
            dh += sign*h
            ds += sign*s
            del h, s
        dh /= len(terms)*step
        ds /= -len(terms)*step
        ds[:, sl] = onsite[a][axis]
        correction = ds @ x
        dh[sl] += correction
        dh[:, sl] += correction.T
        yield a, axis, dh

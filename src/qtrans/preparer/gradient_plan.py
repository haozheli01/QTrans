"""Persist signed Cartesian displacements and match packed ABACUS structures."""
import numpy as np

from qtrans.core.constants import QTcts
from qtrans.numerics.gradient_symmetry import Operation, central_plan, operations


def make_plan(lattice, fractional, species, size, method, step, symprec):
    """Lattice and step in Bohr, crystallographic tolerance in Angstrom."""
    if not np.isfinite(symprec) or symprec <= 0:
        raise ValueError("grad_epc.symprec must be finite and positive (Angstrom)")
    ops = operations(lattice * QTcts.BOHRtoANG, fractional, species, size,
                     symprec=symprec)
    plan = central_plan(ops, forward=method == "forward")
    # Store plain arrays and integers, independent of Python class paths and
    # the order in which future spglib versions enumerate the space group.
    used = list(dict.fromkeys(op for _, op in plan.values()))
    return dict(version=1, method=method, step_bohr=step, symprec=symprec,
                lattice_bohr=lattice, fractional=fractional, size=size,
                operations=[dict(cart=o.cart, direct=o.direct, supercell=o.supercell,
                                 atoms=o.atoms, shifts=o.shifts) for o in used],
                targets={k: (int(seed), used.index(op)) for k, (seed, op) in plan.items()})


def restore_plan(info, lattice, fractional, species, method, step):
    meta = info["grad_symmetry"]
    if meta["version"] != 1:
        raise ValueError("Unsupported grad_symmetry mapping version")
    if (method not in ("central", "forward") or method != meta["method"]
            or not np.isclose(step, meta["step_bohr"], atol=1.e-10, rtol=0)):
        raise ValueError("fd_method or epc_sc_disp differs from the saved displacement plan")
    if (not np.array_equal(species, info["species"])
            or not np.allclose(lattice, meta["lattice_bohr"], atol=1.e-6, rtol=0)
            or not np.allclose(fractional, meta["fractional"], atol=1.e-7, rtol=0)):
        raise ValueError("Primitive structure or atom order differs from mat_info_sc.npy")
    n = len(species)
    size = meta["size"]
    if (not np.array_equal(np.ptp(info["cell_shift_array"], axis=0)+1, size)
            or not np.array_equal(info["s2u_list"][info["p2s_indices"]], np.arange(n))
            or np.any(info["cell_shift_of_each_atom"][info["p2s_indices"]])):
        raise ValueError("Invalid supercell mapping in mat_info_sc.npy")
    ops = [Operation(**entry, aligned=np.ones(n, bool)) for entry in meta["operations"]]
    plan = {k: (s, ops[i]) for k, (s, i) in meta["targets"].items()}
    count = (6 if method == "central" else 3) * n
    if set(plan) != set(range(1, count+1)):
        raise ValueError("Incomplete Cartesian displacement plan")
    for target, (seed, op) in plan.items():
        a, d = divmod((seed-1) % (3*n), 3)
        b, e = divmod((target-1) % (3*n), 3)
        sign = 1 if (seed <= 3*n) == (target <= 3*n) else -1
        if (seed not in plan or plan[seed][0] != seed or op.atoms[a] != b
                or not np.allclose(op.cart[:, d], sign*np.eye(3)[e], atol=1.e-7, rtol=0)):
            raise ValueError(f"Invalid symmetry mapping for displacement {target}")
    return plan


def match_graphs(dataset, info, plan, nao_max=None):
    """Packed graph keys may be renumbered or shuffled. Match in STRU images."""
    meta = info["grad_symmetry"]
    size = meta["size"]
    lattice = meta["lattice_bohr"]
    cell = size[:, None] * lattice
    atoms = info["s2u_list"]
    species = np.asarray(info["species"])[atoms]
    positions = (meta["fractional"][atoms] + info["cell_shift_of_each_atom"] + size//2) @ lattice
    step = meta["step_bohr"]
    # Packed coordinates are float32. Never guess when the sign is ambiguous.
    tol = max(2.e-5, 2*np.finfo(np.float32).eps * max(abs(cell).max(), abs(positions).max()))
    if step <= 4*tol:
        raise ValueError("epc_sc_disp too small for float32 graph matching")
    required = {0, *(seed for seed, _ in plan.values())}
    result = {}
    for graph in dataset:
        if nao_max is not None:
            for field in ("Hon", "Son"):
                if np.asarray(graph[field]).size != len(atoms)*nao_max**2:
                    raise ValueError(f"{field} is incompatible with the scalar nao_max setting")
        if (not np.array_equal(np.asarray(graph.z), species)
                or not np.allclose(np.asarray(graph.cell).reshape(3, 3), cell, rtol=0, atol=tol)):
            raise ValueError("Unexpected supercell or species order in gradient graph")
        pos = np.asarray(graph.pos)
        if pos.shape != positions.shape or not np.isfinite(pos).all():
            raise ValueError("Invalid gradient graph positions")
        delta = pos - positions
        hits = np.argwhere(abs(delta) > tol)
        if len(hits) == 0:
            index = 0
        elif len(hits) == 1:
            i, d = hits[0]
            a = atoms[i]
            if i != info["p2s_indices"][a] or abs(abs(delta[i, d])-step) > tol:
                raise ValueError("Displacement centre or magnitude mismatch")
            index = 3*a+d+1 + (3*len(info["species"]) if delta[i, d] < 0 else 0)
        else:
            raise ValueError("Expected one Cartesian displacement in the original STRU images")
        if index in result or index not in required:
            raise ValueError(f"Duplicate or unexpected gradient configuration {index}")
        result[index] = graph
    if set(result) != required:
        raise ValueError(f"Missing gradient configurations {sorted(required-set(result))}")
    return result

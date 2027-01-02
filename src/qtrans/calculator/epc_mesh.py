"""Shared electron-phonon scheduling for regular meshes and arbitrary k paths.

q owners keep the phonons and the output. Electronic owners see each distinct
address once, regardless of how the q points were partitioned. In lattice
coordinates with denominator L=lcm(K,Q), every pair has address

    a = i*(L/K) + j*(L/Q).

All users of a given address have the same initial residue modulo L/Q.
This lets us process disjoint sets of initial states without a global wave
table. Never reduce a modulo L: the stored reciprocal basis can be float32.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from typing import Callable, Optional

import numpy as np
from mpi4py import MPI

from qtrans.calculator.electrons import electron_energies, electron_states
from qtrans.core.batch import get_k_batch_size
from qtrans.core.electron_cache import SCREEN_MARGIN
from qtrans.core.logging import log, time_logger
from qtrans.core.timing import section
from qtrans.parallel.mpi import _splitmix64, get_q_rank_index_parts, local_stage


@dataclass
class MeshAddresses:
    denominator: np.ndarray
    shape: np.ndarray
    initial: np.ndarray
    phonon: np.ndarray
    residue: np.ndarray

    @classmethod
    def build(cls, k_size, q_size, k_frac, q_frac):
        k, q = (np.asarray(mesh, dtype=np.int64) for mesh in (k_size, q_size))
        # Bound the mixed-radix scalar key before doing arithmetic in int64.
        if 8 * prod(map(int, k)) * prod(map(int, q)) > np.iinfo(np.int64).max:
            return None
        d = np.lcm(k, q)
        shape = 2*d + 1
        if prod(map(int, shape)) > np.iinfo(np.int64).max:
            return None
        scaled = []
        for mesh, frac in ((k, k_frac), (q, q_frac)):
            integer = np.rint(frac * mesh).astype(np.int64)
            if not np.array_equal(integer / mesh, frac) or np.any(2*abs(integer) > mesh):
                return None
            scaled.append(integer * (d // mesh))
        x, y = scaled
        stride = np.array([shape[1]*shape[2], shape[2], 1], dtype=np.int64)
        # Zero offset is applied only once, so packed k and q remain additive.
        return cls(d, shape, (x + d) @ stride, y @ stride, (x % (d // q)) @ stride)

    def unpack(self, keys):
        return np.column_stack(np.unravel_index(keys, self.shape)) - self.denominator

    def points(self, calc, keys):
        return calc._frac2car(self.unpack(keys) / self.denominator)

    def groups(self, width):
        """Pack small residues together, never split one across k groups."""
        order = np.argsort(self.residue, kind='stable')
        cuts = np.flatnonzero(np.diff(self.residue[order])) + 1
        first = last = 0
        for end in (*cuts, len(order)):
            if last > first and end - first > width:
                yield order[first:last]
                first = last
            last = end
        if last > first:
            yield order[first:last]


@dataclass
class PathAddresses(MeshAddresses):
    """Unwrapped path k plus regular q. Never use the Fermi mesh as a path.

    Two path points can share a final state only if their difference in
    q-grid units is integral. Compare exact input floats as rationals to
    avoid merging nearby cuts or crossing zone boundaries. Missing a
    roundoff-separated coincidence only costs an extra solve.
    """
    origins: np.ndarray
    lower: np.ndarray

    @classmethod
    def from_path(cls, k, q, size):
        size = np.asarray(size, dtype=np.int64)
        iq = np.rint(q * size).astype(np.int64)
        if not np.array_equal(iq / size, q) or np.any(2*abs(iq) > size):
            return None
        integer = np.empty(k.shape, dtype=np.int64)
        labels = np.empty(len(k), dtype=np.int64)
        residues = {}
        if not np.all(np.isfinite(k)) or np.any(abs(k * size) > 2**52):
            return None
        for i, row in enumerate(k):
            parts = [divmod(Fraction(float(x)) * int(n), 1) for x, n in zip(row, size)]
            integer[i] = [part[0] for part in parts]
            rem = tuple(part[1] for part in parts)
            labels[i] = residues.setdefault(rem, len(residues))
        lower = integer.min(axis=0, initial=0) - size // 2
        span = integer.max(axis=0, initial=0) + size // 2 - lower + 1
        shape = (max(1, len(residues)), *map(int, span))
        if prod(shape) > np.iinfo(np.int64).max:
            return None
        stride = np.array([shape[2]*shape[3], shape[3], 1], dtype=np.int64)
        initial = labels * prod(shape[1:]) + (integer - lower) @ stride
        origins = np.array(list(residues), dtype=float).reshape(-1, 3)
        return cls(size, shape, initial, iq @ stride, labels, origins, lower)

    def points(self, calc, keys):
        label, *coords = np.unravel_index(keys, self.shape)
        return calc._frac2car((self.origins[label] + (np.column_stack(coords) + self.lower))
                              / self.denominator)


def projection_tiles(indices, costs, capacity):
    """Tile by active (k,band) count, keeping multi-band k points intact."""
    first = used = 0
    for i, ik in enumerate(indices):
        if used and used + costs[ik] > capacity:
            yield indices[first:i]
            first, used = i, 0
        used += costs[ik]
    if first < len(indices):
        yield indices[first:]


def _maximum(comm, value):
    return value if comm is None else comm.allreduce(value, op=MPI.MAX)


def _counts(comm, destinations):
    if comm is None:
        counts = np.array([len(destinations)], dtype=np.int64)
        return counts, counts
    send = np.bincount(destinations, minlength=comm.Get_size()).astype(np.int64)
    recv = np.empty_like(send)
    comm.Alltoall(send, recv)
    return send, recv


def _exchange(comm, rows, send, recv, dtype):
    """Typed exchange. Rows are grouped by destination, including empty ranks."""
    if comm is None:
        return rows
    with local_stage(comm, 'prepare EPC exchange'):
        width = prod(rows.shape[1:])
        if max(int(send.sum()), int(recv.sum())) * width > np.iinfo(np.int32).max:
            raise OverflowError('EPC exchange exceeds MPI count limit.')
        result = np.empty((int(recv.sum()), *rows.shape[1:]), dtype=rows.dtype)
        rows = np.ascontiguousarray(rows)
    with section('MPI', 'pairing_exchange'):
        comm.Alltoallv([rows, send*width, dtype], [result, recv*width, dtype])
    return result


@dataclass(frozen=True)
class StateSelection:
    """Mode policy. Rows of energies are points, columns are selected bands.

    accept(energies, margin) returns one boolean per point. A positive
    margin is used only for preliminary values-only screening. lookup, if
    supplied, returns authoritative energies, including for accumulation.
    A pair_filter instead prunes individual (k,q) requests before routing
    and always uses the directly solved energies for accepted waves.
    """
    accept: Callable
    energies_only: bool = False
    lookup: Optional[Callable] = None
    pair_filter: Optional[Callable] = None

    def __post_init__(self):
        if self.pair_filter is not None and (self.energies_only or self.lookup is not None):
            raise ValueError('Pair-filtered states require a direct wavefunction solve.')


def _candidates(calc, mesh, keys, policy, batch):
    if policy.lookup is not None:
        energy = policy.lookup(mesh, keys)
        return policy.accept(energy, 0.), energy
    if policy.pair_filter is not None:
        return np.ones(len(keys), dtype=bool), None
    keep = np.empty(len(keys), dtype=bool)
    values = (np.empty((len(keys), len(calc.bands_indices)))
              if policy.energies_only else None)
    for start in range(0, len(keys), batch):
        sl = slice(start, start + batch)
        points = mesh.points(calc, keys[sl])
        energy = electron_energies(calc, points, calc.bands_indices).T
        if not np.isfinite(energy).all():
            raise ValueError('Non-finite k+q energy during mesh screening.')
        if values is not None:
            values[sl] = energy
        keep[sl] = policy.accept(energy, 0. if policy.energies_only else SCREEN_MARGIN)
    return keep, values


@dataclass
class _Route:
    # Outgoing waves are ordered by destination. Requested waves are ordered
    # by owner. These orders agree within each (owner, destination) pair.
    outgoing: np.ndarray
    destinations: np.ndarray
    requested: np.ndarray
    owners: np.ndarray
    keys: np.ndarray
    energy: Optional[np.ndarray]


def _route(calc, mesh, local, policy, batch, stats):
    """One request per (q rank, address), followed by one screen per owner."""
    comm = calc.comm
    with local_stage(comm, 'prepare EPC requests'):
        distinct = local[np.r_[True, local[1:] != local[:-1]]] if len(local) else local
        owners = (_splitmix64(distinct) % calc.rank_size).astype(np.int64)
        order = np.argsort(owners, kind='stable')
        requests = distinct[order]
    send, recv = _counts(comm, owners)
    incoming = _exchange(comm, requests, send, recv, MPI.INT64_T)
    with local_stage(comm, 'screen EPC final states'), section('Electron', 'pairing_screen'):
        keys, inverse = np.unique(incoming, return_inverse=True)
        keep, energy = _candidates(calc, mesh, keys, policy, batch)
        stats[1] += len(keys)
        stats[2] += int(keep.sum())
        # Preserve source order. The inverse permutation lets each requester
        # match the returned waves without sending a second copy of the keys.
        dest = np.repeat(np.arange(calc.rank_size), recv)
        flags = keep[inverse]
    accepted = _exchange(comm, flags, recv, send, MPI.C_BOOL)
    with local_stage(comm, 'compact EPC requests'):
        return _Route(incoming[flags], dest[flags], requests[accepted], owners[order][accepted],
                      keys[keep], None if energy is None else energy[keep])


def _wave_ranges(comm, outgoing, requested, limit):
    """Use disjoint key intervals so a popular state is never solved twice."""
    high = _maximum(comm, max(outgoing.max(initial=-1), requested.max(initial=-1)))
    if high < 0:
        return
    stack = [(0, int(high)+1)]
    while stack:
        lo, hi = stack.pop()
        src = (outgoing >= lo) & (outgoing < hi)
        dst = (requested >= lo) & (requested < hi)
        peak = _maximum(comm, max(int(src.sum()), int(dst.sum())))
        if not peak:
            continue
        if peak > limit and hi-lo > 1:
            mid = (lo+hi)//2
            stack.extend([(mid, hi), (lo, mid)])
        else:
            yield src, dst


def _energy_blocks(calc, route):
    """Return only accepted energies. Never allocate or solve wavefunctions."""
    with local_stage(calc.comm, 'pack final energies'):
        send = np.bincount(route.destinations, minlength=calc.rank_size)
        recv = np.bincount(route.owners, minlength=calc.rank_size)
        rows = route.energy[np.searchsorted(route.keys, route.outgoing)]
    yield route.requested, _exchange(calc.comm, rows, send, recv, MPI.DOUBLE), None


def _wave_blocks(calc, mesh, route, batch, budget):
    energy = route.energy
    nb = len(calc.bands_indices)
    width = nb * (1 + calc.norbs)
    # One row contains eigenvalues, followed by band-major wavefunctions.
    # Allow for both exchange buffers, owner states and contraction scratch.
    limit = max(1, budget // (4 * width * 16))
    for src, dst in _wave_ranges(calc.comm, route.outgoing, route.requested, limit):
        with local_stage(calc.comm, 'solve EPC final states'), section('Electron', 'pairing_waves'):
            unique, inverse = np.unique(route.outgoing[src], return_inverse=True)
            packed = np.empty((len(unique), width), dtype=np.complex128)
            for first in range(0, len(unique), batch):
                sl = slice(first, first + batch)
                points = mesh.points(calc, unique[sl])
                e, w = electron_states(calc, points, calc.bands_indices)
                packed[sl, :nb] = e.T if energy is None else energy[np.searchsorted(route.keys, unique[sl])]
                packed[sl, nb:] = w.reshape(len(points), -1)
            send = np.bincount(route.destinations[src], minlength=calc.rank_size)
            recv = np.bincount(route.owners[dst], minlength=calc.rank_size)
            rows = packed[inverse]
            del packed
        data = _exchange(calc.comm, rows, send, recv, MPI.DOUBLE_COMPLEX)
        del rows
        yield route.requested[dst], data[:, :nb].real, data[:, nb:].reshape(-1, nb, calc.norbs)


def _pair_blocks(calc, mesh, group, limit):
    """Bound pair metadata without allocating the Cartesian product up front."""
    qorder = np.argsort(mesh.phonon)
    q = mesh.phonon[qorder]
    k = mesh.initial[group]
    stack = [(0, prod(map(int, mesh.shape)))]
    while stack:
        lo, hi = stack.pop()
        starts = np.searchsorted(q, lo-k)
        counts = np.searchsorted(q, hi-k) - starts
        peak = _maximum(calc.comm, int(counts.sum()))
        if peak > limit and hi-lo > 1:
            mid = (lo+hi)//2
            stack.extend([(mid, hi), (lo, mid)])
        elif peak:
            with local_stage(calc.comm, 'index EPC requests'):
                ik = np.repeat(group, counts)
                offset = np.repeat(starts - (np.cumsum(counts)-counts), counts)
                iq = qorder[offset + np.arange(len(ik))]
                keys = mesh.initial[ik] + mesh.phonon[iq]
                # Sorted keys allow each wave block to visit only its own
                # interval, including when one residue needs many exchanges.
                order = np.argsort(keys, kind='stable')
                pairs = keys[order], ik[order], iq[order]
                del ik, iq, keys, order, offset
            yield pairs


def _contract(pairs, wave_block, tiles, projector, policy, accumulate, batch):
    """Map every active pair back to its own phases, weights and phonons."""
    keys, ik, iq = pairs
    returned, energy, waves = wave_block
    if not len(returned):
        return
    active = policy.accept(energy, 0.)
    if not active.any():
        return
    # A key can be requested by several pairs within this q partition.
    # Expand just those runs of equal keys that pass the exact energy test.
    which = np.flatnonzero(active)
    first = np.searchsorted(keys, returned[which])
    counts = np.searchsorted(keys, returned[which], side='right') - first
    row = np.repeat(which, counts)
    events = np.repeat(first - (np.cumsum(counts) - counts), counts) + np.arange(len(row))
    # Sort only surviving events. Projection tiles need not be contiguous in
    # the original IBZ table. Keep global initial ids for SparseProjector.
    block, nq, ntiles = tiles
    group = block[ik[events]] * nq + iq[events]
    # Keep a deterministic initial-state order independent of MPI owner.
    ordered = np.lexsort((ik[events], group))
    cuts = np.flatnonzero(np.diff(group[ordered])) + 1
    previous = None
    for positions in np.split(ordered, cuts):
        indices = events[positions]
        tile = block[ik[indices[0]]]
        if projector is not None and previous != tile and (previous is not None or ntiles > 1):
            projector.states.clear()
        previous = tile
        for start in range(0, len(positions), batch):
            sl = slice(start, start + batch)
            r = row[positions[sl]]
            accumulate(iq[indices[0]], ik[indices[sl]], energy[r],
                       None if waves is None else waves[r])


def mesh_enabled(calc):
    """Only the scalar, nonmagnetic regular-grid solver supports this layout."""
    return (getattr(calc, 'epc_mesh_reuse', False)
            and calc.spinor_mode == 'none' and not calc.soc_switch
            and calc.magnetic_type == 'none' and calc.electron_solver == 'auto'
            and getattr(calc, 'MC_sampling', 'none') == 'none')


def partition_q(calc, q_frac, use_split):
    """Order full q coordinates for _transport_prepare's contiguous split.

    Return the permutation too so rank-order gathers can restore file order.
    Prepartitioned transport inputs never enter this helper.
    """
    if use_split and getattr(calc, 'q_split_mode', 'contiguous') == 'hash-cyclic':
        parts = get_q_rank_index_parts(q_frac, calc.rank_size, 'hash-cyclic', calc.q_size)
        order = np.concatenate(parts)
        return q_frac[order], order
    return q_frac, np.arange(len(q_frac))


def _fractional(calc, points, size):
    # Invert the very same reciprocal lattice that built these Cartesian
    # points. The separately stored float32 direct lattice is not its inverse.
    basis = np.asarray(calc.graph_data.rec_latt, dtype=float)
    frac = np.linalg.solve(basis.T, np.asarray(points).T).T
    grid = np.rint(frac * size) / size
    # Reject shifts rather than silently snapping off-grid input.
    if not np.allclose(grid @ basis, points, rtol=0,
                       atol=16*np.finfo(float).eps*np.max(abs(basis))):
        return None
    return grid


def run_mesh(calc, k, q, policy, accumulate, *, projector=None, costs=None,
             fractional=False, enabled=True, path_frac=None):
    """Collectively try a mesh sweep, returning None for legacy fallback.

    All ranks provide the same ordered initial k list and their own local q
    list. accumulate(local_q, initial_ids, energies, waves) runs on the q
    owner, never inside a collective. It must not perform MPI operations.
    """
    mesh = None
    with local_stage(calc.comm, 'prepare EPC mesh'):
        if enabled and mesh_enabled(calc):
            if path_frac is not None:
                if len(k) != len(path_frac):
                    raise ValueError('Expected one fractional coordinate per path row.')
                q_frac = _fractional(calc, q, calc.q_size)
                if q_frac is not None:
                    mesh = PathAddresses.from_path(path_frac, q_frac, calc.q_size)
            else:
                if not fractional:
                    k = _fractional(calc, k, calc.k_size)
                    q = _fractional(calc, q, calc.q_size)
                if k is not None and q is not None:
                    mesh = MeshAddresses.build(calc.k_size, calc.q_size, k, q)
    ready = mesh is not None
    if calc.comm is not None:
        ready = calc.comm.allreduce(ready, op=MPI.LAND)
    if not ready:
        return None

    with local_stage(calc.comm, 'prepare EPC projections'):
        if costs is None:
            costs = np.ones(len(k), dtype=int)
        if len(costs) != len(k):
            raise ValueError('Expected one projection cost per initial k point.')
        capacity = 0
        if projector is not None and projector.enabled:
            capacity = projector.state_capacity(len(calc.nbr_shift_of_cell_sc),
                                                calc.norbs, calc._get_nbranches())
        if not capacity:
            capacity = max(1, int(np.sum(costs)), len(k))
    if calc.comm is not None:
        capacity = calc.comm.allreduce(capacity, op=MPI.MIN)
    if (path_frac is not None and len(mesh.origins) == len(k)
            and projector is not None and not policy.energies_only
            and policy.lookup is None and policy.pair_filter is None):
        stats = _local_path(calc, k, q, costs, projector, capacity, policy, accumulate)
    else:
        stats = _sweep(calc, mesh, costs, projector, capacity, policy, accumulate)
    calc._epc_mesh_stats = stats
    return stats


def _local_path(calc, k, q, costs, projector, capacity, policy, accumulate):
    """Disjoint path residues need no owner traffic or second energy solve."""
    batch = get_k_batch_size(calc)
    tiles = list(projection_tiles(np.arange(len(k)), costs, capacity))
    steps = len(tiles) * len(q)
    logger = time_logger(steps, 'local EPC path') if calc.rank == 0 else None
    stats = np.array([len(k)*len(q), len(k)*len(q), 0], dtype=np.int64)
    with local_stage(calc.comm, 'integrate local EPC path'):
        for itile, tile in enumerate(tiles):
            projector.states.clear()
            for iq, point in enumerate(q):
                for start in range(0, len(tile), batch):
                    ids = tile[start:start + batch]
                    e, w = electron_states(calc, k[ids] + point, calc.bands_indices)
                    keep = policy.accept(e.T, 0.)
                    stats[2] += int(keep.sum())
                    if keep.any():
                        accumulate(iq, ids[keep], e.T[keep], w[keep])
                if logger:
                    logger.step(itile * len(q) + iq + 1)
    if calc.comm is not None:
        calc.comm.Allreduce(MPI.IN_PLACE, stats, op=MPI.SUM)
    log(f'EPC path: {stats[0]} disjoint pairs, {stats[2]} inside the energy bound, '
        'no wave exchange.', rank=calc.rank)
    return stats


def _sweep(calc, mesh, costs, projector, capacity, policy, accumulate):
    """Collective over all ranks, even when a rank has no local q points."""
    batch = get_k_batch_size(calc)
    budget = min(512, calc.k_batch_mem) * 1024**2
    # Include both owner and requester buffers for the energy-only variant.
    pair_limit = max(1, budget // (192 + 32 * len(calc.bands_indices)))
    groups = list(mesh.groups(capacity))
    label = 'Pairing' if getattr(calc, 'cal_mode', '') == 'superconductivity' else 'EPC'
    logger = time_logger(len(groups), label + ' mesh groups') if calc.rank == 0 else None
    stats = np.zeros(3, dtype=np.int64)
    tile_id = np.empty(len(costs), dtype=np.int64)
    for step, group in enumerate(groups, 1):
        if projector is not None:
            projector.states.clear()
        tiles = list(projection_tiles(group, costs, capacity))
        for i, tile in enumerate(tiles):
            tile_id[tile] = i
        for pairs in _pair_blocks(calc, mesh, group, pair_limit):
            stats[0] += len(pairs[0])
            if policy.pair_filter is not None:
                with local_stage(calc.comm, 'filter EPC pairs'):
                    keep = policy.pair_filter(*pairs[1:])
                    pairs = tuple(x[keep] for x in pairs)
            route = _route(calc, mesh, pairs[0], policy, batch, stats)
            blocks = (_energy_blocks(calc, route) if policy.energies_only
                      else _wave_blocks(calc, mesh, route, batch, budget))
            for block in blocks:
                with local_stage(calc.comm, 'accumulate EPC pairs'):
                    _contract(pairs, block, (tile_id, len(mesh.phonon), len(tiles)),
                              projector, policy, accumulate, batch)
        if logger:
            logger.step(step)
    if calc.comm is not None:
        calc.comm.Allreduce(MPI.IN_PLACE, stats, op=MPI.SUM)
    kind = 'energy' if policy.energies_only else 'wave'
    log(f'{label} mesh: {stats[0]} pairs, '
        f'{stats[1]} distinct unwrapped final points, {stats[2]} {kind} candidates.',
        rank=calc.rank)
    return stats

"""Bounded electronic state reuse within one MPI rank and calculation."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


@dataclass
class ElectronStats:
    budget_mib: int
    requests: int = 0
    hits: int = 0
    duplicates: int = 0
    evictions: int = 0
    peak_bytes: int = 0
    energy_lookups: int = 0
    energy_hits: int = 0
    screened: int = 0
    inactive: int = 0


def summarize_electrons(samples):
    totals = {k: sum(getattr(s, k) for s in samples)
              for k in ('requests', 'hits', 'duplicates', 'evictions',
                        'energy_lookups', 'energy_hits', 'screened', 'inactive')}
    saved = totals['hits'] + totals['duplicates']
    return dict(totals, budget_mib=samples[0].budget_mib, reporting_ranks=len(samples),
                peak_bytes=max(s.peak_bytes for s in samples),
                hit_rate=saved / totals['requests'] if totals['requests'] else None)


class _Store:
    """LRU of independent arrays. Charge a metadata allowance per entry."""

    def __init__(self, budget):
        self.budget = budget
        self.used = 0
        self.data = OrderedDict()

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key][1]
        return None

    def put(self, key, *arrays):
        size = 640 + len(key[0]) + sum(a.nbytes for a in arrays)
        if size > self.budget:
            return 0
        if key in self.data:
            self.used -= self.data.pop(key)[0]
        evicted = 0
        while self.used + size > self.budget:
            self.used -= self.data.popitem(last=False)[1][0]
            evicted += 1
        self.data[key] = size, tuple(a.copy() for a in arrays)
        self.used += size
        return evicted


def spin_bands(calc, bands):
    bands = np.asarray(bands)
    if calc.spinor_mode == 'collinear':
        return np.concatenate((bands, bands + calc.norbs))
    return bands


class ElectronCache:
    def __init__(self, sources, mode, budget):
        self.sources = sources
        self.mode = mode
        self.stats = ElectronStats(budget)
        # A small separate table retains energy hints after waves are evicted.
        self.energies = _Store(budget * 1024**2 // 8)
        self.states = _Store(budget * 1024**2 - self.energies.budget)

    def observe(self):
        self.stats.peak_bytes = max(self.stats.peak_bytes, self.states.used + self.energies.used)

    def remember(self, points, bands, energies):
        selection = bands.astype(np.intp, copy=False).tobytes()
        for k, energy in zip(points, energies.T):
            self.energies.put((selection, k.tobytes()), energy)
        self.observe()

    def solve(self, solve, calc, points, bands, energies, waves):
        # Use exact Cartesian doubles. Folding or rounding could change the
        # phase on a finite-precision lattice or merge distinct path points.
        selection = bands.tobytes()
        self.stats.requests += len(points)
        missing = {}
        copies = []
        for i, k in enumerate(points):
            key = (selection, k.tobytes())
            saved = self.states.get(key)
            if saved is not None:
                energies[:, i], waves[i] = saved
                self.stats.hits += 1
            elif key in missing:
                copies.append((i, missing[key]))
            else:
                missing[key] = i
        if not missing:
            return
        if len(missing) == len(points):
            solve(calc, points, bands, False, energies, waves)
        else:
            ids = list(missing.values())
            e = np.empty((len(bands), len(ids)))
            v = np.empty((len(ids), *waves.shape[1:]), complex)
            solve(calc, points[ids], bands, False, e, v)
            energies[:, ids], waves[ids] = e, v
        for key, i in missing.items():
            self.stats.evictions += self.states.put(key, energies[:, i], waves[i])
            self.energies.put(key, energies[:, i])
        for i, source in copies:
            energies[:, i], waves[i] = energies[:, source], waves[source]
        self.stats.duplicates += len(copies)
        self.observe()


def electron_cache(calc):
    timer = getattr(calc, '_timer', None)
    budget = int(getattr(calc, 'electron_cache_mem', 0))
    if (not budget or timer is None or timer.finished or
            getattr(calc, 'electron_solver', 'auto') != 'auto'):
        return None
    graph = calc.graph_data
    sources = (graph.H_cell, graph.S_cell, graph.nbr_shift_of_cell)
    cache = timer.electron_cache
    if (cache is None or cache.mode != calc.spinor_mode or cache.stats.budget_mib != budget
            or any(a is not b for a, b in zip(cache.sources, sources))):
        timer.electron_cache = cache = ElectronCache(sources, calc.spinor_mode, budget)
    return cache


# Energy hints may come from an eigenvalue-only driver. Expand the rejection
# boundary in Hartree, then apply the original exact tests after solving.
SCREEN_MARGIN = 1.e-7


def window_candidates(calc, points, bands, lower, upper):
    """Keep unknown points and any point with a potentially active spin/band.

    No symmetry, interpolation or additional eigensolves are used.
    """
    cache = electron_cache(calc)
    if cache is None or not len(bands):
        return np.arange(len(points))
    selection = spin_bands(calc, bands).astype(np.intp, copy=False).tobytes()
    known, values = [], []
    for i, k in enumerate(np.asarray(points, dtype=np.float64)):
        hint = cache.energies.get((selection, k.tobytes()))
        if hint is not None and np.isfinite(hint[0]).all():
            known.append(i)
            values.append(hint[0])
    cache.stats.energy_lookups += len(points)
    if not known:
        return np.arange(len(points))
    cache.stats.energy_hits += len(known)
    keep = np.ones(len(points), dtype=bool)
    energy = np.asarray(values).reshape(len(known), -1, len(bands))
    lo = np.asarray(lower).reshape(-1, 1) - SCREEN_MARGIN
    hi = np.asarray(upper).reshape(-1, 1) + SCREEN_MARGIN
    keep[known] = np.any((energy >= lo) & (energy <= hi), axis=(1, 2))
    cache.stats.screened += int((~keep).sum())
    return np.flatnonzero(keep)

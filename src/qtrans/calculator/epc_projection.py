"""Local short-range EPC projections for filtered k and q loops."""
import numpy as np
from scipy.sparse import csr_matrix

from qtrans.core.epc_cache import cache_mib, cache_stats
from qtrans.extensions import epc_project_initial_sparse, prepare_sparse_grad_cache
from qtrans.extensions.native import has_epc_projection


def projection_cache(gradient):
    """QTrans stores every block of one gradient in the same numeric type."""
    sample = next(iter(gradient.values()), None)
    if sample is not None and np.iscomplexobj(sample[0]):
        return prepare_sparse_grad_cache(gradient, True)
    return prepare_sparse_grad_cache(gradient)


def spinor_epc_uncached(gradient, phase, final_phase, waves, final_waves, phonons, factors):
    """Contract one CSR block at a time without storing cell projections.

    The original sparse pair kernel reads real doubles only. Even with
    caching disabled the spinor gradient must retain its imaginary part.
    """
    electronic = np.zeros((len(waves), len(final_waves), len(factors)), complex)
    left = final_waves.conj()
    for (i, j, atom, axis), data in gradient.items():
        block = csr_matrix(data, shape=(waves.shape[1], waves.shape[1]))
        pair = left @ (block @ waves.T)
        electronic[:, :, 3 * atom + axis] += final_phase[i].conj() * phase[j] * pair.T
    modes = (phonons * factors[:, :, None]).reshape(len(factors), -1)
    return electronic @ modes.T


def _mode_factors(freq, mass):
    scale = np.zeros((len(freq), len(mass)))
    np.divide(1., np.sqrt(2. * np.abs(freq[:, None]) * mass[None, :]),
              out=scale, where=freq[:, None] != 0)
    return scale


class SparseProjector:
    """Cache D|n,k> only within a single fixed band selection and spin channel.

    Source ids must refer to the same waves and Bloch phases across calls. Use
    global ids before batch filtering, never positions within a filtered batch.
    Use single_args for real-only kernels that need complex spinor amplitudes.
    """

    def __init__(self, calculator, grad_mat, cache=None, *, spins=1, complex_data=False):
        self.mass = np.asarray(calculator.atomic_mass)
        self.stats = cache_stats(calculator)
        self.budget = cache_mib(calculator) * 1024**2 // spins
        self.complex_data = complex_data
        self.enabled = ((complex_data or getattr(calculator, 'spinor_mode', 'none') != 'nc')
                        and self.budget > 0 and has_epc_projection())
        self.gradient = grad_mat
        self.cache = cache
        self.states = {}
        self.spin_states = [self.states]

    @classmethod
    def for_spins(cls, calculator):
        """Account for both live spin caches against a single rank budget."""
        pair = [cls(calculator, grad, spins=2) for grad in calculator.grad_mat]
        for projector in pair:
            projector.spin_states = [p.states for p in pair]
        return pair

    def state_capacity(self, cells, orbitals, displacements):
        """Persistent complex128 projections, reserving half for scratch."""
        state_bytes = 16 * cells * orbitals * displacements
        return self.budget // (2 * state_bytes) if state_bytes else 0

    def single_args(self, ik, phase_k, phase_kpq, wave_k, wave_kpq, freq, phvec_wap, **masks):
        """One k,q pair for kernels whose unprojected CSR reader is real-only."""
        projected = self.args(ik, phase_k, phase_kpq, wave_k, wave_kpq, freq, phvec_wap, **masks)
        if projected or not self.complex_data:
            return projected
        return (spinor_epc_uncached(self.gradient, phase_k, phase_kpq, wave_k, wave_kpq,
                                    phvec_wap, _mode_factors(freq, self.mass)),)

    def args(self, ik, phase_k, phase_kpq, wave_k, wave_kpq, freq, phvec_wap,
             *, initial=None, final=None, matches=None):
        """Optional trailing native argument, complex g_SR[k,n,m,branch].

        A scalar call omits the leading k dimension. C still handles branch
        selection, complex long-range addition, RMP subtraction and weights.
        """
        if not self.enabled:
            if self.budget:
                self.stats.unsupported_fallbacks += 1
            else:
                self.stats.budget_fallbacks += 1
            return ()
        batch = phase_k.ndim == 2
        ids = np.atleast_1d(ik)
        nk, nb, nm = len(ids), wave_k.shape[-2], wave_kpq.shape[-2]
        nc, no, ns = phase_k.shape[-1], wave_k.shape[-1], len(freq)
        if not nk or not nc or not no or not nm or not nb or not ns:
            return ()
        state_bytes = 16 * nc * no * ns
        output_bytes = 16 * nk * nb * nm * ns
        # Reserve half for persistent states. Leave space for one miss, its
        # phased input, the mode matrix and the temporary orbital projection.
        capacity = self.state_capacity(nc, no, ns)
        scratch = 16 * (nc * no + no * ns + 2 * ns * ns + nm * (no + 2 * ns))
        if not capacity or output_bytes + state_bytes + scratch > self.budget // 2:
            self.stats.budget_fallbacks += 1
            return ()
        if self.cache is None:
            self.cache = projection_cache(self.gradient)

        active = np.ones((nk, nb), bool) if initial is None else np.asarray(initial).reshape(nk, nb)
        targets = np.ones((nk, nm), bool) if final is None else np.asarray(final).reshape(nk, nm)
        if matches is not None:
            # Self-energy shares a (final,branch) mask across all initial bands.
            paired = np.any(matches, axis=-1).reshape(nk, -1, nm)
            if paired.shape[1] == 1:
                targets = targets & paired[:, 0]
            else:
                paired &= targets[:, None, :]
                paired &= active[:, :, None]
                targets = paired.any(axis=1)
                active = paired.any(axis=2)

        scale = _mode_factors(freq, self.mass)
        modes = (phvec_wap * scale[:, :, None]).reshape(ns, -1)
        out = np.zeros((nk, nb, nm, ns), dtype=np.complex128)
        for index in np.flatnonzero(active.any(axis=1) & targets.any(axis=1)):
            p = phase_kpq[index] if batch else phase_kpq
            final_waves = wave_kpq[index] if batch else wave_kpq
            bands = np.flatnonzero(targets[index])
            left = final_waves[bands].conj()
            for n in np.flatnonzero(active[index]):
                key = (int(ids[index]), int(n))
                state = self.states.get(key)
                if state is None:
                    self.stats.misses += 1
                    phase = phase_k[index] if batch else phase_k
                    wave = wave_k[index, n] if batch else wave_k[n]
                    x = np.ascontiguousarray(phase[:, None] * wave, dtype=np.complex128)
                    state = epc_project_initial_sparse(self.cache, x[None], len(self.mass))[0]
                    # Keep a stable subset for repeated full k sweeps. In
                    # scalar k-outer loops, always retain the current source.
                    if not batch and len(self.states) >= capacity:
                        self.states.pop(next(iter(self.states)))
                        self.stats.evictions += 1
                    if len(self.states) < capacity:
                        self.states[key] = state
                        self.stats.observe(sum(map(len, self.spin_states)), state.nbytes,
                                           capacity * len(self.spin_states))
                    else:
                        self.stats.uncached += 1
                else:
                    self.stats.hits += 1
                orbital = np.einsum('i,ims->ms', p.conj(), state)
                out[index, n, bands] = (left @ orbital) @ modes.T
        return (out if batch else out[0],)


class DenseProjector:
    """Reuse dense initial projections without expanding a cut supercell."""

    def __init__(self, calculator):
        self.cells = np.asarray(calculator.cell_cut_list, dtype=int)
        self.stats = cache_stats(calculator)
        self.budget = cache_mib(calculator) * 1024**2
        self.states = {}

    def pair(self, gradient, phase, final_phase, wave, final_wave):
        """One complex amplitude per displaced atom/direction, before mode mixing."""
        cells = self.cells
        if not cells.size:
            return None
        # Dense gradients use compact cell indices, phases use the full cell list.
        initial_phase = phase[cells]
        # Include the actual wave and phase because different MPI senders may
        # reuse the same local k and band ids. Distinguish the spin gradients.
        key = (gradient.ctypes.data, initial_phase.tobytes(), wave.tobytes())
        state = self.states.get(key)
        if state is None:
            size = 16 * len(cells) * len(wave) * gradient.shape[-2] * 3
            capacity = self.budget // (size + initial_phase.nbytes + wave.nbytes)
            if not capacity:
                self.stats.budget_fallbacks += 1
                return None
            if len(self.states) >= capacity:
                self.states.pop(next(iter(self.states)))
                self.stats.evictions += 1
            self.stats.misses += 1
            source = initial_phase[:, None] * wave
            state = np.einsum('ijmnad,jn->imad', gradient, source)
            self.states[key] = state
            self.stats.observe(len(self.states), state.nbytes, capacity)
        else:
            self.stats.hits += 1
        return np.einsum('i,m,imad->ad', final_phase[cells].conj(), final_wave.conj(), state)

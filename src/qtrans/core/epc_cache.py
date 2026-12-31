"""Per-job EPC projection counters. Only scalar values travel between MPI ranks."""

from dataclasses import dataclass

from qtrans.core.defaults import calculator_default_parameters


def cache_mib(calculator):
    default = calculator_default_parameters['advanced']['epc_cache_mem']
    return int(getattr(calculator, 'epc_cache_mem', default))


@dataclass
class CacheStats:
    budget_mib: int
    hits: int = 0
    misses: int = 0
    uncached: int = 0
    evictions: int = 0
    budget_fallbacks: int = 0
    unsupported_fallbacks: int = 0
    path_builds: int = 0
    path_uses: int = 0
    peak_states: int = 0
    peak_bytes: int = 0
    state_bytes: int = 0
    capacity: int = 0

    def observe(self, count, size, capacity):
        # Payload only. Do not include CSR metadata, temporary arrays or keys.
        self.peak_states = max(self.peak_states, int(count))
        self.peak_bytes = max(self.peak_bytes, int(count * size))
        self.state_bytes = max(self.state_bytes, int(size))
        self.capacity = max(self.capacity, int(capacity))


def cache_stats(calculator):
    """Use the active job's counters, without keeping any projection arrays alive."""
    timer = getattr(calculator, '_timer', None)
    if timer is None:
        return CacheStats(cache_mib(calculator))
    if getattr(timer, 'epc_cache', None) is None:
        timer.epc_cache = CacheStats(cache_mib(calculator))
    return timer.epc_cache


def summarize_cache(samples):
    """Sum events, take rank maxima for storage, and weight hits by lookups."""
    sums = ('hits', 'misses', 'uncached', 'evictions', 'budget_fallbacks',
            'unsupported_fallbacks', 'path_builds', 'path_uses')
    maxima = ('peak_states', 'peak_bytes', 'state_bytes', 'capacity')
    result = {key: sum(getattr(s, key) for s in samples) for key in sums}
    result.update({key: max(getattr(s, key) for s in samples) for key in maxima})
    lookups = result['hits'] + result['misses']
    result.update(budget_mib=samples[0].budget_mib, reporting_ranks=len(samples),
                  hit_rate=result['hits'] / lookups if lookups else None)
    return result


def cache_table(data):
    rate = data['hit_rate']
    percent = 'n/a' if rate is None else f'{rate:.2%}'
    lines = [
        'EPC PROJECTION CACHE',
        f"Budget per rank: {data['budget_mib']} MiB, reporting ranks {data['reporting_ranks']}",
        f"Rank maxima: peak {data['peak_bytes']/2**20:.3f} MiB, "
        f"resident states {data['peak_states']}, capacity {data['capacity']}, "
        f"state size {data['state_bytes']/2**20:.3f} MiB",
        f"All ranks: hits {data['hits']}, misses {data['misses']}, hit rate {percent}, "
        f"uncached builds {data['uncached']}, evictions {data['evictions']}",
    ]
    if data['path_builds']:
        lines.append(f"Fixed-k path: projected states {data['path_builds']}, "
                     f"state uses across q {data['path_uses']}")
    lines.append(f"Fallback calls: budget {data['budget_fallbacks']}, "
                 f"unsupported {data['unsupported_fallbacks']}")
    return '\n'.join(lines)

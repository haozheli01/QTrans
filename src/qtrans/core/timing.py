"""Inclusive wall-clock timings for one QTrans calculation or preparation."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter

from qtrans.core.electron_cache import ElectronStats, summarize_electrons
from qtrans.core.epc_cache import cache_table, summarize_cache


_current = ContextVar("qtrans_timer", default=None)


@contextmanager
def section(module, name):
    """Measure a coarse stage locally, including any nested work."""
    timer = _current.get()
    # Serial code may use the same packing helpers as the MPI workflows.
    if timer is None or (module == "MPI" and timer.ranks == 1):
        yield
        return
    # Keep one counter per distinct call path, never a trace of individual calls.
    parent = timer.path
    timer.path = path = parent + ((module, name),)
    counter = timer.paths.setdefault(path, [0.0, 0])
    counter[1] += 1
    start = perf_counter()
    try:
        yield
    finally:
        timer.path = parent
        counter[0] += perf_counter() - start


def timed(module):
    """Record a major function under its source name."""
    def decorate(func):
        return section(module, func.__name__)(func)
    return decorate


def _flatten(paths):
    # Sum within each rank before computing cross-rank maxima for time.json.
    records = {}
    for path, (seconds, calls) in paths.items():
        elapsed, count = records.get(path[-1], (0., 0))
        records[path[-1]] = (elapsed + seconds, count + calls)
    return records


def _statistics(records, total):
    # Different ranks can execute different functions, in different orders.
    groups = {}
    for rank, local in enumerate(records):
        for key, (seconds, calls) in local.items():
            groups.setdefault(key, []).append((rank, seconds, calls))
    for key, samples in groups.items():
        rank, seconds, calls = max(samples, key=lambda sample: sample[1])
        yield key, dict(max_s=seconds, mean_s=sum(s[1] for s in samples) / len(samples),
                        participants=len(samples), max_rank=rank, calls=calls,
                        avg_s=seconds / calls, percent=100 * seconds / total if total else 0.0)


def _summarize(records, total):
    return [dict(module=module, function=name, **stats)
            for (module, name), stats in _statistics(records, total)]


def _tree_rows(paths, total):
    # A worker can add a child to a branch already visited on rank zero.
    children = {}
    for path, stats in _statistics(paths, total):
        children.setdefault(path[:-1], []).append((path, stats))
    fork, end, line = "├─ ", "└─ ", "│  "
    try:
        (fork + end + line).encode(getattr(sys.stdout, "encoding", None) or "utf-8")
    except UnicodeEncodeError:
        fork, end, line = "|- ", "`- ", "|  "

    def walk(parent, prefix):
        siblings = children.get(parent, ())
        for i, (path, stats) in enumerate(siblings):
            last = i == len(siblings) - 1
            module, name = path[-1]
            yield prefix + (end if last else fork) + f"{module} / {name}", stats
            yield from walk(path, prefix + ("   " if last else line))

    yield from walk((), "")


def _table(report, paths):
    parallel = report["ranks"] > 1
    heading = ["MODULE / FUNCTION", "MAX/s" if parallel else "TIME/s"]
    if parallel:
        heading += ["MEAN/s", "RANKS"]
    heading += ["CALLS", "AVG/s", "PER/%"]
    if parallel:
        heading.append("MAX_RANK")
    # Total is root wall time through the final gather, not a per-rank sample.
    total = f"{report['total_s']:.4f}"
    summary = ["QTrans / total", total]
    if parallel:
        summary += ["-", "-"]
    summary += ["1", total, "100.00"]
    if parallel:
        summary.append("-")
    rows = [heading, summary]
    for label, row in _tree_rows(paths, report["total_s"]):
        cells = [label, f"{row['max_s']:.4f}"]
        if parallel:
            cells += [f"{row['mean_s']:.4f}", str(row["participants"])]
        cells += [str(row["calls"]), f"{row['avg_s']:.4f}", f"{row['percent']:.2f}"]
        if parallel:
            cells.append(str(row["max_rank"]))
        rows.append(cells)
    widths = [max(map(len, column)) for column in zip(*rows)]
    lines = ["  ".join(value.ljust(width) if i == 0 else value.rjust(width)
                       for i, (value, width) in enumerate(zip(row, widths))) for row in rows]
    rule = "-" * len(lines[0])
    title = "TIME STATISTICS"
    if report["status"] == "failed":
        title += " (partial)"
    return "\n".join([title, rule, lines[0], rule, *lines[1:], rule])


def _save(report, outdir):
    path = Path(outdir) / "time.json"
    index = 0
    while True:
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
            return path
        except FileExistsError:
            index += 1
            path = Path(outdir) / f"time-{index}.json"


class JobTimer:
    """Keep state per job, including configuration and imports for CLI runs."""

    def __init__(self, comm):
        self.comm = comm
        self.rank = comm.Get_rank() if comm is not None else 0
        self.ranks = comm.Get_size() if comm is not None else 1
        self.start = datetime.now().astimezone()
        self.origin = perf_counter()
        self.path = ()
        self.paths = {}
        self.epc_cache = None
        self.electron_cache = None
        self.finished = False

    @property
    def records(self):
        return _flatten(self.paths)

    def announce(self):
        if self.rank == 0:
            print(f"Start Time is {self.start.ctime()}\n", flush=True)

    @contextmanager
    def active(self, job=None, *, dispatch=False):
        token = _current.set(self)
        try:
            yield
        except Exception as exc:
            self.finish(getattr(job, "outdir", None), error=exc, dispatch=dispatch)
            raise
        else:
            if dispatch:
                self.finish(job.outdir, dispatch=True)
        finally:
            _current.reset(token)

    def finish(self, outdir, *, error=None, dispatch=False):
        if self.finished:
            return
        self.finished = True
        # All dispatch exits share a single exchange. A root-only output
        # error must not leave the other ranks waiting in the success gather.
        # Startup errors never enter this exchange.
        failures = []
        paths = [self.paths]
        caches = [self.epc_cache] if self.epc_cache is not None else []
        if self.electron_cache is not None:
            caches.append(self.electron_cache.stats)
            self.electron_cache = None
        if self.ranks > 1 and dispatch:
            message = None if error is None else f"{type(error).__name__}: {error}"
            # Piggyback optional counters on the existing end-of-job exchange.
            results = self.comm.gather((self.paths, message, *caches), root=0)
            if self.rank == 0:
                paths = [local for local, *_ in results]
                caches = [cache for _, _, *extra in results for cache in extra]
                failures = [(rank, msg) for rank, (_, msg, *_) in enumerate(results) if msg]
        if self.rank != 0:
            return
        total = perf_counter() - self.origin
        end = datetime.now().astimezone()
        failed = error is not None or bool(failures)
        report = dict(status="failed" if failed else "success", ranks=self.ranks,
                      reporting_ranks=len(paths),
                      start_time=self.start.isoformat(), finish_time=end.isoformat(),
                      total_s=total, timings=_summarize(map(_flatten, paths), total))
        hours, remainder = divmod(round(total, 3), 3600)
        minutes, seconds = divmod(remainder, 60)
        electrons = [s for s in caches if isinstance(s, ElectronStats)]
        caches = [s for s in caches if not isinstance(s, ElectronStats)]
        if electrons:
            data = report['electron_cache'] = summarize_electrons(electrons)
            print(f"\nELECTRON STATE CACHE ({data['budget_mib']} MiB/rank)\n"
                  f"Wavefunction requests {data['requests']}, hits {data['hits']}, "
                  f"batch duplicates {data['duplicates']}, evictions {data['evictions']}\n"
                  f"Energy hints {data['energy_hits']}/{data['energy_lookups']}, "
                  f"screened points {data['screened']}, inactive initial rows {data['inactive']}", flush=True)
        if caches:
            report['epc_cache'] = summarize_cache(caches)
            print("\n" + cache_table(report['epc_cache']), flush=True)
        print("\n" + _table(report, paths), flush=True)
        if outdir:
            try:
                print(f"Timing data saved to {_save(report, outdir)}", flush=True)
            except (OSError, ValueError, TypeError) as exc:
                print(f"Warning: could not save timing data: {exc}", flush=True)
        print(f"\n START TIME   : {self.start.ctime()}\n"
              f" FINISH TIME  : {end.ctime()}\n"
              f" TOTAL TIME   : {int(hours)} h {int(minutes)} mins {seconds:.3f} secs", flush=True)
        if failures and error is None:
            rank, message = failures[0]
            raise RuntimeError(f"Calculation failed on rank {rank}: {message}")


def timed_run(func):
    """Report once after dispatch, before the existing success banner."""
    @wraps(func)
    def run(job):
        timer = job._timer
        if timer.finished:
            timer = job._timer = JobTimer(job.comm)
            timer.announce()
        with timer.active(job, dispatch=True):
            func(job)
        job._show_job_success()
    return run

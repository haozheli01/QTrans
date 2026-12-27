"""Command-line entry points for QTrans."""

import argparse

from .config import load_configuration
from .core.timing import JobTimer, section


def _print_failure(rank, error):
    if rank != 0:
        return

    title = " QTrans Failed "
    message_lines = str(error).splitlines() or [repr(error)]
    content_width = max([len(title)] + [len(line) for line in message_lines])
    border = "!" * (content_width + 4)
    print("\n" + border, flush=True)
    print("! " + title.center(content_width) + " !", flush=True)
    for line in message_lines:
        print("! " + line.ljust(content_width) + " !", flush=True)
    print(border + "\n", flush=True)


def _parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML configuration file.",
    )
    return parser


def _read_config(comm, description, argv):
    """Only root lets argparse write help/errors or reads the YAML file."""
    result = None
    if comm.Get_rank() == 0:
        try:
            args = _parser(description).parse_args(argv)
            result = (None, load_configuration(args.config))
        except SystemExit as exc:
            result = (exc.code, None)
        except Exception as exc:
            result = (1, str(exc) or repr(exc))
    status, config = comm.bcast(result, root=0)
    if status == 1 and config is not None:
        raise ValueError(config)
    if status is not None:
        raise SystemExit(status)
    return config


def _main(argv, prepare):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    timer = JobTimer(comm)
    description = "Prepare input data for QTrans." if prepare else "Run a QTrans calculation."
    try:
        with timer.active():
            with section("Startup", "load_configuration"):
                config = _read_config(comm, description, argv)
            timer.announce()
            with section("Startup", "import_preparer" if prepare else "import_calculator"):
                if prepare:
                    from .preparer import QTransPreparer as Job
                else:
                    from .calculator import QTransCalculator as Job

        job_comm = None if prepare and comm.Get_size() == 1 else comm
        job = Job(config, job_comm, _timer=timer)
        job.run()
    except Exception as error:
        timer.finish(None, error=error)
        _print_failure(timer.rank, error)
        raise SystemExit(1)


def calculator_main(argv=None):
    _main(argv, prepare=False)


def preparer_main(argv=None):
    _main(argv, prepare=True)

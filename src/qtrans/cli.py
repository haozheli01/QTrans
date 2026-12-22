"""Command-line entry points for QTrans."""

import argparse

from .config import load_configuration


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
            _print_failure(0, exc)
            result = (1, None)
    status, config = comm.bcast(result, root=0)
    if status is not None:
        raise SystemExit(status)
    return config


def calculator_main(argv=None):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    config = _read_config(comm, "Run a QTrans calculation.", argv)

    try:
        from .calculator import QTransCalculator

        calculator = QTransCalculator(config, comm)
        calculator.run()
    except Exception as error:
        _print_failure(rank, error)
        raise SystemExit(1)


def preparer_main(argv=None):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    config = _read_config(comm, "Prepare input data for QTrans.", argv)
    calculator_comm = None if comm.Get_size() == 1 else comm

    try:
        from .preparer import QTransPreparer

        preparer = QTransPreparer(config, calculator_comm)
        preparer.run()
    except Exception as error:
        _print_failure(rank, error)
        raise SystemExit(1)

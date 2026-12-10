"""The `demuvo bench` command - run a benchmark file and print its table."""

from __future__ import annotations

import argparse
import sys

from ..evaluation import COLUMNS, write_metrics
from ..verify import WorldError
from .bench import read_benchmark, run_benchmark, summarize, table_text


def _parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(
        prog="demuvo bench",
        description="Run every world of a benchmark file under every combination "
        "of its planners, controllers and models, and every seed, with no window.",
    )
    parser.add_argument("file", help="the benchmark file (TOML)")
    parser.add_argument(
        "--jobs", type=int, help="runs at once, replacing the file's (default 1)"
    )
    parser.add_argument(
        "--csv",
        metavar="FILE",
        help="write every metrics row to this file, replacing the file's csv",
    )
    return parser


def main(argv: list[str]) -> int:
    """Run the command; give 0 on success and 1 if a file or an option is wrong."""
    args = _parser().parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        print("demuvo bench: --jobs must be above 0", file=sys.stderr)
        return 1
    try:
        bench = read_benchmark(args.file)
    except (OSError, WorldError) as error:
        print(f"demuvo bench: {args.file}: {error}", file=sys.stderr)
        return 1
    rows = run_benchmark(bench, args.jobs)
    print(table_text(summarize(rows)))
    where = args.csv or bench.csv
    if where is not None:
        print(write_metrics(rows, where, ("config", *COLUMNS)))
    return 0

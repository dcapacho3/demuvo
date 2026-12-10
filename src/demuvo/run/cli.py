"""The demuvo command - open a world file in the sandbox window.

demuvo [world.toml] [--bench] [--check] [--dt S] [--result] [--metrics [FILE]]
       [--seconds S] [--seeds N [--jobs J] [--limit S]] [--verify-determinism
       [--limit S]] [--install-desktop]
demuvo generate STYLE --out FILE ...   (see `demuvo generate --help`)
demuvo bench FILE [--jobs J] [--csv FILE]   (see `demuvo bench --help`)
demuvo new planner|smoother|controller NAME   write a starter file
demuvo trace WORLD --out FILE [--limit S]   record a run
demuvo replay FILE [--seconds S]   play a recorded run in the window
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from ..evaluation import metrics_path, write_metrics
from ..gui.app import show
from ..gui.session import Session
from ..runner import Run
from ..world import load_world
from . import bench_cli, desktop, generate_cli, new_cli, trace_cli
from .determinism import first_difference
from .seeds import run_seeds, table

SUBCOMMANDS = {
    "generate": generate_cli.main,
    "bench": bench_cli.main,
    "new": new_cli.main,
    "trace": trace_cli.trace_main,
    "replay": trace_cli.replay_main,
}


def _count(n: int, word: str) -> str:
    """'1 robot', '2 robots'."""
    return f"{n} {word}" + ("" if n == 1 else "s")


def _parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(
        prog="demuvo",
        description="Open a world file in the sandbox window, or a blank world.",
    )
    parser.add_argument(
        "--version", action="version", version=f"demuvo {version('demuvo')}"
    )
    parser.add_argument("world", nargs="?", help="path of the world file (TOML)")
    parser.add_argument(
        "--bench", action="store_true", help="open the world as a fixed benchmark"
    )
    parser.add_argument(
        "--check", action="store_true", help="check the file and open nothing"
    )
    parser.add_argument(
        "--dt", type=float, help="step length in s; the default is the file's"
    )
    parser.add_argument(
        "--result",
        action="store_true",
        help="print what each robot did when the window closes",
    )
    parser.add_argument(
        "--metrics",
        nargs="?",
        const="",
        metavar="FILE",
        help="write the run's key numbers as a CSV file when the window closes, "
        "or one file for every seed with --seeds; FILE names it, else "
        "demuvo_metrics_<world>_<time>.csv here. The columns are in the README, "
        "under 'The metrics file'",
    )
    parser.add_argument(
        "--one-process",
        action="store_true",
        help="simulate in the window's process, not in one of its own",
    )
    parser.add_argument(
        "--seconds", type=float, help="close the window after this long"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        metavar="N",
        help="open no window; run N seeds to the end and print a table",
    )
    parser.add_argument(
        "--verify-determinism",
        action="store_true",
        help="open no window; run the world twice and compare every pose at every "
        "step, for up to --limit simulated seconds",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="runs at once with --seeds (default 1)"
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=120.0,
        help="simulated seconds before a run with --seeds stops (default 120)",
    )
    parser.add_argument(
        "--install-desktop",
        action="store_true",
        help="add demuvo and its icon to your desktop's launcher, then exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command.

    Args:
        argv: the arguments after the command name; None reads them from the
            command line.

    Returns:
        The exit code: 0 on success, 1 if the file, the step length or the window
        is wrong. A malformed option ends the program with code 2, as argparse does.
    """
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in SUBCOMMANDS:
        return SUBCOMMANDS[argv[0]](argv[1:])
    args = _parser().parse_args(argv)
    if args.install_desktop:
        for path in desktop.install():
            print(path)
        return 0
    where = f"{args.world}: " if args.world else ""
    try:
        world = load_world(args.world) if args.world else None
        if world is not None and args.dt is not None:
            world = replace(world, dt=args.dt)
        if world is not None:
            Run(world)  # the world must run, whatever happens next
        if (code := _without_window(world, args)) is not None:
            return code
        mode = "benchmark" if args.bench else "sandbox"
        session = Session(world, mode, remote=not args.one_process, keep_messages=True)
    except (OSError, ValueError) as error:
        print(f"demuvo: {where}{error}", file=sys.stderr)
        return 1
    try:
        code = show(session, args.seconds)
        if code == 0 and args.result:
            lines = session.run.result()
            if lines:
                print("\n".join(lines))
        if code == 0 and args.metrics is not None:
            stem = Path(args.world).stem if args.world else ""
            where = args.metrics or metrics_path(stem or "world")
            print(write_metrics(session.run.metrics(stem), where))
    finally:
        session.close()
    return code


def _without_window(world, args) -> int | None:
    """Do what an option that opens no window asks, and give its exit code.

    Returns None if no such option was given.
    """
    if args.check:
        return _check(world, args.world)
    if args.seeds is not None:
        return _seeds(world, args)
    if args.verify_determinism:
        return _determinism(world, args)
    return None


def _check(world, name: str) -> int:
    """Print a summary of a world that loaded and ran; there is none without a file."""
    if world is None:
        print("demuvo: --check needs a world file", file=sys.stderr)
        return 1
    obstacles, robots = (
        _count(len(world.obstacles), "obstacle"),
        _count(len(world.robots), "robot"),
    )
    print(f"{name}: ok, {obstacles}, {robots}")
    return 0


def _determinism(world, args) -> int:
    """Run the world twice and say whether every pose matched; 1 if one did not."""
    if world is None:
        print("demuvo: --verify-determinism needs a world file", file=sys.stderr)
        return 1
    if args.limit <= 0:
        print("demuvo: --limit must be above 0", file=sys.stderr)
        return 1
    steps, found = first_difference(world, args.limit)
    if found is None:
        print(f"{args.world}: the two runs match at all {steps} steps")
        return 0
    print(
        f"{args.world}: the runs differ at step {found.step} "
        f"({found.time:.3f} s), in '{found.body}'"
    )
    return 1


def _seeds(world, args) -> int:
    """Run the world under several seeds and print the table.

    With --metrics, one CSV file then holds the metrics rows of every seed, in
    seed order, and its path is printed after the table.
    """
    if world is None:
        print("demuvo: --seeds needs a world file", file=sys.stderr)
        return 1
    if args.seeds < 1 or args.jobs < 1 or args.limit <= 0:
        print("demuvo: --seeds, --jobs and --limit must be above 0", file=sys.stderr)
        return 1
    stem, wanted = Path(args.world).stem, args.metrics is not None
    rows = run_seeds(
        world, args.seeds, args.limit, args.jobs, metrics=wanted, world_name=stem
    )
    print(table(rows))
    if wanted:
        where = args.metrics or metrics_path(stem)
        print(write_metrics([line for row in rows for line in row.metrics], where))
    return 0

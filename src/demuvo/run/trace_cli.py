"""The `demuvo trace` and `demuvo replay` commands - record a run, and play it back."""

from __future__ import annotations

import argparse
import sys

from ..gui.app import show
from ..gui.session import Session
from ..verify import WorldError
from .replay import Replay
from .trace import Trace, record


def trace_main(argv: list[str]) -> int:
    """Record a world's run to a trace file; 0 on success, 1 if the world is wrong."""
    parser = argparse.ArgumentParser(
        prog="demuvo trace",
        description="Run a world with no window to the end of its tasks, or to "
        "--limit simulated seconds, and write the run to a trace file.",
    )
    parser.add_argument("world", help="the world file (TOML)")
    parser.add_argument("--out", required=True, metavar="FILE", help="the trace file")
    parser.add_argument(
        "--limit", type=float, default=120.0, help="simulated seconds (default 120)"
    )
    args = parser.parse_args(argv)
    if args.limit <= 0:
        print("demuvo trace: --limit must be above 0", file=sys.stderr)
        return 1
    try:
        made = record(args.world, args.limit)
        path = made.save(args.out)
    except (OSError, ValueError) as error:
        print(f"demuvo trace: {args.world}: {error}", file=sys.stderr)
        return 1
    print(f"{path}: {made.frames - 1} steps, {(made.frames - 1) * made.dt:.2f} s")
    return 0


def replay_main(argv: list[str]) -> int:
    """Open a trace file in the window; 0 on success, 1 if the file or window fails."""
    parser = argparse.ArgumentParser(
        prog="demuvo replay",
        description="Play a trace file in the window, with a scrubber, and Left to "
        "step back and Right to step on.",
    )
    parser.add_argument("trace", help="the trace file")
    parser.add_argument(
        "--seconds", type=float, help="close the window after this long"
    )
    args = parser.parse_args(argv)
    try:
        replay = Replay(Trace.load(args.trace))
    except (OSError, WorldError) as error:
        print(f"demuvo replay: {args.trace}: {error}", file=sys.stderr)
        return 1
    session = Session(replay.world, "benchmark")
    session.run = replay
    session.scene.set_run(replay)
    try:
        return show(session, args.seconds)
    finally:
        session.close()

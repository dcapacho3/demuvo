"""Tests for recording a run to a file and reading it back."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from demuvo import Run, load_world
from demuvo.run.trace import Trace, record
from demuvo.verify import WorldError
from demuvo.world import save_world

WORLDS = Path(__file__).resolve().parents[4] / "examples" / "worlds"
DEMO = WORLDS / "demo.toml"


def test_the_trace_holds_the_poses_of_every_step_and_the_command_given_at_each():
    """Three seconds of the demo: 301 poses, 300 commands, ending where the run ends."""
    trace = record(DEMO, 3.0)
    run = Run(DEMO)
    run.step(300)
    assert trace.names == ("r1",)
    assert trace.poses.shape == (301, 1, 3) and trace.commands.shape == (300, 1, 3)
    assert trace.frames == 301 and trace.dt == 0.01
    assert trace.poses[0, 0] == pytest.approx((1.0, 1.0, 0.0))
    assert trace.poses[-1, 0].tolist() == run.poses["r1"].tolist()
    assert trace.commands[100, 0, 0] > 0.0  # driving forward by then


def test_a_path_is_noted_at_the_frame_it_was_handed_over_and_holds_until_the_next():
    """The demo's one path is made at frame 0; a robot with none gives None."""
    trace = record(DEMO, 1.0)
    assert [(frame, name) for frame, name, _ in trace.paths] == [(0, "r1")]
    assert trace.path_at("r1", 50).shape[1] == 3
    assert trace.path_at("r1", 0) is trace.paths[0][2]
    assert trace.path_at("nobody", 5) is None


def test_a_recording_that_reaches_the_goals_stops_there_and_two_recordings_match():
    """The demo finishes at 19.26 s, before a limit of 60."""
    first, second = record(DEMO, 60.0), record(DEMO, 60.0)
    assert first.frames == 1927
    assert np.array_equal(first.poses, second.poses)


def test_a_file_reads_back_the_same_trace(tmp_path):
    """Save and load keep every array, every path and the world."""
    trace = record(WORLDS / "replan.toml", 3.0)
    path = trace.save(tmp_path / "run.npz")
    back = Trace.load(path)
    assert (back.text, back.base, back.dt, back.names) == (
        trace.text,
        trace.base,
        trace.dt,
        trace.names,
    )
    assert np.array_equal(back.poses, trace.poses)
    assert np.array_equal(back.commands, trace.commands)
    assert [(f, n) for f, n, _ in back.paths] == [(f, n) for f, n, _ in trace.paths]
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(back.paths, trace.paths))
    assert back.world().robots[0].name == "r1"


def test_a_trace_with_no_paths_is_saved_and_read(tmp_path):
    """The path arrays may be none at all, and the file still reads."""
    trace = dataclasses.replace(record(DEMO, 0.5), paths=())
    assert not Trace.load(trace.save(tmp_path / "none.npz")).paths


def test_a_world_in_memory_is_recorded_against_the_current_folder():
    """A `World` has no file, so file names are taken from where demuvo runs."""
    trace = record(load_world(DEMO), 0.2)
    assert trace.base == str(Path.cwd())


def test_a_map_file_is_found_again_from_the_place_it_was_recorded(tmp_path):
    """The map's path is written relative to the recording and read back whole."""
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "room.pgm").write_bytes(b"P5\n20 12\n255\n" + bytes([254]) * 240)
    (maps / "room.yaml").write_text(
        "image: room.pgm\nresolution: 0.5\norigin: [0.0, 0.0, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )
    world_file = tmp_path / "w.toml"
    text = DEMO.read_text() + '\n[costmap.global]\nplugins = ["static"]\n'
    text += '[costmap.global.static]\nsource = "maps/room.yaml"\n'
    world_file.write_text(text)
    trace = record(world_file, 0.1)
    assert 'source = "../' not in trace.text  # relative to the world's own folder
    assert trace.world().costmap.source == str(maps / "room.yaml")


def test_a_file_that_is_not_a_trace_or_is_of_another_version_is_refused(tmp_path):
    """The message names the file."""
    np.savez(tmp_path / "other.npz", a=np.zeros(1))
    with pytest.raises(WorldError, match="not a demuvo trace file"):
        Trace.load(tmp_path / "other.npz")
    np.savez(tmp_path / "old.npz", version=99)
    with pytest.raises(WorldError, match="trace version 99, not 1"):
        Trace.load(tmp_path / "old.npz")
    (tmp_path / "text.npz").write_text("not an archive")
    with pytest.raises(WorldError, match="not a demuvo trace file"):
        Trace.load(tmp_path / "text.npz")


def test_world_files_written_by_save_world_record_too(tmp_path):
    """A world saved by demuvo is a world a trace can be made of."""
    path = tmp_path / "saved.toml"
    save_world(load_world(DEMO), path)
    assert record(path, 0.1).frames == 11

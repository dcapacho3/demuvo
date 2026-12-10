"""Tests for playing a recorded run: the run, the session, the window, the commands."""

from pathlib import Path

import numpy as np
import pytest

from demuvo.gui.session import STEP_SECONDS, Session
from demuvo.gui.tests.fakes import click_window, press_key, start
from demuvo.run import trace_cli
from demuvo.run.cli import main
from demuvo.run.replay import Replay
from demuvo.run.trace import Trace, record
from demuvo.verify import WorldError

WORLDS = Path(__file__).resolve().parents[4] / "examples" / "worlds"
DEMO = WORLDS / "demo.toml"


@pytest.fixture(name="trace", scope="module")
def demo_trace():
    """Four seconds of the demo world."""
    return record(DEMO, 4.0)


def replaying(trace):
    """A benchmark session whose run is the trace, as `demuvo replay` makes it."""
    replay = Replay(trace)
    session = Session(replay.world, "benchmark")
    session.run = replay
    session.scene.set_run(replay)
    return session


def test_a_replay_stands_at_the_first_frame_and_has_every_frame_of_the_trace(trace):
    """Time zero, the start pose, 401 frames."""
    replay = Replay(trace)
    assert (replay.frame, replay.frames, replay.time) == (0, 401, 0.0)
    assert replay.poses["r1"].tolist() == trace.poses[0, 0].tolist()
    assert not replay.finished


def test_stepping_moves_by_frames_forward_and_back_and_stops_at_the_ends(trace):
    """The pose at a frame is the recorded pose; past an end it stays at the end."""
    replay = Replay(trace)
    replay.step(100)
    assert replay.frame == 100 and replay.time == pytest.approx(1.0)
    assert replay.poses["r1"] == pytest.approx(trace.poses[100, 0], abs=1e-12)
    replay.step(-30)
    assert replay.frame == 70
    replay.step(-500)
    assert replay.frame == 0
    replay.step(5000)
    assert replay.frame == 400 and replay.finished
    replay.seek(-3)
    assert replay.frame == 0


def test_advance_and_until_done_play_forward_and_reset_goes_back_to_the_start(trace):
    """The loop a window uses works on a replay; reset is frame 0."""
    replay = Replay(trace)
    assert replay.advance(1.0) == 100 and replay.frame == 100
    assert replay.until_done(60.0) and replay.frame == 400
    replay.reset()
    assert (replay.frame, replay.time) == (0, 0.0)


def test_the_path_is_the_one_held_at_the_frame_and_what_a_sensor_saw_is_not_kept(trace):
    """A path, no scans, no local costmap, no result, no metrics."""
    replay = Replay(trace)
    assert replay.path("r1") is trace.paths[0][2]
    assert replay.scans("r1") == [] and replay.local_costmap("r1") is None
    assert not replay.result() and not replay.metrics("demo")
    with pytest.raises(WorldError, match="no robot named 'x'"):
        replay.path("x")


def test_the_actors_of_a_world_move_with_the_frame():
    """An actor's pose comes from its motion at the replay's time."""
    replay = Replay(record(WORLDS / "actors.toml", 3.0))
    start_pose = {n: p.copy() for n, p in replay.actor_poses.items()}
    replay.step(200)
    assert any(not np.allclose(start_pose[n], p) for n, p in replay.actor_poses.items())


def test_a_session_goes_back_and_scrubs_in_a_replay_and_does_nothing_in_a_run(trace):
    """Back is one control period; scrub 0.5 is the middle; trails start again."""
    session = replaying(trace)
    assert session.replaying
    session.scrub(0.5)
    assert session.run.frame == 200
    session.step_back()
    assert session.run.frame == 200 - round(STEP_SECONDS / 0.01)
    assert list(session.scene.trails["r1"]) == [tuple(trace.poses[195, 0, :2])]
    plain = Session(DEMO, "benchmark")
    assert not plain.replaying
    plain.step_back()
    plain.scrub(0.5)
    assert plain.run.time == 0.0


def test_the_window_has_a_scrubber_and_arrow_keys_for_a_replay(trace):
    """Left steps back, Right steps on, the scrubber moves the run and follows it."""
    window, program = start(replaying(trace))
    pill, run = program.pane.pill, program.session.run
    assert pill.scrub is not None
    click_window(window, pill.scrub)
    assert run.frame == pytest.approx(200, abs=8)
    assert pill.scrub.value == pytest.approx(run.frame / 400)
    before = run.frame
    press_key(window, "left")
    assert run.frame < before
    press_key(window, "right")
    press_key(window, "right")
    assert run.frame > before
    program.reset_run()
    assert (run.frame, pill.scrub.value) == (0, 0.0)
    assert window.render().shape == (780, 1280, 3)


def test_a_window_on_a_plain_run_has_no_scrubber_and_leaves_the_arrow_keys_alone():
    """Only a recording gets them."""
    _, program = start(Session(DEMO, "benchmark"))
    assert program.pane.pill.scrub is None
    assert not program.command(263, False)
    program.pane.pill.set_scrub(0.5)  # nothing to move, and no error


def test_the_trace_command_writes_a_file_and_says_what_it_holds(tmp_path, capsys):
    """Steps and seconds are printed with the path."""
    out = tmp_path / "run.npz"
    assert main(["trace", str(DEMO), "--out", str(out), "--limit", "2"]) == 0
    assert capsys.readouterr().out == f"{out}: 200 steps, 2.00 s\n"
    assert Trace.load(out).frames == 201


def test_the_trace_command_reports_a_wrong_world_and_a_wrong_limit(tmp_path, capsys):
    """Exit code 1 and a plain message on stderr."""
    out = str(tmp_path / "x.npz")
    assert main(["trace", str(tmp_path / "none.toml"), "--out", out]) == 1
    assert "none.toml" in capsys.readouterr().err
    assert main(["trace", str(DEMO), "--out", out, "--limit", "0"]) == 1
    assert "--limit must be above 0" in capsys.readouterr().err


def test_the_replay_command_opens_the_window_on_a_replay(tmp_path, monkeypatch):
    """The session it shows runs a `Replay`, and is closed after."""
    path = record(DEMO, 1.0).save(tmp_path / "r.npz")
    seen = []
    monkeypatch.setattr(
        trace_cli,
        "show",
        lambda session, seconds: seen.append((session.run, seconds)) or 0,
    )
    assert main(["replay", str(path), "--seconds", "3"]) == 0
    assert isinstance(seen[0][0], Replay) and seen[0][1] == 3.0


def test_the_replay_command_reports_a_file_that_is_not_a_trace(tmp_path, capsys):
    """A missing file and a wrong file both exit with 1."""
    assert main(["replay", str(tmp_path / "none.npz")]) == 1
    assert "none.npz" in capsys.readouterr().err
    np.savez(tmp_path / "other.npz", a=np.zeros(1))
    assert main(["replay", str(tmp_path / "other.npz")]) == 1
    assert "not a demuvo trace file" in capsys.readouterr().err

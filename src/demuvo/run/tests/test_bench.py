"""Tests for the benchmark file, its runs and its table."""

import csv
from pathlib import Path

import pytest

from demuvo.run.bench import read_benchmark, run_benchmark, summarize, table_text
from demuvo.run.bench_cli import main
from demuvo.verify import WorldError

EXAMPLES = Path(__file__).resolve().parents[4] / "examples"
DEMO = EXAMPLES / "worlds" / "demo.toml"
EXAMPLE = EXAMPLES / "benchmarks" / "planners.toml"
GRID = """
[grid]
planner = ["demuvo.planners:StraightLine", "demuvo.planners:AStar"]
"""


def small(tmp_path, grid="", extra=""):
    """A benchmark file for the demo world with a short limit, and its path."""
    path = tmp_path / "bench.toml"
    path.write_text(
        f'version = 1\n[benchmark]\nworlds = ["{DEMO}"]\nlimit = 1.0\n{extra}\n{grid}'
    )
    return path


def test_the_example_file_gives_every_planner_with_every_controller():
    """Three planners and two controllers make six cases of one world."""
    plan = read_benchmark(EXAMPLE)
    assert [case.config for case in plan.cases] == [
        f"{planner}/{controller}"
        for planner in ("AStar", "Dijkstra", "ThetaStar")
        for controller in ("PurePursuit", "Stanley")
    ]
    assert (plan.seeds, plan.limit, plan.jobs) == (3, 60.0, 1)
    assert plan.csv == EXAMPLE.parent / "planners.csv"
    robot = plan.cases[3].world.robots[0]
    assert robot.planner == "demuvo.planners:Dijkstra"
    assert robot.controller_params == {"speed": 0.8}


def test_a_choice_can_be_a_table_and_none_drops_the_smoother(tmp_path):
    """`name` labels a choice, `params` are its settings, "none" is no smoother."""
    grid = """
[grid]
planner = [
  { class = "demuvo.planners:AStar", params = { cost_weight = 0.0 }, name = "flat" },
]
smoother = ["none", "demuvo.smoothers.line_of_sight:LineOfSight"]
model = ["diff_drive"]
"""
    plan = read_benchmark(small(tmp_path, grid))
    assert [c.config for c in plan.cases] == [
        "flat/none/diff_drive",
        "flat/LineOfSight/diff_drive",
    ]
    robot = plan.cases[0].world.robots[0]
    assert (robot.smoother, robot.planner_params) == (None, {"cost_weight": 0.0})


def test_no_grid_is_one_case_named_world_and_a_robot_driven_from_outside_is_kept(
    tmp_path,
):
    """Nothing varies; and a robot with no controller keeps its planner."""
    assert [c.config for c in read_benchmark(small(tmp_path)).cases] == ["world"]
    grid = '[grid]\nplanner = ["demuvo.planners:AStar"]\n'
    world = tmp_path / "w.toml"
    text = DEMO.read_text().replace("controller =", "# controller =")
    world.write_text(text.replace("controller_params", "# controller_params"))
    path = tmp_path / "b.toml"
    path.write_text(f'version = 1\n[benchmark]\nworlds = ["w.toml"]\n{grid}')
    assert (
        read_benchmark(path).cases[0].world.robots[0].planner != "demuvo.planners:AStar"
    )


HEAD = 'version = 1\n[benchmark]\nworlds = ["a"]\n'
PLANNER = "[grid]\nplanner = [{}]\n"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("version = 1\nx = 1\n", "unknown key 'x'"),
        ("version = 2\n[benchmark]\n", "version must be 1"),
        ("version = 1\n", "missing 'benchmark'"),
        ("version = 1\n[benchmark]\n", "missing 'worlds'"),
        ("version = 1\n[benchmark]\nworlds = []\n", "'worlds' must be a list"),
        (HEAD + "seeds = 0\n", "'seeds' must be"),
        (HEAD + "limit = true\n", "'limit' must be"),
        (HEAD + "limit = inf\n", "must be finite"),
        (HEAD + "csv = 3\n", "'csv' must be"),
        (HEAD + "[grid]\nsolver = []\n", "unknown key"),
        (HEAD + "[grid]\nplanner = []\n", "a choice or more"),
        (HEAD + PLANNER.format("{}"), "missing 'class'"),
        (HEAD + PLANNER.format('{class = ""}'), "'class' must be"),
        (HEAD + PLANNER.format('{class = "a:B", name = ""}'), "'name' must be"),
        (HEAD + PLANNER.format('{class = "a:B", params = 3}'), "must be a table"),
        ("version = [", "not valid TOML"),
    ],
)
def test_a_wrong_file_is_refused_in_plain_words(tmp_path, text, message):
    """Each mistake names the table and the key."""
    path = tmp_path / "bad.toml"
    path.write_text(text)
    with pytest.raises(WorldError, match=message):
        read_benchmark(path)


def test_the_rows_carry_the_config_and_are_the_same_for_any_number_of_jobs(tmp_path):
    """Two configs and two seeds give four runs in order; jobs change nothing."""
    plan = read_benchmark(small(tmp_path, GRID, "seeds = 2"))
    one = run_benchmark(plan)
    assert [r["config"] for r in one] == ["StraightLine"] * 2 + ["AStar"] * 2
    assert [r["seed"] for r in one] == [7, 8, 7, 8]
    assert run_benchmark(plan, jobs=2) == one


def test_the_summary_counts_robots_with_tasks_and_leaves_missing_numbers_as_dashes():
    """Means over what exists; a world with no expansions shows a dash."""
    row = {
        "world": "w",
        "config": "c",
        "success": 1,
        "done_at_s": 4.0,
        "driven_m": 2.0,
        "spl": 1.0,
        "collisions": 1,
        "expansions": "",
    }
    idle = dict(row, success="")
    miss = dict(row, success=0, done_at_s="", spl=0.0, collisions=0)
    lines = summarize([row, idle, miss])
    assert len(lines) == 1
    line = lines[0]
    assert (line["runs"], line["done"], line["time_s"]) == (2, 1, 4.0)
    assert (line["spl"], line["collisions"], line["expansions"]) == (0.5, 1, None)
    assert not summarize([])
    text = table_text([line]).splitlines()
    assert text[1].split() == ["w", "c", "1/2", "4.00", "2.00", "0.50", "1", "-"]


def test_the_command_prints_the_table_and_writes_the_csv(tmp_path, capsys):
    """--csv writes every row with `config` first."""
    out = tmp_path / "out.csv"
    assert main([str(small(tmp_path, GRID)), "--csv", str(out)]) == 0
    shown = capsys.readouterr().out
    assert "StraightLine" in shown and str(out) in shown
    rows = list(csv.DictReader(out.open()))
    assert list(rows[0])[:2] == ["config", "robot"] and len(rows) == 2


def test_the_csv_named_in_the_file_is_used_and_no_csv_means_no_file(tmp_path, capsys):
    """The file's `csv` is relative to it."""
    assert main([str(small(tmp_path, GRID, 'csv = "mine.csv"'))]) == 0
    assert (tmp_path / "mine.csv").exists()
    assert main([str(small(tmp_path, GRID)), "--jobs", "2"]) == 0
    assert "csv" not in capsys.readouterr().out.splitlines()[-1]


def test_the_command_reports_a_wrong_file_and_a_wrong_option(tmp_path, capsys):
    """Exit code 1 with a message on stderr."""
    assert main([str(tmp_path / "nothing.toml")]) == 1
    assert "nothing.toml" in capsys.readouterr().err
    bad = tmp_path / "bad.toml"
    bad.write_text("version = 3\n")
    assert main([str(bad)]) == 1
    assert main([str(small(tmp_path)), "--jobs", "0"]) == 1
    assert "--jobs must be above 0" in capsys.readouterr().err

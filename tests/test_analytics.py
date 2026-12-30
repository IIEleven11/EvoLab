import csv
import json
import runpy
from pathlib import Path

import pytest

from evolab.analytics.compare import compare
from evolab.analytics.storage import load_experiment, reproduce, save_experiment
from evolab.cli import main
from evolab.experiment import Experiment, ExperimentConfig, merge, parse_override

ROOT = Path(__file__).resolve().parent.parent


def small(environment="maze", **ga):
    ga = {"population_size": 20, "max_generations": 4, "seed": 2, **ga}
    env = {"width": 7, "height": 7} if environment == "maze" else {"track": "oval"}
    return {"environment": environment, "env": env, "ga": ga}


@pytest.fixture(params=["maze", "racing"])
def saved(request, tmp_path):
    experiment = Experiment(ExperimentConfig.from_dict(small(request.param)))
    experiment.run()
    return experiment, save_experiment(experiment, tmp_path / "run")


def test_saved_experiment_round_trips_and_replays(saved):
    experiment, directory = saved
    record = load_experiment(directory)
    assert record.config == experiment.config
    assert record.history == experiment.history
    assert record.summary["generations"] == 4
    with open(directory / "history.csv", newline="") as handle:
        assert [float(r["best"]) for r in csv.DictReader(handle)] == [
            row["best"] for row in experiment.history
        ]
    for row, snapshot in zip(record.history, record.snapshots):
        replayed = experiment.env.evaluate(snapshot.genomes)
        assert replayed.fitness[0] == pytest.approx(row["best"])


def test_reproduce_confirms_identical_results_and_detects_tampering(saved):
    _, directory = saved
    assert reproduce(directory) == []
    history = json.loads((directory / "history.json").read_text())
    history[2]["mean"] += 1
    (directory / "history.json").write_text(json.dumps(history))
    assert any("mean" in difference for difference in reproduce(directory))


def test_comparison_writes_results_for_each_variant(tmp_path):
    spec = {
        "base": small(),
        "seeds": [0, 1],
        "variants": {"a": {}, "b": {"ga": {"selection": "rank"}}},
    }
    rows = compare(spec, tmp_path, jobs=2)
    assert [(r["variant"], r["runs"]) for r in rows] == [("a", 2), ("b", 2)]
    for name in ("comparison.csv", "comparison.json", "comparison.png", "runs.csv"):
        assert (tmp_path / name).stat().st_size > 0


def test_overrides_and_environment_defaults():
    data = merge(small(), parse_override("ga.selection=rank"))
    data = merge(data, parse_override("env.braid=0.5"))
    config = ExperimentConfig.from_dict(data)
    assert config.ga.selection == "rank" and config.env["braid"] == 0.5
    assert ExperimentConfig.from_dict({"environment": "racing"}).ga.mutation_scale == 0.5


@pytest.mark.parametrize(
    "data", [{"typo": 1}, {"ga": {"typo": 1}}, {"environment": "x"}, {"env": {"typo": 1}}]
)
def test_unknown_configuration_is_rejected(data):
    with pytest.raises(ValueError):
        Experiment(ExperimentConfig.from_dict(data))


def test_cli_run_evaluate_plot_reproduce(tmp_path, capsys):
    out = tmp_path / "run"
    args = ["run", "maze", "--generations", "3", "--population", "20", "--quiet"]
    assert main([*args, "--set", "env.width=7", "--out", str(out)]) == 0
    assert (out / "history.png").is_file()
    assert main(["evaluate", str(out), "--set", "env.maze_seed=3"]) == 0
    assert main(["plot", str(out), "--out", str(tmp_path / "p.png")]) == 0
    assert main(["reproduce", str(out)]) == 0
    assert main(["evaluate", str(out), "--set", "env.width=9"]) == 2
    assert "does not fit" in capsys.readouterr().err


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.json")), ids=lambda p: p.stem)
def test_shipped_configs_are_valid(path):
    data = json.loads(path.read_text())
    if "variants" not in data:
        Experiment(ExperimentConfig.from_dict(data))
        return
    for override in data["variants"].values():
        Experiment(ExperimentConfig.from_dict(merge(data["base"], override)))


def test_custom_environment_example(capsys):
    runpy.run_path(str(ROOT / "examples" / "resource_allocation.py"), run_name="__main__")
    words = capsys.readouterr().out.split()
    evolved, optimum = float(words[2]), float(words[5])
    assert 0.95 * optimum <= evolved <= optimum

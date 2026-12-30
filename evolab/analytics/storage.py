"""Saving, loading and reproducing experiments.

An experiment directory holds ``config.json``, ``history.csv``, ``history.json``,
``summary.json`` and ``genomes.npz`` (the best genomes of every generation).
"""

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from evolab.experiment import Experiment, ExperimentConfig, Snapshot, read_json

# Wall-clock measurements are the only values that may differ between identical runs.
NON_DETERMINISTIC = {"duration_s"}


@dataclass
class ExperimentRecord:
    config: ExperimentConfig
    history: list[dict]
    snapshots: list[Snapshot]
    summary: dict


def default_directory(prefix: str) -> Path:
    return Path("experiments") / f"{prefix}-{datetime.now():%Y%m%d-%H%M%S-%f}"


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def save_experiment(experiment: Experiment, directory: str | Path) -> Path:
    summary = experiment.summary()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", experiment.config.to_dict())
    write_csv(directory / "history.csv", experiment.history)
    write_json(directory / "history.json", experiment.history)
    write_json(directory / "summary.json", summary)
    np.savez_compressed(
        directory / "genomes.npz",
        genomes=np.stack([s.genomes for s in experiment.snapshots]),
        fitness=np.stack([s.fitness for s in experiment.snapshots]),
    )
    return directory


def load_experiment(directory: str | Path) -> ExperimentRecord:
    directory = Path(directory)
    if not (directory / "config.json").is_file():
        raise FileNotFoundError(f"{directory} is not an experiment directory (no config.json)")
    with np.load(directory / "genomes.npz") as data:
        snapshots = [Snapshot(g, f) for g, f in zip(data["genomes"], data["fitness"])]
    return ExperimentRecord(
        config=ExperimentConfig.from_dict(read_json(directory / "config.json")),
        history=read_json(directory / "history.json"),
        snapshots=snapshots,
        summary=read_json(directory / "summary.json"),
    )


def reproduce(directory: str | Path) -> list[str]:
    """Re-run a saved experiment and describe any differences; empty means identical."""
    record = load_experiment(directory)
    experiment = Experiment(record.config)
    for _ in record.history:
        if experiment.done:
            break
        experiment.run_generation()
    if len(experiment.history) != len(record.history):
        return [f"ran {len(experiment.history)} generations, expected {len(record.history)}"]

    differences = []
    for saved, fresh in zip(record.history, experiment.history):
        for key in (saved.keys() | fresh.keys()) - NON_DETERMINISTIC:
            old, new = saved.get(key), fresh.get(key)
            if old is None or new is None:
                same = old is new
            else:
                same = math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-9)
            if not same:
                differences.append(f"generation {saved['generation']}: {key} {old} != {new}")
    for i, (saved, fresh) in enumerate(zip(record.snapshots, experiment.snapshots)):
        if not np.array_equal(saved.genomes, fresh.genomes):
            differences.append(f"generation {i}: genomes differ")
    return differences

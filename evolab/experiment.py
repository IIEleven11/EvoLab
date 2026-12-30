"""Experiments: an environment, an engine and the record of what happened."""

import copy
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from evolab.core.engine import GAConfig, GeneticAlgorithm
from evolab.core.environment import Evaluation, Simulation
from evolab.envs import ENVIRONMENTS, create_environment


@dataclass
class ExperimentConfig:
    environment: str = "maze"
    env: dict = field(default_factory=dict)
    ga: GAConfig = field(default_factory=GAConfig)
    name: str | None = None
    # Genomes kept per generation for playback.
    record_top_k: int = 20

    @classmethod
    def from_dict(cls, data: dict) -> "ExperimentConfig":
        data = copy.deepcopy(data)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        environment = data.get("environment", "maze")
        if environment not in ENVIRONMENTS:
            raise ValueError(
                f"unknown environment {environment!r}; choose from {sorted(ENVIRONMENTS)}"
            )
        ga = {**ENVIRONMENTS[environment].ga_defaults, **data.pop("ga", {})}
        unknown = set(ga) - {f.name for f in fields(GAConfig)}
        if unknown:
            raise ValueError(f"unknown GA settings: {sorted(unknown)}")
        config = cls(ga=GAConfig(**ga), **data)
        config.ga.validate()
        if config.record_top_k < 1:
            raise ValueError("record_top_k must be at least 1")
        return config

    def to_dict(self) -> dict:
        return asdict(self)


def merge(base: dict, override: dict) -> dict:
    """Recursively merge two configuration dictionaries."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def parse_override(text: str) -> dict:
    """Turn ``ga.mutation_rate=0.1`` into ``{"ga": {"mutation_rate": 0.1}}``."""
    key, separator, raw = text.partition("=")
    if not separator or not key:
        raise ValueError(f"expected key=value, got {text!r}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    for part in reversed(key.split(".")):
        value = {part: value}
    return value


def read_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _finite_or_none(value) -> float | None:
    return float(value) if np.isfinite(value) else None


@dataclass
class Snapshot:
    """The best genomes of one generation, ordered from best to worst."""

    genomes: np.ndarray
    fitness: np.ndarray


class Experiment:
    """Runs generations either in one go or split so that a UI can animate them."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.env = create_environment(config.environment, config.env)
        self.engine = GeneticAlgorithm(self.env.genome, config.ga)
        self.history: list[dict] = []
        self.snapshots: list[Snapshot] = []

    @property
    def done(self) -> bool:
        return self.engine.done

    def begin(self) -> Simulation:
        return self.env.simulate(self.engine.population)

    def finish(self, evaluation: Evaluation, duration: float) -> dict:
        """Record a completed simulation and breed the next generation."""
        population = self.engine.population
        order = np.argsort(-evaluation.fitness, kind="stable")[: self.config.record_top_k]
        stats = self.engine.tell(evaluation.fitness)
        self.snapshots.append(Snapshot(population[order].copy(), evaluation.fitness[order].copy()))

        row = asdict(stats)
        best = row.pop("best_index")
        row["stagnation"] = self.engine.stagnation
        row["completion_rate"] = float(np.mean(evaluation.success))
        row["duration_s"] = float(duration)
        for name, values in evaluation.metrics.items():
            values = np.asarray(values, dtype=float)
            known = values[np.isfinite(values)]
            row[f"mean_{name}"] = float(known.mean()) if known.size else None
            row[f"best_{name}"] = _finite_or_none(values[best])
        self.history.append(row)
        return row

    def run_generation(self) -> dict:
        started = time.perf_counter()
        evaluation = self.begin().run()
        return self.finish(evaluation, time.perf_counter() - started)

    def run(self, on_generation: Callable[[dict], None] | None = None) -> None:
        while not self.done:
            row = self.run_generation()
            if on_generation:
                on_generation(row)

    def summary(self) -> dict:
        if not self.history:
            raise ValueError("no generations have been run")
        engine = self.engine
        best = self.env.evaluate(engine.best_genome[None])
        first_success = next(
            (row["generation"] for row in self.history if row["completion_rate"] > 0), None
        )
        return {
            "environment": self.config.environment,
            "generations": len(self.history),
            "stop_reason": engine.stop_reason,
            "evaluations": len(self.history) * self.config.ga.population_size,
            "duration_s": sum(row["duration_s"] for row in self.history),
            "best_fitness": engine.best_fitness,
            "best_solves_problem": bool(best.success[0]),
            "best_metrics": {
                name: _finite_or_none(values[0]) for name, values in best.metrics.items()
            },
            "first_success_generation": first_success,
            "final_completion_rate": self.history[-1]["completion_rate"],
            "final_diversity": self.history[-1]["diversity"],
            "baselines": self.env.baselines(),
        }

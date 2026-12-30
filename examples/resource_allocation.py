"""Adding a new problem without touching the engine: a 0/1 knapsack (resource allocation).

Run with ``uv run python examples/resource_allocation.py``.
"""

from typing import ClassVar

import numpy as np

from evolab.core import Environment, Evaluation, IntegerGenome, Simulation
from evolab.envs import register_environment
from evolab.experiment import Experiment, ExperimentConfig


class KnapsackEnvironment(Environment):
    """Choose which projects to fund to maximize value within a budget."""

    ga_defaults: ClassVar[dict] = {
        "population_size": 100,
        "mutation_rate": 0.02,
        "max_generations": 80,
    }

    def __init__(self, items: int = 60, item_seed: int = 0, budget_fraction: float = 0.4):
        rng = np.random.default_rng(item_seed)
        self.costs = rng.integers(5, 100, items)
        self.values = self.costs + rng.integers(-4, 30, items)
        self.budget = int(self.costs.sum() * budget_fraction)
        self.genome = IntegerGenome(items, 2)

    def simulate(self, genomes):
        return KnapsackSimulation(self, genomes)

    def baselines(self):
        """Exact optimum by dynamic programming."""
        best = np.zeros(self.budget + 1, dtype=int)
        for cost, value in zip(self.costs, self.values):
            best[cost:] = np.maximum(best[cost:], best[:-cost] + value)
        return {"dynamic_programming": {"optimal_value": int(best[-1])}}


class KnapsackSimulation(Simulation):
    """This problem has no time dimension, so one step evaluates everything."""

    def __init__(self, env: KnapsackEnvironment, genomes: np.ndarray):
        self.env = env
        self.genomes = genomes

    @property
    def done(self):
        return self.ticks > 0

    def step(self):
        self.ticks = 1

    def result(self):
        cost = self.genomes @ self.env.costs
        value = self.genomes @ self.env.values
        overspend = np.maximum(cost - self.env.budget, 0)
        return Evaluation(
            fitness=(value - 5 * overspend).astype(float),
            success=overspend == 0,
            metrics={"value": value, "cost": cost},
        )


def main():
    register_environment("knapsack", KnapsackEnvironment)
    experiment = Experiment(ExperimentConfig.from_dict({"environment": "knapsack"}))
    experiment.run()
    summary = experiment.summary()
    optimum = summary["baselines"]["dynamic_programming"]["optimal_value"]
    print(
        f"evolved value {summary['best_metrics']['value']:.0f} of optimal {optimum} "
        f"(cost {summary['best_metrics']['cost']:.0f}, budget {experiment.env.budget})"
    )


if __name__ == "__main__":
    main()

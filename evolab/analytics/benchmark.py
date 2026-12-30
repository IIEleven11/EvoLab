"""Headless throughput measurement."""

import time

from evolab.envs import ENVIRONMENTS
from evolab.experiment import Experiment, ExperimentConfig


def benchmark(environment: str, generations: int = 10) -> dict:
    ga = {**ENVIRONMENTS[environment].ga_defaults, "max_generations": generations}
    experiment = Experiment(ExperimentConfig.from_dict({"environment": environment, "ga": ga}))
    ticks = 0
    started = time.perf_counter()
    while not experiment.done:
        began = time.perf_counter()
        simulation = experiment.begin()
        evaluation = simulation.run()
        ticks += simulation.ticks
        experiment.finish(evaluation, time.perf_counter() - began)
    elapsed = time.perf_counter() - started
    population = experiment.config.ga.population_size
    return {
        "environment": environment,
        "population": population,
        "generations": generations,
        "seconds": elapsed,
        "evaluations_per_second": population * generations / elapsed,
        "ticks_per_second": ticks / elapsed,
    }

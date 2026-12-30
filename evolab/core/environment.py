"""The contract between the evolutionary engine and simulation environments."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from evolab.core.genome import Genome


@dataclass
class Evaluation:
    """Per-individual outcome of one simulated generation."""

    fitness: np.ndarray
    success: np.ndarray
    metrics: dict[str, np.ndarray] = field(default_factory=dict)


class Simulation(ABC):
    """A step-able, deterministic simulation of a whole population at once."""

    ticks = 0

    @property
    @abstractmethod
    def done(self) -> bool: ...

    @abstractmethod
    def step(self) -> None: ...

    @abstractmethod
    def result(self) -> Evaluation: ...

    def run(self) -> Evaluation:
        while not self.done:
            self.step()
        return self.result()


class Environment(ABC):
    """A problem to optimize. Subclasses take their parameters as keyword arguments."""

    genome: Genome
    # GAConfig values that suit this problem; explicit experiment settings override them.
    ga_defaults: ClassVar[dict] = {}

    @abstractmethod
    def simulate(self, genomes: np.ndarray) -> Simulation: ...

    def evaluate(self, genomes: np.ndarray) -> Evaluation:
        return self.simulate(genomes).run()

    def baselines(self) -> dict:
        """Reference results from non-evolutionary methods, if the problem has any."""
        return {}

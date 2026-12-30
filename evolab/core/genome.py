"""Genome representations. A population is a 2-D array of shape (individuals, genes)."""

from abc import ABC, abstractmethod

import numpy as np


class Genome(ABC):
    """Describes how genomes of one representation are created, mutated and compared."""

    is_real = False

    def __init__(self, length: int):
        if length < 1:
            raise ValueError("genome length must be positive")
        self.length = length

    @abstractmethod
    def random(self, rng: np.random.Generator, count: int) -> np.ndarray:
        """Return ``count`` random genomes."""

    @abstractmethod
    def mutate(
        self, population: np.ndarray, rng: np.random.Generator, rate: float, scale: float
    ) -> np.ndarray:
        """Return a mutated copy; each gene mutates with probability ``rate``."""

    @abstractmethod
    def diversity(self, population: np.ndarray) -> float:
        """Population diversity, 0 when all individuals are identical."""


class IntegerGenome(Genome):
    """Fixed-length vector of categorical genes in ``[0, n_values)``."""

    def __init__(self, length: int, n_values: int):
        super().__init__(length)
        if not 2 <= n_values <= 127:
            raise ValueError("n_values must be between 2 and 127")
        self.n_values = n_values

    def random(self, rng, count):
        return rng.integers(0, self.n_values, size=(count, self.length), dtype=np.int8)

    def mutate(self, population, rng, rate, scale):
        mask = rng.random(population.shape) < rate
        # A non-zero offset guarantees that a selected gene actually changes.
        offsets = rng.integers(1, self.n_values, size=population.shape)
        mutated = (population + offsets) % self.n_values
        return np.where(mask, mutated, population).astype(np.int8)

    def diversity(self, population):
        """Probability that two random individuals differ at a random locus."""
        same = sum((np.mean(population == value, axis=0) ** 2) for value in range(self.n_values))
        return float(np.mean(1.0 - same))


class RealGenome(Genome):
    """Fixed-length real vector, e.g. the weights and biases of a neural network."""

    is_real = True

    def __init__(self, length: int, init_scale: float = 1.0, bound: float = 5.0):
        super().__init__(length)
        self.init_scale = init_scale
        self.bound = bound

    def random(self, rng, count):
        values = rng.normal(0.0, self.init_scale, size=(count, self.length))
        return np.clip(values, -self.bound, self.bound)

    def mutate(self, population, rng, rate, scale):
        mask = rng.random(population.shape) < rate
        noise = rng.normal(0.0, scale, size=population.shape)
        return np.clip(population + mask * noise, -self.bound, self.bound)

    def diversity(self, population):
        """Mean per-gene standard deviation."""
        return float(np.mean(np.std(population, axis=0)))

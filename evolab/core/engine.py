"""The genetic algorithm, exposed as an ask/tell loop.

The engine never evaluates anything itself: callers read :attr:`GeneticAlgorithm.population`,
score it however they like and pass the scores to :meth:`GeneticAlgorithm.tell`.
"""

from dataclasses import dataclass

import numpy as np

from evolab.core.crossover import CROSSOVER_METHODS
from evolab.core.genome import Genome
from evolab.core.selection import SELECTION_METHODS


@dataclass
class GAConfig:
    population_size: int = 150
    max_generations: int = 100
    selection: str = "tournament"
    tournament_size: int = 3
    rank_pressure: float = 1.7
    crossover: str = "uniform"
    crossover_rate: float = 0.9
    blend_alpha: float = 0.25
    mutation_rate: float = 0.05
    mutation_scale: float = 0.3
    elitism: int = 4
    immigrant_fraction: float = 0.0
    adaptive_mutation: bool = False
    stagnation_patience: int = 10
    target_fitness: float | None = None
    stagnation_limit: int | None = None
    seed: int = 0

    def validate(self) -> None:
        checks = [
            (self.population_size >= 2, "population_size must be at least 2"),
            (self.max_generations >= 1, "max_generations must be at least 1"),
            (
                self.selection in SELECTION_METHODS,
                f"selection must be one of {sorted(SELECTION_METHODS)}",
            ),
            (
                self.crossover in CROSSOVER_METHODS,
                f"crossover must be one of {sorted(CROSSOVER_METHODS)}",
            ),
            (self.tournament_size >= 1, "tournament_size must be at least 1"),
            (1.0 <= self.rank_pressure <= 2.0, "rank_pressure must be in [1, 2]"),
            (0.0 <= self.crossover_rate <= 1.0, "crossover_rate must be in [0, 1]"),
            (0.0 <= self.mutation_rate <= 1.0, "mutation_rate must be in [0, 1]"),
            (self.mutation_scale >= 0.0, "mutation_scale must not be negative"),
            (self.blend_alpha >= 0.0, "blend_alpha must not be negative"),
            (0 <= self.elitism < self.population_size, "elitism must be in [0, population_size)"),
            (0.0 <= self.immigrant_fraction < 1.0, "immigrant_fraction must be in [0, 1)"),
            (self.stagnation_patience >= 1, "stagnation_patience must be at least 1"),
            (self.seed >= 0, "seed must not be negative"),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)


@dataclass
class GenerationStats:
    generation: int
    best: float
    mean: float
    worst: float
    std: float
    best_so_far: float
    diversity: float
    mutation_rate: float
    best_index: int


class GeneticAlgorithm:
    def __init__(self, genome: Genome, config: GAConfig):
        config.validate()
        if config.crossover == "blend" and not genome.is_real:
            raise ValueError("blend crossover requires a real-valued genome")
        self.genome = genome
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.population = genome.random(self.rng, config.population_size)
        self.generation = 0
        self.best_fitness = -np.inf
        self.best_genome: np.ndarray | None = None
        self.stagnation = 0
        self.stop_reason: str | None = None
        self._boost = 1.0

    @property
    def done(self) -> bool:
        return self.stop_reason is not None

    @property
    def mutation_rate(self) -> float:
        """Current rate, including any adaptive boost."""
        return min(1.0, self.config.mutation_rate * self._boost)

    def tell(self, fitness: np.ndarray) -> GenerationStats:
        """Score the current population and, unless finished, breed the next one."""
        if self.done:
            raise RuntimeError(f"run already finished: {self.stop_reason}")
        fitness = np.asarray(fitness, dtype=float)
        if fitness.shape != (self.config.population_size,):
            raise ValueError("fitness must have one value per individual")
        if not np.all(np.isfinite(fitness)):
            raise ValueError("fitness values must be finite")

        best_index = int(np.argmax(fitness))
        if fitness[best_index] > self.best_fitness + 1e-9:
            self.best_fitness = float(fitness[best_index])
            self.best_genome = self.population[best_index].copy()
            self.stagnation = 0
            self._boost = 1.0
        else:
            self.stagnation += 1

        stats = GenerationStats(
            generation=self.generation,
            best=float(fitness[best_index]),
            mean=float(fitness.mean()),
            worst=float(fitness.min()),
            std=float(fitness.std()),
            best_so_far=self.best_fitness,
            diversity=self.genome.diversity(self.population),
            mutation_rate=self.mutation_rate,
            best_index=best_index,
        )

        self._check_termination()
        if not self.done:
            self._update_boost()
            self.population = self._breed(fitness)
            self.generation += 1
        return stats

    def _check_termination(self) -> None:
        config = self.config
        if config.target_fitness is not None and self.best_fitness >= config.target_fitness:
            self.stop_reason = "target_fitness"
        elif config.stagnation_limit is not None and self.stagnation >= config.stagnation_limit:
            self.stop_reason = "stagnation"
        elif self.generation + 1 >= config.max_generations:
            self.stop_reason = "max_generations"

    def _update_boost(self) -> None:
        """Raise the mutation rate while progress stalls, to escape premature convergence."""
        patience = self.config.stagnation_patience
        if self.config.adaptive_mutation and self.stagnation and self.stagnation % patience == 0:
            self._boost = 1.0 if self._boost >= 4.0 else self._boost * 2.0

    def _breed(self, fitness: np.ndarray) -> np.ndarray:
        config = self.config
        rng = self.rng
        size = config.population_size
        elites = self.population[np.argsort(-fitness, kind="stable")[: config.elitism]]
        immigrants = min(round(size * config.immigrant_fraction), size - config.elitism)
        count = size - config.elitism - immigrants

        select = SELECTION_METHODS[config.selection]
        options = {
            "tournament_size": config.tournament_size,
            "rank_pressure": config.rank_pressure,
        }
        parents_a = self.population[select(fitness, count, rng, **options)]
        parents_b = self.population[select(fitness, count, rng, **options)]
        children = CROSSOVER_METHODS[config.crossover](
            parents_a, parents_b, rng, blend_alpha=config.blend_alpha
        )
        crossed = rng.random((count, 1)) < config.crossover_rate
        children = np.where(crossed, children, parents_a)
        children = self.genome.mutate(children, rng, self.mutation_rate, config.mutation_scale)
        parts = [elites, children, self.genome.random(rng, immigrants)]
        return np.concatenate(parts).astype(self.population.dtype)

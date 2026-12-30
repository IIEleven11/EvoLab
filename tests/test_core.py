import numpy as np
import pytest

from evolab.core import GAConfig, GeneticAlgorithm, IntegerGenome, RealGenome
from evolab.core.crossover import CROSSOVER_METHODS
from evolab.core.selection import SELECTION_METHODS


def onemax(population):
    return population.sum(axis=1).astype(float)


def run(config, genome=None, score=onemax):
    engine = GeneticAlgorithm(genome or IntegerGenome(40, 2), config)
    history = []
    while not engine.done:
        history.append(engine.tell(score(engine.population)))
    return engine, history


@pytest.mark.parametrize("name", SELECTION_METHODS)
def test_selection_favours_fitter_individuals_including_negative_fitness(name):
    fitness = np.linspace(-50, -1, 20)
    chosen = SELECTION_METHODS[name](fitness, 5000, np.random.default_rng(0))
    assert fitness[chosen].mean() > fitness.mean() + 3


@pytest.mark.parametrize("name", SELECTION_METHODS)
def test_selection_handles_a_uniform_population(name):
    chosen = SELECTION_METHODS[name](np.zeros(10), 100, np.random.default_rng(0))
    assert chosen.min() >= 0 and chosen.max() < 10


@pytest.mark.parametrize("name", ["single_point", "two_point", "uniform", "none"])
def test_crossover_children_take_every_gene_from_a_parent(name):
    a, b = np.zeros((50, 12), dtype=int), np.ones((50, 12), dtype=int)
    child = CROSSOVER_METHODS[name](a, b, np.random.default_rng(0))
    assert child.shape == a.shape and set(np.unique(child)) <= {0, 1}
    assert child.any() == (name != "none")


def test_mutation_rate_bounds():
    rng = np.random.default_rng(0)
    genome = IntegerGenome(30, 4)
    population = genome.random(rng, 20)
    assert np.array_equal(genome.mutate(population, rng, 0.0, 0), population)
    assert np.all(genome.mutate(population, rng, 1.0, 0) != population)

    real = RealGenome(30, bound=2.0)
    mutated = real.mutate(real.random(rng, 20), rng, 1.0, 100.0)
    assert np.abs(mutated).max() <= 2.0


def test_diversity_is_zero_for_clones():
    assert IntegerGenome(5, 3).diversity(np.ones((8, 5), dtype=np.int8)) == 0
    assert RealGenome(5).diversity(np.ones((8, 5))) == 0


@pytest.mark.parametrize("selection", SELECTION_METHODS)
def test_engine_optimizes_and_elitism_never_loses_the_best(selection):
    _, history = run(GAConfig(population_size=60, max_generations=60, selection=selection))
    best = [s.best for s in history]
    assert best == sorted(best)
    assert best[-1] >= 34 > best[0]


def test_blend_crossover_optimizes_real_genomes():
    config = GAConfig(population_size=60, max_generations=60, crossover="blend")
    engine, _ = run(config, RealGenome(5), lambda p: -((p - 1.5) ** 2).sum(axis=1))
    assert engine.best_fitness > -0.1
    with pytest.raises(ValueError, match="real-valued"):
        GeneticAlgorithm(IntegerGenome(5, 2), config)


def test_same_seed_same_run_and_different_seed_differs():
    config = {"population_size": 30, "max_generations": 10, "immigrant_fraction": 0.1}
    first, _ = run(GAConfig(seed=3, **config))
    second, _ = run(GAConfig(seed=3, **config))
    other, _ = run(GAConfig(seed=4, **config))
    assert np.array_equal(first.population, second.population)
    assert not np.array_equal(first.population, other.population)
    assert first.population.shape == (30, 40)


@pytest.mark.parametrize(
    "settings, reason, generations",
    [
        ({"max_generations": 7}, "max_generations", 7),
        ({"target_fitness": 1.0}, "target_fitness", 1),
        ({"stagnation_limit": 3}, "stagnation", 4),
    ],
)
def test_termination_conditions(settings, reason, generations):
    engine, history = run(GAConfig(**settings), score=lambda p: np.ones(len(p)))
    assert engine.stop_reason == reason and len(history) == generations
    with pytest.raises(RuntimeError):
        engine.tell(np.ones(len(engine.population)))


def test_adaptive_mutation_boosts_during_stagnation():
    config = GAConfig(max_generations=12, adaptive_mutation=True, stagnation_patience=5)
    _, history = run(config, score=lambda p: np.ones(len(p)))
    assert history[-1].mutation_rate > history[0].mutation_rate


@pytest.mark.parametrize(
    "settings",
    [{"elitism": 150}, {"selection": "best"}, {"mutation_rate": 2}, {"population_size": 1}],
)
def test_invalid_configuration_is_rejected(settings):
    with pytest.raises(ValueError):
        GeneticAlgorithm(IntegerGenome(4, 2), GAConfig(**settings))


def test_non_finite_fitness_is_rejected():
    engine = GeneticAlgorithm(IntegerGenome(4, 2), GAConfig(population_size=10))
    with pytest.raises(ValueError, match="finite"):
        engine.tell(np.full(10, np.nan))

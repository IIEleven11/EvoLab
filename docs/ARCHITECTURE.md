# Architecture

```
evolab/
  core/          engine, genomes, selection, crossover, environment interface (NumPy only)
  envs/maze/     generator, controllers, fitness, simulation, BFS/A*
  envs/racing/   track, physics, sensors, network, fitness, simulation
  experiment.py  configuration and the run record
  analytics/     persistence, plots, comparison, benchmark
  ui/            Pygame window, renderers, widgets
  cli.py
```

Dependencies point inwards: `core` knows nothing about environments, environments know nothing
about analytics or the UI, and only the `ui` command imports Pygame.

## The generation loop

The engine never calls an environment. It offers a population and receives scores:

```python
simulation = env.simulate(engine.population)  # Experiment.begin()
while not simulation.done:
    simulation.step()  # the UI draws between steps
evaluation = simulation.result()
engine.tell(evaluation.fitness)  # Experiment.finish()
```

Headless runs, the animated window, turbo mode and playback all use this same simulation code, so
what you watch is exactly what was scored.

A population is a `(individuals, genes)` NumPy array and each simulation advances all individuals
at once, which is where the performance comes from.

Each generation: elites are copied unchanged, random immigrants are optionally added, and the rest
are bred by selection, crossover (with probability `crossover_rate`) and mutation. With
`adaptive_mutation`, the mutation rate doubles every `stagnation_patience` generations without
improvement: 2x, then 4x, then back to normal. It also returns to normal as soon as the best
improves.

## Adding an environment

See [resource_allocation.py](../examples/resource_allocation.py) for a complete example.

1. Subclass `Environment`. Set `self.genome` to an `IntegerGenome`, a `RealGenome` or your own
   `Genome` subclass, and optionally `ga_defaults`.
2. Subclass `Simulation`: implement `done`, `step()` (increment `ticks`) and `result()`, which
   returns an `Evaluation` with per-individual `fitness` (higher is better, finite), `success` and
   any named `metrics`. Metrics are recorded automatically.
3. Call `register_environment("name", YourEnvironment)`. To use it from the CLI, add it to
   `ENVIRONMENTS` in `evolab/envs/__init__.py`.
4. Optional: override `baselines()`, and add a `Renderer` subclass in `evolab/ui/renderers.py`.
   Without one the window shows charts and statistics only. The configuration panel offers
   environment-specific settings only for the built-in environments.

Simulations must be deterministic: replay, reproduction and elitism depend on it. Put any
randomness in the construction of the environment and seed it from a parameter.

## Design decisions

**Maze controller.** A memoryless direction-per-cell policy was tried first. It rarely reached the
goal on 15x15 mazes, even with 400 generations and low mutation rates: a single harmful mutation on
the current route cuts it short, and the longest dead-end branch dominates the population. Giving agents a memory of visited cells makes
the problem tractable while evolution still decides the route. The memoryless version remains as
`controller: "reactive"`.

**Maze fitness.** Unsolved agents score proximity to the goal plus exploration. Solvers score in a
strictly higher band that rewards shorter routes. The default proximity measure is Manhattan
distance; `geodesic` uses true walking distance, which gives the GA the answer BFS would compute.

**Track lookup grid.** Each track precomputes, for a grid of points, the distance to the centreline
and the nearest centreline index. Collision tests, sensor rays and lap progress are then array
lookups, at a positional precision of about 3 world units.

**Lap time** is total race time divided by the number of laps, starting from standstill.

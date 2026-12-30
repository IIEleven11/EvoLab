# EvoLab

A modular genetic algorithm platform. Populations of agents evolve to solve mazes and drive race
cars, live in a Pygame window or headlessly from the command line.

- [Architecture and extension guide](docs/ARCHITECTURE.md)
- [Benchmarks](docs/BENCHMARKS.md)

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # uses Python 3.12, as pinned in .python-version
uv run evolab ui maze
```

## Commands

```bash
uv run evolab ui racing                              # interactive simulation
uv run evolab run --config configs/racing.json       # headless run, saved under experiments/
uv run evolab run maze --set ga.selection=rank --set env.width=31 --set env.height=31
uv run evolab ui --replay experiments/<run>          # play back every recorded generation
uv run evolab reproduce experiments/<run>            # re-run and verify identical results
uv run evolab evaluate experiments/<run> --set env.track=oval   # test on an unseen track
uv run evolab plot experiments/<a> experiments/<b>   # compare saved runs in one chart
uv run evolab compare configs/compare_selection.json --jobs 8   # variants x seeds
uv run evolab benchmark                              # headless throughput
uv run python examples/resource_allocation.py        # a custom environment
```

Use `--help` on any command for its options.

## Interactive window

| Control | Key | Effect |
|---|---|---|
| Start / Pause | Space | Run or pause |
| Reset | R | Restart, applying configuration changes |
| Turbo | T | Evolve without animating agents |
| Save | S | Write the completed generations to `experiments/` |
| Playback | P | Replay recorded generations (top agents of each) |
| < Gen, Gen > | Left, Right | Choose the generation to replay |
| Slower, Faster | Down, Up | 0.25x to 32x |
| Overlay | O | Maze: BFS shortest path. Racing: sensor rays |

The highlighted agent (white ring or white car) is the best of the previous generation; in the
first generation it is simply a random individual. In playback it is the best of the generation
being replayed.

## The two problems

**Maze.** The genome holds one preferred direction per cell. With the default `explorer`
controller, agents remember visited cells and backtrack from dead ends, so evolution optimizes the
route: which way to turn, and how rarely the preference points into a wall (counted as a
collision). The `reactive` controller has no memory and stops at the first wall or loop. It is very
deceptive and often fails to solve large mazes, which makes it useful for studying premature
convergence.

**Racing.** A small neural network (7 range sensors and speed in; steering and throttle out) drives
each car. The genome is its weights and biases. Cars brake for corners because grip limits the turn
rate at speed. A car is retired when it collides (`max_collisions`), stalls or runs out of time.
Cars do not collide with each other.

## Configuration

An experiment file has this shape; every key is optional and unknown keys are rejected.

```json
{
  "name": "my-run",
  "environment": "racing",
  "env": {"track": "hairpin", "laps": 2, "hidden": [8, 6]},
  "ga": {"population_size": 150, "selection": "tournament", "crossover": "blend", "seed": 7},
  "record_top_k": 20
}
```

**GA settings** (`ga.*`): `population_size`, `max_generations`, `selection` (`tournament`,
`roulette`, `rank`), `tournament_size`, `rank_pressure`, `crossover` (`single_point`, `two_point`,
`uniform`, `blend` for real genomes, `none`), `crossover_rate`, `blend_alpha`, `mutation_rate`
(per gene), `mutation_scale` (real genomes), `elitism`, `immigrant_fraction`, `adaptive_mutation`,
`stagnation_patience`, `target_fitness`, `stagnation_limit`, `seed`.

**Maze** (`env.*`): `width`, `height`, `maze_seed`, `braid` (fraction of dead ends opened into
loops), `controller`, `max_steps`, `distance_metric` (`manhattan`, `geodesic`),
`exploration_weight`, `collision_penalty`.

**Racing** (`env.*`): `track` (`oval`, `circuit`, `hairpin`, `random`), `track_seed`,
`track_width`, `laps`, `max_time`, `dt`, `sensors`, `sensor_range`, `hidden`, `max_collisions`,
`collision_penalty`, `stall_time`.

## Saved experiments

| File | Contents |
|---|---|
| `config.json` | The full configuration, including the seed |
| `history.csv`, `history.json` | Per generation: best, mean, worst, diversity, completion rate, duration, problem metrics |
| `summary.json` | Outcome, best agent metrics and BFS/A* baselines |
| `genomes.npz` | The best `record_top_k` genomes of each generation, used for playback |
| `history.png` | Charts (headless runs) |

Runs are deterministic for a given configuration and seed on the same machine and library
versions; only durations differ. Different CPUs or NumPy versions can change floating-point
results in the last digits, which can make racing runs diverge.

## Development

```bash
uv run pytest
uvx ruff check . && uvx ruff format --check .
```

UI tests use SDL's dummy video driver, so they need no display.

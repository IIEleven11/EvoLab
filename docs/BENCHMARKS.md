# Benchmarks

Measured on an AMD Ryzen 9 9950X3D with Python 3.12 and default settings, single process. Timings
vary between machines.

## Headless throughput

`uv run evolab benchmark --generations 30`

| Environment | Population | Evaluations/s | Simulation ticks/s |
|---|---|---|---|
| Maze 21x21 | 200 | 11,306 | 24,661 |
| Racing, circuit | 100 | 1,575 | 10,269 |

Racing evaluations get slower as drivers improve, because cars survive longer.

## Maze: GA against BFS and A*

Seeds 0–4 of the GA, population 200, 100 generations, `maze_seed` 7, `braid` 0.3.

| Size | BFS = A* path | BFS / A* cells expanded | GA runs finding the optimum | Generation first optimal | GA time per run |
|---|---|---|---|---|---|
| 15x15 | 64 | 83 / 70 | 5/5 | 0 | 0.7 s |
| 21x21 | 64 | 398 / 268 | 5/5 | 3–7 | 1.2 s |
| 31x31 | 110 | 741 / 539 | 5/5 | 6–21 | 2.6 s |
| 41x41 | 192 | 1681 / 1645 | 2/5 (others 194) | 6–8 | 4.4 s |

Classical search is far cheaper: a maze with a known graph is exactly what BFS and A* are for, and
each needs a single pass where the GA needs thousands of agent evaluations. The maze is a testbed
with a known optimum for judging evolutionary configurations. On 15x15 a random first generation of
200 already contains the optimal route, so use 21x21 or larger to observe evolution.

## Racing

Seeds 0–4, population 100, 50 generations, one lap from standstill.

| Track | Runs finishing a lap | First finish (generation) | Median best lap | Best–worst lap |
|---|---|---|---|---|
| oval | 5/5 | 0–2 | 9.85 s | 9.75–9.90 s |
| circuit | 5/5 | 6–15 | 15.75 s | 15.25–16.45 s |
| hairpin | 5/5 | 7–27 | 17.90 s | 17.30–19.85 s |
| random (seed 0) | 5/5 | 2–9 | 9.80 s | 9.45–10.10 s |

A driver evolved on `circuit` (`configs/racing.json`) also completed `oval` without collisions.
This is a single observation, not a guarantee of generalization.

## Configuration comparisons

`uv run evolab compare configs/compare_selection.json` (maze, 60 generations, 5 seeds):

| Selection | Mean best fitness | Final completion rate |
|---|---|---|
| tournament | 741.95 | 99.1% |
| rank | 741.86 | 97.5% |
| roulette | 740.52 | 97.2% |

`uv run evolab compare configs/compare_crossover.json` (hairpin, 40 generations, 3 seeds):

| Crossover | Mean best fitness (± std) | Mean first finish | Final completion rate |
|---|---|---|---|
| two_point | 1594 ± 17 | gen 13 | 36% |
| mutation only | 1586 ± 21 | gen 10 | 61% |
| blend | 1584 ± 15 | gen 9 | 56% |
| uniform | 1554 ± 53 | gen 16 | 28% |

With only three seeds the fitness differences are within noise. The completion-rate gap suggests
that mixing individual network weights (uniform, two-point) disrupts working drivers more often.

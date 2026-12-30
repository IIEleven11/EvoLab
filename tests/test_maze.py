import itertools

import numpy as np
import pytest

from evolab.envs.maze.env import MazeEnvironment
from evolab.envs.maze.generator import DIRECTIONS, generate_maze
from evolab.envs.maze.pathfinding import astar, bfs


def policy_along(env, path):
    """A genome that points each cell of ``path`` at the next one."""
    genome = np.zeros(env.maze.cells, dtype=np.int8)
    for cell, following in itertools.pairwise(path):
        genome[cell] = list(env.maze.neighbours[cell]).index(following)
    return genome


def test_perfect_maze_is_a_spanning_tree_and_braiding_adds_loops():
    perfect = generate_maze(12, 9, seed=1)
    edges = (perfect.neighbours >= 0).sum() // 2
    assert edges == perfect.cells - 1
    assert all(bfs(perfect, 0, cell).length >= 0 for cell in range(perfect.cells))
    braided = generate_maze(12, 9, seed=1, braid=1.0)
    assert (braided.neighbours >= 0).sum() // 2 > edges
    assert not np.any((braided.neighbours >= 0).sum(axis=1) == 1)


def test_walls_are_symmetric_and_respect_the_border():
    maze = generate_maze(8, 8, seed=2, braid=0.5)
    for cell in range(maze.cells):
        x, y = maze.coords(cell)
        for direction, other in enumerate(maze.neighbours[cell]):
            if other < 0:
                continue
            assert maze.neighbours[other, (direction + 2) % 4] == cell
            dx, dy = DIRECTIONS[direction]
            assert maze.coords(other) == (x + dx, y + dy)


@pytest.mark.parametrize("seed", range(5))
def test_astar_matches_bfs(seed):
    maze = generate_maze(15, 15, seed=seed, braid=0.5)
    goal = maze.cells - 1
    assert astar(maze, 0, goal).length == bfs(maze, 0, goal).length


@pytest.mark.parametrize("controller", ["explorer", "reactive"])
def test_optimal_policy_solves_the_maze_in_bfs_steps(controller):
    env = MazeEnvironment(controller=controller)
    path = bfs(env.maze, env.start, env.goal).path
    simulation = env.simulate(policy_along(env, path)[None])
    result = simulation.run()
    assert result.success[0]
    assert result.metrics["path_length"][0] == len(path) - 1
    assert simulation.path(0) == path


def test_reactive_agent_stops_at_the_first_wall():
    env = MazeEnvironment(controller="reactive")
    result = env.evaluate(np.zeros((1, env.maze.cells), dtype=np.int8))  # north from the top row
    assert result.metrics["collisions"][0] == 1
    assert result.metrics["path_length"][0] == 0 and not result.success[0]


def test_explorer_counts_the_bump_but_keeps_exploring():
    env = MazeEnvironment(controller="explorer", max_steps=2000)
    result = env.evaluate(np.zeros((1, env.maze.cells), dtype=np.int8))
    assert result.success[0] and result.metrics["collisions"][0] > 0


def test_explorer_moves_only_between_connected_cells():
    env = MazeEnvironment(width=9, height=9)
    simulation = env.simulate(env.genome.random(np.random.default_rng(0), 30))
    while not simulation.done:
        before = simulation.positions.copy()
        simulation.step()
        for a, b in zip(before, simulation.positions):
            assert a == b or b in env.maze.neighbours[a]


def test_any_solver_outscores_any_non_solver():
    env = MazeEnvironment(exploration_weight=2.0, collision_penalty=1.0)
    result = env.evaluate(env.genome.random(np.random.default_rng(0), 300))
    assert result.success.any() and not result.success.all()
    assert result.fitness[result.success].min() > result.fitness[~result.success].max()


@pytest.mark.parametrize(
    "params",
    [{"width": 1}, {"braid": 2}, {"controller": "x"}, {"distance_metric": "x"}],
)
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        MazeEnvironment(**params)

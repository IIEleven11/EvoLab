"""Maze navigation environment."""

from typing import ClassVar

import numpy as np

from evolab.core.environment import Environment, Evaluation, Simulation
from evolab.envs.maze.controller import CONTROLLERS
from evolab.envs.maze.fitness import maze_fitness
from evolab.envs.maze.generator import generate_maze
from evolab.envs.maze.pathfinding import astar, bfs, distances_to


class MazeEnvironment(Environment):
    """Agents walk from the top-left to the bottom-right cell within ``max_steps`` moves.

    A ``reactive`` agent also stops when it hits a wall or revisits a cell (its policy is
    deterministic, so it would loop forever).
    """

    ga_defaults: ClassVar[dict] = {
        "population_size": 200,
        "mutation_rate": 0.02,
        "max_generations": 100,
    }

    def __init__(
        self,
        width: int = 21,
        height: int = 21,
        maze_seed: int = 7,
        braid: float = 0.3,
        controller: str = "explorer",
        max_steps: int | None = None,
        distance_metric: str = "manhattan",
        exploration_weight: float = 1.0,
        collision_penalty: float = 0.5,
    ):
        if controller not in CONTROLLERS:
            raise ValueError(f"controller must be one of {sorted(CONTROLLERS)}")
        if distance_metric not in ("manhattan", "geodesic"):
            raise ValueError("distance_metric must be 'manhattan' or 'geodesic'")
        if not 0.0 <= exploration_weight <= 2.0:
            raise ValueError("exploration_weight must be in [0, 2]")
        if not 0.0 <= collision_penalty <= 1.0:
            raise ValueError("collision_penalty must be in [0, 1]")
        self.maze = generate_maze(width, height, maze_seed, braid)
        self.start = 0
        self.goal = self.maze.cells - 1
        self.max_steps = max_steps if max_steps is not None else self.maze.cells
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.exploration_weight = exploration_weight
        self.collision_penalty = collision_penalty
        if distance_metric == "manhattan":
            self.distance = self.maze.manhattan(self.goal)
        else:
            self.distance = np.array(distances_to(self.maze, self.goal))
        self.controller = CONTROLLERS[controller](self.maze)
        self.genome = self.controller.genome

    def simulate(self, genomes):
        return MazeSimulation(self, genomes)

    def baselines(self):
        results = {}
        for name, search in (("bfs", bfs), ("astar", astar)):
            found = search(self.maze, self.start, self.goal)
            results[name] = {"path_length": found.length, "cells_expanded": found.expanded}
        return results


class MazeSimulation(Simulation):
    def __init__(self, env: MazeEnvironment, genomes: np.ndarray):
        self.env = env
        self.genomes = genomes
        n, cells = len(genomes), env.maze.cells
        self.ticks = 0
        self.positions = np.full(n, env.start)
        self.active = np.ones(n, dtype=bool)
        self.reached = np.zeros(n, dtype=bool)
        self.collisions = np.zeros(n, dtype=int)
        self.steps = np.zeros(n, dtype=int)
        self.visited = np.zeros((n, cells), dtype=bool)
        self.visited[:, env.start] = True
        self.closest = np.full(n, env.distance[env.start])
        # Route from the start to each agent's position, excluding abandoned dead ends.
        self.route = np.full((n, cells), env.start)
        self.depth = np.zeros(n, dtype=int)
        if env.controller.remembers:
            self._count_blocked_preference(np.arange(n))

    @property
    def done(self):
        return self.ticks >= self.env.max_steps or not self.active.any()

    def step(self):
        if self.done:
            return
        env = self.env
        agents = np.flatnonzero(self.active)
        targets = env.controller.act(self.genomes, agents, self.positions[agents], self.visited)
        blocked = targets < 0
        if env.controller.remembers:
            self._backtrack(agents[blocked])
        else:
            self.collisions[agents[blocked]] += 1
            self.active[agents[blocked]] = False
        self._advance(agents[~blocked], targets[~blocked])
        self.ticks += 1

    def _advance(self, agents, targets):
        env = self.env
        new = ~self.visited[agents, targets]
        self.positions[agents] = targets
        self.steps[agents] += 1
        self.visited[agents, targets] = True
        self.closest[agents] = np.minimum(self.closest[agents], env.distance[targets])
        self.depth[agents[new]] += 1
        self.route[agents[new], self.depth[agents[new]]] = targets[new]

        arrived = targets == env.goal
        self.reached[agents[arrived]] = True
        self.active[agents[arrived | ~new]] = False
        if env.controller.remembers:
            self._count_blocked_preference(agents[~arrived])

    def _backtrack(self, agents):
        stuck = self.depth[agents] == 0
        self.active[agents[stuck]] = False
        agents = agents[~stuck]
        self.depth[agents] -= 1
        self.positions[agents] = self.route[agents, self.depth[agents]]
        self.steps[agents] += 1

    def _count_blocked_preference(self, agents):
        """An explorer 'collides' when it first enters a cell whose gene points at a wall."""
        positions = self.positions[agents]
        preferred = self.genomes[agents, positions]
        self.collisions[agents] += self.env.maze.neighbours[positions, preferred] < 0

    def path(self, agent: int) -> list[int]:
        """The agent's current route from the start."""
        return self.route[agent, : self.depth[agent] + 1].tolist()

    def result(self):
        env = self.env
        explored = self.visited.sum(axis=1)
        fitness = maze_fitness(
            closest=self.closest,
            max_distance=max(int(env.distance.max()), 1),
            explored=explored,
            cells=env.maze.cells,
            steps=self.steps,
            max_steps=env.max_steps,
            collisions=self.collisions,
            reached=self.reached,
            exploration_weight=env.exploration_weight,
            collision_penalty=env.collision_penalty,
        )
        return Evaluation(
            fitness=fitness,
            success=self.reached.copy(),
            metrics={
                "path_length": self.steps.copy(),
                "explored_cells": explored,
                "collisions": self.collisions.copy(),
            },
        )

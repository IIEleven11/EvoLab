"""Classical pathfinding, used as baselines for the evolved agents."""

import heapq
from collections import deque
from dataclasses import dataclass

from evolab.envs.maze.generator import Maze


@dataclass
class PathResult:
    path: list[int]
    expanded: int

    @property
    def length(self) -> int:
        """Number of moves, or -1 if the goal is unreachable."""
        return len(self.path) - 1


def _reconstruct(parents, goal):
    path = [goal]
    while parents[path[-1]] is not None:
        path.append(parents[path[-1]])
    return path[::-1]


def bfs(maze: Maze, start: int, goal: int) -> PathResult:
    parents = {start: None}
    queue = deque([start])
    expanded = 0
    while queue:
        cell = queue.popleft()
        expanded += 1
        if cell == goal:
            return PathResult(_reconstruct(parents, goal), expanded)
        for other in maze.neighbours[cell].tolist():
            if other >= 0 and other not in parents:
                parents[other] = cell
                queue.append(other)
    return PathResult([], expanded)


def astar(maze: Maze, start: int, goal: int) -> PathResult:
    heuristic = maze.manhattan(goal).tolist()
    parents = {start: None}
    cost = {start: 0}
    # Ties on f are broken towards the node closest to the goal.
    frontier = [(heuristic[start], heuristic[start], start)]
    closed = set()
    while frontier:
        _, _, cell = heapq.heappop(frontier)
        if cell in closed:
            continue
        closed.add(cell)
        if cell == goal:
            return PathResult(_reconstruct(parents, goal), len(closed))
        for other in maze.neighbours[cell].tolist():
            if other >= 0 and cost[cell] + 1 < cost.get(other, float("inf")):
                cost[other] = cost[cell] + 1
                parents[other] = cell
                heapq.heappush(frontier, (cost[other] + heuristic[other], heuristic[other], other))
    return PathResult([], len(closed))


def distances_to(maze: Maze, goal: int) -> list[int]:
    """Walking distance from every cell to ``goal``."""
    distance = [maze.cells] * maze.cells
    distance[goal] = 0
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for other in maze.neighbours[cell].tolist():
            if other >= 0 and distance[other] > distance[cell] + 1:
                distance[other] = distance[cell] + 1
                queue.append(other)
    return distance

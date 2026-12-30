"""Per-environment drawing. Agent 0 is highlighted: it is the best of the previous generation."""

import math

import pygame

from evolab.envs.maze.env import MazeEnvironment
from evolab.envs.racing.env import RacingEnvironment
from evolab.envs.racing.track import WORLD_HEIGHT, WORLD_WIDTH
from evolab.ui import widgets

MAX_DRAWN = 150


class Renderer:
    """Fallback for environments without a dedicated view."""

    ticks_per_second = 30.0

    def __init__(self, env, rect):
        self.env = env
        self.rect = pygame.Rect(rect)

    def draw(self, surface, simulation, show_reference):
        widgets.text(
            surface,
            f"No renderer for {type(self.env).__name__}: tick {simulation.ticks}",
            self.rect.center,
            anchor="center",
        )


class MazeRenderer(Renderer):
    ticks_per_second = 20.0

    def __init__(self, env, rect):
        super().__init__(env, rect)
        maze = env.maze
        self.cell = min(self.rect.width / maze.width, self.rect.height / maze.height)
        self.left = self.rect.x + (self.rect.width - self.cell * maze.width) / 2
        self.top = self.rect.y + (self.rect.height - self.cell * maze.height) / 2
        self.reference = self._shortest_path()

    def _shortest_path(self):
        from evolab.envs.maze.pathfinding import bfs

        return bfs(self.env.maze, self.env.start, self.env.goal).path

    def _center(self, cell):
        x, y = self.env.maze.coords(int(cell))
        return self.left + (x + 0.5) * self.cell, self.top + (y + 0.5) * self.cell

    def _square(self, cell, color):
        x, y = self._center(cell)
        size = self.cell * 0.7
        pygame.draw.rect(self.surface, color, (x - size / 2, y - size / 2, size, size))

    def draw(self, surface, simulation, show_reference):
        self.surface = surface
        maze = self.env.maze
        self._square(self.env.start, (50, 90, 140))
        self._square(self.env.goal, (60, 130, 80))
        if show_reference and len(self.reference) > 1:
            points = [self._center(c) for c in self.reference]
            pygame.draw.lines(surface, (170, 120, 40), False, points, max(2, int(self.cell / 5)))
        route = simulation.path(0)
        if len(route) > 1:
            points = [self._center(c) for c in route]
            pygame.draw.lines(surface, widgets.ACCENT, False, points, max(2, int(self.cell / 8)))

        wall = (175, 182, 200)
        for cell in range(maze.cells):
            x, y = maze.coords(cell)
            left, top = self.left + x * self.cell, self.top + y * self.cell
            right, bottom = left + self.cell, top + self.cell
            north, east, south, west = maze.neighbours[cell] < 0
            if north:
                pygame.draw.line(surface, wall, (left, top), (right, top), 2)
            if west:
                pygame.draw.line(surface, wall, (left, top), (left, bottom), 2)
            if south and y == maze.height - 1:
                pygame.draw.line(surface, wall, (left, bottom), (right, bottom), 2)
            if east and x == maze.width - 1:
                pygame.draw.line(surface, wall, (right, top), (right, bottom), 2)

        radius = max(2, self.cell * 0.14)
        for agent in range(min(len(simulation.positions), MAX_DRAWN) - 1, -1, -1):
            x, y = self._center(simulation.positions[agent])
            # A fixed per-agent offset keeps agents sharing a cell distinguishable.
            angle = agent * 2.399963
            spread = self.cell * 0.28 * math.sqrt((agent % 37) / 37)
            position = x + spread * math.cos(angle), y + spread * math.sin(angle)
            if simulation.reached[agent]:
                color = widgets.GOOD
            elif simulation.active[agent]:
                color = widgets.WARN
            else:
                color = widgets.BAD
            pygame.draw.circle(surface, color, position, radius)
        x, y = self._center(simulation.positions[0])
        pygame.draw.circle(surface, (255, 255, 255), (x, y), radius * 2, 2)


class RacingRenderer(Renderer):
    def __init__(self, env, rect):
        super().__init__(env, rect)
        self.ticks_per_second = 1.0 / env.dt
        self.scale = min(self.rect.width / WORLD_WIDTH, self.rect.height / WORLD_HEIGHT)
        self.left = self.rect.x + (self.rect.width - WORLD_WIDTH * self.scale) / 2
        self.top = self.rect.y + (self.rect.height - WORLD_HEIGHT * self.scale) / 2
        self.road = self._draw_road()
        self.trail: list[tuple[float, float]] = []
        self.trail_owner = None

    def _point(self, x, y):
        return self.left + x * self.scale, self.top + y * self.scale

    def _draw_road(self):
        track = self.env.track
        road = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        points = [
            (self.left - self.rect.x + x * self.scale, self.top - self.rect.y + y * self.scale)
            for x, y in track.centerline
        ]
        radius = track.width / 2 * self.scale
        for color, size in (((190, 190, 200), radius + 2), ((52, 56, 68), radius)):
            for point in points:
                pygame.draw.circle(road, color, point, size)
        pygame.draw.lines(road, (95, 100, 115), True, points, 1)
        (x, y), (nx, ny) = points[0], points[1]
        normal = math.atan2(ny - y, nx - x) + math.pi / 2
        dx, dy = radius * math.cos(normal), radius * math.sin(normal)
        pygame.draw.line(road, (255, 255, 255), (x - dx, y - dy), (x + dx, y + dy), 4)
        return road

    def _car(self, surface, x, y, heading, color):
        corners = [(9, 0), (-6, 5), (-6, -5)]
        c, s = math.cos(heading), math.sin(heading)
        points = [self._point(x + px * c - py * s, y + px * s + py * c) for px, py in corners]
        pygame.draw.polygon(surface, color, points)

    def draw(self, surface, simulation, show_reference):
        surface.blit(self.road, self.rect.topleft)
        if self.trail_owner is not simulation:
            self.trail, self.trail_owner = [], simulation
        leader = self._point(simulation.x[0], simulation.y[0])
        if not self.trail or self.trail[-1] != leader:
            self.trail.append(leader)
        if len(self.trail) > 1:
            pygame.draw.lines(surface, widgets.ACCENT, False, self.trail, 2)

        if show_reference and simulation.active[0]:
            sensors = self.env.sensors
            x, y, heading = simulation.x[:1], simulation.y[:1], simulation.heading[:1]
            readings = sensors.read(self.env.track, x, y, heading)[0] * sensors.max_range
            for offset, reading in zip(sensors.angles, readings):
                end = (
                    x[0] + reading * math.cos(heading[0] + offset),
                    y[0] + reading * math.sin(heading[0] + offset),
                )
                pygame.draw.line(surface, (110, 190, 190), leader, self._point(*end), 1)

        for car in range(min(len(simulation.x), MAX_DRAWN) - 1, -1, -1):
            if simulation.finished[car]:
                color = widgets.GOOD
            elif simulation.active[car]:
                color = widgets.WARN
            else:
                color = (135, 70, 75)
            if car == 0:
                color = (255, 255, 255)
            self._car(surface, simulation.x[car], simulation.y[car], simulation.heading[car], color)


def create_renderer(env, rect) -> Renderer:
    for environment, renderer in (
        (MazeEnvironment, MazeRenderer),
        (RacingEnvironment, RacingRenderer),
    ):
        if isinstance(env, environment):
            return renderer(env, rect)
    return Renderer(env, rect)

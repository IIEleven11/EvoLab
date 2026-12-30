"""Interactive simulation window: controls, configuration panel, charts and playback."""

import time
from dataclasses import dataclass

import pygame

from evolab.analytics.storage import ExperimentRecord, default_directory, save_experiment
from evolab.core.crossover import CROSSOVER_METHODS
from evolab.core.selection import SELECTION_METHODS
from evolab.envs import ENVIRONMENTS
from evolab.envs.racing.track import TRACKS
from evolab.experiment import Experiment, ExperimentConfig
from evolab.ui import widgets
from evolab.ui.renderers import create_renderer

WINDOW = (1280, 800)
VIEW = pygame.Rect(10, 10, 890, 610)
PANEL = pygame.Rect(910, 10, 360, 780)
SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16, 32]
FPS = 60
HOLD_SECONDS = 0.6


@dataclass
class Setting:
    label: str
    section: str
    keys: tuple[str, ...]
    choices: list
    default: object


class App:
    def __init__(self, config: ExperimentConfig, record: ExperimentRecord | None = None):
        pygame.init()
        try:
            self.screen = pygame.display.set_mode(WINDOW, pygame.SCALED | pygame.RESIZABLE)
        except pygame.error:
            self.screen = pygame.display.set_mode(WINDOW)
        pygame.display.set_caption("EvoLab")
        self.record = record
        self.data = config.to_dict()
        self.speed = 2
        self.show_reference = True
        self.quit = False
        self.buttons: list[widgets.Button] = []
        self.message = ""
        self._build(config)
        if record is not None:
            self.toggle_playback()
            self.message = "replaying saved experiment"

    # ----- experiment lifecycle -------------------------------------------------

    def _build(self, config: ExperimentConfig):
        self.experiment = Experiment(config)
        self.renderer = create_renderer(self.experiment.env, VIEW)
        self.running = False
        self.turbo = False
        self.playback: int | None = None
        self.pending = False
        self._start_generation()

    def _start_generation(self):
        self.simulation = self.experiment.begin()
        self.compute_time = 0.0
        self.credit = 0.0
        self.hold = 0.0
        self.completed = False

    def reset(self):
        try:
            config = ExperimentConfig.from_dict(self.data)
            self._build(config)
        except ValueError as error:
            self.message = str(error)
            return
        self.record = None
        self.message = "reset"

    def toggle_running(self):
        if self.playback is None and self.experiment.done:
            self.message = "run finished: press Reset to start again"
            return
        if self.playback is not None and not self.running and self._playback_finished():
            self.show_generation(0 if self.playback == self._last_generation() else self.playback)
        self.running = not self.running

    def toggle_turbo(self):
        if self.playback is not None or self.experiment.done:
            return
        self.turbo = not self.turbo
        self.running = self.turbo or self.running

    def _complete_generation(self):
        """Finish the animated simulation, if needed, and record it."""
        if self.completed:
            return
        started = time.perf_counter()
        evaluation = self.simulation.run()
        self.compute_time += time.perf_counter() - started
        self.experiment.finish(evaluation, self.compute_time)
        self.completed = True
        if self.experiment.done:
            self.running = self.turbo = False
            self.message = f"finished: {self.experiment.engine.stop_reason}"

    def save(self):
        if not self.experiment.history or self.record is not None:
            self.message = "nothing new to save yet"
            return
        config = self.experiment.config
        try:
            path = save_experiment(
                self.experiment, default_directory(config.name or config.environment)
            )
        except OSError as error:
            self.message = f"save failed: {error}"
            return
        self.message = f"saved CSV/JSON to {path}"

    # ----- playback -------------------------------------------------------------

    @property
    def source(self):
        """Where playback generations and charts come from."""
        return self.record or self.experiment

    def _last_generation(self) -> int:
        return len(self.source.snapshots) - 1

    def _playback_finished(self) -> bool:
        return self.playback_simulation.done

    def toggle_playback(self):
        if self.playback is not None:
            self.playback = None
            self.running = False
            if self.record is not None:
                self.record = None
                self.message = "left replay: Start begins a new run with this configuration"
            return
        if not self.source.snapshots:
            self.message = "playback needs at least one completed generation"
            return
        self.turbo = False
        self.running = False
        self.show_generation(0 if self.record else self._last_generation())

    def show_generation(self, generation: int):
        if self.playback is None and not self.source.snapshots:
            return
        self.playback = min(max(generation, 0), self._last_generation())
        genomes = self.source.snapshots[self.playback].genomes
        self.playback_simulation = self.experiment.env.simulate(genomes)
        self.credit = 0.0
        self.hold = 0.0

    def step_generation(self, offset: int):
        if self.playback is not None:
            self.show_generation(self.playback + offset)

    # ----- per-frame update -----------------------------------------------------

    def _advance(self, simulation, elapsed: float):
        self.credit += self.renderer.ticks_per_second * SPEEDS[self.speed] * elapsed
        started = time.perf_counter()
        while self.credit >= 1 and not simulation.done:
            simulation.step()
            self.credit -= 1
        return time.perf_counter() - started

    def update(self, elapsed: float):
        if not self.running:
            return
        if self.playback is not None:
            self._update_playback(elapsed)
        elif self.turbo:
            deadline = time.perf_counter() + 0.05
            while self.turbo and time.perf_counter() < deadline:
                if self.completed:
                    self._start_generation()
                self._complete_generation()
        elif self.completed:
            self.hold -= elapsed
            if self.hold <= 0:
                self._start_generation()
        else:
            self.compute_time += self._advance(self.simulation, elapsed)
            if self.simulation.done:
                self.hold = HOLD_SECONDS / SPEEDS[self.speed]
                self._complete_generation()

    def _update_playback(self, elapsed: float):
        simulation = self.playback_simulation
        if not simulation.done:
            self._advance(simulation, elapsed)
            self.hold = HOLD_SECONDS / SPEEDS[self.speed]
            return
        self.hold -= elapsed
        if self.hold <= 0:
            if self.playback < self._last_generation():
                self.show_generation(self.playback + 1)
            else:
                self.running = False

    # ----- configuration panel --------------------------------------------------

    def settings(self) -> list[Setting]:
        environment = self.data["environment"]
        is_real = environment == "racing"
        crossovers = [c for c in CROSSOVER_METHODS if is_real or c != "blend"]
        settings = [
            Setting("Environment", "", ("environment",), sorted(ENVIRONMENTS), "maze"),
            Setting("Population", "ga", ("population_size",), [20, 50, 100, 200, 300, 500], 100),
            Setting(
                "Generations", "ga", ("max_generations",), [10, 25, 50, 100, 200, 500, 1000], 100
            ),
            Setting("Selection", "ga", ("selection",), list(SELECTION_METHODS), "tournament"),
            Setting("Crossover", "ga", ("crossover",), crossovers, "uniform"),
            Setting(
                "Mutation rate", "ga", ("mutation_rate",),
                [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3], 0.05,
            ),
            Setting("Elitism", "ga", ("elitism",), [0, 1, 2, 4, 8, 16], 4),
            Setting(
                "Adaptive mutation", "ga", ("adaptive_mutation",), [False, True], False
            ),
            Setting("Seed", "ga", ("seed",), list(range(10)), 0),
        ]  # fmt: skip
        if environment == "maze":
            settings += [
                Setting("Maze size", "env", ("width", "height"), [11, 15, 21, 25, 31, 41], 21),
                Setting("Maze seed", "env", ("maze_seed",), list(range(10)), 7),
                Setting("Extra loops", "env", ("braid",), [0.0, 0.15, 0.3, 0.6, 1.0], 0.3),
                Setting("Controller", "env", ("controller",), ["explorer", "reactive"], "explorer"),
            ]
        elif environment == "racing":
            settings += [
                Setting("Mutation size", "ga", ("mutation_scale",), [0.1, 0.25, 0.5, 1.0], 0.3),
                Setting("Track", "env", ("track",), [*TRACKS, "random"], "circuit"),
                Setting("Track seed", "env", ("track_seed",), list(range(10)), 0),
                Setting("Laps", "env", ("laps",), [1, 2, 3], 1),
            ]
        return settings

    def value_of(self, setting: Setting):
        source = self.data[setting.section] if setting.section else self.data
        return source.get(setting.keys[0], setting.default)

    def change(self, setting: Setting, offset: int):
        current = self.value_of(setting)
        choices = list(setting.choices)
        if current not in choices:
            choices = sorted([*choices, current])
        value = choices[(choices.index(current) + offset) % len(choices)]
        if setting.keys == ("environment",):
            # Parameters are environment-specific, so start from that environment's defaults.
            seed = self.data["ga"]["seed"]
            self.data = ExperimentConfig.from_dict(
                {"environment": value, "ga": {"seed": seed}}
            ).to_dict()
        else:
            for key in setting.keys:
                self.data[setting.section][key] = value
        self.pending = True
        self.message = "press Reset (R) to apply changes"

    # ----- drawing --------------------------------------------------------------

    def _button_row(self, y, items):
        gap = 6
        width = (PANEL.width - 20 - gap * (len(items) - 1)) / len(items)
        for i, (label, action, highlighted) in enumerate(items):
            rect = (PANEL.x + 10 + i * (width + gap), y, width, 28)
            self.buttons.append(widgets.Button(rect, label, action, highlighted))

    def _draw_panel(self):
        screen = self.screen
        pygame.draw.rect(screen, widgets.PANEL, PANEL, border_radius=8)
        x, y = PANEL.x + 12, PANEL.y + 10
        widgets.text(screen, "EvoLab", (x, y), size=34)
        mode = "playback" if self.playback is not None else "turbo" if self.turbo else "live"
        state = "running" if self.running else "paused"
        widgets.text(
            screen, f"{mode}, {state}", (PANEL.right - 12, y + 6), widgets.MUTED, anchor="topright"
        )

        self.buttons = []
        self._button_row(y + 36, [
            ("Pause" if self.running else "Start", self.toggle_running, self.running),
            ("Reset", self.reset, self.pending),
            ("Turbo", self.toggle_turbo, self.turbo),
            ("Save", self.save, False),
        ])  # fmt: skip
        self._button_row(y + 70, [
            ("Slower", lambda: self.change_speed(-1), False),
            (f"{SPEEDS[self.speed]:g}x", lambda: None, False),
            ("Faster", lambda: self.change_speed(1), False),
        ])  # fmt: skip
        self._button_row(y + 104, [
            ("Playback", self.toggle_playback, self.playback is not None),
            ("< Gen", lambda: self.step_generation(-1), False),
            ("Gen >", lambda: self.step_generation(1), False),
            ("Overlay", self.toggle_reference, self.show_reference),
        ])  # fmt: skip

        y += 146
        widgets.text(screen, "Configuration", (x, y), widgets.ACCENT, 22)
        y += 22
        for setting in self.settings():
            widgets.text(screen, setting.label, (x, y + 4))
            value = self.value_of(setting)
            if isinstance(value, bool):
                value = "on" if value else "off"
            for offset, left, label in ((-1, PANEL.x + 172, "<"), (1, PANEL.right - 36, ">")):
                action = lambda s=setting, o=offset: self.change(s, o)
                self.buttons.append(widgets.Button((left, y, 26, 21), label, action))
            widgets.text(screen, value, (PANEL.x + 261, y + 4), anchor="midtop")
            y += 24

        for button in self.buttons:
            button.draw(screen)
        self._draw_status(x, y + 10)

    def _draw_status(self, x, y):
        screen = self.screen
        history = self.source.history
        widgets.text(screen, "Statistics", (x, y), widgets.ACCENT, 22)
        y += 22
        if self.playback is not None:
            row = history[self.playback]
        else:
            row = history[-1] if history else None
        lines = [self._headline()]
        if row:
            lines += [
                f"gen {row['generation']}: best {row['best']:.1f}  mean {row['mean']:.1f}",
                f"best so far {row['best_so_far']:.1f}  worst {row['worst']:.1f}",
                f"completion {row['completion_rate']:.0%}  diversity {row['diversity']:.3f}",
                f"stagnation {row['stagnation']}  took {row['duration_s']:.2f}s",
            ]
            lines += self._metric_lines(row)
        for name, result in self.experiment.env.baselines().items():
            lines.append(f"{name.upper()} shortest path: {result['path_length']}")
        for line in lines:
            widgets.text(screen, line, (x, y), size=19)
            y += 17
        self._draw_message(x, max(y + 4, PANEL.bottom - 70))

    def _headline(self) -> str:
        total = self.experiment.config.ga.max_generations
        if self.playback is not None:
            return f"replaying generation {self.playback} of {self._last_generation()}"
        number = (
            len(self.experiment.history) - 1 if self.completed else len(self.experiment.history)
        )
        return f"simulating generation {number} of {total}, tick {self.simulation.ticks}"

    def _metric_lines(self, row) -> list[str]:
        lines = []
        for key, label in (("best_path_length", "best path"), ("best_lap_time", "best lap (s)"),
                           ("best_collisions", "best collisions")):  # fmt: skip
            if key in row:
                value = "-" if row[key] is None else f"{row[key]:g}"
                lines.append(f"{label}: {value}")
        return lines

    def _draw_message(self, x, y):
        words, line = self.message.split(), ""
        width = PANEL.width - 24
        for word in words:
            candidate = f"{line} {word}".strip()
            if line and widgets.font(19).size(candidate)[0] > width:
                widgets.text(self.screen, line, (x, y), widgets.WARN, 19)
                y += 16
                candidate = word
            line = candidate
        widgets.text(self.screen, line, (x, y), widgets.WARN, 19)
        widgets.text(
            self.screen,
            "Space R T S P O, arrows: speed and generation",
            (x, PANEL.bottom - 8),
            widgets.MUTED,
            17,
            "bottomleft",
        )

    def _draw_charts(self):
        history = self.source.history
        marker = self.playback

        def column(key):
            return [row[key] for row in history]

        widgets.line_chart(
            self.screen,
            (VIEW.x, VIEW.bottom + 10, 530, 160),
            "Fitness",
            [
                ("best", widgets.GOOD, column("best")),
                ("mean", widgets.ACCENT, column("mean")),
                ("worst", widgets.BAD, column("worst")),
            ],
            marker=marker,
        )
        peak = max(column("diversity"), default=0) or 1.0
        widgets.line_chart(
            self.screen,
            (VIEW.x + 540, VIEW.bottom + 10, VIEW.width - 540, 160),
            "Population",
            [
                ("completion", widgets.GOOD, column("completion_rate")),
                ("diversity (rel.)", widgets.WARN, [v / peak for v in column("diversity")]),
            ],
            limits=(0, 1),
            marker=marker,
        )

    def draw(self):
        self.screen.fill(widgets.BACKGROUND)
        pygame.draw.rect(self.screen, (22, 25, 33), VIEW, border_radius=8)
        simulation = self.playback_simulation if self.playback is not None else self.simulation
        self.renderer.draw(self.screen, simulation, self.show_reference)
        self._draw_charts()
        self._draw_panel()

    # ----- input ----------------------------------------------------------------

    def change_speed(self, offset: int):
        self.speed = min(max(self.speed + offset, 0), len(SPEEDS) - 1)

    def toggle_reference(self):
        self.show_reference = not self.show_reference

    def handle(self, event):
        if event.type == pygame.QUIT:
            self.quit = True
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for button in self.buttons:
                if button.rect.collidepoint(event.pos):
                    button.action()
                    break
        elif event.type == pygame.KEYDOWN:
            actions = {
                pygame.K_ESCAPE: lambda: setattr(self, "quit", True),
                pygame.K_SPACE: self.toggle_running,
                pygame.K_r: self.reset,
                pygame.K_t: self.toggle_turbo,
                pygame.K_s: self.save,
                pygame.K_p: self.toggle_playback,
                pygame.K_o: self.toggle_reference,
                pygame.K_UP: lambda: self.change_speed(1),
                pygame.K_DOWN: lambda: self.change_speed(-1),
                pygame.K_LEFT: lambda: self.step_generation(-1),
                pygame.K_RIGHT: lambda: self.step_generation(1),
            }
            if event.key in actions:
                actions[event.key]()

    def frame(self, elapsed: float):
        for event in pygame.event.get():
            self.handle(event)
        self.update(elapsed)
        self.draw()
        pygame.display.flip()

    def run(self):
        clock = pygame.time.Clock()
        try:
            while not self.quit:
                # Cap the step so a stalled window does not fast-forward the simulation.
                self.frame(min(clock.tick(FPS) / 1000, 0.1))
        finally:
            pygame.quit()

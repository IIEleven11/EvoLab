import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

from evolab.analytics.storage import load_experiment
from evolab.experiment import Experiment, ExperimentConfig
from evolab.ui.app import App


def config(environment="maze"):
    env = {"width": 11, "height": 11} if environment == "maze" else {"track": "oval"}
    ga = {"population_size": 20, "max_generations": 3}
    return ExperimentConfig.from_dict({"environment": environment, "env": env, "ga": ga})


@pytest.fixture
def make_app():
    yield App
    pygame.quit()


def frames_until(app, condition, limit=5000):
    for _ in range(limit):
        if condition():
            return
        app.frame(0.1)
    raise AssertionError("condition never met")


def press(app, key):
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=key))


def click(app, label):
    button = next(b for b in app.buttons if b.label == label)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=button.rect.center))


@pytest.mark.parametrize("environment", ["maze", "racing"])
def test_animated_run_matches_headless_run(make_app, environment):
    app = make_app(config(environment))
    app.frame(0.1)
    assert app.simulation.ticks == 0  # paused until started
    app.speed = 7
    press(app, pygame.K_SPACE)
    frames_until(app, lambda: app.experiment.done)
    headless = Experiment(config(environment))
    headless.run()
    assert [r["mean"] for r in app.experiment.history] == [r["mean"] for r in headless.history]
    assert not app.running


def test_controls_playback_save_and_replay(make_app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = make_app(config())
    app.frame(0.1)
    click(app, "Playback")
    assert app.playback is None  # nothing recorded yet
    click(app, "Turbo")
    frames_until(app, lambda: app.experiment.done)
    app.frame(0.1)

    click(app, "Playback")
    assert app.playback == 2
    press(app, pygame.K_LEFT)
    press(app, pygame.K_LEFT)
    press(app, pygame.K_LEFT)
    assert app.playback == 0
    press(app, pygame.K_SPACE)
    frames_until(app, lambda: not app.running)
    assert app.playback == 2

    press(app, pygame.K_s)
    (directory,) = (tmp_path / "experiments").iterdir()

    record = load_experiment(directory)
    replay = make_app(record.config, record)
    replay.frame(0.1)
    assert replay.playback == 0 and len(replay.source.history) == 3
    press(replay, pygame.K_p)
    assert replay.playback is None and replay.experiment.history == []


def test_configuration_changes_apply_on_reset(make_app):
    app = make_app(config())
    app.frame(0.1)

    def setting(label):
        return next(s for s in app.settings() if s.label == label)

    app.change(setting("Selection"), 1)
    assert app.experiment.config.ga.selection == "tournament"
    press(app, pygame.K_r)
    assert app.experiment.config.ga.selection == "roulette"

    app.change(setting("Environment"), 1)
    press(app, pygame.K_r)
    app.frame(0.1)
    assert app.experiment.config.environment == "racing"

    app.data["ga"]["crossover"] = "blend"
    app.data["environment"], app.data["env"] = "maze", {}
    press(app, pygame.K_r)
    assert "real-valued" in app.message
    assert app.experiment.config.environment == "racing"

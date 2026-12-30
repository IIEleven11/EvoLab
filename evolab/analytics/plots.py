"""Static Matplotlib charts (rendered off-screen)."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

PANELS = [
    ("best_so_far", "Best fitness so far"),
    ("mean", "Mean fitness"),
    ("completion_rate", "Completion rate"),
    ("diversity", "Population diversity"),
]


def _series(history: list[dict], key: str, length: int | None = None) -> np.ndarray:
    values = np.array([row[key] for row in history], dtype=float)
    if length and len(values) < length:
        # Runs that stopped early keep their final value.
        values = np.concatenate([values, np.full(length - len(values), values[-1])])
    return values


def _save(figure: Figure, path: str | Path) -> Path:
    FigureCanvasAgg(figure)
    figure.savefig(path, dpi=120)
    return Path(path)


def plot_history(history: list[dict], path: str | Path, title: str = "") -> Path:
    """Fitness spread, diversity, completion rate and duration of a single run."""
    figure = Figure(figsize=(11, 7), layout="constrained")
    (fitness, diversity), (completion, duration) = figure.subplots(2, 2)
    generations = _series(history, "generation")
    for key in ("best", "mean", "worst"):
        fitness.plot(generations, _series(history, key), label=key)
    fitness.set_title("Fitness")
    fitness.legend()
    for axis, key, label in (
        (diversity, "diversity", "Population diversity"),
        (completion, "completion_rate", "Completion rate"),
        (duration, "duration_s", "Generation duration (s)"),
    ):
        axis.plot(generations, _series(history, key))
        axis.set_title(label)
    for axis in figure.axes:
        axis.set_xlabel("generation")
        axis.grid(alpha=0.3)
    figure.suptitle(title)
    return _save(figure, path)


def plot_comparison(runs: dict[str, list[list[dict]]], path: str | Path, title: str = "") -> Path:
    """Mean curve per configuration, with a min–max band across its seeds."""
    figure = Figure(figsize=(11, 7), layout="constrained")
    axes = figure.subplots(2, 2).ravel()
    for axis, (key, label) in zip(axes, PANELS):
        for name, histories in runs.items():
            length = max(len(h) for h in histories)
            values = np.stack([_series(h, key, length) for h in histories])
            x = np.arange(length)
            (line,) = axis.plot(x, values.mean(axis=0), label=name)
            axis.fill_between(x, values.min(0), values.max(0), color=line.get_color(), alpha=0.15)
        axis.set_title(label)
        axis.set_xlabel("generation")
        axis.grid(alpha=0.3)
    axes[0].legend()
    figure.suptitle(title)
    return _save(figure, path)

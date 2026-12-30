"""Compare GA configurations over several random seeds.

A specification looks like::

    {"name": "selection", "base": {"environment": "maze"}, "seeds": [0, 1, 2],
     "variants": {"tournament": {"ga": {"selection": "tournament"}},
                  "rank": {"ga": {"selection": "rank"}}}}
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from evolab.analytics.plots import plot_comparison
from evolab.analytics.storage import write_csv, write_json
from evolab.experiment import Experiment, ExperimentConfig, merge


def _run_one(config: dict) -> tuple[list[dict], dict]:
    experiment = Experiment(ExperimentConfig.from_dict(config))
    experiment.run()
    return experiment.history, experiment.summary()


def _aggregate(name: str, summaries: list[dict]) -> dict:
    fitness = [s["best_fitness"] for s in summaries]
    solved = [s["first_success_generation"] for s in summaries]
    solved = [g for g in solved if g is not None]
    return {
        "variant": name,
        "runs": len(summaries),
        "mean_best_fitness": float(np.mean(fitness)),
        "std_best_fitness": float(np.std(fitness)),
        "solved_runs": len(solved),
        "mean_first_success_generation": float(np.mean(solved)) if solved else None,
        "mean_final_completion_rate": float(
            np.mean([s["final_completion_rate"] for s in summaries])
        ),
        "mean_final_diversity": float(np.mean([s["final_diversity"] for s in summaries])),
        "mean_duration_s": float(np.mean([s["duration_s"] for s in summaries])),
    }


def compare(spec: dict, directory: str | Path, jobs: int = 1) -> list[dict]:
    """Run every variant for every seed and write CSV, JSON and PNG results."""
    unknown = set(spec) - {"name", "base", "seeds", "variants"}
    if unknown:
        raise ValueError(f"unknown comparison keys: {sorted(unknown)}")
    variants = spec.get("variants")
    seeds = spec.get("seeds", [0, 1, 2])
    if not variants or not seeds:
        raise ValueError("a comparison needs at least one variant and one seed")

    configs = [
        merge(merge(spec.get("base", {}), override), {"ga": {"seed": seed}})
        for override in variants.values()
        for seed in seeds
    ]
    for config in configs:
        ExperimentConfig.from_dict(config)  # fail before spending time on any run
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_run_one, configs))
    else:
        results = [_run_one(config) for config in configs]

    histories, rows, runs = {}, [], []
    for i, name in enumerate(variants):
        chunk = results[i * len(seeds) : (i + 1) * len(seeds)]
        histories[name] = [history for history, _ in chunk]
        rows.append(_aggregate(name, [summary for _, summary in chunk]))
        for seed, (_, summary) in zip(seeds, chunk):
            flat = {k: v for k, v in summary.items() if k not in ("best_metrics", "baselines")}
            runs.append({"variant": name, "seed": seed, **flat, **summary["best_metrics"]})

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "spec.json", spec)
    write_csv(directory / "runs.csv", runs)
    write_csv(directory / "comparison.csv", rows)
    write_json(directory / "comparison.json", rows)
    plot_comparison(histories, directory / "comparison.png", spec.get("name", ""))
    return rows
